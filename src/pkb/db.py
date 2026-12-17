from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "pkb.sqlite"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    provider     TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    source_mtime REAL NOT NULL,
    project      TEXT NOT NULL DEFAULT '',
    model        TEXT NOT NULL DEFAULT '',
    started_at   TEXT NOT NULL DEFAULT '',
    turn_count   INTEGER NOT NULL DEFAULT 0,
    indexed_at   TEXT
);

CREATE TABLE IF NOT EXISTS raw_turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index  INTEGER NOT NULL,
    timestamp   TEXT NOT NULL DEFAULT '',
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    UNIQUE(session_id, turn_index)
);

CREATE INDEX IF NOT EXISTS idx_raw_turns_session ON raw_turns(session_id, turn_index);

CREATE TABLE IF NOT EXISTS episodes_l1 (
    ep_id       TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_start  INTEGER NOT NULL,
    turn_end    INTEGER NOT NULL,
    date        TEXT NOT NULL DEFAULT '',
    project     TEXT NOT NULL DEFAULT '',
    model       TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT '',
    title       TEXT NOT NULL,
    summary     TEXT NOT NULL,
    keywords    TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes_l1(session_id);

CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    ep_id UNINDEXED,
    title,
    summary,
    keywords,
    project,
    tokenize = 'trigram'
);

CREATE TABLE IF NOT EXISTS episodes_vec (
    ep_id       TEXT PRIMARY KEY REFERENCES episodes_l1(ep_id) ON DELETE CASCADE,
    model       TEXT NOT NULL,
    dims        INTEGER NOT NULL,
    embedding   BLOB NOT NULL
);
"""


def connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def upsert_session_with_turns(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    provider: str,
    source_path: str,
    source_mtime: float,
    project: str,
    model: str,
    started_at: str,
    turns: list[dict],
) -> bool:
    """Insert or update a session if source_mtime and content changed. Returns True if written."""
    row = conn.execute(
        "SELECT source_mtime, turn_count FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if row is not None and abs(float(row["source_mtime"]) - source_mtime) < 1e-3:
        return False

    # If turn count matches, verify whether normalized content actually changed before wiping episodes
    if row is not None and int(row["turn_count"]) == len(turns):
        existing = conn.execute(
            "SELECT role, content FROM raw_turns WHERE session_id = ? ORDER BY turn_index ASC",
            (session_id,),
        ).fetchall()
        if len(existing) == len(turns) and all(
            e["role"] == t["role"] and e["content"] == t["content"]
            for e, t in zip(existing, turns)
        ):
            with conn:
                conn.execute(
                    "UPDATE sessions SET source_path = ?, source_mtime = ? WHERE session_id = ?",
                    (source_path, source_mtime, session_id),
                )
            return False

    with conn:
        conn.execute("DELETE FROM episodes_fts WHERE ep_id IN (SELECT ep_id FROM episodes_l1 WHERE session_id = ?)", (session_id,))
        conn.execute("DELETE FROM episodes_l1 WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM raw_turns WHERE session_id = ?", (session_id,))
        conn.execute(
            """
            INSERT INTO sessions (session_id, provider, source_path, source_mtime, project, model, started_at, turn_count, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
            ON CONFLICT(session_id) DO UPDATE SET
                provider = excluded.provider,
                source_path = excluded.source_path,
                source_mtime = excluded.source_mtime,
                project = excluded.project,
                model = excluded.model,
                started_at = excluded.started_at,
                turn_count = excluded.turn_count,
                indexed_at = NULL
            """,
            (session_id, provider, source_path, source_mtime, project, model, started_at, len(turns)),
        )
        conn.executemany(
            """
            INSERT INTO raw_turns (session_id, turn_index, timestamp, role, content)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (session_id, i, t.get("timestamp", ""), t["role"], t["content"])
                for i, t in enumerate(turns)
            ],
        )
    return True


def save_episodes(
    conn: sqlite3.Connection,
    session_id: str,
    episodes: list[dict],
    embeddings: list[np.ndarray] | None,
    embed_model: str,
    indexed_at: str,
) -> None:
    if embeddings is not None and len(embeddings) != len(episodes):
        raise ValueError(
            f"Embedding count mismatch for {session_id}: episodes={len(episodes)}, embeddings={len(embeddings)}"
        )
    with conn:
        conn.execute(
            "DELETE FROM episodes_fts WHERE ep_id IN (SELECT ep_id FROM episodes_l1 WHERE session_id = ?)",
            (session_id,),
        )
        conn.execute("DELETE FROM episodes_l1 WHERE session_id = ?", (session_id,))

        for idx, ep in enumerate(episodes):
            conn.execute(
                """
                INSERT INTO episodes_l1
                    (ep_id, session_id, turn_start, turn_end, date, project, model, status, title, summary, keywords)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep["ep_id"],
                    session_id,
                    int(ep["turn_start"]),
                    int(ep["turn_end"]),
                    ep.get("date", ""),
                    ep.get("project", ""),
                    ep.get("model", ""),
                    ep.get("status", ""),
                    ep["title"],
                    ep["summary"],
                    ep.get("keywords", ""),
                ),
            )
            conn.execute(
                """
                INSERT INTO episodes_fts (ep_id, title, summary, keywords, project)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    ep["ep_id"],
                    ep["title"],
                    ep["summary"],
                    ep.get("keywords", ""),
                    ep.get("project", ""),
                ),
            )
            if embeddings is not None and idx < len(embeddings):
                vec = np.asarray(embeddings[idx], dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                conn.execute(
                    """
                    INSERT OR REPLACE INTO episodes_vec (ep_id, model, dims, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (ep["ep_id"], embed_model, int(vec.shape[0]), vec.tobytes()),
                )

        conn.execute(
            "UPDATE sessions SET indexed_at = ? WHERE session_id = ?",
            (indexed_at, session_id),
        )


def fetch_turns_range(
    conn: sqlite3.Connection, session_id: str, turn_start: int, turn_end: int, pad: int = 1
) -> list[sqlite3.Row]:
    lo = max(0, turn_start - pad)
    hi = turn_end + pad
    return conn.execute(
        """
        SELECT turn_index, timestamp, role, content
        FROM raw_turns
        WHERE session_id = ? AND turn_index BETWEEN ? AND ?
        ORDER BY turn_index ASC
        """,
        (session_id, lo, hi),
    ).fetchall()


_VEC_CACHE: dict[tuple, tuple[list[str], np.ndarray]] = {}


def load_all_vectors(
    conn: sqlite3.Connection,
    *,
    model: str | None = None,
    dims: int | None = None,
) -> tuple[list[str], np.ndarray]:
    db_rows = conn.execute("PRAGMA database_list").fetchall()
    db_file = db_rows[0]["file"] if db_rows else ""
    if model:
        cnt, max_rid = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM episodes_vec WHERE model = ?",
            (model,),
        ).fetchone()
    else:
        cnt, max_rid = conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM episodes_vec"
        ).fetchone()

    cache_key = (db_file, model, dims, int(cnt), int(max_rid))
    if db_file and cache_key in _VEC_CACHE:
        return _VEC_CACHE[cache_key]

    if model:
        rows = conn.execute(
            "SELECT ep_id, dims, embedding FROM episodes_vec WHERE model = ?", (model,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT ep_id, dims, embedding FROM episodes_vec").fetchall()
    if not rows:
        return [], np.empty((0, 0), dtype=np.float32)

    target_dims = dims
    if target_dims is None:
        dim_counts: dict[int, int] = {}
        for r in rows:
            d = int(r["dims"])
            if d > 0:
                dim_counts[d] = dim_counts.get(d, 0) + 1
        if not dim_counts:
            return [], np.empty((0, 0), dtype=np.float32)
        target_dims = max(dim_counts.items(), key=lambda kv: kv[1])[0]

    ids: list[str] = []
    vecs: list[np.ndarray] = []
    for r in rows:
        vec = np.frombuffer(r["embedding"], dtype=np.float32)
        if vec.shape[0] != target_dims:
            continue
        ids.append(r["ep_id"])
        vecs.append(vec)
    if not vecs:
        return [], np.empty((0, 0), dtype=np.float32)

    result = (ids, np.vstack(vecs))
    if db_file:
        # Keep cache bounded to recent keys
        if len(_VEC_CACHE) > 4:
            _VEC_CACHE.clear()
        _VEC_CACHE[cache_key] = result
    return result


def fetch_episodes_by_ids(conn: sqlite3.Connection, ep_ids: Iterable[str]) -> dict[str, sqlite3.Row]:
    ids = list(ep_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT * FROM episodes_l1 WHERE ep_id IN ({placeholders})", ids
    ).fetchall()
    return {r["ep_id"]: r for r in rows}
