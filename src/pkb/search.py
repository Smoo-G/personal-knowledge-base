from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from google import genai

from .db import (
    DEFAULT_DB_PATH,
    connect,
    fetch_episodes_by_ids,
    fetch_turns_range,
    load_all_vectors,
)
from .env import load_project_env
from .index import DEFAULT_EMBED_MODEL, embed_texts

DEFAULT_DECISION_MODEL = "gemini-decision-2"
DEFAULT_MAX_CHARS_PER_EPISODE = 10000


def _compute_days_ago(date_str: str, today: dt.date | None = None) -> int | None:
    if not date_str:
        return None
    try:
        d = dt.date.fromisoformat(date_str[:10])
        ref = today or dt.date.today()
        return max(0, (ref - d).days)
    except ValueError:
        return None


@dataclass
class DecisionScore:
    ep_id: str
    failure_or_retreat: float
    decision_or_constraint: float
    concrete_finding: float

    @property
    def max_score(self) -> float:
        return max(self.failure_or_retreat, self.decision_or_constraint, self.concrete_finding)


class Decider(ABC):
    """2段目判定器の抽象インターフェース（将来ローカルモデルへ差し替え可能）."""

    @abstractmethod
    def score_candidates(self, query: str, episodes: list[dict]) -> list[DecisionScore]:
        raise NotImplementedError


class GeminiDecision2Decider(Decider):
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_DECISION_MODEL):
        load_project_env()
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY または GOOGLE_API_KEY が設定されていません。")
        self.client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        self.model = model

    def score_candidates(self, query: str, episodes: list[dict]) -> list[DecisionScore]:
        if not episodes:
            return []

        today = dt.date.today()
        today_str = today.isoformat()

        # 1リクエスト最大1,000問。1エピソード3問なので最大300件/バッチ。
        batch_size = 300
        all_scores: list[DecisionScore] = []

        for start in range(0, len(episodes), batch_size):
            batch = episodes[start : start + batch_size]
            lines = [
                f"今日の日付: {today_str}",
                f"ユーザーの現在の相談・検索クエリ:\n{query}\n",
                "過去のエピソード一覧:",
            ]
            questions: dict[str, dict] = {}

            for i, ep in enumerate(batch):
                tag = f"E{i}"
                days_ago = _compute_days_ago(ep.get("date", ""), today=today)
                age_str = f"{days_ago}日前" if days_ago is not None else "日付不明"
                lines.append(
                    f"[{tag}] ({ep['date']} / {age_str} | {ep['project']} | {ep['model']} | {ep['status']}) "
                    f"{ep['title']} — {ep['summary']}"
                )
                questions[f"{tag}__fail"] = {
                    "type": "noul",
                    "instructions": f"エピソード [{tag}] は、現在のクエリに関連する『過去に試して失敗・撤退した経緯や技術的制約』を含みますか？",
                }
                questions[f"{tag}__dec"] = {
                    "type": "noul",
                    "instructions": f"エピソード [{tag}] は、現在のクエリに関連する『本人の決定・環境制約・好み』を含みますか？",
                }
                questions[f"{tag}__find"] = {
                    "type": "noul",
                    "instructions": f"エピソード [{tag}] は、現在のクエリの課題解決に直接役立つ具体的な調査結果・手順を含みますか？",
                }

            shared_input = "\n".join(lines)
            resp = self.client.decisions.create(
                model=self.model,
                input=shared_input,
                questions=questions,
            )

            answers = getattr(resp, "answers", None) or {}
            for i, ep in enumerate(batch):
                tag = f"E{i}"
                all_scores.append(
                    DecisionScore(
                        ep_id=ep["ep_id"],
                        failure_or_retreat=_extract_yes_prob(answers.get(f"{tag}__fail")),
                        decision_or_constraint=_extract_yes_prob(answers.get(f"{tag}__dec")),
                        concrete_finding=_extract_yes_prob(answers.get(f"{tag}__find")),
                    )
                )

        all_scores.sort(key=lambda s: s.max_score, reverse=True)
        return all_scores


def _extract_yes_prob(answer: object) -> float:
    if answer is None:
        return 0.0
    noul = getattr(answer, "noul", None)
    if noul is None and isinstance(answer, dict):
        noul = answer.get("noul")
    if isinstance(noul, (int, float)):
        return float(noul)
    probs = getattr(answer, "probabilities", None)
    if probs is None and isinstance(answer, dict):
        probs = answer.get("probabilities")
    if isinstance(probs, dict):
        for k in ("yes", "true", "True", "YES", True):
            if k in probs:
                return float(probs[k])
    val = getattr(answer, "value", None)
    if val is None and isinstance(answer, dict):
        val = answer.get("value")
    if isinstance(val, (int, float)):
        return float(val)
    return 0.0


_JP_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}|[ァ-ヶー]{2,}|[一-龥々]{2,}")


def _extract_search_tokens(query: str) -> list[str]:
    seen: set[str] = set()
    tokens: list[str] = []
    # 1. Whitespace/punctuation split tokens (keep short phrases intact if user separated them)
    for raw in re.split(r"[\s　、。,./]+", query):
        t = raw.strip().replace('"', "")
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            tokens.append(t)
    # 2. Character-class segmented tokens so unspaced Japanese queries hit trigram/LIKE
    for m in _JP_TOKEN_RE.finditer(query):
        t = m.group(0).replace('"', "")
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            tokens.append(t)
    return tokens[:12]


def _fts_search(conn, query: str, limit: int) -> list[str]:
    tokens = _extract_search_tokens(query)
    if not tokens:
        return []
    trigram_tokens = [t for t in tokens if len(t) >= 3]
    ids: list[str] = []
    seen: set[str] = set()
    if trigram_tokens:
        fts_query = " OR ".join(f'"{t}"' for t in trigram_tokens[:10])
        try:
            rows = conn.execute(
                "SELECT ep_id FROM episodes_fts WHERE episodes_fts MATCH ? ORDER BY bm25(episodes_fts) LIMIT ?",
                (fts_query, limit),
            ).fetchall()
            for r in rows:
                eid = r["ep_id"]
                if eid not in seen:
                    seen.add(eid)
                    ids.append(eid)
        except Exception:
            pass

    # Supplement with LIKE for 2-char Japanese/ASCII tokens (FTS5 trigram cannot match <3 chars)
    short_tokens = [t for t in tokens if len(t) == 2]
    if short_tokens and len(ids) < limit:
        clauses = []
        params: list[object] = []
        for t in short_tokens[:6]:
            like = f"%{t}%"
            clauses.append("(title LIKE ? OR summary LIKE ? OR keywords LIKE ?)")
            params.extend([like, like, like])
        params.append(limit - len(ids))
        try:
            rows = conn.execute(
                f"SELECT ep_id FROM episodes_l1 WHERE {' OR '.join(clauses)} ORDER BY date DESC LIMIT ?",
                params,
            ).fetchall()
            for r in rows:
                eid = r["ep_id"]
                if eid not in seen:
                    seen.add(eid)
                    ids.append(eid)
        except Exception:
            pass
    return ids


def _vec_search(conn, query_vec: np.ndarray, limit: int, *, embed_model: str | None = None) -> list[str]:
    q = np.asarray(query_vec, dtype=np.float32)
    ep_ids, mat = load_all_vectors(conn, model=embed_model, dims=int(q.shape[0]))
    if not ep_ids or mat.size == 0:
        return []
    norm = np.linalg.norm(q)
    if norm > 0:
        q = q / norm
    sims = mat @ q
    k = min(limit, len(ep_ids))
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    return [ep_ids[int(i)] for i in top_idx]


def _trim_turns(turns: list[dict], max_chars: int) -> tuple[list[dict], bool]:
    """Keep turns within max_chars without altering content unless truncated."""
    if max_chars <= 0:
        return turns, False
    out: list[dict] = []
    used = 0
    truncated = False
    for t in turns:
        body = str(t.get("content", ""))
        remaining = max_chars - used
        if remaining <= 0:
            truncated = True
            break
        if len(body) <= remaining:
            out.append(t)
            used += len(body)
        else:
            clipped = dict(t)
            clipped["content"] = body[: max(200, remaining)] + "\n...(省略: 続きは get_episode_turns で取得可)"
            out.append(clipped)
            truncated = True
            break
    return out, truncated


def hybrid_prefilter(
    conn,
    query: str,
    *,
    api_key: str | None = None,
    embed_model: str = DEFAULT_EMBED_MODEL,
    top_k: int = 300,
) -> list[dict]:
    load_project_env()
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    fts_ids = _fts_search(conn, query, limit=top_k)

    vec_ids: list[str] = []
    if key:
        try:
            embed_client = genai.Client(api_key=key)
            q_vecs = embed_texts(embed_client, [query], embed_model=embed_model, task_type="RETRIEVAL_QUERY")
            if q_vecs:
                vec_ids = _vec_search(conn, q_vecs[0], limit=top_k, embed_model=embed_model)
        except Exception:
            # Fall back to FTS-only if embedding API is temporarily unavailable
            vec_ids = []

    rrf: dict[str, float] = {}
    for rank, ep_id in enumerate(fts_ids, start=1):
        rrf[ep_id] = rrf.get(ep_id, 0.0) + 1.0 / (60 + rank)
    for rank, ep_id in enumerate(vec_ids, start=1):
        rrf[ep_id] = rrf.get(ep_id, 0.0) + 1.0 / (60 + rank)

    if not rrf:
        rows = conn.execute("SELECT * FROM episodes_l1 ORDER BY date DESC LIMIT ?", (top_k,)).fetchall()
        return [dict(r) for r in rows]

    ranked_ids = [eid for eid, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]]
    ep_map = fetch_episodes_by_ids(conn, ranked_ids)
    return [dict(ep_map[eid]) for eid in ranked_ids if eid in ep_map]


def _episode_content_fingerprint(raw_turns: list[dict]) -> str:
    """Fingerprint an episode's raw turns to deduplicate resume/fork copies in search results."""
    if not raw_turns:
        return ""
    first = str(raw_turns[0].get("content", "")).strip()[:300]
    last = str(raw_turns[-1].get("content", "")).strip()[:300]
    sig = f"{len(raw_turns)}|{first}|{last}"
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()


def search_personal_context(
    query: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    api_key: str | None = None,
    # Core design: Gemini Decision 2 (262K context, $0 output, ~200ms) scores up to 300 prefiltered L1 cards (~¥0.45/query)
    top_k: int = 300,
    threshold: float = 0.7,
    max_results: int = 5,
    max_chars_per_episode: int = DEFAULT_MAX_CHARS_PER_EPISODE,
    decider: Decider | None = None,
) -> dict:
    load_project_env()
    today = dt.date.today()
    conn = connect(db_path)
    try:
        candidates = hybrid_prefilter(conn, query, api_key=api_key, top_k=top_k)
        if not candidates:
            return {"today": today.isoformat(), "query": query, "prefiltered": 0, "accepted": [], "top_scores": []}

        ep_map = {c["ep_id"]: c for c in candidates}
        fallback_mode: str | None = None
        scores: list[DecisionScore] = []
        active_decider = decider or GeminiDecision2Decider(api_key=api_key)
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                scores = active_decider.score_candidates(query, candidates)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(1.0)

        if last_err is not None:
            # Graceful fallback to RRF ranking when Decider API is unavailable
            fallback_mode = f"rrf_fallback ({type(last_err).__name__})"
            scores = [
                DecisionScore(
                    ep_id=c["ep_id"],
                    failure_or_retreat=0.0,
                    decision_or_constraint=1.0,
                    concrete_finding=0.0,
                )
                for c in candidates[: max_results * 3]
            ]

        accepted: list[dict] = []
        seen_fingerprints: set[str] = set()
        for s in scores:
            if fallback_mode is None and s.max_score < threshold:
                continue
            if len(accepted) >= max_results:
                break
            ep = dict(ep_map[s.ep_id])
            ep["days_ago"] = _compute_days_ago(ep.get("date", ""), today=today)
            raw_turns_full = [
                dict(r)
                for r in fetch_turns_range(conn, ep["session_id"], int(ep["turn_start"]), int(ep["turn_end"]), pad=1)
            ]
            fp = _episode_content_fingerprint(raw_turns_full)
            if fp and fp in seen_fingerprints:
                continue
            if fp:
                seen_fingerprints.add(fp)
            raw_turns, truncated = _trim_turns(raw_turns_full, max_chars=max_chars_per_episode)
            accepted.append(
                {
                    "episode": ep,
                    "scores": {
                        "failure_or_retreat": round(s.failure_or_retreat, 4),
                        "decision_or_constraint": round(s.decision_or_constraint, 4),
                        "concrete_finding": round(s.concrete_finding, 4),
                        "max": round(s.max_score, 4),
                    },
                    "raw_turns": raw_turns,
                    "truncated": truncated,
                    "total_turns_in_episode": len(raw_turns_full),
                }
            )

        res: dict = {
            "today": today.isoformat(),
            "query": query,
            "prefiltered": len(candidates),
            "accepted": accepted,
            "top_scores": [
                {
                    "ep_id": s.ep_id,
                    "date": ep_map[s.ep_id].get("date", ""),
                    "days_ago": _compute_days_ago(ep_map[s.ep_id].get("date", ""), today=today),
                    "title": ep_map[s.ep_id]["title"],
                    "max": round(s.max_score, 4),
                    "fail": round(s.failure_or_retreat, 4),
                    "dec": round(s.decision_or_constraint, 4),
                    "find": round(s.concrete_finding, 4),
                }
                for s in scores[:10]
            ],
        }
        if fallback_mode:
            res["fallback"] = fallback_mode
        return res
    finally:
        conn.close()


def get_episode_turns(
    ep_id: str,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    turn_start: int | None = None,
    turn_end: int | None = None,
    pad: int = 2,
    max_chars: int = 24000,
) -> dict:
    """Fetch raw turns for a specific episode ID (for drilling down after search)."""
    conn = connect(db_path)
    row = conn.execute("SELECT * FROM episodes_l1 WHERE ep_id = ?", (ep_id,)).fetchone()
    if row is None:
        conn.close()
        return {"error": f"Episode not found: {ep_id}"}

    ep = dict(row)
    ep["days_ago"] = _compute_days_ago(ep.get("date", ""))
    lo = int(ep["turn_start"]) if turn_start is None else int(turn_start)
    hi = int(ep["turn_end"]) if turn_end is None else int(turn_end)
    turns_full = [dict(r) for r in fetch_turns_range(conn, ep["session_id"], lo, hi, pad=pad)]
    conn.close()

    turns, truncated = _trim_turns(turns_full, max_chars=max_chars)
    return {
        "episode": ep,
        "requested_range": [max(0, lo - pad), hi + pad],
        "turns": turns,
        "truncated": truncated,
        "total_turns_returned": len(turns),
    }
