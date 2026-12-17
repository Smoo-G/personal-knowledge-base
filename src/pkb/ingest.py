from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterator

import zstandard

from .db import DEFAULT_DB_PATH, connect, upsert_session_with_turns

HOME = Path.home()
_ENV_CHATGPT_EXPORT = os.environ.get("PKB_CHATGPT_EXPORT")
DEFAULT_CHATGPT_EXPORT = (
    Path(_ENV_CHATGPT_EXPORT)
    if _ENV_CHATGPT_EXPORT
    else Path(r"C:\workbench\archive\gpt-chat-export\conversations.json")
)

SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "[REDACTED_KEY]"),
    (re.compile(r"sk_(?:live|test)_[A-Za-z0-9]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{30,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"GHSAT0[A-Za-z0-9_-]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"ya29\.[0-9A-Za-z_-]{20,}"), "[REDACTED_GOOGLE_TOKEN]"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"npm_[A-Za-z0-9]{20,}"), "[REDACTED_NPM_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
    (
        re.compile(r"(?i)\b(token|password|passwd|secret|api[_-]?key)\s*=\s*['\"]?([A-Za-z0-9._~+/=-]{8,})['\"]?"),
        r"\1=[REDACTED]",
    ),
]

DAILY_PKB_TASK_MARKER = "の個人ナレッジベースを日次差分更新してください"
CODEX_SKIP_USER_PREFIXES = (
    "# AGENTS.md instructions",
    "<INSTRUCTIONS>",
    "<environment_context>",
    "<permissions instructions>",
    "<turn_aborted>",
)

CLAUDE_STRIP_TAGS = ("system-reminder", "command-message", "local-command-caveat")
CLAUDE_SKIP_PREFIXES = ("<local-command-stdout>", "<local-command-stderr>", "<bash-stdout>", "<bash-stderr>")
AGY_USER_REQUEST_OUTER = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)
AGY_USER_REQUEST_INNER = re.compile(r"<user_request>\s*(.*?)\s*</user_request>", re.S)
AGY_STRIP_BLOCKS = re.compile(
    r"<(t3_code_instructions|runtime_info|workspace_folders|ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|t3_context)[^>]*>.*?</\1>\s*",
    re.S,
)
AGY_CITATIONS_BLOCK = re.compile(r"<assistant_citations>.*?</assistant_citations>", re.S)
CODEX_BRANCH_SUFFIX_RE = re.compile(
    r"_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?=\.jsonl(?:\.zst)?$)",
    re.I,
)


def redact_secrets(text: str) -> str:
    for pat, repl in SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def _read_jsonl_text(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix == ".zst":
        data = zstandard.ZstdDecompressor().decompressobj().decompress(data)
    return data.decode("utf-8", errors="replace")


def _iter_jsonl(path: Path) -> Iterator[dict]:
    for line in _read_jsonl_text(path).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj
        except json.JSONDecodeError:
            continue


def _infer_project_from_cwd(cwd: str | None) -> str:
    if not cwd:
        return "unknown"
    p = Path(cwd)
    return p.name or str(p)


def _clean_claude_user(text: str) -> str:
    for tag in CLAUDE_STRIP_TAGS:
        text = re.sub(rf"<{tag}>.*?</{tag}>", "", text, flags=re.S)
    text = text.strip()
    if text.startswith(CLAUDE_SKIP_PREFIXES):
        return ""
    return text


def parse_claude_session(path: Path) -> tuple[dict, list[dict]]:
    meta = {
        "session_id": f"claude:{path.stem}",
        "provider": "claude",
        "source_path": str(path),
        "source_mtime": path.stat().st_mtime,
        "project": "",
        "model": "",
        "started_at": "",
    }
    turns: list[dict] = []
    for r in _iter_jsonl(path):
        t = r.get("type")
        if t not in ("user", "assistant"):
            continue
        if r.get("isSidechain") or r.get("isMeta") or r.get("isCompactSummary"):
            continue
        ts = str(r.get("timestamp") or "")
        if ts and not meta["started_at"]:
            meta["started_at"] = ts
        if not meta["project"] and r.get("cwd"):
            meta["project"] = _infer_project_from_cwd(r.get("cwd"))

        msg = r.get("message") or {}
        content = msg.get("content")
        if t == "assistant":
            if msg.get("model") and msg["model"] != "<synthetic>":
                meta["model"] = str(msg["model"])
            if isinstance(content, list):
                texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                body = "\n\n".join(x.strip() for x in texts if x and x.strip())
            elif isinstance(content, str):
                body = content.strip()
            else:
                body = ""
            if body:
                turns.append({"role": "assistant", "content": redact_secrets(body), "timestamp": ts})
        else:
            parts: list[str] = []
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
                    continue
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text":
                        parts.append(str(b.get("text", "")))
            body = "\n\n".join(p for p in (_clean_claude_user(x) for x in parts) if p)
            if body and not body.startswith("[Request interrupted by user"):
                turns.append({"role": "user", "content": redact_secrets(body), "timestamp": ts})

    if not meta["project"]:
        meta["project"] = path.parent.name
    return meta, _merge_consecutive(turns)


def _clean_antigravity_user(raw: str) -> str:
    m_outer = AGY_USER_REQUEST_OUTER.search(raw)
    body = m_outer.group(1) if m_outer else raw
    m_inner = AGY_USER_REQUEST_INNER.search(body)
    if m_inner:
        body = m_inner.group(1)
    else:
        body = AGY_STRIP_BLOCKS.sub("", body)
        # Handle truncated <t3_code_instructions> without closing tag
        if "<t3_code_instructions>" in body:
            body = body.split("<t3_code_instructions>", 1)[0]
    body = AGY_STRIP_BLOCKS.sub("", body)

    # Extract user comments from assistant_citations if present
    cit_notes: list[str] = []
    m_cit = AGY_CITATIONS_BLOCK.search(body)
    if m_cit:
        json_match = re.search(r"\[\s*\{.*\}\s*\]", m_cit.group(0), re.S)
        if json_match:
            try:
                items = json.loads(json_match.group(0))
                for it in items:
                    c = (it.get("citation") or {}) if isinstance(it, dict) else {}
                    if c.get("comment"):
                        cit_notes.append(f"[引用コメント] {c['comment']}")
            except json.JSONDecodeError:
                pass
        body = AGY_CITATIONS_BLOCK.sub("", body)

    body = body.strip()
    if cit_notes:
        body = (body + "\n" + "\n".join(cit_notes)).strip()
    return body


def parse_antigravity_session(path: Path) -> tuple[dict, list[dict]]:
    parts = path.parts
    native_id = path.parent.parent.parent.name if len(parts) >= 4 and path.parent.name == "logs" else path.stem
    meta = {
        "session_id": f"antigravity:{native_id}",
        "provider": "antigravity",
        "source_path": str(path),
        "source_mtime": path.stat().st_mtime,
        "project": "workbench",
        "model": "",
        "started_at": "",
    }
    turns: list[dict] = []
    for r in _iter_jsonl(path):
        src = r.get("source")
        typ = r.get("type")
        ts = str(r.get("created_at") or "")
        if ts and not meta["started_at"]:
            meta["started_at"] = ts
        if src == "USER_EXPLICIT" and typ == "USER_INPUT":
            body = _clean_antigravity_user(str(r.get("content") or ""))
            if body:
                turns.append({"role": "user", "content": redact_secrets(body), "timestamp": ts})
        elif src == "MODEL" and typ == "PLANNER_RESPONSE":
            if r.get("model"):
                meta["model"] = str(r["model"])
            body = str(r.get("content") or "").strip()
            if body:
                turns.append({"role": "assistant", "content": redact_secrets(body), "timestamp": ts})
    return meta, _merge_consecutive(turns)


def parse_codex_session(path: Path) -> tuple[dict, list[dict]]:
    m_branch = CODEX_BRANCH_SUFFIX_RE.search(path.name)
    branch_suffix = m_branch.group(0) if m_branch else ""
    meta = {
        "session_id": f"codex:{path.stem}",
        "provider": "codex",
        "source_path": str(path),
        "source_mtime": path.stat().st_mtime,
        "project": "",
        "model": "",
        "started_at": "",
    }
    turns: list[dict] = []
    for r in _iter_jsonl(path):
        t = r.get("type")
        p = r.get("payload") or {}
        ts = str(r.get("timestamp") or "")
        if ts and not meta["started_at"]:
            meta["started_at"] = ts
        if t == "session_meta":
            if p.get("id") or p.get("session_id"):
                base_id = str(p.get("id") or p.get("session_id"))
                meta["session_id"] = f"codex:{base_id}{branch_suffix}"
            if p.get("cwd"):
                meta["project"] = _infer_project_from_cwd(p.get("cwd"))
            continue
        if t == "turn_context" and p.get("model"):
            meta["model"] = str(p["model"])
            continue
        if t != "response_item" or p.get("type") != "message":
            continue
        role = p.get("role")
        if role not in ("user", "assistant"):
            continue
        texts = [
            str(b.get("text", ""))
            for b in (p.get("content") or [])
            if isinstance(b, dict) and b.get("type") in ("input_text", "output_text")
        ]
        body = "\n\n".join(x.strip() for x in texts if x and x.strip())
        if role == "user" and body.startswith(CODEX_SKIP_USER_PREFIXES):
            continue
        if body:
            turns.append({"role": role, "content": redact_secrets(body), "timestamp": ts})
    if not meta["project"]:
        meta["project"] = "codex"
    return meta, _merge_consecutive(turns)


def parse_chatgpt_export(path: Path) -> list[tuple[dict, list[dict]]]:
    """Parse ChatGPT conversations.json (list of conversation trees) into sessions."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []

    results: list[tuple[dict, list[dict]]] = []
    file_mtime = path.stat().st_mtime

    for conv in raw:
        if not isinstance(conv, dict):
            continue
        mapping = conv.get("mapping") or {}
        if not isinstance(mapping, dict) or not mapping:
            continue

        # Follow active branch from current_node back to root
        cur = conv.get("current_node")
        chain: list[dict] = []
        seen: set[str] = set()
        while cur and cur in mapping and cur not in seen:
            seen.add(cur)
            node = mapping[cur]
            chain.append(node)
            cur = node.get("parent")
        chain.reverse()

        # Fallback if current_node is missing
        if not chain:
            chain = list(mapping.values())

        conv_id = str(conv.get("id") or conv.get("conversation_id") or "")
        if not conv_id:
            seed = f"{conv.get('title', '')}:{conv.get('create_time', '')}"
            conv_id = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]

        create_time = conv.get("create_time")
        update_time = conv.get("update_time") or create_time or file_mtime
        started_at = ""
        if isinstance(create_time, (int, float)) and create_time > 0:
            started_at = dt.datetime.fromtimestamp(create_time, tz=dt.timezone.utc).isoformat()

        model = ""
        turns: list[dict] = []
        for node in chain:
            msg = (node or {}).get("message")
            if not isinstance(msg, dict):
                continue
            role = (msg.get("author") or {}).get("role")
            if role not in ("user", "assistant"):
                continue
            md = msg.get("metadata") or {}
            if isinstance(md, dict) and md.get("model_slug"):
                model = str(md["model_slug"])
            content_obj = msg.get("content") or {}
            parts = content_obj.get("parts") or []
            texts = [p.strip() for p in parts if isinstance(p, str) and p.strip()]
            body = "\n\n".join(texts)
            if not body:
                continue
            msg_ct = msg.get("create_time")
            ts = ""
            if isinstance(msg_ct, (int, float)) and msg_ct > 0:
                ts = dt.datetime.fromtimestamp(msg_ct, tz=dt.timezone.utc).isoformat()
            turns.append({"role": role, "content": redact_secrets(body), "timestamp": ts})

        merged = _merge_consecutive(turns)
        if len(merged) < 2:
            continue

        title = redact_secrets(str(conv.get("title") or "").strip())
        if title:
            merged[0]["content"] = f"[ChatGPT会話タイトル: {title}]\n\n" + merged[0]["content"]

        meta = {
            "session_id": f"chatgpt_export:{conv_id}",
            "provider": "chatgpt_export",
            "source_path": str(path),
            "source_mtime": float(update_time),
            "project": "chatgpt",
            "model": model or "chatgpt",
            "started_at": started_at,
        }
        results.append((meta, merged))

    results.sort(key=lambda item: item[0]["source_mtime"], reverse=True)
    return results


def _merge_consecutive(turns: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for t in turns:
        if merged and merged[-1]["role"] == t["role"]:
            if merged[-1]["content"] != t["content"]:
                merged[-1]["content"] += "\n\n" + t["content"]
        else:
            merged.append(dict(t))
    return merged


def discover_sources() -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []

    claude_root = HOME / ".claude" / "projects"
    if claude_root.exists():
        for p in claude_root.rglob("*.jsonl"):
            if "subagents" in p.parts or p.name.startswith("agent-"):
                continue
            found.append(("claude", p))

    for ag_base in (HOME / ".gemini" / "antigravity" / "brain", HOME / ".t3" / "userdata" / "providers" / "antigravity"):
        if ag_base.exists():
            for p in ag_base.rglob("transcript.jsonl"):
                full_p = p.with_name("transcript_full.jsonl")
                found.append(("antigravity", full_p if full_p.exists() else p))

    codex_root = HOME / ".codex"
    if codex_root.exists():
        for p in codex_root.rglob("rollout-*.jsonl*"):
            if "tmp" in p.relative_to(codex_root).parts:
                continue
            found.append(("codex", p))

    # Newest first (ignore files removed between rglob and stat)
    with_mtime: list[tuple[float, str, Path]] = []
    for prov, p in found:
        try:
            with_mtime.append((p.stat().st_mtime, prov, p))
        except OSError:
            continue
    with_mtime.sort(key=lambda item: item[0], reverse=True)
    return [(prov, p) for _, prov, p in with_mtime]


def _is_pkb_daily_task_session(turns: list[dict]) -> bool:
    return bool(
        turns
        and turns[0].get("role") == "user"
        and DAILY_PKB_TASK_MARKER in str(turns[0].get("content", ""))[:200]
    )


def ingest_recent(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int | None = 10,
    providers: set[str] | None = None,
    chatgpt_export_path: Path | None = DEFAULT_CHATGPT_EXPORT,
) -> dict:
    conn = connect(db_path)
    sources = discover_sources()
    if providers:
        sources = [s for s in sources if s[0] in providers]

    # Preload known source_path -> (source_mtime, session_id) to skip unchanged files before parsing
    known_by_path: dict[str, tuple[float, str]] = {}
    for r in conn.execute("SELECT source_path, source_mtime, session_id FROM sessions").fetchall():
        known_by_path[str(r["source_path"])] = (float(r["source_mtime"]), str(r["session_id"]))

    processed = 0
    written = 0
    skipped = 0
    empty = 0
    seen_session_ids: set[str] = set()

    for provider, path in sources:
        if limit is not None and processed >= limit:
            break
        path_str = str(path)
        if path_str in known_by_path:
            try:
                cur_mtime = path.stat().st_mtime
            except OSError:
                continue
            saved_mtime, saved_sid = known_by_path[path_str]
            if abs(saved_mtime - cur_mtime) < 1e-3:
                seen_session_ids.add(saved_sid)
                processed += 1
                skipped += 1
                continue
        try:
            if provider == "claude":
                meta, turns = parse_claude_session(path)
            elif provider == "antigravity":
                meta, turns = parse_antigravity_session(path)
            elif provider == "codex":
                meta, turns = parse_codex_session(path)
            else:
                continue
        except Exception:
            continue

        if len(turns) < 2 or _is_pkb_daily_task_session(turns):
            empty += 1
            continue

        sid = meta["session_id"]
        if sid in seen_session_ids:
            skipped += 1
            continue
        seen_session_ids.add(sid)

        processed += 1
        did_write = upsert_session_with_turns(conn, turns=turns, **meta)
        if did_write:
            written += 1
        else:
            skipped += 1

    include_chatgpt = (providers is None) or ("chatgpt_export" in providers)
    if include_chatgpt and chatgpt_export_path and chatgpt_export_path.exists():
        if limit is None or processed < limit:
            # Skip re-parsing the large conversations.json if already ingested and file mtime predates latest indexed_at
            cg_row = conn.execute(
                "SELECT COUNT(*) AS cnt, MAX(indexed_at) AS max_idx FROM sessions WHERE provider = 'chatgpt_export' AND source_path = ?",
                (str(chatgpt_export_path),),
            ).fetchone()
            skip_cg = False
            if cg_row and int(cg_row["cnt"]) > 0 and cg_row["max_idx"]:
                try:
                    file_dt = dt.datetime.fromtimestamp(chatgpt_export_path.stat().st_mtime, tz=dt.timezone.utc)
                    idx_dt = dt.datetime.fromisoformat(str(cg_row["max_idx"]))
                    if idx_dt.tzinfo is None:
                        idx_dt = idx_dt.replace(tzinfo=dt.timezone.utc)
                    if file_dt <= idx_dt:
                        skip_cg = True
                        processed += int(cg_row["cnt"])
                        skipped += int(cg_row["cnt"])
                except Exception:
                    skip_cg = False
            if not skip_cg:
                try:
                    for meta, turns in parse_chatgpt_export(chatgpt_export_path):
                        if limit is not None and processed >= limit:
                            break
                        sid = meta["session_id"]
                        if sid in seen_session_ids:
                            skipped += 1
                            continue
                        seen_session_ids.add(sid)
                        processed += 1
                        did_write = upsert_session_with_turns(conn, turns=turns, **meta)
                        if did_write:
                            written += 1
                        else:
                            skipped += 1
                except Exception:
                    pass

    conn.close()
    return {"processed": processed, "written": written, "skipped": skipped, "empty": empty}


def redact_all_turns(*, db_path: Path = DEFAULT_DB_PATH) -> dict:
    """Re-apply SECRET_PATTERNS to all existing raw_turns and episodes_l1 in SQLite."""
    conn = connect(db_path)
    turns_updated = 0
    eps_updated = 0
    with conn:
        for r in conn.execute("SELECT id, content FROM raw_turns").fetchall():
            old = r["content"]
            new = redact_secrets(old)
            if new != old:
                conn.execute("UPDATE raw_turns SET content = ? WHERE id = ?", (new, r["id"]))
                turns_updated += 1
        for r in conn.execute("SELECT ep_id, title, summary, keywords, project FROM episodes_l1").fetchall():
            nt = redact_secrets(r["title"])
            ns = redact_secrets(r["summary"])
            nk = redact_secrets(r["keywords"])
            if nt != r["title"] or ns != r["summary"] or nk != r["keywords"]:
                conn.execute(
                    "UPDATE episodes_l1 SET title = ?, summary = ?, keywords = ? WHERE ep_id = ?",
                    (nt, ns, nk, r["ep_id"]),
                )
                conn.execute("DELETE FROM episodes_fts WHERE ep_id = ?", (r["ep_id"],))
                conn.execute(
                    "INSERT INTO episodes_fts (ep_id, title, summary, keywords, project) VALUES (?, ?, ?, ?, ?)",
                    (r["ep_id"], nt, ns, nk, r["project"]),
                )
                eps_updated += 1
    conn.close()
    return {"raw_turns_redacted": turns_updated, "episodes_redacted": eps_updated}
