from __future__ import annotations

import argparse
import json
from pathlib import Path

from .db import DEFAULT_DB_PATH, connect
from .env import load_project_env
from .index import (
    DEFAULT_EPISODE_MODEL,
    dump_session_window,
    dump_unindexed_sessions,
    index_unprocessed,
    save_external_episodes,
)
from .ingest import ingest_recent, redact_all_turns
from .search import get_episode_turns, search_personal_context


def cmd_stats(db_path: Path) -> None:
    conn = connect(db_path)
    s_tot = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    s_idx = conn.execute("SELECT COUNT(*) FROM sessions WHERE indexed_at IS NOT NULL").fetchone()[0]
    t_tot = conn.execute("SELECT COUNT(*) FROM raw_turns").fetchone()[0]
    e_tot = conn.execute("SELECT COUNT(*) FROM episodes_l1").fetchone()[0]
    v_tot = conn.execute("SELECT COUNT(*) FROM episodes_vec").fetchone()[0]
    by_prov = conn.execute("SELECT provider, COUNT(*) AS cnt FROM sessions GROUP BY provider").fetchall()
    conn.close()
    print(
        json.dumps(
            {
                "db_path": str(db_path),
                "sessions_total": s_tot,
                "sessions_indexed": s_idx,
                "sessions_unindexed": s_tot - s_idx,
                "raw_turns": t_tot,
                "episodes_l1": e_tot,
                "episodes_vec": v_tot,
                "by_provider": {r["provider"]: r["cnt"] for r in by_prov},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = argparse.ArgumentParser(prog="pkb", description="Personal Knowledge Base CLI")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="ローカルチャットログを正規化して raw_turns に取り込む")
    p_ing.add_argument("--limit", type=int, default=None, help="取り込む最新セッション数（省略時は全件）")
    p_ing.add_argument(
        "--provider",
        action="append",
        choices=["claude", "antigravity", "codex", "chatgpt_export"],
        help="対象プロバイダ",
    )

    p_idx = sub.add_parser("index", help="未処理セッションをL1エピソード分割＋ベクトル化")
    p_idx.add_argument("--limit", type=int, default=None, help="処理するセッション数上限")
    p_idx.add_argument("--model", type=str, default=DEFAULT_EPISODE_MODEL, help="L1分割モデル（例: claude-haiku-5-5 / gemini-3.5-flash-lite）")
    p_idx.add_argument("--workers", type=int, default=5, help="並列ワーカー数")
    p_idx.add_argument("--verbose", action="store_true", help="進捗を標準エラーに出力")

    p_sch = sub.add_parser("search", help="ハイブリッド前段絞り込み → Gemini Decision 2 採点 → L3生ログ取得")
    p_sch.add_argument("query", help="検索クエリ")
    p_sch.add_argument("--top-k", type=int, default=300, help="前段絞り込み件数")
    p_sch.add_argument("--threshold", type=float, default=0.7, help="採用スコア閾値")
    p_sch.add_argument("--max-results", type=int, default=5, help="返却する最大エピソード数")

    p_ep = sub.add_parser("episode", help="特定エピソードの生ログを取得")
    p_ep.add_argument("ep_id", help="エピソードID")
    p_ep.add_argument("--turn-start", type=int, default=None)
    p_ep.add_argument("--turn-end", type=int, default=None)

    p_dump = sub.add_parser("dump-unindexed", help="未処理セッション一覧を外部エージェント分割用にJSON出力")
    p_dump.add_argument("--limit", type=int, default=10)
    p_dump.add_argument("--include-windows", action="store_true", help="各セッションのwindows本文も含める")

    p_win = sub.add_parser("dump-window", help="指定セッションの特定window本文を取得")
    p_win.add_argument("session_id", help="対象セッションID")
    p_win.add_argument("window_index", type=int, help="0始まりのwindow番号")

    p_save = sub.add_parser("save-episodes", help="外部エージェントが生成したL1 JSONをEmbedding付与して保存")
    p_save.add_argument("session_id", help="対象セッションID")
    p_save.add_argument("--json-file", type=Path, required=True, help="エピソードJSON配列ファイル")
    p_save.add_argument("--expected-turn-count", type=int, default=None, help="期待するturn_count（不一致なら拒否）")

    sub.add_parser("redact", help="既存DBの raw_turns / episodes_l1 に最新のシークレットマスクを再適用")

    sub.add_parser("stats", help="DBの統計を表示")

    args = parser.parse_args(argv)

    if args.cmd == "stats":
        cmd_stats(args.db)
        return 0
    if args.cmd == "ingest":
        res = ingest_recent(db_path=args.db, limit=args.limit, providers=set(args.provider) if args.provider else None)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "index":
        res = index_unprocessed(
            db_path=args.db,
            episode_model=args.model,
            limit=args.limit,
            workers=args.workers,
            verbose=args.verbose,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "search":
        res = search_personal_context(
            args.query,
            db_path=args.db,
            top_k=args.top_k,
            threshold=args.threshold,
            max_results=args.max_results,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "episode":
        res = get_episode_turns(
            args.ep_id,
            db_path=args.db,
            turn_start=args.turn_start,
            turn_end=args.turn_end,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "dump-unindexed":
        res = dump_unindexed_sessions(
            db_path=args.db,
            limit=args.limit,
            include_windows=args.include_windows,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "dump-window":
        res = dump_session_window(args.session_id, args.window_index, db_path=args.db)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "save-episodes":
        eps = json.loads(args.json_file.read_text(encoding="utf-8-sig"))
        res = save_external_episodes(
            args.session_id,
            eps,
            db_path=args.db,
            expected_turn_count=args.expected_turn_count,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "redact":
        res = redact_all_turns(db_path=args.db)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
