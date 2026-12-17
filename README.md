# personal-knowledge-base

複数モデル（Claude Code / Codex / Antigravity / ChatGPT Export）のチャットログから、生ログを正本として保持しつつ、段階的開示（FTS5＋ベクトル前段絞り込み → Gemini Decision 2 並列採点 → 一次ログ返却）で検索できるローカル個人ナレッジベース。

詳細な設計思想・アーキテクチャ・実装上の罠と再現ガイドは [DESIGN.md](./DESIGN.md) を参照してください。

## 環境変数（`.env`）

プロジェクト直下の `.env`（`.gitignore` 済み）または環境変数に設定する。

```env
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...
```

## 基本コマンド

```powershell
# 1. 全ログの取り込み（正規化・マスク・raw_turns保存、冪等）
.\.venv\Scripts\python.exe -m pkb.cli ingest

# 2. L1エピソード分割（Claude Haiku 5.5・ウィンドウ分割）＋FTS5＋Gemini Embedding 登録
.\.venv\Scripts\python.exe -m pkb.cli index --workers 5 --verbose

# 3. 検索（FTS5＋Vec前段絞り込み → Gemini Decision 2 採点 → L3生ログ取得）
.\.venv\Scripts\python.exe -m pkb.cli search "検索クエリ"

# 4. 状態確認
.\.venv\Scripts\python.exe -m pkb.cli stats

# 5. MCPサーバー起動（stdio、T3 Code から自動起動される）
.\.venv\Scripts\python.exe -m pkb.mcp_server
```
