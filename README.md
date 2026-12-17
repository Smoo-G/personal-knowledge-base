# personal-knowledge-base

複数 AI ツール（Claude Code / Codex / Antigravity / ChatGPT Export）のローカル会話ログを横断検索できる、**生ログ正本（L3）＋段階的開示**型のローカル個人ナレッジベースです。

過去の試行錯誤・環境制約・設計判断・実測結果を、Web 検索と並列または設計経緯の確認時に MCP ツール経由でオンデマンドに参照できます。

> アーキテクチャの詳細・パラメータ根拠・実装上の罠と再現ガイドは [DESIGN.md](./DESIGN.md) を参照してください。
> 1枚図解は [architecture.html](./architecture.html) をブラウザで開くと FHD 1画面で確認できます。

---

## 主な特徴

- **生ログ正本（L3）と派生物の分離**: 正規化した会話ログ（`raw_turns`）を SQLite 単一ファイルに正本として保持し、話題ごとの軽量目次（L1）とベクトルはいつでも再生成可能
- **3段検索パイプライン**:
  1. **前段絞り込み**: SQLite FTS5（日本語トークン分割＋2文字 `LIKE` 補助）× Gemini Embedding のハイブリッド RRF で最大 300件を抽出
  2. **一括多軸採点**: Gemini Decision 2（出力 $0・高速・非生成）で「失敗・撤退」「決定・制約」「具体的発見」の3軸を採点し、スコア `0.7` 以上を採用
  3. **段階的開示**: 採用エピソードに対応する無改変の一次ログを日付・経過日数（`days_ago`）つきで返却
- **高速・冪等な日次差分更新**: パース前の mtime スキップ＋内容不変時の保護により、数百セッション規模でも数秒で差分のみを取り込み
- **MCP サーバー標準搭載**: `search_personal_context` と `get_episode_turns` の2ツールで、Claude Code / Codex / Antigravity 等から横断利用可能

---

## 全体構成

```mermaid
flowchart LR
    LOGS["ローカル会話ログ<br/>Claude / Codex / Antigravity / ChatGPT"]
    ING["pkb ingest<br/>正規化・マスク・差分判定"]
    IDX["pkb index / 日次エージェント<br/>L1エピソード分割 + Embedding"]
    DB[("SQLite 単一ファイル<br/>raw_turns / episodes_l1+FTS5 / episodes_vec")]
    MCP["MCP Server<br/>FTS5+Vec(300件) → Decision 2 → 生ログ返却"]
    AGENT["AI エージェント"]

    LOGS --> ING --> DB
    DB --> IDX --> DB
    AGENT <--> MCP <--> DB
```

---

## セットアップ

### 必要環境
- Python 3.11 以上
- Gemini API キー（Embedding・Decision 2 採点・L1 分割用）
- （任意）Anthropic API キー（Claude API 経由で L1 分割を行う場合）

### インストール

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
```

### 環境変数（`.env`）

プロジェクト直下に `.env`（`.gitignore` 済み）を作成します。

```env
GEMINI_API_KEY=your_gemini_api_key
# Optional: Claude API 経由で index を実行する場合
ANTHROPIC_API_KEY=your_anthropic_api_key
# Optional: ChatGPT conversations.json のパスを指定する場合
PKB_CHATGPT_EXPORT=C:\path\to\conversations.json
```

---

## 使い方

### 基本コマンド

```powershell
# 1. ローカルログの差分取り込み（正規化・シークレットマスク・raw_turns 保存）
.\.venv\Scripts\python.exe -m pkb.cli ingest

# 2. L1 エピソード分割＋FTS5＋Gemini Embedding 登録（API 経由で一括処理）
.\.venv\Scripts\python.exe -m pkb.cli index --model gemini-3.5-flash-lite --workers 5 --verbose

# 3. 検索テスト（ハイブリッド前段絞り込み → Decision 2 採点 → 一次ログ取得）
.\.venv\Scripts\python.exe -m pkb.cli search "検索クエリ"

# 4. DB 統計確認
.\.venv\Scripts\python.exe -m pkb.cli stats

# 5. 既存 DB のシークレット再マスク
.\.venv\Scripts\python.exe -m pkb.cli redact
```

### サブスク枠エージェントによる日次差分更新

API 課金を抑えて日次差分だけ処理する場合は、以下の CLI を組み合わせて外部エージェントから分割・保存できます。

```powershell
# 未処理セッション一覧（軽量メタデータのみ・古い順）
.\.venv\Scripts\python.exe -m pkb.cli dump-unindexed --limit 5

# 1 window ずつ本文を取得（出力上限に収まるサイズに分割済み）
.\.venv\Scripts\python.exe -m pkb.cli dump-window "<session_id>" 0

# 全 window 分をまとめた JSON を検証・Embedding 付与して保存
.\.venv\Scripts\python.exe -m pkb.cli save-episodes "<session_id>" --json-file data/tmp_eps.json --expected-turn-count 44
```

### MCP サーバー起動

stdio トランスポートで起動します（T3 Code / Claude Code 等の MCP 設定から呼び出します）。

```powershell
.\.venv\Scripts\python.exe -m pkb.mcp_server
```

---

## ドキュメント

- [DESIGN.md](./DESIGN.md): 設計思想、パラメータ根拠（`top_k=300` 等）、データ構造、実運用で踏んだ罠と対策、他環境での再現チェックリスト
- [architecture.html](./architecture.html): 書き込み／検索パイプラインの1枚図解（スタンドアロン HTML）

## License

[MIT](./LICENSE)
