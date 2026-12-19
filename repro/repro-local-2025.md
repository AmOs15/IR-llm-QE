# 過去実験の再現（exp/repro-local-2025）

作成: 2026-12-20。本番実験で PC がふさがっているため、実行はあとで行う。

## このブランチの位置づけ

- **実験専用のブランチ。main にはマージしない。**
- ここで main 側に直すべき点が見つかった場合は、main から別ブランチを切って直し、main にマージする。このブランチには持ち込まない。
- main（`f8bd7f5`）からの変更点は次の 3 つだけ。パイプライン本体（Ollama、パース、リトライ、評価）は main のまま使う。
  - `src/prompt.py` の末尾: 再現用のプロンプト 4 つを `PROMPTS` に追加した（既存のプロンプトは変えていない）
  - `scripts/run_repro_local.sh`: 再現条件で回すスクリプト（`run_main.sh` を元にした）
  - `repro/repro-local-2025.md`: このファイル

## 何をしたいか

2025 年の実験では、**プロンプトによって検索性能に差が出ていた**。
Simple（Zero-shot）と CoT AGR の比較で、`reports/1129/summary.md` によると Expansion の R@100 は Simple 0.7469、AGR 0.8025 だった。
ところが、今の main の実験（E1, `simple` と `cot_agr`）ではこの差が再現できていない。

考えられる原因は次の 3 つ。

1. LLM の temperature の違い
2. BM25 パラメータの違い（2025 年は k1=1.2, b=0.75、main は公式の 0.9 / 0.4）
3. **旧 PC にコミットされていない変更があり、研究コード（特にプロンプトと生成の設定）が違っていた**

3 について、旧 PC（2025 年の結果を出した PC）のローカル差分を `archive/other-pc-local-changes` に退避した。そこから次の 4 つの条件をこのブランチに持ってきた。これらを main の実験条件に当てはめて回し、どの条件が差を生むのかを切り分けたい。

| 条件 | 旧 PC のローカル差分 | main の既定 |
|---|---|---|
| temperature | **0.3**（`do_sample=True`） | 1.0 |
| max_new_tokens | **16384** | 2048 |
| reasoning effort | **low**（※ 下の注意 1） | 送らない（モデル任せ） |
| プロンプト | **新しい文面の Simple / AGR**（`simple_local`, `cot_agr_local`） | `simple` / `cot_agr`（XML タグ形式。2025-12-16 版） |

## 調べて分かった背景（2026-12-20）

### ローカル差分の中身

- `archive/other-pc-local-changes` の `5e7b636` は、`5ad1bb2`（2025-12-16「定性分析用」）から分岐している。追加されたのは `src/src/*` だけだった。
- `src/src/*` のほとんどは `5ad1bb2` の `src/*` と同じ。違うのは次の部分。
  - `prompt.py`: Simple / AGR / 仮想解答の文面を全面的に書き換え。共通制約も「各語に 0〜3 語」「8〜24 語程度」「英字のみの語は原則出さない」「引用符の中の句は保護する」などに変わり、末尾に `Reasoning: low` がついた
  - `03_gpt_expand.py`: `temperature=0.3, do_sample=True`、`max_new_tokens` を 2048 から 16384 に、`MAX_RETRIES=10`、失敗したときの戻り値を元のクエリに（ただし呼び出し側は結局スキップする）、選択中のプロンプトを AGR から Simple に切り替え
  - `05_expand_only_by_vllm.py`（新規）: vLLM でまとめて拡張だけを行う。temperature=0.4, max_tokens=16384
  - `03_baseline.py`: コメントアウトされた 1 行だけ（実害なし）

### 重要: 11/29 の結果はローカル差分の設定で出したものではない

`reports/1129/experiment-5.json` の実行時刻は 2025-11-27 22:34 で、`max_retries: 3`、BM25 は 1.2 / 0.75。
この時点のコミット（`108ca5f`, 2025-11-27 04:02）の `03_gpt_expand.py` は次の設定だった。

- プロンプト: `LLM_SYSTEM_PROMPT`（「日本語クエリ拡張の類似語ジェネレータ」）と `AGR_REASONING_SYSTEM_PROMPT`（コメントアウトを付け替えて切り替える方式）
- `max_new_tokens=2048`、temperature は指定なし（generation_config の既定で 1.0）、リトライ 3 回

ローカル差分の `MAX_RETRIES=10`・T=0.3・16384 はこれと合わない。12-16 より**後**の試行の状態と考えられる。

まとめると、2025 年の「プロンプトで差が出た」結果のもとになり得る候補は 2 つある。

| 候補 | プロンプト | T | max_new_tokens | effort | 根拠 |
|---|---|---|---|---|---|
| (A) 11/29 レポート | `zs_1127` / `agr_1127` | 1.0 | 2048 | 送らない（template の既定 medium） | 実行時刻・max_retries とコミットが一致 |
| (B) 旧 PC のローカル差分 | `simple_local` / `cot_agr_local` | 0.3 | 16384 | `Reasoning: low`（文中） | 12-16 以降のコミットされていない状態。どの結果に対応するかは不明 |

main の `simple` / `cot_agr` は **(A) とも (B) とも違う文面**（12-16 にまとめた XML タグ版）。
これだけでも再現しない理由として十分あり得る。そのため、ユーザーが指定した (B) に加えて、(A) のプロンプトも `zs_1127` / `agr_1127` として登録した。
`zs_1127` と `agr_1127` は main の `prompt.py` 末尾の「過去のプロンプト」と同じもので、`108ca5f` の文面と一字一句同じであることを確認した。

### 追加したプロンプト（`src/prompt.py` 末尾）

| 名前 | 中身 |
|---|---|
| `simple_local` | ローカル差分の `PROMPT_SIMPLE_TEMPLATE` |
| `cot_agr_local` | ローカル差分の `PROMPT_COT_AGR_TEMPLATE` |
| `zs_1127` | 11/27 の Zero-shot（`LLM_SYSTEM_PROMPT`） |
| `agr_1127` | 11/27 の AGR（`AGR_REASONING_SYSTEM_PROMPT`） |

4 つとも、archive の文字列と完全に一致することを確認した（python で `==`）。

## 回し方

```bash
# (B) ローカル差分の条件: simple_local / cot_agr_local, T=0.3, 16384, effort low, BM25 は main の値
scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev

# 条件を 1 つずつ戻して切り分ける（環境変数で上書き）
TEMP=1.0          scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev
MAXTOK=2048       scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev
EFFORT=none       scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev
K1=1.2 B=0.75     scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev

# (A) 11/29 の条件
PROMPTS="zs_1127 agr_1127" TEMP=1.0 MAXTOK=2048 EFFORT=none K1=1.2 B=0.75 \
  scripts/run_repro_local.sh gpt-oss:20b 42 results/repro miracl-ja-dev

# 最初は件数を絞ったスモークテスト（パース失敗・打ち切りの率を見る）
uv run python src/03_gpt_expand.py --prompt cot_agr_local --backend ollama --seed 42 \
  --temperature 0.3 --max-new-tokens 16384 --reasoning-effort low --limit 20 --run-name smoke_repro
```

- 実行名には条件（`T…_tok…_eff…_r…_k…b…`）が入る。条件の違う実行が同じ台帳を共有することはない。
- 同じコマンドをもう一度実行すれば、評価済みの実行は飛ばし、途中のものは再開する（`run_main.sh` と同じ動き）。
- リトライ回数は既定で 3 回（main と同じ）。ローカル差分は 10 回だったので、揃えたいときは `RETRIES=10`。

### 優先順位（案）

1. スモークテスト（`--limit 20`）を `simple_local`・`cot_agr_local`・`zs_1127`・`agr_1127` で行い、パース失敗率と `truncated` を確認する
2. (A) 11/29 の条件で Simple と AGR の差が出るかを見る。**出れば原因はプロンプトの文面**
3. (B) ローカル差分の条件で同じことを見る
4. 差が出た条件から、T / tokens / effort / BM25 を 1 つずつ main の値に戻して、効いている要因を特定する
5. seed を 42 / 43 / 44 にして、seed 間のばらつきより大きい差かどうかを確かめる（`compare_prompts.py`）

## 注意（結果を読むときに効く点）

1. **2025 年の reasoning effort は、実際には low になっていなかった可能性がある。**
   2025 年は transformers の pipeline で、`Reasoning: low` は system prompt の**本文に書いてあっただけ**だった。
   gpt-oss の chat template は system メッセージを developer の指示文として入れ、推論の深さは template の引数 `reasoning_effort`（既定 medium）で決まる。そのため、2025 年に効いていたのは medium だった可能性がある（要確認）。
   このブランチの既定は、指示どおり `--reasoning-effort low`（Ollama の API の引数として送るので確実に効く）。`EFFORT=medium` / `EFFORT=none` との比較もしておくとよい。
2. **max_new_tokens 16384 と Ollama の context 長。** context（`num_ctx`）が 16384 より小さいと、指定どおりに生成されない。最初に台帳の `truncated` と `completion_tokens` を確認すること。
3. **`{input_query}` が置換されずに残る。** `simple_local` / `cot_agr_local` の末尾には「入力クエリ:\n{input_query}」が文字どおり残る（当時のまま。クエリ自体は user メッセージで渡す）。main では `3543c4e` で削除済み。再現のためにわざと残している。
4. **AGR 系で `[Step 1: ANALYZE]` が先に拾われる問題。** `agr_1127` は「思考過程を書いてから `assistantfinal` の行、次に配列」という出力を求める。2025 年のコードは `assistantfinal` で分割してからパースしていた。
   main の Ollama バックエンドでは final チャネルだけが content に入るが、もしモデルが content に思考過程を書くと、main のパーサが最初の `[...]`（`[Step 1: ANALYZE]` など）を拾って失敗し、リトライになる。そうなると AGR 系だけ失敗率が上がりかねない。スモークテストで確認すること。
5. **失敗したクエリの扱い。** 2025 年も main も、失敗したクエリは自前の評価から外す（成功したクエリだけの平均）。プロンプトごとに失敗率が違うと平均がずれる。比べるときは `trec_eval -c`（全 860 件が分母）の値を使う。
6. **実行環境の違い。** 2025 年は transformers（RTX, MXFP4）、main は Ollama（Mac）。同じ設定でも出力の分布が完全に同じになるとは限らない。

## 関連

- 退避ブランチ: `archive/other-pc-local-changes`（`5e7b636`）
- 11/29 の結果: `reports/1129/`
- 11/29 の時点のコード: `108ca5f`（`03_gpt_expand.py`）
- プロンプトを `prompt.py` にまとめたコミット: `7ccc369`（2025-12-16）
