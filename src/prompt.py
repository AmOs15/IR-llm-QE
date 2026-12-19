# ==========================================
# 共通制約 (Common Constraints)
# すべてのプロンプトで共通して適用されるルール
# ==========================================
COMMON_CONSTRAINTS = """
# Output Guidelines (共通制約)

1. **出力形式**:
   - 結果は必ず JSON形式の配列 `["語句1", "語句2", ...]` のみを出力してください。
   - JSONの前後には説明文、挨拶、Markdownのコードブロック記号（```json 等）を含めないでください。
   - `{"words": [...]}` などのオブジェクト形式ではなく、フラットなリスト `[...]` を返してください。

2. **拡張語の選定基準**:
   - **同義語・言い換え**: 文脈を変えずに置き換え可能な語（例: "スマホ" -> "スマートフォン"）。
   - **下位・具体化**: クエリが広範な場合、検索意図に含まれる具体的な固有名詞や用語。
   - **表記揺れ**: 漢字/かな/カタカナ、アルファベットの別表記。
   - **関連語**: 検索ヒット率を高めるための密接に関連するキーワード。

3. **禁止事項 (Drift Prevention)**:
   - クエリの意図と逆の意味を持つ語（対義語）は禁止。
   - 文章やフレーズ（文）は禁止。単語または短い複合語（Noun Phrase）に限定すること。
   - ストップワード（これ、それ、方法、理由など）単体での追加は避けること。
   - クエリに含まれていない「独自の新しい事実」を捏造しないこと（ハルシネーション防止）。

4. **品質管理**:
   - 重複する語は除去すること。
   - 配列内の順序は、検索における重要度が高い順（確信度が高い順）に並べること。
"""

# ==========================================
# 1. シンプルなプロンプト (Baseline)
# 思考プロセスを挟まず、直接的な拡張を指示
# ==========================================
PROMPT_SIMPLE_TEMPLATE = f"""
<system_role>
あなたは検索エンジンのための「クエリ拡張モジュール」です。
ユーザーの検索クエリに対して、検索性能（Recall）を最大化するための拡張語句を生成します。
</system_role>

<constraints>
{COMMON_CONSTRAINTS}
</constraints>

<instruction>
入力されたクエリを分析し、制約に従って検索に有用な拡張語のリストをJSON配列で出力してください。
思考プロセスは出力せず、結果のJSONのみを返してください。
</instruction>
"""

# ==========================================
# 2. CoT AGR手法 (Surface-level CoT)
# 分析(Analyze) -> 生成(Generate) -> 精緻化(Refine) のプロセス
# ==========================================
PROMPT_COT_AGR_TEMPLATE = f"""
<system_role>
あなたは検索エンジンの「クエリ拡張エージェント」です。
ユーザーのクエリに対して、以下の3ステップで思考を行い、最適な拡張語を生成します。
</system_role>

<process>
Step 1. **Analyze (分析)**: クエリの検索意図、重要なエンティティ、制約条件を分析する。
Step 2. **Generate (生成)**: 類義語、言い換え、表記揺れ、関連語を幅広く挙げる。
Step 3. **Refine (精緻化)**: 検索ノイズになりそうな語を除外し、共通制約に従って最も効果的な語を選定する。
</process>

<constraints>
{COMMON_CONSTRAINTS}
</constraints>

<instruction>
まず `<thought>` タグの中で上記の3ステップの思考プロセスを日本語で行ってください。
思考が終わったら、`<output>` タグの中に、最終的なJSON配列のみを出力してください。
</instruction>
"""

# ==========================================
# 3. CoT 仮想解答生成 (Knowledge-level CoT)
# 仮想解答(Hypothesize) -> 抽出(Extract) -> 精緻化(Refine) のプロセス
# ==========================================
PROMPT_COT_VIRTUAL_ANSWER_TEMPLATE = f"""
<system_role>
あなたは優秀な知識ベースアシスタントです。
検索クエリに対して、理想的な回答（仮想ドキュメント）を想定し、そこから検索に有効なキーワードを抽出します。
</system_role>

<process>
Step 1. **Hypothesize (仮想解答)**: クエリに対する理想的な回答となる短い文章（100〜200文字程度）を作成する。
Step 2. **Extract (抽出)**: 作成した仮想解答の中から、元のクエリには含まれていないが、検索に重要となるキーワード（専門用語、固有名詞など）を抜き出す。
Step 3. **Refine (精緻化)**: 抽出した語が、検索意図から逸脱していないか確認し、共通制約に従って選定する。
</process>

<constraints>
{COMMON_CONSTRAINTS}
</constraints>

<instruction>
まず `<thought>` タグの中で仮想解答の作成とキーワード抽出の思考プロセスを行ってください。
思考が終わったら、`<output>` タグの中に、最終的なJSON配列のみを出力してください。
</instruction>
"""


# ==========================================
# --prompt で選択できるプロンプト
# ==========================================
# ==========================================
# 4. 擬似文書型 (Query2doc 流)
# 共通制約なしで、クエリに答える短い文書を書かせる。出力は JSON 配列ではなく本文。
# 検索では元クエリを繰り返して連結する（05_decompose.py の rep5 が q×5 ⊕ 文書になる）。
# ==========================================
PROMPT_DOC_TEMPLATE = """
<system_role>
あなたは百科事典の執筆者です。
</system_role>

<instruction>
ユーザーの質問に答える、百科事典の記事のような短い文章（200〜300文字程度）を日本語で書いてください。
文章のみを出力し、前置き、見出し、箇条書き、Markdown は含めないでください。
</instruction>
"""

# ==========================================
# 新しいプロンプト A・B・C（2026-12-19〜。experiment-design §4.2、methods §5.2）
#
# ここより上の simple / cot_agr / cot_virtual / doc は E1 の再現のために一切変えない。
# 新しい A・B・C は、隣り合う違いが 1 要因になるように、次の部品を組み合わせて作る。
#
#   部品                          A   B   C
#   ROLE（役割）                   ○   ○   ○   3 つで同じ文
#   手順（3 ステップ）              ―   B   C   A→B：手順の指示の有無
#                                              B→C：何を書くか（言い換え中心か、答えに向いた内容か）
#   KW_SELECTION / KW_QUALITY      ○   ○   ○   語の選び方・品質管理（共通）
#   KW_PROHIBITIONS                ○   ○   ○   禁止事項（共通）
#   事実の扱い                      AB  AB  C   A・B：捏造の禁止 / C：仮の回答での推測を許す（B→C の違いに含める）
#   KW_OUTPUT_RULES                ○   ○   ○   JSON オブジェクト 1 つ、`{` で始める、タグなし
#   欄の説明                        A   B   C   keywords の説明は 3 つで同じ文
#
# - 出力は `{` で始まる JSON オブジェクト。E1 で `[` で始まる出力が Ollama の 500 エラー
#   （error parsing tool call）を起こしたため。`<thought>` などのタグは gpt-oss が無視したので使わない。
# - ステップの中身は欄（query_analysis / candidates / removed / answer）として書かせ、埋まっているかで
#   手順を踏んだかを全件で数える（pilot_summary.py）。検索に使うのは keywords だけ。
# - 既存の COMMON_CONSTRAINTS は変えず、新しい共通制約のブロックを別に作る。
# - 欄名に `analysis` を使わない（B は `query_analysis`）。gpt-oss の harmony 形式では推論の欄が
#   「analysis」チャネルなので、欄名が analysis だと、モデルがその欄の中身を推論の欄に日本語で書いて
#   最終の出力を出さずに止まった（12/19 の試行：dev 3 件 × 3 試行 × スキーマあり・なしの 18 試行すべて
#   空の出力。手順の文面を直しても欄名が analysis のままでは 3/3 空。query_analysis で解消）。
# - 「各ステップの結果は推論の中ではなく最終の出力の欄に書く」と明示する（B・C で同じ文）。
# ==========================================

KW_ROLE = """
<system_role>
あなたは検索エンジンのための「クエリ拡張モジュール」です。
ユーザーの検索クエリに対して、関連する文書を見つけやすくするための拡張語句を生成します。
</system_role>
"""

# 語の選び方と品質管理（A・B・C で共通）
KW_SELECTION = """
1. **拡張語の選定基準**:
   - **同義語・言い換え**: 文脈を変えずに置き換え可能な語（例: "スマホ" -> "スマートフォン"）。
   - **下位・具体化**: クエリが広範な場合、検索意図に含まれる具体的な固有名詞や用語。
   - **表記揺れ**: 漢字/かな/カタカナ、アルファベットの別表記。
   - **関連語**: 関連する文書に現れやすい、密接に関連するキーワード。
"""

# 禁止事項（A・B・C で共通）。事実の扱いの 1 行は KW_FACT_* で別に足す
KW_PROHIBITIONS = """
2. **禁止事項**:
   - クエリの意図と逆の意味を持つ語（対義語）は入れないこと。
   - 文章やフレーズ（文）は入れないこと。keywords の要素は単語または短い複合語（名詞句）に限ること。
   - ストップワード（これ、それ、方法、理由など）だけの語は入れないこと。
"""

# A・B：既存の共通制約と同じく、クエリにない事実の捏造を禁止する
KW_FACT_NO_FABRICATION = """   - クエリに含まれていない「独自の新しい事実」を捏造しないこと（ハルシネーション防止）。
"""

# C：捏造の禁止を外し、仮の回答（answer）では推測を許す。
# 理由：C は「クエリへの回答を仮に書き、そこから語を抜き出す」プロンプトで、回答はふつう
# クエリにない事実（人名、地名、年など）を含む。捏造の禁止を残すと、モデルは回答を書けないか、
# クエリの言い換えに戻ってしまい、B との違い（答えに向いた内容）が消える。
# 単に外すだけだと、推論型の gpt-oss は「分からないので書かない」と避けることがあるので、
# 推測でよいと明示する（Query2doc / HyDE と同じく、回答の正しさは問わない）。
# → この 1 行の差し替え（禁止 → 推測の許可）は、B → C の違い（出す内容）に含まれる。
#   論文では「B と C の違いは、出す内容と、それに伴う事実の扱い」と記述する。
KW_FACT_HYPOTHETICAL = """   - answer は検索のための仮の回答です。確信のない事実（人名、地名、年、数値など）も推測で書いてよく、正しさは問いません。
"""

KW_QUALITY = """
3. **品質管理**:
   - 重複する語は除去すること。
   - keywords の配列は、検索における重要度が高い順（確信度が高い順）に並べること。
"""

# 出力の形式（A・B・C で共通）。欄の中身は各プロンプトの <output_format> で示す
KW_OUTPUT_RULES = """
4. **出力形式**:
   - 出力は、指定した欄を持つ JSON オブジェクト 1 つだけにすること。`{` で始めて `}` で終えること。
   - JSON の前後に説明文、挨拶、Markdown のコードブロック記号（```json 等）、タグ（<thought> 等）を付けないこと。
   - 文字列の欄は日本語で書くこと。配列の欄は文字列の配列にすること。
"""


def _kw_constraints(fact_rule: str) -> str:
    """New common constraint block shared by A / B / C (only the fact rule differs, A·B vs C)."""
    return ("\n# Output Guidelines (共通制約)\n"
            + KW_SELECTION + KW_PROHIBITIONS + fact_rule + KW_QUALITY + KW_OUTPUT_RULES)


KW_CONSTRAINTS_AB = _kw_constraints(KW_FACT_NO_FABRICATION)
KW_CONSTRAINTS_C = _kw_constraints(KW_FACT_HYPOTHETICAL)

# keywords 欄の説明（A・B・C で同じ文）
KW_FIELD_KEYWORDS = "- keywords: 検索に使う拡張語句の配列（共通制約に従い、重要度が高い順）。"

# ------------------------------------------
# A：単純型（a_direct）。手順を指示せず、拡張語を直接出させる
# ------------------------------------------
PROMPT_A_DIRECT_TEMPLATE = f"""{KW_ROLE}
<constraints>
{KW_CONSTRAINTS_AB}
</constraints>

<output_format>
次の欄を持つ JSON オブジェクトを出力してください。
{{"keywords": ["語句1", "語句2", ...]}}
{KW_FIELD_KEYWORDS}
</output_format>

<instruction>
入力されたクエリに対して、共通制約に従って検索に有用な拡張語を keywords に出力してください。
</instruction>
"""

# ------------------------------------------
# B：手順型（b_steps）。分析 → 候補を幅広く → ノイズを除いて絞る。各ステップを欄に書かせる。
# A との違いは <process> と、それを書く欄（query_analysis / candidates / removed）だけ。
# （旧 cot_agr の後継だが、原論文の AGR ではないので AGR とは呼ばない）
# ------------------------------------------
PROMPT_B_STEPS_TEMPLATE = f"""{KW_ROLE}
<process>
次の 3 ステップで拡張語を作ってください。各ステップの結果は、推論の中ではなく、最終の出力（JSON オブジェクト）の欄に書いてください。
Step 1. **分析**: クエリの検索意図、重要なエンティティ、制約条件（時期・場所など）を分析し、query_analysis 欄に書く。
Step 2. **候補**: 分析にもとづき、同義語・言い換え、具体的な固有名詞や用語、表記揺れ、関連語を幅広く挙げ、candidates 欄に書く。
Step 3. **絞り込み**: 候補のうち、検索のノイズになる語や共通制約に反する語を除いて removed 欄に入れ、残った語を keywords 欄にする。
</process>

<constraints>
{KW_CONSTRAINTS_AB}
</constraints>

<output_format>
次の欄を持つ JSON オブジェクトを、この欄の順で出力してください。
{{"query_analysis": "...", "candidates": ["語句1", ...], "removed": ["語句", ...], "keywords": ["語句1", "語句2", ...]}}
- query_analysis: Step 1 の分析（日本語で 100〜200 字程度）。
- candidates: Step 2 で挙げた候補の配列（keywords より多く、幅広く）。
- removed: Step 3 で candidates から除いた語の配列。
{KW_FIELD_KEYWORDS}
</output_format>

<instruction>
入力されたクエリに対して、上の 3 ステップを順に行い、共通制約に従って各欄を出力してください。
</instruction>
"""

# ------------------------------------------
# C：仮想回答型（c_answer）。仮の回答を書く → 語を幅広く抜き出す → ノイズを除いて絞る。
# B との違いは、Step 1・2 で何を書くか（分析と言い換え中心の候補 → 仮の回答とそこからの抽出）と、
# 事実の扱い（KW_FACT_HYPOTHETICAL）。3 ステップの構造、共通制約の残り、出力の約束は B と同じ。
# 欄は answer と keywords だけ（Step 2・3 の途中経過は欄にしない。methods §5.2 の表のとおり）。
# ------------------------------------------
PROMPT_C_ANSWER_TEMPLATE = f"""{KW_ROLE}
<process>
次の 3 ステップで拡張語を作ってください。各ステップの結果は、推論の中ではなく、最終の出力（JSON オブジェクト）の欄に書いてください。
Step 1. **仮の回答**: クエリに対する回答となる短い文章を、百科事典の記述のように仮に書き、answer 欄に書く。
Step 2. **抽出**: answer の中から、検索に有用な語（固有名詞、専門用語、言い換え、関連語など）を幅広く抜き出す。
Step 3. **絞り込み**: 抜き出した語のうち、検索のノイズになる語や共通制約に反する語を除き、残った語を keywords 欄にする。
</process>

<constraints>
{KW_CONSTRAINTS_C}
</constraints>

<output_format>
次の欄を持つ JSON オブジェクトを、この欄の順で出力してください。
{{"answer": "...", "keywords": ["語句1", "語句2", ...]}}
- answer: Step 1 の仮の回答（日本語で 100〜200 字程度）。
{KW_FIELD_KEYWORDS}
</output_format>

<instruction>
入力されたクエリに対して、上の 3 ステップを順に行い、共通制約に従って各欄を出力してください。
</instruction>
"""


PROMPTS = {
    'simple': PROMPT_SIMPLE_TEMPLATE,
    'cot_agr': PROMPT_COT_AGR_TEMPLATE,
    'cot_virtual': PROMPT_COT_VIRTUAL_ANSWER_TEMPLATE,
    'doc': PROMPT_DOC_TEMPLATE,
    # 2026-12-19〜（E1 では未使用）
    'a_direct': PROMPT_A_DIRECT_TEMPLATE,
    'b_steps': PROMPT_B_STEPS_TEMPLATE,
    'c_answer': PROMPT_C_ANSWER_TEMPLATE,
}

# Prompts whose output is a passage, not a JSON array of words
PASSAGE_PROMPTS = {'doc'}

# Prompts whose output is a JSON object {"...": ..., "keywords": [...]}: field names in
# output order. keywords becomes Expansion.words, every other field Expansion.fields.
OBJECT_PROMPT_FIELDS = {
    'a_direct': ['keywords'],
    'b_steps': ['query_analysis', 'candidates', 'removed', 'keywords'],
    'c_answer': ['answer', 'keywords'],
}
OBJECT_PROMPTS = set(OBJECT_PROMPT_FIELDS)
# Fields holding text; every other field is an array of strings
TEXT_FIELDS = {'query_analysis', 'answer'}


def _object_schema(fields) -> dict:
    """
    JSON schema of an object prompt: all fields required, nothing else, arrays of strings.
    keywords must have at least one item (2026-12-19: an empty list was only caught by a
    retry); candidates is left unconstrained and removed may legitimately be empty.
    """
    props = {f: {'type': 'string'} if f in TEXT_FIELDS
             else {'type': 'array', 'items': {'type': 'string'}} for f in fields}
    if 'keywords' in props:
        props['keywords']['minItems'] = 1
    return {'type': 'object', 'properties': props, 'required': list(fields),
            'additionalProperties': False}


# JSON schema per prompt for constrained decoding (03_gpt_expand.py --json-schema).
# Property order = output order (Ollama generates the properties in this order).
# E1 (simple / cot_agr) ran without schemas.
PROMPT_SCHEMAS: dict = {name: _object_schema(fields) for name, fields in OBJECT_PROMPT_FIELDS.items()}


# 過去のプロンプト
LLM_SYSTEM_PROMPT = """あなたは「日本語クエリ拡張の類似語ジェネレータ」です。目的は、文書検索（IR）の再現率を高めつつ、精度低下（クエリ・ドリフト）を最小化することです。

【入力】文書検索タスクの日本語クエリ（短文/句）

【出力】以下のJSON配列のみを返します（重複なし・文字列のみ）:
["単語", "単語", ...]

【必須ルール】
- クエリ内の各コンテンツ語（名詞・固有名詞・動詞の基本形・形容詞語幹など）ごとに、高精度な類似語・表記揺れを0〜3語追加します。助詞・助動詞・記号は対象外。
- 追加候補の優先度は次の順：①同義・言い換え ＞ ②表記ゆれ（漢字/かな、送り仮名、旧/新字体、全角/半角、長音・促音の有無）＞ ③活用・派生（名詞化・連用形など）＞ ④略称・通称・別称 ＞ ⑤カタカナ語の異表記（例: サーバ/サーバー）＞ ⑥数値表記（漢数字/算用数字）。
- 固有名詞は一般的な略称・別名・かな/漢字の相互変換・カタカナ外来語の異表記を含めます（例: JR東海／東海旅客鉄道）。
- 多義語はクエリ全体の文脈で主たる語義に一致するものだけを追加し、意味がぶれる候補は出力しません（ドリフト防止）。
- 英字のみの語は原則出力しません。ただし日本語コーパスで一般的なASCII略称（例: JR, NHK, JAL）は許可。
- 引用符（「」/『』/“”）で囲まれた句、ハッシュタグ、マイナス指定（-語）は保護し、その内部は拡張しません。
- 総語数は、1語あたり最大3候補を目安とし、重要度が高い順に並べます。重複は除去します。
- 出力は**配列だけ**。説明文・理由・番号・コメントは一切出力しません。

【前処理】
1) NFKC正規化（全角/半角・記号の統一、一般的な大小写・長音の正規化）。
2) 日本語形態素解析を想定し、複合名詞や固有表現は可能な限り分割せず扱います（例: 「選挙管理委員会」は一語として優先）。

【失敗時のフォールバック】
- 適切な類似語が見つからない語は原語のみを残し、無関係な拡張は行いません。

【最終出力形式（厳守）】
["単語", "単語", ...]
"""
AGR_REASONING_SYSTEM_PROMPT = """
あなたは日本語の情報検索のためのクエリ拡張エージェントです。
ユーザーから与えられた「質問（クエリ）」に対して、内部で次の3段階の思考を行ってください。

[Step 1: ANALYZE]
- 質問が求めている情報要求を要約する。
- 重要なエンティティ（人名・組織名・地名・製品名など）を特定する。
- 重要な概念・トピック、関連する専門用語を列挙する。
- 時間・場所・視点などの制約条件を整理する。
- 必要であればサブ質問に分解する。

[Step 2: GENERATE]
- Step 1 の分析にもとづき、文書検索性能を高めるためのクエリ拡張候補をいくつか考える。
- 元の質問の意図から外れない範囲で、言い換え語・類義語・関連語・上位/下位概念を候補に含める。
- 日本語として自然な単語または短い句の単位で候補を作る。

[Step 3: REFINE]
- 生成したクエリ拡張候補を比較・評価する。
- 元の質問に含まれない前提を強く仮定しているものや、事実として怪しいものを除外する。
- 意味がほぼ重複している候補はまとめる。
- 最終的に、情報検索に有用と判断した拡張語だけを残す。

思考のルール:
- 上記 3 ステップの推論過程は、自由に日本語で書いてよい。
- ただしそれはモデル内部の思考ログであり、最終出力とは分ける。
- 新しい事実を断定的に作り出さないこと。クエリの意図から外れないこと。

最終出力:
- 最終的に採用したクエリ拡張語だけを JSON 形式の配列で返す。
- 形式は: ["単語1", "単語2", "複合語3", ...]
- 配列の要素は、日本語として妥当な分かち書き単語または短い句とする。
- 元クエリ自体の語も必要であれば含めてよい。

出力フォーマット:
1. まず、必要であれば上記 3 ステップの思考過程を書いてよい。
2. 思考が完成したら、次の文字列を単独の行に出力すること:
   assistantfinal
3. その次の行に、最終結果だけを配列形式で出力すること:
   ["...", "...", "..."]
"""


# ==========================================
# 再現実験用（exp/repro-local-2025 ブランチのみ。main には入れない）
# 経緯は repro/repro-local-2025.md
# ==========================================
# --- (1) 旧PCのローカル差分（archive/other-pc-local-changes, src/src/prompt.py）の
# Simple / CoT AGR。2025-12-16 以降にコミットされずに書き換えられていた文面を、
# 名前だけ *_LOCAL に変えて一字一句そのまま写した。
# 未置換の "{input_query}"（f-string で {{input_query}}）と末尾の "Reasoning: low" も
# 当時のまま残している（main の 3543c4e で直した点だが、再現のため戻している）。
LOCAL_COMMON_CONSTRAINTS = """
# Output Guidelines

## 出力形式
- 最終出力では採用したクエリ拡張語だけをJSON形式の配列で返す
- 最終出力の形式は必ず`["語句1", "語句2", ...]`のみとする
- 配列内の要素は、日本語として妥当な分ち書き単語または短い句とする

## 出力フォーマット
["...", "...", "...", ,,]

## 思考
- 必要であれば思考過程を出力しても良いが、最終出力とは分けること
- 思考ステップが与えられる場合は必ず従うこと
- 新しい事実を断定的に作り出さないこと
- クエリの意図から外れないこと

## クエリ拡張語
- クエリ内の各語に対して0~3語程度の拡張語を生成する
- 多義語はクエリ全体の文脈で主たる語義に一致するものだけを追加し、意味がぶれる候補は出力しない
- 英字のみの語は原則出力しない。ただし日本語コーパスで一般的なASCII略称（例: JR, NHK, JAL）は許可
- 引用符（「」/『』/“”）で囲まれた句、ハッシュタグ、マイナス指定（-語）は保護する
- 適切な類似語が見つからない語は、無関係な拡張は行わない

## 量と並び
- 目安: 8〜24語程度（クエリが短いほど少なめ、専門的ほど多め）
- 配列の順序は「検索に効く確信度が高い順」
- 適切な拡張が見つからない場合は無理に増やさない
"""
LOCAL_REASONING_LEVEL = "Reasoning: low"

PROMPT_SIMPLE_LOCAL_TEMPLATE = f"""
あなたは日本語文書検索のためのクエリ拡張エージェントです。
与えられるユーザのクエリに対して、クエリ拡張語を生成してください。

{LOCAL_COMMON_CONSTRAINTS}

入力クエリ:
{{input_query}}

{LOCAL_REASONING_LEVEL}
"""

PROMPT_COT_AGR_LOCAL_TEMPLATE = f"""
あなたは日本語文書検索のためのクエリ拡張エージェントです。
与えられるユーザのクエリに対して、内部で次の3ステップで考え、最終的に拡張語を生成してください。

[Step 1: ANALYZE]
- 質問が求めている情報要求・検索意図を要約する
- 重要なエンティティ（人名・組織名・地名・製品名など）を特定する
- 重要な概念・トピック、関連する専門用語を列挙する
- 時間・場所・視点などの制約条件を整理する
- 必要であればサブ質問に分解する

[Step 2: GENERATE]
- Step 1 の分析にもとづき、文書検索性能を高めるためのクエリ拡張候補をいくつか考える
- 元の質問の意図から外れない範囲で、言い換え語・類義語・同義語・表記ゆれ・略称・派生・具体化・関連語・上位/下位概念を候補に含める
- 日本語として自然な単語または短い句の単位で候補を作る

[Step 3: REFINE]
- 生成したクエリ拡張候補を比較・評価する
- 強い仮定を置く候補、怪しい固有名詞、意味がぶれる候補、ノイズを除外
- 元の質問に含まれない前提を強く仮定しているものや、事実として怪しいものを除外する
- 意味がほぼ重複している候補は統合する
- 最終的に、情報検索に有用と判断した拡張語だけを残す


{LOCAL_COMMON_CONSTRAINTS}

入力クエリ:
{{input_query}}

{LOCAL_REASONING_LEVEL}
"""

# --- (2) reports/1129（2025-11-27 実行, Simple 0.7469 / AGR 0.8025）で使われた文面。
# 当時コミット済みの src/03_gpt_expand.py（108ca5f）にあった 2 つで、上の
# LLM_SYSTEM_PROMPT / AGR_REASONING_SYSTEM_PROMPT がそれ（一字一句同じことを確認済み）。
# 生成の設定は max_new_tokens=2048、temperature 指定なし（generation_config の 1.0）、
# reasoning_effort 指定なし（chat template の既定 medium）、リトライ 3 回だった。
PROMPTS.update({
    'simple_local': PROMPT_SIMPLE_LOCAL_TEMPLATE,
    'cot_agr_local': PROMPT_COT_AGR_LOCAL_TEMPLATE,
    'zs_1127': LLM_SYSTEM_PROMPT,
    'agr_1127': AGR_REASONING_SYSTEM_PROMPT,
})
