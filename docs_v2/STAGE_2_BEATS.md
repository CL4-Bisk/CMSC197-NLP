# Stage 2: Line Splitting / Corpus B (c2_beats)

**Module:** `src/converterv2/c2_beats.py`  
**Config:** `BeatsConfig`  
**Input:** `PreprocessResult` (chapters with paragraphs)  
**Output:** `list[RawLine]` (Corpus B)

---

## Purpose

Split preprocessed paragraphs into atomic lines at quote boundaries and sentence boundaries. Group quotes with their attribution tags (`group_id`, `tag_of`). Flag scare quotes so they aren't treated as dialogue in downstream stages.

---

## Pipeline Architecture

```
PreprocessResult (chapters + paragraphs)
         │
         ▼
┌──────────────────────────────────────┐
│ For each paragraph:                  │
│ 1. Find quote spans (quote_pairs)    │
│ 2. Find attribution tags nearby      │
│ 3. Detect scare quotes (scoring)     │
│ 4. Build regions (quote / non-quote) │
│ 5. Split at italic boundaries        │
│ 6. Split by sentence (spacy/pysbd)   │
│ 7. Assign group_id + tag_of          │
└──────────────────────────────────────┘
         │
         ▼
list[RawLine]  ← Corpus B
```

---

## Step 1: Quote Span Detection (`_find_quote_spans`)

**Input:** Paragraph text + `config.quote_pairs`

```python
DEFAULT_QUOTE_PAIRS = {
    "“": "”",   # Western curly
    '"': '"',   # Straight
    "«": "»",   # French guillemets
}
```

**Algorithm:**
- Scan character by character
- Stack-based nesting detection
- Unclosed quotes → run to paragraph end (multi-paragraph speech)
- Returns `QuoteSpan` with: `text`, `start`, `end`, `opener`, `closer`, `depth`

**Handles:**
- Nested quotes: `"He said 'hello'"` → outer (depth=1), inner (depth=2)
- Chinese/Japanese: `「 」「 」` (when configured)
- Mixed quote styles in same paragraph

---

## Step 2: Attribution Tag Detection (`_find_attribution_tags`)

**Searches ±200 chars (configurable) around each quote span:**

| Position | Example | Tag Type |
|----------|---------|----------|
| Pre-quote | `He said, "Hello"` | `is_pre=True` |
| Post-quote | `"Hello," he said` | `is_pre=False` |
| Internal | `"Hello," he said, "world."` | `is_internal=True` |

**Verb Matching:**
- Default verbs: `said`, `asked`, `replied`, `whispered`, `shouted`, `continued`, `added`, `thought`, `murmured`, `exclaimed`, etc. (30+ verbs)
- Custom verbs from `config.custom_attribution_verbs`
- **False positive filters:** `"said that..."`, `"told me..."`, `"called it a..."`, `"known as..."`

**Output:** `TagSpan` with `text`, `start`, `end`, `verb`, `is_pre`, `is_internal`

---

## Step 3: Scare Quote Detection (`_is_scare_quote`)

**Scoring-based (threshold default: 4):**

| Signal | Score |
|--------|-------|
| Single word | +3 |
| 2-3 words | +1 |
| Wrapped in italics | +2 |
| No attribution tag nearby | +1 |
| "so-called" / "alleged" / "supposed" / "self-proclaimed" / "would-be" | +3 |
| Technical term ("the X technique") | +1 |
| Environmental ("the sign read...") | +2 |
| Nested quote (depth > 1) | +2 |
| Common scare phrases ("necessary evil", "so to speak", etc.) | +2 |
| Quoted phrase in narration (2-4 words, no ?!) | +1 |

**Early Exit (NOT scare quote):**
- Dialogue particles: "yes", "no", "okay", "sure", "what", "huh", etc.
- Exclamations: "argh", "ugh", "wow", "hey", etc.
- Stuttering: "b-but", "i-i"
- All-caps short: "ARGH", "UGH"
- Ends with ? or !
- Has attribution tag nearby

**Output:** `scare_quote=True` on `RawLine` (and `quoted=False`)

---

## Step 4: Region Building & Splitting

**Regions alternate:**
1. Non-quote text (narration)
2. Quote text (inner content, no quote marks)
3. Non-quote text...

**Splitting hierarchy:**
```
Region → Italic segments → Sentences → RawLine fragments
```

**Italic boundaries:** `*text*` from preprocess splits at marker boundaries

**Sentence splitting:** spaCy sentencizer (default) or pySBD

---

## Step 5: Group ID & Tag Assignment (`_assign_groups_and_tags`)

**Logic:**
- Each quote + its attribution tag(s) = one group (`group_id`)
- Quote lines get `tag_of` = index of attribution fragment
- Attribution fragment gets `group_id` but `tag_of=None`
- Narration/scare quotes: `group_id=None`, `tag_of=None`

**Example:**
```
"Hello," he said, "world."

RawLine 0: text="Hello,"     quoted=True  group_id=1 tag_of=1
RawLine 1: text="he said"    quoted=False group_id=1 tag_of=None  ← attribution
RawLine 2: text="world."     quoted=True  group_id=1 tag_of=1
```

---

## Configuration (`BeatsConfig`)

```python
@dataclass(frozen=True)
class BeatsConfig:
    sentence_splitter: Literal["spacy", "pysbd"] = "spacy"
    quote_pairs: dict[str, str] = {...}  # See DEFAULT_QUOTE_PAIRS
    custom_attribution_verbs: tuple[str, ...] = ()
    max_attribution_distance: int = 200
    scare_quote_threshold: int = 4
    scare_quote_max_tag_distance: int = 200
```

**YAML (`pipeline1.yaml`):**
```yaml
beats:
  sentence_splitter: "spacy"        # "spacy" | "pysbd"
  quote_pairs:
    "“": "”"
    '"': '"'
    "«": "»"
  custom_attribution_verbs: []      # Additional verbs
  max_attribution_distance: 200
  scare_quote_threshold: 4
  scare_quote_max_tag_distance: 200
```

---

## Output: `RawLine` (from `models.py`)

```python
@dataclass
class RawLine:
    chapter: int
    paragraph: int
    text: str
    quoted: bool              # True = dialogue (not scare)
    italic: bool              # True = fully *italic*
    char_start: int           # Offset in Paragraph.text
    char_end: int
    scare_quote: bool = False # True = scare quote (not dialogue)
    scene_break_before: bool = False
    group_id: Optional[int] = None       # Quote + attribution cluster
    tag_of: Optional[int] = None         # Index of attribution line
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Quote-first, then sentence split** | Dialogue is the discourse unit; sentences inside quotes stay grouped |
| **Inner text only (no quote marks)** | Cleaner for downstream; `quoted` flag preserves type |
| **scare_quote flag, not removal** | Downstream stages can choose to keep/discard |
| **group_id + tag_of** | Enables Stage 3 (cues) to inherit location/time across dialogue unit |
| **No box capping** | Deferred to Stage 8 (exporter); full context needed for attribution |
| **spaCy default** | Already loaded for Stage 1 NER; consistent tokenization |

---

## API

```python
from src.converterv2.c0_preprocess import preprocess
from src.converterv2.c2_beats import split_beats, BeatsConfig

# Stage 0 → Stage 2
result = preprocess("novel.txt")
beats = split_beats(result)

# With custom config
cfg = BeatsConfig(
    sentence_splitter="spacy",
    custom_attribution_verbs=["spoke", "uttered"],
    scare_quote_threshold=5,
)
beats = split_beats(result, cfg)

# Access
for line in beats:
    if line.quoted and not line.scare_quote:
        print(f"Dialogue: {line.text} (group={line.group_id})")
    elif line.scare_quote:
        print(f"Scare quote: {line.text}")
    elif line.italic:
        print(f"Thought: {line.text}")
```

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `spacy` (en_core_web_sm) | Sentence splitting (default) |
| `pysbd` (optional) | Alternative sentence splitter |
| `rapidfuzz` | Not used directly but in transitive deps |

---

## Testing

```bash
# Unit tests
PYTHONPATH=. pytest tests/convert_v2/test_2_beats.py -v

# Key test categories:
# - Quote detection: simple, nested, unclosed, Chinese
# - Attribution: pre, post, internal, custom verbs, false positive rejection
# - Scare quotes: single word, "so-called", legitimate dialogue (yes/no/argh)
# - Italic boundaries: *thought* splitting
# - Group ID: internal tags, pre/post tags
# - Multi-quote styles: Western, French, custom
```

---

## Next Stage Input

`list[RawLine]` feeds **Stage 3 (c3_cues)**:
- `group_id` → inherit location/time cues across dialogue unit
- `quoted` + `scare_quote` → filter real dialogue for cue attachment
- `italic` → potential internal monologue cues
- `char_start/end` → precise position for cue linking