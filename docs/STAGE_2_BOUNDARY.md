# Stage 2: Line Splitting / Boundary Detection / Corpus B (c2_boundary)

**Module:** `src/converter/c2_boundary.py`  
**Config:** `BoundaryConfig` (in `src/converter/config.py`)  
**Input:** `PreprocessResult` — `chapters` with `Paragraph.text`, `scene_break_before`  
**Output:** `list[RawLine]` (Corpus B) — atomic lines with `quoted`, `italic`, `scare_quote`, `group_id`, `tag_of`  
**Externals:** `spacy` (sentencizer) or `pysbd` (optional)  
**Purpose:** Split paragraphs at quote/sentence boundaries; group quotes with attribution tags; detect scare quotes; preserve `*italic*` for thoughts.  
**Outputs to:** Stage 3 (c3_cues) — `group_id`/`tag_of` for cue inheritance, `quoted`/`scare_quote`/`italic` for filtering

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c2_boundary import split_boundary, BoundaryConfig

prep = preprocess("novel.txt")
beats = split_boundary(prep)

# Custom config
cfg = BoundaryConfig(sentence_splitter="spacy", scare_quote_threshold=5)
beats = split_boundary(prep, cfg)

# Access
for line in beats:
    if line.quoted and not line.scare_quote:
        print(f"Dialogue: {line.text} (group={line.group_id})")
    elif line.scare_quote:
        print(f"Scare quote: {line.text}")
    elif line.italic:
        print(f"Thought: {line.text}")
```

```bash
# CLI
python main.py novel.txt --stage 2 -o output.json
```

---

## Pipeline Architecture

---

## Pipeline Architecture

```
PreprocessResult (chapters + paragraphs)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ Pass 1: For each paragraph:                         │
│   1. Find quote spans (quote_pairs)                 │
│   2. Find attribution tags nearby                   │
│   3. Detect scare quotes (scoring)                  │
│   4. Build regions (quote / non-quote)              │
│   5. Split at italic boundaries                     │
│   6. Split by sentence (spacy/pysbd)                │
│   7. Collect fragments + attribution tags           │
├─────────────────────────────────────────────────────┤
│ Pass 2: Global finalization                         │
│   1. Assign group_id + tag_of per paragraph         │
│   2. Renumber group_ids globally for uniqueness     │
│   3. Convert fragments → RawLine                    │
└─────────────────────────────────────────────────────┘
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
- Unclosed quotes → carry forward to next paragraph (multi-paragraph speech)
- Scene breaks reset carryover
- Returns `QuoteSpan` with: `text`, `start`, `end`, `opener`, `closer`, `depth`

**Handles:**
- Nested quotes: `"He said 'hello'"` → outer (depth=1), inner (depth=2)
- Chinese/Japanese: `「 」「 」` (when configured)
- Mixed quote styles in same paragraph
- Multi-paragraph quotes (carryover stack with absolute offsets)
- **Same-character continuation**: If paragraph starts with the SAME character as the expected closer from carryover (e.g., straight `"`), it's treated as a continuation marker — the quote char is SKIPPED and the carryover extends through this paragraph (lines 201-217)
- **Carryover drop convention**: If carryover exists but paragraph does NOT start with a quote character, the carryover is dropped (assumes truncated/mismatched speech) (lines 218-222)

---

## Step 2: Attribution Tag Detection (`_find_attribution_tags`)

**Searches ±200 chars (configurable) around each quote span:**

| Position | Example | Tag Type |
|----------|---------|----------|
| Pre-quote | `He said, "Hello"` | `is_pre=True` |
| Post-quote | `"Hello," he said` | `is_pre=False` |
| Internal | `"Hello," he said, "world."` | `is_internal=True` |
| Colon | `Lin Feng: "Hello"` | `is_pre=True`, verb="colon" |

**Verb Matching:**
- Default verbs from `src/converter/constants.py`: `said`, `asked`, `replied`, `whispered`, `shouted`, `continued`, `added`, `thought`, `murmured`, `exclaimed`, etc. (30+ verbs)
- Custom verbs from `config.custom_attribution_verbs`
- **False positive filters:** `"said that..."`, `"told me..."`, `"called it a..."`, `"known as..."` (via `is_attribution_context`)

**Internal Tag Heuristic:**
- Only marked `is_internal=True` when verb is centered between quotes (≤50 chars from each) AND no character name immediately precedes the verb
- E.g., `"Hello," he said, "world."` → internal
- E.g., `"Hello." Elder Mei said, "Hi."` → pre-tag for second quote (not internal)

**Internal Tag Expansion:**
- Expands tag span to include subject/pronoun before verb (lines 559-570):
  - Pronouns: "I said", "he said", "she whispered", "they replied"
  - Names: "John said", "Elder Mei replied" (if no registry yet)
- This ensures the full attribution phrase is captured in one fragment

**Colon Attribution:**
- Pattern: `Name: "dialogue"` or `Name: "dialogue"` — detects word(s) followed by colon immediately before quote (lines 629-650)
- Treated as pre-tag with `verb="colon"`

**Tag Overlap Prevention:**
- Internal tag ranges tracked to prevent re-detection as pre/post tags for adjacent quotes (lines 584-589)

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

**Inline Narration Check:**
- If short dialogue particle has narration text on BOTH sides (even minimal), and surrounding text lacks attribution verbs, it's treated as inline/scare quote (lines 436-457)

**Output:** `scare_quote=True` on `RawLine` (and `quoted=False`)

---

## Step 4: Region Building & Splitting (`_build_fragments`)

**Regions alternate:**
1. Non-quote text (narration)
2. Quote text (inner content, no quote marks)
3. Non-quote text...

**Splitting hierarchy:**
```
Region → Italic segments → Sentences → RawLine fragments
```

**Italic boundaries:** `*text*` from preprocess splits at marker boundaries

**Sentence splitting:** spaCy sentencizer (default, with all pipes disabled except sentencizer) or pySBD

**Hyphen Protection:**
- Hyphenated words (e.g., "state-of-the-art", "so-called") protected during sentence splitting via non-breaking hyphens (U+2011) (lines 107-123, 132-133)
- Prevents incorrect splits like "state-of-" / "the-art"

**Special handling (CRITICAL - key behavioral difference):**

| Region Type | Italic Splitting | Sentence Splitting | Output |
|-------------|------------------|-------------------|--------|
| **Quoted dialogue (non-scare)** | ❌ **No** — keeps `"like *Memento*"` intact | ❌ **No** — whole quote = 1 fragment | 1 `_LineFragment` |
| **Scare quotes** | ✅ Yes | ✅ Yes | Multiple fragments |
| **Narration** | ✅ Yes | ✅ Yes | 1 fragment per sentence |
| **Internal attribution tags** (between quotes) | N/A | ❌ **No** — merged as 1 fragment | 1 fragment with `is_attribution=True` |
| **Pre/post attribution tags** | ✅ Yes | ✅ Yes | Split by sentence, tagged `is_attribution` |

**Internal Tag Region Handling:**
- Non-quote region between two quotes containing internal tag → split into 3 fragments:
  1. Narration before tag
  2. Attribution fragment (expanded span, `is_attribution=True`)
  3. Narration after tag

---

## Step 5: Group ID & Tag Assignment (`_assign_groups_and_tags`)

**Logic:**
- Each quote + its attribution tag(s) = one group (`group_id`)
- Quote lines get `tag_of` = index of attribution fragment (global line index)
- Attribution fragment gets `group_id` but `tag_of=None`
- Narration/scare quotes: `group_id=None`, `tag_of=None`
- **Internal tags:** Both connected quotes share the same `group_id` and `tag_of` (pointing to the internal tag fragment)

**Assignment is per-paragraph** (attribution tags are paragraph-local), then group IDs renumbered globally for uniqueness.

**Example — Internal Tag:**
```
"Hello," he said, "world."

RawLine 0: text="Hello,"     quoted=True  group_id=1 tag_of=1
RawLine 1: text="he said"    quoted=False group_id=1 tag_of=None  ← attribution
RawLine 2: text="world."     quoted=True  group_id=1 tag_of=1
```

**Example — Pre/Post Tags:**
```
Lin Feng said, "Hello." Elder Mei replied, "Hi."

RawLine 0: text="Lin Feng said,"     quoted=False group_id=1 tag_of=None
RawLine 1: text="Hello."             quoted=True  group_id=1 tag_of=0
RawLine 2: text="Elder Mei replied," quoted=False group_id=2 tag_of=None
RawLine 3: text="Hi."                quoted=True  group_id=2 tag_of=2
```

---

## Step 6: Global Finalization (`_finalize_lines`)

- Converts `_LineFragment` → `RawLine`
- Renumbers `group_id` to be globally unique across all paragraphs
- `tag_of` already uses global line indices (passed via `global_line_start` to `_assign_groups_and_tags`)
- Sets `scene_break_before` **only on the first fragment of a paragraph** (line 1156)

---

## Configuration (`BoundaryConfig`)

```python
@dataclass(frozen=True)
class BoundaryConfig:
    sentence_splitter: Literal["spacy", "pysbd"] = "spacy"
    quote_pairs: dict[str, str] = {...}  # See DEFAULT_QUOTE_PAIRS
    custom_attribution_verbs: tuple[str, ...] = ()
    max_attribution_distance: int = 200
    scare_quote_threshold: int = 4
    scare_quote_max_tag_distance: int = 200
```

**YAML (`pipeline1.yaml`):**
```yaml
boundary:
  sentence_splitter: "spacy"        # "spacy" | "pysbd"
  quote_pairs:
    "“": "”"
    '"': '"'
    "«": "»"
    "「": "」"
    "『": "』"
    "[": "]"
    "‹": "›"
    "»": "«"
    "(": ")"
    "{": "}"
    "《": "》"
    "〈": "〉"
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
| **Two-pass (per-paragraph then global)** | Attribution tags are paragraph-local; global group_id renumbering ensures uniqueness |
| **Quote-first, then sentence split** | Dialogue is the discourse unit; sentences inside quotes stay grouped |
| **Inner text only (no quote marks)** | Cleaner for downstream; `quoted` flag preserves type |
| **scare_quote flag, not removal** | Downstream stages can choose to keep/discard |
| **group_id + tag_of** | Enables Stage 3 (cues) to inherit location/time across dialogue unit |
| **No box capping** | Deferred to Stage 8 (exporter); full context needed for attribution |
| **spaCy default** | Already loaded for Stage 1 NER; consistent tokenization |
| **Carryover with absolute offsets** | Correctly handles multi-paragraph quotes across scene breaks |
| **Quoted dialogue: no italic/sentence split** | Preserves `"like *Memento*"` as single discourse unit; italic inside quotes is often emphasis, not a boundary |
| **Same-character continuation logic** | Handles straight quotes `"` spanning paragraphs without false closes |

---

## API

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c2_boundary import split_boundary, BoundaryConfig

# Stage 0 → Stage 2
result = preprocess("novel.txt")
beats = split_boundary(result)

# With custom config
cfg = BoundaryConfig(
    sentence_splitter="spacy",
    custom_attribution_verbs=["spoke", "uttered"],
    scare_quote_threshold=5,
)
beats = split_boundary(result, cfg)

# Convenience: run Stage 0 + 1 + 2 in one call
from src.converter.c2_boundary import preprocess_to_boundary
prep_result, beats = preprocess_to_boundary("novel.txt", config)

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
PYTHONPATH=. pytest tests/convert/test_2_boundary.py -v

# Key test categories:
# - Quote detection: simple, nested, unclosed, Chinese, same-character continuation
# - Attribution: pre, post, internal, colon, custom verbs, false positive rejection
# - Scare quotes: single word, "so-called", legitimate dialogue (yes/no/argh), inline narration
# - Italic boundaries: *thought* splitting (narration only, not inside quotes)
# - Group ID: internal tags, pre/post tags, global renumbering
# - Multi-quote styles: Western, French, Chinese, custom
# - Scene break flagging and carryover reset
# - Multi-paragraph quote carryover
# - Hyphen protection in sentence splitting
```

---

## Next Stage Input

`list[RawLine]` feeds **Stage 3 (c3_cues)**:
- `group_id` → inherit location/time cues across dialogue unit
- `quoted` + `scare_quote` → filter real dialogue for cue attachment
- `italic` → potential internal monologue cues
- `char_start/end` → precise position for cue linking
- `scene_break_before` → hard reset for setting/time/POV inheritance

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Quote carryover edge cases** | Multi-paragraph quotes with mismatched openers/closers may drop carryover silently |
| **Internal tag detection** | Heuristic-based; may misclassify tags in complex nested structures |
| **Scare quote threshold tuning** | Default threshold (4) may over/under-detect depending on writing style; no per-genre calibration |
| **Sentence splitting** | spaCy sentencizer may split abbreviations (e.g., "Dr. Smith") incorrectly; pySBD alternative available |
| **Same-character continuation** | Only handles straight quotes (`"`); curly/guillemet continuation not implemented |

