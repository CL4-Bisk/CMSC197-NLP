# Stage 0: Preprocessing (c0_preprocess)

**Module:** `src/converter/c0_preprocess.py`  
**Config:** `PreprocessConfig` (in `src/converter/config.py`)  
**Input:** Raw text — file path (`.txt`, `.html`, `.epub`), folder of chapter files, or raw string (with `is_text=True`)  
**Output:** `PreprocessResult` — `chapters: list[Chapter]`, `drop_log: list[DropLogEntry]`  
**Externals:** `trafilatura` (HTML), `charset_normalizer` (encoding), stdlib (`zipfile`, `xml.etree`, `re`, `unicodedata`, `html`)  
**Purpose:** Load, clean, normalize, split into chapters/paragraphs, detect scene breaks & chapter headings, drop promo/noise with full audit log.  
**Outputs to:** Stage 1 (c1_inventory) — NER/POS runs on `Paragraph.text`

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess, PreprocessConfig

# From file/folder
result = preprocess("path/to/novel")

# From raw text
result = preprocess(raw_text, is_text=True)

# Custom config
cfg = PreprocessConfig(single_newline_paragraphs=True, drop_noise=False)
result = preprocess("path", cfg)
```

```bash
# CLI
python main.py novel.txt --stage 0 -o output.json
```

---

## Pipeline Steps

---

## Pipeline Steps

```
Raw Input (file/folder/string)
         │
         ▼
┌─────────────────────┐
│ Step 1: Load        │  load_source() → load_book() / load_raw()
│ • txt/md: direct    │
│ • html: trafilatura │
│ • epub: spine order │
│ • folder: sort + join with \f\f boundary
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ Step 2: Normalize   │  _normalize()
│ • CRLF → LF         │
│ • Unicode NFC       │
│ • Remove invisible  │
│ • NBSP → space      │
│ • Collapse 3+ \n    │
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ Step 3: Block Split │  _blocks()
│ • Split on \n\n     │
│ • Single-newline mode (config) │
│ • Heading isolation │
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ Step 4: Per-Block   │  clean_and_split_chapters()
│ • Scene breaks     │  → Chapter + Paragraph
│ • Markdown strip   │
│ • Noise/promo drop │
│ • Chapter detection│
└─────────────────────┘
```

Whole-paragraph noise rules include common navigation/UI labels and author notes. A recognized title/byline form such as `*Novel title* by qntm` has its byline suffix removed while retaining the title; unrelated short prose such as `By morning` is preserved.

---

## Key Fixes from v1

| Issue | v1 Behavior | v2 Fix |
|-------|-------------|--------|
| **Promo false positives** | "Join our sect!" / "discord between clans" deleted | Word boundaries + CTA verb requirement + length gate |
| **`...` as scene break** | Matched (`.` in char class) | Removed `.` from marker chars; only `***`, `---`, `###`, `~~~`, `◆◆◆`, `+++`, `===` |
| **No drop log** | Silent discard | Every removal logged: reason, preview, matched pattern |
| **Doc boundary** | `\f` only | `\f\f` with newline padding, logged as `doc_boundary` |
| **Chapter/para indices** | 1-based | Maintained, tracked per chapter for drop_log |

---

## Configuration (`PreprocessConfig`)

```python
@dataclass(frozen=True)
class PreprocessConfig:
    single_newline_paragraphs: bool = False   # treat \n as paragraph break
    drop_noise: bool = True                   # enable noise/promo removal
    extra_noise_patterns: tuple[str, ...] = () # custom regex patterns
```

*Note: `quote_pairs` is defined in `BoundaryConfig` (Stage 2) where it's used for quote detection.*

---

## Output Structures

### `PreprocessResult`
```python
@dataclass
class PreprocessResult:
    chapters: list[Chapter]
    drop_log: list[DropLogEntry]
```

### `Chapter`
```python
@dataclass
class Chapter:
    index: int                    # 1-based
    title: str | None             # from heading, or None
    paragraphs: list[Paragraph]
```

### `Paragraph`
```python
@dataclass
class Paragraph:
    index: int                    # 1-based within chapter
    text: str                     # cleaned, *italic* markers preserved
    scene_break_before: bool      # True if *** / --- preceded this paragraph
```

### `DropLogEntry`
```python
@dataclass
class DropLogEntry:
    chapter: int
    paragraph: int                # 1-based within chapter (0 if pre-first)
    reason: str                   # "noise_pattern" | "promo" | "inline_note" | "empty" | "scene_break" | "doc_boundary"
    text_preview: str             # first 200 chars
    pattern_matched: str | None   # regex pattern that triggered drop
```

---

## Scene Break Detection

**Matches (hard boundary):**
- `***`, `* * *`, `---`, `###`, `~~~`, `◆◆◆`, `◇◇◇`, `+++`, `===`

**Does NOT match:**
- `...`, `…`, `. . .`, ` — ` (single ellipsis/dash)

---

## Promo Detection Logic

```python
_PROMO_KEYWORDS = r"patreon|ko[- ]?fi|buy ?me ?a ?coffee|novelupdates|wuxiaworld|webnovel|royal ?road|discord(?:app)?\.?com|discord\.gg|discord\.me"
_PROMO_CTA_VERBS = r"support|join|subscribe|follow|donate|pledge|vote|rate|review"
_PROMO_MAX_LEN = 200
```

**Short paragraph (≤200 chars):** drops if contains promo keyword as whole word  
**Long paragraph:** drops only if contains CTA verb + promo keyword

---

## Chapter Heading Detection

| Pattern | Example |
|---------|---------|
| Chapter N | `Chapter 12: The Duel`, `Ch. 12`, `CHAPTER XII` |
| Word numbers | `Chapter Twelve` |
| Special | `Prologue`, `Epilogue`, `Interlude`, `Afterword` |
| Markdown | `# Chapter 7` (only first in doc) |

**Not headings:** Prose sentences starting with "Chapter" that exceed 120 chars.

---

## Document Boundary Handling

- Folder input: each file = chapter, joined with `\f\f`
- EPUB: spine order, each HTML item = chapter, joined with `\f\f`
- Boundary forces new chapter even without heading
- Logged in drop_log as `doc_boundary`

---

## API

```python
from src.converter.c0_preprocess import preprocess, PreprocessConfig, PreprocessResult

# From file/folder
result: PreprocessResult = preprocess("path/to/novel")

# From raw text
result: PreprocessResult = preprocess(text, is_text=True)

# Custom config
cfg = PreprocessConfig(single_newline_paragraphs=True, drop_noise=False)
result = preprocess("path", cfg)
```

---

## Testing

```bash
# Unit tests
PYTHONPATH=. pytest tests/convert/test_0_preprocess.py -v

# Key test categories:
# - Load: txt/html/epub/folder
# - Cleaning: noise, promo, inline notes, markdown
# - Scene breaks: ***, ---, ###, ellipsis rejection
# - Chapter detection: 20+ heading patterns
# - Drop log: reasons, indices, patterns
# - Promo: false positive rejection, true positive detection
# - End-to-end sample
```

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `trafilatura` | HTML → markdown extraction (keeps *italic*, # headings) |
| `charset_normalizer` | Encoding detection fallback |
| `zipfile` + `xml.etree` | EPUB parsing (spine order) |
| `re`, `unicodedata`, `html` | Text normalization (stdlib) |

---

## Next Stage Input

`PreprocessResult` feeds directly into **Stage 1 (c1_inventory)** which runs NER/POS on the paragraph texts to extract character candidates.

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **HTML centered symbols** | `<p style="text-align: center;">*</p>` converted to `***` but other centered symbols (◆, ◇, etc.) may not be detected |
| **EPUB spine order** | Relies on OPF spine; non-linear reading orders (e.g., side stories) may not match author intent |
| **Promo false negatives** | New promo patterns not in `_PROMO_KEYWORDS`/`_PROMO_CTA_VERBS` will pass through |
| **Scene break edge cases** | `***` inside dialogue (not as separator) may be incorrectly flagged; carryover logic assumes clean paragraph boundaries |
| **Chapter heading false positives** | Prose starting with "Chapter" >120 chars is rejected, but shorter narrative sentences with "Chapter" may slip through |