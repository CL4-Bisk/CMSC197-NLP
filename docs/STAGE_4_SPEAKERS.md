# Stage 4: Speaker Attribution (c4_speakers)

**Module:** `src/converter/c4_speakers.py`  
**Config:** `SpeakerConfig` (in `src/converter/config.py`)  
**Input:** `list[CuedLine]` (Corpus C) + `CharacterInventory` (`characters`, `registry`)  
**Output:** `list[AttributedLine]` (Corpus D) — adds `speaker_id`, `speaker_conf`, `speaker_method`  
**Externals:** `rapidfuzz` (for tag parsing)  
**Purpose:** Assign speakers via explicit tags, quote-group pronoun tags, nearby narration, alternation, and context fallback. Filters assignments by `min_confidence`; a pronoun in dialogue text alone is not speaker evidence.
**Outputs to:** Stage 5 (c5_dialogue) — `speaker_id`/`conf`/`method` for classification, `group_id`/`tag_of` for quote merging

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import assign_speakers, SpeakerConfig
from src.converter.config import load_config

cfg = load_config("configs/pipeline1.yaml")

prep = preprocess("novel.txt", cfg.preprocess)
inv = build_inventory(prep, cfg.characters)
beats = split_boundary(prep, cfg.boundary)
cues = annotate_cues(beats, inv, cfg.cues)
attributed = assign_speakers(cues, inv.characters, inv, cfg.speaker)

# Access
for al in attributed:
    if al.speaker_id:
        char_name = next(c.canonical_name for c in inv.characters if c.id == al.speaker_id)
        print(f"[{al.speaker_method}:{al.speaker_conf:.0%}] {char_name}: {al.cued_line.raw_line.text}")
    else:
        print(f"[N] {al.cued_line.raw_line.text}")
```

```bash
# CLI
python main.py novel.txt --stage 4 -o output.json
```

---

## Pipeline Architecture

---

## Pipeline Architecture

```
Corpus C (CuedLine) + CharacterInventory
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│ For each CuedLine (dialogue only):                      │
│ 1. Check explicit attribution tag (group_id / tag_of)  │
│    → Parse an explicit speaker name                    │
│    → Resolve pronouns only within the same quote group │
│ 2. If unresolved: search back for nearest character    │
│    → In narration lines within attribution_window      │
│ 3. If no nearest: check alternation pattern            │
│    → Two speakers alternating? Use the other           │
│ 4. If still none: fallback to recent context mention   │
│ 5. Apply min_confidence threshold                       │
│ 6. Update last_speakers history                         │
└─────────────────────────────────────────────────────────┘
         │
         ▼
list[AttributedLine]  ← Corpus D
```

---

## Strategy Details

### Strategy 1: Explicit Attribution Tag (`tag`)

**Source:** Stage 2 `RawLine.group_id` and `tag_of` fields

**Tag formats parsed:**

| Format | Example | Regex Type |
|--------|---------|------------|
| Pre-quote | `Lin Feng said, "Hello."` | `pre` |
| Post-quote | `"Hello," Lin Feng said.` | `post` |
| Internal | `"Hello," he said, "world."` | `pre` on second quote |
| Colon | `Lin Feng: "Hello."` | `colon` |
| Pronoun | `"Hello," he said.` | `post` (pronoun tag) |

**Parsing logic:**
```python
# Pattern priority:
1. "Name verb" → extract Name (pre-quote)
2. "verb Name" → extract Name (post-quote)
3. "Name:" → extract Name (colon)
4. "He/She/They verb" → resolve only from an already-attributed line in the same quote group; otherwise low-confidence/nearest fallback
```

**Fuzzy matching:** Extracted name → `CharacterInventory.registry` using `rapidfuzz` (threshold 80)

**Confidence:** Explicit names 0.95; same-group pronoun tags 0.95. A pronoun tag resolved only from the previous speaker history gets 0.6 and is UNKNOWN under the default 0.7 threshold.

---

### Pronoun Evidence

Pronouns at the start of quoted dialogue (for example, `"He knew it was true."`) are part of the character's utterance and do not identify who is speaking. The speaker resolver therefore does not assign `coref` from dialogue text.

### Strategy 2: Nearest Named Character (`nearest`)

**Search:** Backward through `attribution_window` lines (default 3)

**Condition:** Finds first narration line (non-quoted, non-scare) with mentions

**Returns:** First mentioned character in that narration line

**Confidence:** 0.7

---

### Strategy 3: Alternation Heuristic (`alternation`)

**Trigger:** No other strategy succeeded + `use_alternation=True` + ≥2 recent speakers

**Logic:** Look at last 4 speakers; if exactly 2 unique speakers → alternate

```python
recent_chars = set(last_speakers[-4:])
if len(recent_chars) == 2:
    speaker_id = the_one_not_equal_to(last_speakers[-1])
```

**Confidence:** 0.6

**Guard:** Does NOT trigger with 3+ speakers in recent history.

---

### Strategy 4: Context Fallback (`context`)

**Search:** Backward through `attribution_window` lines

**Condition:** Any line with resolved mentions (broader than nearest)

**Returns:** Most recently mentioned character

**Confidence:** 0.5

---

### Confidence Threshold

**Default:** `min_confidence = 0.7` (from config)

Lines below threshold → `speaker_id = None`, `method = "unknown"`

---

## Configuration (`SpeakerConfig`)

```python
@dataclass(frozen=True)
class SpeakerConfig:
    attribution_window: int = 3          # Lines back for nearest/context
    use_alternation: bool = True         # Enable A/B alternation
    min_confidence: float = 0.7          # Threshold to assign speaker
    # Future LLM fallback:
    llm_fallback: bool = False
    llm_model: str = "gpt-4o-mini"
    llm_confidence_threshold: float = 0.7
```

**YAML (`pipeline1.yaml`):**
```yaml
speaker:
  attribution_window: 3
  use_alternation: true
  min_confidence: 0.7
  llm_fallback: false
  llm_model: "gpt-4o-mini"
  llm_confidence_threshold: 0.7
```

---

## Output: `AttributedLine` (from `models.py`)

```python
@dataclass
class AttributedLine:
    cued_line: CuedLine              # Full chain back to RawLine
    speaker_id: Optional[str] = None  # Character.id or None
    speaker_conf: float = 0.0         # Confidence score
    speaker_method: Optional[str] = None  # "tag" | "coref_tag" | "nearest" | "alternation" | "context" | "llm"
```

**Preserves full lineage:**
- `attributed_line.cued_line.raw_line` → Corpus B
- `attributed_line.cued_line.mentions` → Character mentions
- `attributed_line.cued_line.loc_cue` / `time_cue` → Scene context
- `attributed_line.cued_line.pov_character` → POV context

---

## API

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import assign_speakers, SpeakerConfig
from src.converter.config import load_config

# Full pipeline to Stage 4
cfg = load_config("configs/pipeline1.yaml")

prep = preprocess("novel.txt", cfg.preprocess)
inv = build_inventory(prep, cfg.characters)
beats = split_boundary(prep, cfg.boundary)
cues = annotate_cues(beats, inv, cfg.cues)
attributed = assign_speakers(cues, inv.characters, inv, cfg.speaker)

# Access
for al in attributed:
    if al.speaker_id:
        char_name = next(c.canonical_name for c in inv.characters if c.id == al.speaker_id)
        print(f"[{al.speaker_method}:{al.speaker_conf:.0%}] {char_name}: {al.cued_line.raw_line.text}")
    else:
        print(f"[N] {al.cued_line.raw_line.text}")
```

---

## Convenience Function

```python
from src.converter.c4_speakers import cues_to_attributed

attributed = cues_to_attributed(cues, inventory, config.speaker)
```

---

## Example Output

```
Attributed lines: 12
  0: [tag:95%] Lin Feng: "I will win,"
  1: [N] The elder nodded.
  2: [tag:95%] The Elder: "Good."
  3: [N] "He knew he would win."
  4: [N] The forest at night was dangerous.
  5: [nearest:70%] Guard: "Who goes there?"
  6: [alternation:60%] Lin Feng: "Just a traveler."
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Cascade (not ensemble)** | High-precision strategies first; avoids contradictory votes |
| **Attribution tag priority** | Stage 2 already did hard work of finding tags |
| **Conservative pronoun handling** | Dialogue content does not identify its speaker; ambiguous attribution tags remain unknown at the default threshold |
| **Nearest narration mention** | Writers typically mention speaker before/after dialogue |
| **Alternation only for 2 speakers** | 3+ speakers makes alternation unreliable |
| **Context fallback last** | Broadest signal, lowest precision |
| **No LLM by default** | Cost/latency; `llm_fallback` opt-in for production |
| **min_confidence filter** | Prevents low-quality assignments polluting downstream |

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `rapidfuzz` | Fuzzy name matching for tag parsing |
| `re` | Attribution verb/tag regex |

---

## Testing

```bash
# Unit tests
PYTHONPATH=. pytest tests/convert/test_4_speakers.py -v

# Key test categories:
# - Strategy 1: tag parsing (pre, post, internal, colon, pronoun, titles)
# - Pronoun tags resolve within the same quote group; dialogue content is not speaker evidence
# - Strategy 2: nearest narration mention
# - Strategy 3: alternation (2 speakers only, not 3+)
# - Strategy 4: context fallback
# - Edge cases: narration no speaker, scare quotes no speaker, italic no speaker
# - Config: defaults, YAML loading, overrides
# - Integration: Re:Zero, Antimemetics real data (marked slow)
# - Method coverage: all strategies triggerable
```

---

## Next Stage Input

`list[AttributedLine]` feeds **Stage 5 (c5_dialoguing)**:
- `speaker_id` + `speaker_conf` → classify narration/spoken/thought
- `speaker_method` → quality signal for downstream
- `cued_line.raw_line.group_id` / `tag_of` → merge quotes with tags
- `cued_line.mentions` → emotion context

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Pronoun tag resolution** | "he said", "she replied", and "I asked" are ambiguous outside their quote group; unresolved tags may fall back to nearby narration or remain unknown |
| **Narrator "I said" not detected** | First-person narrator tags not resolved via `is_narrator` flag; treated as regular pronoun |
| **Alternation guard** | Only triggers with exactly 2 recent speakers; fails with 3+ speakers even if pattern exists |
| **Confidence calibration** | Fixed confidences (explicit/same-group tag=0.95, history-only pronoun tag=0.6, nearest=0.7, alternation=0.6, context=0.5) not learned |
| **LLM fallback stubbed** | `llm_fallback=True` returns unchanged; no actual LLM integration |