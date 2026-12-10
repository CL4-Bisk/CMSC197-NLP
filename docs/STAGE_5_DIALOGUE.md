# Stage 5: Dialogue Normalization (c5_dialogue)

**Module:** `src/converter/c5_dialogue.py`  
**Config:** `DialogueConfig` (in `src/converter/config.py`)  
**Input:** `list[AttributedLine]` (Corpus D)  
**Output:** `list[DialogueLine]` (Corpus E) — adds `kind` (narration/spoken/thought), `is_thought`, `raw_text` (merged), `stripped_tag`, `rewritten`  
**Externals:** stdlib only (`dataclasses.replace`, `collections.defaultdict`, `re`)  
**Purpose:** D1 (rule-based): classify lines, merge split quotes via `group_id`, strip attribution tags, merge adjacent same-speaker quotes. D2 (LLM): rewrite reported speech → direct speech (stubbed).  
**Outputs to:** Stage 6 (c6_emotions) — `kind`/`is_thought` for emotion targets, `raw_text` for trigger spans, `speaker_id` for character-specific emotions

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import cues_to_attributed, SpeakerConfig
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.config import load_config

cfg = load_config("configs/pipeline1.yaml")

prep = preprocess("novel.txt", cfg.preprocess)
inv = build_inventory(prep, cfg.characters)
beats = split_boundary(prep, cfg.boundary)
cues = annotate_cues(beats, inv, cfg.cues)
attributed = cues_to_attributed(cues, inv, cfg.speaker)
dialogue = attributed_to_dialogue(attributed, cfg.dialogue)

# Access
for dl in dialogue:
    print(f"[{dl.kind}] {dl.raw_text[:80]}")
    if dl.stripped_tag:
        print(f"  (tag: {dl.stripped_tag[:60]})")
    if dl.is_thought:
        print(f"  ← THOUGHT")
```

```bash
# CLI
python main.py novel.txt --stage 5 -o output.json
```

---

## Pipeline Architecture

---

## Pipeline Architecture

```
Corpus D (AttributedLine)
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│ Pass 1: Merge Split Quotes (group_id)                   │
│ • Group lines by RawLine.group_id                       │
│ • Split groups at scene breaks (scene_break_before)     │
│ • Identify tag lines via tag_of indices                 │
│ • Concatenate dialogue fragments (exclude tag lines)    │
│ • Store tag text in stripped_tag                        │
│ • Classify merged line (kind + is_thought)              │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│ Pass 1b: Wrap Ungrouped Lines                           │
│ • Convert non-grouped AttributedLine → DialogueLine     │
│ • Classify each individually                            │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│ Pass 2: Merge Adjacent Same-Speaker Quotes              │
│ • If config.merge_adjacent_same_speaker=True:           │
│   • Adjacent lines with same speaker_id                 │
│   • Both kind="spoken" AND raw.quoted=True              │
│   • No scene break between attributed lines             │
│   → Concatenate raw_text, combine stripped_tag          │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│ D2: LLM Rewriting (Stub)                                │
│ • If llm_fallback=True: call LLM (not implemented)      │
│ • Else: return unchanged with rewritten=False           │
└─────────────────────────────────────────────────────────┘
         │
         ▼
list[DialogueLine]  ← Corpus E
```

---

## Classification Logic (`classify_line`)

**Order of evaluation** (first match wins):

| Priority | Condition | Kind | is_thought |
|----------|-----------|------|------------|
| 1 | `raw.scare_quote == True` | `narration` | False |
| 2 | `raw.italic == True` AND `raw.quoted == False` | `thought`* / `narration`* | True / False |
| 3 | `attributed.speaker_id is not None` | `spoken` | False |
| 4 | `raw.quoted == True` | `spoken` | False |
| 5 | (default) | `narration` | False |

*\*Italic heuristic (`_is_thought_line`):*
- Word count ≥ `thought_min_words` (default 3) → `thought`
- Ends with punctuation (`.`, `!`, `?`, `…`, `—`, `–`) → `thought`
- Otherwise → `narration` (emphasis)

**Key design decisions:**
- Scare quotes **always** narration (even if Stage 4 erroneously assigned speaker)
- Full-line italic wins over speaker attribution for thought detection
- Speaker-attributed → spoken (handles `"I can't lose," John thought`)
- Quoted but no speaker → spoken (untagged dialogue)

---

## Pass 1: Group ID Merging (`merge_split_quotes`)

**Input:** Lines sharing `RawLine.group_id` (from Stage 2)

**Process:**
1. Group all lines by `group_id` with absolute indices
2. For each group, split into sub-groups at `scene_break_before`
3. For each sub-group:
   - Collect `tag_of` indices → `tag_indices` set
   - Dialogue lines = lines whose index ∉ `tag_indices`
   - Tag lines = `attributed[idx]` for `idx in tag_indices`
   - Concatenate dialogue text with space separator
   - Combine tag texts into `stripped_tag`
   - Classify using first dialogue line's properties

**Output:** `DialogueLine` with:
- `raw_text`: merged dialogue text
- `stripped_tag`: combined attribution tag text (or None)
- `kind`: `spoken` / `thought` / `narration`
- `is_thought`: boolean
- `rewritten`: False

**Edge cases handled:**
- Groups spanning scene breaks → split before merging
- Multiple tag lines in one group → all concatenated
- Tag line first in group → correctly identified via `tag_of` index
- Group with only tag lines → returns empty (consumed indices tracked)

---

## Pass 2: Adjacent Same-Speaker Merging (`merge_adjacent_same_speaker`)

**Enabled by:** `config.merge_adjacent_same_speaker` (default True)

**Merge conditions (ALL must be true):**
1. Current line: `kind == "spoken"` AND `raw.quoted == True`
2. Next line: `kind == "spoken"` AND `raw.quoted == True`
3. Both speaker assignments came from explicit name tags and have the same `speaker_id`
4. Both source lines are in the same chapter and paragraph
5. No `scene_break_before` on next attributed line
6. Next line's attributed index > current's attributed index

Separately tagged dialogue across paragraph boundaries stays separate to preserve turn boundaries and source references. Quotes split by an attribution tag within one `group_id` are still merged in Pass 1.

When a same-paragraph narration clause starts with a comma immediately after a tagged quote, the stripped attribution tag is restored to the clause (for example, `Lin Feng said, smiling.`) so it is not exported as a dangling fragment.

**Why `raw.quoted` check?** Prevents merging narration lines that happen to have a `speaker_id` from context (e.g., "John walked in." attributed to John via nearest-narration).

**Merging:**
- `raw_text` concatenated with space
- `stripped_tag` concatenated with space (if both have tags)
- Other fields from first line

---

## D2: LLM Rewriting (`rewrite_dialogue`)

**Stub implementation** — returns lines unchanged with `rewritten=False`

**Config flags** (in `DialogueConfig`):
```python
llm_fallback: bool = False           # Enable LLM rewriting
llm_model: str = "gpt-4o-mini"       # Model to use
llm_confidence_threshold: float = 0.7
```

**Future implementation:**
```python
# For each line:
if kind == "spoken" and looks_like_reported_speech(text):
    rewritten = llm_convert_to_direct(text)
    line = replace(line, raw_text=rewritten, rewritten=True)
elif kind == "narration" and looks_like_narrated_thought(text):
    rewritten = llm_convert_to_thought(text)
    line = replace(line, raw_text=rewritten, kind="thought", is_thought=True, rewritten=True)
```

---

## Configuration (`DialogueConfig`)

```python
@dataclass(frozen=True)
class DialogueConfig:
    # D1: Classification method
    classifier: Literal["rules", "bart_zeroshot"] = "rules"
    confidence_threshold: float = 0.7
    device: str = "auto"
    batch_size: int = 16
    
    # D2: LLM rewriting (stubbed)
    llm_fallback: bool = False
    llm_model: str = "gpt-4o-mini"
    llm_confidence_threshold: float = 0.7
    
    # Quote merging
    merge_adjacent_same_speaker: bool = True
    
    # Thought classification
    thought_min_words: int = 3
```

**YAML (`pipeline1.yaml`):**
```yaml
dialogue:
  classifier: "rules"
  confidence_threshold: 0.7
  device: "auto"
  batch_size: 16
  llm_fallback: false
  llm_model: "gpt-4o-mini"
  llm_confidence_threshold: 0.7
  merge_adjacent_same_speaker: true
  thought_min_words: 3
```

---

## Output: `DialogueLine` (from `models.py`)

```python
@dataclass
class DialogueLine:
    attributed_line: AttributedLine   # Full chain back to RawLine
    kind: str                         # "narration" | "spoken" | "thought"
    is_thought: bool = False          # True iff kind == "thought"
    raw_text: str = ""                # Normalized text (merged, tags stripped)
    stripped_tag: Optional[str] = None  # Attribution tag(s) removed
    rewritten: bool = False           # True if D2 LLM modified
```

**Preserves full lineage:**
- `dialogue_line.attributed_line` → Corpus D
- `dialogue_line.attributed_line.cued_line` → Corpus C
- `dialogue_line.attributed_line.cued_line.raw_line` → Corpus B
- All mentions, cues, POV, speaker info accessible

---

## API

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import cues_to_attributed, SpeakerConfig
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.config import load_config

# Full pipeline to Stage 5
cfg = load_config("configs/pipeline1.yaml")

prep = preprocess("novel.txt", cfg.preprocess)
inv = build_inventory(prep, cfg.characters)
beats = split_boundary(prep, cfg.boundary)
cues = annotate_cues(beats, inv, cfg.cues)
attributed = cues_to_attributed(cues, inv, cfg.speaker)
dialogue = attributed_to_dialogue(attributed, cfg.dialogue)

# Access
for dl in dialogue:
    print(f"[{dl.kind}] {dl.raw_text[:80]}")
    if dl.stripped_tag:
        print(f"  (tag: {dl.stripped_tag[:60]})")
    if dl.is_thought:
        print(f"  ← THOUGHT")
```

---

## Convenience Function

```python
from src.converter.c5_dialogue import attributed_to_dialogue

dialogue = attributed_to_dialogue(attributed, config.dialogue)
```

---

## Example Output

```
Dialogue Lines (Corpus E): 291
  Kind distribution: {'narration': 213, 'spoken': 78}
  Lines with stripped tags: 75
  Rewritten lines (D2): 0

Sample:
[narration] Lin Feng stood in the courtyard.
[spoken] "I will win." (tag: Lin Feng said)
[spoken] "Good." (tag: The Elder replied)
[thought] I must win.
[narration] He really hated losing.
[spoken] "Who goes there?" (tag: a guard asked)
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Pass 1: group_id first** | Stage 2 already correctly grouped split quotes with tags |
| **Pass 2: adjacent same-speaker** | Handles untagged consecutive dialogue by same speaker |
| **`raw.quoted` guard in Pass 2** | Prevents merging attributed narration with dialogue |
| **Scene break split before tag extraction** | Tags don't cross scene boundaries |
| **Italic heuristic: word_count OR punctuation** | Catches fragments like `*No...*` while rejecting emphasis `*really*` |
| **Scare quotes always narration** | Defensive: overrides any erroneous speaker assignment |
| **Speaker attribution → spoken** | Handles internal monologue with speaker: `"I can't lose," John thought` |
| **D2 stub only** | LLM cost/latency; `llm_fallback` opt-in for production |

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `dataclasses.replace` | Immutable updates for merged lines |
| `collections.defaultdict` | Grouping by group_id |
| `re` | Punctuation detection |

---

## Testing

```bash
# Unit tests
PYTHONPATH=. pytest tests/convert/test_5_dialogue.py -v

# Key test categories:
# - Classification: scare_quote→narration, italic→thought/emphasis, speaker→spoken, quoted→spoken
# - Pass 1: pre-tag merge, post-tag merge, internal tag, scene break split, tag exclusion
# - Pass 2: adjacent same-speaker merge, no-merge diff speakers, narration between, scene break between
# - Edge cases: scare quotes never spoken, italic monologue→thought, raw_text preserved, stripped_tag preserved
# - Config: thought_min_words threshold, defaults, YAML loading, overrides
# - Integration: Re:Zero, Antimemetics (marked slow)
```

---

## Next Stage Input

`list[DialogueLine]` (Corpus E) feeds **Stage 6 (c6_emotions)**:
- `kind == "spoken" or "thought"` → emotion tagging
- `stripped_tag` + neighboring lines → context for emotion model
- `raw_text` → emotion trigger spans
- `is_thought` → distinguishes internal vs external emotion
- `attributed_line.speaker_id` → character-specific emotion profiles
- `attributed_line.cued_line.loc_cue` / `time_cue` → situational context

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Italic heuristic** | Word count ≥3 OR punctuation endings; may misclassify emphasis (`*really*`) as narration or fragments (`*No...`) as thought |
| **Scare quote override** | Scare quotes always forced to narration even if Stage 4 assigned speaker (defensive) |
| **Adjacent merge guard** | Only merges `kind="spoken"` + `raw.quoted=True`; prevents merging attributed narration but misses untagged same-speaker narration |
| **Scene break awareness** | Pass 1 splits groups at scene breaks; Pass 2 checks `scene_break_before` on attributed lines — consistent but may split mid-conversation |
| **D2 LLM stubbed** | `llm_fallback=True` returns `rewritten=False` unchanged; no actual rewriting implemented |