# Stage 3: Cue Annotation (c3_cues)

**Module:** `src/converter/c3_cues.py`  
**Config:** `CuesConfig` (in `src/converter/config.py`)  
**Input:** `list[RawLine]` (Corpus B) + `CharacterInventory` (`registry`, `mention_index`)  
**Output:** `list[CuedLine]` (Corpus C) — adds `mentions`, `loc_cue`, `time_cue`, `pov_character`, inheritance flags  
**Externals:** `sentence-transformers` (optional, for embedding fallback), `numpy`  
**Purpose:** Link mentions to characters with context-weighted scoring; detect setting/time via rules + embeddings; track POV from italic lines; inherit cues across lines with scene-break reset.  
**Outputs to:** Stage 4 (c4_speakers) — `mentions` for attribution candidates, `loc_cue`/`time_cue`/`pov_character` for context

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.config import load_config

prep = preprocess("novel.txt")
inv = build_inventory(prep, CharacterConfig())
beats = split_boundary(prep)
cfg = load_config("configs/pipeline1.yaml")
cues = annotate_cues(beats, inv, cfg.cues)

# Access
for cl in cues:
    if cl.mentions:
        print(f"Mentions: {[f'{m.text}→{m.resolved_to}' for m in cl.mentions]}")
    if cl.loc_cue:
        print(f"Location: {cl.loc_cue} (inherited={cl.loc_inherited})")
    if cl.time_cue:
        print(f"Time: {cl.time_cue.value} (inherited={cl.time_inherited})")
    if cl.pov_character:
        print(f"POV: {cl.pov_character}")
```

```bash
# CLI
python main.py novel.txt --stage 3 -o output.json
```

---

## Pipeline Architecture

---

## Pipeline Architecture

```
Corpus B (RawLine) + CharacterInventory
         │
         ▼
┌──────────────────────────────────────┐
│ For each RawLine:                    │
│ 1. Mention Linking                   │
│    - Weighted registry lookup        │
│    - Context-aware scoring           │
│    - Overlap resolution              │
│ 2. Location Cue                      │
│    - Rule-based keyword match        │
│    - Embedding fallback              │
│    - Inheritance + scene break reset │
│ 3. Time Cue                          │
│    - Rule-based phrase match         │
│    - Inheritance + scene break reset │
│ 4. POV Detection                     │
│    - Explicit from italic lines      │
│    - Inherited from narration focus  │
└──────────────────────────────────────┘
         │
         ▼
list[CuedLine]  ← Corpus C
```

---

## 1. Mention Linking (`_find_mention_candidates`)

**Input:** RawLine text + `CharacterInventory.registry` (alias → Character)

**Algorithm:**
```
For each alias in registry:
  Find all word-boundary occurrences in line.text
  Score = base_weight(context) + tag_bonus
  Keep if score ≥ min_match_score
Resolve overlapping matches (keep highest score)
```

**Context Weights (from config):**

| Context | Default Weight | Rationale |
|---------|----------------|-----------|
| `quoted_dialogue` | 10 | Speaker names in dialogue tags |
| `italic_thought` | 8 | Thinker names in monologue |
| `narration` | 0 (default) / 3 (YAML) | General narration mentions |
| `scare_quote` | -5 | Suppress false positives |
| `near_attribution_tag` | +5 | Bonus if near `he said` etc. (line has `tag_of`) |

**Overlap Resolution:**
- Sort by (start_offset, -score)
- Keep first, skip any that overlap with kept

**Output:** `Mention` objects with `resolved_to = character.id`

---

## 2. Location Cue Detection

### 2.1 Rule-Based (`_detect_setting_rules`)

**Keyword Dictionary** (`SETTING_KEYWORDS` — defined in `src/converter/constants.py`):

The setting keyword dictionary is maintained in `constants.py` as the single source of truth. It maps 37 setting names to their associated keywords:

| Category | Settings |
|----------|----------|
| **Cultivation** | sect courtyard, training ground, alchemy lab, spirit beast forest, ancient ruins, secret realm, cultivation cave, meditation chamber, auction house, scripture pavilion, grand hall, throne room, imperial palace |
| **General** | forest at night, forest day, mountain path, city street, restaurant, inn bedroom, tavern, market, battlefield, cave, river, lake, cliff, valley, desert, snowfield |
| **Indoor** | bedroom, study, meeting room, dining hall, library, laboratory, prison cell, dungeon |

**Algorithm:**
- Lowercase line text
- Find all matching keywords via reverse index (`_KEYWORD_TO_SETTING`, also in `constants.py`)
- Return setting with longest matching keyword (most specific)

### 2.2 Embedding Fallback (`_detect_setting_embedding`)

**When:** Rule-based returns None AND `method` in ("embedding", "hybrid")

**Algorithm:**
- Encode line text with `all-MiniLM-L6-v2`
- Cosine similarity to pre-computed setting embeddings
- Return best if similarity ≥ `embedding_threshold` (default 0.65)
- Skips if text < 10 chars

### 2.3 Inheritance

```python
if loc_cue is None and config.setting.inherit:
    loc_cue = current_setting
    loc_inherited = True
elif loc_cue is not None:
    current_setting = loc_cue
    loc_inherited = False
```

### 2.4 Scene Break Reset

```python
if raw_line.scene_break_before:
    current_setting = None
    current_time = None
    current_pov = None
```

---

## 3. Time Cue Detection (`_detect_time_rules`)

**Phrase Dictionary** (`TIME_PHRASES` — defined in `src/converter/constants.py`):

The time phrase dictionary is maintained in `constants.py` as the single source of truth. It maps 5 `TimeOfDay` enum values to their associated phrases:

| TimeOfDay | Example Phrases |
|-----------|-----------------|
| **MORNING** | dawn, sunrise, early morning, morning light, first light, break of day, crack of dawn, dewy morning, morning mist, mid-morning, late morning |
| **DAY** | midday, noon, daytime, broad daylight, high sun, sun high |
| **AFTERNOON** | afternoon, late afternoon, mid-afternoon, waning afternoon, early evening, afternoon sun |
| **SUNSET** | sunset, dusk, twilight, evening, sun set, golden hour, fading light, dim light, nightfall approaches, vesper |
| **NIGHT** | night, midnight, darkness, pitch black, moonlight, starlight, dead of night, late night, deep night, witching hour, small hours |

**Algorithm:**
- Sort all phrases by length descending
- First match wins (longer phrases = more specific)
- Inheritance + scene break reset same as location

---

## 4. POV Tracking

**Explicit POV (from italic/monologue):**
```python
if raw_line.italic:
    if mentions:
        pov_character = mentions[0].resolved_to  # Explicit mention in thought
        current_pov = pov_character
    else:
        pov_character = current_pov  # Inherit from narration focus
```

**Narration Focus Tracking (updates `current_pov` but doesn't set `pov_character` on non-italic lines):**
```python
if mentions and not raw_line.italic:
    current_pov = mentions[0].resolved_to  # Update internal tracking
```

**Scene Break Reset:** `current_pov = None`

**Key behavior:** Only italic lines get `pov_character` set in output. Narration lines update the internal `current_pov` tracker but don't expose it as `pov_character` (prevents narration focus from being confused with explicit POV).

---

## Configuration (`CuesConfig`)

```python
@dataclass(frozen=True)
class CuesConfig:
    mention_linking: MentionLinkingConfig = field(default_factory=MentionLinkingConfig)
    setting: SettingConfig = field(default_factory=SettingConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    pov: POVConfig = field(default_factory=POVConfig)

@dataclass(frozen=True)
class MentionLinkingConfig:
    min_match_score: int = 8
    context_weights: ContextWeights = field(default_factory=ContextWeights)

@dataclass(frozen=True)
class ContextWeights:
    quoted_dialogue: int = 10
    italic_thought: int = 8
    narration: int = 0
    scare_quote: int = -5
    near_attribution_tag: int = 5

@dataclass(frozen=True)
class SettingConfig:
    method: Literal["rules", "embedding", "hybrid"] = "hybrid"
    embedding_threshold: float = 0.65
    keyword_dict_path: str = "auto"
    inherit: bool = True
    reset_on_scene_break: bool = True

@dataclass(frozen=True)
class TimeConfig:
    method: Literal["rules", "dateparser"] = "rules"
    inherit: bool = True
    reset_on_scene_break: bool = True

@dataclass(frozen=True)
class POVConfig:
    track_explicit: bool = True
    track_dialogue_speaker: bool = True
```

---

## YAML Configuration (`pipeline1.yaml`)

```yaml
cues:
  mention_linking:
    min_match_score: 3
    context_weights:
      quoted_dialogue: 10
      italic_thought: 8
      narration: 3
      scare_quote: -5
      near_attribution_tag: 5

  setting:
    method: "hybrid"
    embedding_threshold: 0.65
    keyword_dict_path: "auto"
    inherit: true
    reset_on_scene_break: true

  time:
    method: "rules"
    inherit: true
    reset_on_scene_break: true

  pov:
    track_explicit: true
    track_dialogue_speaker: true
```

---

## Output: `CuedLine` (from `models.py`)

```python
@dataclass
class CuedLine:
    raw_line: RawLine
    mentions: list[Mention] = field(default_factory=list)
    loc_cue: Optional[str] = None          # e.g., "sect courtyard"
    time_cue: Optional[TimeOfDay] = None   # e.g., TimeOfDay.MORNING
    time_inherited: bool = False
    loc_inherited: bool = False
    pov_character: Optional[str] = None    # Character ID
```

---

## API

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.config import load_config

# Full pipeline
prep = preprocess("novel.txt")
inv = build_inventory(prep, CharacterConfig())
beats = split_boundary(prep)
cfg = load_config("configs/pipeline1.yaml")
cues = annotate_cues(beats, inv, cfg.cues)

# Convenience: run Stage 0 + 1 + 2 + 3 in one call
from src.converter.c3_cues import preprocess_to_cues
cues, inventory = preprocess_to_cues("novel.txt")

# Access
for cl in cues:
    if cl.mentions:
        print(f"Mentions: {[f'{m.text}→{m.resolved_to}' for m in cl.mentions]}")
    if cl.loc_cue:
        print(f"Location: {cl.loc_cue} (inherited={cl.loc_inherited})")
    if cl.time_cue:
        print(f"Time: {cl.time_cue.value} (inherited={cl.time_inherited})")
    if cl.pov_character:
        print(f"POV: {cl.pov_character}")
```

---

## Example Output

```
Line 0: "Lin Feng stood in the sect courtyard."
  mentions: [lin feng → char_8322d805]
  loc_cue: "sect courtyard" (inherited=False)
  time_cue: None (inherited=True)

Line 4: "*The morning light glinted on his blade,* he thought."
  mentions: []
  loc_cue: "sect courtyard" (inherited=True)
  time_cue: TimeOfDay.MORNING (inherited=False)
  pov_character: "char_8322d805"

Line 8: "The forest at night was dangerous."
  mentions: []
  loc_cue: "forest at night" (inherited=False)
  time_cue: TimeOfDay.NIGHT (inherited=False)
  pov_character: None
```

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `sentence-transformers` | Embedding fallback for setting detection |
| `numpy` | Cosine similarity computation |
| `rapidfuzz` | Not directly used (in transitive deps) |

---

## Testing

```bash
# Unit tests
PYTHONPATH=. pytest tests/convert/test_3_cues.py -v

# All v2 tests
PYTHONPATH=. pytest tests/convert/ -v
```

**Key test categories:**
- Setting detection: rule-based keywords, embedding fallback
- Time detection: phrase matching (longest-first)
- Mention linking: context weights, overlap resolution
- Inheritance: location/time across lines, scene break reset
- POV tracking: explicit from italic, inherited from narration
- Scene break reset: hard reset of all cues

---

## Next Stage Input

`list[CuedLine]` feeds **Stage 4 (c4_speakers)**:
- `mentions` → character candidates for speaker attribution
- `loc_cue` / `time_cue` → context for attribution confidence
- `pov_character` → prior for coreference resolution
- `raw_line.group_id` / `tag_of` → attribution tag linking

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Setting keyword dictionary** | Fixed in `constants.py` (37 settings); new genres/domains need manual extension |
| **Embedding fallback quality** | `all-MiniLM-L6-v2` general-purpose; may confuse similar settings (e.g., "tavern" vs "inn") |
| **Time phrase ambiguity** | Phrases like "morning" in "morning star" or "Good morning" may false-trigger |
| **POV tracking** | Only explicit on italic lines; narration focus (`current_pov`) not exposed in output |
| **Inheritance reset** | Only resets at `scene_break_before`; soft boundaries (time/location change) don't reset |