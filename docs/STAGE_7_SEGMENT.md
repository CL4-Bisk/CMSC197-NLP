# Stage 7: Scenario & Event Segmentation

**Module:** `src/converter/c7_segment.py`  
**Config:** `SegmentConfig` (in `src/converter/config.py`)  
**Input:** Corpus F (`list[DialogueLine]` from Stage 6) — `scene_break_before`, `time_cue`, `loc_cue`, `pov_character`, `speaker_id`, `kind`, `text`  
**Output:** `SegmentResult` — `scenarios: list[Scenario]`, `events: list[Event]`, `line_to_scenario: dict[int, str]`  
**Externals:** `sentence-transformers` (optional, for embedding tiebreaker)  
**Purpose:** Segment narrative into scenarios (scenes) via hard boundaries (scene breaks, time/location/POV changes) + soft boundaries (character presence Jaccard + embeddings). Enforce minimum segment length. Group scenarios into events (chapter/time-gap/character-arc).  
**Outputs to:** Stage 8 (c8_export) — scenarios/events/lines for VNScript assembly

---

## Quick Start (User)

```python
from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import cues_to_attributed, SpeakerConfig
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.c6_emotions import run_emotions
from src.converter.c7_segment import segment_scenarios
from src.converter.config import load_config

cfg = load_config("configs/pipeline1.yaml")

prep = preprocess("novel.txt", cfg.preprocess)
inv = build_inventory(prep, cfg.characters)
beats = split_boundary(prep, cfg.boundary)
cues = annotate_cues(beats, inv, cfg.cues)
attributed = cues_to_attributed(cues, inv, cfg.speaker)
dialogue = attributed_to_dialogue(attributed, cfg.dialogue)
dialogue = run_emotions(dialogue, cfg.emotions)
segment_result = segment_scenarios(dialogue, cfg.segment)

# Access
for sc in segment_result.scenarios:
    print(f"{sc.id}: {sc.name} (lines {sc.line_start}-{sc.line_end}, loc={sc.loc_cue}, time={sc.time_cue})")
for evt in segment_result.events:
    print(f"{evt.id}: {evt.name} (scenarios: {evt.scenario_ids})")
```

```bash
# CLI
python main.py novel.txt --stage 7 -o output.json
```

---

## Overview

Stage 7 segments the linear narrative into **scenarios** (scenes) and groups them into **events** (story arcs). It uses the cue annotations from Stage 3 (location, time, POV) and speaker attributions from Stage 4 to detect natural narrative boundaries.

**Key principle:** Hard structural boundaries (scene breaks, time/place shifts, POV changes) always create scenario boundaries. Soft boundaries (character presence shifts) create boundaries only when the resulting segment meets minimum length requirements.

---

## Algorithm

### 1. Feature Extraction
For each `DialogueLine`, extract:
- `scene_break_before` (from Stage 0)
- `time_cue` (from Stage 3, after inheritance)
- `loc_cue` (from Stage 3, after inheritance)
- `pov_character` (from Stage 3)
- `speaker_id` (from Stage 4, for character presence)
- `kind` (narration/spoken/thought)
- `text` (for optional embedding tiebreaker)

### 2. Hard Boundary Detection
A hard boundary is placed **after line i** if the next line (i+1) has a different value for any enabled signal:

| Signal | Config Flag | Condition |
|--------|-------------|-----------|
| Scene break | `scene_break_boundary` | `next.scene_break_before == True` |
| Time change | `time_change_boundary` | `curr.time_cue != next.time_cue` (both non-None) |
| Location change | `location_change_boundary` | `curr.loc_cue != next.loc_cue` (both non-None) |
| POV change | `pov_change_boundary` | `curr.pov_character != next.pov_character` (both non-None) |

**Hard boundaries always create a scenario boundary**, regardless of segment length.

### 3. Soft Boundary Detection (Character Presence Shift)
Only evaluated where no hard boundary exists.

For each potential boundary position, compare character sets in a sliding window:
- `chars_before` = speakers in `[i - window, i]`
- `chars_after` = speakers in `[i + 1, i + 1 + window]`
- **Jaccard similarity** = `|intersection| / |union|`
- If similarity < `presence_jaccard_threshold` → soft boundary

**Soft boundaries only create a scenario if the resulting segment ≥ `min_segment_lines`.**

### 4. Embedding Tiebreaker (Optional)
If `use_embeddings = true`:
- Encode all line texts with `sentence-transformers` model (default: `all-MiniLM-L6-v2`)
- Compute cosine similarity between adjacent lines
- If similarity < `embedding_threshold` and no hard boundary → soft boundary

### 5. Segment Formation & Merging
1. Convert all boundaries (hard ∪ soft) to initial segments
2. Merge segments < `min_segment_lines`:
   - Prefer merging forward (with next segment)
   - Never merge across a hard boundary
   - If at end, merge backward

### 6. Scenario Metadata Aggregation
For each final segment:
| Field | Source |
|-------|--------|
| `name` | `"loc_cue - time_cue - POV:speaker"` (non-None parts) |
| `time_cue` | Most frequent non-None in segment |
| `loc_cue` | Most frequent non-None in segment |
| `pov_character` | Most frequent non-None, fallback to top speaker |
| `characters_present` | Union of all speakers in segment |
| `chapter` | First line's chapter |
| `paragraphs` | (first_para, last_para) |

### 7. Event Grouping
Scenarios grouped into events by `event_grouping` strategy:

| Strategy | Logic |
|----------|-------|
| `chapter` (default) | All scenarios in same chapter = one event |
| `time_gap` | Gap > `max_gap_lines` between scenario end/start = new event |
| `character_arc` | POV change + no character overlap = new event |

---

## Data Models

```python
@dataclass
class Scenario:
    id: str                    # "sc_001", "sc_002", ...
    name: str                  # "tavern - day - POV:char_abc"
    line_start: int            # Inclusive global line index
    line_end: int              # Inclusive
    chapter: int               # Primary chapter
    paragraphs: tuple[int, int] # (start_para, end_para)
    time_cue: TimeOfDay | None
    loc_cue: str | None
    pov_character: str | None  # Character ID
    characters_present: set[str]
    summary: str = ""          # Future: LLM/rule-based summary

@dataclass
class Event:
    id: str                    # "evt_001", "evt_002", ...
    name: str                  # "The Tavern Meeting"
    scenario_ids: list[str]    # Ordered
    chapter_range: tuple[int, int]
    description: str = ""      # Future: multi-line summary

@dataclass
class SegmentResult:
    scenarios: list[Scenario]
    events: list[Event]
    line_to_scenario: dict[int, str]  # line_idx -> scenario_id
```

---

## Configuration

All settings in `configs/pipeline1.yaml` under `segment:`:

```yaml
segment:
  # Hard boundaries (always enforced)
  scene_break_boundary: true
  time_change_boundary: true
  location_change_boundary: true
  pov_change_boundary: true

  # Soft boundary: character presence shift
  character_presence_change: true
  presence_window: 5                 # Lines on each side
  presence_jaccard_threshold: 0.3    # Min similarity to continue

  # Embedding tiebreaker (optional)
  use_embeddings: false
  embedding_model: all-MiniLM-L6-v2
  embedding_threshold: 0.65

  # Minimum segment size
  min_segment_lines: 3

  # Event grouping
  event_grouping: chapter            # "chapter" | "time_gap" | "character_arc"
  max_gap_lines: 50                  # For time_gap strategy
```

### Tuning Recommendations

| Goal | Adjustment |
|------|------------|
| Fewer, longer scenarios | Increase `min_segment_lines` to 5–10 |
| Disable rapid location cuts | Set `location_change_boundary: false` |
| More sensitive character shifts | Lower `presence_jaccard_threshold` to 0.2 |
| Use semantic boundaries | Enable `use_embeddings: true` (adds ~80MB model) |
| Multi-chapter events | Change `event_grouping` to `time_gap` or `character_arc` |

---

## CLI Usage

```bash
# Run full pipeline through Stage 7
python main.py "path/to/novel.txt" --stage 7 -o output.json

# With custom config
python main.py "path/to/novel.txt" --stage 7 --config configs/pipeline1.yaml
```

Output JSON includes:
```json
{
  "stage": 7,
  "chapters": [...],
  "drop_log": [...],
  "lines": [...],           // Corpus F (Stage 6) lines with emotions
  "scenarios": [
    {
      "id": "sc_001",
      "name": "tavern - day - POV:char_abc",
      "line_start": 0,
      "line_end": 45,
      "chapter": 1,
      "paragraphs": [1, 12],
      "time_cue": "day",
      "loc_cue": "tavern",
      "pov_character": "char_abc",
      "characters_present": ["char_abc", "char_def"],
      "summary": ""
    }
  ],
  "events": [
    {
      "id": "evt_001",
      "name": "tavern - day",
      "scenario_ids": ["sc_001", "sc_002", "sc_003"],
      "chapter_range": [1, 1],
      "description": ""
    }
  ],
  "line_to_scenario": {"0": "sc_001", "1": "sc_001", ...}
}
```

---

## Test Results (4 Datasets)

| Dataset | Scenarios | Events | Avg Lines/Sc | Notes |
|---------|-----------|--------|--------------|-------|
| Re:Zero | 52 | 1 | 7.3 | Rapid tavern↔snowfield cuts |
| Flower Bloom | 58 | 1 | 9.0 | Similar rapid alternation |
| Antimemetics | 274 | 10 | 8.2 | **10 chapters → 10 events** |
| NIS Agent | 23 | 1 | 4.9 | Small sample |

**Antimemetics demonstrates proper event grouping** (chapter-based). Others have single chapter = single event.

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Scene break dependency** | Hard boundaries require Stage 0 scene breaks; if Stage 0 misses them, segmentation degrades |
| **POV character often N/A** | Only works when Stage 3 detects explicit POV (italic/monologue) or narrator exists |
| **Rapid location alternation** | Creates many 1-3 line scenarios (tavern↔snowfield↔battlefield); `min_segment_lines` merging helps but loses granularity |
| **Character presence = speaker_id** | Affected by Stage 4 pronoun resolution bugs (high "unknown" in 1st-person works) |
| **Embedding tiebreaker optional** | Disabled by default in light config; adds ~80 MB model when enabled |
| **Event grouping** | Default `chapter` strategy = 1 event per chapter; `time_gap`/`character_arc` need tuning for multi-chapter events |

---

## Future Improvements

- **LLM scenario summaries** — Generate 1-sentence `summary` per scenario
- **Multi-POV per scenario** — Track POV shifts within scenario
- **Scene break detection** — Fix Stage 0 to enable hardest boundary
- **Event naming** — LLM-generated event names from scenario clusters
- **Visualization** — Export scenario/event timeline for debugging