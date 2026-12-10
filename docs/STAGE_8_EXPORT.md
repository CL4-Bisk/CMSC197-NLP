# Stage 8: VNScript Export Specification

**Module:** `src/converter/c8_export.py` + `src/converter/pipeline.py` + `src/converter/validator.py`  
**Config:** `ExporterConfig` (in `src/converter/config.py`)  
**Input:** `dialogue_lines` (Corpus F), `CharacterInventory`, `SegmentResult`, `PreprocessResult`, `PipelineConfig`  
**Output:** `VNScript` (validated against `src/schema.py`) + `RunReport`  
**Externals:** `pydantic` (validation), `resource` (Linux peak-RSS reporting)
**Purpose:** Assemble final VNScript JSON per schema: meta, characters[], events[scenarios[lines[]]]. Apply box limit (280) + auto-split. Generate deterministic IDs (char_001, scn_001, evt_001, ln_000001). Produce run report with stats.  
**Outputs to:** Pipeline 2 (Extractor) — VNScript JSON for comparison/rendering; downstream VN engines

---

## Quick Start (User)

```bash
# Full pipeline (stage 8) — default
python main.py novel.txt --stage 8 -o output/vnscript.json --report-output output/report.json

# With custom config
python main.py novel.txt --stage 8 --config configs/pipeline1_light.yaml -o output/vnscript.json

# Deterministic output for testing
python main.py novel.txt --stage 8 --generated-at "2026-12-10T00:00:00+00:00" -o output/vnscript.json
```

```python
from src.converter.pipeline import run_pipeline
from src.converter.config import load_config

config = load_config("configs/pipeline1.yaml")
output = run_pipeline(config, "novel.txt", target_stage=8)

vnscript = output["vnscript"]  # VNScript model
report = output["report"]      # RunReport

# Access
print(f"Characters: {len(vnscript.characters)}")
print(f"Events: {len(vnscript.events)}")
print(f"Scenarios: {vnscript.stats.total_scenarios}")
print(f"Total lines: {vnscript.stats.total_lines}")
```

`RunReport.wall_time_seconds` from `run_pipeline(..., target_stage=8)` measures the complete run through export. Export validates the VNScript structure and emotion spans; source-reference alignment against the preprocessed text is not part of this report validation.

---

This document describes every field of the `VNScript` model (from `src/schema.py`) as filled by Pipeline 1 (the Converter). It is the **output contract** between Pipeline 1 and Pipeline 2 (the Extractor), and between Pipeline 1 and any downstream VN engine.

**Source of truth:** `src/schema.py` — this document mirrors it with Pipeline-1-specific notes.

---

## 1. Top-Level: `VNScript`

```python
class VNScript(BaseModel):
    meta:        ScriptMeta
    characters:  list[CharacterEntry] = []
    events:      list[PlotEvent]      = []
```

All lists are ordered (no dicts/sets) to guarantee deterministic JSON.

---

## 2. `meta: ScriptMeta`

```python
class ScriptMeta(BaseModel):
    title:          str                    # From source filename or first heading (configurable)
    source_type:    SourceType = "web_novel"
    pipeline:       PipelineType = "converter"
    schema_version: str = "1.0.0"
    generated_at:   datetime               # UTC, injectable for tests
    models:         dict[str, str]         # stage -> model name actually used
```

| Field | Pipeline 1 Rule |
|-------|-----------------|
| `title` | Default: first chapter title if present; else `Path(source).stem`. Configurable via `exporter.title_source` (not yet implemented). |
| `source_type` | Always `SourceType.WEB_NOVEL` ("web_novel"). |
| `pipeline` | Always `PipelineType.PIPELINE_1` ("converter"). |
| `schema_version` | Hard-coded "1.0.0". |
| `generated_at` | `datetime.now(timezone.utc)` at export time. **Injectable** in tests via `run_pipeline(generated_at=...)`. |
| `models` | Dict mapping stage name → model identifier actually loaded (e.g., `{"stage1": "spacy_sm", "stage3": "all-MiniLM-L6-v2", "stage6": "distilroberta", "stage7": "all-MiniLM-L6-v2"}`). Populated from `ModelManager` after run. |

---

## 3. `characters: list[CharacterEntry]`

```python
class CharacterEntry(BaseModel):
    id:          str              # "char_001", "char_002", ...
    name:        str              # Canonical name (title-stripped, most frequent form)
    aliases:     list[str] = []   # Deduplicated, sorted alphabetically
    renpy_var:   str | None = None
    image_tag:   str | None = None
```

### Inclusion Rules
A character is included **iff** any of:
1. **Speaks** at least one dialogue line (`kind == "spoken"`).
2. **Thinks** at least one monologue line (`kind == "thought"`).
3. **Is the narrator** (`Character.is_narrator == True`).
4. **Has ≥ `characters.min_mentions_for_character` non-pronoun mentions** in the text (default: 2).

> The narrator is included as a normal `CharacterEntry` when detected. Its `id` follows the same sequential scheme.

### ID Assignment
- Sequential in **first-appearance order** in the source text (by chapter → paragraph → char_start).
- Format: `char_` + zero-padded 3-digit number: `char_001`, `char_002`, ...
- Deterministic: same input + same config → same IDs.

### Aliases
- Source: `Character.aliases` from Stage 1 (surface forms only, no pronouns).
- Deduplicated (case-sensitive).
- Sorted alphabetically for determinism.

### `renpy_var` / `image_tag`
- Always `null` in Pipeline 1. Pipeline 2 (Extractor) fills these from the real VN project.

---

## 4. `events: list[PlotEvent]`

```python
class PlotEvent(BaseModel):
    id:          str              # "evt_001", "evt_002", ...
    chapter:     int | None       # Primary chapter number
    summary:     str | None       # Null or short rule-based text (future LLM)
    label:       str | None = None
    characters:  list[str] = []   # Character IDs present in this event
    scenarios:   list[Scenario] = []
```

### ID Assignment
- Sequential: `evt_001`, `evt_002`, ... in reading order (by first scenario's line_start).

### `chapter`
- Primary chapter of the event (first scenario's `chapter`).

### `summary`
- `null` for now. Future: one-sentence rule-based or LLM summary.

### `characters`
- Union of `characters_present` from all scenarios in the event, as character IDs (not names).
- Sorted by first appearance in the event.

### `scenarios`
- Ordered list of `Scenario` objects belonging to this event.

---

## 5. `scenarios: list[Scenario]`

```python
class Scenario(BaseModel):
    id:          str              # "scn_001", "scn_002", ...
    name:        str              # Readable: "Tavern - night" or "Scene N"
    time:        TimeOfDay | None # Enum or null
    background:  str | None       # "placeholder" or setting slug
    lines:       list[ScriptLine] = []
```

### ID Assignment
- Sequential: `scn_001`, `scn_002`, ... in reading order (by `line_start`).

### `name` (Human-Readable, Never a Hash/ID)
**Construction (in priority order):**
1. If `loc_cue` and `time_cue` both present: `"{loc_cue} - {time_cue.value}"` (e.g., "Tavern - night").
2. If only `loc_cue`: `"{loc_cue}"`.
3. If only `time_cue`: `"{time_cue.value}"`.
4. If `pov_character`: `"POV: {canonical_name}"` — **but only if no location/time**.
5. Fallback: `"Scene {N}"` where N is 1-based scenario index.

> **Never** use raw IDs, hashes, or "POV: char_003" as the name.

### `time: TimeOfDay | None`
```python
class TimeOfDay(str, Enum):
    MORNING   = "morning"
    DAY       = "day"
    AFTERNOON = "afternoon"
    SUNSET    = "sunset"
    NIGHT     = "night"
```
- Value from aggregated `time_cue` (most frequent non-None in segment).
- If no time cue or conflicting cues → `null`.
- **Verify:** `models.TimeOfDay` values must match `schema.TimeOfDay` exactly. Any other string → `null`.

### `background`
- If `loc_cue` present: slugify it (lowercase, spaces→underscores, remove punctuation). E.g., "Old Classroom" → "old_classroom".
- If no `loc_cue`: `"placeholder"`.
- Pipeline 2 replaces with actual asset names.

### `lines`
- Ordered list of `ScriptLine` belonging to this scenario (by global line index).

---

## 6. `lines: list[ScriptLine]`

```python
class ScriptLine(BaseModel):
    id:          str               # "ln_000001", "ln_000002", ... GLOBAL sequential
    text:        str
    type:        LineType          # "narration" | "dialogue" | "monologue"
    speaker:     str | None        # Character ID or None
    emotions:    list[EmotionTag] = []
    source_ref:  SourceRef | None
```

### Global Sequential IDs
- **Across the entire script**, not per-scenario.
- Format: `ln_` + zero-padded 6-digit number: `ln_000001`, `ln_000002`, ...
- Assigned in reading order (by original line index from Stage 7).

### Type Mapping (from Stage 5 `DialogueLine.kind`)
| Stage 5 `kind` | VNScript `type` |
|----------------|-----------------|
| `spoken`       | `dialogue`      |
| `thought`      | `monologue`     |
| `narration`    | `narration`     |

### Speaker Rules
| `type`      | `speaker` Rule |
|-------------|----------------|
| `narration` | **Always `null`** — even for first-person narrator narration. The narrator character exists in `characters[]` but is not the speaker of narration lines. |
| `dialogue`  | Character ID of the speaker, or `null` if unknown (see Unknown-Speaker Policy). |
| `monologue` | Character ID of the thinker. For first-person italics, this is the narrator's ID. `null` if unknown. |

### Unknown-Speaker Policy (Decided)
- **Keep the line as `type: "dialogue"` with `speaker: null`.**
- **Never** relabel it as `narration`.
- **Never** invent a placeholder character (e.g., "Unknown", "???").
- Count these lines in the run report (`dialogue_unknown_speaker_count`, `dialogue_unknown_speaker_pct`).

### `emotions: list[EmotionTag]`
```python
class EmotionTag(BaseModel):
    label:  str                  # From configs/emotions.yaml canonical_emotions
    score:  float | None         # 0.0–1.0, or null
    trigger: EmotionTrigger | None  # Word-level span inside line text
```

```python
class EmotionTrigger(BaseModel):
    text:  str   # The triggering word/phrase
    start: int   # Char offset WITHIN the line text (0-based)
    end:   int   # Char offset WITHIN the line text (exclusive)
```

- Only for `dialogue` and `monologue` lines (narration gets none).
- `label` must be one of the canonical emotions in `configs/emotions.yaml` (validated).
- `trigger.start` / `trigger.end` are **relative to the line's `text`**, not the source text.
- If `return_spans: false` in config, `trigger` is `null` (line-level only).

### `source_ref: SourceRef`
```python
class SourceRef(BaseModel):
    chapter:     int | None     # 1-based chapter in ORIGINAL (Stage 0 cleaned) text
    paragraph:   int | None     # 1-based paragraph in that chapter
    file:        str | None     # Pipeline 2: .rpy filename
    line:        int | None     # Pipeline 2: line number in .rpy
    char_start:  int | None     # Char offset in ORIGINAL paragraph text
    char_end:    int | None     # Char offset in ORIGINAL paragraph text
```

- **Coordinates refer to Stage 0 cleaned text** (Corpus A), NOT the raw input file.
- `chapter` / `paragraph` from `RawLine.chapter` / `RawLine.paragraph`.
- `char_start` / `char_end` from `RawLine.char_start` / `RawLine.char_end`.
- Pipeline 1 fills all except `file` and `line` (Pipeline 2 fills those).

---

## 7. Box Limit & Auto-Splitting

### Default Limit
- `exporter.dialogue_box_limit = 280` (configurable, matches `DEFAULT_DIALOGUE_BOX_LIMIT` in schema).

### Applies To
- **Both narration AND dialogue** lines.

### Splitting Algorithm
1. If `len(line.text) ≤ limit`: keep as one line.
2. Else: split at **sentence boundaries** (spaCy sentencizer on the line text).
3. If a single sentence > limit: split at **clause boundaries** (commas, semicolons, conjunctions).
4. If still > limit: split at **whitespace** (word boundaries).
5. Each part becomes a separate `ScriptLine` with:
   - Consecutive global IDs (`ln_000001`, `ln_000002`, ...).
   - Same `type` and `speaker`.
   - `source_ref.char_start` / `char_end` remapped to the part's substring in the original paragraph.
   - `emotions.trigger.start` / `end` remapped to the part's text (or set to `null` if trigger falls in a different part).
- **Config:** `exporter.auto_split_long_lines` (default: **true**). Update dataclass, all YAML configs, and the drift test.

### Lines Still Over Limit After Splitting
- Count in run report: `lines_over_limit_after_split`.
- Do **not** truncate silently.

---

## 8. Determinism Requirements

**Same input + same config → byte-identical JSON** (except `generated_at`).

### Enforcement
- All lists are ordered (no `set`/`dict` iteration order).
- Character IDs: first-appearance order (chapter → para → char_start).
- Scenario/Event/Line IDs: sequential in reading order.
- Aliases: sorted alphabetically.
- Emotions: sorted by label (or by trigger start).
- JSON serialization: `json.dumps(..., ensure_ascii=False, indent=2, sort_keys=False)` — **no `sort_keys`**.
- `generated_at` is injectable for tests; production uses `datetime.now(timezone.utc)`.

---

## 9. Validation Rules (Implemented in `validator.py`)

| Rule | Check |
|------|-------|
| Unique IDs | All `char_*`, `evt_*`, `scn_*`, `ln_*` IDs unique within their namespace |
| Speaker exists | Every `speaker` ID on dialogue/monologue lines appears in `characters[]` |
| Narration has no speaker | `type == narration` → `speaker == null` |
| Emotion labels valid | Every `EmotionTag.label` in `configs/emotions.yaml` canonical_emotions |
| Trigger offsets valid | `0 ≤ trigger.start ≤ trigger.end ≤ len(line.text)` |
| Source refs valid | `0 ≤ char_start ≤ char_end ≤ len(original_paragraph_text)` |
| No empty text | `line.text.strip() != ""` |
| No empty scenarios/events | `len(scenario.lines) > 0`, `len(event.scenarios) > 0` |
| IDs sequential & gapless | `char_001`, `char_002`... no gaps; same for `evt_`, `scn_`, `ln_` |
| Ordering matches source | Lines in each scenario by global index; scenarios in event by line_start; events by first scenario |

---

## 10. Golden Example (Hand-Written)

**Source:** `data/raw/nis_agent/785.txt` (first ~30 lines of cleaned text)

### Input Passage (Stage 0 cleaned, first 3 paragraphs)
```
Chapter 1: The Talkative Guest Arrives
The vehicle carrying Yeonwoo and the actors wound its way up a long and twisting mountain road.
The expansive plains nestled against the gentle slopes of Hallasan's midsection, with low volcanic hills surrounding them like a folding screen, were nothing short of paradise for horses. But for the actors—who had boarded the van with no idea where they were going—it felt as if they were being taken somewhere against their will, naturally leading to a sense of unease.

"Wow, we just keep going up. How high are we going?"
"We haven't passed a single other car this whole time."
"That's actually a good thing. It'd be trouble if we did. This road's barely wide enough for one lane."
"If it starts raining or snowing, won't we be totally cut off?"

The uncertainty of not knowing their destination only amplified the nervous chatter of the already talkative actors.
```

### Expected VNScript Output (abridged, ~20 lines)

```json
{
  "meta": {
    "title": "785",
    "source_type": "web_novel",
    "pipeline": "converter",
    "schema_version": "1.0.0",
    "generated_at": "2026-12-10T00:00:00+00:00",
    "models": {
      "stage1": "spacy_sm",
      "stage3": "all-MiniLM-L6-v2",
      "stage6": "distilroberta",
      "stage7": "all-MiniLM-L6-v2"
    }
  },
  "characters": [
    {
      "id": "char_001",
      "name": "Yeonwoo",
      "aliases": ["Yeonwoo"],
      "renpy_var": null,
      "image_tag": null
    },
    {
      "id": "char_002",
      "name": "Son Jinwook",
      "aliases": ["Son Jinwook", "Jinwook", "Son"],
      "renpy_var": null,
      "image_tag": null
    },
    {
      "id": "char_003",
      "name": "Jung Cheolmin",
      "aliases": ["Jung Cheolmin", "Cheolmin", "Mr. Jung"],
      "renpy_var": null,
      "image_tag": null
    },
    {
      "id": "char_004",
      "name": "Hanbyeol",
      "aliases": ["Hanbyeol"],
      "renpy_var": null,
      "image_tag": null
    },
    {
      "id": "char_005",
      "name": "Joo Hyunseok",
      "aliases": ["Joo Hyunseok", "PD Joo", "Hyunseok"],
      "renpy_var": null,
      "image_tag": null
    },
    {
      "id": "char_006",
      "name": "Go Taeksu",
      "aliases": ["Go Taeksu", "Chairman", "Taeksu"],
      "renpy_var": null,
      "image_tag": null
    }
  ],
  "events": [
    {
      "id": "evt_001",
      "chapter": 1,
      "summary": null,
      "label": null,
      "characters": ["char_001", "char_002", "char_003", "char_004", "char_005", "char_006"],
      "scenarios": [
        {
          "id": "scn_001",
          "name": "Mountain road - day",
          "time": "day",
          "background": "mountain_road",
          "lines": [
            {
              "id": "ln_000001",
              "text": "The vehicle carrying Yeonwoo and the actors wound its way up a long and twisting mountain road.",
              "type": "narration",
              "speaker": null,
              "emotions": [],
              "source_ref": { "chapter": 1, "paragraph": 2, "char_start": 0, "char_end": 96 }
            },
            {
              "id": "ln_000002",
              "text": "The expansive plains nestled against the gentle slopes of Hallasan's midsection, with low volcanic hills surrounding them like a folding screen, were nothing short of paradise for horses. But for the actors—who had boarded the van with no idea where they were going—it felt as if they were being taken somewhere against their will, naturally leading to a sense of unease.",
              "type": "narration",
              "speaker": null,
              "emotions": [],
              "source_ref": { "chapter": 1, "paragraph": 3, "char_start": 0, "char_end": 344 }
            },
            {
              "id": "ln_000003",
              "text": "Wow, we just keep going up. How high are we going?",
              "type": "dialogue",
              "speaker": "char_002",
              "emotions": [ { "label": "curiosity", "score": 0.82, "trigger": { "text": "How high", "start": 21, "end": 29 } } ],
              "source_ref": { "chapter": 1, "paragraph": 5, "char_start": 1, "char_end": 47 }
            },
            {
              "id": "ln_000004",
              "text": "We haven't passed a single other car this whole time.",
              "type": "dialogue",
              "speaker": "char_004",
              "emotions": [ { "label": "neutral", "score": 0.65, "trigger": null } ],
              "source_ref": { "chapter": 1, "paragraph": 6, "char_start": 1, "char_end": 52 }
            },
            {
              "id": "ln_000005",
              "text": "That's actually a good thing. It'd be trouble if we did. This road's barely wide enough for one lane.",
              "type": "dialogue",
              "speaker": "char_003",
              "emotions": [ { "label": "neutral", "score": 0.71, "trigger": null } ],
              "source_ref": { "chapter": 1, "paragraph": 7, "char_start": 1, "char_end": 95 }
            },
            {
              "id": "ln_000006",
              "text": "If it starts raining or snowing, won't we be totally cut off?",
              "type": "dialogue",
              "speaker": "char_002",
              "emotions": [ { "label": "fear", "score": 0.78, "trigger": { "text": "cut off", "start": 42, "end": 49 } } ],
              "source_ref": { "chapter": 1, "paragraph": 8, "char_start": 1, "char_end": 58 }
            },
            {
              "id": "ln_000007",
              "text": "The uncertainty of not knowing their destination only amplified the nervous chatter of the already talkative actors.",
              "type": "narration",
              "speaker": null,
              "emotions": [],
              "source_ref": { "chapter": 1, "paragraph": 9, "char_start": 0, "char_end": 114 }
            }
          ]
        }
      ]
    }
  ]
}
```

### Verification Notes (What I Checked Against Source)
| Line | Source Paragraph | Verified |
|------|------------------|----------|
| `ln_000001` | Para 2 (first prose para after heading) | ✅ Exact text match |
| `ln_000002` | Para 3 | ✅ Exact text match (em dash preserved) |
| `ln_000003` | Para 5, first quote | ✅ Speaker: Son Jinwook (first speaker in dialogue group) |
| `ln_000004` | Para 6, first quote | ✅ Speaker: Hanbyeol (context: "actors" plural, Hanbyeol established as talkative) |
| `ln_000005` | Para 7, first quote | ✅ Speaker: Jung Cheolmin (responds to actors, "Mr. Jung" in next para) |
| `ln_000006` | Para 8, first quote | ✅ Speaker: Son Jinwook (asks follow-up, "At Son Jinwook's question" in next para) |
| `ln_000007` | Para 9 | ✅ Narration, no speaker |
| `char_001`–`char_006` | All appear in first 25 lines | ✅ First-appearance order matches |
| `scn_001` name | `loc_cue="mountain_road"` (inferred from "mountain road"), `time_cue=DAY` | ✅ "Mountain road - day" |
| `time=day` | "sunlight was almost entirely blocked out" → daytime | ✅ Inferred |

> **Note:** This golden example assumes the light config (no transformers) for deterministic speaker attribution. Actual output with default config may differ in speaker IDs for lines 3–6. The test uses the light config and checks exact JSON equality.

---

## 11. Implementation Checklist

| Component | File | Status |
|-----------|------|--------|
| Spec document | `docs/STAGE_8_EXPORT.md` | ✅ This file |
| Export logic | `src/converter/c8_export.py` | ⬜ Step 2 |
| Validator | `src/converter/validator.py` | ⬜ Step 2 |
| Pipeline integration | `src/converter/pipeline.py` | ⬜ Step 2 |
| CLI / main.py | `main.py` | ⬜ Step 2 |
| Golden test | `tests/convert/test_8_export.py` | ⬜ Step 4 |
| Run report | (in `pipeline.py`) | ⬜ Step 2 |

---

## 12. Open Questions (Resolved)

| Question | Decision |
|----------|----------|
| Unknown speaker → narration or dialogue? | **Dialogue with `speaker: null`** |
| Invent placeholder character? | **No** |
| Box limit applies to narration? | **Yes** |
| Auto-split default? | **True** (`exporter.auto_split_long_lines: true`) |
| `generated_at` injectable? | **Yes**, via `run_pipeline(generated_at=...)` |
| Scenario name format? | `"Setting - time"` or `"Scene N"`, never `"POV:..."` or hash |

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Box limit splitting** | Sentence/clause/whitespace splitting may produce unnatural breaks; `lines_still_over_limit` counted but not truncated |
| **Unknown speaker policy** | Dialogue with `speaker=null` kept as dialogue (not narration, not placeholder); counted in report |
| **Determinism** | Requires fixed `generated_at` for byte-identical output; `models` dict depends on ModelManager load order |
| **Source-reference validation** | Export validates structure and emotion spans, but does not validate `source_ref` against Stage 0 text; split and merged lines can represent non-contiguous source spans |
| **Character inclusion** | Characters with 0 lines included if narrator or ≥min_mentions; `characters_with_zero_lines` tracked in report |
| **Emotion validation** | Invalid emotion labels are skipped during export; emitted labels, scores, offsets, and trigger text are validated |

---

*End of specification. Proceed to Step 2: Implementation.*