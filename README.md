# Pipeline 1 v2: Web Novel → Structured VN Script

**Version 2** of the converter pipeline with improved modularity, debuggability, and accuracy.

> **Note:** This README documents only validated stages. Stages are added incrementally as they are tested.

---


## Quick Start

### 1. Create Virtual Environment (optional)

```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

#### Pipeline 1
```bash
# Stage 0 only: Preprocessing
python main.py path/to/novel.txt --stage 0

# Stage 0 + 1: Preprocessing + Character Inventory
python main.py path/to/novel.txt --stage 1

# Stage 0 + 1 + 2: Preprocessing + Character Inventory + Boundary Detection
python main.py path/to/novel.txt --stage 2

# Stage 0 + 1 + 2 + 3: + Cue Annotation
python main.py path/to/novel.txt --stage 3

# Stage 0 + 1 + 2 + 3 + 4: Full pipeline up to Speaker Attribution
python main.py path/to/novel.txt --stage 4

# Stage 0 + 1 + 2 + 3 + 4 + 5: Full pipeline up to Dialogue Normalization
python main.py path/to/novel.txt --stage 5
```

---

## Validated Stages

| Stage | Module | Status | Description |
|-------|--------|--------|-------------|
| **0** | `c0_preprocess` | ✅ Validated | Load, clean, chapter-split, scene-break flags, drop log |
| **1** | `c1_inventory` | ✅ Validated | NER + coref + roles → character registry with aliases |
| **2** | `c2_boundary` | ✅ Validated | Quote/sentence split, attribution grouping, scare quote detection |
| **3** | `c3_cues` | ✅ Validated | Mention linking, location/time cues, POV tracking, inheritance |
| **4** | `c4_speakers` | ✅ Validated | Speaker attribution cascade (tag → coref → nearest → alternation → context) |
| **5** | `c5_dialogue` | ✅ Validated | Dialogue normalization (classify, merge split quotes, merge adjacent same-speaker, LLM rewrite stub) |

---

## Output Formats

### Stage 0: PreprocessResult
```json
{
  "stage": 0,
  "chapters": [
    {
      "index": 1,
      "title": "Chapter 1",
      "paragraphs": [
        {"index": 1, "text": "...", "scene_break_before": false}
      ]
    }
  ],
  "drop_log": [
    {"chapter": 1, "paragraph": 5, "reason": "scene_break", "text_preview": "***", "pattern_matched": "..."}
  ]
}
```

### Stage 1: CharacterInventory
```json
{
  "stage": 1,
  "chapters": [...],
  "drop_log": [...],
  "characters": [
    {
      "id": "char_abc123",
      "canonical_name": "Lin Feng",
      "display_name": "Lin Feng",
      "speaker_label": "Lin Feng",
      "kind": "named",
      "aliases": ["Lin Feng", "Young Master Lin", "Feng"],
      "mentions": 42,
      "first_person": false
    }
  ],
  "narrator_id": "char_xyz789",
  "registry": {"lin feng": "char_abc123", "young master lin": "char_abc123"},
  "mention_index": [
    {"text": "Lin Feng", "chapter": 1, "paragraph": 5, "line_idx": 0, "char_start": 10, "char_end": 18, "is_pronoun": false, "resolved_to": "char_abc123"}
  ]
}
```

### Stage 2: Corpus B (RawLine)
```json
{
  "stage": 2,
  "chapters": [...],
  "drop_log": [...],
  "characters": [...],
  "narrator_id": "char_abc123",
  "registry": {"lin feng": "char_abc123"},
  "mention_index": [...],
  "lines": [
    {
      "index": 0,
      "chapter": 1,
      "paragraph": 1,
      "text": "Hello, world!",
      "quoted": true,
      "italic": false,
      "char_start": 1,
      "char_end": 13,
      "scare_quote": false,
      "scene_break_before": false,
      "group_id": 1,
      "tag_of": 2
    },
    {
      "index": 1,
      "chapter": 1,
      "paragraph": 1,
      "text": "he said",
      "quoted": false,
      "italic": false,
      "char_start": 15,
      "char_end": 22,
      "scare_quote": false,
      "scene_break_before": false,
      "group_id": 1,
      "tag_of": null
    }
  ]
}
```

**Line types:**
- `quoted=true, scare_quote=false` → Dialogue
- `scare_quote=true` → Scare quote (e.g., "necessary evil")
- `italic=true` → Internal monologue / thought
- `quoted=false, scare_quote=false, italic=false` → Narration

**Grouping:**
- `group_id` clusters a quote with its attribution tag(s)
- `tag_of` points to the attribution line index (for quotes)
- Internal tags (between two quotes) give both quotes the same `group_id` and `tag_of`

### Stage 3: Corpus C (CuedLine)
```json
{
  "stage": 3,
  "chapters": [...],
  "drop_log": [...],
  "characters": [...],
  "narrator_id": "char_abc123",
  "registry": {"lin feng": "char_abc123"},
  "mention_index": [...],
  "lines": [
    {
      "index": 0,
      "chapter": 1,
      "paragraph": 1,
      "text": "Lin Feng stood in the sect courtyard.",
      "quoted": false,
      "italic": false,
      "char_start": 0,
      "char_end": 38,
      "scare_quote": false,
      "scene_break_before": false,
      "group_id": null,
      "tag_of": null,
      "mentions": [
        {"text": "Lin Feng", "chapter": 1, "paragraph": 1, "line_idx": 0, "char_start": 0, "char_end": 8, "is_pronoun": false, "resolved_to": "char_8322d805"}
      ],
      "loc_cue": "sect courtyard",
      "loc_inherited": false,
      "time_cue": null,
      "time_inherited": true,
      "pov_character": "char_8322d805"
    }
  ]
}
```

**Cue types:**
- `mentions` → linked character mentions with registry IDs
- `loc_cue` → detected setting (e.g., "sect courtyard", "forest at night")
- `time_cue` → TimeOfDay enum (MORNING, DAY, AFTERNOON, SUNSET, NIGHT)
- `pov_character` → explicit POV from italic/monologue lines

### Stage 4: Corpus D (AttributedLine)
```json
{
  "stage": 4,
  "chapters": [...],
  "drop_log": [...],
  "characters": [...],
  "narrator_id": "char_abc123",
  "registry": {"lin feng": "char_abc123"},
  "mention_index": [...],
  "lines": [
    {
      "index": 0,
      "chapter": 1,
      "paragraph": 1,
      "text": "I will win,",
      "quoted": true,
      "italic": false,
      "char_start": 1,
      "char_end": 10,
      "scare_quote": false,
      "scene_break_before": false,
      "group_id": 1,
      "tag_of": 1,
      "mentions": [],
      "loc_cue": "sect courtyard",
      "loc_inherited": false,
      "time_cue": "MORNING",
      "time_inherited": false,
      "pov_character": null,
      "speaker_id": "char_8322d805",
      "speaker_conf": 0.95,
      "speaker_method": "tag"
    }
  ]
}
```

**Attribution fields:**
- `speaker_id` → Character.id or null
- `speaker_conf` → confidence score (0.0-1.0)
- `speaker_method` → "tag" | "coref" | "nearest" | "alternation" | "context" | "llm" | "unknown"

### Stage 5: Corpus E (DialogueLine)
```json
{
  "stage": 5,
  "chapters": [...],
  "drop_log": [...],
  "characters": [...],
  "narrator_id": "char_abc123",
  "registry": {"lin feng": "char_abc123"},
  "mention_index": [...],
  "lines": [
    {
      "index": 0,
      "chapter": 1,
      "paragraph": 1,
      "text": "I will win",
      "quoted": true,
      "italic": false,
      "char_start": 1,
      "char_end": 10,
      "scare_quote": false,
      "scene_break_before": false,
      "group_id": 1,
      "tag_of": 1,
      "mentions": [],
      "loc_cue": "sect courtyard",
      "loc_inherited": false,
      "time_cue": "MORNING",
      "time_inherited": false,
      "pov_character": null,
      "speaker_id": "char_8322d805",
      "speaker_conf": 0.95,
      "speaker_method": "tag",
      "kind": "spoken",
      "is_thought": false,
      "raw_text": "I will win",
      "stripped_tag": "he said",
      "rewritten": false
    },
    {
      "index": 1,
      "chapter": 1,
      "paragraph": 1,
      "text": "*I must win*",
      "quoted": false,
      "italic": true,
      "char_start": 12,
      "char_end": 24,
      "scare_quote": false,
      "scene_break_before": false,
      "group_id": null,
      "tag_of": null,
      "mentions": [],
      "loc_cue": "sect courtyard",
      "loc_inherited": false,
      "time_cue": "MORNING",
      "time_inherited": true,
      "pov_character": "char_8322d805",
      "speaker_id": null,
      "speaker_conf": 0.0,
      "speaker_method": null,
      "kind": "thought",
      "is_thought": true,
      "raw_text": "*I must win*",
      "stripped_tag": null,
      "rewritten": false
    }
  ]
}
```

**Dialogue kinds:**
- `kind="narration"` → Narrative text (no speaker, not quoted)
- `kind="spoken"` → Dialogue with speaker attribution
- `kind="thought"` → Internal monologue (italic, classified as thought)

**Normalization fields:**
- `raw_text` → Original text before normalization (merged split quotes, stripped tags)
- `stripped_tag` → Attribution tag removed during merge (e.g., "he said")
- `rewritten` → True if D2 LLM rewriting was applied (stubbed for now)

---

## Configuration

Edit `configs/pipeline1.yaml`:

### Stage 0: PreprocessConfig
```yaml
preprocess:
  single_newline_paragraphs: false
  drop_noise: true
  extra_noise_patterns: []
```

### Stage 1: CharacterConfig
```yaml
characters:
  ner_model: "spacy_trf"           # spacy_trf | spacy_sm | flair
  coref_model: "fastcoref"         # fastcoref | lingmess | none
  fuzzy_threshold: 85
  title_prefixes: [...]            # Custom title prefixes
  min_mentions_for_character: 2
  narrator_detection: true
  narrator_min_consistency: 0.8
```

### Stage 2: BoundaryConfig
```yaml
boundary:
  sentence_splitter: "spacy"        # "spacy" | "pysbd"
  quote_pairs:                      # Quote styles to detect
    "“": "”"
    '"': '"'
    "«": "»"
    "「": "」"
    "『": "』"
    "‹": "›"
  custom_attribution_verbs: []      # Additional verbs beyond defaults
  max_attribution_distance: 200     # Max chars from quote to tag
  scare_quote_threshold: 4          # Score threshold for scare quotes
  scare_quote_max_tag_distance: 200 # Max distance to tag for scoring
```

### Stage 3: CuesConfig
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
    method: "hybrid"                # "rules" | "embedding" | "hybrid"
    embedding_threshold: 0.65
    keyword_dict_path: "auto"
    inherit: true
    reset_on_scene_break: true

  time:
    method: "rules"                 # "rules" | "dateparser"
    inherit: true
    reset_on_scene_break: true

  pov:
    track_explicit: true
    track_dialogue_speaker: true
```

### Stage 4: SpeakerConfig
```yaml
speaker:
  attribution_window: 3             # Lines back for nearest/context search
  use_alternation: true             # Enable A/B alternation for 2-speaker dialogue
  min_confidence: 0.7               # Threshold to assign speaker
  llm_fallback: false               # Enable LLM fallback for low-confidence
  llm_model: "gpt-4o-mini"
  llm_confidence_threshold: 0.7
```

### Stage 5: DialogueConfig
```yaml
dialogue:
  classifier: "rules"               # "rules" | "bart_zeroshot"
  confidence_threshold: 0.7
  llm_fallback: false               # D2: LLM rewriting (stubbed)
  llm_model: "gpt-4o-mini"
  llm_confidence_threshold: 0.7
  merge_adjacent_same_speaker: true # Merge consecutive same-speaker quoted lines
  thought_min_words: 3              # Minimum words to classify italic as thought
```

### Stage 6 (Future): EmotionConfig
```yaml
emotions:
  model: "nrc"                      # "nrc" | "distilroberta" | "go_emotions"
  return_spans: true
  min_words_for_emotion: 1
  dominant_top_k: 1
  device: "auto"
  batch_size: 16
```

### Stage 7 (Future): SegmenterConfig
```yaml
segmenter:
  method: "embedding"               # "texttiling" | "embedding" | "hybrid"
  window_size: 10
  threshold: 0.5
  use_weak_labels: true             # Use *** breaks from preprocess as weak supervision
  min_segment_length: 3
  time_detection: "rules"
  setting_prototypes: "auto"
  pov_tracking: true
  min_pov_run_lines: 5
  min_pov_run_ratio: 0.2
  pov_persistence_window: 5
```

### ExporterConfig
```yaml
exporter:
  format: "json"                    # "json" | "renpy" | "both"
  output_dir: "data/output"
  dialogue_box_limit: 280
  auto_split_long_lines: false
  include_source_refs: true
  include_emotions: true
  include_stats: true
```

---

## Key Improvements in v2

### Stage 0 (Preprocessing)

| Area | v1 | v2 |
|------|-----|-----|
| **Promo detection** | False positives | Word boundaries + CTA verb + length gate |
| **Scene breaks** | Matched `...` | Only `***`, `---`, `###`, `~~~`, etc. (3+ markers) |
| **Drop logging** | Silent discard | Full audit trail: reason, location, preview, pattern |
| **Document boundaries** | `\f` | `\f\f` with newline padding, logged |

### Stage 1 (Character Inventory)

| Feature | Description |
|---------|-------------|
| **Three-pass extraction** | NER → Affix expansion → Clustering |
| **Affix handling** | Title prefixes (xianxia/general/JP/KR), nickname suffixes |
| **Name conventions** | Western (Given Surname) vs Chinese (Surname Given) |
| **Surname aliases** | Western only (Wheeler → Marion Wheeler); Chinese NOT merged |
| **Coreference** | Optional fastcoref/lingmess for pronoun resolution |
| **Role extraction** | "the elder", "a guard", etc. from narration |
| **Narrator detection** | First-person ratio threshold (default 0.8) |
| **Stable IDs** | MD5 hash of canonical name for cross-run consistency |

### Stage 2 (Boundary Detection)

| Feature | Description |
|---------|-------------|
| **Quote-first splitting** | Dialogue kept whole; narration split by sentence |
| **Attribution grouping** | `group_id` + `tag_of` link quotes to tags |
| **Internal tag handling** | `"A," he said, "B."` → same group, shared tag |
| **Scare quote detection** | Scoring-based with legitimate dialogue allowlist |
| **Multi-paragraph quotes** | Carryover stack with absolute offsets |
| **Scene break flagging** | `scene_break_before` on first line after `***` |
| **Italic preservation** | `*thought*` boundaries respected |
| **Multi-language quotes** | Western, French, Chinese, Japanese styles |

### Stage 3 (Cue Annotation)

| Feature | Description |
|---------|-------------|
| **Mention linking** | Weighted registry lookup (quoted=10, italic=8, narration=3) |
| **Location cues** | 30+ settings via keywords → embedding fallback |
| **Time cues** | 5 TimeOfDay categories via phrase matching |
| **POV tracking** | Explicit from italic lines, inherited from narration focus |
| **Inheritance** | Location/time/POV cascade across lines |
| **Scene break reset** | Hard reset of all cues |

### Stage 4 (Speaker Attribution)

| Feature | Description |
|---------|-------------|
| **Cascade strategy** | Tag → coref → nearest → alternation → context |
| **Confidence scoring** | 0.95 (tag) → 0.85 (coref) → 0.7 (nearest) → 0.6 (alternation) → 0.5 (context) |
| **Min confidence filter** | Default 0.7 prevents low-quality assignments |
| **Full lineage** | Preserves CuedLine → RawLine chain |
| **LLM fallback** | Config-gated for production use |

### Stage 5 (Dialogue Normalization)

| Feature | Description |
|---------|-------------|
| **D1: Rule-based classification** | narration / spoken / thought via heuristics |
| **Split quote merging** | Merges lines sharing `group_id` (handles internal tags, scene breaks) |
| **Adjacent same-speaker merge** | Combines consecutive quoted lines from same speaker |
| **Tag stripping** | Removes attribution tags ("he said") into `stripped_tag` field |
| **D2: LLM rewriting (stub)** | Reported → direct speech, narrated thoughts → thought lines |

---

## Dependencies

```bash
# Core
pip install pydantic pyyaml trafilatura charset-normalizer rapidfuzz

# NLP
pip install spacy sentence-transformers numpy

# SpaCy model (required)
python -m spacy download en_core_web_sm
# For better NER: python -m spacy download en_core_web_trf

# Optional ML (better coref, transformers)
pip install transformers torch fastcoref
```

---

## Testing

```bash
# Stage 0 tests
pytest tests/convert/test_0_preprocess.py -v

# Stage 1 tests
pytest tests/convert/test_1_inventory.py -v

# Stage 2 tests
pytest tests/convert/test_2_boundary.py -v

# Stage 3 tests
pytest tests/convert/test_3_cues.py -v

# Stage 4 tests
pytest tests/convert/test_4_speakers.py -v

# Stage 5 tests
pytest tests/convert/test_5_dialogue.py -v

# All stages
pytest tests/convert/ -v
```

---

## Directory Structure

```
src/converter/
├── c0_preprocess.py     # Stage 0
├── c0b_clean_names.py   # Name cleaning utilities
├── c1_inventory.py      # Stage 1
├── c2_boundary.py       # Stage 2
├── c3_cues.py           # Stage 3
├── c4_speakers.py       # Stage 4
├── c5_dialogue.py       # Stage 5
├── config.py            # Typed configs + YAML loading
├── models.py            # Dataclasses (Chapter, Paragraph, PreprocessResult, RawLine, CuedLine, AttributedLine, DialogueLine, etc.)
└── constants.py         # Shared verb lists, quote pairs, patterns

tests/convert/
├── test_0_preprocess.py
├── test_1_inventory.py
├── test_2_boundary.py
├── test_3_cues.py
├── test_4_speakers.py
└── test_5_dialogue.py

configs/
└── pipeline1.yaml
```

---

## Running Tests

Replace `stage_num` with the corresponding stage to be executed to.  
```bash
# Single file (text, HTML, or EPUB)
python main.py data/raw/rezero/rezero-part-1.txt --stage stage_num
python main.py data/raw/antimemetics/2_novel.html --stage stage_num

# Folder of chapters (one file per chapter)
python main.py data/raw/antimemetics/ --stage stage_num
python main.py data/raw/rezero/ --stage stage_num

# With output file
python main.py data/raw/rezero/rezero-part-1.txt --stage stage_num -o output.json
```

---

## Extending the Pipeline

Stages 0-5 are now validated. Future stages will be added incrementally:

1. Create `c6_emotions.py` with emotion tagging logic
2. Add `EmotionConfig` to `config.py` (already present)
3. Add stage to `main.py`
4. Write tests in `tests/convert/test_6_emotions.py`

Each stage receives only what it needs and outputs a clean dataclass — no hidden state.