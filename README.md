# Pipeline 1 v2: Web Novel → Structured VN Script

**Version 2** of the converter pipeline with improved modularity, debuggability, and accuracy.

> **Note:** This README documents only validated stages. Stages are added incrementally as they are tested.

For detailed technical reference, implementation status, and per-stage documentation, see **[PIPELINE_STATUS.md](PIPELINE_STATUS.md)**.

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

```bash
# Stage 0 only: Preprocessing
python main.py path/to/novel.txt --stage 0

# Stage 0 + 1: Preprocessing + Character Inventory
python main.py path/to/novel.txt --stage 1

# Stage 0 + 1 + 2: + Boundary Detection
python main.py path/to/novel.txt --stage 2

# Stage 0 + 1 + 2 + 3: + Cue Annotation
python main.py path/to/novel.txt --stage 3

# Stage 0 + 1 + 2 + 3 + 4: + Speaker Attribution
python main.py path/to/novel.txt --stage 4

# Stage 0 + 1 + 2 + 3 + 4 + 5: Full pipeline (Dialogue Normalization)
python main.py path/to/novel.txt --stage 5

# Stage 0 + 1 + 2 + 3 + 4 + 5 + 6: + Emotion Annotation
python main.py path/to/novel.txt --stage 6

# Stage 0 + 1 + 2 + 3 + 4 + 5 + 6 + 7: + Scenario/Event Segmentation
python main.py path/to/novel.txt --stage 7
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
| **6** | `c6_emotions` | ✅ Validated | Emotion annotation (7 Ekman labels, NRC/distilroberta/GoEmotions, trigger spans) |
| **7** | `c7_segment` | ✅ Validated | Scenario/event segmentation (hard + soft boundaries, event grouping) 🆕 |

---

## Configuration

Edit `configs/pipeline1.yaml`. Full config reference in [PIPELINE_STATUS.md#Configuration](PIPELINE_STATUS.md#Configuration).

```yaml
preprocess:
  single_newline_paragraphs: false
  drop_noise: true

characters:
  ner_model: "spacy_trf"      # spacy_trf | spacy_sm | flair
  coref_model: "fastcoref"    # fastcoref | lingmess | none
  fuzzy_threshold: 85
  title_prefixes: [...]       # xianxia/JP/KR honorifics built-in
  min_mentions_for_character: 2

boundary:
  sentence_splitter: "spacy"
  quote_pairs:                # Safe defaults only
    "“": "”"
    '"': '"'
    "«": "»"
    "「": "」"
    "『": "』"
    "‹": "›"

speaker:
  attribution_window: 3
  use_alternation: true
  min_confidence: 0.7

dialogue:
  classifier: "rules"
  thought_min_words: 3
  merge_adjacent_same_speaker: true
```

---

## Dependencies

```bash
# Core (required)
pip install pydantic pyyaml trafilatura charset-normalizer rapidfuzz
pip install spacy sentence-transformers numpy
python -m spacy download en_core_web_sm

# Optional ML (better NER/coref)
pip install transformers torch fastcoref
python -m spacy download en_core_web_trf
```

---

## Testing

```bash
# All tests
pytest tests/convert/ -v

# Individual stages
pytest tests/convert/test_0_preprocess.py -v
pytest tests/convert/test_1_inventory.py -v
pytest tests/convert/test_2_boundary.py -v
pytest tests/convert/test_3_cues.py -v
pytest tests/convert/test_4_speakers.py -v
pytest tests/convert/test_5_dialogue.py -v
pytest tests/convert/test_6_emotions.py -v
pytest tests/convert/test_7_segment.py -v  # Stage 7 🆕
```

---

## Documentation

| Document | Purpose |
|----------|---------|
| **README.md** | This file — user-facing quick start |
| **PIPELINE_STATUS.md** | **Canonical technical reference** — implementation status, design decisions, test counts, data files, file inventory |
| **docs/PIPELINE_OVERVIEW.md** | Quick-reference card — pipeline diagram, config summary, data flow |
| **docs/STAGE_*.md** | Per-stage deep dives (0–7) 🆕 |

---

## Directory Structure

```
src/converter/
├── c0_preprocess.py     # Stage 0
├── c0b_clean_names.py   # Name cleaning utilities (unused in pipeline)
├── c1_inventory.py      # Stage 1
├── c2_boundary.py       # Stage 2
├── c3_cues.py           # Stage 3
├── c4_speakers.py       # Stage 4
├── c5_dialogue.py       # Stage 5
├── c6_emotions.py       # Stage 6 🆕
├── c7_segment.py        # Stage 7 🆕
├── config.py            # Typed configs + YAML loading
├── models.py            # Dataclasses (all Corpus A–F types + Scenario/Event)
└── constants.py         # Shared verb lists, quote pairs, patterns

tests/convert/
├── test_0_preprocess.py
├── test_1_inventory.py
├── test_2_boundary.py
├── test_3_cues.py
├── test_4_speakers.py
├── test_5_dialogue.py
├── test_6_emotions.py   # Stage 6 🆕
└── test_7_segment.py    # Stage 7 🆕

configs/
└── pipeline1.yaml
```

---

## Extending the Pipeline

Stages 0–7 are validated. Next stage:

- **Stage 8** (`c8_export.py` + `pipeline.py`): VNScript assembly, validation, export

Pattern for new stages:
1. Create `cN_module.py` with core logic
2. Add `ModuleConfig` to `config.py`
3. Add stage runner to `main.py`
4. Write tests in `tests/convert/test_N_module.py`

Each stage receives only what it needs and outputs a clean dataclass — no hidden state.