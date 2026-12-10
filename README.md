# Pipeline 1 v2: Web Novel → Structured VN Script

**Version 2** of the converter pipeline with improved modularity, debuggability, and accuracy.

> **Note:** All 9 stages (0–8) are implemented and validated. Stage 8 produces a complete VNScript JSON ready for downstream VN engines.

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
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download(['punkt_tab','wordnet','omw-1.4','averaged_perceptron_tagger_eng'])"
```

> **For transformer models (default config):** Also download `en_core_web_trf` (~440 MB) and the transformers models will auto-download on first run (~600 MB total).

---

### 3. Run Pipeline — Template Command

```bash
python main.py <source> [--stage N] [--config PATH] [-o OUTPUT] [--report-output REPORT]
```

| Argument | Description | Default |
|----------|-------------|---------|
| `source` | Path to novel file, folder of chapters, or raw text (with `--is-text`) | *required* |
| `--stage N` | Pipeline stage to run (0–8) | `8` (full pipeline) |
| `--config PATH` | YAML config file | `configs/pipeline1.yaml` |
| `-o, --output` | Output JSON path (VNScript for stage 8, debug JSON for stages 0–7) | stdout |
| `--report-output` | Path to write run report JSON (stage 8 only) | — |
| `--is-text` | Treat source as raw text, not file path | false |
| `--set key=value` | Override config values (can repeat) | — |
| `--generated-at` | ISO timestamp for deterministic tests | now |

---

### Stage Quick Reference

| Stage | Command | Output | Description |
|-------|---------|--------|-------------|
| **0** | `python main.py novel.txt --stage 0` | `PreprocessResult` | Preprocessing: load, clean, chapter-split, scene-break flags, drop log |
| **1** | `python main.py novel.txt --stage 1` | `CharacterInventory` | NER + coref + roles → character registry with aliases; narrator detection |
| **2** | `python main.py novel.txt --stage 2` | `list[RawLine]` (Corpus B) | Quote/sentence split, attribution grouping, scare quote detection |
| **3** | `python main.py novel.txt --stage 3` | `list[CuedLine]` (Corpus C) | Mention linking, location/time cues, POV tracking, inheritance |
| **4** | `python main.py novel.txt --stage 4` | `list[AttributedLine]` (Corpus D) | Speaker attribution cascade (tag → coref → nearest → alternation → context) |
| **5** | `python main.py novel.txt --stage 5` | `list[DialogueLine]` (Corpus E) | Dialogue normalization (classify, merge split quotes, merge adjacent same-speaker) |
| **6** | `python main.py novel.txt --stage 6` | Corpus F (with emotions) | Emotion annotation (7 Ekman labels, NRC/distilroberta/GoEmotions, trigger spans) |
| **7** | `python main.py novel.txt --stage 7` | `SegmentResult` | Scenario/event segmentation (hard + soft boundaries, event grouping) |
| **8** | `python main.py novel.txt --stage 8` | **VNScript JSON** | Full pipeline → VNScript export with run report |

---

### Common Examples

```bash
# Full pipeline (stage 8) with default config (medium: spacy_sm + fastcoref + distilroberta + embeddings)
python main.py data/raw/rezero/rezero-part-1.txt --stage 8 -o output/vnscript.json --report-output output/report.json

# Lightweight config (no transformers, runs in ~1 GB RAM)
python main.py data/raw/rezero/rezero-part-1.txt --stage 8 --config configs/pipeline1_light.yaml -o output/vnscript.json

# Best accuracy config (spacy_trf, requires ≥6 GB RAM)
python main.py data/raw/rezero/rezero-part-1.txt --stage 8 --config configs/pipeline1_best.yaml -o output/vnscript.json

# Debug intermediate stage (e.g., stage 3 cues)
python main.py data/raw/rezero/rezero-part-1.txt --stage 3 -o output/stage3.json

# Override config values inline
python main.py novel.txt --stage 8 --set characters.ner_model=spacy_trf --set emotions.model=go_emotions
```

---

## Configuration Presets

Three preset configs are provided in `configs/`:

| Config File | NER Model | Coref | Emotions | Embeddings | Peak RSS | Use Case |
|-------------|-----------|-------|----------|------------|----------|----------|
| `pipeline1.yaml` (default) | `spacy_sm` | `fastcoref` | `distilroberta` | ✅ `all-MiniLM-L6-v2` | ~1.5 GB | **Recommended default** — balanced accuracy/speed |
| `pipeline1_best.yaml` | `spacy_trf` | `fastcoref` | `distilroberta` | ✅ `all-MiniLM-L6-v2` | ~2.6 GB* | Maximum NER accuracy; OOMs at 3.7 GB container |
| `pipeline1_light.yaml` | `spacy_sm` | `none` | `nrc` | ❌ | ~1.0 GB | CPU-only, no GPU/transformers, fast iteration |

\* Not fully measured; OOM observed at 3.7 GB container limit.

### Config Structure Overview

```yaml
preprocess:          # Stage 0 — text cleaning, chapter detection
  single_newline_paragraphs: false
  drop_noise: true
  extra_noise_patterns: []

characters:          # Stage 1 — NER, coref, alias clustering, narrator
  ner_model: "spacy_sm"        # spacy_sm | spacy_trf | flair
  coref_model: "fastcoref"     # fastcoref | lingmess | none
  fuzzy_threshold: 85
  min_mentions_for_character: 2
  title_prefixes: [...]        # honorifics (xianxia/JP/KR built-in)
  narrator_detection: true
  narrator_min_consistency: 0.8

boundary:            # Stage 2 — quote/sentence splitting
  sentence_splitter: "spacy"
  quote_pairs: {...}
  scare_quote_threshold: 4
  max_attribution_distance: 200

cues:                # Stage 3 — mention linking, setting/time/POV
  mention_linking:
    context_weights: {...}
    min_match_score: 3
  setting:
    method: "hybrid"           # rules | embedding | hybrid
    embedding_threshold: 0.65
    inherit: true
    reset_on_scene_break: true
  time:
    method: "rules"
    inherit: true
    reset_on_scene_break: true

dialogue:            # Stage 5 — classification, merging
  classifier: "rules"
  merge_adjacent_same_speaker: true
  thought_min_words: 3

emotions:            # Stage 6 — emotion tagging
  model: "distilroberta"       # nrc | distilroberta | go_emotions
  dominant_top_k: 1
  return_spans: true
  device: "auto"

segment:             # Stage 7 — scenario/event segmentation
  scene_break_boundary: true
  location_change_boundary: true
  time_change_boundary: false
  pov_change_boundary: false
  character_presence_change: false
  use_embeddings: true
  min_segment_lines: 3
  event_grouping: "chapter"

speaker:             # Stage 4 — speaker attribution
  attribution_window: 3
  use_alternation: true
  min_confidence: 0.7

exporter:            # Stage 8 — VNScript output
  dialogue_box_limit: 280
  auto_split_long_lines: true
  include_emotions: true
```

See [PIPELINE_STATUS.md#Configuration](PIPELINE_STATUS.md#Configuration) for full field reference.

---

## Dependencies

### Default (transformer models, recommended for production)

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm  # or en_core_web_trf for best config
python -c "import nltk; nltk.download(['punkt_tab','wordnet','omw-1.4','averaged_perceptron_tagger_eng'])"
```

**First-run model downloads** (auto-cached):
- `en_core_web_trf` (~440 MB) — spaCy transformer NER
- `j-hartmann/emotion-english-distilroberta-base` (~250 MB) — emotions
- `all-MiniLM-L6-v2` (~90 MB) — sentence embeddings
- `fastcoref` model (~350 MB) — coreference resolution
- Total approximate disk size: **~1.1 GB**

### Lightweight (core-only, no GPU/transformers)

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download(['punkt_tab','wordnet','omw-1.4','averaged_perceptron_tagger_eng'])"
python main.py novel.txt --stage 8 --config configs/pipeline1_light.yaml
```

---

## Testing

```bash
# All fast tests (no model downloads)
pytest tests/convert/ -m "not slow" -v

# Individual stages
pytest tests/convert/test_0_preprocess.py -v
pytest tests/convert/test_1_inventory.py -v
pytest tests/convert/test_2_boundary.py -v
pytest tests/convert/test_3_cues.py -v
pytest tests/convert/test_4_speakers.py -v
pytest tests/convert/test_5_dialogue.py -v
pytest tests/convert/test_6_emotions.py -v
pytest tests/convert/test_7_segment.py -v
pytest tests/convert/test_8_export.py -v

# Slow tests (require model downloads)
pytest tests/convert/ -m "slow" -v
```

**Test status:** 260 fast tests pass, 39 deselected (as of 2026-12-10).

---

## Documentation

| Document | Purpose |
|----------|---------|
| **README.md** | This file — user-facing quick start |
| **PIPELINE_STATUS.md** | **Canonical technical reference** — implementation status, design decisions, test counts, data files, file inventory |
| **docs/PIPELINE_OVERVIEW.md** | Quick-reference card — pipeline diagram, config summary, data flow |
| **docs/STAGE_0_PREPROCESS.md** – **docs/STAGE_8_EXPORT.md** | Per-stage deep dives (inputs, externals, purpose, outputs, limitations) |

---

## Directory Structure

```
src/converter/
├── c0_preprocess.py       # Stage 0: Preprocessing
├── c0b_clean_names.py     # Name cleaning utilities
├── c1_inventory.py        # Stage 1: Character inventory
├── c2_boundary.py         # Stage 2: Boundary detection
├── c3_cues.py             # Stage 3: Cue annotation
├── c4_speakers.py         # Stage 4: Speaker attribution
├── c5_dialogue.py         # Stage 5: Dialogue normalization
├── c6_emotions.py         # Stage 6: Emotion annotation
├── c7_segment.py          # Stage 7: Scenario/event segmentation
├── c8_export.py           # Stage 8: VNScript export
├── validator.py           # VNScript validation (strict/collect modes)
├── pipeline.py            # Stage 0–8 orchestration
├── config.py              # Typed configs + YAML loading
├── models.py              # Dataclasses (all Corpus A–F types + Scenario/Event)
├── constants.py           # Shared verb lists, quote pairs, patterns
├── model_manager.py       # Centralized model loading/caching/release

tests/convert/
├── test_0_preprocess.py
├── test_1_inventory.py
├── test_2_boundary.py
├── test_3_cues.py
├── test_4_speakers.py
├── test_5_dialogue.py
├── test_6_emotions.py
├── test_7_segment.py
├── test_8_export.py

configs/
├── pipeline1.yaml         # Default (medium: spacy_sm + fastcoref + distilroberta + embeddings)
├── pipeline1_best.yaml    # spacy_trf + fastcoref + distilroberta + embeddings
├── pipeline1_light.yaml   # spacy_sm, no transformers (NRC emotions)
├── emotions.yaml          # Canonical emotions + Ren'Py sprite map

data/
├── raw/                   # Input novels (txt, html, folders)
└── output/                # Generated VNScript JSON, reports
```

---

## Pipeline Overview

```
Raw Input (txt/html/epub/folder)
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 0: c0_preprocess                                          │
│ Load → Normalize → Block Split → Per-Block Clean → Chapter Split│
│ → PreprocessResult (Chapters + Paragraphs + DropLog)           │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 1: c1_inventory                                           │
│ NER (spaCy) → POS (PROPN) → Coref (fastcoref) → Roles →        │
│ Alias Clustering (affix → fuzzy) → Surname Merge (Western) →   │
│ Non-Person Filter → Narrator Detection → CharacterInventory    │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 2: c2_boundary                                            │
│ Quote Span Detection → Attribution Tags → Scare Quote Scoring  │
│ → Region Building → Italic/Sentence Split → Group ID/Tag Of    │
│ → RawLine list (Corpus B)                                       │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 3: c3_cues                                                │
│ Mention Linking (weighted registry) → Setting (rules+embedding)│
│ → Time (phrase dictionary) → POV (explicit + inherited)        │
│ → CuedLine list (Corpus C)                                      │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 4: c4_speakers                                            │
│ Attribution Cascade:                                            │
│   1. Explicit tag (pre/post/internal/colon)                    │
│   2. Coref (pronoun at dialogue start → last speaker)          │
│   3. Nearest named character in narration window               │
│   4. Alternation (A/B for 2 speakers)                          │
│   5. Context fallback (recent mention)                         │
│ → AttributedLine list (Corpus D)                                │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 5: c5_dialogue                                            │
│ D1: Classify (narration/spoken/thought) → Merge split quotes   │
│     (group_id) → Merge adjacent same-speaker → stripped_tag    │
│ D2: LLM rewriting (stubbed)                                     │
│ → DialogueLine list (Corpus E)                                  │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 6: c6_emotions                                            │
│ Model: NRC | distilroberta | GoEmotions                         │
│ 7 Ekman canonical emotions + neutral                            │
│ Trigger spans (word-level for NRC)                              │
│ → Corpus F (DialogueLine + emotions)                            │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 7: c7_segment                                             │
│ Hard boundaries: scene break, time change, location change, POV │
│ Soft boundaries: character presence Jaccard + embeddings        │
│ Min segment enforcement → Event grouping (chapter/time/arc)    │
│ → SegmentResult (scenarios + events + line_to_scenario)        │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│ STAGE 8: c8_export                                              │
│ Build VNScript per schema: meta, characters[], events[]        │
│ Box limit (280) + auto-split → RunReport                       │
│ → VNScript JSON (validated against src/schema.py)              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Known Limitations

| Area | Limitation |
|------|------------|
| **Speaker attribution** | Pronoun tags ("he said", "I asked") not fully resolved via dialogue history; narrator "I said" not detected via `is_narrator` flag |
| **Narrator detection** | Requires coref (`fastcoref`) for reliable first-person detection; light config may miss narrators |
| **Scene breaks** | Stage 0 detection works for `***`, `---`, `###` but may miss centered HTML symbols in some sources |
| **Event grouping** | Default `chapter` strategy = 1 event per chapter; `time_gap`/`character_arc` need tuning |
| **Box limit splitting** | Sentence/clause splitting may produce unnatural breaks in edge cases |

---

## License

Internal project — not licensed for external distribution.