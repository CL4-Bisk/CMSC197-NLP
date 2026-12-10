# Web Novel to Visual Novel Script (wn2vn)

A configurable NLP pipeline that converts web novels into structured visual novel scripts (VNScript JSON), with a second pipeline for extracting ground-truth scripts from Ren'Py (.rpy) files, and an evaluation framework for comparing them.

## Pipeline Overview

```
Pipeline 1 (Converter): Web Novel → VNScript JSON
├── Step 1: Load raw text (.txt, .html, .epub, or folder of chapters)
├── Step 2: Clean noise, detect scene breaks, split into chapters
├── Step 3: Corpus A line split (paragraph + quote boundaries)
├── Step 4: Classify lines → narration / dialogue / monologue
├── Step 5: Extract characters (NER + coref + alias merge + speaker attribution)
├── Step 6: Tag emotions (NRC lexicon / DistilRoBERTa / GoEmotions)
├── Step 7: Segment into scenarios (setting/time) + plot events
└── Step 8: Export to VNScript JSON + optional Ren'Py .rpy

Pipeline 2 (Extractor): Ren'Py .rpy → reference VNScript JSON
└── Statically parse labels, scenes, sprites, expressions, and say statements

Evaluation: Align Pipeline 1 output with Pipeline 2 ground truth
└── Needleman-Wunsch fuzzy alignment + weighted scoring
```

## Quick Start

### 1. Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install spaCy Models

```bash
# Small model (fast, lower NER accuracy) - DEFAULT
python -m spacy download en_core_web_sm

# Transformer model (slower, higher NER accuracy) - OPTIONAL
python -m spacy download en_core_web_trf
```

### 4. Run Pipeline 1

```bash
# Process a single file
python main.py path/to/novel.txt

# Process a folder (one file per chapter)
python main.py path/to/novel_folder/

# Specify output file
python main.py path/to/novel.txt -o output/script.json

# Use custom config
python main.py --config configs/custom.yaml path/to/novel.txt

# Process raw text directly
python main.py "Chapter 1\n\nHe said \"Hello.\"" --is-text
```

### 5. Run Pipeline 2 (VN Extractor)

Pipeline 2 statically extracts reference VNScript JSON from plain-text Ren'Py
`.rpy` files. It does not execute Ren'Py code.

See [docs/PIPELINE_2_DOCS.md](docs/PIPELINE_2_DOCS.md) for a detailed guide to
its architecture, parsing flow, output, and limitations.

```bash
# Extract from a single .rpy file
python main.py --pipeline 2 path/to/script.rpy

# Extract a folder recursively; each source gets a separate JSON file under
# data/output/pipeline2_vn/<folder-name>/, preserving nested paths
python main.py --pipeline 2 path/to/vn_scripts/

# Use a custom output directory for a folder
python main.py --pipeline 2 path/to/vn_scripts/ -o output/ground_truth/

# Specify output file for a single source
python main.py --pipeline 2 path/to/script.rpy -o output/ground_truth.json
```

**Currently extracted:**

| Ren'Py Element | VNScript Mapping |
|----------------|------------------|
| `label` statements | `PlotEvent.label` |
| `scene` statements | New `Scenario`; image name in `background` and `name` |
| `define e = Character("Name", image="tag")` | `CharacterEntry` with Ren'Py variable; image tag is used internally for sprite matching |
| `show` / `hide` character statements | Character presence and active sprite expression |
| Character say statements (`e "Hello"`) | `ScriptLine` with speaker and `type=dialogue` |
| Quoted speaker names (`"Eileen" "Hello"`) | Resolved by declared display name; unknown names remain dialogue without a character ID and emit a warning |
| Say statements with an undeclared speaker variable | Kept as dialogue without a character ID; a warning is emitted |
| Say attributes (`e happy "Hello"`, `e @ sigh "Hello"`) | Mapped emotion on the dialogue line when the attribute is in `configs/emotions.yaml` |
| Unattributed say statements (`"Text"`, `narrator "Text"`) | `ScriptLine` with `type=narration` |
| `extend` say statements | Appended to the previous say line while preserving spacing at the text boundary |
| Known sprite expression tags | Emotion on that character's following dialogue while the expression is active |
| Source file and line | `ScriptLine.source_ref` |

Character definitions may span multiple lines. Literal names and translated
literal names such as `Character(_("Eileen"))` are read without executing
Ren'Py code. If a character name depends on a runtime value, the extractor uses
the Ren'Py variable as a provisional name and emits a warning. An explicit
`Character(None)` remains a narrator.
Character definitions with the same resolved displayed name share one person
entry, and their Ren'Py variables are retained as aliases. Names that cannot
be resolved statically are not merged.

The output uses the same VNScript schema as Pipeline 1, with
`source_type: "visual_novel"` and `pipeline: "extractor"`.

**Scope and limitations:** Pipeline 2 reads `.rpy` files only; it does not unpack
`.rpa` archives or decompile `.rpyc` files. It does not run Ren'Py, execute
`jump`/`call`, or determine a playable route. Menu choices are excluded as
non-dialogue, while say statements in branches are collected in source order;
the parser emits warnings where control flow is not evaluated. Ren'Py does not
reliably distinguish dialogue from internal monologue in source syntax, so
character say statements are classified as dialogue. Treat this output as an
extracted comparison reference, not automatically verified ground truth.
Sprite emotion state is isolated between conditional and menu branches; after a
branch, an emotion is retained only when it is not changed by any branch.

### Run with automatic pipeline detection

Pass a supported file or folder to the launcher for your operating system. Both
launchers select Pipeline 2 for `.rpy` inputs and Pipeline 1 for novel formats
(`.txt`, `.md`, `.html`, `.htm`, `.xhtml`, or `.epub`). For folders, they detect
the type from the contents; folders containing both types are rejected to avoid
choosing the wrong pipeline.

#### Windows (PowerShell)

From PowerShell at the repository root:

```powershell
.\run.ps1 data/raw/vn/my_story/1_script.rpy
.\run.ps1 data/raw/vn/my_story
.\run.ps1 data/raw/wn/my_story/1_novel.html
.\run.ps1 data/raw/wn/my_story
```

#### Linux (Bash)

From the repository root, make the script executable once, then run it:

```bash
chmod +x run.sh
./run.sh data/raw/vn/my_story/1_script.rpy
./run.sh data/raw/vn/my_story
./run.sh data/raw/wn/my_story/1_novel.html
./run.sh data/raw/wn/my_story
```

Both launchers write JSON under `data/output/pipeline2_vn/` or
`data/output/pipeline1_wn/`, grouped by the input's parent folder (for a file)
or folder name (for a folder). For example, the first command writes
`data/output/pipeline2_vn/my_story/1_script.json`. A Pipeline 1 folder produces
one `<folder-name>.json`, because its files are chapters of one novel. A
Pipeline 2 folder produces a separate JSON for each `.rpy` file, preserving any
subfolder structure under the output story folder. For example, passing
`data/raw/vn/my_story` with `1_script.rpy` and `2_script.rpy` produces
`data/output/pipeline2_vn/my_story/1_script.json` and
`data/output/pipeline2_vn/my_story/2_script.json`. Pipeline 1 folder inputs must
have their chapter files directly inside the folder; Pipeline 2 searches
recursively for `.rpy` files. The PowerShell script uses the repository
`.venv` when available, otherwise `python` from `PATH`. The Bash script uses
`.venv/bin/python`, then `python3` or `python` from `PATH`.

### 6. Run Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_preprocess.py -v

# Run slow integration tests (require spaCy models)
pytest -m slow -v
```

## Project Structure

```
wn2vn/
├── configs/
│   ├── pipeline1.yaml          # Default Pipeline 1 configuration
│   └── emotions.yaml           # Canonical emotions + Ren'Py expression map
│
├── data/
│   ├── raw/
│   │   ├── wn/                 # Input Web Novel files (.txt, .html, .epub)
│   │   └── vn/                 # Ground-truth Ren'Py .rpy scripts
│   └── output/
│       ├── pipeline1_wn/       # Generated VNScript JSONs (and optional .rpy exports)
│       └── pipeline2_vn/       # Extracted ground-truth VNScript JSONs
│
├── notebooks/
│   ├── prototype.ipynb         # Interactive experimentation & model testing
│   └── evaluation.ipynb        # Score visualizations & error analysis
│
├── src/
│   ├── schema.py               # Shared Pydantic VNScript contract
│   │
│   ├── converter/              # PIPELINE 1: Web Novel -> VNScript JSON
│   │   ├── preprocess.py       # Steps 1-3: HTML/text clean, chapter split, Corpus A
│   │   ├── classifier.py       # Step 4: narration / dialogue / monologue
│   │   ├── characters.py       # Steps 5-6: NER, alias merge, coref, speaker attribution
│   │   ├── emotions.py         # Step 7: line-level & trigger-span emotion tagging
│   │   ├── segmenter.py        # Step 8: setting detection & plot event grouping
│   │   ├── exporter.py         # Step 9: JSON serializer & Jinja2 .rpy exporter
│   │   └── pipeline.py         # Orchestrates Steps 1-9 end-to-end
│   │
│   ├── extractor/              # PIPELINE 2: Ren'Py .rpy -> VNScript JSON
│   │   ├── renpy_parser.py     # Coordinates source parsing and VNScript assembly
│   │   ├── renpy_statements.py # Recognizes supported Ren'Py statement forms
│   │   ├── renpy_emotion_state.py # Tracks sprite emotions across branches
│   │   ├── renpy_character_definitions.py # Parses Character(...) definitions
│   │   ├── renpy_characters.py # Registers identities, aliases, and image tags
│   │   └── renpy_dialogue.py  # Parses say statements and cleans dialogue text
│   │
│   └── eval/                   # EVALUATION: Pipeline 1 vs. Pipeline 2
│       ├── aligner.py          # Needleman-Wunsch fuzzy line aligner
│       └── metrics.py          # Weighted scoring (events, speakers, lines, emotions)
│
├── tests/
│   ├── test_preprocess.py      # Unit tests for Steps 1-3
│   ├── test_classifier.py      # Unit tests for Step 4
│   ├── test_characters.py      # Unit tests for Steps 5-6
│   ├── test_emotions.py        # Unit tests for Step 7
│   ├── test_segmenter.py       # Unit tests for Step 8
│   ├── test_extractor.py       # Unit tests for Ren'Py parser
│   └── test_eval.py            # Unit tests for alignment & scoring
│
├── main.py                     # CLI entry point for Pipeline 1, Pipeline 2, or Eval
├── pyproject.toml              # Pytest & project configuration
├── requirements.txt            # Pinned dependencies
└── README.md                   # This file
```

## Configuration

Pipeline 1 is configured via YAML (`configs/pipeline1.yaml` by default):

```yaml
preprocess:
  single_newline_paragraphs: false
  drop_noise: true
  extra_noise_patterns: []

classifier:
  model: "rules"              # "rules" or "bart_zeroshot"
  confidence_threshold: 0.7
  device: "auto"              # "cpu", "cuda", "mps", "auto"
  batch_size: 16

characters:
  ner_model: "spacy_sm"       # "spacy_sm", "spacy_trf", "flair"
  coref_model: "fastcoref"    # "fastcoref", "lingmess"
  fuzzy_threshold: 85
  title_prefixes: []          # custom title prefixes
  attribution_window: 3
  use_alternation: true

emotions:
  model: "nrc"                # "nrc", "distilroberta", "go_emotions"
  return_spans: true
  min_words_for_emotion: 1
  dominant_top_k: 1
  device: "auto"
  batch_size: 16

segmenter:
  method: "embedding"         # "embedding", "texttiling", "hybrid"
  window_size: 10
  threshold: 0.5
  use_weak_labels: true
  min_segment_length: 3
  time_detection: "rules"     # "rules", "dateparser"
  setting_prototypes: "auto"
  pov_tracking: true
  min_pov_run_lines: 5
  min_pov_run_ratio: 0.2
```

### Model Options

| Component | Options | Notes |
|-----------|---------|-------|
| **Classifier** | `rules` (default), `bart_zeroshot` | BART requires `transformers` + `torch` |
| **NER** | `spacy_sm` (default), `spacy_trf`, `flair` | `spacy_trf` needs `en_core_web_trf` model |
| **Coreference** | `fastcoref` (default), `lingmess` | Both require `fastcoref` package |
| **Emotions** | `nrc` (default), `distilroberta`, `go_emotions` | ML models need `transformers` + `torch` |
| **Segmentation** | `embedding` (default), `texttiling`, `hybrid` | Embedding uses `sentence-transformers` |

## Output Format (VNScript JSON)

```json
{
  "meta": {
    "title": "Novel Title",
    "source_type": "web_novel",
    "pipeline": "converter",
    "schema_version": "1.0.0",
    "generated_at": "2024-01-15T10:30:00Z",
    "models": {
      "preprocess": "trafilatura+regex",
      "classifier": "rules",
      "characters": "spacy_sm+rapidfuzz",
      "emotions": "nrc",
      "segmenter": "embedding"
    }
  },
  "characters": [
    {
      "id": "char_001",
      "name": "Lin Feng",
      "aliases": ["Lin Feng", "Young Master Lin", "Feng-er"],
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
      "characters": ["char_001", "char_002"],
      "scenarios": [
        {
          "id": "scn_001_000",
          "name": "sect courtyard",
          "time": "morning",
          "background": null,
          "lines": [
            {
              "id": "ln_001_001_000",
              "text": "Lin Feng drew his sword.",
              "type": "narration",
              "speaker": null,
              "emotions": [],
              "source_ref": {"chapter": 1, "paragraph": 1, "char_start": 0, "char_end": 20}
            },
            {
              "id": "ln_001_001_001",
              "text": "I will win!",
              "type": "dialogue",
              "speaker": "char_001",
              "emotions": [
                {"label": "joy", "score": 0.8, "trigger": {"text": "win", "start": 8, "end": 11}}
              ],
              "source_ref": {"chapter": 1, "paragraph": 1, "char_start": 22, "char_end": 31}
            }
          ]
        }
      ]
    }
  ]
}
```

## Evaluation Framework

The intended final comparison is **Pipeline 1 stage-8 output versus Pipeline 2
output**, both exported in the shared VNScript format in `src/schema.py`:

```text
Web novel -> Pipeline 1 through stage 8 -> VNScript JSON --+
                                                        +-> format checks -> joint content score
Ren'Py script -> Pipeline 2 ------------> VNScript JSON --+
```

Stage 8 is the assumed future export endpoint; this evaluator does not implement
that stage. Existing revised stage-5/6 JSONs are intermediate data and are not
accepted as final VNScript inputs. Schema-definition files are not story outputs.

```powershell
python main.py --compare-outputs pipeline1-stage8.json pipeline2.json -o joint-report.json
```

The report checks both outputs against the same format (including strict types,
required collections, pipeline roles, IDs and computed export fields). A failure
blocks joint content scoring. Valid outputs are aligned and compared for coverage,
characters, speakers, line types, boundaries and emotions. Matching format alone
does not produce a perfect content score.

Default joint weights are coverage=.25, characters=.10, speakers=.20, lines=.20,
events=.15 and emotions=.10. Undefined components are excluded with effective
weights reported. These weights are adjustable starting choices. The score is
**agreement** unless the Pipeline 2 reference has been independently checked; use
`--reference-verified` only after that check to label it accuracy against a verified
reference. Both outputs must cover the same story passage.

### Existing predicted/reference evaluation

Compare predicted VNScript JSON against an independently verified reference JSON
covering the same story passage. Either pipeline's output can be evaluated.
Pipeline 2 output must be checked against its raw script before use as a reference.

```bash
# Run evaluation
python main.py --eval path/to/predicted.json path/to/reference.json -o evaluation.json

# With custom weights
python main.py --eval pred.json truth.json --weights events=0.3,speakers=0.3,lines=0.2,emotions=0.2
```

**Alignment:** Text-only Needleman-Wunsch alignment with fuzzy matching and bounded
1:N / N:1 line groups. Labels and speakers are excluded from alignment decisions.

**Report:** Normalized word coverage, character identity mapping, token-weighted
line-type confusion/F1, speaker accuracy and recovery, emotion F1 on annotated
reference tokens, event/scenario boundary F1, integrity issues, and source-aware
alignment/error records. Undefined scores are `null`. Trigger-span accuracy and
emotion confidence are not scored.

The optional aggregate uses events=.3, speakers=.3, lines=.2, emotions=.2 and
renormalizes across available components. It is a weighted component score, not
an aggregate F1. Always inspect coverage, supports and effective weights alongside it.
Evaluation needs no converter models or model downloads.

See [docs/EVALUATION.md](docs/EVALUATION.md) for metric definitions, annotations,
CLI options, resource limits and a complete reference workflow.

## Emotion System

Canonical emotions (from `configs/emotions.yaml`):

| Emotion | Ren'Py Expression | NRC Source |
|---------|-------------------|------------|
| `neutral` | `normal` | - |
| `joy` | `smile` | joy, positive, trust |
| `sadness` | `sad` | sadness, negative |
| `anger` | `angry` | anger, disgust |
| `fear` | `scared` | fear |
| `surprise` | `surprised` | surprise, anticipation |
| `disgust` | `disgusted` | disgust |

## Input Formats

| Format | Description |
|--------|-------------|
| `.txt` / `.md` | Plain text, one chapter per file (folder) or single file |
| `.html` / `.htm` / `.xhtml` | Web pages (uses trafilatura for main content extraction) |
| `.epub` | E-book format (reads spine order) |
| Folder | Directory of chapter files (sorted naturally: ch_1, ch_2, ch_10) |

## Development

### Adding a New Test

```bash
# Create test file in tests/
# Run with: pytest tests/test_new_feature.py -v
```

### Code Style

```bash
# Lint (optional)
ruff check src/

# Type check (optional)
mypy src/
```

### Optional Dependencies

For advanced ML models, install the optional dependencies:

```bash
# For BART zero-shot classifier, DistilRoBERTa, GoEmotions
pip install transformers torch accelerate

# For Flair NER (alternative to spaCy)
pip install flair
```

## Troubleshooting

### spaCy model not found
```bash
python -m spacy download en_core_web_sm
# or for transformer model:
python -m spacy download en_core_web_trf
```

### fastcoref unavailable
```bash
pip install fastcoref
# Note: may require specific torch version compatibility
```

### Import errors for sentence-transformers
```bash
pip install sentence-transformers
```

### Memory issues with transformer models
- Use `device: "cpu"` in config
- Reduce `batch_size` in classifier/emotions/segmenter configs
- Use smaller models (e.g., `spacy_sm` instead of `spacy_trf`)

## License

MIT License - see LICENSE file for details.
