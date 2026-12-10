# Stage 6: Emotion Annotation

**Module:** `src/converter/c6_emotions.py`  
**Config:** `EmotionConfig` (in `src/converter/config.py`)  
**Input:** Corpus E (`list[DialogueLine]` from Stage 5) — `kind`, `raw_text`, `speaker_id`, `stripped_tag`, `loc_cue`, `time_cue`  
**Output:** Corpus F — same `DialogueLine` list with `emotions: list[dict]` added (label, confidence, source_label, trigger_spans)  
**Externals:** `nrclex` (NRCLex), `transformers` + `torch` (distilroberta/GoEmotions)  
**Purpose:** Annotate spoken/thought lines with 7 Ekman canonical emotions + neutral using NRC (lexicon), distilroberta, or GoEmotions. Provides trigger spans for NRC. Narration lines skipped.  
**Outputs to:** Stage 7 (c7_segment) — emotions available for segment metadata; Stage 8 (c8_export) — included in VNScript

---

## Quick Start (User)

```python
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.c6_emotions import run_emotions
from src.converter.config import load_config

config = load_config("configs/pipeline1.yaml")
dialogue = attributed_to_dialogue(attributed, config.dialogue)
dialogue = run_emotions(dialogue, config.emotions)

# Access emotions
for dl in dialogue:
    if dl.kind in ("spoken", "thought") and dl.emotions:
        print(f"[{dl.attributed_line.speaker_id}] {dl.raw_text}")
        for e in dl.emotions:
            print(f"  -> {e['label']}: {e['confidence']:.3f}")
```

```bash
# CLI (light config uses NRC, no transformers)
python main.py novel.txt --stage 6 --config configs/pipeline1_light.yaml -o output.json

# CLI (default config uses distilroberta)
python main.py novel.txt --stage 6 -o output.json
```

---

## Overview

Stage 6 annotates **spoken** and **thought** lines with emotion labels from a canonical set of 7 Ekman basic emotions + neutral. Narration lines are skipped.

Each annotated line receives an `emotions` list containing prediction objects:

```json
{
  "label": "joy",
  "confidence": 0.92,
  "source_label": "joy",
  "trigger_spans": [[5, 10]]   // NRC model only
}
```

---

## Supported Models

| Config `model` | Backend | Labels | Context | Spans | Speed |
|----------------|---------|--------|---------|-------|-------|
| `"nrc"` | NRCLex | 8 → 7 canonical | ❌ Word-level only | ✅ Free | ⚡ Fastest |
| `"distilroberta"` (default) | j-hartmann/emotion-english-distilroberta-base | 7 Ekman (native) | ✅ Sentence | ❌ | 🐢 Slow |
| `"go_emotions"` | SamLowe/roberta-base-go_emotions | 28 → 7 mapped | ✅ Sentence | ❌ | 🐢 Slow |

### Canonical Emotions (7 Ekman + neutral)

Defined in `configs/emotions.yaml`:

```yaml
canonical_emotions:
  - neutral
  - joy
  - sadness
  - anger
  - fear
  - surprise
  - disgust
```

### Label Mapping

| Model | Native Labels | → Canonical |
|-------|--------------|-------------|
| distilroberta | neutral, joy, sadness, anger, fear, surprise, disgust | 1:1 |
| NRCLex | anger, anticipation, disgust, fear, joy, negative, positive, sadness, surprise, trust | See `NRC_TO_CANONICAL` |
| GoEmotions | 28 fine-grained | See `GOEMOTIONS_TO_CANONICAL` |

---

## Configuration

```yaml
emotions:
  model: "distilroberta"      # "nrc" | "distilroberta" | "go_emotions"
  return_spans: true          # NRC: include word-level trigger spans
  min_words_for_emotion: 1    # Skip lines with fewer words
  dominant_top_k: 1           # How many top predictions to keep
  device: "auto"              # "auto" | "cpu" | "cuda"
  batch_size: 16              # Transformers batch size
```

---

## Pipeline Integration

### CLI

```bash
# Run up to Stage 6 (includes 0-5)
python main.py path/to/novel.txt --stage 6 -o output.json
```

### Programmatic

```python
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.c6_emotions import run_emotions
from src.converter.config import load_config

config = load_config("configs/pipeline1.yaml")
dialogue = attributed_to_dialogue(attributed, config.dialogue)
dialogue = run_emotions(dialogue, config.emotions)

# Access emotions
for dl in dialogue:
    if dl.kind in ("spoken", "thought") and dl.emotions:
        print(f"[{dl.attributed_line.speaker_id}] {dl.raw_text}")
        for e in dl.emotions:
            print(f"  -> {e['label']}: {e['confidence']:.3f}")
```

---

## Output Format

The `DialogueLine` dataclass gains an `emotions` field (list of dicts):

```python
@dataclass
class DialogueLine:
    attributed_line: AttributedLine
    kind: str  # "narration" | "spoken" | "thought"
    is_thought: bool = False
    raw_text: str = ""
    stripped_tag: Optional[str] = None
    rewritten: bool = False
    emotions: list[dict] = field(default_factory=list)  # NEW
```

Each emotion dict:
```python
{
    "label": str,              # canonical label
    "confidence": float,       # 0.0 - 1.0
    "source_label": str,       # original model label
    "trigger_spans": list[tuple[int, int]] | None  # char offsets in raw_text (NRC only)
}
```

---

## Implementation Details

### NRCModel (NRCLex)
- Lexicon-based, no ML model download
- Word-level: matches words against NRC Emotion Lexicon
- Returns normalized frequency as confidence
- Provides trigger spans (character offsets of matching words)
- Fast, no GPU needed

### TransformersModel (distilroberta / GoEmotions)
- Uses HuggingFace `pipeline("text-classification")`
- Loads model on first use (cached)
- Supports `device: "auto"` (CUDA if available)
- Batched inference (`batch_size` config)
- `top_k` controls how many raw predictions to return before canonical mapping

### GoEmotions Mapping
28 labels → 7 canonical (e.g., `admiration`→joy, `annoyance`→anger, `disappointment`→sadness)

---

## Testing

```bash
# Fast tests (NRC only)
pytest tests/convert/test_6_emotions.py -v

# Slow tests (requires transformers model download)
pytest tests/convert/test_6_emotions.py -v -m slow
```

Test coverage:
- Label mappings (all three models)
- NRCModel: empty text, joy, anger, trigger spans, batch
- TransformersModel: smoke tests (marked `@slow`)
- Pipeline: narration skip, short line skip, thought lines, top-k limit, output format

---

## Dependencies

| Package | Purpose | Install |
|---------|---------|---------|
| `nrclex` | NRCLex wrapper | `pip install nrclex` + `python -m textblob.download_corpora` |
| `transformers` | distilroberta/GoEmotions | `pip install transformers` |
| `torch` | Backend for transformers | `pip install torch` |

**Optional for production:** `en_core_web_trf` for better NER in Stage 1.

---

## Performance Notes

| Model | Typical Latency (per 34 lines) | Memory |
|-------|-------------------------------|--------|
| NRC | ~0.5s (CPU) | ~50 MB |
| distilroberta | ~8-10s (CPU) | ~300 MB |
| GoEmotions | ~10-12s (CPU) | ~500 MB |

- First run downloads model weights (~100-300 MB)
- Subsequent runs use HF cache
- GPU acceleration: set `device: "cuda"` in config

---

## Ren'Py Sprite Integration

The canonical emotions map directly to Ren'Py sprite expressions via `configs/emotions.yaml`:

```yaml
renpy_expression_map:
  normal: neutral
  default: neutral
  calm: neutral
  smile: joy
  happy: joy
  laugh: joy
  grin: joy
  blush: joy
  sad: sadness
  cry: sadness
  tears: sadness
  frown: sadness
  angry: anger
  mad: anger
  annoyed: anger
  pout: anger
  scared: fear
  afraid: fear
  nervous: fear
  sweat: fear
  surprised: surprise
  shocked: surprise
  gasp: surprise
  disgusted: disgust
  gross: disgust
```

Pipeline 2 (Renderer) can consume `DialogueLine.emotions` to auto-select sprites.

---

## Known Limitations (Dev)

| Limitation | Details |
|------------|---------|
| **Model dependency** | distilroberta/GoEmotions require `transformers` + `torch` (~600 MB download); light config uses NRC (no ML) |
| **NRC word-level only** | NRCLex matches individual words; misses phrase-level emotions (e.g., "not happy" → detects "happy") |
| **Canonical mapping loss** | GoEmotions 28→7 mapping loses nuance (e.g., "admiration" and "joy" both → joy) |
| **Trigger spans NRC-only** | distilroberta/GoEmotions don't provide word-level spans; `trigger_spans` null for transformer models |
| **Narration skipped** | No emotion annotation on narration lines even if emotionally charged |
| **Batch size tuning** | Default `batch_size=16` may OOM on CPU for large texts; adjust in config |