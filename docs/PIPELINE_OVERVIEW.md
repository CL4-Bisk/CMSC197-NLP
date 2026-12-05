# Pipeline 1 v2: Web Novel → VNScript (Compact Overview)

**Version:** 2.0  
**Architecture:** Three-pass linguistic character inventory + modular stages  
**Output:** `VNScript JSON` (shared schema with Pipeline 2 Extractor + Evaluation)

---

## Pipeline Stages

```
Raw Input (txt/html/epub/folder)
         │
         ▼
┌──────────────────────────────────────┐
│ c0_preprocess: Corpus A              │  ✅ COMPLETE
│ • Load & clean                       │
│ • Chapter split + scene breaks       │
│ • Drop log                           │
│ Output: PreprocessResult             │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c1_inventory: Character Inventory    │  ✅ COMPLETE
│ Pass 1: NER + POS on original text   │
│ Pass 2: Affix expansion (context)    │
│ Pass 3: Clustering + canonicalization│
│ Pass 3b: Surname aliases (Western)   │
│ Output: CharacterInventory           │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c2_boundary: Line Splitting (Corpus B)  │  ✅ COMPLETE
│ • Quote boundary detection           │
│ • Sentence splitting (spaCy/pySBD)   │
│ • Attribution tag grouping (group_id, tag_of) │
│ • Scare quote detection (scoring)    │
│ • Italic boundary splitting          │
│ • NO box capping (deferred to Stage 8)│
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c3_cues: Cue Annotation (Corpus C)   │  ✅ COMPLETE
│ • Mention linking (weighted registry)│
│ • Location cues (rules + embedding)  │
│ • Time cues (phrase matching)        │
│ • POV tracking (explicit + inherited)│
│ • Inheritance + scene break reset    │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c4_speakers: Speaker Assignment      │  ✅ COMPLETE
│ • Tag parsing (pre/post/colon)       │
│ • Grammatical subject extraction     │
│ • Coref + alternation fallback       │
│ • LLM fallback for low-confidence    │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c5_dialogue: Normalization           │  ✅ COMPLETE
│ D1: Rule-based classification        │
│   • narration / spoken / thought     │
│   • Quote merging (group_id + adj)   │
│   • Tag stripping (stripped_tag)     │
│ D2: LLM rewriting (stub)             │
│   • Reported → direct speech         │
│   • Narrated → thought lines         │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c6_emotions: Emotion Tagging         │  ← NEXT
│ • Spoken/thought lines only          │
│ • Context-aware transformer + NRC    │
│ • Canonical labels (emotions.yaml)   │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c7_segmenter: Scenarios/Events       │  ← NEXT
│ • Hard bounds: scene breaks, cues    │
│ • Character set change detection     │
│ • Embeddings as tiebreaker           │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c8_export: VNScript Assembly         │  ← NEXT
│ • Validation (IDs, speakers, labels) │
│ • JSON + optional Ren'Py .rpy        │
│ • Stage snapshots + run report       │
└──────────────────────────────────────┘
```

---

## Key Design Principles

| Principle | Implementation |
|-----------|----------------|
| **Stable IDs** | `hash(canonical_name)[:8]` → cross-run/pipeline consistency |
| **Linguistic grounding** | NER + POS + affix decomposition > pure fuzzy matching |
| **Name conventions** | Western (Given Surname) vs Chinese (Surname Given) |
| **Ambiguity preservation** | Chinese surnames unmerged → resolved at attribution (Stage 4) |
| **Stage snapshots** | Every stage outputs JSONL for debugging/scoring |
| **Config-driven** | All params in `pipeline1.yaml` with frozen dataclasses |

---

## Completed Stages

| Stage | Module | Tests | Status |
|-------|--------|-------|--------|
| **c0_preprocess** | `src/converter/c0_preprocess.py` | 67 | ✅ |
| **c1_inventory** | `src/converter/c1_inventory.py` | 15 integration | ✅ |
| **c2_boundary** | `src/converter/c2_boundary.py` | 32 | ✅ |
| **c3_cues** | `src/converter/c3_cues.py` | 25 | ✅ |
| **c4_speakers** | `src/converter/c4_speakers.py` | 40+ | ✅ |
| **c5_dialogue** | `src/converter/c5_dialogue.py` | 27 | ✅ |

> **Note:** `c0b_clean_names` module exists (`src/converter/c0b_clean_names.py`) but is **not used in the pipeline**. NER runs on original text for accuracy; cleaning logic is applied internally during alias normalization only.

---

## Configuration

All stages configured via `configs/pipeline1.yaml`:

```yaml
preprocess:
  single_newline_paragraphs: false
  drop_noise: true
  extra_noise_patterns: []

characters:
  ner_model: "spacy_trf"           # spacy_trf | spacy_sm | flair
  coref_model: "fastcoref"         # fastcoref | lingmess | none
  fuzzy_threshold: 85
  title_prefixes: [...]            # auto-loaded with JP/KR honorifics
  min_mentions_for_character: 2
  role_patterns: [...]
  narrator_detection: true
  narrator_min_consistency: 0.8

boundary:
  sentence_splitter: "spacy"        # "spacy" | "pysbd"
  quote_pairs:                      # Quote styles to detect (safe defaults only)
    "“": "”"       # “ ” - curly double quotes
    '"': '"'       # " " - straight double quotes
    "«": "»"       # « » - guillemets
    "「": "」"      # 「 」 - Japanese corner brackets
    "『": "』"      # 『 』 - Japanese double corner brackets
    "‹": "›"       # ‹ › - single guillemets
    # REMOVED (cause false positives):
    # "[": "]"       # [ ] - captures [System], [Quest], hashtags
    # "»": "«"       # » « - reverse guillemets, rarely used
    # "(": ")"       # ( ) - captures parentheticals like (quietly)
    # "{": "}"       # { } - braces
    # "《": "》"      # 《 》 - Chinese book title marks, not dialogue
    # "〈": "〉"      # 〈 〉 - Chinese angle brackets, not dialogue
  custom_attribution_verbs: []      # Additional verbs beyond defaults
  max_attribution_distance: 200     # Max chars from quote to tag
  scare_quote_threshold: 4          # Score threshold for scare quotes
  scare_quote_max_tag_distance: 200 # Max distance to tag for scoring

speaker:
  attribution_window: 3
  use_alternation: true
  min_confidence: 0.7               # Minimum confidence to assign speaker
  llm_fallback: false
  llm_model: "gpt-4o-mini"
  llm_confidence_threshold: 0.7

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

dialogue:
  classifier: "rules"               # "rules" | "bart_zeroshot"
  confidence_threshold: 0.7
  llm_fallback: false               # D2: LLM rewriting (stubbed)
  llm_model: "gpt-4o-mini"
  llm_confidence_threshold: 0.7
  merge_adjacent_same_speaker: true # Merge consecutive same-speaker quoted lines
  thought_min_words: 3              # Minimum words to classify italic as thought

emotions:
  model: "nrc"                      # "nrc" | "distilroberta" | "go_emotions"
  return_spans: true
  min_words_for_emotion: 1
  dominant_top_k: 1
  device: "auto"
  batch_size: 16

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

## Data Flow

```
PreprocessResult (chapters + drop_log)
       │
       ▼
CharacterInventory
  ├── characters: list[Character]     # stable ID, canonical_name, aliases, kind
  ├── narrator_id: str | None
  ├── registry: dict[alias_lower, Character]
  └── mention_index: list[Mention]    # sorted by chapter/para/offset
       │
       ▼
Corpus B (RawLine list from c2_boundary)
  ├── quoted, italic, scare_quote flags
  ├── group_id + tag_of (quote-attribution groups)
  └── char offsets preserved
       │
       ▼
Corpus C (CuedLine list from c3_cues)
  ├── mentions → CharacterInventory.registry
  ├── loc_cue / time_cue + inheritance
  └── pov_character tracking
       │
       ▼
Corpus D (AttributedLine list from c4_speakers)
  ├── speaker_id + confidence + method
  └── preserves full CuedLine chain
       │
       ▼
Corpus E (DialogueLine list from c5_dialogue)
  ├── kind: "narration" | "spoken" | "thought"
  ├── is_thought: bool
  ├── raw_text: normalized (merged quotes, stripped tags)
  ├── stripped_tag: attribution text removed
  └── rewritten: bool (D2 LLM rewrite applied)
```

---

## Next Stages (Planned)

| Stage | Purpose | Key Challenge |
|-------|---------|---------------|
| **c6_emotions** | Emotion tagging | Transformer + NRC hybrid |
| **c7_segmenter** | Scenario/event bounds | Cue-based hard bounds + embeddings |
| **c8_export** | VNScript assembly | Validation + snapshots + Ren'Py |

---

## Dependencies

| Stage | Core Libraries |
|-------|----------------|
| c0_preprocess | `trafilatura`, `charset_normalizer`, `zipfile`, `xml.etree`, `re` |
| c1_inventory | `spacy` (NER/POS), `rapidfuzz`, `fastcoref` (optional), `re` |
| c2_boundary | `spacy` (sentencizer) / `pysbd` (optional), `rapidfuzz` |
| c3_cues | `sentence-transformers` (embedding fallback), `numpy` |
| c4_speakers | `rapidfuzz` |
| c5_dialogue | — (pure Python, uses dataclasses) |
| c6+ (planned) | `transformers` (emotions) |

---

## Testing

```bash
# Unit tests (fast)
PYTHONPATH=. pytest tests/convert/test_0_preprocess.py -v
PYTHONPATH=. pytest tests/convert/test_1_inventory.py -v
PYTHONPATH=. pytest tests/convert/test_2_boundary.py -v
PYTHONPATH=. pytest tests/convert/test_3_cues.py -v
PYTHONPATH=. pytest tests/convert/test_4_speakers.py -v
PYTHONPATH=. pytest tests/convert/test_5_dialogue.py -v

# All tests
PYTHONPATH=. pytest tests/convert/ -v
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

*See `docs/STAGE_0_PREPROCESS.md`, `docs/STAGE_1_INVENTORY.md`, `docs/STAGE_2_BOUNDARY.md`, `docs/STAGE_3_CUES.md`, `docs/STAGE_4_SPEAKERS.md`, and `docs/STAGE_5_DIALOGUE.md` for detailed per-stage documentation.*