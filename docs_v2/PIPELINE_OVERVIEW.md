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
│ c0_preprocess: Corpus A              │
│ • Load & clean                       │
│ • Chapter split + scene breaks       │
│ • Drop log                           │
│ Output: PreprocessResult             │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c1_inventory: Character Inventory    │
│ Pass 1: NER + POS candidates         │
│ Pass 2: Affix expansion (context)    │
│ Pass 3: Clustering + canonicalization│
│ Pass 3b: Surname aliases (Western)   │
│ Output: CharacterInventory           │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c2_beats: Line Splitting (Corpus B)  │  ← NEXT
│ • Paragraph + quote + sentence split │
│ • Box limit capping                  │
│ • Quote + attribution grouping       │
│ • Scare quote detection              │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c3_cues: Cue Annotation              │  ← NEXT
│ • Mention linking                    │
│ • Location/time cues + inheritance   │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c4_attribution: Speaker Assignment   │  ← NEXT
│ • Tag parsing (pre/post quote)       │
│ • Grammatical subject                │
│ • Coref + alternation fallback       │
│ • LLM for low-confidence             │
└──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────┐
│ c5_dialoguing: Normalization         │  ← NEXT
│ • Narration/spoken/thought classify  │
│ • Quote merging + tag stripping      │
│ • Reported → direct speech (LLM)     │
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
| **c0_preprocess** | `src/converterv2/c0_preprocess.py` | 67 | ✅ |
| **c1_inventory** | `src/converterv2/c1_inventory.py` | 15 integration | ✅ |

---

## Configuration

All stages configured via `configs/pipeline1.yaml`:

```yaml
preprocess:
  single_newline_paragraphs: false
  drop_noise: true
  extra_noise_patterns: []

characters:
  ner_model: "spacy_sm"           # spacy_sm | spacy_trf | flair
  coref_model: "fastcoref"        # fastcoref | lingmess | none
  fuzzy_threshold: 85
  title_prefixes: [...]           # auto-loaded with JP/KR honorifics
  min_mentions_for_character: 2
  role_patterns: [...]
  narrator_detection: true
  narrator_min_consistency: 0.8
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
```

---

## Next Stages (Planned)

| Stage | Purpose | Key Challenge |
|-------|---------|---------------|
| **c2_beats** | Corpus B line splitting | Quote+attribution grouping, box limits |
| **c3_cues** | Location/time cues | Inheritance across lines |
| **c4_attribution** | Speaker assignment | Grammatical subject parsing + LLM fallback |
| **c5_dialoguing** | Speech normalization | Reported→direct conversion |
| **c6_emotions** | Emotion tagging | Transformer + NRC hybrid |
| **c7_segmenter** | Scenario/event bounds | Cue-based hard bounds + embeddings |
| **c8_export** | VNScript assembly | Validation + snapshots + Ren'Py |

---

## Dependencies

| Stage | Core Libraries |
|-------|----------------|
| c0_preprocess | `trafilatura`, `charset_normalizer`, `zipfile`, `xml.etree`, `re` |
| c1_inventory | `spacy` (NER/POS), `rapidfuzz`, `fastcoref` (optional), `re` |
| c2+ (planned) | `pysbd`/`spacy` (sentences), `sentence-transformers`, `transformers` (emotions) |

---

## Testing

```bash
# Unit tests (fast)
PYTHONPATH=. pytest tests/convert_v2/test_0_preprocess.py -v
PYTHONPATH=. pytest tests/convert_v2/test_1_inventory.py -v

# Integration tests (require spaCy models)
PYTHONPATH=. pytest tests/convert_v2/ -v -m slow
```

---

*See `docs_v2/STAGE_0_PREPROCESS.md` and `docs_v2/STAGE_1_INVENTORY.md` for detailed per-stage documentation.*