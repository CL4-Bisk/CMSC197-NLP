# Pipeline 1 v2 Progress Summary

**Date:** 2026-12-04  
**Branch:** pipeline-1-revised  
**Status:** Stages 0-4 Complete (175+ tests passing)

---

## Overview

Pipeline 1 v2 is a complete rewrite of the Web Novel → VNScript converter with a modular, stage-based architecture. Each stage produces a well-defined corpus with explicit data structures, enabling debugging, scoring, and incremental development.

---

## Completed Stages

| Stage | Module | Corpus | Tests | Status |
|-------|--------|--------|-------|--------|
| **c0_preprocess** | `src/converterv2/c0_preprocess.py` | Corpus A (Chapter + Paragraph) | 67 | ✅ |
| **c1_inventory** | `src/converterv2/c1_inventory.py` | CharacterInventory | 15 integration | ✅ |
| **c2_boundary** | `src/converterv2/c2_boundary.py` | Corpus B (RawLine) | 32 | ✅ |
| **c3_cues** | `src/converterv2/c3_cues.py` | Corpus C (CuedLine) | 25 | ✅ |
| **c4_speakers** | `src/converterv2/c4_speakers.py` | Corpus D (AttributedLine) | 40+ | ✅ |

**Total: 175+ tests passing**

---

## Pipeline Architecture

```
Raw Input (txt/html/epub/folder)
         │
         ▼
c0_preprocess: Corpus A
  • Load & clean (txt/html/epub/folder)
  • Chapter split + scene breaks
  • Drop log (noise, promos, scene breaks)
  Output: PreprocessResult (Chapters + Paragraphs)
         │
         ▼
c1_inventory: CharacterInventory
  Pass 1: NER + POS on ORIGINAL text
  Pass 2: Affix expansion (titles/suffixes)
  Pass 3: Clustering + canonicalization
  Pass 3b: Surname aliases (Western only)
  Output: CharacterInventory
         │
         ▼
c2_boundary: Corpus B (RawLine)
  • Quote boundary detection
  • Sentence splitting (spaCy/pySBD)
  • Attribution tag grouping (group_id, tag_of)
  • Scare quote detection (scoring)
  • Italic boundary splitting
  • NO box capping (deferred to Stage 8)
  Output: list[RawLine]
         │
         ▼
c3_cues: Corpus C (CuedLine)
  • Mention linking (weighted registry lookup)
  • Location cues (rules + embedding fallback)
  • Time cues (phrase matching)
  • POV tracking (explicit + inherited)
  • Inheritance + scene break reset
  Output: list[CuedLine]
         │
         ▼
c4_speakers: Corpus D (AttributedLine)
  • Tag parsing (pre/post/colon)
  • Grammatical subject extraction
  • Coref + alternation fallback
  • LLM fallback (config-gated)
  Output: list[AttributedLine]
```

---

## Key Technical Achievements

### 1. Character Alias Merging (Fixed Emilia-tan/Emilia)
- **Problem:** NER detected "Emilia", "Emilia-tan", "Emilia-tan's", "'s Emilia-tan's" as separate entities
- **Solution:** Internal normalization during alias matching:
  - `_normalize_for_matching`: strips `'s`, `’s`, nickname suffixes (`-tan`, `-kun`)
  - `_strip_titles`: handles leading possessives (`'s Emilia-tan's` → `Emilia-tan's`)
  - `_strip_nickname_suffixes`: handles `Emilia-tan's` → `Emilia`
- **Canonical scoring:** prefers clean forms: `Emilia` > `Emilia-tan` > `Emilia-tan's`
- **Result:** All 34 mentions correctly merge to canonical "Emilia"

### 2. Three-Pass Character Inventory
- **Pass 1:** spaCy NER (PERSON) + POS (PROPN) on original text
- **Pass 2:** Affix expansion (±50 chars: titles, honorifics, JP/KR suffixes, compounds)
- **Pass 3:** Clustering via affix decomposition → convention-aware fuzzy fallback
- **Pass 3b:** Western surname aliases only (e.g., "Wheeler" → "Marion Wheeler" if unique)

### 3. Name Convention Awareness
- **Western (Given Surname):** "Jim Falcon" + "Jim" → merge
- **Chinese (Surname Given):** "Lin" + "Lin Feng" → NO merge (ambiguity preserved for Stage 4)

### 4. Stage 2: Quote-Aware Line Splitting
- Quote-first splitting → sentence split within regions
- Attribution tag detection (pre/post/internal) with false positive filters
- `group_id` + `tag_of` linking quotes to attribution tags
- Scare quote detection (scoring: single word, no tag, "so-called", etc.)
- Italic boundary splitting (`*thought*`)
- Multi-paragraph quote carryover with same-character continuation logic

### 5. Stage 3: Cue Annotation
- Mention linking via weighted registry lookup (quoted=10, italic=8, narration=3)
- Location cues: rule-based keywords → embedding fallback (30+ settings)
- Time cues: phrase matching (5 TimeOfDay categories)
- POV tracking from italic/monologue lines
- Inheritance + hard reset at scene breaks

### 6. Stage 4: Speaker Attribution
- Cascade of 5 strategies: explicit tag → coref → nearest → alternation → context
- Confidence scoring with configurable threshold (default 0.7)
- Full lineage preserved (AttributedLine → CuedLine → RawLine)
- LLM fallback gated by config

---

## Configuration

All stages configured via `configs/pipeline1.yaml`:

```yaml
preprocess:
  single_newline_paragraphs: false
  drop_noise: true

characters:
  ner_model: "spacy_sm"
  coref_model: "fastcoref"
  fuzzy_threshold: 85
  min_mentions_for_character: 2

boundary:
  sentence_splitter: "spacy"
  scare_quote_threshold: 4

speaker:
  attribution_window: 3
  use_alternation: true
  min_confidence: 0.7
  llm_fallback: false

cues:
  mention_linking:
    min_match_score: 3
    context_weights:
      quoted_dialogue: 10
      italic_thought: 8
      narration: 3
  setting:
    method: "hybrid"
    embedding_threshold: 0.65
```

---

## Data Files Tested

| Source | Type | Chapters | Lines | Characters | Dialogue | Mentions |
|--------|------|----------|-------|------------|----------|----------|
| Re:Zero | txt | 1 | 384 | 6 | 5 | 131 |
| Antimemetics | HTML folder | 10 | 3,112 | 13 | 1,297 | 519 |
| Flower Bloom | HTML | 1 | 806 | 2 | 397 | 23 |

---

## Files Created/Modified

### Source Code
- `src/converterv2/config.py` — All stage configs (frozen dataclasses)
- `src/converterv2/constants.py` — Shared constants (verbs, prefixes, quote pairs, etc.)
- `src/converterv2/models.py` — Corpus A/B/C/D/E data classes
- `src/converterv2/c0_preprocess.py` — Stage 0
- `src/converterv2/c0b_clean_names.py` — Stage 0.5 (created, not used in pipeline)
- `src/converterv2/c1_inventory.py` — Stage 1
- `src/converterv2/c2_boundary.py` — Stage 2 (renamed from c2_beats)
- `src/converterv2/c3_cues.py` — Stage 3
- `src/converterv2/c4_speakers.py` — Stage 4 (renamed from c4_attribution)

### Tests
- `tests/convert_v2/test_0_preprocess.py` (67 tests)
- `tests/convert_v2/test_1_inventory.py` (15 integration)
- `tests/convert_v2/test_2_beats.py` (32 tests)
- `tests/convert_v2/test_3_cues.py` (25 tests)
- `tests/convert_v2/test_4_speakers.py` (40+ tests)

### Documentation
- `docs_v2/PIPELINE_OVERVIEW.md` — Complete pipeline overview
- `docs_v2/STAGE_0_PREPROCESS.md` — Stage 0 details
- `docs_v2/STAGE_1_INVENTORY.md` — Stage 1 details (fixed: NER on original text)
- `docs_v2/STAGE_2_BOUNDARY.md` — Stage 2 details (renamed from STAGE_2_BEATS.md)
- `docs_v2/STAGE_3_CUES.md` — Stage 3 details
- `docs_v2/STAGE_4_SPEAKERS.md` — Stage 4 details

---

## Next Stages (Planned)

| Stage | Purpose | Key Challenge |
|-------|---------|---------------|
| **c5_dialoguing** | Speech normalization | Reported→direct conversion |
| **c6_emotions** | Emotion tagging | Transformer + NRC hybrid |
| **c7_segmenter** | Scenario/event bounds | Cue-based hard bounds + embeddings |
| **c8_export** | VNScript assembly | Validation + snapshots + Ren'Py |

---

## Running Tests

```bash
# All v2 tests
PYTHONPATH=. pytest tests/convert_v2/ -v

# Individual stages
PYTHONPATH=. pytest tests/convert_v2/test_0_preprocess.py -v
PYTHONPATH=. pytest tests/convert_v2/test_1_inventory.py -v
PYTHONPATH=. pytest tests/convert_v2/test_2_beats.py -v
PYTHONPATH=. pytest tests/convert_v2/test_3_cues.py -v
PYTHONPATH=. pytest tests/convert_v2/test_4_speakers.py -v
```

---

## Resuming Work

To continue from this session:
1. Checkout branch: `git checkout pipeline-1-revised`
2. All tests pass: `PYTHONPATH=. pytest tests/convert_v2/`
3. Next stage: **c5_dialoguing** (Speech Normalization)
   - Input: Corpus D (AttributedLine) + CharacterInventory
   - Uses: kind classification (narration/spoken/thought), tag stripping, quote merging, reported→direct
   - Output: Corpus E (DialogueLine)