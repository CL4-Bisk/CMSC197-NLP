# Pipeline 1 — Implementation Status  (Internal Reference)

**Legend:** ✅ Implemented | ⚠️ Partially implemented / different | ❌ Not implemented | 🆕 Added vs. draft

> **Documentation:** This is the internal technical reference.  
> External/user-facing docs: [README.md](README.md)  
> Per-stage deep dives: `docs/STAGE_0_PREPROCESS.md` through `docs/STAGE_6_EMOTIONS.md`

---
**Validated stages:** 0 (preprocessing), 1 (character inventory), 2 (boundary detection), 3 (cue annotation), 4 (speaker attribution), 5 (dialogue normalization), 6 (emotions), 7 (scenario/event segmentation)

---

## Stage 0. Input: Corpus A
**Module:** `c0_preprocess.py` ✅

In: raw chapters (txt, html, epub).
Does: cleaning, chapter split, scene-break flags, and a drop log for removed paragraphs.
- ✅ Fixed promo regex (word-boundary + CTA verb gate + length gate ≤200 chars) — [`c0_preprocess.py:37-50`](src/converter/c0_preprocess.py#L37-L50)
- ✅ Fixed `...` / `…` scene-break rule: **NOT** a scene break (treated as paragraph separator) — [`c0_preprocess.py:230-242`](src/converter/c0_preprocess.py#L230-L242)
- ✅ Invisible chars, NBSP, markdown bold/bullets stripped; `*italic*` preserved
- ✅ Doc boundary (`\f\f`) between EPUB spine items / folder files
- ✅ Drop log entries: `noise_pattern`, `promo`, `inline_note`, `empty`, `scene_break`, `doc_boundary`

**🆕 Stage 0.5 (added):** `c0b_clean_names.py` — punctuation/possessive/nickname cleaning for NER with offset mapping back to original text.

Out: chapters → paragraphs, with `scene_break_before` and the drop log.

---

## Stage 1. Character Inventory
**Module:** `c1_inventory.py` ✅

In: Corpus A.
Does:
- ✅ Run NER for names (spaCy `en_core_web_trf`/`sm`; PERSON/PER only)
- ⚠️ Optionally run coref (fastcoref/lingmess) — implemented but optional via config; falls back gracefully if not installed
- ✅ Merge aliases after stripping titles (including `Dr.`/`Mr.`/`Prof.` etc.) — [`constants.py:116-142`](src/converter/constants.py#L116-L142)
- ✅ **No surname-only or first-token merging** for Chinese names (convention-aware)
- ✅ Add role characters ("the elder", "a guard") via regex patterns
- ✅ Add narrator/first-person entry via consistency scoring
- ✅ Keep pronouns out of aliases (pronoun mentions stored separately with `resolved_to`)
- ✅ Name convention detection: Western (Given Surname) vs Chinese (Surname Given) — [`c1_inventory.py:392-416`](src/converter/c1_inventory.py#L392-L416)
- ✅ Two-pass alias clustering: affix decomposition → convention-aware fuzzy — [`c1_inventory.py:531-647`](src/converter/c1_inventory.py#L531-L647)
- ✅ Post-clustering surname-only merge (Western only) — [`c1_inventory.py:665-746`](src/converter/c1_inventory.py#L665-L746)
- ✅ Non-person filter (organizations, locations, known false positives) — [`c1_inventory.py:749-803`](src/converter/c1_inventory.py#L749-L803)

Modules: `c1_inventory.py`; spaCy, rapidfuzz, fastcoref (optional).
Out: character registry (id, name, aliases, kind: `named` | `role` | `narrator`) plus mention spans as offsets in Corpus A.

---

## Stage 2. Line Splitting: Corpus B
**Module:** `c2_boundary.py` ✅

In: Corpus A and the mention spans.
Does:
- ✅ Split on paragraph and quote boundaries, then by sentence
- ✅ Cap narration and speech at the box limit — **deferred to Stage 8** (not enforced here)
- ✅ Group a quote with its attribution tag (`group_id`, `tag_of`)
- ✅ Flag scare quotes so they aren't treated as speech (score-based, threshold=4)
- ✅ Handle unclosed quote carryover across paragraphs (reset at scene breaks)
- ✅ Internal attribution tags: `"Hello," he said, "world."` → both quotes share `group_id` and `tag_of`
- ✅ Preserve `*italic*` markers; split non-quote at italic boundaries
- ✅ Chinese/Japanese quote pairs (`「」`, `『』`) + guillemets + curly/straight

Modules: `c2_boundary.py` built on `preprocess.split_paragraph`; sentence splitter (spaCy sentencizer or pySBD).
Out: B lines with id, text, raw_span, quoted, italic, group_id, tag_of, scene_break_before, scare_quote.

---

## Stage 3. Cue Annotation
**Module:** `c3_cues.py` ✅

In: B lines and the registry.
Does:
- ✅ Link mentions to lines (context-weighted scoring: quoted=10, italic=8, narration=3, scare=-5, near_tag=+5)
- ✅ Flag location cues per line, matched on word boundaries (built-in keyword dict + optional embedding)
- ✅ Flag time cues per line (rule-based phrases: dawn, noon, sunset, midnight, etc.)
- ✅ Carry last known time and place forward (inheritance), hard reset at scene breaks
- ✅ Track explicit POV from italic/monologue lines

Modules: `c3_cues.py` (replaces time/setting code from old `segmenter.py`); gazetteer from spaCy GPE/LOC/FAC entities + built-in `SETTING_KEYWORDS`.
Out: mentions, loc_cue, time_cue, time_inherited, loc_inherited, pov_character on each line.

---

## Stage 4. Speaker Attribution: Corpus C (in place)
**Module:** `c4_speakers.py` ✅

In: annotated B lines.
Does:
- ✅ Parse tags both before and after the quote, within the paragraph (pre, post, internal, colon)
- ✅ Pick the nearest grammatical subject from tag text (fuzzy match to registry)
- ✅ Use coref (pronoun at dialogue start → last speaker) and alternation as fallbacks
- ✅ Send low-confidence lines to UNKNOWN (min_confidence=0.7 default)
- ✅ Give monologue lines a speaker too (via attribution tag or coref)

Modules: `c4_speakers.py` (replaces second half of old `characters.py`); optional LLM client (stubbed, not implemented).
Out: speaker_id or `UNKNOWN`, speaker_conf, speaker_method (`tag` | `coref` | `nearest` | `alternation` | `context` | `unknown`).

---

## Stage 5. Dialoguing: Corpus D
**Module:** `c5_dialogue.py` ✅

In: C lines.
D1 (rule-based):
- ✅ Classify each line as narration, spoken or thought (heuristic + speaker presence) — [`c5_dialogue.py:58-78`](src/converter/c5_dialogue.py#L58-L78)
- ✅ Strip attribution tags and merge split quotes (group_id + adjacent same-speaker) — [`c5_dialogue.py:139-224`](src/converter/c5_dialogue.py#L139-L224)
- ✅ Keep the removed tag in `stripped_tag`
- ✅ Hybrid italic rule: word_count ≥ thought_min_words (default 3) OR ends with thought punctuation (., !, ?, …, —, –) → thought; else narration — [`c5_dialogue.py:42-56`](src/converter/c5_dialogue.py#L42-L56)
- ✅ Scene-break-aware merging (Pass 1 splits on scene breaks, Pass 2 checks for scene breaks between attributed lines) — [`c5_dialogue.py:80-96, 240-248`](src/converter/c5_dialogue.py#L80-L96)
D2 (LLM - stubbed):
- ✅ Stub implementation with `llm_fallback` config (returns unchanged, `rewritten=False`) — [`c5_dialogue.py:311-334`](src/converter/c5_dialogue.py#L311-L334)

Modules: `c5_dialogue.py`; `DialogueConfig` in `config.py` — [`config.py:80-91`](src/converter/config.py#L80-L91)
Out: kind (narration | spoken | thought), is_thought, normalized text (raw_text), stripped_tag, rewritten.

---

## Stage 6. Emotions: Corpus F
**Module:** `c6_emotions.py` ✅

In: E lines (spoken + thought only; narration skipped).
Does:
- ✅ Tag spoken and thought lines only; narration gets none
- ✅ Three backend models:
  - **NRCLex** (`model: "nrc"`): Word-level lexicon, free trigger spans, no download, fast
  - **distilroberta** (`model: "distilroberta"`, default): j-hartmann/emotion-english-distilroberta-base, 7 Ekman labels, context-aware
  - **GoEmotions** (`model: "go_emotions"`): SamLowe/roberta-base-go_emotions, 28→7 mapped labels
- ✅ Canonical 7 Ekman labels + neutral: `neutral, joy, sadness, anger, fear, surprise, disgust`
- ✅ Output format: `{label, confidence, source_label, trigger_spans?}` per line
- ✅ Config: `dominant_top_k` (top-1 by default), `min_words_for_emotion`, `batch_size`, `device`
- ✅ Validates against `configs/emotions.yaml` (includes Ren'Py sprite map)

Modules: `c6_emotions.py`; transformers, nrclex (optional); `emotions.yaml` as single source of truth.
Out: `DialogueLine.emotions` field (list of predictions).

---

## Stage 7. Scenarios and Events
**Module:** `c7_segment.py` ✅ **Complete**

In: Corpus F (DialogueLine list from Stage 6 — spoken + thought + narration with cues).
Does:
- ✅ **Hard boundaries** (always enforced):
  - Scene breaks (`scene_break_before`)
  - Time cue changes (`time_cue` differs)
  - Location cue changes (`loc_cue` differs)
  - POV character changes (`pov_character` differs)
- ✅ **Soft boundary** (character presence shift):
  - Jaccard similarity of character sets in sliding window drops below threshold
  - Window size & threshold configurable
- ✅ **Embedding tiebreaker** (optional, disabled by default):
  - Cosine similarity drop between adjacent lines using sentence-transformers
  - Only applied where no hard boundary exists
- ✅ **Min segment enforcement**: segments < `min_segment_lines` merged with adjacent (never across hard boundaries)
- ✅ **Scenario metadata aggregation** from lines:
  - `name`: derived from loc_cue, time_cue, pov_character, top speaker
  - `time_cue`: most frequent non-None in segment
  - `loc_cue`: most frequent non-None in segment
  - `pov_character`: most frequent non-None, fallback to top speaker
  - `characters_present`: union of all speakers in segment
- ✅ **Event grouping** (configurable):
  - `chapter`: all scenarios in same chapter = one event (default)
  - `time_gap`: gap > `max_gap_lines` between scenarios = new event
  - `character_arc`: POV/character continuity tracking

Modules: `c7_segment.py`; optional `sentence-transformers` for embeddings.
Out: `SegmentResult` with `scenarios: list[Scenario]`, `events: list[Event]`, `line_to_scenario: dict[int, str]`.

**Config (`configs/pipeline1.yaml`):**
```yaml
segment:
  scene_break_boundary: true
  time_change_boundary: true
  location_change_boundary: true
  pov_change_boundary: true
  character_presence_change: true
  presence_window: 5
  presence_jaccard_threshold: 0.3
  use_embeddings: false
  embedding_model: all-MiniLM-L6-v2
  embedding_threshold: 0.65
  min_segment_lines: 3
  event_grouping: chapter
  max_gap_lines: 50
```

---

## Stage 8. Assemble and Export
**Module:** `c8_export.py` + `pipeline.py` ❌ **NOT IMPLEMENTED**

In: everything above.
Does:
- ❌ Build VNScript with global sequential IDs
- ❌ Run the validator: unique IDs, speakers exist, labels valid, offsets valid
- ❌ Lint the box limits (including narration)
- ❌ Write JSON, with `.rpy` optional
- ❌ Keep stage snapshots and the drop log

Modules: `c8_export.py` and `pipeline.py` (both empty today in old `converter/`); `utils.py`; `schema.py`; `pipeline1.yaml` with a loader.
Out: VNScript JSON, per-stage snapshots (JSONL), and a run report.

---

## Configuration
**File:** `configs/pipeline1.yaml` ✅

All stages configured via YAML. Loaded by `config.py` into typed `PipelineConfig` dataclasses.

> **Note:** `ner_model: "spacy_trf"` and `coref_model: "fastcoref"` are set as defaults in config but are **optional dependencies** (see `requirements.txt`). The code gracefully falls back to `spacy_sm` and no-coref if these packages/models are not installed. For production use, install `en_core_web_trf` and `fastcoref`.

---

## Testing
**Location:** `tests/convert/` ✅

| Test file | Tests | Notes |
|-----------|-------|-------|
| `test_0_preprocess.py` | 45 | Fast, no external deps |
| `test_1_inventory.py` | 27 | 16 `@slow` (require spaCy model) |
| `test_2_boundary.py` | 32 | Fast |
| `test_3_cues.py` | 25 | Fast (embedding fallback mocked) |
| `test_4_speakers.py` | 23 | Fast |
| `test_5_dialogue.py` | 29 | Fast |
| `test_6_emotions.py` | 16 | 2 `@slow` (require transformers model) |
| `test_7_segment.py` | 26 | Fast (unit + integration) 🆕 |

Run: `pytest tests/convert/ -v` (add `-m slow` for integration tests)

---

## CLI Entry
**File:** `main.py` ✅

```bash
python main.py path/to/novel.txt --stage 0   # Stage 0 only
python main.py path/to/novel.txt --stage 1   # Stages 0–1
python main.py path/to/novel.txt --stage 2   # Stages 0–2
python main.py path/to/novel.txt --stage 3   # Stages 0–3
python main.py path/to/novel.txt --stage 4   # Stages 0–4
python main.py path/to/novel.txt --stage 5   # Stages 0–5
python main.py path/to/novel.txt --stage 6   # Stages 0–6
python main.py path/to/novel.txt --stage 7   # Stages 0–7 (max validated)
```

---

## Summary

| Stage | Status | Module |
|-------|--------|--------|
| 0 | ✅ Complete | `c0_preprocess.py` |
| 0.5 | 🆕 Added | `c0b_clean_names.py` |
| 1 | ✅ Complete | `c1_inventory.py` |
| 2 | ✅ Complete | `c2_boundary.py` |
| 3 | ✅ Complete | `c3_cues.py` |
| 4 | ✅ Complete | `c4_speakers.py` |
| 5 | ✅ Complete | `c5_dialogue.py` |
| 6 | ✅ Complete | `c6_emotions.py` |
| **7** | ✅ **Complete** | `c7_segment.py` 🆕 |
| 8 | ❌ Missing | `c8_export.py` + `pipeline.py` |

**Validated pipeline: Stages 0–7.** Stage 8 needs implementation.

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

### 7. Stage 5: Dialogue Normalization
- **D1 Rule-based:** Hybrid classification (italic heuristic: word_count ≥ 3 OR ends with punctuation)
- **Two-pass quote merging:** Pass 1: group_id (scene-break-aware), Pass 2: adjacent same-speaker (raw.quoted guard)
- **Tag stripping:** Attribution tags preserved in `stripped_tag`
- **Scene-break awareness:** Groups split at scene breaks; Pass 2 checks original attributed indices
- **D2 LLM stub:** Config-gated (`llm_fallback`), returns `rewritten=False`

---

## Data Files Tested (Stage 5)

| Source | Type | Chapters | Corpus B | Corpus D | Corpus E (kinds) | Stripped Tags |
|--------|------|----------|----------|----------|----------|------------------|---------------|
| Re:Zero | txt | 1 | 381 | 84 | narration:213, spoken:78 | 75 |
| Antimemetics | HTML | 1 | 80 | 0 | narration:67, thought:13 | 0 |
| NIS Agent | txt (3 files) | 3 | 395 | 123 | narration:210, spoken:98 | 23 |
| Flower Bloom | HTML (folder) | 1 | 676 | 68 | narration:340, thought:36, spoken:148 | 87 |

> **Note:** `data/output/flower_bloom_stage5.json` and `data/output/flower_bloom_stage5_folder.json` are byte-identical (same input, folder vs single-file loading). `data/output/rezero-part-1.json` is stale (Stage 0-era format, 2026-11-30). Consider removing or regenerating.

---

## Files Created/Modified

### Source Code
- `src/converter/config.py` — All stage configs (frozen dataclasses)
- `src/converter/constants.py` — Shared constants (verbs, prefixes, quote pairs, etc.)
- `src/converter/models.py` — Corpus A/B/C/D/E/F data classes + Scenario/Event
- `src/converter/c0_preprocess.py` — Stage 0
- `src/converter/c0b_clean_names.py` — Stage 0.5 (created, not used in pipeline)
- `src/converter/c1_inventory.py` — Stage 1
- `src/converter/c2_boundary.py` — Stage 2 (renamed from c2_beats)
- `src/converter/c3_cues.py` — Stage 3
- `src/converter/c4_speakers.py` — Stage 4 (renamed from c4_attribution)
- `src/converter/c5_dialogue.py` — Stage 5
- `src/converter/c6_emotions.py` — Stage 6 🆕
- `src/converter/c7_segment.py` — Stage 7 🆕

### Tests
- `tests/convert/test_0_preprocess.py` — 45 tests
- `tests/convert/test_1_inventory.py` — 27 tests (16 `@slow` requiring spaCy)
- `tests/convert/test_2_boundary.py` — 32 tests
- `tests/convert/test_3_cues.py` — 25 tests
- `tests/convert/test_4_speakers.py` — 23 tests
- `tests/convert/test_5_dialogue.py` — 29 tests
- `tests/convert/test_6_emotions.py` — 16 tests (2 `@slow` requiring transformers) 🆕
- `tests/convert/test_7_segment.py` — 26 tests 🆕

### Documentation
- `PIPELINE_STATUS.md` — Implementation tracker (this file)
- `docs/PIPELINE_OVERVIEW.md` — Compact technical reference
- `docs/STAGE_0_PREPROCESS.md` — Stage 0 details
- `docs/STAGE_1_INVENTORY.md` — Stage 1 details
- `docs/STAGE_2_BOUNDARY.md` — Stage 2 details
- `docs/STAGE_3_CUES.md` — Stage 3 details
- `docs/STAGE_4_SPEAKERS.md` — Stage 4 details
- `docs/STAGE_5_DIALOGUE.md` — Stage 5 details
- `docs/STAGE_6_EMOTIONS.md` — Stage 6 details 🆕
- `docs/STAGE_7_SEGMENT.md` — Stage 7 details 🆕
- `README.md` — User-facing documentation