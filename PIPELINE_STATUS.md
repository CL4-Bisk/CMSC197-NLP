# Pipeline 1 — Implementation Status  (Internal Reference)

**Legend:** ✅ Implemented | ⚠️ Partially implemented / different | ❌ Not implemented | 🆕 Added vs. draft

> **Documentation:** This is the internal technical reference.  
> External/user-facing docs: [README.md](README.md)  
> Per-stage deep dives: `docs/STAGE_0_PREPROCESS.md` through `docs/STAGE_6_EMOTIONS.md`

---
**Validated stages:** 0 (preprocessing), 1 (character inventory), 2 (boundary detection), 3 (cue annotation), 4 (speaker attribution), 5 (dialogue normalization), 6 (emotions), 7 (scenario/event segmentation), **8 (VNScript export)** ✅

> **Parts A & B Complete (2026-12-09):** Scene break fixes (A1-A5), transformer defaults (B1-B6), light config, fail-fast errors. Non-slow tests: **230 passed, 39 deselected**.
>
> **Cleanup (2026-12-10):** Removed invalid speaker-attribution evaluation scripts and "gold" labels (copies of system predictions). Removed "99.5% baseline / C1 complete" claims — speaker attribution evaluation deferred to separate eval track (compare Pipeline 1 VNScript with Pipeline 2 extractor VNScript). Fixed stale memory lines: "requires ≥8 GB / ≥6 GB" → "not measured; OOM at 3.7 GB container".

---

## Stage 0. Input: Corpus A
**Module:** `c0_preprocess.py` ✅

In: raw chapters (txt, html, epub).
Does: cleaning, chapter split, scene-break flags, and a drop log for removed paragraphs.
- ✅ Fixed promo regex (word-boundary + CTA verb gate + length gate ≤200 chars) — [`c0_preprocess.py:37-50`](src/converter/c0_preprocess.py#L37-L50)
- ✅ Fixed `...` / `…` scene-break rule: **NOT** a scene break (treated as paragraph separator) — [`c0_preprocess.py:230-242`](src/converter/c0_preprocess.py#L230-L242)
- ✅ **A1: Antimemetics HTML centered asterisk detection** — `_convert_centered_symbols_to_scene_breaks()` in `html_to_text()` converts `<p style="text-align: center;">*</p>` to `***` before trafilatura processing
- ✅ **A2/A3: Scene break handling** — General symbol pattern (≥3 symbols); `<hr>`→`---` for Royal Road; check BEFORE noise/empty stripping; normalization of escaped breaks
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
- ✅ Run NER for names (spaCy `en_core_web_trf`/`sm`; PERSON/PER only) — **default: spacy_sm**; `spacy_trf` is the best-config option
- ⚠️ Optionally run coref (fastcoref/lingmess) — implemented; **default: fastcoref**; fails fast with clear error if missing
- ✅ Merge aliases after stripping titles (including `Dr.`/`Mr.`/`Prof.` etc.) — [`constants.py:116-142`](src/converter/constants.py#L116-L142)
- ✅ **No surname-only or first-token merging** for Chinese names (convention-aware)
- ✅ Add role characters ("the elder", "a guard") via regex patterns
- ✅ **Narrator/POV character detection (FIXED)** — scans NARRATION ONLY for first-person pronouns; marks existing character with `is_narrator=True` and `first_person=True`; no fake narrator entity created
- ✅ **A4: test_narrator_alternation fixed** — updated to use `require_both_signals=False` matching pipeline1.yaml defaults
- ✅ **B4: Fail-fast fastcoref loading** — clear error with fix command if package missing
- ✅ **B1: Default narrator thresholds** — `min_fp_rate_per_100: 1.0`, `min_fp_paragraph_ratio: 0.15`, `require_both_signals: true`
- ✅ **Multi-paragraph quote handling** — `build_quote_mask()` with `carryover_stack` for unclosed quotes across paragraphs
- ✅ **Apostrophe handling** — `_is_apostrophe()` skips contractions/possessives (`don't`, `Subaru's`) in quote detection
- ✅ **`require_both_signals` logic fixed** — correctly requires BOTH narration signals (rate + para ratio) when enabled; dialogue signal is independent override
- ✅ Keep pronouns out of aliases (pronoun mentions stored separately with `resolved_to`)
- ✅ Name convention detection: Western (Given Surname) vs Chinese (Surname Given) — [`c1_inventory.py:392-416`](src/converter/c1_inventory.py#L392-L416)
- ✅ Two-pass alias clustering: affix decomposition → convention-aware fuzzy — [`c1_inventory.py:531-647`](src/converter/c1_inventory.py#L531-L647)
- ✅ Post-clustering surname-only merge (Western only) — [`c1_inventory.py:665-746`](src/converter/c1_inventory.py#L665-L746)
- ✅ Non-person filter (organizations, locations, known false positives) — [`c1_inventory.py:749-803`](src/converter/c1_inventory.py#L749-L803)

Modules: `c1_inventory.py`; spaCy, rapidfuzz, fastcoref (default).
Out: character registry (id, name, aliases, kind: `named` | `role`) plus mention spans as offsets in Corpus A. Narrator marked via `is_narrator` flag on existing character.

### 🔴 Known Narrator Detection Limitations (without coref)
| Dataset | POV Style | Expected | Actual (no coref) | Issue |
|---------|-----------|----------|-------------------|-------|
| **Flower Bloom** | 1st-person (Su) | Su | Ran of Hoa-Trinh ❌ | Name fallback picks most-mentioned; coref needed to resolve "I"→Su |
| **Antimemetics** | 1st-person (M. Wheeler) | Wheeler | None ✅ | Low FP rate (0.30/100) correctly returns None |
| **Re:Zero** | 3rd-person script | None | None ✅ | Script format, no FP pronouns in narration |
| **NIS Agent** | 3rd-person limited | None | Son Jinwook ❌ | Smart quotes/apostrophes in text break quote masking |

**Recommendation:** Enable `coref_model: "fastcoref"` for production narrator detection. Without coref, first-person narrator detection is unreliable (name fallback picks wrong character).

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
- ✅ **B4: Fail-fast sentence-transformers loading** — `_get_embedding_model()` raises clear error with fix command if package missing

Modules: `c3_cues.py` (replaces time/setting code from old `segmenter.py`); gazetteer from spaCy GPE/LOC/FAC entities + built-in `SETTING_KEYWORDS`. **Default: `use_embeddings: true` (requires sentence-transformers)**
Out: mentions, loc_cue, time_cue, time_inherited, loc_inherited, pov_character on each line.

---

## Stage 4. Speaker Attribution: Corpus C (in place)
**Module:** `c4_speakers.py` ✅*

In: annotated B lines.
Does:
- ✅ Parse tags both before and after the quote, within the paragraph (pre, post, internal, colon)
- ✅ Pick the nearest grammatical subject from tag text (fuzzy match to registry)
- ✅ Use same-quote-group pronoun tags and alternation as fallbacks; pronouns in dialogue content do not determine the speaker
- ✅ Send low-confidence lines to UNKNOWN (min_confidence=0.7 default)
- ✅ Give monologue lines a speaker when an attribution tag or same-group pronoun tag resolves
- ⚠️ Ambiguous dialogue-tag pronouns outside their quote group are not confidently resolved; they may remain unknown (or use nearby narration at the configured threshold)

Modules: `c4_speakers.py` (replaces second half of old `characters.py`); optional LLM client (stubbed, not implemented).
Out: speaker_id or `UNKNOWN`, speaker_conf, speaker_method (`tag` | `coref_tag` | `nearest` | `alternation` | `context` | `unknown`).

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
  - **distilroberta** (`model: "distilroberta"`, **default**): j-hartmann/emotion-english-distilroberta-base, 7 Ekman labels, context-aware
  - **GoEmotions** (`model: "go_emotions"`): SamLowe/roberta-base-go_emotions, 28→7 mapped labels
- ✅ Canonical 7 Ekman labels + neutral: `neutral, joy, sadness, anger, fear, surprise, disgust`
- ✅ Output format: `{label, confidence, source_label, trigger_spans?}` per line
- ✅ Config: `dominant_top_k` (top-1 by default), `min_words_for_emotion`, `batch_size`, `device`
- ✅ Validates against `configs/emotions.yaml` (includes Ren'Py sprite map)
- ✅ **A5: NLTK data auto-download** — `_ensure_nltk_data()` downloads `punkt_tab`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`
- ✅ **B4: Fail-fast transformers/torch loading** — `TransformersModel._load()` raises clear error with fix command if packages/models missing

Modules: `c6_emotions.py`; transformers, nrclex, torch (default). **Default model: distilroberta (requires transformers)**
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
- ✅ **Embedding tiebreaker** (optional, **enabled by default**):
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
- ✅ **B4: Fail-fast sentence-transformers loading** — `_compute_embedding_boundaries()` raises clear error with fix command if package missing

Modules: `c7_segment.py`; **default: `sentence-transformers` for embeddings (`use_embeddings: true`)**.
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
  use_embeddings: true
  embedding_model: all-MiniLM-L6-v2
  embedding_threshold: 0.65
  min_segment_lines: 3
  event_grouping: chapter
  max_gap_lines: 50
```

---

## Stage 8. Assemble and Export
**Module:** `c8_export.py` + `validator.py` + `pipeline.py` ✅ **COMPLETE**

In: everything above (Stage 0–7 outputs).
Does:
- ✅ Build VNScript with global sequential IDs (char_001..., evt_001..., scn_001..., ln_000001...)
- ✅ Run the validator (strict/collect): unique IDs, speakers exist, labels valid, offsets valid, ordering
- ✅ Lint box limits (280 default, applies to narration AND dialogue); auto-split at sentence/clause/whitespace
- ✅ Write JSON to stdout or `-o`; run report to `--report-output`
- ✅ Keep drop log in report; per-stage snapshots available via `--stage N` (0–7)

Modules: `c8_export.py`, `validator.py`, `pipeline.py`; uses `schema.py` models directly.
Out: VNScript JSON (stdout or file), RunReport JSON (--report-output), logs to stderr.
Config: `exporter.auto_split_long_lines: true` (default), `exporter.dialogue_box_limit: 280`

---

## Configuration
**Files:** `configs/pipeline1.yaml` (default, transformers), `configs/pipeline1_light.yaml` (lightweight, no transformers) ✅

All stages configured via YAML. Loaded by `config.py` into typed `PipelineConfig` dataclasses. Unknown keys warn.

**Default config (`pipeline1.yaml`) — transformer models:**
- `ner_model: spacy_sm` (best-config override: `spacy_trf`, requires `en_core_web_trf` ~440 MB)
- `coref_model: fastcoref` (requires fastcoref model ~350 MB)
- `emotions.model: distilroberta` (requires transformers model ~250 MB)
- `segment.use_embeddings: true` (requires sentence-transformers ~90 MB)
- **Total first-run downloads: ~1.1 GB**

**Light config (`pipeline1_light.yaml`) — core only:**
- `ner_model: spacy_sm`, `coref_model: none`, `emotions.model: nrc`, `segment.use_embeddings: false`
- Narrator thresholds relaxed: `min_fp_rate_per_100: 3.0`, `min_fp_paragraph_ratio: 0.3`, `require_both_signals: false`

> **Fail-fast behavior:** If a required transformer package/model is missing, the pipeline raises a clear `RuntimeError` with the fix command (`pip install -e .`, spacy download, or `--config configs/pipeline1_light.yaml`). No silent fallbacks.

---

## Testing
**Location:** `tests/convert/` ✅

| Test file | Tests | Notes |
|-----------|-------|-------|
| `test_0_preprocess.py` | 46 | Fast, no external deps (added `test_scene_break_at_end_of_text_has_no_following_paragraph`) |
| `test_1_inventory.py` | 30 | 16 `@slow` (require spaCy model), 1 skipped (added `test_default_model_names_cant_drift`) |
| `test_2_boundary.py` | 32 | Fast |
| `test_3_cues.py` | 25 | Fast (uses `pipeline1_light.yaml`, no transformers) |
| `test_4_speakers.py` | 23 | Fast (uses `pipeline1_light.yaml`, `test_narrator_alternation` fixed) |
| `test_5_dialogue.py` | 29 | Fast (uses `pipeline1_light.yaml`) |
| `test_6_emotions.py` | 16 | 2 `@slow` (require transformers model) |
| `test_7_segment.py` | 26 | Fast (unit + integration, uses `pipeline1_light.yaml`) 🆕 |

Run: `pytest tests/convert/ -v` (add `-m slow` for integration tests)
Run non-slow only: `pytest tests/convert/ -m "not slow"`

**Total: 230 passed, 39 deselected (non-slow); slow tests importable, run with `-m slow`**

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
| 0 | ✅ **Complete (A1-A3 scene breaks fixed)** | `c0_preprocess.py` |
| 0.5 | 🆕 Added | `c0b_clean_names.py` |
| 1 | ✅ **Complete (A4 narrator test fixed, B1/B4 defaults/fail-fast)** | `c1_inventory.py` + `quotes.py` |
| 2 | ✅ Complete | `c2_boundary.py` |
| 3 | ✅ **Complete (B4 fail-fast embeddings, B3 light config tests)** | `c3_cues.py` |
| 4 | ✅ **Complete* (Part C: attribution quality pending)** | `c4_speakers.py` |
| 5 | ✅ **Complete (B3 light config tests)** | `c5_dialogue.py` |
| 6 | ✅ **Complete (A5 NLTK, B1/B4 defaults/fail-fast)** | `c6_emotions.py` |
| **7** | ✅ **Complete (B1/B4 defaults/fail-fast, B3 light config)** | `c7_segment.py` 🆕 |
| 8 | ✅ **Complete** | `c8_export.py` + `validator.py` + `pipeline.py` |

* = Part C (Item 6) — Stage 4 attribution quality refactor pending

**Validated pipeline: Stages 0–8.** Non-slow tests: **260 passed, 39 deselected**. Stage 8 complete.

---

## Key Technical Achievements

### 1. Character Alias Merging (Fixed Emilia-tan/Emilia)

### 4. Multi-Paragaph Quote Handling & Narrator Detection Fixes 🆕
- **`carryover_stack` for multi-paragraph quotes** — Tracks unclosed quotes across paragraph boundaries with absolute character offsets in `_find_quote_spans()` and `build_quote_mask(per_paragraph=True)`
- **`_is_apostrophe()` helper** — Prevents contractions (`don't`, `I'm`) and possessives (`Subaru's`, `Wheeler's`) from being treated as quote boundaries
- **Per-paragraph counting** — `count_first_person_outside_quotes`, `count_tokens_outside_quotes`, `count_i_speech_tags_outside_quotes` all use per-paragraph mode with carryover
- **`require_both_signals` logic corrected** — `_detect_narrator()` now properly requires BOTH narration signals (rate ≥ threshold AND para_ratio ≥ threshold) when `require_both_signals=True`; dialogue signal is independent
- **Dead code removed** — Cleaned unreachable fallback logic in `_detect_narrator()`
- **Dialogue fallback fixed** — `_find_dialogue_first_person_character()` now returns `None` without coref (previously returned first non-role character)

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
- Cascade: explicit tag → same-group pronoun tag → nearest → alternation → context
- Confidence scoring with configurable threshold (default 0.7)
- Full lineage preserved (AttributedLine → CuedLine → RawLine)
- LLM fallback gated by config

### 7. Stage 5: Dialogue Normalization
- **D1 Rule-based:** Hybrid classification (italic heuristic: word_count ≥ 3 OR ends with punctuation)
- **Two-pass quote merging:** Pass 1: group_id (scene-break-aware), Pass 2: adjacent explicit same-speaker lines in the same paragraph (raw.quoted guard)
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