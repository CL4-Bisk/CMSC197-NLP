# Evaluation Framework Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan
> task by task, tests first, with a final independent review.

**Goal:** Evaluate predicted VNScript JSON against a verified reference.
**Architecture:** Text-only group alignment feeds token-based component metrics;
a lightweight CLI validates JSON and writes an inspectable report.
**Tech Stack:** Python 3.10+, Pydantic, rapidfuzz, pytest; no new dependencies.
**Spec:** docs/superpowers/specs/2026-12-10-evaluation-design.md

## Global constraints

Work in the user's current checkout; branch and commit at finish. Preserve the
schema and existing converter/extractor behavior. Scores are in [0,1] or null.
Unknown emotion annotations are excluded. No model downloads for evaluation.

## Review focus

Repeated identical utterances; split lines with conflicting labels; ambiguous
character aliases; boundaries beside unmatched words; accidental input overwrite.
Add hand-derived tests for these cases to the owning task.

## Task 1: Alignment

- [x] Add tests/test_eval.py fixtures and alignment tests for exact and fuzzy
  matches, gaps, repeated text, normalization, splits, scenario constraints, empty
  input and resource budget. Run pytest tests/test_eval.py and observe failure.
- [x] Implement AlignmentConfig, FlatLine, AlignmentGroup, AlignmentResult,
  flatten_script, tokenize and align_scripts in src/eval/aligner.py.
- [x] Run targeted tests and record the result below.

## Task 2: Metrics

- [x] Add failing hand-calculated tests for token coverage, classification,
  identity mapping, speaker recovery, emotion masks, event/scene boundaries,
  integrity, empty reports and weighted aggregates.
- [x] Implement evaluate_scripts(predicted, reference, config=None, *,
  character_map=None, known_empty_emotions=(), weights=None) -> dict in
  src/eval/metrics.py, consuming Task 1's AlignmentResult.
- [x] Run targeted tests and record the result below.

## Task 3: CLI and documentation

- [x] Add failing subprocess/integration tests for --eval, options, errors,
  stdout/file reports, overwrite prevention, and evaluation without NLP imports.
- [x] Add src/eval/cli.py; dispatch --eval in main.py before converter imports.
  Preserve names used by current converter and extractor tests.
- [x] Replace README's proposed evaluation claims with implemented behavior and
  add docs/EVALUATION.md with definitions and limits.
- [x] Run full pytest, smoke-test actual local JSON and review the final diff.
- [x] Request an independent review, address important findings with regression
  tests, create feature/evaluation-framework from the unchanged base and commit.

## Progress and decisions

- Base: pipeline-2-fixes at 8a54bbeb6bb6397296e5f764c4c6d8525760cdc3; clean.
- User's instruction to start here is authorization to proceed with the proposed
  fuzzy-text implementation and to work in place, without further design prompts.
- Single final commit follows the user's requested timing.
- Task 1: 14 tests failed for missing alignment API, then 14 passed.
- Task 2: 12 new metric tests failed for missing evaluation API, then 26 passed.
- Task 3: CLI tests failed before implementation, then 40 passed.
- Independent read-only review found config-builder lazy-import regressions,
  fully missing lines hidden by fuzzy grouping, ambiguous duplicate-ID identity
  handling, and null/duplicate-key character-map acceptance. Each was reproduced
  with a failing regression test and fixed. Duplicate known-empty IDs are rejected.
- Additional Windows legacy-console Unicode regression was reproduced and fixed.
- Final suite: .venv/Scripts/python.exe -m pytest -q --tb=short -> 214 passed,
  1 skipped, 11 slow tests deselected, 4 existing warnings. Includes 48 evaluation
  tests. Compileall and git diff --check also passed. Ruff is not installed.
- Local wiring smoke: Honey JSON self-comparison, 212/212 lines and 3980/3980
  normalized word tokens preserved, no integrity issues. This is not an accuracy
  benchmark. Report is ignored at data/output/evaluation/honey-self-check.json.
- Final review: semantic alignment, raw annotation, corpus accuracy, and model
  quality remain out of scope, as specified; evaluation requires verified JSON.
- Final: minor (deferred): exact-equality token fast path for very long repetitive
  lines; current SequenceMatcher can take quadratic time, already documented.
