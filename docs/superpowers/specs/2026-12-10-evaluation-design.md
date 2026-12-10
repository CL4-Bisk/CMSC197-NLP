# Evaluation framework

Build a deterministic, inspectable evaluator for two VNScript JSONs covering the
same story passage. Either pipeline's output can be the prediction. The reference
must be checked by a person; extraction output is not automatically ground truth.

## Approach

Use fuzzy text matching with sequence alignment, rather than embeddings. It uses
the existing rapidfuzz dependency, runs without model downloads, and exposes every
match. Semantic alignment for substantially rewritten adaptations is deferred.
The user authorized starting in the existing pipeline-2-fixes checkout and creating
a separate branch for the final commit; work in place and commit only at finish.

## Contracts

- align_scripts(predicted: VNScript, reference: VNScript, config: AlignmentConfig)
  returns flattened source-aware lines and monotonic matched/gap groups.
- Align normalized word tokens, ignoring case, punctuation, and recognized Ren'Py
  display tags. Never use speakers, line types, or emotions to choose matches.
- Needleman-Wunsch supports 1:1, 1:N and N:1 groups up to 3 lines, confined to
  each side's scenario. Minimum text similarity defaults to 0.75. Expose thresholds,
  grouping limit and a DP cell budget (1,000,000) and fail clearly over budget.
- evaluate_scripts returns a JSON-serializable report with config, counts,
  coverage, labels, characters, speakers, emotions, boundaries, integrity, alignment
  and errors. Undefined quantities are null, never NaN or an automatic perfect score.
- Coverage counts matching normalized word tokens within aligned groups, plus all
  unmatched words in denominators. Similarity is not an accuracy metric.
- Token-level line-type confusion counts include missing/extra words. Macro-F1 is
  over labels present on either side; explicitly document token weighting.
- Map character IDs through unique normalized names/aliases, one-to-one. Ambiguous
  mappings remain unresolved and are reported; allow an explicit ID mapping file.
- Speakers: report matched known-reference dialogue/monologue token accuracy and
  correctly attributed token recovery over all known-reference utterance tokens.
- Emotions: score only reference lines with nonempty labels; an explicit list of
  known-empty reference line IDs can opt empty annotations into evaluation. Report
  sample/token support and skip unknown lines. Token weighting handles split lines.
- Boundary evaluation uses aligned word positions; include unmatched boundaries
  as errors. Initial script positions are not boundaries. Provide event and scenario
  scores independently and document exact matching, without implicit tolerance.
- Integrity reports duplicate IDs, dangling references, invalid source/trigger
  offsets, and unknown emotion labels. Schema-invalid files fail with actionable CLI
  errors before scoring. Do not change the shared schema.
- Optional aggregate uses events=.3,speakers=.3,lines=.2,emotions=.2. Renormalize
  across defined components and expose included weights; coverage stays separate.
- CLI: python main.py --eval pred.json reference.json [-o report.json]
  [--weights events=.3,speakers=.3,lines=.2,emotions=.2]
  [--min-similarity .75] [--max-group 3] [--max-cells 1000000]
  [--character-map mapping.json] [--known-empty-emotions annotations.json].
  No converter/NLP imports in evaluation mode. Refuse to overwrite either input.

## Validation

Hand-checked tests: gaps, normalization, repeated text, splitting in both
directions, conflicting labels/IDs, missing speakers, ambiguous aliases, unknown
emotions, boundary displacement, integrity errors, empty inputs, budget guard,
malformed CLI input and CLI operation without NLP packages. Run the existing suite
and report pre-existing failures separately. Include documented usage and limits.
