# Evaluating VNScript output

The evaluator compares two JSON files following `src/schema.py`. Use the first
as the prediction and the second as a verified reference for the same passage.
This works for either pipeline. It does not automatically annotate raw HTML,
novel text or Ren'Py source, and extracted Pipeline 2 output is not automatically
ground truth. Check the reference against the raw source first.

## Run it

From the repository root (PowerShell):

```powershell
.\.venv\Scripts\python.exe main.py --eval predicted.json reference.json -o evaluation.json
```

Without `-o`, stdout contains only the JSON report, with Unicode escaped for
compatibility with legacy console encodings. With `-o`, the report is UTF-8
JSON and the confirmation goes to stderr. Parent directories are created.
The evaluator refuses to overwrite either script or an annotation/map input,
including existing hard links. Errors exit with code 2 and an explanatory message.
Schema validation happens before scoring; duplicate IDs and reference/offset
integrity checks are reported separately because the shared schema permits them.

```powershell
# Evaluate only selected aggregate components; all component metrics still appear
python main.py --eval predicted.json reference.json --weights lines=.5,speakers=.5

# Tune matching and memory/time budget for a specific corpus
python main.py --eval predicted.json reference.json --min-similarity .85 --max-group 3 --max-cells 2000000 -o report.json

# Override character identity matches and mark verified empty emotion annotations
python main.py --eval predicted.json reference.json --character-map mapping.json --known-empty-emotions known-empty.json -o report.json
```

The map is a JSON object of predicted-to-reference character IDs, for example
`{"pred_alice": "ref_alice"}`. IDs must exist uniquely and the mapping must be
one-to-one. Explicit `null` maps and duplicate JSON object keys are rejected.
Automatic matching fills other unambiguous identities. The emotion
file is a JSON list of unique reference line IDs, for example `["ln_003"]`.
Each listed line must have empty emotion labels; nonempty annotations contradict
that mask and are rejected. Omitted IDs with empty labels remain unknown.

## Alignment

1. Flatten events, scenarios and lines in source order, retaining original IDs,
   positional indices and source references. IDs are not used for text matching.
2. Normalize Unicode (NFKC), case and curly apostrophes. Tokenize Unicode words,
   keeping internal apostrophes. Other punctuation and whitespace are ignored.
   Recognized Ren'Py display tags such as `{i}`, `{/i}`, `{color=...}` and `{w}`
   are removed; interpolation names and unrecognized tag text remain visible.
   This measures normalized word preservation, not punctuation/formatting fidelity.
3. Compute global Needleman-Wunsch alignment using rapidfuzz's normalized character
   ratio over normalized word strings. Defaults: similarity threshold .75,
   maximum adjacent group 3. Groups are 1:1, 1:N or N:1, stay within each side's
   scenario, and do not absorb lines with no word tokens. Speakers, emotions and
   line types never affect alignment.
4. A gap costs -1 per line. A match of `a` predicted and `b` reference lines earns
   `(2 * similarity - 1) * (a + b) - .1 * (a + b - 2)`. Group penalties prefer
   ordinary matches when text and total reward otherwise agree. Ties use stable
   traversal order. Repeated utterances can remain ambiguous; inspect the report.
5. Within matched groups, `difflib.SequenceMatcher(autojunk=False)` finds monotonic
   equal-word blocks. Only these word pairs receive content and annotation credit;
   fuzzy similarity alone does not count as correct content. Repeated-word block
   matching is deterministic but does not guarantee the longest common subsequence.

Runtime is approximately O(P * R * G) similarity operations, plus the cost of
comparing grouped text, where P/R are line counts and G is the grouping limit.
The score matrix uses double arrays and compact byte backpointers. The default
budget is `(P + 1) * (R + 1) <= 1,000,000` cells. Larger jobs fail before matrix
allocation with a suggestion to evaluate smaller passages or increase the limit.
Very long individual lines also increase matching cost; passage-level evaluation
is recommended. There is no semantic/paraphrase matching or route reconstruction.

## Metrics and denominators

All scores are in [0,1]. Division with a zero denominator gives `null`. F1 is
`2 * correct / (predicted + reference)`; when one side has items and the other
does not, F1 is zero. Both sides empty means F1 is undefined, not perfect.

| Report field | Definition |
|---|---|
| `coverage` | Equal-word pairs divided by all predicted words (precision) and all reference words (recall), plus F1. Gaps and unmatched words inside fuzzy groups remain in the denominators. Coverage depends on the selected alignment threshold. |
| `characters` | Exact normalized name/alias overlap, one-to-one, with mapping precision/recall/F1, unresolved IDs and ambiguous candidates. No matching by ID or Ren'Py variable. |
| `line_types` | Token-weighted narration/dialogue/monologue confusion and per-class precision/recall/F1. Unmatched reference tokens become `__missing__`; unmatched predicted tokens become `__extra__`. Macro-F1 averages labels present on either side, excluding those two sentinel categories. |
| `speakers.matched_accuracy` | Correctly attributed equal-word pairs divided by matched reference utterance words with a uniquely declared, known reference speaker. The prediction must be dialogue or monologue with an ID mapped to the correct character. |
| `speakers.reference_recovery` | The same correct count divided by **all** known-speaker reference utterance words, including missing content. This is the speaker component used in the aggregate. |
| `emotions` | Multi-label per-emotion precision/recall/F1 on words whose reference line has labels or is explicitly marked known-empty. Each evaluated word inherits its owning line's emotion set. Missing annotated words produce false negatives. Unknown reference words and unmatched predicted words have no emotion ground truth and are excluded. |
| `boundaries.events` | Exact event boundary precision/recall/F1. A predicted boundary matches only when the equal-word pair immediately before it and the pair immediately after it are consecutive around a reference boundary. Missing/extra words beside a boundary prevent a match. |
| `boundaries.scenarios` | The same calculation for scenario changes, including transitions into another event. Initial script positions are not boundaries. Empty scenes/events cannot create word-position boundaries and are not scored. |
| `integrity` | Duplicate IDs within each entity kind, dangling speaker/event-character references, invalid source locations/offset ordering, unknown canonical emotion labels and invalid trigger offsets/text. These issues are listed independently and do not repair the scripts or adjust scores. |

Character matching uses mutual uniqueness across all candidate name/alias
overlaps. Ambiguous aliases deliberately remain unresolved. Correct them with the
explicit map. Duplicate character IDs cannot be mapped, and their declarations
still block competing automatic name matches. Narration does not enter
speaker accuracy. Unknown or duplicated reference speaker IDs are excluded; a missing prediction
for a known reference speaker is an error. These supports must accompany scores.

Macro emotion F1 averages labels occurring in predictions or references on
evaluated tokens. If all evaluated tokens are known-empty and the prediction is
also empty, no emotion label has support and macro-F1 remains `null`. This is not
a claim that the empty predictions are wrong. Emotion confidence and trigger-span
accuracy are not scored; spans are checked only for internal integrity.

Metrics are **word-weighted**, not an unweighted average over output lines. This
avoids rewarding or penalizing dialogue merely because it was split across boxes.
One long line has more influence than one short utterance. Reports retain both
line counts and token supports so the denominator stays visible.

## Aggregate and inspection

Default weights: `events=.3,speakers=.3,lines=.2,emotions=.2`.
The events component is the mean of defined event/scenario boundary F1s; speakers
uses reference recovery; lines uses line-type macro-F1; emotions uses emotion
macro-F1. Components that are undefined or have zero weight are excluded and
remaining weights are renormalized. Requested/effective weights and all components
are saved. If nothing remains, aggregate score is `null`.

This aggregate is a weighted component score, not a single F1. Coverage and
integrity are independent; a report may have a high component score while losing
content or retaining invalid IDs. Compare effective weights and supports before
comparing aggregates across stories.

`alignment` contains predicted/reference line groups with similarity, IDs, source
references and label values. `errors` counts tokens affected by missing/extra
content, line type, speaker and emotion discrepancies. Its indices refer to the
flattened lines in `alignment`. An individual token can have several error kinds.
Boundary match records use zero-based global normalized-word offsets.

`counts.missing_lines` and `counts.extra_lines` count lines without any preserved
word tokens, including fully lost lines absorbed into a fuzzy group. Lines with
no normalized words are also unmatchable. `gap_reference_lines` and
`gap_predicted_lines` separately count lines in explicit alignment gaps. A partly
preserved line is covered by the token errors and coverage denominators.

## Reference preparation and reporting

1. Pick matching story passages and freeze their raw sources and output configs.
2. Independently check reference text order, labels, identities, and boundaries
   against the raw files. Pipeline 2 does not infer a playable route or reliably
   distinguish monologue from dialogue; manually resolve these for your benchmark.
3. Mark uncertain emotions as unknown. Have two annotators independently label a
   subset and reconcile disagreements. A sprite expression is evidence about the
   adaptation's presentation; it is not automatically a text emotion gold label.
4. Save the corrected reference separately from generated outputs. Keep a held-out
   set separate from the passages used to tune thresholds or converter settings.
5. Run evaluation per passage/story. Report coverage, per-component results,
   supports, alignment settings and illustrative errors. Review low-similarity
   matches and gaps to distinguish conversion errors from adaptation changes.

Comparing a file with itself is useful as a wiring/integrity smoke test. It does
not establish extraction accuracy or replace a manually verified reference.
