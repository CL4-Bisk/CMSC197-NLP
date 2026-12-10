"""Token-weighted metrics over text alignment, with explicit unknown annotations.

Every score includes its denominator. Similarity selects correspondences; only
equal normalized word tokens count as preserved content. See docs/EVALUATION.md.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from difflib import SequenceMatcher
import math
from pathlib import Path

import yaml

from src.eval.aligner import AlignmentConfig, align_scripts, tokenize
from src.schema import LineType, VNScript


DEFAULT_WEIGHTS = {"events": .3, "speakers": .3, "lines": .2, "emotions": .2}


def _divide(numerator, denominator):
    return numerator / denominator if denominator else None


def _prf(correct, predicted, reference):
    return {"precision": _divide(correct, predicted), "recall": _divide(correct, reference),
            "f1": _divide(2 * correct, predicted + reference)}


def _average(values):
    defined = [v for v in values if v is not None]
    return sum(defined) / len(defined) if defined else None


def _validate_weights(weights):
    values = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if (not values or set(values) - set(DEFAULT_WEIGHTS)
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                   for v in values.values())
            or not math.isfinite(sum(values.values())) or sum(values.values()) <= 0):
        raise ValueError("weights must use events/speakers/lines/emotions and finite nonnegative "
                         "values with a positive sum")
    return values


def _character_mapping(predicted, reference, supplied):
    def names(script):
        # Preserve every declaration as an ambiguity blocker, including duplicate IDs.
        return [(c.id, {" ".join(tokenize(n)) for n in [c.name, *c.aliases] if tokenize(n)})
                for c in script.characters]

    pred_records, ref_records = names(predicted), names(reference)
    pred_counts = Counter(identifier for identifier, _ in pred_records)
    ref_counts = Counter(identifier for identifier, _ in ref_records)
    pred = {identifier for identifier, count in pred_counts.items() if count == 1}
    ref = {identifier for identifier, count in ref_counts.items() if count == 1}
    mapping = dict(supplied or {})
    if (set(mapping) - set(pred) or set(mapping.values()) - set(ref)
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError("character map must map existing unique predicted IDs to existing "
                         "unique reference IDs, one-to-one")
    candidates = [(p, [r for r, r_names in ref_records
                       if r not in mapping.values() and p_names & r_names])
                  for p, p_names in pred_records if p not in mapping]
    reverse = Counter(r for _, choices in candidates for r in set(choices))
    for p, choices in candidates:
        if p in pred and len(choices) == 1 and choices[0] in ref and reverse[choices[0]] == 1:
            mapping[p] = choices[0]
    ambiguous = defaultdict(set)
    for p, choices in candidates:
        if choices and p not in mapping:
            ambiguous[p].update(choices)
    return {
        "mapping": mapping,
        "unresolved_predicted": sorted(set(pred_counts) - set(mapping)),
        "ambiguous_candidates": {p: sorted(rs) for p, rs in ambiguous.items()},
        "duplicate_predicted_ids": sorted(p for p, count in pred_counts.items() if count > 1),
        "duplicate_reference_ids": sorted(r for r, count in ref_counts.items() if count > 1),
        "predicted_characters": len(predicted.characters),
        "reference_characters": len(reference.characters),
        **_prf(len(mapping), len(predicted.characters), len(reference.characters)),
    }


def _integrity(script):
    issues = []
    entries = [("character", c.id) for c in script.characters]
    known = {c.id for c in script.characters}
    canonical = set(yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs" / "emotions.yaml").read_text(encoding="utf-8")
    )["canonical_emotions"])
    for event in script.events:
        entries.append(("event", event.id))
        for character in event.characters:
            if character not in known:
                issues.append({"kind": "unknown_event_character", "id": event.id, "character": character})
        for scenario in event.scenarios:
            entries.append(("scenario", scenario.id))
            for line in scenario.lines:
                entries.append(("line", line.id))
                if line.speaker is not None and line.speaker not in known:
                    issues.append({"kind": "unknown_speaker", "id": line.id, "speaker": line.speaker})
                source = line.source_ref
                if source:
                    start, end = source.char_start, source.char_end
                    if ((start is not None and start < 0) or (end is not None and end < 0)
                            or (start is not None and end is not None and end < start)):
                        issues.append({"kind": "invalid_source_offsets", "id": line.id})
                    if any(v is not None and v < 1 for v in (source.line, source.chapter, source.paragraph)):
                        issues.append({"kind": "invalid_source_location", "id": line.id})
                for emotion in line.emotions:
                    if emotion.label not in canonical:
                        issues.append({"kind": "unknown_emotion", "id": line.id, "label": emotion.label})
                    trigger = emotion.trigger
                    if trigger and (not 0 <= trigger.start < trigger.end <= len(line.text)
                                    or line.text[trigger.start:trigger.end] != trigger.text):
                        issues.append({"kind": "invalid_trigger", "id": line.id})
    for (kind, identifier), count in Counter(entries).items():
        if count > 1:
            issues.append({"kind": "duplicate_id", "entity": kind, "id": identifier, "count": count})
    return issues


def _token_stream(lines):
    """Return word values and the owning flat-line index for every word."""
    return [(token, line.index) for line in lines for token in line.tokens]


def _token_correspondence(alignment):
    """Monotonic equal-word pairs within accepted groups; no fuzzy credit."""
    pairs = {}
    p_offset = r_offset = 0
    for group in alignment.groups:
        pred = [t for i in group.predicted for t in alignment.predicted[i].tokens]
        ref = [t for i in group.reference for t in alignment.reference[i].tokens]
        if group.predicted and group.reference:
            for block in SequenceMatcher(None, pred, ref, autojunk=False).get_matching_blocks():
                for k in range(block.size):
                    pairs[p_offset + block.a + k] = r_offset + block.b + k
        p_offset += len(pred)
        r_offset += len(ref)
    return pairs


def _boundary_score(pred_lines, ref_lines, pred_tokens, ref_tokens, correspondence, kind):
    def positions(lines, tokens):
        def key(line):
            return (line.event_index if kind == "events"
                    else (line.event_index, line.scenario_index))
        return [i for i in range(1, len(tokens))
                if key(lines[tokens[i - 1][1]]) != key(lines[tokens[i][1]])]

    predicted = positions(pred_lines, pred_tokens)
    reference = positions(ref_lines, ref_tokens)
    unused = set(reference)
    matches = []
    for pos in predicted:
        right = correspondence.get(pos)
        if right in unused and correspondence.get(pos - 1) == right - 1:
            unused.remove(right)
            matches.append({"predicted_token": pos, "reference_token": right})
    return {"predicted_boundaries": len(predicted), "reference_boundaries": len(reference),
            "matched_boundaries": len(matches), "matches": matches,
            **_prf(len(matches), len(predicted), len(reference))}


def _per_label_scores(labels, true_positive, predicted, reference):
    return {label: {
        "true_positives": true_positive[label],
        "false_positives": predicted[label] - true_positive[label],
        "false_negatives": reference[label] - true_positive[label],
        "support": reference[label],
        **_prf(true_positive[label], predicted[label], reference[label]),
    } for label in sorted(labels)}


def evaluate_scripts(predicted: VNScript, reference: VNScript,
                     config: AlignmentConfig | None = None, *, character_map=None,
                     known_empty_emotions=(), weights=None) -> dict:
    """Evaluate two validated scripts; do not assume the reference is correct."""
    weights = _validate_weights(weights)
    characters = _character_mapping(predicted, reference, character_map)
    alignment = align_scripts(predicted, reference, config)
    pred, ref = alignment.predicted, alignment.reference
    known_empty_ids = list(known_empty_emotions)
    if (any(not isinstance(identifier, str) for identifier in known_empty_ids)
            or len(set(known_empty_ids)) != len(known_empty_ids)):
        raise ValueError("known-empty emotion annotations must contain unique string line IDs")
    known_empty = set(known_empty_ids)
    ref_ids = Counter(line.line.id for line in ref)
    if any(ref_ids[identifier] != 1 for identifier in known_empty):
        raise ValueError("known-empty emotion IDs must identify unique reference lines")
    if any(line.line.emotions and line.line.id in known_empty for line in ref):
        raise ValueError("known-empty emotion IDs cannot refer to nonempty emotion annotations")

    ptokens, rtokens = _token_stream(pred), _token_stream(ref)
    correspondence = _token_correspondence(alignment)
    inverse = {r: p for p, r in correspondence.items()}
    confusion = defaultdict(Counter)
    type_pred, type_ref, type_tp = Counter(), Counter(), Counter()
    emotion_pred, emotion_ref, emotion_tp = Counter(), Counter(), Counter()
    errors = Counter()
    reference_character_counts = Counter(c.id for c in reference.characters)
    reference_characters = {identifier for identifier, count in reference_character_counts.items() if count == 1}
    reference_speaker_tokens = matched_speaker_tokens = correct_speaker_tokens = 0
    evaluated_emotion_tokens = 0

    for r, (_, ri) in enumerate(rtokens):
        reference_line = ref[ri].line
        p = inverse.get(r)
        pi = ptokens[p][1] if p is not None else None
        predicted_line = pred[pi].line if pi is not None else None
        expected_type = reference_line.type.value
        actual_type = predicted_line.type.value if predicted_line else "__missing__"
        confusion[expected_type][actual_type] += 1
        type_ref[expected_type] += 1
        if predicted_line:
            type_pred[actual_type] += 1
            type_tp[expected_type] += expected_type == actual_type
            if expected_type != actual_type:
                errors["line_type", pi, ri] += 1
        else:
            errors["missing_content", None, ri] += 1

        if (reference_line.type in (LineType.DIALOGUE, LineType.MONOLOGUE)
                and reference_line.speaker is not None
                and reference_line.speaker in reference_characters):
            reference_speaker_tokens += 1
            if predicted_line:
                matched_speaker_tokens += 1
                correct = (predicted_line.type in (LineType.DIALOGUE, LineType.MONOLOGUE)
                           and predicted_line.speaker in characters["mapping"]
                           and characters["mapping"][predicted_line.speaker] == reference_line.speaker)
                correct_speaker_tokens += bool(correct)
                if not correct:
                    errors["speaker", pi, ri] += 1

        if reference_line.emotions or reference_line.id in known_empty:
            evaluated_emotion_tokens += 1
            expected_emotions = {e.label for e in reference_line.emotions}
            actual_emotions = {e.label for e in predicted_line.emotions} if predicted_line else set()
            emotion_ref.update(expected_emotions)
            emotion_pred.update(actual_emotions)
            emotion_tp.update(expected_emotions & actual_emotions)
            if expected_emotions != actual_emotions:
                errors["emotion", pi, ri] += 1

    for p, (_, pi) in enumerate(ptokens):
        if p not in correspondence:
            label = pred[pi].line.type.value
            type_pred[label] += 1
            confusion["__extra__"][label] += 1
            errors["extra_content", pi, None] += 1

    type_scores = _per_label_scores(set(type_pred) | set(type_ref), type_tp, type_pred, type_ref)
    emotion_scores = _per_label_scores(set(emotion_pred) | set(emotion_ref),
                                       emotion_tp, emotion_pred, emotion_ref)
    boundaries = {kind: _boundary_score(pred, ref, ptokens, rtokens, correspondence, kind)
                  for kind in ("events", "scenarios")}
    line_types = {"macro_f1": _average(v["f1"] for v in type_scores.values()),
                  "per_label": type_scores, "confusion": {k: dict(v) for k, v in confusion.items()}}
    speakers = {
        "reference_tokens": reference_speaker_tokens, "matched_tokens": matched_speaker_tokens,
        "correct_tokens": correct_speaker_tokens,
        "matched_accuracy": _divide(correct_speaker_tokens, matched_speaker_tokens),
        "reference_recovery": _divide(correct_speaker_tokens, reference_speaker_tokens),
    }
    emotions = {
        "macro_f1": _average(v["f1"] for v in emotion_scores.values()), "per_label": emotion_scores,
        "evaluated_tokens": evaluated_emotion_tokens,
        "annotated_reference_lines": sum(bool(line.line.emotions) or line.line.id in known_empty for line in ref),
        "unknown_reference_lines": sum(not line.line.emotions and line.line.id not in known_empty for line in ref),
    }
    components = {
        "events": _average(v["f1"] for v in boundaries.values()),
        "speakers": speakers["reference_recovery"], "lines": line_types["macro_f1"],
        "emotions": emotions["macro_f1"],
    }
    included = {k: w for k, w in weights.items() if w > 0 and components[k] is not None}
    effective = {k: w / sum(included.values()) for k, w in included.items()}

    def describe(line):
        return {"index": line.index, "id": line.line.id, "text": line.line.text,
                "type": line.line.type.value, "speaker": line.line.speaker,
                "emotions": [e.label for e in line.line.emotions],
                "event_index": line.event_index, "scenario_index": line.scenario_index,
                "source_ref": (line.line.source_ref.model_dump(exclude_none=True)
                               if line.line.source_ref else None)}

    return {
        "report_version": "1.0", "config": asdict(alignment.config),
        "predicted_title": predicted.meta.title, "reference_title": reference.meta.title,
        "counts": {"predicted_lines": len(pred), "reference_lines": len(ref),
                   "matched_groups": sum(g.similarity is not None for g in alignment.groups),
                   "extra_lines": len(pred) - len({ptokens[p][1] for p in correspondence}),
                   "missing_lines": len(ref) - len({rtokens[r][1] for r in inverse}),
                   "gap_predicted_lines": sum(len(g.predicted) for g in alignment.groups if not g.reference),
                   "gap_reference_lines": sum(len(g.reference) for g in alignment.groups if not g.predicted)},
        "coverage": {"matched_tokens": len(correspondence), "predicted_tokens": len(ptokens),
                     "reference_tokens": len(rtokens), **_prf(len(correspondence), len(ptokens), len(rtokens))},
        "characters": characters, "line_types": line_types, "speakers": speakers,
        "emotions": emotions, "boundaries": boundaries,
        "integrity": {"predicted": _integrity(predicted), "reference": _integrity(reference)},
        "aggregate": {"score": (sum(components[k] * w for k, w in effective.items()) if effective else None),
                      "requested_weights": weights, "effective_weights": effective, "components": components},
        "alignment": [{"similarity": g.similarity,
                       "predicted": [describe(pred[i]) for i in g.predicted],
                       "reference": [describe(ref[i]) for i in g.reference]} for g in alignment.groups],
        "errors": [{"kind": kind, "predicted_index": pi, "reference_index": ri, "tokens": count}
                   for (kind, pi, ri), count in errors.items()],
        "notes": ["Reference annotations must be independently verified.",
                  "Scores are token-weighted; normalization ignores case and punctuation.",
                  "Empty reference emotion labels are unknown unless explicitly marked known-empty.",
                  "Aggregate excludes undefined components; compare coverage and effective weights too.",
                  "Emotion confidence and trigger-span accuracy are not scored."],
    }
