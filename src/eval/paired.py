"""Evaluate final P1/P2 story JSONs against one common format and each other.

P1 stage 8 is the planned export endpoint. The inputs are story instances, not
JSON Schema definition files. Matching format alone never establishes accuracy.
"""

from __future__ import annotations

import json
import math

from pydantic import BaseModel, TypeAdapter, ValidationError

from src.eval.aligner import AlignmentConfig
from src.eval.metrics import _integrity, evaluate_scripts
from src.schema import PlotEvent, Scenario, VNScript


PAIRED_WEIGHTS = {"coverage": .25, "characters": .10, "speakers": .20,
                  "lines": .20, "events": .15, "emotions": .10}


def _pointer(parts):
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in parts) if parts else ""


def _problem(path, code, message, phase="schema"):
    return {"path": _pointer(path), "code": code, "message": message, "phase": phase}


def _validation_errors(exc, prefix=()):
    return [_problem(prefix + tuple(e["loc"]), e["type"], e["msg"])
            for e in exc.errors(include_input=False, include_url=False)]


def _serialized_fields(raw, model, path, issues):
    """Reject silent extra/default collections; check optional computed exports."""
    fields, computed = type(model).model_fields, type(model).model_computed_fields
    for key in raw:
        if key not in fields and key not in computed:
            issues.append(_problem(path + (key,), "extra_field", "Field is outside the shared VNScript contract"))
    required = ("characters", "events") if isinstance(model, VNScript) else (
        ("scenarios",) if isinstance(model, PlotEvent) else (("lines",) if isinstance(model, Scenario) else ()))
    for key in required:
        if key not in raw:
            issues.append(_problem(path + (key,), "missing", "Final output must explicitly contain this collection"))
    for key in fields:
        if key not in raw:
            continue
        parsed = getattr(model, key)
        if isinstance(parsed, BaseModel):
            _serialized_fields(raw[key], parsed, path + (key,), issues)
        elif isinstance(parsed, list):
            for index, item in enumerate(parsed):
                if isinstance(item, BaseModel):
                    _serialized_fields(raw[key][index], item, path + (key, index), issues)
    for key, field in computed.items():
        if key not in raw:
            continue
        try:
            stored = TypeAdapter(field.return_type).validate_json(json.dumps(raw[key], allow_nan=False), strict=True)
        except ValidationError as exc:
            issues.extend(_validation_errors(exc, path + (key,)))
            continue
        actual = getattr(model, key)
        if isinstance(stored, BaseModel):
            _serialized_fields(raw[key], stored, path + (key,), issues)
            stored, actual = stored.model_dump(mode="json"), actual.model_dump(mode="json")
        if stored != actual:
            issues.append(_problem(path + (key,), "computed_value_mismatch",
                                   "Stored computed value does not match the actual content", "integrity"))


def _check_output(data, pipeline):
    issues = []
    report = {"schema_valid": False, "integrity_valid": None, "valid": False, "issues": issues}
    try:
        # JSON-mode strict validation permits JSON strings for enums/timestamps,
        # while rejecting coercions such as numeric strings and bool-as-int.
        model = VNScript.model_validate_json(json.dumps(data, allow_nan=False), strict=True)
    except ValidationError as exc:
        issues.extend(_validation_errors(exc))
        return None, report
    except (ValueError, TypeError) as exc:
        issues.append(_problem((), "invalid_json_value", str(exc)))
        return None, report
    _serialized_fields(data, model, (), issues)
    if model.meta.schema_version != "1.0.0":
        issues.append(_problem(("meta", "schema_version"), "unsupported_version", "Expected shared schema version 1.0.0"))
    source_type = "web_novel" if pipeline == "converter" else "visual_novel"
    if model.meta.pipeline.value != pipeline:
        issues.append(_problem(("meta", "pipeline"), "pipeline_role", f"Expected {pipeline!r} for this input"))
    if model.meta.source_type.value != source_type:
        issues.append(_problem(("meta", "source_type"), "source_type", f"Expected {source_type!r} for this input"))
    report["schema_valid"] = not any(i["phase"] == "schema" for i in issues)
    if report["schema_valid"]:
        issues.extend({"phase": "integrity", "code": issue["kind"], **issue} for issue in _integrity(model))
        report["integrity_valid"] = not any(i["phase"] == "integrity" for i in issues)
    report["valid"] = report["schema_valid"] and report["integrity_valid"] is True
    return model, report


def _weights(values):
    values = dict(PAIRED_WEIGHTS if values is None else values)
    if (not values or set(values) - set(PAIRED_WEIGHTS)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values.values())
            or not math.isfinite(sum(values.values())) or sum(values.values()) <= 0):
        raise ValueError("weights must use coverage/characters/speakers/lines/events/emotions "
                         "with finite nonnegative values and a positive sum")
    return values


def compare_pipeline_outputs(pipeline1: object, pipeline2: object,
                             config: AlignmentConfig | None = None, *, weights=None,
                             character_map=None, known_empty_emotions=(), reference_verified=False) -> dict:
    requested = _weights(weights)
    first, first_check = _check_output(pipeline1, "converter")
    second, second_check = _check_output(pipeline2, "extractor")
    same_format = first_check["schema_valid"] and second_check["schema_valid"]
    conformant = first_check["valid"] and second_check["valid"]
    report = {
        "report_version": "1.0", "mode": "paired_pipeline_outputs",
        "schema": {"contract": "src.schema.VNScript", "version": "1.0.0",
                   "pipeline1": first_check, "pipeline2": second_check,
                   "same_format": same_format, "joint_conformance_score": int(conformant)},
        "scores": {"interpretation": ("accuracy_against_verified_reference" if reference_verified else "agreement"),
                   "reference_verified": bool(reference_verified), "requested_weights": requested,
                   "effective_weights": {}, "components": {}, "overall": None, "percent": None},
        "content": None,
        "notes": [
            "Pipeline 1 input is assumed to be its planned stage-8 final VNScript export; the stage is not inferred from metadata.",
            "Pipeline 2 is the comparison reference for the same story passage.",
            "Conformance is a binary format/integrity gate, not a content-accuracy percentage.",
            "Unverified Pipeline 2 output supports agreement, not independently established accuracy.",
            "Default weights are adjustable starting choices, not empirically calibrated values.",
            "Undefined components are excluded and weights renormalized; compare supports and effective weights too.",
        ],
    }
    if not conformant:
        report["status"] = "invalid_outputs"
        return report
    content = evaluate_scripts(first, second, config, character_map=character_map,
                               known_empty_emotions=known_empty_emotions)
    # Expose one joint score, rather than a competing legacy aggregate.
    content.pop("aggregate")
    boundary_scores = [v["f1"] for v in content["boundaries"].values() if v["f1"] is not None]
    components = {
        "coverage": content["coverage"]["f1"], "characters": content["characters"]["f1"],
        "speakers": content["speakers"]["reference_recovery"],
        "lines": content["line_types"]["macro_f1"],
        "events": sum(boundary_scores) / len(boundary_scores) if boundary_scores else None,
        "emotions": content["emotions"]["macro_f1"],
    }
    included = {name: weight for name, weight in requested.items() if weight > 0 and components[name] is not None}
    total = math.fsum(included.values())
    effective = {name: weight / total for name, weight in included.items()}
    overall = (math.fsum(components[name] * weight for name, weight in effective.items())
               if effective and content["coverage"]["reference_tokens"] > 0 else None)
    if overall is not None:
        overall = min(1.0, max(0.0, overall))
    report["scores"].update(components=components, effective_weights=effective, overall=overall,
                             percent=round(overall * 100, 4) if overall is not None else None)
    report["content"] = content
    report["status"] = ("scored" if overall is not None else
                        ("insufficient_reference_content" if content["coverage"]["reference_tokens"] == 0
                         else "unavailable_weighted_components"))
    return report
