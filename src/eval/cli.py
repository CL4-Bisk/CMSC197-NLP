"""Evaluation CLI helpers. Imports no converter or ML code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.eval.aligner import AlignmentConfig
from src.eval.metrics import evaluate_scripts
from src.schema import VNScript


def add_evaluation_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("evaluation (two JSON files covering the same passage)")
    group.add_argument("--eval", nargs=2, metavar=("PREDICTED", "REFERENCE"),
                       help="Evaluate against an independently verified VNScript JSON")
    group.add_argument("--weights", help="Component weights, e.g. lines=.5,speakers=.5")
    group.add_argument("--min-similarity", type=float, help="Minimum text similarity (default .75)")
    group.add_argument("--max-group", type=int, help="Maximum adjacent line group (default 3, limit 10)")
    group.add_argument("--max-cells", type=int, help="Alignment DP cell budget (default 1000000)")
    group.add_argument("--character-map", help="JSON object mapping predicted IDs to reference IDs")
    group.add_argument("--known-empty-emotions", help="JSON list of verified empty-emotion reference line IDs")


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc


def _read_script(path):
    try:
        return VNScript.model_validate(_read_json(path))
    except ValueError as exc:
        raise ValueError(f"Invalid VNScript {path}: {exc}") from exc


def _parse_weights(text):
    if text is None:
        return None
    weights = {}
    try:
        for item in text.split(","):
            name, value = item.split("=")
            name = name.strip()
            if name in weights:
                raise ValueError("duplicate component")
            weights[name] = float(value)
    except ValueError as exc:
        raise ValueError("Invalid weights; use unique component=value entries, e.g. lines=.5,speakers=.5") from exc
    return weights


def evaluate_from_args(args) -> None:
    config = AlignmentConfig(**{key: getattr(args, key) for key in
                                ("min_similarity", "max_group", "max_cells")
                                if getattr(args, key) is not None})
    predicted_path, reference_path = map(Path, args.eval)
    output = Path(args.output) if args.output else None
    auxiliary_paths = [Path(p) for p in (args.character_map, args.known_empty_emotions) if p]
    if output:
        for source in (predicted_path, reference_path, *auxiliary_paths):
            if output.resolve() == source.resolve() or (
                    output.exists() and source.exists() and output.samefile(source)):
                raise ValueError(f"Refusing to overwrite evaluation input: {source}")
    mapping = _read_json(args.character_map) if args.character_map else None
    if args.character_map and (not isinstance(mapping, dict)
                                or any(not isinstance(k, str) or not isinstance(v, str)
                                       for k, v in mapping.items())):
        raise ValueError("character map must be a JSON object of string IDs")
    known_empty = _read_json(args.known_empty_emotions) if args.known_empty_emotions else []
    if not isinstance(known_empty, list) or any(not isinstance(v, str) for v in known_empty):
        raise ValueError("known-empty emotion annotations must be a JSON list of line IDs")
    report = evaluate_scripts(_read_script(predicted_path), _read_script(reference_path), config,
                              character_map=mapping, known_empty_emotions=known_empty,
                              weights=_parse_weights(args.weights))
    report["inputs"] = {"predicted": str(predicted_path), "reference": str(reference_path)}
    report["annotations"] = {"explicit_character_map": mapping or {},
                             "known_empty_emotions": known_empty}
    # Escaped stdout JSON remains lossless on Windows legacy console encodings.
    serialized = json.dumps(report, ensure_ascii=output is None, indent=2, allow_nan=False) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
        print(f"Evaluation written to {output}", file=sys.stderr)
    else:
        sys.stdout.write(serialized)
