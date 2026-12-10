#!/usr/bin/env python3
"""Convert web novels or extract Ren'Py scripts as structured VNScript JSON.

Usage:
    python main.py path/to/novel.txt          # Process single file
    python main.py path/to/novel_folder/      # Process folder (one file per chapter)
    python main.py path/to/novel.txt -o out.json  # Specify output
    python main.py --config configs/pipeline1.yaml path/to/novel.txt
    python main.py --pipeline 2 path/to/script.rpy
    python main.py --pipeline 2 path/to/script_folder/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from src.eval.cli import add_evaluation_arguments, compare_from_args, evaluate_from_args
from src.extractor.renpy_parser import extract_vnscript

if TYPE_CHECKING:
    from src.converter.preprocess import PreprocessConfig
    from src.converter.classifier import ClassifierConfig
    from src.converter.characters import CharacterConfig
    from src.converter.emotions import EmotionConfig
    from src.converter.segmenter import SegmenterConfig
from src.schema import (
    VNScript,
    ScriptMeta,
    SourceType,
    PipelineType,
    LineType,
    ScriptLine,
    SourceRef,
    PlotEvent,
    Scenario,
    TimeOfDay,
    DEFAULT_DIALOGUE_BOX_LIMIT,
)


def load_config(config_path: str | Path) -> dict:
    """Load YAML configuration."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_preprocess_config(cfg: dict) -> PreprocessConfig:
    from src.converter.preprocess import PreprocessConfig

    pcfg = cfg.get("preprocess", {})
    return PreprocessConfig(
        single_newline_paragraphs=pcfg.get("single_newline_paragraphs", False),
        drop_noise=pcfg.get("drop_noise", True),
        extra_noise_patterns=tuple(pcfg.get("extra_noise_patterns", [])),
    )


def build_classifier_config(cfg: dict) -> ClassifierConfig:
    from src.converter.classifier import ClassifierConfig, ClassifierModel

    ccfg = cfg.get("classifier", {})
    model_str = ccfg.get("model", "rules")
    model = ClassifierModel.RULES if model_str == "rules" else ClassifierModel.BART_ZEROSHOT
    return ClassifierConfig(
        model=model,
        confidence_threshold=ccfg.get("confidence_threshold", 0.7),
        device=ccfg.get("device", "auto"),
        batch_size=ccfg.get("batch_size", 16),
    )


def build_character_config(cfg: dict) -> CharacterConfig:
    from src.converter.characters import CharacterConfig

    chcfg = cfg.get("characters", {})
    return CharacterConfig(
        ner_model=chcfg.get("ner_model", "spacy_sm"),
        coref_model=chcfg.get("coref_model", "fastcoref"),
        fuzzy_threshold=chcfg.get("fuzzy_threshold", 85),
        title_prefixes=tuple(chcfg.get("title_prefixes", [])),
        attribution_window=chcfg.get("attribution_window", 3),
        use_alternation=chcfg.get("use_alternation", True),
    )


def build_emotion_config(cfg: dict) -> EmotionConfig:
    from src.converter.emotions import EmotionConfig

    ecfg = cfg.get("emotions", {})
    model_str = ecfg.get("model", "nrc")
    return EmotionConfig(
        model=model_str,
        return_spans=ecfg.get("return_spans", True),
        min_words_for_emotion=ecfg.get("min_words_for_emotion", 1),
        dominant_top_k=ecfg.get("dominant_top_k", 1),
        device=ecfg.get("device", "auto"),
        batch_size=ecfg.get("batch_size", 16),
    )


def build_segmenter_config(cfg: dict) -> SegmenterConfig:
    from src.converter.segmenter import SegmenterConfig

    scfg = cfg.get("segmenter", {})
    return SegmenterConfig(
        method=scfg.get("method", "embedding"),
        window_size=scfg.get("window_size", 10),
        threshold=scfg.get("threshold", 0.5),
        use_weak_labels=scfg.get("use_weak_labels", True),
        min_segment_length=scfg.get("min_segment_length", 3),
        time_detection=scfg.get("time_detection", "rules"),
        pov_tracking=scfg.get("pov_tracking", True),
        min_pov_run_lines=scfg.get("min_pov_run_lines", 5),
        min_pov_run_ratio=scfg.get("min_pov_run_ratio", 0.2),
    )


def convert_to_vnscript_from_events(
    events: list[PlotEvent],
    characters,
    source_path: str,
) -> VNScript:
    """Convert segmented PlotEvents to VNScript."""
    from src.converter.characters import to_character_entries

    char_entries = to_character_entries(characters)

    # Build metadata
    meta = ScriptMeta(
        title=Path(source_path).stem,
        source_type=SourceType.WEB_NOVEL,
        pipeline=PipelineType.PIPELINE_1,
        models={
            "preprocess": "trafilatura+regex",
            "classifier": "rules",
            "characters": "spacy_sm+rapidfuzz",
            "emotions": "nrc",
            "segmenter": "embedding",
        },
    )

    return VNScript(meta=meta, characters=char_entries, events=events)


def write_vnscript(script: VNScript, output: str | None) -> None:
    is_pipeline2 = script.meta.pipeline == PipelineType.PIPELINE_2
    output_data = script.model_dump(mode="json", exclude_none=is_pipeline2)
    if is_pipeline2:
        for character in output_data["characters"]:
            character.pop("image_tag", None)
        for event in output_data["events"]:
            for scenario in event["scenarios"]:
                for line in scenario["lines"]:
                    if not line["emotions"]:
                        line.pop("emotions")
                    line.pop("dialogue_box_count", None)
                    line.pop("exceeds_dialogue_box", None)

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as file:
            json.dump(output_data, file, ensure_ascii=False, indent=2)
        print(f"Written to {out_path}")
    else:
        json.dump(output_data, sys.stdout, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Web Novel converter and Ren'Py extractor")
    parser.add_argument(
        "source",
        nargs="?",
        help="Path to novel or Ren'Py source; use --is-text for raw Pipeline 1 text",
    )
    parser.add_argument(
        "--pipeline",
        choices=("1", "2"),
        default=None,
        help="Pipeline to run: 1 converts a web novel; 2 extracts a Ren'Py script",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON file, or output directory for a Pipeline 2 folder",
    )
    parser.add_argument("--config", default="configs/pipeline1.yaml", help="Config YAML path")
    parser.add_argument("--is-text", action="store_true", help="Treat source as raw text, not file path")
    add_evaluation_arguments(parser)
    args = parser.parse_args()

    if args.compare_outputs:
        if args.eval or args.source is not None or args.pipeline is not None or args.is_text or args.config != "configs/pipeline1.yaml":
            parser.error("--compare-outputs cannot be combined with --eval or conversion options")
        try:
            return compare_from_args(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.reference_verified:
        parser.error("--reference-verified requires --compare-outputs PIPELINE1_STAGE8 PIPELINE2")

    if args.eval:
        if args.source is not None or args.pipeline is not None or args.is_text or args.config != "configs/pipeline1.yaml":
            parser.error("--eval cannot be combined with a source, --pipeline, --is-text or --config")
        try:
            evaluate_from_args(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    if any(getattr(args, option) is not None for option in (
            "weights", "min_similarity", "max_group", "max_cells", "character_map", "known_empty_emotions")):
        parser.error("evaluation options require --eval PREDICTED REFERENCE or --compare-outputs PIPELINE1_STAGE8 PIPELINE2")
    if args.source is None:
        parser.error("source is required unless --eval or --compare-outputs is used")

    if args.pipeline == "2":
        if args.is_text:
            parser.error("--is-text is only supported by Pipeline 1")
        source_path = Path(args.source)
        if source_path.is_dir():
            source_dir = source_path.resolve()
            renpy_files = sorted(
                (
                    path
                    for path in source_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() == ".rpy"
                ),
                key=lambda path: path.relative_to(source_dir).as_posix().lower(),
            )
            if not renpy_files:
                parser.error(f"No .rpy files found in {source_dir}")

            if args.output:
                output_dir = Path(args.output)
                if output_dir.suffix.lower() == ".json":
                    parser.error(
                        "--output must be a directory when the Pipeline 2 "
                        "source is a folder"
                    )
            else:
                output_dir = (
                    Path(__file__).resolve().parent
                    / "data"
                    / "output"
                    / "pipeline2_vn"
                    / source_dir.name
                )

            print(f"Extracting Ren'Py scripts from: {source_dir}", file=sys.stderr)
            for renpy_file in renpy_files:
                relative_source = renpy_file.relative_to(source_dir)
                relative_output = relative_source.with_suffix(".json")
                output_path = output_dir / relative_output

                print(f"Extracting: {relative_source}", file=sys.stderr)
                script = extract_vnscript(renpy_file)
                print(
                    f"Found {len(script.characters)} characters and "
                    f"{len(script.events)} labels/events.",
                    file=sys.stderr,
                )
                write_vnscript(script, str(output_path))
            return

        print(f"Extracting Ren'Py script: {args.source}", file=sys.stderr)
        script = extract_vnscript(args.source)
        print(
            f"Found {len(script.characters)} characters and {len(script.events)} labels/events.",
            file=sys.stderr,
        )
        write_vnscript(script, args.output)
        return

    # Converter dependencies are loaded only for Pipeline 1, never for evaluation.
    from src.converter.preprocess import preprocess
    from src.converter.classifier import classify_lines
    from src.converter.characters import extract_characters, to_character_entries
    from src.converter.emotions import tag_emotions
    from src.converter.segmenter import segment_events
    from src.converter.utils import validate_dialogue_box_limits

    # Load config
    config = load_config(args.config)
    preprocess_cfg = build_preprocess_config(config)
    classifier_cfg = build_classifier_config(config)
    character_cfg = build_character_config(config)

    print(f"Loading: {args.source}")
    chapters, lines = preprocess(args.source, preprocess_cfg, is_text=args.is_text)

    print(f"Classifying {len(lines)} lines...")
    line_types = classify_lines(lines, classifier_cfg)

    print("Extracting characters...")
    characters, enriched = extract_characters(chapters, lines, line_types, character_cfg)

    print(f"Found {len(characters)} characters:")
    for c in characters:
        print(f"  {c.id}: {c.name} (aliases: {len(c.aliases)})")

    print("Tagging emotions...")
    emotion_cfg = build_emotion_config(config)
    emotions = tag_emotions(lines, line_types, emotion_cfg)
    # Attach emotions to enriched lines
    for e, emos in zip(enriched, emotions):
        e.emotions = emos

    print("Segmenting events...")
    segmenter_cfg = build_segmenter_config(config)
    events = segment_events(enriched, to_character_entries(characters), segmenter_cfg)

    print(f"Found {len(events)} plot events:")
    for evt in events:
        print(f"  {evt.id} (ch{evt.chapter}): {len(evt.scenarios)} scenarios")

    print("Building VNScript...")
    script = convert_to_vnscript_from_events(events, characters, args.source)

    # Dialogue box validation
    all_lines = []
    for evt in script.events:
        for scn in evt.scenarios:
            all_lines.extend(scn.lines)

    violations = validate_dialogue_box_limits(all_lines, DEFAULT_DIALOGUE_BOX_LIMIT)
    if violations:
        print(f"\n⚠ Dialogue box limit violations ({len(violations)}):")
        for line, msg in violations[:10]:
            print(f"  {msg}")
        if len(violations) > 10:
            print(f"  ... and {len(violations) - 10} more")

    # Optional: split long lines (uncomment to enable)
    # for evt in script.events:
    #     for scn in evt.scenarios:
    #         scn.lines = split_long_dialogue_lines(scn.lines, DEFAULT_DIALOGUE_BOX_LIMIT)

    write_vnscript(script, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
