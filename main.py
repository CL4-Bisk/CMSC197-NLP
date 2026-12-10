#!/usr/bin/env python3
"""Pipeline 1 v2 (Converter): Web Novel → Structured VN Script.

Validated stages: 0 (preprocessing), 1 (character inventory), 2 (boundary detection),
3 (cue annotation), 4 (speaker attribution), 5 (dialogue normalization), 6 (emotions),
7 (scenario/event segmentation), 8 (VNScript export)

Usage:
    python main.py path/to/novel.txt --stage 0          # Single file
    python main.py path/to/novel_folder/ --stage 0      # Folder (one file per chapter)
    python main.py path/to/novel.txt --stage 0 -o out.json
    python main.py --config configs/pipeline1.yaml path/to/novel.txt --stage 0
    python main.py path/to/novel.txt --stage 1          # Stage 0 + 1
    python main.py path/to/novel.txt --stage 2          # Stage 0 + 1 + 2
    python main.py path/to/novel.txt --stage 3          # Stage 0 + 1 + 2 + 3
    python main.py path/to/novel.txt --stage 4          # Stage 0 + 1 + 2 + 3 + 4
    python main.py path/to/novel.txt --stage 5          # Stage 0 + 1 + 2 + 3 + 4 + 5
    python main.py path/to/novel.txt --stage 6          # Stage 0 + 1 + 2 + 3 + 4 + 5 + 6
    python main.py path/to/novel.txt --stage 7          # Stage 0 + 1 + 2 + 3 + 4 + 5 + 6 + 7
    python main.py path/to/novel.txt --stage 8          # Full pipeline → VNScript JSON
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.converter.config import load_config, PipelineConfig, merge_config
from src.converter.pipeline import run_pipeline

# Configure logging: logs to stderr, JSON output to stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)


def parse_set_args(set_args: list[str]) -> dict:
    """Parse --set key=value arguments into nested dict."""
    result = {}
    for arg in set_args:
        if "=" not in arg:
            raise ValueError(f"Invalid --set argument: {arg}. Use key=value format.")
        key, value = arg.split("=", 1)
        # Parse value: try int, float, bool, otherwise string
        if value.lower() == "true":
            value = True
        elif value.lower() == "false":
            value = False
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass  # keep as string
        # Build nested dict
        parts = key.split(".")
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return result


def main():
    parser = argparse.ArgumentParser(description="Pipeline 1 v2: Web Novel → VN Script")
    parser.add_argument("source", help="Path to novel file, folder of chapters, or raw text (with --is-text)")
    parser.add_argument("-o", "--output", help="Output JSON path (VNScript for stage 8, debug JSON for stages 0-7)")
    parser.add_argument("--config", default="configs/pipeline1.yaml", help="Config YAML path")
    parser.add_argument("--is-text", action="store_true", help="Treat source as raw text, not file path")
    parser.add_argument("--stage", type=int, default=8, choices=[0, 1, 2, 3, 4, 5, 6, 7, 8], help="Pipeline stage to run (0-8, default 8)")
    parser.add_argument("--set", action="append", default=[], help="Override config values (key=value, can repeat)")
    parser.add_argument("--generated-at", help="ISO timestamp for generated_at (for deterministic tests)")
    parser.add_argument("--report-output", help="Path to write run report JSON (stage 8 only)")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply --set overrides
    if args.set:
        overrides = parse_set_args(args.set)
        config = merge_config(config, overrides)

    # Parse generated_at if provided
    generated_at = None
    if args.generated_at:
        generated_at = datetime.fromisoformat(args.generated_at)

    # Run pipeline with clean error handling for missing models
    try:
        output = run_pipeline(config, args.source, args.stage, is_text=args.is_text, generated_at=generated_at)
    except RuntimeError as e:
        # Model missing or failed to load - print clean error to stderr
        logger.error(str(e))
        sys.exit(1)

    # Output
    if args.stage == 8:
        # Stage 8: output VNScript JSON and optional report
        vnscript = output.get("vnscript")
        report = output.get("report")

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(vnscript, f, ensure_ascii=False, indent=2)
            print(f"\nWritten VNScript to {out_path}", file=sys.stderr)

            # Also write report if requested
            if args.report_output and report:
                report_path = Path(args.report_output)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                with open(report_path, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
                print(f"Written report to {report_path}", file=sys.stderr)
        else:
            json.dump(vnscript, sys.stdout, ensure_ascii=False, indent=2)

        # Print report summary to stderr
        if report:
            print(f"\n--- Run Report ---", file=sys.stderr)
            print(f"Characters: {report['characters']}", file=sys.stderr)
            print(f"Events: {report['events']}", file=sys.stderr)
            print(f"Scenarios: {report['scenarios']}", file=sys.stderr)
            print(f"Lines: {report['lines_by_type']}", file=sys.stderr)
            print(f"Unknown-speaker dialogue: {report['dialogue_unknown_speaker_count']} ({report['dialogue_unknown_speaker_pct']:.1f}%)", file=sys.stderr)
            print(f"Speaker methods: {report['speaker_method_mix']}", file=sys.stderr)
            print(f"Narrator: {report['narrator_detected'] or 'None'}", file=sys.stderr)
            dist = report['scenario_length_distribution']
            print(f"Scenario lengths: min={dist['min']}, median={dist['median']}, p90={dist['p90']}, mean={dist['mean']:.1f}", file=sys.stderr)
            print(f"Lines split by box limit: {report['lines_split_by_box_limit']}", file=sys.stderr)
            print(f"Lines still over limit: {report['lines_still_over_limit']}", file=sys.stderr)
            print(f"Characters with zero lines: {report['characters_with_zero_lines']}", file=sys.stderr)
            print(f"Dropped paragraphs: {report['dropped_paragraphs_by_reason']}", file=sys.stderr)
            print(f"Validation warnings: {len(report['validation_warnings'])}", file=sys.stderr)
            print(f"Wall time: {report['wall_time_seconds']:.1f}s, Peak RSS: {report['peak_rss_mb']:.0f} MB", file=sys.stderr)
    else:
        # Stages 0-7: debug output (existing behavior)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
            print(f"\nWritten to {out_path}", file=sys.stderr)
        else:
            json.dump(output, sys.stdout, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()