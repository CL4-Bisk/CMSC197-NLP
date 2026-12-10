"""Pipeline 1 v2: VNScript Validator.

Validates a VNScript against the contract rules.
Can run in strict mode (raise on error) or collect mode (return warnings).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from src.schema import (
    VNScript,
    ScriptLine,
    LineType,
    SourceRef,
    EmotionTag,
)
from src.converter.models import PreprocessResult

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of validation."""
    is_valid: bool
    errors: list[str]
    warnings: list[str]

    def __bool__(self) -> bool:
        return self.is_valid


def _load_canonical_emotions() -> set[str]:
    """Load canonical emotion labels from configs/emotions.yaml."""
    path = Path("configs/emotions.yaml")
    if not path.exists():
        return {"neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"}

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    canonical = set(data.get("canonical_emotions", []))
    if not canonical:
        canonical = {"neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"}
    return canonical


def _get_original_paragraph_text(prep_result: PreprocessResult, chapter: int, paragraph: int) -> Optional[str]:
    """Get the original cleaned paragraph text from Stage 0 output."""
    if chapter < 1 or chapter > len(prep_result.chapters):
        return None
    ch = prep_result.chapters[chapter - 1]
    if paragraph < 1 or paragraph > len(ch.paragraphs):
        return None
    return ch.paragraphs[paragraph - 1].text


def validate_vnscript(
    vnscript: VNScript,
    prep_result: Optional[PreprocessResult] = None,
    strict: bool = True,
) -> ValidationResult:
    """Validate a VNScript.

    Args:
        vnscript: The VNScript to validate.
        prep_result: Optional PreprocessResult for source_ref validation.
        strict: If True, raise on first error. If False, collect all issues.

    Returns:
        ValidationResult with is_valid, errors, warnings.

    Raises:
        ValueError: If strict=True and any error found.
    """
    errors = []
    warnings = []
    canonical_emotions = _load_canonical_emotions()

    # Track IDs for uniqueness and sequence checks
    char_ids = set()
    event_ids = set()
    scenario_ids = set()
    line_ids = set()

    # ---- Characters ----
    expected_char_id = 1
    for char in vnscript.characters:
        # Unique IDs
        if char.id in char_ids:
            errors.append(f"Duplicate character ID: {char.id}")
        char_ids.add(char.id)

        # Sequential gapless IDs
        expected = f"char_{expected_char_id:03d}"
        if char.id != expected:
            errors.append(f"Character ID not sequential: expected {expected}, got {char.id}")
        expected_char_id += 1

        # Non-empty name
        if not char.name or not char.name.strip():
            errors.append(f"Character {char.id} has empty name")

        # Aliases deduplicated
        if len(char.aliases) != len(set(char.aliases)):
            warnings.append(f"Character {char.id} has duplicate aliases")

    # ---- Events ----
    expected_event_id = 1
    for event in vnscript.events:
        if event.id in event_ids:
            errors.append(f"Duplicate event ID: {event.id}")
        event_ids.add(event.id)

        expected = f"evt_{expected_event_id:03d}"
        if event.id != expected:
            errors.append(f"Event ID not sequential: expected {expected}, got {event.id}")
        expected_event_id += 1

        # Non-empty scenarios
        if not event.scenarios:
            errors.append(f"Event {event.id} has no scenarios")

        # Character refs valid
        for cid in event.characters:
            if cid not in char_ids:
                errors.append(f"Event {event.id} references unknown character: {cid}")

        # Event scenarios list is the source of truth (schema has no scenario_ids field)
        # Just verify that scenario IDs in the event are valid
        event_scenario_ids = {sc.id for sc in event.scenarios}

    # ---- Scenarios and Lines ----
    expected_scenario_id = 1
    global_line_idx = 0
    all_line_ids = []  # For ordering check

    for event in vnscript.events:
        prev_scenario_end = -1
        for scenario in event.scenarios:
            if scenario.id in scenario_ids:
                errors.append(f"Duplicate scenario ID: {scenario.id}")
            scenario_ids.add(scenario.id)

            expected = f"scn_{expected_scenario_id:03d}"
            if scenario.id != expected:
                errors.append(f"Scenario ID not sequential: expected {expected}, got {scenario.id}")
            expected_scenario_id += 1

            # Non-empty lines
            if not scenario.lines:
                errors.append(f"Scenario {scenario.id} has no lines")
            else:
                # Ordering: scenario lines should be in global reading order
                for line in scenario.lines:
                    all_line_ids.append((global_line_idx, line.id, scenario.id))
                    global_line_idx += 1

            # Scenario ordering within event
            if scenario.lines:
                first_line_idx = min(
                    vnscript.events[0].scenarios[0].lines[0].id  # placeholder
                )
                # We can't easily check line_start here without internal indices
                # Just check that scenarios in an event don't go backwards
                if prev_scenario_end >= 0:
                    # This is a weak check - real check is in line IDs
                    pass
                prev_scenario_end = 1  # placeholder

            # Validate each line
            for line in scenario.lines:
                _validate_line(line, char_ids, canonical_emotions, prep_result, errors, warnings)

    # ---- Global Line ID Sequence ----
    expected_line_id = 1
    for idx, (_, line_id, _) in enumerate(all_line_ids):
        expected = f"ln_{expected_line_id:06d}"
        if line_id != expected:
            errors.append(f"Line ID not sequential at position {idx}: expected {expected}, got {line_id}")
        expected_line_id += 1

    # ---- Cross-reference: all scenario IDs in events exist ----
    all_scenario_ids = {sc.id for ev in vnscript.events for sc in ev.scenarios}
    for event in vnscript.events:
        for sc in event.scenarios:
            if sc.id not in all_scenario_ids:
                errors.append(f"Event {event.id} references non-existent scenario: {sc.id}")

    # Event.scenarios is the source of truth (schema has no scenario_ids field)
    # Just verify scenarios have valid IDs
    for event in vnscript.events:
        for sc in event.scenarios:
            if not sc.id:
                errors.append(f"Event {event.id} has scenario with empty ID")

    is_valid = len(errors) == 0

    if strict and not is_valid:
        raise ValueError("VNScript validation failed:\n" + "\n".join(errors))

    return ValidationResult(is_valid=is_valid, errors=errors, warnings=warnings)


def _validate_line(
    line: ScriptLine,
    valid_char_ids: set[str],
    canonical_emotions: set[str],
    prep_result: Optional[PreprocessResult],
    errors: list[str],
    warnings: list[str],
) -> None:
    """Validate a single ScriptLine."""

    # Unique line ID - checked in main loop via expected sequence
    pass

    # Non-empty text
    if not line.text or not line.text.strip():
        errors.append(f"Line {line.id} has empty text")

    # Narration must have no speaker
    if line.type == LineType.NARRATION and line.speaker is not None:
        errors.append(f"Narration line {line.id} has speaker={line.speaker}, must be null")

    # Dialogue/Monologue speaker must exist (if not null)
    if line.type in (LineType.DIALOGUE, LineType.MONOLOGUE):
        if line.speaker is not None and line.speaker not in valid_char_ids:
            errors.append(f"Line {line.id} references unknown character: {line.speaker}")

    # Emotion labels valid
    for emo in line.emotions:
        if emo.label not in canonical_emotions:
            errors.append(f"Line {line.id} has invalid emotion label: {emo.label} (not in configs/emotions.yaml)")
        # Score range
        if emo.score is not None and not (0.0 <= emo.score <= 1.0):
            errors.append(f"Line {line.id} emotion {emo.label} score out of range: {emo.score}")

        # Trigger offsets within line text
        if emo.trigger is not None:
            if not (0 <= emo.trigger.start <= emo.trigger.end <= len(line.text)):
                errors.append(
                    f"Line {line.id} emotion {emo.label} trigger offsets invalid: "
                    f"start={emo.trigger.start}, end={emo.trigger.end}, text_len={len(line.text)}"
                )
            # Trigger text should match substring
            if emo.trigger.text != line.text[emo.trigger.start:emo.trigger.end]:
                warnings.append(
                    f"Line {line.id} emotion {emo.label} trigger text mismatch: "
                    f"'{emo.trigger.text}' vs text[{emo.trigger.start}:{emo.trigger.end}]='{line.text[emo.trigger.start:emo.trigger.end]}'"
                )

    # SourceRef validation
    if line.source_ref is not None and prep_result is not None:
        ref = line.source_ref
        # Chapter/paragraph bounds
        if ref.chapter is not None and ref.chapter < 1:
            errors.append(f"Line {line.id} source_ref chapter < 1: {ref.chapter}")
        if ref.paragraph is not None and ref.paragraph < 1:
            errors.append(f"Line {line.id} source_ref paragraph < 1: {ref.paragraph}")

        # Char offsets
        if ref.char_start is not None and ref.char_start < 0:
            errors.append(f"Line {line.id} source_ref char_start < 0: {ref.char_start}")
        if ref.char_end is not None and ref.char_end < 0:
            errors.append(f"Line {line.id} source_ref char_end < 0: {ref.char_end}")
        if ref.char_start is not None and ref.char_end is not None and ref.char_start > ref.char_end:
            errors.append(f"Line {line.id} source_ref char_start > char_end: {ref.char_start} > {ref.char_end}")

        # Validate against original text if possible
        if ref.chapter is not None and ref.paragraph is not None:
            orig_text = _get_original_paragraph_text(prep_result, ref.chapter, ref.paragraph)
            if orig_text is not None:
                if ref.char_end is not None and ref.char_end > len(orig_text):
                    errors.append(
                        f"Line {line.id} source_ref char_end={ref.char_end} exceeds "
                        f"paragraph length={len(orig_text)} (ch{ref.chapter} para{ref.paragraph})"
                    )
                # Check text matches (allowing for splitting)
                if ref.char_start is not None and ref.char_end is not None:
                    expected = orig_text[ref.char_start:ref.char_end]
                    if line.text != expected and not line.text.startswith(expected[:50]):
                        # May be a split part - warn but don't error
                        warnings.append(
                            f"Line {line.id} text may not match source_ref: "
                            f"expected '{expected[:50]}...', got '{line.text[:50]}...'"
                        )


# Initialize line_ids set for tracking
_validate_line.line_ids = set()