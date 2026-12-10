"""Pipeline 1 v2, Stage 8: VNScript Export.

Builds a VNScript from Stage 7 outputs (lines, inventory, scenarios, events)
following the contract in docs/STAGE_8_EXPORT.md and src/schema.py.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from src.converter.config import PipelineConfig
from src.converter.constants import load_canonical_emotions
from src.converter.models import (
    CharacterInventory,
    DialogueLine,
    SegmentResult,
)
from src.converter.validator import validate_vnscript
from src.schema import (
    CharacterEntry,
    EmotionTag,
    EmotionTrigger,
    LineType,
    PipelineType,
    PlotEvent,
    Scenario,
    ScriptLine,
    ScriptMeta,
    SourceRef,
    SourceType,
    VNScript,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Data Classes for Export
# --------------------------------------------------------------------------- #

@dataclass
class ExportContext:
    """Context accumulated during export for the run report."""
    dialogue_lines_total: int = 0
    dialogue_unknown_speaker: int = 0
    narration_lines_total: int = 0
    monologue_lines_total: int = 0
    lines_split_by_box_limit: int = 0
    lines_still_over_limit: int = 0
    characters_with_zero_lines: int = 0
    dropped_paragraphs_by_reason: dict[str, int] = None
    speaker_method_mix: dict[str, int] = None
    narrator_name: str | None = None
    scenario_lengths: list[int] = None

    def __post_init__(self):
        if self.dropped_paragraphs_by_reason is None:
            self.dropped_paragraphs_by_reason = {}
        if self.speaker_method_mix is None:
            self.speaker_method_mix = {}
        if self.scenario_lengths is None:
            self.scenario_lengths = []


@dataclass
class RunReport:
    """Run report for Stage 8 export."""
    characters: int
    events: int
    scenarios: int
    lines_by_type: dict[str, int]
    dialogue_unknown_speaker_count: int
    dialogue_unknown_speaker_pct: float
    speaker_method_mix: dict[str, int]
    narrator_detected: str | None
    scenario_length_distribution: dict[str, float]  # min, median, p90, mean
    lines_split_by_box_limit: int
    lines_still_over_limit: int
    characters_with_zero_lines: int
    dropped_paragraphs_by_reason: dict[str, int]
    validation_warnings: list[str]
    wall_time_seconds: float
    peak_rss_mb: float

    def to_dict(self) -> dict:
        return {
            "characters": self.characters,
            "events": self.events,
            "scenarios": self.scenarios,
            "lines_by_type": self.lines_by_type,
            "dialogue_unknown_speaker_count": self.dialogue_unknown_speaker_count,
            "dialogue_unknown_speaker_pct": self.dialogue_unknown_speaker_pct,
            "speaker_method_mix": self.speaker_method_mix,
            "narrator_detected": self.narrator_detected,
            "scenario_length_distribution": self.scenario_length_distribution,
            "lines_split_by_box_limit": self.lines_split_by_box_limit,
            "lines_still_over_limit": self.lines_still_over_limit,
            "characters_with_zero_lines": self.characters_with_zero_lines,
            "dropped_paragraphs_by_reason": self.dropped_paragraphs_by_reason,
            "validation_warnings": self.validation_warnings,
            "wall_time_seconds": self.wall_time_seconds,
            "peak_rss_mb": self.peak_rss_mb,
        }

    def summary_str(self) -> str:
        lines = [
            "VNScript Export Report",
            f"  Characters: {self.characters}",
            f"  Events: {self.events}",
            f"  Scenarios: {self.scenarios}",
            f"  Lines: {self.lines_by_type}",
            f"  Unknown-speaker dialogue: {self.dialogue_unknown_speaker_count} ({self.dialogue_unknown_speaker_pct:.1f}%)",
            f"  Speaker methods: {self.speaker_method_mix}",
            f"  Narrator: {self.narrator_detected or 'None'}",
            f"  Scenario lengths: min={self.scenario_length_distribution.get('min', 0)}, "
            f"median={self.scenario_length_distribution.get('median', 0)}, "
            f"p90={self.scenario_length_distribution.get('p90', 0)}, "
            f"mean={self.scenario_length_distribution.get('mean', 0):.1f}",
            f"  Lines split by box limit: {self.lines_split_by_box_limit}",
            f"  Lines still over limit: {self.lines_still_over_limit}",
            f"  Characters with zero lines: {self.characters_with_zero_lines}",
            f"  Dropped paragraphs: {self.dropped_paragraphs_by_reason}",
            f"  Validation warnings: {len(self.validation_warnings)}",
            f"  Wall time: {self.wall_time_seconds:.1f}s, Peak RSS: {self.peak_rss_mb:.0f} MB",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------- #

def _slugify(text: str) -> str:
    """Convert text to a slug for background names."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s-]', '', text)
    text = re.sub(r'[\s-]+', '_', text)
    return text or "placeholder"


def _nearest_rank_percentile(sorted_values: list[int], percentile: float) -> int:
    """Return a nearest-rank percentile from an already-sorted list."""
    if not sorted_values:
        raise ValueError("Cannot calculate a percentile for an empty list")
    index = math.ceil(percentile * len(sorted_values)) - 1
    return sorted_values[max(0, min(index, len(sorted_values) - 1))]


def _build_source_ref(dl: DialogueLine) -> SourceRef:
    """Build SourceRef from a DialogueLine, pointing to Stage 0 cleaned text."""
    rl = dl.attributed_line.cued_line.raw_line
    return SourceRef(
        chapter=rl.chapter,
        paragraph=rl.paragraph,
        char_start=rl.char_start,
        char_end=rl.char_end,
    )


def _split_long_text(
    text: str,
    limit: int,
    source_ref: SourceRef,
    emotions: list[EmotionTag],
) -> list[tuple[str, SourceRef, list[EmotionTag]]]:
    """Split text at sentence/clause/whitespace boundaries.

    Returns list of (part_text, part_source_ref, part_emotions).
    """
    if len(text) <= limit:
        return [(text, source_ref, emotions)]

    import re

    from src.converter.model_manager import get_model, release_model

    # Try sentence splitting first using spaCy
    try:
        nlp = get_model("sentence_splitter")
        doc = nlp(text)
        sentences = [sent.text_with_ws for sent in doc.sents]
        release_model("sentence_splitter")
    except Exception:
        # Fallback: simple regex sentence split
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s + ' ' for s in sentences[:-1]] + [sentences[-1]] if sentences else [text]

    parts = []
    current_part = ""
    current_start = 0  # Offset from source_ref.char_start

    for sent in sentences:
        if len(current_part) + len(sent) <= limit:
            current_part += sent
        else:
            if current_part:
                # Finalize current part
                part_end = current_start + len(current_part)
                part_ref = SourceRef(
                    chapter=source_ref.chapter,
                    paragraph=source_ref.paragraph,
                    char_start=source_ref.char_start + current_start,
                    char_end=source_ref.char_start + part_end,
                )
                # Remap emotions for this part
                part_text = current_part.rstrip()
                part_emotions = _remap_emotions_for_part(
                    emotions, current_start, part_end, part_text
                )
                parts.append((part_text, part_ref, part_emotions))
                current_start = part_end

            # If single sentence is still too long, split at clauses
            if len(sent) > limit:
                clause_parts = _split_at_clauses(sent, limit)
                for clause in clause_parts:
                    clause_end = current_start + len(clause)
                    clause_ref = SourceRef(
                        chapter=source_ref.chapter,
                        paragraph=source_ref.paragraph,
                        char_start=source_ref.char_start + current_start,
                        char_end=source_ref.char_start + clause_end,
                    )
                    clause_text = clause.rstrip()
                    clause_emotions = _remap_emotions_for_part(
                        emotions, current_start, clause_end, clause_text
                    )
                    parts.append((clause_text, clause_ref, clause_emotions))
                    current_start = clause_end
                current_part = ""
            else:
                current_part = sent

    if current_part:
        part_end = current_start + len(current_part)
        part_ref = SourceRef(
            chapter=source_ref.chapter,
            paragraph=source_ref.paragraph,
            char_start=source_ref.char_start + current_start,
            char_end=source_ref.char_start + part_end,
        )
        part_text = current_part.rstrip()
        part_emotions = _remap_emotions_for_part(
            emotions, current_start, part_end, part_text
        )
        parts.append((part_text, part_ref, part_emotions))

    return parts


def _split_at_clauses(text: str, limit: int) -> list[str]:
    """Split text at clause boundaries (commas, semicolons, conjunctions)."""
    import re
    # Split at commas, semicolons, conjunctions
    clauses = re.split(r'(?<=[,;])\s+|\s+(?:and|but|or|so|yet|for|nor)\s+', text)
    parts = []
    current = ""
    for clause in clauses:
        if len(current) + len(clause) + 1 <= limit:
            current += (" " if current else "") + clause
        else:
            if current:
                parts.append(current)
            if len(clause) > limit:
                # Still too long: split at word boundaries
                words = clause.split()
                current = ""
                for word in words:
                    if len(current) + len(word) + 1 <= limit:
                        current += (" " if current else "") + word
                    else:
                        if current:
                            parts.append(current)
                        current = word
                if current:
                    parts.append(current)
                    current = ""
            else:
                current = clause
    if current:
        parts.append(current)
    return parts


def _remap_emotions_for_part(
    emotions: list[EmotionTag],
    part_start: int,
    part_end: int,
    part_text: str | None = None,
) -> list[EmotionTag]:
    """Remap emotion triggers to a text part's coordinate system."""
    result = []
    for e in emotions:
        if e.trigger is None:
            result.append(EmotionTag(label=e.label, score=e.score, trigger=None))
        else:
            t_start = e.trigger.start
            t_end = e.trigger.end
            # Check if trigger overlaps with this part
            if t_end <= part_start or t_start >= part_end:
                # Trigger outside this part
                result.append(EmotionTag(label=e.label, score=e.score, trigger=None))
            else:
                # Clip the span, then verify it against the actual emitted text.
                clipped_start = max(t_start, part_start) - t_start
                clipped_end = min(t_end, part_end) - t_start
                trigger_text = e.trigger.text[clipped_start:clipped_end]
                new_start = max(0, t_start - part_start)
                new_end = new_start + len(trigger_text)
                if part_text is not None:
                    if part_text[new_start:new_end] != trigger_text:
                        new_start = part_text.find(trigger_text)
                    if new_start < 0:
                        result.append(EmotionTag(label=e.label, score=e.score, trigger=None))
                        continue
                    new_end = new_start + len(trigger_text)
                result.append(EmotionTag(
                    label=e.label,
                    score=e.score,
                    trigger=EmotionTrigger(
                        text=trigger_text,
                        start=new_start,
                        end=new_end,
                    ),
                ))
    return result


def _build_emotion_tags(dl: DialogueLine, canonical_emotions: set[str]) -> list[EmotionTag]:
    """Build EmotionTag list from DialogueLine.emotions."""
    tags = []
    if not getattr(dl, "emotions", None):
        return tags

    for e in dl.emotions:
        label = e.get("label")
        if label not in canonical_emotions:
            continue  # Skip invalid labels (validator will catch)
        score = e.get("confidence")
        trigger = e.get("trigger_spans")
        text = dl.raw_text if dl.raw_text else dl.attributed_line.cued_line.raw_line.text
        if trigger and isinstance(trigger, list) and trigger:
            # Take first trigger span - format is (start, end) tuple or dict
            t = trigger[0]
            if isinstance(t, tuple) and len(t) == 2:
                # Tuple format: (start, end)
                start, end = t
            elif isinstance(t, dict):
                # Dict format: {text, start, end}
                start, end = t.get("start", 0), t.get("end", 0)
            else:
                start = end = None
            if start is not None and end is not None:
                if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(text)):
                    raise ValueError(f"Invalid emotion trigger offsets {start}:{end} for line text of length {len(text)}")
                trigger_obj = EmotionTrigger(text=text[start:end], start=start, end=end)
            else:
                trigger_obj = None
        else:
            trigger_obj = None
        tags.append(EmotionTag(label=label, score=score, trigger=trigger_obj))
    return tags


def _map_kind_to_type(kind: str) -> LineType:
    """Map Stage 5 kind to VNScript LineType."""
    if kind == "spoken":
        return LineType.DIALOGUE
    elif kind == "thought":
        return LineType.MONOLOGUE
    else:
        return LineType.NARRATION


def _get_speaker_id(dl: DialogueLine, char_id_map: dict[str, str]) -> str | None:
    """Get character ID for a dialogue/monologue line."""
    al = dl.attributed_line
    if dl.kind == "narration":
        return None
    speaker_id = al.speaker_id
    if speaker_id and speaker_id in char_id_map:
        return char_id_map[speaker_id]
    return None  # Unknown speaker -> null (not a placeholder)


# --------------------------------------------------------------------------- #
# Main Export Function
# --------------------------------------------------------------------------- #

def build_vnscript(
    dialogue_lines: list[DialogueLine],
    inventory: CharacterInventory,
    segment_result: SegmentResult,
    prep_result,  # PreprocessResult for drop log
    config: PipelineConfig,
    generated_at: datetime | None = None,
    model_usage: dict[str, str] | None = None,
) -> tuple[VNScript, RunReport]:
    """Build VNScript from Stage 7 outputs.

    Args:
        dialogue_lines: Corpus F lines from Stage 6 (with emotions)
        inventory: Character inventory from Stage 1
        segment_result: Scenarios and events from Stage 7
        prep_result: PreprocessResult from Stage 0 (for drop log)
        config: Pipeline configuration
        generated_at: Override timestamp for deterministic tests
        model_usage: Dict of stage -> model name actually used

    Returns:
        (VNScript, RunReport)
    """
    import time
    start_time = time.perf_counter()

    exporter_config = config.exporter
    box_limit = exporter_config.dialogue_box_limit
    auto_split = exporter_config.auto_split_long_lines

    # Load canonical emotions from config file
    canonical_emotions = load_canonical_emotions()

    ctx = ExportContext()

    # ----------------------------------------------------------------------- #
    # 1. Build Character Entries (filter + assign sequential IDs)
    # ----------------------------------------------------------------------- #

    # Determine which characters to include
    speaking_chars = set()
    thinking_chars = set()
    for dl in dialogue_lines:
        if dl.kind == "spoken" and dl.attributed_line.speaker_id:
            speaking_chars.add(dl.attributed_line.speaker_id)
        elif dl.kind == "thought" and dl.attributed_line.speaker_id:
            thinking_chars.add(dl.attributed_line.speaker_id)

    min_mentions = config.characters.min_mentions_for_character
    included_chars = []
    char_id_map = {}  # internal id -> export id (char_001, ...)

    # First-appearance order: sort by first mention (chapter, paragraph, char_start)
    chars_with_first_mention = []
    for char in inventory.characters:
        first_mention = None
        for m in char.mentions:
            if not m.is_pronoun:
                first_mention = (m.chapter, m.paragraph, m.char_start)
                break
        if first_mention:
            chars_with_first_mention.append((first_mention, char))

    chars_with_first_mention.sort(key=lambda x: x[0])

    for idx, (_, char) in enumerate(chars_with_first_mention):
        include = False
        if char.id in speaking_chars or char.id in thinking_chars:
            include = True
        elif char.is_narrator:
            include = True
        elif char.mention_count() >= min_mentions:
            include = True

        if include:
            export_id = f"char_{idx + 1:03d}"
            char_id_map[char.id] = export_id
            included_chars.append((char, export_id))

    # Build CharacterEntry list
    character_entries = []
    for char, export_id in included_chars:
        aliases = sorted(set(char.aliases))  # deduplicate + sort
        entry = CharacterEntry(
            id=export_id,
            name=char.canonical_name,
            aliases=aliases,
            renpy_var=None,
            image_tag=None,
        )
        character_entries.append(entry)

        # Track narrator
        if char.is_narrator:
            ctx.narrator_name = char.canonical_name

    # Count characters with zero lines
    chars_with_lines = speaking_chars | thinking_chars
    for char, _ in included_chars:
        if char.id not in chars_with_lines:
            ctx.characters_with_zero_lines += 1

    # ----------------------------------------------------------------------- #
    # 2. Build Scenarios with Lines
    # ----------------------------------------------------------------------- #

    next_line_number = 1
    scenario_objects = []

    for internal_scenario in segment_result.scenarios:
        # Build lines for this scenario
        scenario_lines = []

        for line_idx in range(internal_scenario.line_start, internal_scenario.line_end + 1):
            dl = dialogue_lines[line_idx]
            # Count by type
            if dl.kind == "narration":
                ctx.narration_lines_total += 1
            elif dl.kind == "spoken":
                ctx.dialogue_lines_total += 1
            elif dl.kind == "thought":
                ctx.monologue_lines_total += 1

            # Speaker method mix
            if dl.attributed_line.speaker_method:
                method = dl.attributed_line.speaker_method
                ctx.speaker_method_mix[method] = ctx.speaker_method_mix.get(method, 0) + 1

            # Build base line
            line_type = _map_kind_to_type(dl.kind)
            speaker_id = _get_speaker_id(dl, char_id_map)

            if dl.kind == "spoken" and speaker_id is None:
                ctx.dialogue_unknown_speaker += 1

            source_ref = _build_source_ref(dl)
            emotions = _build_emotion_tags(dl, canonical_emotions)

            # Use raw_text (Stage 5 merged text) for line text since emotions were computed on it
            text = dl.raw_text if dl.raw_text else dl.attributed_line.cued_line.raw_line.text
            if auto_split and len(text) > box_limit:
                parts = _split_long_text(text, box_limit, source_ref, emotions)
                ctx.lines_split_by_box_limit += len(parts) - 1
                for part_text, part_ref, part_emotions in parts:
                    if len(part_text) > box_limit:
                        ctx.lines_still_over_limit += 1
                    line = ScriptLine(
                        id=f"ln_{next_line_number:06d}",
                        text=part_text,
                        type=line_type,
                        speaker=speaker_id,
                        emotions=part_emotions,
                        source_ref=part_ref,
                    )
                    scenario_lines.append(line)
                    next_line_number += 1
            else:
                if len(text) > box_limit:
                    ctx.lines_still_over_limit += 1
                line = ScriptLine(
                    id=f"ln_{next_line_number:06d}",
                    text=text,
                    type=line_type,
                    speaker=speaker_id,
                    emotions=emotions,
                    source_ref=source_ref,
                )
                scenario_lines.append(line)
                next_line_number += 1

        # Determine scenario metadata
        time_cue = internal_scenario.time_cue
        loc_cue = internal_scenario.loc_cue
        pov_char_id = internal_scenario.pov_character

        # Build name
        name_parts = []
        if loc_cue:
            name_parts.append(loc_cue)
        if time_cue:
            name_parts.append(time_cue.value)
        if not name_parts and pov_char_id:
            pov_char = inventory.registry.get(pov_char_id.lower())
            if pov_char:
                name_parts.append(f"POV: {pov_char.canonical_name}")
        if not name_parts:
            name_parts.append(f"Scene {len(scenario_objects) + 1}")

        scenario_name = " - ".join(name_parts)

        # Background
        background = _slugify(loc_cue) if loc_cue else "placeholder"

        # TimeOfDay
        schema_time = time_cue

        scenario = Scenario(
            id=f"scn_{len(scenario_objects) + 1:03d}",
            name=scenario_name,
            time=schema_time,
            background=background,
            lines=scenario_lines,
        )
        scenario_objects.append(scenario)

        ctx.scenario_lengths.append(len(scenario_lines))

    # ----------------------------------------------------------------------- #
    # 3. Build Events
    # ----------------------------------------------------------------------- #

    scenario_by_internal_id = {
        internal_scenario.id: f"scn_{index:03d}"
        for index, internal_scenario in enumerate(segment_result.scenarios, start=1)
    }
    internal_scenario_by_id = {
        internal_scenario.id: internal_scenario
        for internal_scenario in segment_result.scenarios
    }

    event_objects = []
    for internal_event in segment_result.events:
        # Map internal scenario IDs to export scenario IDs
        export_scenario_ids = [
            scenario_by_internal_id[sid]
            for sid in internal_event.scenario_ids
            if sid in scenario_by_internal_id
        ]

        # Characters present in this event (union of scenario characters)
        event_char_ids = set()
        for sid in internal_event.scenario_ids:
            internal_sc = internal_scenario_by_id.get(sid)
            if internal_sc:
                for cid in internal_sc.characters_present:
                    if cid in char_id_map:
                        event_char_ids.add(char_id_map[cid])

        event = PlotEvent(
            id=f"evt_{len(event_objects) + 1:03d}",
            chapter=internal_event.chapter_range[0],
            summary=internal_event.description or None,
            label=None,  # Internal model uses description, not label
            characters=sorted(event_char_ids, key=lambda x: int(x.split('_')[1])),
            scenarios=[s for s in scenario_objects if s.id in export_scenario_ids],
        )
        event_objects.append(event)

    # ----------------------------------------------------------------------- #
    # 4. Build Meta
    # ----------------------------------------------------------------------- #

    # Title from source
    title = prep_result.chapters[0].title if prep_result.chapters and prep_result.chapters[0].title else "Untitled"
    if not title or title == "Untitled":
        # Try to get from first heading
        for ch in prep_result.chapters:
            if ch.title:
                title = ch.title
                break

    if model_usage is None:
        model_usage = {}

    meta = ScriptMeta(
        title=title,
        source_type=SourceType.WEB_NOVEL,
        pipeline=PipelineType.PIPELINE_1,
        schema_version="1.0.0",
        generated_at=generated_at or datetime.now(timezone.utc),
        models=model_usage,
    )

    # ----------------------------------------------------------------------- #
    # 5. Assemble VNScript
    # ----------------------------------------------------------------------- #

    vnscript = VNScript(
        meta=meta,
        characters=character_entries,
        events=event_objects,
    )
    validation = validate_vnscript(vnscript, strict=True)

    # ----------------------------------------------------------------------- #
    # 6. Build Run Report
    # ----------------------------------------------------------------------- #

    # Scenario length distribution
    if ctx.scenario_lengths:
        sorted_lengths = sorted(ctx.scenario_lengths)
        n = len(sorted_lengths)
        scenario_dist = {
            "min": sorted_lengths[0],
            "median": sorted_lengths[n // 2],
            "p90": _nearest_rank_percentile(sorted_lengths, 0.9),
            "mean": sum(sorted_lengths) / n,
        }
    else:
        scenario_dist = {"min": 0, "median": 0, "p90": 0, "mean": 0.0}

    # Dropped paragraphs by reason
    for entry in prep_result.drop_log:
        ctx.dropped_paragraphs_by_reason[entry.reason] = ctx.dropped_paragraphs_by_reason.get(entry.reason, 0) + 1

    wall_time = time.perf_counter() - start_time
    try:
        import resource
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except (ImportError, OSError):
        peak_rss_mb = 0.0

    report = RunReport(
        characters=len(character_entries),
        events=len(event_objects),
        scenarios=len(scenario_objects),
        lines_by_type={
            "narration": ctx.narration_lines_total,
            "dialogue": ctx.dialogue_lines_total,
            "monologue": ctx.monologue_lines_total,
        },
        dialogue_unknown_speaker_count=ctx.dialogue_unknown_speaker,
        dialogue_unknown_speaker_pct=(
            (ctx.dialogue_unknown_speaker / ctx.dialogue_lines_total * 100)
            if ctx.dialogue_lines_total > 0 else 0.0
        ),
        speaker_method_mix=ctx.speaker_method_mix,
        narrator_detected=ctx.narrator_name,
        scenario_length_distribution=scenario_dist,
        lines_split_by_box_limit=ctx.lines_split_by_box_limit,
        lines_still_over_limit=ctx.lines_still_over_limit,
        characters_with_zero_lines=ctx.characters_with_zero_lines,
        dropped_paragraphs_by_reason=ctx.dropped_paragraphs_by_reason,
        validation_warnings=validation.warnings,
        wall_time_seconds=wall_time,
        peak_rss_mb=peak_rss_mb,
    )

    logger.info(report.summary_str())

    return vnscript, report
