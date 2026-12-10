"""Pipeline 1 v2, Stage 7: Scenario/Event Segmentation.

Segments the narrative into scenarios (scenes) and groups them into events.
Hard boundaries at scene breaks, time/place changes, POV shifts, and
character presence shifts. Embedding tiebreaker optional.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from src.converter.config import SegmentConfig
from src.converter.models import (
    DialogueLine,
    Event,
    Scenario,
    SegmentResult,
    TimeOfDay,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Internal Helpers
# --------------------------------------------------------------------------- #

@dataclass
class _LineFeatures:
    """Extracted features for a single line."""
    line_idx: int
    chapter: int
    paragraph: int
    scene_break_before: bool
    time_cue: Optional[TimeOfDay]
    time_inherited: bool
    loc_cue: Optional[str]
    loc_inherited: bool
    pov_character: Optional[str]
    speaker_id: Optional[str]
    kind: str  # "narration" | "spoken" | "thought"
    text: str  # For embeddings


def _extract_line_features(lines: list[DialogueLine]) -> list[_LineFeatures]:
    """Extract relevant features from DialogueLine for segmentation."""
    features = []
    for i, line in enumerate(lines):
        al = line.attributed_line
        cl = al.cued_line
        rl = cl.raw_line

        # Determine speaker for character presence
        speaker = al.speaker_id
        if line.kind == "thought" and al.speaker_id:
            speaker = al.speaker_id  # Thought speaker is the thinker

        features.append(_LineFeatures(
            line_idx=i,
            chapter=rl.chapter,
            paragraph=rl.paragraph,
            scene_break_before=rl.scene_break_before,
            time_cue=cl.time_cue,
            time_inherited=cl.time_inherited,
            loc_cue=cl.loc_cue,
            loc_inherited=cl.loc_inherited,
            pov_character=cl.pov_character,
            speaker_id=speaker,
            kind=line.kind,
            text=rl.text,
        ))
    return features


def _character_set_in_window(
    features: list[_LineFeatures],
    center_idx: int,
    window: int,
    include_narration: bool = False,
) -> set[str]:
    """Get set of character IDs present in a window around center_idx."""
    chars = set()
    start = max(0, center_idx - window)
    end = min(len(features), center_idx + window + 1)
    for i in range(start, end):
        f = features[i]
        if f.speaker_id:
            chars.add(f.speaker_id)
        # Optionally include POV character for narration
        if include_narration and f.kind == "narration" and f.pov_character:
            chars.add(f.pov_character)
    return chars


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union


def _detect_hard_boundaries(
    features: list[_LineFeatures],
    config: SegmentConfig,
) -> list[bool]:
    """Detect hard (structural) boundaries between lines (True = boundary AFTER this line).

    Hard boundaries: scene breaks, chapter boundaries, explicit location changes.
    These ALWAYS create a segment boundary, regardless of segment length.
    """
    n = len(features)
    boundaries = [False] * (n - 1)  # boundary after line i

    for i in range(n - 1):
        curr = features[i]
        nxt = features[i + 1]

        # Scene break (hardest boundary)
        if config.scene_break_boundary and nxt.scene_break_before:
            boundaries[i] = True
            continue

        # Chapter boundary
        if config.chapter_boundary:
            if curr.chapter != nxt.chapter:
                boundaries[i] = True
                continue

        # Explicit location cue change (not inherited)
        if config.location_change_boundary:
            if curr.loc_cue != nxt.loc_cue:
                if curr.loc_cue is not None and nxt.loc_cue is not None:
                    # Only break on explicit location changes, not inherited ones
                    if not nxt.loc_inherited:
                        boundaries[i] = True
                        continue

    return boundaries


def _detect_soft_boundaries(
    features: list[_LineFeatures],
    config: SegmentConfig,
    hard_boundaries: list[bool],
) -> list[bool]:
    """Detect soft boundaries (time change, POV change, character presence shift, embedding drop).

    Soft boundaries only create a segment if the resulting segment meets min_length.
    They are not considered at positions that already have hard boundaries.
    """
    n = len(features)
    boundaries = [False] * (n - 1)

    for i in range(n - 1):
        if hard_boundaries[i]:
            continue  # Already a hard boundary

        curr = features[i]
        nxt = features[i + 1]

        # Time cue change (explicit, not inherited) - soft boundary
        if config.time_change_boundary:
            if curr.time_cue != nxt.time_cue:
                if curr.time_cue is not None and nxt.time_cue is not None:
                    if not nxt.time_inherited:
                        boundaries[i] = True
                        continue

        # POV character change (explicit, not inherited) - soft boundary
        if config.pov_change_boundary:
            if curr.pov_character != nxt.pov_character:
                if curr.pov_character is not None and nxt.pov_character is not None:
                    boundaries[i] = True
                    continue

        # Character presence shift - soft boundary
        if config.character_presence_change:
            chars_before = _character_set_in_window(features, i, config.presence_window)
            chars_after = _character_set_in_window(features, i + 1, config.presence_window)
            if chars_before and chars_after:
                sim = _jaccard_similarity(chars_before, chars_after)
                if sim < config.presence_jaccard_threshold:
                    boundaries[i] = True
                    continue

    return boundaries


# Module-level cache for embedding model in this stage
_embedding_model_cache: dict[str, Any] = {}


def _compute_embedding_boundaries(
    features: list[_LineFeatures],
    config: SegmentConfig,
    hard_boundaries: list[bool],
) -> list[bool]:
    """Compute additional boundaries using embedding cosine similarity drop.

    Only considers positions that are NOT already hard boundaries.
    """
    if not config.use_embeddings:
        return [False] * (len(features) - 1)

    from src.converter.model_manager import get_model, release_model

    model_key = f"sentence_transformer:{config.embedding_model}"
    # Use module-level cache to avoid multiple get_model calls
    if model_key not in _embedding_model_cache:
        try:
            _embedding_model_cache[model_key] = get_model(model_key)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model '{config.embedding_model}': {e}. "
                "Fix: ensure model is downloaded (first run auto-downloads) or use --config configs/pipeline1_light.yaml"
            ) from e

    model = _embedding_model_cache[model_key]

    # Get embeddings for all lines
    texts = [f.text for f in features]
    embeddings = model.encode(texts, show_progress_bar=False)

    # Release model after use (decrements ref count)
    release_model(model_key)

    # Clear local cache
    _embedding_model_cache.pop(model_key, None)

    boundaries = [False] * (len(features) - 1)
    for i in range(len(features) - 1):
        if hard_boundaries[i]:
            continue  # Already a hard boundary

        # Cosine similarity
        import numpy as np
        a = embeddings[i]
        b = embeddings[i + 1]
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

        if sim < config.embedding_threshold:
            boundaries[i] = True

    return boundaries


def _merge_boundaries(hard: list[bool], soft: list[bool]) -> list[bool]:
    """Merge hard and soft boundaries (OR)."""
    return [h or s for h, s in zip(hard, soft)]


def _boundaries_to_segments(
    boundaries: list[bool],
    hard_boundaries: list[bool],
    min_length: int,
) -> list[tuple[int, int]]:
    """Convert boundary list to segment ranges (start_idx, end_idx inclusive).

    Hard boundaries always create a segment boundary.
    Soft boundaries only create a segment if the resulting segment meets min_length.
    """
    segments = []
    start = 0
    for i, is_boundary in enumerate(boundaries):
        if is_boundary:
            end = i
            is_hard = hard_boundaries[i]
            if is_hard:
                # Hard boundary always creates a segment
                segments.append((start, end))
                start = i + 1
            else:
                # Soft boundary: only cut if segment meets min_length
                if end - start + 1 >= min_length:
                    segments.append((start, end))
                    start = i + 1
                else:
                    # Don't cut here - segment continues
                    pass

    # Final segment (always created, even if short)
    if start < len(boundaries) + 1:
        segments.append((start, len(boundaries)))

    return segments


def _merge_small_segments(
    segments: list[tuple[int, int]],
    features: list[_LineFeatures],
    min_length: int,
    hard_boundaries: list[bool],
) -> list[tuple[int, int]]:
    """Merge segments smaller than min_length with adjacent segment.

    Never merges across a hard boundary.
    """
    if not segments:
        return []

    merged = []
    i = 0
    while i < len(segments):
        start, end = segments[i]
        length = end - start + 1

        if length >= min_length:
            merged.append((start, end))
            i += 1
            continue

        # Too small - check if we can merge with next (not across hard boundary)
        if i + 1 < len(segments):
            # Check if boundary between this segment and next is hard
            boundary_idx = end  # boundary is at end of current segment
            if boundary_idx < len(hard_boundaries) and hard_boundaries[boundary_idx]:
                # Hard boundary - don't merge, keep as is
                merged.append((start, end))
                i += 1
            else:
                # Soft boundary - merge with next
                next_start, next_end = segments[i + 1]
                merged.append((start, next_end))
                i += 2
        elif merged:
            # Check if boundary with previous is hard
            boundary_idx = start - 1
            if boundary_idx >= 0 and boundary_idx < len(hard_boundaries) and hard_boundaries[boundary_idx]:
                # Hard boundary - don't merge
                merged.append((start, end))
                i += 1
            else:
                # Merge with previous
                prev_start, prev_end = merged[-1]
                merged[-1] = (prev_start, end)
                i += 1
        else:
            # First segment and too small - keep as is
            merged.append((start, end))
            i += 1

    return merged


def _aggregate_scenario_metadata(
    segment: tuple[int, int],
    features: list[_LineFeatures],
) -> dict:
    """Aggregate metadata for a scenario from its lines."""
    start, end = segment
    segment_features = features[start:end + 1]

    # Time cue: most frequent non-None
    time_cues = [f.time_cue for f in segment_features if f.time_cue is not None]
    time_cue = Counter(time_cues).most_common(1)[0][0] if time_cues else None

    # Location cue: most frequent non-None
    loc_cues = [f.loc_cue for f in segment_features if f.loc_cue is not None]
    loc_cue = Counter(loc_cues).most_common(1)[0][0] if loc_cues else None

    # POV character: most frequent non-None
    pov_chars = [f.pov_character for f in segment_features if f.pov_character is not None]
    pov_character = Counter(pov_chars).most_common(1)[0][0] if pov_chars else None

    # Characters present: all speakers in segment
    characters_present = set()
    for f in segment_features:
        if f.speaker_id:
            characters_present.add(f.speaker_id)

    # Primary chapter
    chapters = [f.line_idx for f in segment_features]  # We need chapter from raw_line
    # For now, use first line's chapter - will fix below

    # Name generation
    name_parts = []
    if loc_cue:
        name_parts.append(loc_cue)
    if time_cue:
        name_parts.append(time_cue.value)
    if pov_character:
        name_parts.append(f"POV:{pov_character[:8]}")
    elif characters_present:
        # Use first speaker as fallback
        first_speaker = next((f.speaker_id for f in segment_features if f.speaker_id), None)
        if first_speaker:
            name_parts.append(first_speaker[:8])

    name = " - ".join(name_parts) if name_parts else f"Segment {start}-{end}"

    return {
        "time_cue": time_cue,
        "loc_cue": loc_cue,
        "pov_character": pov_character,
        "characters_present": characters_present,
        "name": name,
    }


def _build_scenarios(
    segments: list[tuple[int, int]],
    features: list[_LineFeatures],
    lines: list[DialogueLine],
) -> list[Scenario]:
    """Build Scenario objects from segments."""
    scenarios = []
    for idx, (start, end) in enumerate(segments):
        meta = _aggregate_scenario_metadata((start, end), features)

        # Get chapter range from actual lines
        chapter_start = lines[start].attributed_line.cued_line.raw_line.chapter
        chapter_end = lines[end].attributed_line.cued_line.raw_line.chapter

        # Paragraph range
        para_start = lines[start].attributed_line.cued_line.raw_line.paragraph
        para_end = lines[end].attributed_line.cued_line.raw_line.paragraph

        scenario = Scenario(
            id=f"sc_{idx + 1:03d}",
            name=meta["name"],
            line_start=start,
            line_end=end,
            chapter=chapter_start,
            paragraphs=(para_start, para_end),
            time_cue=meta["time_cue"],
            loc_cue=meta["loc_cue"],
            pov_character=meta["pov_character"],
            characters_present=meta["characters_present"],
            summary="",  # Placeholder for future LLM summary
        )
        scenarios.append(scenario)

    return scenarios


def _group_events(
    scenarios: list[Scenario],
    lines: list[DialogueLine],
    config: SegmentConfig,
) -> list[Event]:
    """Group scenarios into events based on config.event_grouping."""
    if not scenarios:
        return []

    events = []
    current_event_scenarios = [scenarios[0].id]

    for i in range(1, len(scenarios)):
        prev = scenarios[i - 1]
        curr = scenarios[i]

        new_event = False

        if config.event_grouping == "chapter":
            if prev.chapter != curr.chapter:
                new_event = True

        elif config.event_grouping == "time_gap":
            gap = curr.line_start - prev.line_end - 1
            if gap > config.max_gap_lines:
                new_event = True

        elif config.event_grouping == "character_arc":
            # New event if POV character changes and no overlap in characters
            if (prev.pov_character != curr.pov_character
                and prev.pov_character is not None
                and curr.pov_character is not None
                and not (prev.characters_present & curr.characters_present)):
                new_event = True

        if new_event:
            # Finalize current event
            events.append(_create_event(current_event_scenarios, scenarios, lines))
            current_event_scenarios = [curr.id]
        else:
            current_event_scenarios.append(curr.id)

    # Final event
    if current_event_scenarios:
        events.append(_create_event(current_event_scenarios, scenarios, lines))

    return events


def _create_event(
    scenario_ids: list[str],
    all_scenarios: list[Scenario],
    lines: list[DialogueLine],
) -> Event:
    """Create Event object from scenario IDs."""
    event_scenarios = [s for s in all_scenarios if s.id in scenario_ids]
    if not event_scenarios:
        return Event(id="evt_000", name="Empty", scenario_ids=[], chapter_range=(0, 0))

    first = event_scenarios[0]
    last = event_scenarios[-1]

    # Chapter range
    ch_start = first.chapter
    ch_end = last.chapter

    # Name: use first scenario's location/time or chapter
    name_parts = []
    if first.loc_cue:
        name_parts.append(first.loc_cue)
    if first.time_cue:
        name_parts.append(first.time_cue.value)
    if not name_parts:
        name_parts.append(f"Chapter {ch_start}")

    return Event(
        id=f"evt_{len(scenario_ids):03d}",  # Will be renumbered
        name=" - ".join(name_parts),
        scenario_ids=scenario_ids,
        chapter_range=(ch_start, ch_end),
        description="",
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def segment_scenarios(
    lines: list[DialogueLine],
    config: Optional[SegmentConfig] = None,
) -> SegmentResult:
    """Segment dialogue lines into scenarios and group into events.

    Args:
        lines: DialogueLine list from Stage 5/6 (Corpus E/F)
        config: Segmentation configuration (uses defaults if None)

    Returns:
        SegmentResult with scenarios, events, and line-to-scenario mapping
    """
    if config is None:
        config = SegmentConfig()

    if not lines:
        return SegmentResult(scenarios=[], events=[], line_to_scenario={})

    # Extract features
    features = _extract_line_features(lines)

    # Detect hard (structural) boundaries
    hard_boundaries = _detect_hard_boundaries(features, config)

    # Detect soft boundaries (character presence, embeddings)
    char_presence_boundaries = _detect_soft_boundaries(features, config, hard_boundaries)
    embedding_boundaries = _compute_embedding_boundaries(features, config, hard_boundaries)

    # Combine soft boundaries
    soft_boundaries = [c or e for c, e in zip(char_presence_boundaries, embedding_boundaries)]

    # All boundaries = hard OR soft
    all_boundaries = [h or s for h, s in zip(hard_boundaries, soft_boundaries)]

    # Convert to segments (hard boundaries always create segments)
    segments = _boundaries_to_segments(all_boundaries, hard_boundaries, config.min_segment_lines)

    # Merge small segments (respecting hard boundaries)
    segments = _merge_small_segments(segments, features, config.min_segment_lines, hard_boundaries)

    # Build scenarios
    scenarios = _build_scenarios(segments, features, lines)

    # Renumber scenario IDs to be sequential
    for idx, sc in enumerate(scenarios):
        sc.id = f"sc_{idx + 1:03d}"

    # Group into events
    events = _group_events(scenarios, lines, config)

    # Renumber event IDs
    for idx, evt in enumerate(events):
        evt.id = f"evt_{idx + 1:03d}"

    # Build line-to-scenario mapping
    line_to_scenario = {}
    for sc in scenarios:
        for line_idx in range(sc.line_start, sc.line_end + 1):
            line_to_scenario[line_idx] = sc.id

    logger.info(f"Segmented {len(lines)} lines into {len(scenarios)} scenarios, {len(events)} events")
    return SegmentResult(
        scenarios=scenarios,
        events=events,
        line_to_scenario=line_to_scenario,
    )


def get_scenario_for_line(
    result: SegmentResult,
    line_idx: int,
) -> Optional[Scenario]:
    """Get the scenario containing a given line index."""
    return result.get_scenario(line_idx)


# --------------------------------------------------------------------------- #
# CLI / Testing
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    from src.converter.c0_preprocess import preprocess
    from src.converter.c1_inventory import build_inventory
    from src.converter.c2_boundary import split_boundary, BoundaryConfig
    from src.converter.c3_cues import annotate_cues, CuesConfig
    from src.converter.c4_speakers import assign_speakers, SpeakerConfig
    from src.converter.c5_dialogue import attributed_to_dialogue
    from src.converter.c6_emotions import run_emotions
    from src.converter.config import load_config, PipelineConfig

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 2:
        print("Usage: python -m src.converter.c7_segment <input_file> [--config <config.yaml>]")
        sys.exit(1)

    source = sys.argv[1]
    config_path = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--config" else "configs/pipeline1.yaml"

    config = load_config(config_path)

    # Run pipeline up to stage 6
    prep = preprocess(source, config.preprocess)
    inv = build_inventory(prep, config.characters)

    bc = BoundaryConfig(
        sentence_splitter=config.boundary.sentence_splitter,
        quote_pairs=config.boundary.quote_pairs,
        custom_attribution_verbs=config.boundary.custom_attribution_verbs,
        max_attribution_distance=config.boundary.max_attribution_distance,
        scare_quote_threshold=config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep, bc)

    cc = CuesConfig(
        mention_linking=config.cues.mention_linking,
        setting=config.cues.setting,
        time=config.cues.time,
        pov=config.cues.pov,
    )
    cues = annotate_cues(beats, inv, cc)

    sc = SpeakerConfig(
        attribution_window=config.speaker.attribution_window,
        use_alternation=config.speaker.use_alternation,
        min_confidence=config.speaker.min_confidence,
        llm_fallback=config.speaker.llm_fallback,
        llm_model=config.speaker.llm_model,
        llm_confidence_threshold=config.speaker.llm_confidence_threshold,
    )
    attributed = assign_speakers(cues, inv.characters, inv, sc)

    dialogue = attributed_to_dialogue(attributed, config.dialogue)
    dialogue = run_emotions(dialogue, config.emotions)

    # Run Stage 7
    result = segment_scenarios(dialogue, config.segment)

    print(f"\n=== Scenarios ({len(result.scenarios)}) ===")
    for sc in result.scenarios:
        print(f"  {sc.id}: {sc.name} (lines {sc.line_start}-{sc.line_end}, ch{sc.chapter}, "
              f"time={sc.time_cue.value if sc.time_cue else 'N/A'}, "
              f"loc={sc.loc_cue or 'N/A'}, POV={sc.pov_character or 'N/A'})")

    print(f"\n=== Events ({len(result.events)}) ===")
    for evt in result.events:
        print(f"  {evt.id}: {evt.name} (scenarios: {evt.scenario_ids}, ch{evt.chapter_range[0]}-{evt.chapter_range[1]})")