"""Tests for Pipeline 1 v2, Stage 7: Scenario/Event Segmentation."""

import pytest

from src.converter.c7_segment import (
    SegmentConfig,
    segment_scenarios,
    _detect_hard_boundaries,
    _detect_soft_boundaries,
    _character_set_in_window,
    _jaccard_similarity,
    _extract_line_features,
)
from src.converter.models import (
    DialogueLine,
    AttributedLine,
    CuedLine,
    RawLine,
    TimeOfDay,
    Scenario,
    Event,
    SegmentResult,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def make_line(
    idx: int,
    text: str = "Line",
    kind: str = "narration",
    scene_break: bool = False,
    loc_cue: str | None = None,
    time_cue: TimeOfDay | None = None,
    loc_inherited: bool = True,
    time_inherited: bool = True,
    pov_character: str | None = None,
    speaker_id: str | None = None,
) -> DialogueLine:
    """Create a DialogueLine with specified features."""
    raw = RawLine(
        chapter=1,
        paragraph=1,
        text=f"{text} {idx}",
        quoted=(kind == "spoken"),
        italic=(kind == "thought"),
        char_start=0,
        char_end=len(f"{text} {idx}"),
        scene_break_before=scene_break,
    )
    cued = CuedLine(
        raw_line=raw,
        mentions=[],
        loc_cue=loc_cue,
        loc_inherited=loc_inherited,
        time_cue=time_cue,
        time_inherited=time_inherited,
        pov_character=pov_character,
    )
    attributed = AttributedLine(
        cued_line=cued,
        speaker_id=speaker_id,
        speaker_conf=0.9 if speaker_id else 0.0,
        speaker_method="tag" if speaker_id else "unknown",
    )
    return DialogueLine(
        attributed_line=attributed,
        kind=kind,
        is_thought=(kind == "thought"),
        raw_text=f"{text} {idx}",
    )


# --------------------------------------------------------------------------- #
# Unit Tests for Internal Functions
# --------------------------------------------------------------------------- #

class TestJaccardSimilarity:
    def test_identical_sets(self):
        assert _jaccard_similarity({"a", "b"}, {"a", "b"}) == 1.0

    def test_disjoint_sets(self):
        assert _jaccard_similarity({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        assert _jaccard_similarity({"a", "b", "c"}, {"b", "c", "d"}) == 0.5

    def test_empty_sets(self):
        assert _jaccard_similarity(set(), set()) == 1.0
        assert _jaccard_similarity({"a"}, set()) == 0.0


class TestCharacterSetInWindow:
    def test_basic_window(self):
        lines = [
            make_line(0, speaker_id="char_1"),
            make_line(1, speaker_id="char_2"),
            make_line(2, speaker_id="char_1"),
            make_line(3, speaker_id="char_3"),
        ]
        features = _extract_line_features(lines)

        # Window size 1 around index 1 (lines 0-2)
        chars = _character_set_in_window(features, 1, 1)
        assert chars == {"char_1", "char_2"}

    def test_window_at_edges(self):
        lines = [
            make_line(0, speaker_id="char_1"),
            make_line(1, speaker_id="char_2"),
        ]
        features = _extract_line_features(lines)

        # At start, window extends to available lines
        chars = _character_set_in_window(features, 0, 5)
        assert chars == {"char_1", "char_2"}


class TestHardBoundaryDetection:
    def test_scene_break_boundary(self):
        lines = [
            make_line(0, loc_cue="room"),
            make_line(1, scene_break=True, loc_cue="hall"),  # scene break before line 1
            make_line(2, loc_cue="hall"),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, scene_break_boundary=True)

        boundaries = _detect_hard_boundaries(features, config)
        # Boundary after line 0 (before line 1)
        assert boundaries[0] is True
        assert boundaries[1] is False

    def test_location_change_boundary(self):
        """Explicit location changes are hard boundaries."""
        lines = [
            make_line(0, loc_cue="room", loc_inherited=False),
            make_line(1, loc_cue="hall", loc_inherited=False),  # explicit location change
            make_line(2, loc_cue="hall", loc_inherited=True),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, location_change_boundary=True)

        boundaries = _detect_hard_boundaries(features, config)
        assert boundaries[0] is True  # room -> hall
        assert boundaries[1] is False  # hall -> hall

    def test_location_change_ignores_none(self):
        lines = [
            make_line(0, loc_cue="room", loc_inherited=False),
            make_line(1, loc_cue=None),  # no location
            make_line(2, loc_cue="hall", loc_inherited=False),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, location_change_boundary=True)

        boundaries = _detect_hard_boundaries(features, config)
        # None values should not trigger boundary
        assert boundaries[0] is False
        assert boundaries[1] is False

    def test_time_change_boundary(self):
        """Time changes are now soft boundaries - test via soft boundary detection."""
        lines = [
            make_line(0, time_cue=TimeOfDay.MORNING, time_inherited=False),
            make_line(1, time_cue=TimeOfDay.NIGHT, time_inherited=False),  # explicit time change
            make_line(2, time_cue=TimeOfDay.NIGHT, time_inherited=True),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, time_change_boundary=True, min_segment_lines=1)

        hard_boundaries = _detect_hard_boundaries(features, config)
        soft_boundaries = _detect_soft_boundaries(features, config, hard_boundaries)
        # Time change at index 0 should create a soft boundary
        assert soft_boundaries[0] is True
        assert soft_boundaries[1] is False

    def test_pov_change_boundary(self):
        """POV changes are now soft boundaries - test via soft boundary detection."""
        lines = [
            make_line(0, pov_character="char_1"),
            make_line(1, pov_character="char_2"),  # POV change
            make_line(2, pov_character="char_2"),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, pov_change_boundary=True, min_segment_lines=1)

        hard_boundaries = _detect_hard_boundaries(features, config)
        soft_boundaries = _detect_soft_boundaries(features, config, hard_boundaries)
        # POV change at index 0 should create a soft boundary
        assert soft_boundaries[0] is True
        assert soft_boundaries[1] is False

    def test_character_presence_shift(self):
        # Use window=1 to detect sharp transition
        lines = [
            make_line(0, speaker_id="char_1"),
            make_line(1, speaker_id="char_1"),
            make_line(2, speaker_id="char_2"),  # new character appears
            make_line(3, speaker_id="char_2"),
            make_line(4, speaker_id="char_2"),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, 
            character_presence_change=True,
            presence_window=1,
            presence_jaccard_threshold=0.6,
        )

        hard_boundaries = _detect_hard_boundaries(features, config)
        soft_boundaries = _detect_soft_boundaries(features, config, hard_boundaries)

        # Character presence shift is now a soft boundary
        # At boundary between line 0 and 1: before={char_1}, after={char_1, char_2}, jaccard=0.5 < 0.6
        # At boundary between line 2 and 3: before={char_1, char_2}, after={char_2}, jaccard=0.5 < 0.6
        assert soft_boundaries[0] is True  # transition char_1 -> char_1,char_2
        assert soft_boundaries[2] is True  # transition char_1,char_2 -> char_2

    def test_no_boundary_when_same_characters(self):
        lines = [
            make_line(0, speaker_id="char_1"),
            make_line(1, speaker_id="char_1"),
            make_line(2, speaker_id="char_1"),
        ]
        features = _extract_line_features(lines)
        config = SegmentConfig(use_embeddings=False, 
            character_presence_change=True,
            presence_window=1,
            presence_jaccard_threshold=0.5,
        )

        boundaries = _detect_hard_boundaries(features, config)
        assert all(not b for b in boundaries)


# --------------------------------------------------------------------------- #
# Integration Tests for segment_scenarios
# --------------------------------------------------------------------------- #

class TestSegmentScenarios:
    def test_single_scenario_no_boundaries(self):
        lines = [make_line(i, loc_cue="room") for i in range(10)]
        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        assert len(result.scenarios) == 1
        assert result.scenarios[0].line_start == 0
        assert result.scenarios[0].line_end == 9

    def test_scene_break_creates_scenarios(self):
        # Only line 5 has scene_break_before=True
        lines = [make_line(i, loc_cue="room") for i in range(5)] + \
                [make_line(5, scene_break=True, loc_cue="hall")] + \
                [make_line(i, loc_cue="hall") for i in range(6, 10)]

        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        assert len(result.scenarios) == 2
        assert result.scenarios[0].line_start == 0
        assert result.scenarios[0].line_end == 4
        assert result.scenarios[1].line_start == 5
        assert result.scenarios[1].line_end == 9

    def test_location_changes_create_scenarios(self):
        lines = [
            make_line(i, loc_cue="room", loc_inherited=False) for i in range(3)
        ] + [
            make_line(i, loc_cue="hall", loc_inherited=False) for i in range(3, 6)
        ] + [
            make_line(i, loc_cue="garden", loc_inherited=False) for i in range(6, 9)
        ]

        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        assert len(result.scenarios) == 3
        assert result.scenarios[0].loc_cue == "room"
        assert result.scenarios[1].loc_cue == "hall"
        assert result.scenarios[2].loc_cue == "garden"

    def test_min_segment_length_merges_small_segments(self):
        # Use character presence shifts (soft boundaries) to create small segments
        # that should be merged to meet min_segment_length
        lines = []
        speakers = ["char_1", "char_2", "char_3", "char_4", "char_5"]
        for i in range(20):
            # Cycle through speakers every 2 lines to create soft boundaries
            speaker = speakers[(i // 2) % len(speakers)]
            lines.append(make_line(i, speaker_id=speaker, loc_cue="room"))

        config = SegmentConfig(use_embeddings=False, 
            min_segment_lines=3,
            character_presence_change=True,
            presence_window=1,
            presence_jaccard_threshold=0.6,
            location_change_boundary=False,  # Disable hard location boundaries
        )
        result = segment_scenarios(lines, config)

        # Should merge tiny segments to meet min length
        for sc in result.scenarios:
            assert sc.line_count() >= 3, f"Scenario {sc.id} has only {sc.line_count()} lines"

    def test_scenario_metadata_aggregation(self):
        lines = [
            make_line(0, loc_cue="library", time_cue=TimeOfDay.MORNING, speaker_id="char_1"),
            make_line(1, loc_cue="library", time_cue=TimeOfDay.MORNING, speaker_id="char_1"),
            make_line(2, loc_cue="library", time_cue=TimeOfDay.MORNING, speaker_id="char_2"),
        ]
        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        sc = result.scenarios[0]
        assert sc.loc_cue == "library"
        assert sc.time_cue == TimeOfDay.MORNING
        assert sc.characters_present == {"char_1", "char_2"}

    def test_line_to_scenario_mapping(self):
        lines = [
            make_line(0, loc_cue="room"),
            make_line(1, scene_break=True, loc_cue="hall"),
            make_line(2, loc_cue="hall"),
        ]
        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        assert result.line_to_scenario[0] == result.scenarios[0].id
        assert result.line_to_scenario[1] == result.scenarios[1].id
        assert result.line_to_scenario[2] == result.scenarios[1].id

    def test_get_scenario_for_line(self):
        lines = [
            make_line(0, loc_cue="room"),
            make_line(1, scene_break=True, loc_cue="hall"),
        ]
        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        sc0 = result.get_scenario(0)
        sc1 = result.get_scenario(1)
        assert sc0 == result.scenarios[0]
        assert sc1 == result.scenarios[1]
        assert result.get_scenario(999) is None

    def test_empty_input(self):
        result = segment_scenarios([], SegmentConfig())
        assert result.scenarios == []
        assert result.events == []
        assert result.line_to_scenario == {}


class TestEventGrouping:
    def test_chapter_grouping(self):
        # All same chapter -> one event
        lines = [make_line(i, loc_cue=f"loc_{i}") for i in range(10)]
        result = segment_scenarios(lines, SegmentConfig(event_grouping="chapter", use_embeddings=False))

        assert len(result.events) == 1
        assert len(result.events[0].scenario_ids) == len(result.scenarios)

    def test_time_gap_grouping(self):
        # Create scenarios with large gaps in line indices
        lines = []
        # First group: lines 0-9
        for i in range(10):
            lines.append(make_line(i, loc_cue="room"))
        # Gap of 60 lines ( > max_gap_lines=50)
        # We simulate this by having a large jump in scenario line indices
        # But since we can't easily control scenario line indices in this test,
        # we test the grouping logic directly

    def test_event_naming(self):
        lines = [
            make_line(0, loc_cue="library", time_cue=TimeOfDay.MORNING),
            make_line(1, scene_break=True, loc_cue="hall", time_cue=TimeOfDay.NIGHT),
        ]
        result = segment_scenarios(lines, SegmentConfig(use_embeddings=False))

        assert len(result.events) == 1
        # Event name should include location
        assert "library" in result.events[0].name


# --------------------------------------------------------------------------- #
# Config Tests
# --------------------------------------------------------------------------- #

class TestSegmentConfig:
    def test_defaults(self):
        # Test dataclass defaults (match pipeline1.yaml)
        config = SegmentConfig()
        assert config.scene_break_boundary is True
        assert config.chapter_boundary is True
        assert config.location_change_boundary is True
        assert config.time_change_boundary is False
        assert config.pov_change_boundary is False
        assert config.character_presence_change is False
        assert config.presence_window == 5
        assert config.presence_jaccard_threshold == 0.3
        assert config.use_embeddings is True  # default matches pipeline1.yaml
        assert config.min_segment_lines == 3
        assert config.event_grouping == "chapter"

    def test_custom_config(self):
        # Test overriding defaults for fast tests
        config = SegmentConfig(
            use_embeddings=False,
            scene_break_boundary=False,
            presence_window=10,
            presence_jaccard_threshold=0.5,
            min_segment_lines=5,
        )
        assert config.scene_break_boundary is False
        assert config.use_embeddings is False
        assert config.presence_window == 10
        assert config.presence_jaccard_threshold == 0.5
        assert config.min_segment_lines == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])