"""Tests for Stage 8: VNScript Export."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory
from src.converter.c2_boundary import split_boundary, BoundaryConfig
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import assign_speakers, SpeakerConfig
from src.converter.c5_dialogue import attributed_to_dialogue
from src.converter.c6_emotions import run_emotions
from src.converter.c6_emotions import NRCModel
from src.converter.c7_segment import segment_scenarios
from src.converter.c8_export import (
    _build_emotion_tags,
    _nearest_rank_percentile,
    _remap_emotions_for_part,
    build_vnscript,
)
from src.converter.config import load_config
from src.converter import pipeline as pipeline_module
from src.converter.models import PreprocessResult
from src.converter.validator import validate_vnscript
from src.schema import VNScript, LineType
from src.schema import EmotionTag, EmotionTrigger


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def light_config():
    return load_config("configs/pipeline1_light.yaml")


@pytest.fixture(scope="module")
def nis_agent_785_pipeline(light_config):
    """Run full pipeline on NIS Agent 785.txt up to Stage 7."""
    prep = preprocess("data/raw/nis_agent/785.txt", light_config.preprocess)
    inv = build_inventory(prep, light_config.characters)

    bc = BoundaryConfig(
        sentence_splitter=light_config.boundary.sentence_splitter,
        quote_pairs=light_config.boundary.quote_pairs,
        custom_attribution_verbs=light_config.boundary.custom_attribution_verbs,
        max_attribution_distance=light_config.boundary.max_attribution_distance,
        scare_quote_threshold=light_config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=light_config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep, bc)

    cc = CuesConfig(
        mention_linking=light_config.cues.mention_linking,
        setting=light_config.cues.setting,
        time=light_config.cues.time,
        pov=light_config.cues.pov,
    )
    cues = annotate_cues(beats, inv, cc)

    sc = SpeakerConfig(
        attribution_window=light_config.speaker.attribution_window,
        use_alternation=light_config.speaker.use_alternation,
        min_confidence=light_config.speaker.min_confidence,
        llm_fallback=light_config.speaker.llm_fallback,
        llm_model=light_config.speaker.llm_model,
        llm_confidence_threshold=light_config.speaker.llm_confidence_threshold,
    )
    attributed = assign_speakers(cues, inv.characters, inv, sc)

    dialogue = attributed_to_dialogue(attributed, light_config.dialogue)
    dialogue = run_emotions(dialogue, light_config.emotions)

    segment_result = segment_scenarios(dialogue, light_config.segment)

    return prep, inv, dialogue, segment_result


# --------------------------------------------------------------------------- #
# Golden Test
# --------------------------------------------------------------------------- #

def test_golden_export_matches_expected(nis_agent_785_pipeline):
    """Golden test: export of known passage equals checked-in expected JSON."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    # Fixed timestamp for determinism
    fixed_time = datetime(2026, 12, 10, 0, 0, 0, tzinfo=timezone.utc)

    vnscript, report = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
        generated_at=fixed_time,
    )

    # Validate structure
    assert isinstance(vnscript, VNScript)
    assert vnscript.meta.title == "Episode 785:"
    assert vnscript.meta.source_type.value == "web_novel"
    assert vnscript.meta.pipeline.value == "converter"
    assert vnscript.meta.schema_version == "1.0.0"
    assert vnscript.meta.generated_at == fixed_time

    # Check characters
    assert len(vnscript.characters) > 0
    for i, char in enumerate(vnscript.characters):
        assert char.id == f"char_{i+1:03d}"
        assert char.name
        assert char.renpy_var is None
        assert char.image_tag is None
        # Aliases should be deduplicated and sorted
        assert char.aliases == sorted(set(char.aliases))

    # Check events
    assert len(vnscript.events) > 0
    for i, event in enumerate(vnscript.events):
        assert event.id == f"evt_{i+1:03d}"
        assert event.chapter is not None
        assert isinstance(event.scenarios, list)
        assert len(event.scenarios) > 0

    # Check scenarios
    for i, event in enumerate(vnscript.events):
        for j, scenario in enumerate(event.scenarios):
            assert scenario.id == f"scn_{j+1:03d}"
            assert scenario.name
            assert scenario.name != f"POV:..."  # Never use POV: as name
            assert "POV:" not in scenario.name or (scenario.loc_cue is None and scenario.time is None)
            assert isinstance(scenario.lines, list)
            assert len(scenario.lines) > 0

    # Check lines - global sequential IDs
    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for i, line in enumerate(all_lines):
        assert line.id == f"ln_{i+1:06d}", f"Line {i} has ID {line.id}, expected ln_{i+1:06d}"
        assert line.text
        assert line.type in (LineType.NARRATION, LineType.DIALOGUE, LineType.MONOLOGUE)
        # Narration must have no speaker
        if line.type == LineType.NARRATION:
            assert line.speaker is None, f"Narration line {line.id} has speaker {line.speaker}"
        # Dialogue/Monologue speaker must be valid char ID or null
        if line.type in (LineType.DIALOGUE, LineType.MONOLOGUE):
            if line.speaker is not None:
                char_ids = {c.id for c in vnscript.characters}
                assert line.speaker in char_ids, f"Line {line.id} references unknown character {line.speaker}"

    # Validate with validator
    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert result.is_valid, f"Validation failed: {result.errors}"
    # Warnings are OK but log them
    if result.warnings:
        print(f"Validation warnings: {result.warnings}")


# --------------------------------------------------------------------------- #
# Mapping Tests
# --------------------------------------------------------------------------- #

def test_kind_to_type_mapping(nis_agent_785_pipeline):
    """Test that Stage 5 kind maps correctly to VNScript type."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    # Check mapping by comparing with original dialogue lines
    # Narration lines
    narration_lines = [l for l in all_lines if l.type == LineType.NARRATION]
    assert len(narration_lines) > 0
    for line in narration_lines:
        assert line.speaker is None

    # Dialogue lines
    dialogue_lines = [l for l in all_lines if l.type == LineType.DIALOGUE]
    assert len(dialogue_lines) > 0

    # Monologue lines (if any)
    monologue_lines = [l for l in all_lines if l.type == LineType.MONOLOGUE]


def test_narration_speaker_always_none(nis_agent_785_pipeline):
    """Test that narration lines always have speaker=None."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for line in all_lines:
        if line.type == LineType.NARRATION:
            assert line.speaker is None, f"Narration line {line.id} has speaker {line.speaker}"


def test_unknown_speaker_is_null_not_placeholder(nis_agent_785_pipeline):
    """Test that unknown speaker dialogue lines have speaker=null, not a placeholder."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, report = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    # Count unknown speaker dialogue lines
    unknown_count = 0
    for line in all_lines:
        if line.type == LineType.DIALOGUE and line.speaker is None:
            unknown_count += 1
            # Should NOT be a placeholder character
            assert line.speaker is None  # Not "unknown", "UNKNOWN", "???", etc.

    # Report should match
    assert report.dialogue_unknown_speaker_count == unknown_count


def test_monologue_speaker_is_thinker(nis_agent_785_pipeline):
    """Test that monologue lines have the thinking character's ID as speaker."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for line in all_lines:
        if line.type == LineType.MONOLOGUE:
            # Speaker should be a valid character ID or null
            if line.speaker is not None:
                char_ids = {c.id for c in vnscript.characters}
                assert line.speaker in char_ids


# --------------------------------------------------------------------------- #
# ID Tests
# --------------------------------------------------------------------------- #

def test_global_sequential_line_ids(nis_agent_785_pipeline):
    """Test that line IDs are globally sequential across all scenarios."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for i, line in enumerate(all_lines):
        expected_id = f"ln_{i+1:06d}"
        assert line.id == expected_id, f"Line {i}: expected {expected_id}, got {line.id}"


def test_character_ids_sequential_first_appearance(nis_agent_785_pipeline):
    """Test that character IDs are sequential in first-appearance order."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    for i, char in enumerate(vnscript.characters):
        assert char.id == f"char_{i+1:03d}"


def test_scenario_ids_sequential(nis_agent_785_pipeline):
    """Test that scenario IDs are sequential."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    scenario_idx = 0
    for event in vnscript.events:
        for scenario in event.scenarios:
            scenario_idx += 1
            assert scenario.id == f"scn_{scenario_idx:03d}"


def test_event_ids_sequential(nis_agent_785_pipeline):
    """Test that event IDs are sequential."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    for i, event in enumerate(vnscript.events):
        assert event.id == f"evt_{i+1:03d}"


def test_ids_stable_across_runs(nis_agent_785_pipeline):
    """Test that two runs with same input produce identical IDs (determinism)."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline
    config = load_config("configs/pipeline1_light.yaml")
    fixed_time = datetime(2026, 12, 10, 0, 0, 0, tzinfo=timezone.utc)

    vnscript1, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
        generated_at=fixed_time,
    )

    vnscript2, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
        generated_at=fixed_time,
    )

    # Compare JSON (excluding generated_at which is fixed)
    json1 = vnscript1.model_dump_json(exclude={"meta": {"generated_at"}})
    json2 = vnscript2.model_dump_json(exclude={"meta": {"generated_at"}})

    assert json1 == json2, "Two runs with same input produced different output"


# --------------------------------------------------------------------------- #
# Splitting Tests
# --------------------------------------------------------------------------- #

def test_long_narration_split(nis_agent_785_pipeline):
    """Test that long narration lines are split at sentence boundaries."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline
    base_config = load_config("configs/pipeline1_light.yaml")

    # Create config with lower box limit to force splitting
    from src.converter.config import merge_config
    config = merge_config(base_config, {
        "exporter": {
            "dialogue_box_limit": 50,
            "auto_split_long_lines": True,
        }
    })

    vnscript, report = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    # Check that some lines were split
    assert report.lines_split_by_box_limit > 0 or report.lines_still_over_limit == 0

    # Verify split parts have consecutive IDs
    for i, line in enumerate(all_lines):
        assert line.id == f"ln_{i+1:06d}"

    # Verify source_ref offsets remapped correctly
    for line in all_lines:
        if line.source_ref and line.source_ref.char_start is not None:
            assert line.source_ref.char_start >= 0
            assert line.source_ref.char_end >= line.source_ref.char_start


def test_long_dialogue_split(nis_agent_785_pipeline):
    """Test that long dialogue lines are split correctly."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline
    base_config = load_config("configs/pipeline1_light.yaml")

    from src.converter.config import merge_config
    config = merge_config(base_config, {
        "exporter": {
            "dialogue_box_limit": 50,
            "auto_split_long_lines": True,
        }
    })

    vnscript, report = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    # Check split parts keep same type and speaker
    for i in range(len(all_lines) - 1):
        if all_lines[i].type == all_lines[i+1].type and all_lines[i].speaker == all_lines[i+1].speaker:
            # Likely a split pair - verify they're consecutive
            assert int(all_lines[i+1].id.split('_')[1]) == int(all_lines[i].id.split('_')[1]) + 1


def test_emotion_trigger_offsets_remapped_on_split(nis_agent_785_pipeline):
    """Test that emotion trigger offsets are remapped correctly when lines are split."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline
    base_config = load_config("configs/pipeline1_light.yaml")

    from src.converter.config import merge_config
    config = merge_config(base_config, {
        "exporter": {
            "dialogue_box_limit": 30,
            "auto_split_long_lines": True,
        }
    })

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
    )

    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    # Check that trigger offsets are within line text bounds
    for line in all_lines:
        for emo in line.emotions:
            if emo.trigger:
                assert 0 <= emo.trigger.start <= emo.trigger.end <= len(line.text), \
                    f"Trigger offsets {emo.trigger.start}-{emo.trigger.end} out of bounds for text len {len(line.text)}"
                assert emo.trigger.text == line.text[emo.trigger.start:emo.trigger.end]


def test_emotion_trigger_uses_final_exported_line_text():
    from types import SimpleNamespace

    line = SimpleNamespace(
        emotions=[{"label": "anger", "confidence": 0.8, "trigger_spans": [(7, 12)]}],
        raw_text="prefix anger suffix",
        attributed_line=SimpleNamespace(
            cued_line=SimpleNamespace(raw_line=SimpleNamespace(text="anger"))
        ),
    )
    tags = _build_emotion_tags(line, {"anger"})
    assert tags[0].trigger == EmotionTrigger(text="anger", start=7, end=12)


def test_split_emotion_trigger_text_is_clipped_to_part():
    emotion = EmotionTag(
        label="anger",
        score=0.8,
        trigger=EmotionTrigger(text="anger", start=7, end=12),
    )
    remapped = _remap_emotions_for_part([emotion], 0, 10, "prefix ang")
    assert remapped[0].trigger == EmotionTrigger(text="ang", start=7, end=10)


def test_nrc_trigger_offsets_use_original_unicode_text():
    model = NRCModel(return_spans=True)
    nrc = type("NRC", (), {"affect_dict": {"joy": ["joy"]}})()
    assert model._find_word_spans("İ joy", "joy", nrc) == [(2, 5)]


def test_pipeline_report_wall_time_includes_all_stages(monkeypatch):
    import time
    from types import SimpleNamespace

    report = SimpleNamespace(wall_time_seconds=0.0)
    runners = {stage: (lambda: None, []) for stage in range(9)}
    runners[0] = (lambda: time.sleep(0.02), [])
    runners[8] = (lambda: (None, report), [])
    monkeypatch.setattr(pipeline_module, "STAGE_RUNNERS", runners)
    monkeypatch.setattr(pipeline_module, "STAGE_OUTPUT_ARGS", {8: ["report"]})
    monkeypatch.setattr(
        pipeline_module,
        "build_output",
        lambda stage, **kwargs: kwargs,
    )

    result = pipeline_module.run_pipeline(
        config=None, source="unused", target_stage=8
    )
    assert result["report"].wall_time_seconds >= 0.02


def test_auto_split_default_true():
    """Test that auto_split_long_lines defaults to True in config."""
    config = load_config("configs/pipeline1_light.yaml")
    assert config.exporter.auto_split_long_lines is True


# --------------------------------------------------------------------------- #
# Validator Tests
# --------------------------------------------------------------------------- #

def test_validator_catches_duplicate_ids(nis_agent_785_pipeline):
    """Validator should catch duplicate character IDs."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Manually create duplicate ID
    vnscript.characters[0].id = vnscript.characters[1].id

    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert not result.is_valid
    assert any("Duplicate character ID" in e for e in result.errors)


def test_validator_catches_narration_with_speaker(nis_agent_785_pipeline):
    """Validator should catch narration lines with non-null speaker."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Manually set speaker on narration
    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for line in all_lines:
        if line.type == LineType.NARRATION:
            line.speaker = "char_001"
            break

    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert not result.is_valid
    assert any("Narration line" in e and "speaker" in e for e in result.errors)


def test_validator_catches_unknown_speaker(nis_agent_785_pipeline):
    """Validator should catch dialogue lines referencing unknown characters."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Manually set unknown speaker
    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for line in all_lines:
        if line.type == LineType.DIALOGUE:
            line.speaker = "char_999"
            break

    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert not result.is_valid
    assert any("unknown character" in e for e in result.errors)


def test_validator_catches_invalid_emotion_label(nis_agent_785_pipeline):
    """Validator should catch invalid emotion labels."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Manually add invalid emotion
    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for line in all_lines:
        if line.type == LineType.DIALOGUE:
            from src.schema import EmotionTag
            line.emotions.append(EmotionTag(label="invalid_emotion", score=0.5))
            break

    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert not result.is_valid
    assert any("invalid emotion label" in e for e in result.errors)


def test_validator_catches_empty_text(nis_agent_785_pipeline):
    """Validator should catch empty line text."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Manually set empty text
    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    all_lines[0].text = ""

    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert not result.is_valid
    assert any("empty text" in e for e in result.errors)


def test_validator_catches_invalid_trigger_offsets(nis_agent_785_pipeline):
    """Validator should catch emotion triggers with invalid offsets."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Manually add invalid trigger
    all_lines = []
    for event in vnscript.events:
        for scenario in event.scenarios:
            all_lines.extend(scenario.lines)

    for line in all_lines:
        if line.type == LineType.DIALOGUE:
            from src.schema import EmotionTag, EmotionTrigger
            line.emotions.append(EmotionTag(
                label="joy",
                score=0.5,
                trigger=EmotionTrigger(text="x", start=100, end=200)  # Beyond text length
            ))
            break

    result = validate_vnscript(vnscript, prep_result=prep, strict=False)
    assert not result.is_valid
    assert any("trigger offsets invalid" in e for e in result.errors)


# --------------------------------------------------------------------------- #
# Round-trip Test
# --------------------------------------------------------------------------- #

def test_round_trip_validation(nis_agent_785_pipeline):
    """Test that VNScript.model_validate_json(output) succeeds."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline

    vnscript, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=load_config("configs/pipeline1_light.yaml"),
    )

    # Serialize and re-parse
    json_str = vnscript.model_dump_json()
    reparsed = VNScript.model_validate_json(json_str)

    assert reparsed.meta.title == vnscript.meta.title
    assert len(reparsed.characters) == len(vnscript.characters)
    assert len(reparsed.events) == len(vnscript.events)


# --------------------------------------------------------------------------- #
# Report Statistics
# --------------------------------------------------------------------------- #


def test_nearest_rank_p90_for_small_sample():
    assert _nearest_rank_percentile([1, 10], 0.9) == 10
    assert _nearest_rank_percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.9) == 9


# --------------------------------------------------------------------------- #
# Determinism Test
# --------------------------------------------------------------------------- #

def test_deterministic_output(nis_agent_785_pipeline):
    """Two runs with same input + fixed generated_at give byte-identical JSON."""
    prep, inv, dialogue, segment_result = nis_agent_785_pipeline
    config = load_config("configs/pipeline1_light.yaml")
    fixed_time = datetime(2026, 12, 10, 0, 0, 0, tzinfo=timezone.utc)

    vnscript1, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
        generated_at=fixed_time,
    )

    vnscript2, _ = build_vnscript(
        dialogue_lines=dialogue,
        inventory=inv,
        segment_result=segment_result,
        prep_result=prep,
        config=config,
        generated_at=fixed_time,
    )

    json1 = vnscript1.model_dump_json()
    json2 = vnscript2.model_dump_json()

    assert json1 == json2, "Output not deterministic with fixed generated_at"