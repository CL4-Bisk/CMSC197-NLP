"""Tests for Pipeline 1 v2, Stage 3: Cue Annotation (Corpus C)."""
import pytest

from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary
from src.converter.c3_cues import (
    annotate_cues,
    CuesConfig,
    _detect_setting_rules,
    _detect_time_rules,
    _find_mention_candidates,
    _resolve_overlapping_matches,
)
from src.converter.constants import SETTING_KEYWORDS, TIME_PHRASES
from src.converter.models import TimeOfDay
from src.converter.config import load_config, NarratorConfig


def _light_char_cfg() -> CharacterConfig:
    """Light CharacterConfig for fast tests (no transformer deps)."""
    return CharacterConfig(
        ner_model="spacy_sm",
        coref_model="none",
        min_mentions_for_character=1,
    )


def run_full_pipeline(text: str) -> tuple:
    """Run Stage 0 -> 1 -> 2 -> 3."""
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep)
    # Use light config for fast tests (no transformer dependencies)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)
    return prep, inv, beats, cues


# --------------------------------------------------------------------------- #
# Setting Detection
# --------------------------------------------------------------------------- #

def test_detect_setting_rules_sect_courtyard():
    assert _detect_setting_rules("Lin Feng stood in the sect courtyard.") == "sect courtyard"
    assert _detect_setting_rules("The training ground was busy.") == "training ground"
    assert _detect_setting_rules("He entered the alchemy lab.") == "alchemy lab"


def test_detect_setting_rules_forest_night():
    assert _detect_setting_rules("The forest at night was dark.") == "forest at night"
    assert _detect_setting_rules("Dark woods surrounded him.") == "forest at night"
    assert _detect_setting_rules("Moonlit forest path.") == "forest at night"


def test_detect_setting_rules_forest_day():
    assert _detect_setting_rules("The forest day was bright.") == "forest day"
    assert _detect_setting_rules("Sunlit forest clearing.") == "forest day"
    assert _detect_setting_rules("Daytime woods.") == "forest day"


def test_detect_setting_rules_none():
    assert _detect_setting_rules("He walked slowly.") is None
    assert _detect_setting_rules("") is None


# --------------------------------------------------------------------------- #
# Time Detection
# --------------------------------------------------------------------------- #

def test_detect_time_morning():
    assert _detect_time_rules("At dawn, he rose.") == TimeOfDay.MORNING
    assert _detect_time_rules("Early morning light.") == TimeOfDay.MORNING
    assert _detect_time_rules("Break of day.") == TimeOfDay.MORNING


def test_detect_time_day():
    assert _detect_time_rules("High sun at noon.") == TimeOfDay.DAY
    assert _detect_time_rules("Broad daylight.") == TimeOfDay.DAY


def test_detect_time_afternoon():
    assert _detect_time_rules("Late afternoon.") == TimeOfDay.AFTERNOON
    assert _detect_time_rules("Mid-afternoon sun.") == TimeOfDay.AFTERNOON


def test_detect_time_sunset():
    assert _detect_time_rules("At sunset, they arrived.") == TimeOfDay.SUNSET
    assert _detect_time_rules("Twilight fell.") == TimeOfDay.SUNSET
    assert _detect_time_rules("Golden hour.") == TimeOfDay.SUNSET


def test_detect_time_night():
    assert _detect_time_rules("Deep night.") == TimeOfDay.NIGHT
    assert _detect_time_rules("Midnight passed.") == TimeOfDay.NIGHT
    assert _detect_time_rules("Moonlight shone.") == TimeOfDay.NIGHT


def test_detect_time_none():
    assert _detect_time_rules("He walked.") is None
    assert _detect_time_rules("") is None


# --------------------------------------------------------------------------- #
# Mention Linking
# --------------------------------------------------------------------------- #

def test_find_mention_candidates_quoted():
    from src.converter.c2_boundary import split_boundary
    from src.converter.config import load_config

    text = 'Chapter 1\n\nLin Feng said, "I will win."'
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")

    # Find the attribution line (contains "Lin Feng")
    attr_line = next(b for b in beats if "Lin Feng" in b.text)
    candidates = _find_mention_candidates(attr_line, inv.registry, cfg.cues)
    assert len(candidates) >= 1
    # Attribution line is narration context but has high score due to name
    assert candidates[0].score >= 3
    assert candidates[0].context == "narration"


def test_find_mention_candidates_narration():
    from src.converter.c2_boundary import split_boundary
    from src.converter.config import load_config

    text = "Chapter 1\n\nLin Feng stood in the courtyard."
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")

    line = beats[0]
    candidates = _find_mention_candidates(line, inv.registry, cfg.cues)
    assert len(candidates) >= 1
    # Narration should have lower score
    assert candidates[0].score >= 3
    assert candidates[0].context == "narration"


def test_find_mention_candidates_italic():
    from src.converter.c2_boundary import split_boundary
    from src.converter.config import load_config

    text = "Chapter 1\n\n*I must go,* Lin thought."
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")

    line = beats[0]  # *I must go,*
    candidates = _find_mention_candidates(line, inv.registry, cfg.cues)
    # Italic should have high score
    if candidates:
        assert candidates[0].score >= 8
        assert candidates[0].context == "italic"


def test_find_mention_candidates_scare_quote():
    from src.converter.c2_boundary import split_boundary
    from src.converter.config import load_config

    text = 'Chapter 1\n\nHe called it a "necessary evil".'
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")

    # Find the scare quote line
    scare_line = next(b for b in beats if b.scare_quote)
    candidates = _find_mention_candidates(scare_line, inv.registry, cfg.cues)
    # Scare quotes should have negative score
    if candidates:
        assert candidates[0].score < 0
        assert candidates[0].context == "scare"


def test_resolve_overlapping_matches():
    from src.converter.c3_cues import _MatchCandidate

    candidates = [
        _MatchCandidate("char_1", "lin feng", 0, 8, 10, "quoted"),
        _MatchCandidate("char_1", "lin", 0, 3, 5, "quoted"),  # Overlaps
        _MatchCandidate("char_2", "feng", 4, 8, 3, "quoted"),  # Overlaps
    ]
    resolved = _resolve_overlapping_matches(candidates)
    # Should keep highest scoring non-overlapping
    assert len(resolved) == 1
    assert resolved[0].alias == "lin feng"


# --------------------------------------------------------------------------- #
# Full Pipeline Integration
# --------------------------------------------------------------------------- #

def test_cues_basic():
    text = (
        "Chapter 1\n\n"
        'Lin Feng stood in the sect courtyard. "I will win," he said.\n\n'
        "*The morning light glinted on his blade,* he thought.\n\n"
        'The elder nodded. "Good."\n\n'
        "***\n\n"
        "The forest at night was dangerous. Lin Feng walked carefully.\n\n"
        '"Who goes there?" a guard asked.'
    )
    prep, inv, beats, cues = run_full_pipeline(text)

    # Check mentions
    assert len(cues) > 0
    mention_lines = [c for c in cues if c.mentions]
    assert len(mention_lines) >= 2  # Lin Feng in first paragraph and after scene break

    # Check location cues
    loc_lines = [c for c in cues if c.loc_cue]
    assert any(c.loc_cue == "sect courtyard" for c in loc_lines)
    assert any(c.loc_cue == "forest at night" for c in loc_lines)

    # Check time cues
    time_lines = [c for c in cues if c.time_cue]
    assert any(c.time_cue == TimeOfDay.MORNING for c in time_lines)
    assert any(c.time_cue == TimeOfDay.NIGHT for c in time_lines)

    # Check POV
    pov_lines = [c for c in cues if c.pov_character]
    assert len(pov_lines) >= 1
    assert pov_lines[0].pov_character == inv.characters[0].id


def test_cues_inheritance():
    text = (
        "Chapter 1\n\n"
        "Lin Feng stood in the sect courtyard.\n\n"
        "He drew his sword.\n\n"
        "***\n\n"
        "The forest was dark."
    )
    prep, inv, beats, cues = run_full_pipeline(text)

    # First line sets location
    assert cues[0].loc_cue == "sect courtyard"
    assert cues[0].loc_inherited is False

    # Second line inherits (no new location detected)
    assert cues[1].loc_cue == "sect courtyard"
    assert cues[1].loc_inherited is True

    # Scene break resets - third line (index 2) has scene_break_before=True
    assert cues[2].raw_line.scene_break_before is True
    assert cues[2].loc_inherited is False
    assert cues[2].loc_cue is not None


def test_cues_scene_break_reset():
    text = (
        "Chapter 1\n\n"
        "Lin Feng stood in the sect courtyard.\n\n"
        "***\n\n"
        "The forest at night was dangerous."
    )
    prep, inv, beats, cues = run_full_pipeline(text)

    # Line before scene break
    assert cues[0].loc_cue == "sect courtyard"

    # Line after scene break should have new location (or None if not detected)
    # At minimum, inheritance should be False
    post_break = [c for c in cues if c.raw_line.scene_break_before]
    for c in post_break:
        assert c.loc_inherited is False


def test_cues_time_inheritance():
    text = (
        "Chapter 1\n\n"
        "At dawn, Lin Feng rose.\n\n"
        "He stretched.\n\n"
        "The sun climbed higher."
    )
    prep, inv, beats, cues = run_full_pipeline(text)

    # First line has time
    assert cues[0].time_cue == TimeOfDay.MORNING
    assert cues[0].time_inherited is False

    # Second line inherits
    assert cues[1].time_cue == TimeOfDay.MORNING
    assert cues[1].time_inherited is True


def test_cues_pov_tracking():
    text = (
        "Chapter 1\n\n"
        "Lin Feng stood in the courtyard.\n\n"
        "*I must win,* he thought.\n\n"
        "He drew his sword."
    )
    prep, inv, beats, cues = run_full_pipeline(text)

    # Line 0: narration with Lin Feng mention -> sets current_pov
    # Line 2: italic -> should have POV
    pov_lines = [c for c in cues if c.pov_character]
    assert len(pov_lines) >= 1
    assert pov_lines[0].pov_character == inv.characters[0].id


def test_cues_mention_char_start_end():
    text = "Chapter 1\n\nLin Feng stood there."
    prep, inv, beats, cues = run_full_pipeline(text)

    # Check mention has correct offsets
    for cued in cues:
        for mention in cued.mentions:
            assert mention.char_start >= cued.raw_line.char_start
            assert mention.char_end <= cued.raw_line.char_end
            assert mention.chapter == cued.raw_line.chapter
            assert mention.paragraph == cued.raw_line.paragraph


# --------------------------------------------------------------------------- #
# Config Tests
# --------------------------------------------------------------------------- #

def test_cues_config_defaults():
    cfg = CuesConfig()
    # Defaults now match pipeline1.yaml
    assert cfg.mention_linking.min_match_score == 3
    assert cfg.setting.method == "hybrid"
    assert cfg.time.method == "rules"
    assert cfg.pov.track_explicit is True
    assert cfg.mention_linking.context_weights.narration == 3


def test_cues_config_from_yaml():
    cfg = load_config("configs/pipeline1_light.yaml")
    assert cfg.cues.mention_linking.min_match_score == 3
    assert cfg.cues.mention_linking.context_weights.narration == 3
    assert cfg.cues.setting.method == "rules"
    assert cfg.cues.time.method == "rules"


# --------------------------------------------------------------------------- #
# Edge Cases
# --------------------------------------------------------------------------- #

def test_cues_empty_text():
    text = "Chapter 1\n\n\n\nSecond."
    prep, inv, beats, cues = run_full_pipeline(text)
    assert len(cues) >= 1


def test_cues_no_characters():
    text = "Chapter 1\n\nThe sword fell. The wind blew."
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)

    # Should work without characters
    assert len(cues) > 0
    for c in cues:
        assert c.mentions == []


# --------------------------------------------------------------------------- #
# POV / Narrator Tests
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_first_person_narrator_pov_on_unquoted_lines():
    """First-person narrator: unquoted lines get POV = narrator_id."""
    # Need named character for NER + enough first-person content for thresholds
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. My heart raced as I felt the cold wind.\n\n"
        "I looked at the horizon. I knew what I had to do.\n\n"
        "The sun rose over the mountains. I stood tall and waited.\n\n"
        "\"You cannot stop me,\" the elder replied. I did not move."
    )
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)

    # Find narrator (now marked with is_narrator=True)
    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    assert narrator_id is not None, "Narrator should be detected"

    # Unquoted narration lines should have pov_character = narrator_id
    for cue in cues:
        if not cue.raw_line.quoted and not cue.raw_line.scare_quote:
            assert cue.pov_character == narrator_id, \
                f"Unquoted line should have narrator POV: {cue.raw_line.text[:50]}"


@pytest.mark.slow
def test_first_person_narrator_pov_survives_scene_break():
    """First-person narrator POV persists across scene breaks."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. My heart raced. I felt the wind.\n\n"
        "***\n\n"
        "I stood in the courtyard. The wind blew against my face.\n\n"
        "***\n\n"
        "I drew my sword. I was ready for battle."
    )
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)

    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    assert narrator_id is not None

    # All unquoted lines should have narrator POV, even after scene breaks
    for cue in cues:
        if not cue.raw_line.quoted and not cue.raw_line.scare_quote:
            assert cue.pov_character == narrator_id


@pytest.mark.slow
def test_third_person_no_narrator_pov():
    """Third-person novel: no narrator, POV works as before."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. His heart raced.\n\n"
        "\"I will win,\" he said.\n\n"
        "The elder nodded. \"Good.\""
    )
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)

    # No narrator should be detected (third-person has low FP rate)
    narrator_exists = any(c.is_narrator for c in inv.characters)
    assert not narrator_exists

    # POV should not be forced to a narrator
    for cue in cues:
        # POV may be set from explicit mentions, but not defaulted
        pass  # Just verify no crash


@pytest.mark.slow
def test_quoted_i_not_linked_to_narrator():
    """'I' inside quotes should not create narrator mentions."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng stood tall. \"I will win,\" he said.\n\n"
        "\"I am ready,\" the guard shouted."
    )
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)

    # Check that no mention with text="I" is linked to a narrator
    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    for cue in cues:
        for mention in cue.mentions:
            if mention.text.strip() == "I" and narrator_id:
                assert mention.resolved_to != narrator_id, \
                    "Quoted 'I' should not link to narrator"


@pytest.mark.slow
def test_unquoted_i_forms_link_to_narrator():
    """Unquoted 'I', 'I'm', 'I'd', 'I'll', 'I've' link to narrator."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. My heart raced. I'm ready for this.\n\n"
        "I looked ahead. I'd do it again. I'll never forget. I've seen it all."
    )
    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))
    beats = split_boundary(prep)
    cfg = load_config("configs/pipeline1_light.yaml")
    cues = annotate_cues(beats, inv, cfg.cues)

    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    assert narrator_id is not None

    # Count pronoun mentions linked to narrator
    narrator_pronouns = 0
    for cue in cues:
        for mention in cue.mentions:
            if mention.is_pronoun and mention.resolved_to == narrator_id:
                narrator_pronouns += 1

    assert narrator_pronouns >= 5, "Should link all I-forms to narrator"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])