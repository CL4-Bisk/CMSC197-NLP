"""Tests for Pipeline 1 v2, Stage 5: Dialogue Normalization (Corpus E)."""
import pytest

from src.converter.c0_preprocess import preprocess
from src.converter.c1_inventory import build_inventory, CharacterConfig
from src.converter.c2_boundary import split_boundary, BoundaryConfig
from src.converter.c3_cues import annotate_cues, CuesConfig
from src.converter.c4_speakers import cues_to_attributed, SpeakerConfig
from src.converter.config import (
    CuesConfig, MentionLinkingConfig, ContextWeights, SettingConfig, TimeConfig, POVConfig, NarratorConfig
)
from src.converter.c5_dialogue import (
    normalize_dialogue,
    attributed_to_dialogue,
    classify_line,
    merge_split_quotes,
    merge_adjacent_same_speaker,
    _is_thought_line,
    DialogueConfig,
)
from src.converter.models import AttributedLine, DialogueLine, Character, CharacterInventory
from src.converter.config import load_config


def _light_char_cfg() -> CharacterConfig:
    """Light CharacterConfig for fast tests (no transformer deps)."""
    return CharacterConfig(
        ner_model="spacy_sm",
        coref_model="none",
        min_mentions_for_character=1,
    )


# --------------------------------------------------------------------------- #
# Helper: Run full pipeline up to Stage 5
# --------------------------------------------------------------------------- #

def run_full_pipeline(text: str, char_cfg: CharacterConfig | None = None,
                      boundary_cfg: BoundaryConfig | None = None,
                      cues_cfg: CuesConfig | None = None,
                      speaker_cfg: SpeakerConfig | None = None,
                      dialogue_cfg: DialogueConfig | None = None) -> tuple[list[DialogueLine], CharacterInventory]:
    """Run Stage 0 -> 1 -> 2 -> 3 -> 4 -> 5."""
    if boundary_cfg is None:
        boundary_cfg = BoundaryConfig()
    if cues_cfg is None:
        cues_cfg = CuesConfig(
            mention_linking=MentionLinkingConfig(
                min_match_score=3,
                context_weights=ContextWeights(
                    quoted_dialogue=10,
                    italic_thought=8,
                    narration=3,
                    scare_quote=-5,
                    near_attribution_tag=5,
                )
            ),
            setting=SettingConfig(),
            time=TimeConfig(),
            pov=POVConfig(),
        )
    if speaker_cfg is None:
        speaker_cfg = SpeakerConfig()
    if dialogue_cfg is None:
        dialogue_cfg = DialogueConfig()

    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, char_cfg or _light_char_cfg())
    beats = split_boundary(prep, boundary_cfg)
    cues = annotate_cues(beats, inv, cues_cfg)
    attributed = cues_to_attributed(cues, inv, speaker_cfg)
    dialogue = attributed_to_dialogue(attributed, dialogue_cfg)
    return dialogue, inv


# --------------------------------------------------------------------------- #
# Test Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def simple_inv():
    """Create a simple inventory for testing."""
    chars = [
        Character(id="aaaabbbb", canonical_name="Lin Feng", display_name="Lin Feng",
                  speaker_label="Lin Feng", aliases=["Lin Feng", "Young Master Lin"],
                  kind="named"),
        Character(id="cccddddd", canonical_name="The Elder", display_name="The Elder",
                  speaker_label="The Elder", aliases=["The Elder", "Elder"],
                  kind="named"),
        Character(id="eeeeffff", canonical_name="Guard", display_name="Guard",
                  speaker_label="Guard", aliases=["Guard", "a guard"],
                  kind="role"),
    ]
    registry = {}
    for c in chars:
        for alias in c.aliases:
            registry[alias.lower()] = c
    return CharacterInventory(characters=chars, narrator_id=None, registry=registry, mention_index=[])


# --------------------------------------------------------------------------- #
# Classification Tests
# --------------------------------------------------------------------------- #

def test_classify_scare_quote_narration():
    """Scare quotes should be narration even with speaker."""
    # We can't easily construct an AttributedLine with scare_quote=True and speaker_id
    # without full pipeline, but the logic is in classify_line
    # This test documents the expected behavior
    pass  # Covered by integration test


def test_classify_italic_thought():
    """Full italic line with enough words → thought."""
    text = 'Chapter 1\n\n*I must win this battle.*'
    dialogue, inv = run_full_pipeline(text)
    thoughts = [d for d in dialogue if d.kind == "thought"]
    assert len(thoughts) >= 1
    assert thoughts[0].is_thought is True


def test_classify_italic_emphasis_narration():
    """Single-word italic in narration → narration (emphasis)."""
    text = 'Chapter 1\n\nHe *really* hated that.'
    dialogue, inv = run_full_pipeline(text)
    # The italic fragment should be narration, not thought
    thoughts = [d for d in dialogue if d.kind == "thought"]
    assert len(thoughts) == 0  # No full thoughts
    narrations = [d for d in dialogue if d.kind == "narration"]
    assert len(narrations) >= 1


def test_classify_italic_fragment_with_punctuation():
    """Short italic with punctuation → thought (interrupted)."""
    text = 'Chapter 1\n\n*What the—*'
    dialogue, inv = run_full_pipeline(text)
    thoughts = [d for d in dialogue if d.kind == "thought"]
    assert len(thoughts) >= 1
    assert thoughts[0].is_thought is True


def test_classify_speaker_attributed_spoken():
    """Line with speaker_id → spoken, even if italic."""
    text = 'Chapter 1\n\nLin Feng: "I will win."'
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) >= 1
    assert spoken[0].attributed_line.speaker_id is not None


def test_classify_quoted_no_speaker_spoken():
    """Quoted line without speaker → spoken (untagged dialogue)."""
    text = 'Chapter 1\n\nLin Feng stood there.\n\n"Hello there."'
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) >= 1


def test_classify_plain_narration():
    """Plain narration → narration."""
    text = 'Chapter 1\n\nLin Feng walked down the path.'
    dialogue, inv = run_full_pipeline(text)
    narrations = [d for d in dialogue if d.kind == "narration"]
    assert len(narrations) >= 1
    assert all(d.attributed_line.speaker_id is None for d in narrations)


# --------------------------------------------------------------------------- #
# Pass 1: group_id Merging Tests
# --------------------------------------------------------------------------- #

def test_merge_split_quote_pre_tag():
    """Split quote with pre-tag: 'Wait,' she yelled, 'don't go!'"""
    text = (
        'Chapter 1\n\n'
        '"Wait," she yelled, "don\'t go!"'
    )
    dialogue, inv = run_full_pipeline(text)
    # Should merge into ONE spoken line
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 1
    assert "Wait" in spoken[0].raw_text
    assert "don't go" in spoken[0].raw_text
    assert spoken[0].stripped_tag is not None
    assert "yelled" in spoken[0].stripped_tag.lower()


def test_merge_split_quote_post_tag():
    """Split quote with post-tag: 'She yelled, "Wait, don\'t go!"'"""
    text = (
        'Chapter 1\n\n'
        'She yelled, "Wait, don\'t go!"'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 1
    assert spoken[0].stripped_tag is not None


def test_merge_internal_tag():
    """Internal tag: '"Hello," he said, "world."'"""
    text = (
        'Chapter 1\n\n'
        'Lin Feng smiled. "I will win," he said, "watch me."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    # Should be merged into one line (same group_id)
    assert len(spoken) == 1
    assert "I will win" in spoken[0].raw_text
    assert "watch me" in spoken[0].raw_text
    assert spoken[0].stripped_tag is not None
    assert "said" in spoken[0].stripped_tag.lower()


def test_merge_group_preserves_order():
    """Merged lines should preserve document order."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng: "First."\n\n'
        'Elder Mei: "Second."\n\n'
        '"Third," he said, "fourth."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    # The pronoun tag is ambiguous across groups, so it remains unresolved.
    # The two quote fragments in that group still merge together.
    assert len(spoken) == 3
    assert "First" in spoken[0].raw_text
    assert "Second" in spoken[1].raw_text
    assert "Third" in spoken[2].raw_text and "fourth" in spoken[2].raw_text


def test_merge_split_on_scene_break():
    """Group spanning scene break should split into separate merges."""
    text = (
        'Chapter 1\n\n'
        '"Wait," she yelled, "don\'t go!"\n\n'
        '***\n\n'
        '"Too late," he said, "she\'s gone."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    # Two separate groups, each merged
    assert len(spoken) == 2
    assert "Wait" in spoken[0].raw_text
    assert "Too late" in spoken[1].raw_text


def test_tag_line_not_in_output():
    """The attribution tag line itself should not appear as separate DialogueLine."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng said, "Hello."'
    )
    dialogue, inv = run_full_pipeline(text)
    # Only the dialogue should appear, not "Lin Feng said"
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 1
    assert "Lin Feng said" not in spoken[0].raw_text
    assert spoken[0].stripped_tag is not None
    assert "Lin Feng said" in spoken[0].stripped_tag


def test_attribution_tag_is_restored_for_trailing_narration_clause():
    text = (
        'Chapter 1\n\n'
        '"Okay..." I said, shifting a little closer to her. '
        '"So: There\'s this man who hates his life."'
    )
    dialogue, _ = run_full_pipeline(text)
    narration = [line.raw_text for line in dialogue if line.kind == "narration"]
    assert "I said, shifting a little closer to her." in narration


def test_comma_led_narration_fragment_joins_previous_clause():
    text = (
        'Chapter 1\n\n'
        'The cult is named "Green", he himself is named "Red".'
    )
    dialogue, _ = run_full_pipeline(text)
    narration = [line.raw_text for line in dialogue if line.kind == "narration"]
    assert any("Green, he himself is named" in line for line in narration)
    assert all(not line.lstrip().startswith(",") for line in narration)


# --------------------------------------------------------------------------- #
# Pass 2: Adjacent Same-Speaker Merging Tests
# --------------------------------------------------------------------------- #

def test_adjacent_same_speaker_lines_in_separate_paragraphs_stay_separate():
    """Paragraph boundaries preserve separate turns and their source references."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng: "First line."\n\n'
        'Lin Feng: "Second line."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 2
    assert "First line" in spoken[0].raw_text
    assert "Second line" in spoken[1].raw_text


def test_merge_adjacent_same_speaker_within_paragraph():
    """Explicitly tagged adjacent quotes in one paragraph can still be merged."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng: "First line." Lin Feng: "Second line."'
    )
    dialogue, _ = run_full_pipeline(text)
    spoken = [line for line in dialogue if line.kind == "spoken"]
    assert len(spoken) == 1
    assert "First line" in spoken[0].raw_text
    assert "Second line" in spoken[0].raw_text


def test_no_merge_different_speakers():
    """Different speakers → not merged."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng: "First."\n\n'
        'Elder Mei: "Second."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 2


def test_no_merge_narration_between():
    """Narration between same-speaker quotes → not merged."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng: "First."\n\n'
        'Lin Feng paused.\n\n'
        'Lin Feng: "Second."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    # Should NOT merge because of narration in between
    assert len(spoken) == 2


def test_no_merge_scene_break_between():
    """Scene break between same-speaker quotes → not merged."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng: "First."\n\n'
        '***\n\n'
        'Lin Feng: "Second."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 2


def test_no_merge_untagged_unquoted():
    """Narration with speaker_id should not merge with quoted dialogue."""
    # This tests the raw.quoted check in merge_adjacent_same_speaker
    text = (
        'Chapter 1\n\n'
        'Lin Feng walked in. "Hello."'
    )
    dialogue, inv = run_full_pipeline(text)
    # "Lin Feng walked in" might get speaker_id from context
    # but it's not quoted, so shouldn't merge with "Hello."
    kinds = [d.kind for d in dialogue]
    spoken = [d for d in dialogue if d.kind == "spoken"]
    # Should have 1 spoken ("Hello.") and 1 narration ("Lin Feng walked in")
    assert len(spoken) == 1


# --------------------------------------------------------------------------- #
# Edge Cases
# --------------------------------------------------------------------------- #

def test_scare_quote_never_spoken():
    """Scare quotes should be narration, never spoken."""
    text = 'Chapter 1\n\nHe called it a "necessary evil" and left.'
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert len(spoken) == 0
    narrations = [d for d in dialogue if d.kind == "narration"]
    assert len(narrations) >= 1


def test_italic_monologue_thought():
    """Italic monologue with speaker attribution → thought (italic wins)."""
    text = 'Chapter 1\n\n*I can\'t lose here,* Lin Feng thought.'
    dialogue, inv = run_full_pipeline(text)
    thoughts = [d for d in dialogue if d.kind == "thought"]
    assert len(thoughts) >= 1
    assert thoughts[0].is_thought is True


def test_preserves_raw_text():
    """raw_text should contain the merged/normalized text."""
    text = (
        'Chapter 1\n\n'
        '"Wait," she yelled, "don\'t go!"'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert spoken[0].raw_text != spoken[0].attributed_line.cued_line.raw_line.text
    assert "Wait" in spoken[0].raw_text
    assert "don't go" in spoken[0].raw_text


def test_stripped_tag_preserved():
    """stripped_tag should contain the attribution tag text."""
    text = (
        'Chapter 1\n\n'
        'Lin Feng said, "Hello."'
    )
    dialogue, inv = run_full_pipeline(text)
    spoken = [d for d in dialogue if d.kind == "spoken"]
    assert spoken[0].stripped_tag is not None
    assert "Lin Feng" in spoken[0].stripped_tag
    assert "said" in spoken[0].stripped_tag.lower()


def test_rewritten_default_false():
    """rewritten should be False by default (D2 stub)."""
    text = 'Chapter 1\n\n"I will win," he said.'
    dialogue, inv = run_full_pipeline(text)
    for d in dialogue:
        assert d.rewritten is False


def test_config_thought_min_words():
    """thought_min_words config should affect classification."""
    # Default is 3 words
    text = 'Chapter 1\n\n*I win.*'  # 2 words
    dialogue, inv = run_full_pipeline(text)
    # With default config (3), this should be narration (emphasis)
    thoughts = [d for d in dialogue if d.kind == "thought"]
    # "*I win.*" has 2 words but ends with punctuation → thought
    # Actually ends with . so it IS a thought
    # Let's test *I win* (no punctuation)
    text2 = 'Chapter 1\n\n*I win*'
    dialogue2, inv2 = run_full_pipeline(text2)
    thoughts2 = [d for d in dialogue2 if d.kind == "thought"]
    # 2 words, no punctuation → narration with default config
    assert len(thoughts2) == 0

    # With thought_min_words=2
    custom_cfg = DialogueConfig(thought_min_words=2)
    prep = preprocess(text2, is_text=True)
    inv2 = build_inventory(prep, _light_char_cfg())
    beats = split_boundary(prep, BoundaryConfig())
    cues = annotate_cues(beats, inv2, CuesConfig(
        mention_linking=MentionLinkingConfig(
            min_match_score=3,
            context_weights=ContextWeights(
                quoted_dialogue=10, italic_thought=8, narration=3, scare_quote=-5, near_attribution_tag=5
            )
        ),
        setting=SettingConfig(),
        time=TimeConfig(),
        pov=POVConfig(),
    ))
    attributed = cues_to_attributed(cues, inv2, SpeakerConfig())
    dialogue3 = attributed_to_dialogue(attributed, custom_cfg)
    thoughts3 = [d for d in dialogue3 if d.kind == "thought"]
    assert len(thoughts3) >= 1


# --------------------------------------------------------------------------- #
# Integration Tests
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_rezero_chapter1():
    """Test on Re:Zero chapter 1."""
    import os
    path = "data/raw/rezero/rezero-part-1.txt"
    if not os.path.exists(path):
        pytest.skip(f"File not found: {path}")
    with open(path) as f:
        text = f.read()
    dialogue, inv = run_full_pipeline(text)
    assert len(dialogue) > 0
    kinds = set(d.kind for d in dialogue)
    assert "spoken" in kinds
    assert "narration" in kinds


@pytest.mark.slow
def test_antimemetics_chapter1():
    """Test on Antimemetics chapter 1."""
    import os
    path = "data/raw/antimemetics/1_novel.html"
    if not os.path.exists(path):
        pytest.skip(f"File not found: {path}")
    with open(path) as f:
        text = f.read()
    dialogue, inv = run_full_pipeline(text)
    assert len(dialogue) > 0
    kinds = set(d.kind for d in dialogue)
    assert "spoken" in kinds


# --------------------------------------------------------------------------- #
# Config Tests
# --------------------------------------------------------------------------- #

def test_dialogue_config_defaults():
    """Test DialogueConfig defaults."""
    cfg = DialogueConfig()
    assert cfg.classifier == "rules"
    assert cfg.confidence_threshold == 0.7
    assert cfg.llm_fallback is False
    assert cfg.llm_model == "gpt-4o-mini"
    assert cfg.merge_adjacent_same_speaker is True
    assert cfg.thought_min_words == 3


def test_dialogue_config_from_yaml():
    """Test loading DialogueConfig from YAML."""
    cfg = load_config("configs/pipeline1_light.yaml")
    assert cfg.dialogue.classifier == "rules"
    assert cfg.dialogue.merge_adjacent_same_speaker is True
    assert cfg.dialogue.thought_min_words == 3


def test_dialogue_config_override():
    """Test DialogueConfig with custom values."""
    cfg = DialogueConfig(classifier="bart_zeroshot", thought_min_words=2)
    assert cfg.classifier == "bart_zeroshot"
    assert cfg.thought_min_words == 2


# --------------------------------------------------------------------------- #
# Narrator / First-Person Tests
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_first_person_narrator_spoken_and_thought():
    """First-person narrator: spoken lines and thoughts classified correctly."""
    text = (
        "Chapter 1\n\n"
        "*I must not fail,* I thought.\n\n"
        "The wind blew. *It's too strong,* I realized.\n\n"
        "The elder appeared. \"Good,\" he replied."
        "Lin Feng walked down the path. My heart raced.\n\n"
        "\"I will win,\" Lin Feng said.\n\n"
    )
    dialogue, inv = run_full_pipeline(text, char_cfg=CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))

    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    assert narrator_id is not None

    # Check narrator's spoken lines (use attributed_line.speaker_id)
    narrator_spoken = [d for d in dialogue if d.attributed_line.speaker_id == narrator_id and d.kind == "spoken"]
    assert len(narrator_spoken) >= 1

    # Check thought lines exist (italic, unquoted) - thoughts don't have speaker_id
    narrator_thoughts = [d for d in dialogue if d.kind == "thought"]
    assert len(narrator_thoughts) >= 1  # At least some thoughts

    # Check other character's spoken lines
    elder_spoken = [d for d in dialogue if d.kind == "spoken" and d.attributed_line.speaker_id != narrator_id]
    assert len(elder_spoken) >= 1


@pytest.mark.slow
def test_first_person_narrator_italic_classified_as_thought():
    """First-person narrator's italic lines become thoughts (not narration)."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng stood in the courtyard. *I will win.*\n\n"
        "The wind blew. *My destiny awaits.*\n\n"
        "He *really* hated losing."  # Emphasis, not thought
    )
    dialogue, inv = run_full_pipeline(text, char_cfg=CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))

    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    assert narrator_id is not None

    # First two italic lines should be thoughts (no speaker, long enough)
    thoughts = [d for d in dialogue if d.kind == "thought" and not d.attributed_line.speaker_id]
    assert len(thoughts) >= 2

    # Third italic is emphasis in narration (not first-person) - should be narration
    narration_emphasis = [d for d in dialogue if d.kind == "narration" and d.raw_text and "really" in d.raw_text]
    assert len(narration_emphasis) >= 1


@pytest.mark.slow
def test_first_person_narrator_stripped_tags():
    """First-person narrator's attribution tags stripped and preserved."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. My heart raced. I felt the wind.\n\n"
        "\"I will win,\" Lin Feng said.\n\n"
        "I drew my sword. \"I must press on,\" Lin Feng continued."
    )
    dialogue, inv = run_full_pipeline(text, char_cfg=CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    ))

    narrator_id = next((c.id for c in inv.characters if c.is_narrator), None)
    assert narrator_id is not None

    # Find narrator's spoken lines
    narrator_spoken = [d for d in dialogue if d.attributed_line.speaker_id == narrator_id and d.kind == "spoken"]
    assert len(narrator_spoken) >= 2

    # First line has tag "Lin Feng said" - should be stripped
    first_line = next(d for d in narrator_spoken if "I will win" in d.raw_text)
    assert first_line.stripped_tag is not None
    assert "Lin Feng" in first_line.stripped_tag
    # The tag should be the attribution part, not the dialogue content
    assert "said" in first_line.stripped_tag.lower()

    # Second line has tag "Lin Feng continued" - should be stripped
    second_line = next(d for d in narrator_spoken if "I must press on" in d.raw_text)
    assert second_line.stripped_tag is not None
    assert "Lin Feng" in second_line.stripped_tag
    assert "continued" in second_line.stripped_tag.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])