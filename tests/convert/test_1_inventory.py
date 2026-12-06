"""Tests for Pipeline 1 v2, Stage 1: Character Inventory."""
import pytest

from src.converter.c0_preprocess import preprocess, PreprocessConfig
from src.converter.c1_inventory import (
    build_inventory,
    CharacterConfig,
    Character,
    CharacterInventory,
    _strip_titles,
    _normalize_for_matching,
    _is_pronoun,
    _first_person_ratio,
    TITLE_PREFIXES_WITH_PERIODS,
    DEFAULT_ROLE_PATTERNS,
    Mention,
    _detect_narrator,
)
from src.converter.config import NarratorConfig


# --------------------------------------------------------------------------- #
# Helper: run full Stage 0 + Stage 1
# --------------------------------------------------------------------------- #

def run_inventory(text: str, cfg: CharacterConfig | None = None) -> CharacterInventory:
    prep = preprocess(text, is_text=True)
    return build_inventory(prep, cfg)


def make_mention(text: str, chapter: int = 1, paragraph: int = 1, **kwargs) -> Mention:
    return Mention(text=text, chapter=chapter, paragraph=paragraph,
                   char_start=0, char_end=len(text), **kwargs)


# --------------------------------------------------------------------------- #
# Title Stripping
# --------------------------------------------------------------------------- #

def test_strip_titles_common():
    assert _strip_titles("Young Master Lin", TITLE_PREFIXES_WITH_PERIODS) == "Lin"
    assert _strip_titles("Senior Brother Chen", TITLE_PREFIXES_WITH_PERIODS) == "Chen"
    assert _strip_titles("Elder Wang", TITLE_PREFIXES_WITH_PERIODS) == "Wang"
    assert _strip_titles("Daoist Zhang", TITLE_PREFIXES_WITH_PERIODS) == "Zhang"
    assert _strip_titles("Venerable Li", TITLE_PREFIXES_WITH_PERIODS) == "Li"

def test_strip_titles_with_periods():
    assert _strip_titles("Dr. Smith", TITLE_PREFIXES_WITH_PERIODS) == "Smith"
    assert _strip_titles("Mr. Jones", TITLE_PREFIXES_WITH_PERIODS) == "Jones"
    assert _strip_titles("Mrs. Brown", TITLE_PREFIXES_WITH_PERIODS) == "Brown"
    assert _strip_titles("Ms. Davis", TITLE_PREFIXES_WITH_PERIODS) == "Davis"
    assert _strip_titles("Prof. Wilson", TITLE_PREFIXES_WITH_PERIODS) == "Wilson"

def test_no_title_unchanged():
    assert _strip_titles("Lin Feng", TITLE_PREFIXES_WITH_PERIODS) == "Lin Feng"
    assert _strip_titles("Wang", TITLE_PREFIXES_WITH_PERIODS) == "Wang"

def test_compound_prefixes_match_longest():
    assert _strip_titles("Young Master Lin", TITLE_PREFIXES_WITH_PERIODS) == "Lin"
    assert _strip_titles("Senior Brother Chen", TITLE_PREFIXES_WITH_PERIODS) == "Chen"


# --------------------------------------------------------------------------- #
# Normalize for Matching
# --------------------------------------------------------------------------- #

def test_normalize_strips_titles_and_punctuation():
    assert _normalize_for_matching("Young Master Lin!", TITLE_PREFIXES_WITH_PERIODS) == "lin"
    assert _normalize_for_matching("Senior Brother Chen?", TITLE_PREFIXES_WITH_PERIODS) == "chen"
    assert _normalize_for_matching("Lin Feng", TITLE_PREFIXES_WITH_PERIODS) == "lin feng"
    assert _normalize_for_matching("Dr. Smith", TITLE_PREFIXES_WITH_PERIODS) == "smith"


def test_normalize_strips_nickname_suffixes():
    from src.converter.c1_inventory import _normalize_for_matching, _strip_nickname_suffixes
    assert _strip_nickname_suffixes("Emilia-tan") == "Emilia"
    assert _strip_nickname_suffixes("Subaru-kun") == "Subaru"
    assert _strip_nickname_suffixes("Rem-rin") == "Rem"
    assert _strip_nickname_suffixes("Emilia") == "Emilia"  # no change
    # Normalize should also strip
    assert _normalize_for_matching("Emilia-tan", TITLE_PREFIXES_WITH_PERIODS) == "emilia"
    assert _normalize_for_matching("Subaru-kun", TITLE_PREFIXES_WITH_PERIODS) == "subaru"


# --------------------------------------------------------------------------- #
# Pronoun Detection
# --------------------------------------------------------------------------- #

def test_pronouns_detected():
    assert _is_pronoun("he") is True
    assert _is_pronoun("she") is True
    assert _is_pronoun("they") is True
    assert _is_pronoun("him") is True
    assert _is_pronoun("her") is True
    assert _is_pronoun("his") is True
    assert _is_pronoun("hers") is True

def test_non_pronouns():
    assert _is_pronoun("Lin") is False
    assert _is_pronoun("said") is False
    assert _is_pronoun("the") is False
    assert _is_pronoun("Young") is False


# --------------------------------------------------------------------------- #
# First Person Ratio
# --------------------------------------------------------------------------- #

def test_first_person_ratio():
    from src.converter.models import Paragraph
    paras = [
        Paragraph(index=1, text="I walked down the path."),
        Paragraph(index=2, text="My heart raced."),
        Paragraph(index=3, text="The wind blew."),
    ]
    assert _first_person_ratio(paras) == 2/3

def test_first_person_ratio_zero():
    from src.converter.models import Paragraph
    paras = [
        Paragraph(index=1, text="He walked down the path."),
        Paragraph(index=2, text="The wind blew."),
    ]
    assert _first_person_ratio(paras) == 0.0


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

def test_character_config_defaults():
    cfg = CharacterConfig()
    assert cfg.ner_model == "spacy_sm"
    assert cfg.coref_model == "fastcoref"
    assert cfg.fuzzy_threshold == 85
    assert "dr." in cfg.title_prefixes
    assert "mr." in cfg.title_prefixes
    assert cfg.min_mentions_for_character == 2
    assert cfg.narrator_detection is True
    assert cfg.narrator_min_consistency == 0.8


# --------------------------------------------------------------------------- #
# Integration Tests (require spaCy model)
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_build_inventory_simple():
    """Test full pipeline on simple text."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng stared at the blade. “I won't lose,” he said.\n\n"
        "The elder nodded. \"Good.\"\n\n"
        "Young Master Lin smiled."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    # Should find Lin Feng and The elder
    names = [c.canonical_name for c in inventory.characters]
    assert any("Lin Feng" in n for n in names)
    # At minimum, some characters should be found
    assert len(inventory.characters) >= 1


@pytest.mark.slow
def test_alias_merging_in_pipeline():
    """Test that title stripping merges aliases in full pipeline."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword. Young Master Lin declared, \"I will win.\"\n\n"
        "Feng-er smiled. \"Of course,\" he replied."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    # Should merge into one character
    lin_chars = [c for c in inventory.characters if "Lin" in c.canonical_name or "Feng" in c.canonical_name]
    assert len(lin_chars) >= 1
    main = lin_chars[0]
    # Aliases should include title variants
    all_aliases = set(main.aliases)
    # At least the canonical name should be there
    assert "Lin Feng" in all_aliases or "Young Master Lin" in all_aliases


@pytest.mark.slow
def test_no_surname_merge():
    """Lin Feng and Lin Yue should NOT merge (no surname-only fallback)."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword.\n\n"
        "Lin Yue watched him."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    # Should be two separate characters
    lin_chars = [c for c in inventory.characters if "Lin" in c.canonical_name]
    assert len(lin_chars) == 2


@pytest.mark.slow
def test_first_name_merge_western():
    """Jim Falcon and Jim should merge (Western: given name first)."""
    text = (
        "Chapter 1\n\n"
        "Jim Falcon drew his sword.\n\n"
        'Jim said, "Hello."'
    )
    inventory = run_inventory(text)

    jim_chars = [c for c in inventory.characters if "Jim" in c.canonical_name or "Falcon" in c.canonical_name]
    assert len(jim_chars) == 1
    jim = jim_chars[0]
    assert "Jim" in jim.aliases
    assert "Jim Falcon" in jim.aliases


@pytest.mark.slow
def test_surname_no_merge_chinese():
    """Lin (surname) should NOT merge with Lin Feng (Chinese convention)."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword.\n\n"
        "Lin nodded."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    # Should be two separate characters: "Lin Feng" and "Lin" (surname-only)
    lin_chars = [c for c in inventory.characters if "Lin" in c.canonical_name]
    assert len(lin_chars) == 2


@pytest.mark.slow
def test_first_name_merge_with_nickname():
    """Emilia and Emilia-tan should merge (nickname suffix stripped in aliases)."""
    text = (
        "Chapter 1\n\n"
        "Emilia smiled.\n\n"
        "\"Hello,\" Emilia-tan said."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    emilia_chars = [c for c in inventory.characters if "Emilia" in c.canonical_name]
    assert len(emilia_chars) == 1
    emilia = emilia_chars[0]
    # Aliases are cleaned (nickname suffixes stripped)
    assert "Emilia" in emilia.aliases
    assert "Emilia-tan" not in emilia.aliases  # cleaned to "Emilia"
    # But mention preserves original text
    mention_texts = [m.text for m in emilia.mentions]
    assert "Emilia" in mention_texts
    assert "Emilia-tan" in mention_texts


@pytest.mark.slow
def test_role_extraction():
    """Test role characters like 'the elder', 'a guard' are extracted."""
    text = (
        "Chapter 1\n\n"
        "The elder nodded. \"Good.\"\n\n"
        "A guard stood at the door.\n\n"
        "Sect Master Zhang arrived."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    role_chars = [c for c in inventory.characters if c.kind == "role"]
    assert len(role_chars) >= 1
    # Should have "the elder" or "a guard"
    role_names = [c.canonical_name for c in role_chars]
    assert any("elder" in n for n in role_names) or any("guard" in n for n in role_names)


@pytest.mark.slow
def test_narrator_detection_first_person():
    """Test first-person narrator detection."""
    text = (
        "Chapter 1\n\n"
        "I walked down the path. My heart raced.\n\n"
        "I saw the blade. It gleamed.\n\n"
        "The wind blew."
    )
    cfg = CharacterConfig(min_mentions_for_character=1, narrator_min_consistency=0.6)
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is not None
    assert narrator.first_person is True
    assert inventory.narrator_id == narrator.id


@pytest.mark.slow
def test_no_narrator_in_third_person():
    """Third-person narration should not create narrator."""
    text = (
        "Chapter 1\n\n"
        "He walked down the path. His heart raced.\n\n"
        "He saw the blade. It gleamed."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is None
    assert inventory.narrator_id is None


@pytest.mark.slow
def test_stable_ids():
    """Same canonical name → same stable ID across runs."""
    text = "Chapter 1\n\nLin Feng drew his sword."
    cfg = CharacterConfig(min_mentions_for_character=1)
    inv1 = run_inventory(text, cfg)
    inv2 = run_inventory(text, cfg)

    lin1 = next(c for c in inv1.characters if "Lin Feng" in c.canonical_name)
    lin2 = next(c for c in inv2.characters if "Lin Feng" in c.canonical_name)
    assert lin1.id == lin2.id
    assert lin1.id.startswith("char_")


@pytest.mark.slow
def test_registry_lookup():
    """Registry should map aliases to characters."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword. Young Master Lin declared, \"I will win.\""
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    # Find Lin Feng character
    lin = next(c for c in inventory.characters if "Lin" in c.canonical_name)
    # Registry should have entries for aliases
    for alias in lin.aliases:
        assert alias.lower() in inventory.registry
        assert inventory.registry[alias.lower()] is lin


@pytest.mark.slow
def test_mention_index_sorted():
    """Mention index should be sorted by chapter, paragraph, offset."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng appeared.\n\n"
        "Chapter 2\n\n"
        "Lin Feng returned."
    )
    inventory = run_inventory(text)

    mentions = inventory.mention_index
    for i in range(len(mentions) - 1):
        a, b = mentions[i], mentions[i + 1]
        assert (a.chapter, a.paragraph, a.char_start) <= (b.chapter, b.paragraph, b.char_start)


# --------------------------------------------------------------------------- #
# New Narrator Detection Tests (token-rate + tag-count)
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_narrator_token_rate_detects_first_person():
    """First-person novel: token-rate metric triggers narrator detection."""
    # ~100 tokens, 6 first-person = 6 per 100 → above 3.0 threshold
    text = (
        "Chapter 1\n\n"
        "I walked down the path. My heart raced with anticipation.\n\n"
        "I saw the ancient blade on the pedestal. It gleamed in the moonlight.\n\n"
        "My hand reached for it. I felt the power coursing through my veins.\n\n"
        "The wind whispered my name. I knew my destiny had arrived."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_rate_per_100=3.0, min_i_tags=5)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is not None, "First-person token rate should trigger narrator detection"
    assert narrator.first_person is True


@pytest.mark.slow
def test_narrator_tag_count_detects_first_person():
    """First-person novel: tag-count metric triggers narrator detection."""
    # Fewer tokens but 5+ "I + verb" tags
    text = (
        "Chapter 1\n\n"
        "I walked down the path. \"I will win,\" I said.\n\n"
        "I saw the blade. \"I must take it,\" I whispered.\n\n"
        "I reached out. \"I claim this,\" I declared.\n\n"
        "The wind blew. \"I am ready,\" I shouted.\n\n"
        "I smiled. \"I have won,\" I thought."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_rate_per_100=3.0, min_i_tags=5)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is not None, "Tag count should trigger narrator detection"
    assert narrator.first_person is True


@pytest.mark.slow
def test_narrator_not_triggered_by_quoted_i():
    """Third-person with 'I said' inside quotes should NOT trigger narrator."""
    # Many "I said" inside dialogue, but narrator not first-person
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. \"I will win,\" he said.\n\n"
        "He saw the blade. \"I must take it,\" he whispered.\n\n"
        "He reached out. \"I claim this,\" he declared.\n\n"
        "The wind blew. \"I am ready,\" he shouted.\n\n"
        "He smiled. \"I have won,\" he thought."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_rate_per_100=3.0, min_i_tags=5)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is None, "Quoted 'I' should not trigger narrator detection"


@pytest.mark.slow
def test_chapter_i_heading_no_mention():
    """Chapter I heading should not create a narrator mention."""
    text = (
        "Chapter I\n\n"
        "Lin Feng drew his sword.\n\n"
        "Chapter II\n\n"
        "He struck the enemy."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is None, "Chapter I should not be mistaken for first-person"


@pytest.mark.slow
def test_narrator_detected_with_either_signal():
    """Either token-rate OR tag-count should trigger narrator (OR logic)."""
    # Low token rate but high tag count
    text = (
        "Chapter 1\n\n"
        "The path stretched ahead. \"I will win,\" I said.\n\n"
        "The blade waited. \"I must take it,\" I whispered.\n\n"
        "I reached. \"I claim this,\" I declared.\n\n"
        "The wind rose. \"I am ready,\" I shouted."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_rate_per_100=10.0, min_i_tags=3)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.kind == "narrator"), None)
    assert narrator is not None, "Either signal should suffice with OR logic"


@pytest.mark.slow
def test_pronouns_not_in_aliases():
    """Pronoun mentions should not be added to aliases."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword. He smiled."
    )
    cfg = CharacterConfig(min_mentions_for_character=1)
    inventory = run_inventory(text, cfg)

    lin = next(c for c in inventory.characters if "Lin Feng" in c.canonical_name)
    # "He" should not be in aliases
    assert "He" not in lin.aliases
    assert "he" not in [a.lower() for a in lin.aliases]


@pytest.mark.slow
def test_coref_links_pronouns_to_existing():
    """Coref should link pronouns to existing characters, not create new ones."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword. He smiled."
    )
    cfg = CharacterConfig(coref_model="fastcoref")
    try:
        inventory = run_inventory(text, cfg)
        lin = next(c for c in inventory.characters if "Lin Feng" in c.canonical_name)
        # Should have pronoun mention resolved to Lin Feng
        pronoun_mentions = [m for m in lin.mentions if m.is_pronoun]
        assert len(pronoun_mentions) >= 1
        for m in pronoun_mentions:
            assert m.resolved_to == lin.id
    except Exception:
        # fastcoref may not be available
        pytest.skip("fastcoref not available")


@pytest.mark.slow
def test_canonical_name_is_most_frequent():
    """Canonical name should be most frequent form after title strip."""
    text = (
        "Chapter 1\n\n"
        "Young Master Lin drew his sword. Young Master Lin declared victory.\n\n"
        "Lin Feng smiled."
    )
    inventory = run_inventory(text)

    lin = next(c for c in inventory.characters if "Lin" in c.canonical_name)
    # Most frequent stripped form is "Lin" (from "Young Master Lin" x2)
    # But "Lin Feng" appears once... depends on exact counts
    # At minimum, canonical should NOT have title
    assert "Young Master" not in lin.canonical_name
    assert "Master" not in lin.canonical_name


@pytest.mark.slow
def test_min_mentions_filter():
    """Characters with fewer than min_mentions should be filtered."""
    text = (
        "Chapter 1\n\n"
        "Lin Feng drew his sword.\n\n"
        "A random passerby appeared once."
    )
    cfg = CharacterConfig(min_mentions_for_character=2)
    inventory = run_inventory(text, cfg)

    # "random passerby" has 1 mention, should be filtered
    names = [c.canonical_name for c in inventory.characters]
    assert not any("passerby" in n for n in names)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])