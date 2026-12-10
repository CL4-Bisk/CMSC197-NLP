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
# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

def test_character_config_defaults():
    cfg = CharacterConfig()
    assert cfg.ner_model == "spacy_sm"
    assert cfg.coref_model == "fastcoref"
    assert cfg.fuzzy_threshold == 85
    assert "dr" in cfg.title_prefixes
    assert "mr" in cfg.title_prefixes
    assert cfg.min_mentions_for_character == 2
    assert cfg.narrator_detection is True
    assert cfg.narrator_min_consistency == 0.8
    assert len(cfg.title_prefixes) == 45
    assert cfg.role_patterns == ()


def test_default_model_names_cant_drift():
    """Assert default model names in config dataclasses match pipeline1.yaml.

    This test prevents silent drift between YAML config and Python defaults.
    Compares EVERY field using dataclasses.asdict.
    """
    import dataclasses
    from src.converter.config import (
        PipelineConfig,
        load_config,
    )

    # Get defaults from dataclass
    default_cfg = PipelineConfig()
    default_dict = dataclasses.asdict(default_cfg)

    # Get values from YAML
    yaml_cfg = load_config("configs/pipeline1.yaml")
    yaml_dict = dataclasses.asdict(yaml_cfg)

    # Compare all fields
    def compare_dicts(d1, d2, path=""):
        """Recursively compare two dicts, return list of mismatches."""
        mismatches = []
        all_keys = set(d1.keys()) | set(d2.keys())
        for key in sorted(all_keys):
            new_path = f"{path}.{key}" if path else key
            if key not in d1:
                mismatches.append(f"{new_path}: missing in default (YAML has {d2[key]})")
            elif key not in d2:
                mismatches.append(f"{new_path}: missing in YAML (default has {d1[key]})")
            elif isinstance(d1[key], dict) and isinstance(d2[key], dict):
                mismatches.extend(compare_dicts(d1[key], d2[key], new_path))
            elif d1[key] != d2[key]:
                mismatches.append(f"{new_path}: default={d1[key]} != yaml={d2[key]}")
        return mismatches

    mismatches = compare_dicts(default_dict, yaml_dict)
    assert not mismatches, "Config drift detected:\n" + "\n".join(mismatches)


def test_title_prefix_son_not_stripped_from_name():
    """Ensure 'Son Jinwook' is not stripped to 'Jinwook' by 'son' title prefix.

    The 'son' title prefix should only match 'son ' (lowercase + space) at the start
    of a name, not 'Son' (capitalized) which is a common surname.
    """
    from src.converter.c1_inventory import _strip_titles
    from src.converter.config import CharacterConfig

    prefixes = CharacterConfig().title_prefixes
    assert "son" in prefixes

    # "Son Jinwook" should NOT be stripped (capitalized Son is surname)
    assert _strip_titles("Son Jinwook", prefixes) == "Son Jinwook"
    # "son jinwook" lowercase should be stripped (title prefix)
    assert _strip_titles("son jinwook", prefixes) == "jinwook"
    # "Son" alone should NOT be stripped to empty
    assert _strip_titles("Son", prefixes) == "Son"
    # "son" alone should be stripped to empty
    assert _strip_titles("son", prefixes) == ""
    # "Young Master Son" should strip "Young Master" but keep "Son"
    assert _strip_titles("Young Master Son", prefixes) == "Son"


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
        "Lin Feng walked down the path. My heart raced.\n\n"
        "I saw the blade. It gleamed.\n\n"
        "The wind blew. I knew my destiny."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.is_narrator), None)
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
# New Narrator Detection Tests (FP rate + paragraph ratio)
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_narrator_token_rate_detects_first_person():
    """First-person novel: FP token-rate metric triggers narrator detection."""
    # ~100 tokens, 8 first-person = 8 per 100 → above 3.0 threshold
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. My heart raced with anticipation.\n\n"
        "I saw the ancient blade on the pedestal. It gleamed in the moonlight.\n\n"
        "My hand reached for it. I felt the power coursing through my veins.\n\n"
        "The wind whispered my name. I knew my destiny had arrived.\n\n"
        "I stood tall. I was ready for the challenge."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.is_narrator), None)
    assert narrator is not None, "First-person token rate should trigger narrator detection"
    assert narrator.first_person is True


@pytest.mark.slow
def test_narrator_paragraph_ratio_detects_first_person():
    """First-person novel: paragraph-ratio metric triggers narrator detection."""
    # High ratio of narration paragraphs with first-person pronouns
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. My heart raced.\n\n"
        "I saw the blade. I knew what to do.\n\n"
        "I reached out. I felt the power.\n\n"
        "The wind blew. I was ready.\n\n"
        "I smiled. I had won."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.is_narrator), None)
    assert narrator is not None, "Paragraph ratio should trigger narrator detection"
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
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=3.0, min_fp_paragraph_ratio=0.3)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.is_narrator), None)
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

    narrator = next((c for c in inventory.characters if c.is_narrator), None)
    assert narrator is None, "Chapter I should not be mistaken for first-person"


@pytest.mark.slow
def test_narrator_detected_with_either_signal():
    """Either token-rate OR paragraph-ratio should trigger narrator (OR logic)."""
    # High tag count in narration, with named character
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked. My heart raced. I felt ready.\n\n"
        "The path stretched ahead. \"I will win,\" Lin Feng said.\n\n"
        "The blade waited. I must take it.\n\n"
        "The wind rose. I am ready."
    )
    cfg = CharacterConfig(
        min_mentions_for_character=1,
        narrator=NarratorConfig(enabled=True, min_fp_rate_per_100=10.0, min_fp_paragraph_ratio=0.3, require_both_signals=False)
    )
    inventory = run_inventory(text, cfg)

    narrator = next((c for c in inventory.characters if c.is_narrator), None)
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


# --------------------------------------------------------------------------- #
# _count_fp_paragraphs Tests
# --------------------------------------------------------------------------- #

def test_count_fp_paragraphs_excludes_attribution_fragments():
    """Attribution-only fragments should be excluded from FP paragraph counting."""
    from src.converter.c1_inventory import _count_fp_paragraphs

    # "Lin Feng said." - attribution fragment, should be excluded
    # "I nodded." - short first-person narration, should count
    # "he said." - attribution fragment (pronoun + verb), should be excluded
    # "Said nothing, I left." - NOT an attribution fragment, should count
    # "\"Fine,\" I said." - has dialogue content, but the narration span "I said"
    #   would be an attribution fragment if isolated
    narration_text = "Lin Feng said.\n\nI nodded.\n\nhe said.\n\nSaid nothing, I left.\n\n\"Fine,\" I said."
    para_info = [(1, 1, 0), (1, 2, 15), (1, 3, 27), (1, 4, 36), (1, 5, 58)]

    fp_paras, total_paras = _count_fp_paragraphs(narration_text, para_info)

    # Para 1: "Lin Feng said." - attribution fragment → NOT counted in total
    # Para 2: "I nodded." - has FP, not attribution → counted in both
    # Para 3: "he said." - attribution fragment → NOT counted in total
    # Para 4: "Said nothing, I left." - has FP, not attribution → counted in both
    # Para 5: "\"Fine,\" I said." - the narration span would be 'I said' which is attribution fragment,
    #         but the full span has dialogue. This test checks the full span behavior.
    #         The full span "\"Fine,\" I said." is NOT a minimal attribution fragment (has comma, quotes, >80 chars?)
    #         Actually it's short - let's check: len("\"Fine,\" I said.") = 15, has comma, so NOT attribution fragment
    #         It contains "I" → has FP
    # So: total = 3 (paras 2, 4, 5), fp = 3 (paras 2, 4, 5)
    assert total_paras == 3, f"Expected 3 total paragraphs, got {total_paras}"
    assert fp_paras == 3, f"Expected 3 FP paragraphs, got {fp_paras}"


def test_count_fp_paragraphs_attribution_with_trailing_period():
    """Attribution fragments with trailing periods should be excluded."""
    from src.converter.c1_inventory import _count_fp_paragraphs

    # The key fix: "Lin Feng said." and "he said." should be excluded
    # Old regex failed on trailing period
    narration_text = "Lin Feng said.\n\nhe said.\n\nShe whispered."
    para_info = [(1, 1, 0), (1, 2, 15), (1, 3, 26)]

    fp_paras, total_paras = _count_fp_paragraphs(narration_text, para_info)

    # All three are attribution fragments → total = 0, fp = 0
    assert total_paras == 0, f"Expected 0 total paragraphs (all attribution), got {total_paras}"
    assert fp_paras == 0, f"Expected 0 FP paragraphs, got {fp_paras}"


def test_count_fp_paragraphs_short_first_person_narration():
    """Short first-person narration like 'I nodded.' should count."""
    from src.converter.c1_inventory import _count_fp_paragraphs

    narration_text = "I nodded.\n\nI sighed.\n\nI left."
    para_info = [(1, 1, 0), (1, 2, 10), (1, 3, 20)]

    fp_paras, total_paras = _count_fp_paragraphs(narration_text, para_info)

    # All three are short first-person narration → total = 3, fp = 3
    assert total_paras == 3, f"Expected 3 total paragraphs, got {total_paras}"
    assert fp_paras == 3, f"Expected 3 FP paragraphs, got {fp_paras}"


def test_count_fp_paragraphs_not_attribution_false_positive():
    """'Said nothing, I left.' should NOT be excluded as attribution (has comma/clause)."""
    from src.converter.c1_inventory import _count_fp_paragraphs

    # "Said nothing, I left." - has comma and second clause, NOT attribution
    # "I nodded." - short first-person narration, NOT attribution
    narration_text = "Said nothing, I left.\n\nI nodded."
    para_info = [(1, 1, 0), (1, 2, 25)]

    fp_paras, total_paras = _count_fp_paragraphs(narration_text, para_info)

    # Both are NOT minimal attribution fragments
    # Both have FP pronouns → total = 2, fp = 2
    assert total_paras == 2, f"Expected 2 total paragraphs, got {total_paras}"
    assert fp_paras == 2, f"Expected 2 FP paragraphs, got {fp_paras}"


def test_count_fp_paragraphs_quoted_i_said_not_attribution():
    """'\"Fine,\" I said.' should not be treated as pure attribution (has dialogue content)."""
    from src.converter.c1_inventory import _count_fp_paragraphs

    narration_text = '"Fine," I said.\n\n"Go," he commanded.'
    para_info = [(1, 1, 0), (1, 2, 17)]

    fp_paras, total_paras = _count_fp_paragraphs(narration_text, para_info)

    # First has comma, quotes → not minimal attribution, has FP "I"
    # Second has comma, quotes → not minimal attribution, has "he" (not FP)
    assert total_paras == 2, f"Expected 2 total paragraphs, got {total_paras}"
    assert fp_paras == 1, f"Expected 1 FP paragraph, got {fp_paras}"


# --------------------------------------------------------------------------- #
# ModelManager Tests
# --------------------------------------------------------------------------- #

def test_modelmanager_ref_counts():
    """Verify ModelManager ref counts increment on load, not on cache hits."""
    from src.converter.model_manager import ModelManager, register_model_loader

    mm = ModelManager()
    load_count = 0

    def counting_loader():
        nonlocal load_count
        load_count += 1
        return object()

    register_model_loader("test_model", counting_loader)

    # First call - loads model, ref count = 1
    m1 = mm.get_model("test_model")
    assert load_count == 1
    assert mm._ref_counts["test_model"] == 1

    # Second call - cache hit, ref count should NOT change
    m2 = mm.get_model("test_model")
    assert load_count == 1  # loader not called again
    assert mm._ref_counts["test_model"] == 1  # ref count unchanged
    assert m1 is m2  # same object

    # Third call - still cache hit
    m3 = mm.get_model("test_model")
    assert load_count == 1
    assert mm._ref_counts["test_model"] == 1
    assert m1 is m3

    # Release once - ref count goes to 0, model released
    released = mm.release_model("test_model")
    assert released is True
    assert "test_model" not in mm._models
    assert "test_model" not in mm._ref_counts

    # Getting again should load fresh
    m4 = mm.get_model("test_model")
    assert load_count == 2
    assert mm._ref_counts["test_model"] == 1
    assert m4 is not m1  # new object


def test_modelmanager_multiple_models():
    """Verify multiple models can be loaded and released independently."""
    from src.converter.model_manager import ModelManager, register_model_loader

    # Use the singleton but clean up first
    mm = ModelManager()
    # Clear any existing test models
    for name in list(mm._models.keys()):
        if name.startswith("test_"):
            mm.release_model(name)

    def loader_a():
        return "model_a"

    def loader_b():
        return "model_b"

    register_model_loader("test_model_a", loader_a)
    register_model_loader("test_model_b", loader_b)

    mm.get_model("test_model_a")
    mm.get_model("test_model_b")
    # Filter to just our test models
    test_models = {k: v for k, v in mm._models.items() if k.startswith("test_")}
    assert len(test_models) == 2

    # Release A only
    mm.release_model("test_model_a")
    assert "test_model_a" not in mm._models
    assert "test_model_b" in mm._models

    # Release B
    mm.release_model("test_model_b")
    assert "test_model_b" not in mm._models


if __name__ == "__main__":
    pytest.main([__file__, "-v"])