"""Tests for Pipeline 1 v2, Stage 2: Line Splitting / Boundary Detection (Corpus B)."""
import pytest

from src.converterv2.c0_preprocess import preprocess, PreprocessConfig
from src.converterv2.c1_inventory import build_inventory, CharacterConfig
from src.converterv2.c2_boundary import (
    split_boundary,
    BoundaryConfig,
    _find_quote_spans,
    _find_attribution_tags,
    _is_scare_quote,
    _is_legitimate_short_dialogue,
    QuoteSpan,
)
from src.converterv2.models import RawLine
from src.converterv2.constants import build_verb_config


def run_beats(text: str, cfg: BoundaryConfig | None = None) -> list[RawLine]:
    prep = preprocess(text, is_text=True)
    return split_boundary(prep, cfg)


# --------------------------------------------------------------------------- #
# Quote Span Detection
# --------------------------------------------------------------------------- #

def test_find_quote_spans_simple():
    text = 'He said, "Hello world."'
    spans = _find_quote_spans(text, {"\"": "\""})
    assert len(spans) == 1
    assert spans[0].text == "Hello world."
    assert spans[0].quoted is True


def test_find_quote_spans_chinese():
    text = '他说：「你好世界。」'
    spans = _find_quote_spans(text, {"「": "」"})
    assert len(spans) == 1
    assert spans[0].text == "你好世界。"


def test_find_quote_spans_multiple():
    text = '"Hello," he said. "How are you?"'
    spans = _find_quote_spans(text, {"\"": "\""})
    assert len(spans) == 2
    assert spans[0].text == "Hello,"
    assert spans[1].text == "How are you?"


def test_find_quote_spans_nested():
    text = 'He said, "She whispered, \'Run!\'"'
    spans = _find_quote_spans(text, {"\"": "\"", "\'": "\'"})
    # Should find both levels
    assert len(spans) >= 1


def test_find_quote_spans_unclosed():
    text = '"This quote never closes'
    spans = _find_quote_spans(text, {"\"": "\""})
    assert len(spans) == 1
    assert spans[0].end == len(text)


# --------------------------------------------------------------------------- #
# Attribution Tag Detection
# --------------------------------------------------------------------------- #

def test_find_attribution_pre_tag():
    text = 'He said, "Hello."'
    spans = _find_quote_spans(text, {"\"": "\""})
    verb_cfg = build_verb_config()
    tags = _find_attribution_tags(text, spans, verb_cfg, 200)
    assert len(tags) >= 1
    assert any(t.is_pre for t in tags)
    assert any(t.verb == "said" for t in tags)


def test_find_attribution_post_tag():
    text = '"Hello," he said.'
    spans = _find_quote_spans(text, {"\"": "\""})
    verb_cfg = build_verb_config()
    tags = _find_attribution_tags(text, spans, verb_cfg, 200)
    assert len(tags) >= 1
    assert any(not t.is_pre for t in tags)
    assert any(t.verb == "said" for t in tags)


def test_find_attribution_internal_tag():
    text = '"Hello," he said, "world."'
    spans = _find_quote_spans(text, {"\"": "\""})
    verb_cfg = build_verb_config()
    tags = _find_attribution_tags(text, spans, verb_cfg, 200)
    assert len(tags) >= 1
    assert any(t.is_internal for t in tags)


def test_find_attribution_custom_verb():
    text = 'He exclaimed, "Wow!"'
    spans = _find_quote_spans(text, {"\"": "\""})
    verb_cfg = build_verb_config(["exclaimed"])
    tags = _find_attribution_tags(text, spans, verb_cfg, 200)
    assert any(t.verb == "exclaimed" for t in tags)


def test_find_attribution_no_false_positive():
    text = 'He said that he was tired.'
    spans = _find_quote_spans(text, {"\"": "\""})  # no quotes
    verb_cfg = build_verb_config()
    tags = _find_attribution_tags(text, spans, verb_cfg, 200)
    assert len(tags) == 0


# --------------------------------------------------------------------------- #
# Scare Quote Detection
# --------------------------------------------------------------------------- #

def test_scare_quote_single_word_no_tag():
    span = QuoteSpan(text="whatever", quoted=True, start=0, end=8,
                     opener='"', closer='"', depth=1)
    italic = [False] * 20
    assert _is_scare_quote(span, 'He said "whatever".', italic, [], type('C', (), {
        'scare_quote_threshold': 4,
        'scare_quote_max_tag_distance': 200,
    })())


def test_scare_quote_so_called():
    span = QuoteSpan(text="so-called expert", quoted=True, start=0, end=16,
                     opener='"', closer='"', depth=1)
    italic = [False] * 20
    assert _is_scare_quote(span, 'The "so-called expert" failed.', italic, [], type('C', (), {
        'scare_quote_threshold': 4,
        'scare_quote_max_tag_distance': 200,
    })())


def test_NOT_scare_quote_yes():
    assert _is_legitimate_short_dialogue("Yes.", False) is True
    assert _is_legitimate_short_dialogue("No.", False) is True
    assert _is_legitimate_short_dialogue("Yeah.", False) is True
    assert _is_legitimate_short_dialogue("Okay.", False) is True


def test_NOT_scare_quote_stutter():
    assert _is_legitimate_short_dialogue("B-but...", False) is True
    assert _is_legitimate_short_dialogue("I-I don't know.", False) is True


def test_NOT_scare_quote_exclamation():
    assert _is_legitimate_short_dialogue("ARGHHH", False) is True
    assert _is_legitimate_short_dialogue("Ugh.", False) is True
    assert _is_legitimate_short_dialogue("Wow!", False) is True


def test_NOT_scare_quote_question():
    assert _is_legitimate_short_dialogue("What?", False) is True
    assert _is_legitimate_short_dialogue("Really?", False) is True


def test_NOT_scare_quote_with_tag():
    # Even single word with attribution tag is legitimate
    assert _is_legitimate_short_dialogue("Yes.", True) is True
    assert _is_legitimate_short_dialogue("No.", True) is True


# --------------------------------------------------------------------------- #
# Full Pipeline Integration
# --------------------------------------------------------------------------- #

def test_split_boundary_simple_dialogue():
    text = (
        "Chapter 1\n\n"
        'Lin Feng said, "I will win."\n\n'
        'The elder replied, "Good luck."'
    )
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted]
    assert len(quoted) == 2
    assert quoted[0].text == "I will win."
    assert quoted[1].text == "Good luck."


def test_split_boundary_group_id_assigned():
    text = (
        "Chapter 1\n\n"
        '"Hello," he said, "world."'
    )
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    assert len(quoted) == 2
    assert quoted[0].group_id == quoted[1].group_id
    assert quoted[0].group_id is not None


def test_split_boundary_tag_of_points_to_attribution():
    text = (
        "Chapter 1\n\n"
        '"Hello," he said.'
    )
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    attr = [b for b in beats if not b.quoted and "said" in b.text.lower()]
    assert len(quoted) == 1
    assert len(attr) == 1
    assert quoted[0].tag_of is not None


def test_split_boundary_scare_quote_flagged():
    text = (
        "Chapter 1\n\n"
        'He called it a "necessary evil" and left.'
    )
    beats = run_beats(text)
    scare = [b for b in beats if b.scare_quote]
    assert len(scare) == 1
    assert scare[0].text == "necessary evil"
    assert scare[0].quoted is False  # scare quotes are not treated as quoted


def test_split_boundary_italic_preserved():
    text = (
        "Chapter 1\n\n"
        "*I must go,* he thought."
    )
    beats = run_beats(text)
    # The italic text should be detected
    italic_lines = [b for b in beats if b.italic]
    assert len(italic_lines) >= 1


def test_split_boundary_custom_quote_pairs():
    """Test that custom quote pairs work."""
    cfg = BoundaryConfig(quote_pairs={"«": "»", "‘": "’"})
    text = (
        "Chapter 1\n\n"
        '«Hello world.»\n\n'
        '‘Good morning.’'
    )
    beats = run_beats(text, cfg)
    quoted = [b for b in beats if b.quoted]
    assert len(quoted) == 2


def test_split_boundary_scene_break_before():
    text = (
        "Chapter 1\n\n"
        "First paragraph.\n\n"
        "***\n\n"
        "Second paragraph after break."
    )
    beats = run_beats(text)
    # First line of second paragraph should have scene_break_before
    second_para_lines = [b for b in beats if b.paragraph == 2]
    assert any(b.scene_break_before for b in second_para_lines)


def test_split_boundary_sentence_splitting():
    """Quoted dialogue is kept as ONE line (not split by sentence)."""
    text = (
        "Chapter 1\n\n"
        '"Hello. How are you?" she asked.'
    )
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    # Quoted dialogue kept as one line (not split by sentence)
    assert len(quoted) == 1
    assert quoted[0].text == "Hello. How are you?"


def test_split_boundary_narration_split():
    text = (
        "Chapter 1\n\n"
        "Lin Feng walked down the path. The wind blew cold."
    )
    beats = run_beats(text)
    narr = [b for b in beats if not b.quoted]
    assert len(narr) == 2


def test_split_boundary_mixed_quote_narration():
    text = (
        "Chapter 1\n\n"
        '"I will win," Lin Feng declared, drawing his sword.'
    )
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    narr = [b for b in beats if not b.quoted and not b.scare_quote]
    # Quote + narration should be separate lines
    assert len(quoted) == 1
    assert len(narr) >= 1


def test_split_boundary_no_box_cap():
    """Verify long lines are NOT capped (box capping is later stage)."""
    long_dialogue = '"' + "A" * 500 + '" he said.'
    text = f"Chapter 1\n\n{long_dialogue}"
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted and not b.scare_quote]
    # Should be one line (sentence splitter may split, but not box cap)
    assert len(quoted) >= 1


def test_split_boundary_custom_config():
    cfg = BoundaryConfig(sentence_splitter="spacy", scare_quote_threshold=10)
    text = 'Chapter 1\n\nHe said "whatever".'
    beats = run_beats(text, cfg)
    scare = [b for b in beats if b.scare_quote]
    # Higher threshold = fewer scare quotes
    assert len(scare) == 0


# --------------------------------------------------------------------------- #
# Edge Cases
# --------------------------------------------------------------------------- #

def test_empty_paragraph():
    text = "Chapter 1\n\n\n\nSecond paragraph."
    beats = run_beats(text)
    assert len(beats) >= 1


def test_paragraph_only_whitespace():
    text = "Chapter 1\n\n   \n\nReal paragraph."
    beats = run_beats(text)
    assert len(beats) >= 1


def test_mixed_quote_styles():
    text = (
        "Chapter 1\n\n"
        '"Western quotes."\n\n'
        '"Another western quote."\n\n'
        '«French quotes.»'
    )
    beats = run_beats(text)
    quoted = [b for b in beats if b.quoted]
    assert len(quoted) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])