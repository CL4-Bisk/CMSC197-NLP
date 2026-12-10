"""Tests for Pipeline 1 v2, Stage 0: Preprocessing."""
import zipfile
import pytest

from src.converter.config import PreprocessConfig
from src.converter.models import Chapter, Paragraph, DropLogEntry, PreprocessResult
from src.converter.c0_preprocess import (
    book_files,
    load_book,
    load_raw,
    preprocess,
    clean_and_split_chapters,
)


def run(text: str, cfg: PreprocessConfig | None = None) -> PreprocessResult:
    return preprocess(text, cfg, is_text=True)


def texts(paragraphs: list[Paragraph]) -> list[str]:
    return [p.text for p in paragraphs]


# --------------------------------------------------------------------------- #
# Step 1: load_raw / load_book
# --------------------------------------------------------------------------- #

def test_load_txt_utf8_bom(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("﻿Hello “world”".encode("utf-8"))
    assert load_raw(p) == "Hello “world”"


def test_load_txt_non_utf8_does_not_crash(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes("caf\xe9 au lait, s'il vous pla\xeet".encode("cp1252"))
    assert "caf" in load_raw(p)


def test_load_html_keeps_body_text(tmp_path):
    p = tmp_path / "a.html"
    p.write_text(
        "<html><body><nav>Home | About</nav><article>"
        "<h1>Chapter 1</h1>"
        "<p>Lin Feng drew his sword and stepped into the clearing, where the wind was cold.</p>"
        "<p>He said nothing for a long time, watching the trees move above him.</p>"
        "</article></body></html>",
        encoding="utf-8",
    )
    out = load_raw(p)
    assert "Lin Feng drew his sword" in out


def test_load_epub_reads_spine_in_order(tmp_path):
    p = tmp_path / "book.epub"
    chapter = "<html><body><h1>{t}</h1><p>{body}</p></body></html>"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        z.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf">'
            "<manifest>"
            '<item id="b" href="b.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="a" href="a.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="css" href="s.css" media-type="text/css"/>'
            "</manifest>"
            '<spine><itemref idref="a"/><itemref idref="b"/></spine></package>',
        )
        z.writestr("OEBPS/a.xhtml", chapter.format(t="Chapter 1", body="First chapter text here."))
        z.writestr("OEBPS/b.xhtml", chapter.format(t="Chapter 2", body="Second chapter text here."))
    out = load_raw(p)
    assert out.index("First chapter") < out.index("Second chapter")
    result = run(out)
    assert len(result.chapters) == 2


def test_book_files_natural_order_and_ignores_everything_else(tmp_path):
    (tmp_path / "chapter_10.txt").write_text("ten")
    (tmp_path / "chapter_2.txt").write_text("two")
    (tmp_path / "chapter_1.txt").write_text("one")
    (tmp_path / "README.txt").write_text("about this novel")
    (tmp_path / "cover.jpg").write_text("not text")
    (tmp_path / "notes.json").write_text("{}")
    (tmp_path / ".hidden.txt").write_text("secret")
    (tmp_path / "extras").mkdir()
    (tmp_path / "extras" / "chapter_0.txt").write_text("nested")
    assert [f.name for f in book_files(tmp_path)] == ["chapter_1.txt", "chapter_2.txt", "chapter_10.txt"]


def test_load_book_joins_files_with_boundary(tmp_path):
    (tmp_path / "001.txt").write_text("First file.")
    (tmp_path / "002.txt").write_text("Second file.")
    out = load_book(tmp_path)
    assert out.index("First file.") < out.index("Second file.")
    assert "\f\f" in out


def test_each_file_is_a_chapter_even_without_headings(tmp_path):
    (tmp_path / "001.txt").write_text("Alpha.\n\nBeta.")
    (tmp_path / "002.txt").write_text("Gamma.")
    result = preprocess(tmp_path)
    assert [len(c.paragraphs) for c in result.chapters] == [2, 1]


def test_file_heading_is_used_and_not_duplicated(tmp_path):
    (tmp_path / "001.txt").write_text("Chapter 1: Start\n\nAlpha.")
    (tmp_path / "002.txt").write_text("Chapter 2: Next\n\nBeta.")
    result = preprocess(tmp_path)
    assert [c.title for c in result.chapters] == ["Chapter 1: Start", "Chapter 2: Next"]


def test_load_book_skips_empty_files(tmp_path):
    (tmp_path / "001.txt").write_text("Alpha.")
    (tmp_path / "002.txt").write_text("   \n")
    (tmp_path / "003.txt").write_text("Gamma.")
    result = preprocess(tmp_path)
    assert len(result.chapters) == 2


def test_load_book_empty_folder_raises(tmp_path):
    (tmp_path / "cover.jpg").write_text("x")
    (tmp_path / "README.txt").write_text("y")
    with pytest.raises(ValueError):
        load_book(tmp_path)


def test_preprocess_accepts_single_file_path(tmp_path):
    f = tmp_path / "book.txt"
    f.write_text("Chapter 1\n\nHello there.", encoding="utf-8")
    result = preprocess(f)
    assert len(result.chapters) == 1 and texts(result.chapters[0].paragraphs) == ["Hello there."]


# --------------------------------------------------------------------------- #
# Step 2: Cleaning + Chapter Split + Drop Log
# --------------------------------------------------------------------------- #

def test_invisible_chars_and_nbsp_removed():
    result = run("Hello​ world.﻿")
    assert texts(result.chapters[0].paragraphs) == ["Hello world."]


def test_crlf_and_hard_wrap_joined_into_one_paragraph():
    result = run("Line one\r\nline two\r\n\r\nSecond paragraph.")
    assert texts(result.chapters[0].paragraphs) == ["Line one line two", "Second paragraph."]


@pytest.mark.parametrize(
    "noise, expected_reason",
    [
        ("A/N: please review", "noise_pattern"),
        ("[TN: this is a pun]", "noise_pattern"),
        ("Translator's note: see glossary", "noise_pattern"),
        ("Translated by SomeGroup", "noise_pattern"),
        ("Editor: Someone", "noise_pattern"),
        ("Previous Chapter | Next Chapter", "noise_pattern"),
        ("Next: Immemorial", "noise_pattern"),
        ("by qntm", "noise_pattern"),
        ("Tap again to scroll to the top!", "noise_pattern"),
        ("Redesign **", "noise_pattern"),
        ("Redesign Legacy", "noise_pattern"),
        ("All by qntm.", "noise_pattern"),
        ("Support me on Patreon for more chapters!", "promo"),
        ("© 2024 Some Author", "noise_pattern"),
    ],
)
def test_noise_paragraphs_dropped_and_logged(noise, expected_reason):
    result = run(f"The sword fell.\n\n{noise}\n\nHe turned away.")
    assert texts(result.chapters[0].paragraphs) == ["The sword fell.", "He turned away."]
    assert any(d.reason == expected_reason for d in result.drop_log)


def test_inline_note_removed():
    result = run("He ate the dumpling [TN: a pun on wealth] quickly.")
    assert texts(result.chapters[0].paragraphs) == ["He ate the dumpling quickly."]


def test_prose_starting_with_an_is_not_noise():
    result = run("An old man sat by the road.\n\nTranslator was his job title, she said.")
    assert len(result.chapters[0].paragraphs) == 2


def test_short_by_phrase_is_not_removed_as_a_byline():
    result = run("By morning, the road was empty.")
    assert texts(result.chapters[0].paragraphs) == ["By morning, the road was empty."]


@pytest.mark.parametrize("byline", ["*Novel title* by qntm", "SCP-2256 by qntm"])
def test_title_byline_is_removed_without_losing_title(byline):
    result = run(byline)
    assert texts(result.chapters[0].paragraphs) == [byline.rsplit(" by qntm", 1)[0]]


def test_long_paragraph_mentioning_promo_word_kept():
    prose = "He joined the Discord of fighters, " + "and trained every single day " * 10 + "until dawn."
    assert len(prose) > 200
    result = run(prose)
    assert len(result.chapters[0].paragraphs) == 1


def test_extra_noise_patterns():
    cfg = PreprocessConfig(extra_noise_patterns=(r"^enjoy the chapter",))
    result = run("Enjoy the chapter!\n\nHe ran.", cfg)
    assert texts(result.chapters[0].paragraphs) == ["He ran."]
    assert any(d.reason == "noise_pattern" for d in result.drop_log)


def test_drop_noise_can_be_disabled():
    cfg = PreprocessConfig(drop_noise=False)
    result = run("A/N: hello\n\nHe ran.", cfg)
    assert len(result.chapters[0].paragraphs) == 2


def test_markdown_bold_and_bullets_stripped_italics_kept():
    result = run("He was **very** angry.\n\n- a bullet\n\nShe *knew* it.")
    assert texts(result.chapters[0].paragraphs) == [
        "He was very angry.",
        "a bullet",
        "She *knew* it.",
    ]


# --------------------------------------------------------------------------- #
# Scene Breaks
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("brk", ["***", "* * *", "---", "◆◇◆", "~ ~ ~", "###", "+++", "==="])
def test_scene_break_flag(brk):
    result = run(f"Before the break.\n\n{brk}\n\nAfter the break.")
    paras = result.chapters[0].paragraphs
    assert len(paras) == 2
    assert paras[0].scene_break_before is False
    assert paras[1].scene_break_before is True
    assert any(d.reason == "scene_break" for d in result.drop_log)


def test_scene_break_before_first_paragraph_ignored():
    result = run("***\n\nFirst paragraph.")
    assert result.chapters[0].paragraphs[0].scene_break_before is False


def test_scene_break_not_triggered_by_ellipsis():
    """Single ... or … should NOT be a scene break.

    With blank lines around it, ellipsis becomes a paragraph separator (not a scene break).
    """
    for brk in ["...", "…", ". . .", " . . . "]:
        result = run(f"Before.\n\n{brk}\n\nAfter.")
        # Should be 2 paragraphs (ellipsis is not a scene break, just text)
        assert len(result.chapters[0].paragraphs) == 2
        assert "Before." in result.chapters[0].paragraphs[0].text
        assert "After." in result.chapters[0].paragraphs[1].text
        # No scene_break in drop_log
        assert not any(d.reason == "scene_break" for d in result.drop_log)


# --------------------------------------------------------------------------- #
# Regression Tests for Scene Break Fixes
# --------------------------------------------------------------------------- #

def test_scene_break_unicode_bullet():
    """Unicode bullet (※ ※ ※) should be detected as scene break."""
    result = run("Before.\n\n※ ※ ※\n\nAfter.")
    assert len(result.chapters[0].paragraphs) == 2
    assert result.chapters[0].paragraphs[1].scene_break_before is True
    assert any(d.reason == "scene_break" for d in result.drop_log)


def test_scene_break_escaped_asterisks():
    """Backslash-escaped asterisks (\* \* \*) should be detected as scene break."""
    result = run("Before.\n\n\* \* \*\n\nAfter.")
    assert len(result.chapters[0].paragraphs) == 2
    assert result.chapters[0].paragraphs[1].scene_break_before is True
    assert any(d.reason == "scene_break" for d in result.drop_log)


def test_html_hr_becomes_scene_break():
    """HTML <hr> tags should become scene breaks."""
    from src.converter.c0_preprocess import html_to_text, clean_and_split_chapters
    html = "<p>Before.</p><hr/><p>After.</p>"
    text = html_to_text(html)
    result = clean_and_split_chapters(text)
    assert len(result.chapters[0].paragraphs) == 2
    assert result.chapters[0].paragraphs[1].scene_break_before is True
    assert any(d.reason == "scene_break" for d in result.drop_log)


def test_scene_break_at_end_of_text_has_no_following_paragraph():
    """A scene break at the very end of the text has no following paragraph to mark.

    The drop_log records the scene break, but scene_break_before can only be set
    on a paragraph that actually exists after the break.
    """
    result = run("Before.\n\n***\n\nMiddle.\n\n***")  # Scene break at end
    # Two paragraphs: "Before." and "Middle."
    assert len(result.chapters[0].paragraphs) == 2
    # Only the second paragraph has scene_break_before=True (after first ***)
    assert result.chapters[0].paragraphs[0].scene_break_before is False
    assert result.chapters[0].paragraphs[1].scene_break_before is True
    # But drop_log has TWO scene_break entries (one for each ***)
    assert sum(1 for d in result.drop_log if d.reason == "scene_break") == 2


# --------------------------------------------------------------------------- #
# Chapter Headings
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "heading",
    [
        "Chapter 12: The Duel",
        "Chapter 12",
        "CHAPTER XII - The Duel",
        "Chapter Twelve",
        "Ch. 12 The Duel",
        "Episode 3",
        "# Chapter 7",
        "Prologue",
        "Epilogue: After",
    ],
)
def test_chapter_headings_detected(heading):
    result = run(f"Intro text before.\n\n{heading}\n\nBody text after.")
    assert len(result.chapters) == 2
    assert result.chapters[1].index == 2
    assert result.chapters[1].paragraphs[0].text == "Body text after."


def test_chapter_title_kept_and_indices_are_one_based():
    result = run("Chapter 1: Start\n\nA.\n\nChapter 2: Next\n\nB.")
    assert [c.index for c in result.chapters] == [1, 2]
    assert [c.title for c in result.chapters] == ["Chapter 1: Start", "Chapter 2: Next"]
    assert [p.index for p in result.chapters[0].paragraphs] == [1]


def test_no_headings_gives_single_untitled_chapter():
    result = run("One.\n\nTwo.\n\nThree.")
    assert len(result.chapters) == 1
    assert result.chapters[0].title is None
    assert [p.index for p in result.chapters[0].paragraphs] == [1, 2, 3]


def test_prose_sentence_starting_with_chapter_is_not_a_heading():
    long = "Chapter after chapter he read, and the pages turned while the rain kept falling on the roof " * 2
    result = run(f"Start.\n\n{long.strip()}")
    assert len(result.chapters) == 1


def test_duplicate_heading_does_not_create_empty_chapter():
    result = run("# Chapter 1: Start\n\nChapter 1: Start\n\nBody.")
    assert len(result.chapters) == 1
    assert result.chapters[0].title == "Chapter 1: Start"


def test_markdown_heading_first_in_doc_becomes_title():
    result = run("# The Wandering Sword\n\nBody text here.")
    assert result.chapters[0].title == "The Wandering Sword"


def test_markdown_heading_later_is_not_a_chapter():
    result = run("Chapter 1\n\nBody.\n\n## A subtitle\n\nMore body.")
    assert len(result.chapters) == 1


def test_heading_directly_followed_by_text_without_blank_line():
    result = run("Chapter 1\nHe ran.\n\nShe hid.")
    assert result.chapters[0].title == "Chapter 1"
    assert texts(result.chapters[0].paragraphs) == ["He ran.", "She hid."]


def test_markdown_heading_directly_followed_by_text():
    result = run("# Chapter 1\nFirst text.\n\n\f\f\n\n# Chapter 2\nSecond text.")
    assert [c.title for c in result.chapters] == ["Chapter 1", "Chapter 2"]
    assert texts(result.chapters[1].paragraphs) == ["Second text."]


def test_document_boundary_starts_new_chapter_without_headings():
    result = run("First doc.\n\n\f\f\n\nSecond doc.")
    assert len(result.chapters) == 2
    assert result.chapters[1].paragraphs[0].text == "Second doc."
    assert any(d.reason == "doc_boundary" for d in result.drop_log)


def test_empty_input_gives_nothing():
    result = run("")
    assert result.chapters == [] and result.drop_log == []


def test_single_newline_paragraphs_flag():
    text = "First paragraph.\nSecond paragraph.\nThird paragraph."
    default = run(text)
    assert len(default.chapters[0].paragraphs) == 1
    cfg = PreprocessConfig(single_newline_paragraphs=True)
    single = run(text, cfg)
    assert len(single.chapters[0].paragraphs) == 3


def test_single_newline_mode_still_finds_headings():
    cfg = PreprocessConfig(single_newline_paragraphs=True)
    result = run("Chapter 1\nHe ran.\nChapter 2\nShe hid.", cfg)
    assert len(result.chapters) == 2


# --------------------------------------------------------------------------- #
# Promo Regex Fixes
# --------------------------------------------------------------------------- #

def test_promo_regex_not_triggered_by_join_our_in_prose():
    """'Join our sect!' should NOT be flagged as promo."""
    result = run('"Join our sect!" the elder shouted.')
    assert len(result.chapters[0].paragraphs) == 1
    assert "Join our sect!" in result.chapters[0].paragraphs[0].text
    assert not any(d.reason == "promo" for d in result.drop_log)


def test_promo_regex_not_triggered_by_discord_in_prose():
    """'The discord between the clans grew.' should NOT be flagged."""
    result = run("The discord between the clans grew.")
    assert len(result.chapters[0].paragraphs) == 1
    assert "discord" in result.chapters[0].paragraphs[0].text.lower()
    assert not any(d.reason == "promo" for d in result.drop_log)


def test_promo_regex_catches_actual_promo():
    """Actual promo lines should still be caught."""
    result = run("Support me on Patreon!\n\nHe ran.")
    assert texts(result.chapters[0].paragraphs) == ["He ran."]
    assert any(d.reason == "promo" for d in result.drop_log)


def test_promo_regex_catches_ko_fi():
    result = run("Buy me a coffee at ko-fi.com\n\nHe ran.")
    assert texts(result.chapters[0].paragraphs) == ["He ran."]


def test_promo_regex_catches_discord_invite():
    result = run("Join our discord.gg/abc123\n\nHe ran.")
    assert texts(result.chapters[0].paragraphs) == ["He ran."]


# --------------------------------------------------------------------------- #
# Title Prefix Stripping (for later stages, but test concept here)
# --------------------------------------------------------------------------- #

def test_title_prefixes_include_periods():
    """Dr., Mr., Mrs., Ms., Prof. should be in title prefixes."""
    from src.converter.config import TITLE_PREFIXES_WITH_PERIODS
    assert "dr." in TITLE_PREFIXES_WITH_PERIODS
    assert "mr." in TITLE_PREFIXES_WITH_PERIODS
    assert "mrs." in TITLE_PREFIXES_WITH_PERIODS
    assert "ms." in TITLE_PREFIXES_WITH_PERIODS
    assert "prof." in TITLE_PREFIXES_WITH_PERIODS


# --------------------------------------------------------------------------- #
# Drop Log Structure
# --------------------------------------------------------------------------- #

def test_drop_log_has_correct_fields():
    result = run("A/N: note\n\nHe ran.")
    assert len(result.drop_log) == 1
    entry = result.drop_log[0]
    assert isinstance(entry, DropLogEntry)
    assert entry.chapter == 1
    assert entry.paragraph == 1
    assert entry.reason == "noise_pattern"
    assert entry.text_preview == "A/N: note"
    assert entry.pattern_matched is not None


def test_drop_log_tracks_paragraph_indices_per_chapter():
    result = run("Chapter 1\n\nA/N: note\n\nBody.\n\nChapter 2\n\nA/N: another\n\nMore.")
    drops = [d for d in result.drop_log if d.reason == "noise_pattern"]
    assert len(drops) == 2
    assert drops[0].chapter == 1
    assert drops[1].chapter == 2


# --------------------------------------------------------------------------- #
# End-to-End Sample
# --------------------------------------------------------------------------- #

def test_end_to_end_sample():
    text = (
        "Translated by SomeGroup\n\n"
        "# Chapter 1: The Duel\n\n"
        "Lin Feng stared at the blade. “I won't lose,” he said.\n\n"
        "A/N: please support me on Patreon\n\n"
        "***\n\n"
        "*Why is my heart racing?*\n\n"
        "Chapter 2: Night\n\n"
        "「Hmm.」"
    )
    result = run(text)
    assert [c.title for c in result.chapters] == ["Chapter 1: The Duel", "Chapter 2: Night"]
    paras = result.chapters[0].paragraphs + result.chapters[1].paragraphs
    para_texts = [p.text for p in paras]
    # In Stage 0, quote + attribution stay in ONE paragraph (split in Stage 2)
    assert any("Lin Feng stared at the blade." in p and "I won't lose" in p for p in para_texts)
    # *...* preserved in Stage 0 (stripped in later stages)
    assert "*Why is my heart racing?*" in para_texts
    assert "「Hmm.」" in para_texts
    # Drop log
    reasons = [d.reason for d in result.drop_log]
    assert "noise_pattern" in reasons  # Translated by
    assert "noise_pattern" in reasons  # A/N
    assert "scene_break" in reasons    # ***


if __name__ == "__main__":
    pytest.main([__file__, "-v"])