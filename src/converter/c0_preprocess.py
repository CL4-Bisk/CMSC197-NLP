"""Pipeline 1 v2, Stage 0: Preprocessing — clean, chapter-split, scene-break flags, drop log.

Input: raw text (file, folder of chapters, or raw string)
Output: PreprocessResult(chapters, drop_log) — merged corpus, no line splitting.
"""
from __future__ import annotations

import html as htmllib
import posixpath
import re
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

from src.converter.config import PreprocessConfig
from src.converter.constants import (
    DOC_BOUNDARY as _DOC_BOUNDARY,
    SCENE_BREAK_PATTERNS,
    CHAPTER_HEADING_PATTERNS,
)
from src.converter.models import Chapter, Paragraph, DropLogEntry, PreprocessResult


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# Scene breaks: repeated marker chars (3+), NOT single ellipsis ...
# Matches: ***   * * *   ---   ###   ~~~   ◆◆◆   ◇◇◇   +++   ===
# Does NOT match: ...   …   . . .   —
_SCENE_BREAK_RE = re.compile("|".join(SCENE_BREAK_PATTERNS))

# Promo detection: word boundaries + action context + length gate
# Must contain a promo keyword AS A WHOLE WORD, and either:
#   - be short (<= PROMO_MAX_LEN), OR
#   - contain a call-to-action verb (support, join, subscribe, follow, donate, pledge)
_PROMO_KEYWORDS = (
    r"patreon|ko[- ]?fi|buy ?me ?a ?coffee|novelupdates|wuxiaworld|webnovel|royal ?road"
    r"|discord(?:app)?\.?com|discord\.gg|discord\.me"
)
_PROMO_CTA_VERBS = r"support|join|subscribe|follow|donate|pledge|vote|rate|review"
_PROMO_RE = re.compile(
    rf"(?:^|\s)(?:{_PROMO_KEYWORDS})(?:\s|$)|(?:{_PROMO_CTA_VERBS}).*(?:{_PROMO_KEYWORDS})",
    re.I,
)
_PROMO_MAX_LEN = 200

# Whole-paragraph noise (author/translator notes, site boilerplate).
_NOISE_PATTERNS = [
    r"^[\[(]?\s*(?:translator'?s?|editor'?s?|author'?s?|proofreader'?s?)\s+notes?\b",
    r"^[\[(]?\s*note from (?:the )?(?:author|translator|editor)\b",
    r"^[\[(]?\s*(?:a/n|t/n|tl/n|tln|tn|tl|an|pr|ed)\s*[:：\])]",
    r"^(?:translator|editor|proofread(?:er)?|source|original author)\s*[:：]",
    r"^(?:translated|edited|proofread|proofreaded) by\b",
    r"^(?:previous|prev|next)\s+chapter\b",
    r"^next:\s+immemorial$",
    r"^tap again to scroll to the top!?$",
    r"^by qntm$",
    r"^all by qntm[.!]?$",
    r"^redesign$",
    r"^redesign legacy$",
    r"^\W*(?:prev(?:ious)?|next|index|toc|table of contents)\W*(?:\|\W*(?:prev(?:ious)?|next|index|toc|table of contents)\W*)*$",
    r"^(?:copyright\b|©)",
]

# Inline notes: [TN: ...]  (A/N: ...)
_INLINE_NOTE_RE = re.compile(r"[\[(]\s*(?:t/?n|a/?n|tl note|ed note)\s*[:：][^\])]*[\])]", re.I)

_NUM_WORDS = (
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)[\s-]?)?"
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
)
_SPECIAL_HEADING_RE = re.compile(
    r"^(?:prologue|epilogue|interlude|prelude|afterword|foreword|extra|side story|omake)\b"
    r"\s*(?:[:.\-–—]\s*.*)?$",
    re.I,
)
_CHAPTER_RE = re.compile("|".join(CHAPTER_HEADING_PATTERNS) + "|" + _SPECIAL_HEADING_RE.pattern, re.I)
_HEADING_MAX_LEN = 120
_SPECIAL_HEADING_RE = re.compile(
    r"^(?:prologue|epilogue|interlude|prelude|afterword|foreword|extra|side story|omake)\b"
    r"\s*(?:[:.\-–—]\s*.*)?$",
    re.I,
)
_HEADING_MAX_LEN = 120

# A blank line, but not the form feed used as a document boundary.
_BLANK_LINE_RE = re.compile(r"\n[^\S\f]*\n")


# --------------------------------------------------------------------------- #
# Step 1: Extract raw text
# --------------------------------------------------------------------------- #

def _read_text_file(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes
        best = from_bytes(data).best()
        return str(best) if best is not None else data.decode("latin-1")


def _html_fallback(raw_html: str) -> str:
    s = re.sub(r"(?is)<(script|style|nav|footer|header|noscript)\b.*?</\1>", " ", raw_html)
    s = re.sub(r"(?is)<(i|em)\b[^>]*>(.*?)</\1>", r"*\2*", s)
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(r"(?i)</(p|div|h[1-6]|li|blockquote)>", "\n\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    return htmllib.unescape(s)


def _convert_centered_symbols_to_scene_breaks(html: str) -> str:
    """Convert <p style="text-align: center;">*</p> and similar to scene break markers.

    Handles centered paragraphs containing only a symbol (*, ⁂, ※, etc.)
    which are used as scene breaks in some HTML sources (e.g., SCP Wiki).
    """
    # Pattern: <p style="text-align: center;">SYMBOL</p> where SYMBOL is a single decorative char
    # Also handle variations like text-align:center (no space), and other center indicators
    pattern = re.compile(
        r'(?i)<p\s+[^>]*text-align\s*:\s*center[^>]*>\s*'
        r'([*⁂※★✱✲✳◆◇•·])\s*'
        r'</p>'
    )
    # Replace with a proper scene break marker (3 asterisks)
    return pattern.sub(r'\n\n***\n\n', html)


def html_to_text(raw_html: str) -> str:
    # Check if this is Royal Road HTML (trafilatura extracts poorly from it)
    is_royal_road = "royalroad" in raw_html.lower() or "Royal Road" in raw_html

    # Convert centered symbol paragraphs to scene breaks BEFORE trafilatura/fallback
    raw_html = _convert_centered_symbols_to_scene_breaks(raw_html)

    if is_royal_road:
        # For Royal Road, use fallback parser with <hr> -> --- replacement
        # Trafilatura discards <hr> in sidebars/footers which RR uses for chapter breaks
        raw_html = re.sub(r"(?i)<hr\s*/?>", "\n\n---\n\n", raw_html)
        return _html_fallback(raw_html)

    # For other sites, try trafilatura with === replacement (preserved by trafilatura)
    raw_html = re.sub(r"(?i)<hr\s*/?>", "\n\n===\n\n", raw_html)
    try:
        import trafilatura
        out = trafilatura.extract(
            raw_html,
            output_format="markdown",
            include_formatting=True,
            include_comments=False,
            include_tables=False,
            include_images=False,
            include_links=False,
            favor_recall=True,
        )
    except ImportError:
        out = None
    return out if out and out.strip() else _html_fallback(raw_html)


def _epub_to_text(path: Path) -> str:
    docs: list[str] = []
    with zipfile.ZipFile(path) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        rootfile = container.find(".//{*}rootfile").get("full-path")
        opf = ET.fromstring(z.read(rootfile))
        base = posixpath.dirname(rootfile)
        manifest = {i.get("id"): i for i in opf.iterfind(".//{*}manifest/{*}item")}
        for ref in opf.iterfind(".//{*}spine/{*}itemref"):
            item = manifest.get(ref.get("idref"))
            if item is None or "html" not in (item.get("media-type") or ""):
                continue
            name = posixpath.normpath(posixpath.join(base, unquote(item.get("href"))))
            try:
                raw = z.read(name).decode("utf-8", errors="replace")
            except KeyError:
                continue
            text = html_to_text(raw)
            if text.strip():
                docs.append(text)
    return f"\n\n{_DOC_BOUNDARY}\n\n".join(docs)


def load_raw(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".html", ".htm", ".xhtml"}:
        return html_to_text(_read_text_file(path))
    if suffix == ".epub":
        return _epub_to_text(path)
    return _read_text_file(path)


_BOOK_SUFFIXES = {".txt", ".md", ".html", ".htm", ".xhtml", ".epub"}
_IGNORED_STEMS = {"readme", "license", "licence"}


def _natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name.lower())]


def book_files(novel_dir: str | Path) -> list[Path]:
    novel_dir = Path(novel_dir)
    files = [
        f
        for f in novel_dir.iterdir()
        if f.is_file()
        and not f.name.startswith(".")
        and f.suffix.lower() in _BOOK_SUFFIXES
        and f.stem.lower() not in _IGNORED_STEMS
    ]
    return sorted(files, key=lambda f: _natural_key(f.name))


def load_book(novel_dir: str | Path) -> str:
    files = book_files(novel_dir)
    if not files:
        raise ValueError(f"No readable chapter files in {novel_dir}")
    texts = [t for t in (load_raw(f) for f in files) if t.strip()]
    return f"\n\n{_DOC_BOUNDARY}{_DOC_BOUNDARY}\n\n".join(texts)


def load_source(path: str | Path) -> str:
    path = Path(path)
    return load_book(path) if path.is_dir() else load_raw(path)


# --------------------------------------------------------------------------- #
# Step 2: Clean + chapter split + drop log
# --------------------------------------------------------------------------- #

def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    text = text.replace(" ", " ").replace("\t", " ")
    text = re.sub(r"[ ]+\n", "\n", text)
    # Normalize escaped scene breaks (e.g., \*\*\* -> ***)
    text = re.sub(r"\\([\*\-\~\#\+\=\u203B\u2605\u2731\u2732\u2733])", r"\1", text)
    # Ensure scene breaks on their own line are separated by double newlines
    text = re.sub(r"\n([\*\-\~\#\+\=\u203B\u2605\u2731\u2732\u2733]{3,})\n", r"\n\n\1\n\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _strip_markdown(block: str) -> str:
    s = re.sub(r"(?m)^\s*(?:#{1,6}|>)\s*", "", block)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s, flags=re.S)
    s = re.sub(r"__(.+?)__", r"\1", s, flags=re.S)
    s = re.sub(r"(?m)^\s*[-+]\s+", "", s)
    return s


def _collapse(block: str) -> str:
    return re.sub(r"\s+", " ", block).strip()


def _is_noise(text: str, patterns: list[re.Pattern]) -> str | None:
    plain = text.replace("*", "").strip()
    if not plain:
        return "empty"
    for p in patterns:
        if p.search(plain):
            return p.pattern
    return None


def _is_scene_break_like(text: str) -> bool:
    """Check if a short paragraph with no alphanumeric chars is a scene break.

    Catches: ※ ※ ※, \* \* \*, decorative separators, etc.
    """
    plain = text.strip()
    # Must be short (<= 100 chars) and have no alphanumeric
    if len(plain) > 100:
        return False
    if any(c.isalnum() for c in plain):
        return False
    # Unescape HTML entities (e.g., &ast; -> *)
    import html as htmllib
    unescaped = htmllib.unescape(plain)
    # Also handle backslash-escaped characters (\* -> *)
    unescaped = re.sub(r"\\(.)", r"\1", unescaped)
    # Check against scene break patterns
    return bool(_SCENE_BREAK_RE.match(unescaped))


def _is_promo(text: str) -> str | None:
    plain = text.replace("*", "").strip()
    if not plain:
        return None
    match = _PROMO_RE.search(plain)
    if match:
        return _PROMO_RE.pattern
    return None


def _heading_of(plain: str, is_markdown_heading: bool, first_in_doc: bool) -> bool:
    if len(plain) > _HEADING_MAX_LEN:
        return False
    if _CHAPTER_RE.match(plain) or _SPECIAL_HEADING_RE.match(plain):
        return True
    return is_markdown_heading and first_in_doc


def _is_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > _HEADING_MAX_LEN:
        return False
    if s.startswith("#"):
        return True
    plain = s.replace("*", "")
    return bool(_CHAPTER_RE.match(plain) or _SPECIAL_HEADING_RE.match(plain))


def _blocks(text: str, single_newline: bool) -> list[str]:
    parts = _BLANK_LINE_RE.split(text)
    if single_newline:
        parts = [ln for part in parts for ln in part.split("\n")]
    out: list[str] = []
    for part in parts:
        lines = part.split("\n")
        while len(lines) > 1 and _is_heading_line(lines[0]):
            out.append(lines.pop(0))
        out.append("\n".join(lines))
    return out


def clean_and_split_chapters(text: str, cfg: PreprocessConfig | None = None) -> PreprocessResult:
    """Step 2. Clean noise, detect scene breaks, split into chapters. Returns chapters + drop_log."""
    cfg = cfg or PreprocessConfig()
    patterns = [re.compile(p, re.I) for p in (*_NOISE_PATTERNS, *cfg.extra_noise_patterns)]

    chapters: list[Chapter] = []
    drop_log: list[DropLogEntry] = []
    current: Chapter | None = None
    pending_break = False
    force_new = False
    seen_content = False
    para_counter = 0

    def start_chapter(title: str | None) -> Chapter:
        nonlocal current, para_counter
        if current is not None and not current.paragraphs:
            if title:
                current.title = title
            return current
        current = Chapter(index=len(chapters) + 1, title=title)
        chapters.append(current)
        para_counter = 0
        return current

    def log_drop(reason: str, text: str, pattern: str | None = None) -> None:
        drop_log.append(DropLogEntry(
            chapter=current.index if current else 1,
            paragraph=para_counter + 1,
            reason=reason,
            text_preview=text[:200],
            pattern_matched=pattern,
        ))

    for block in _blocks(_normalize(text), cfg.single_newline_paragraphs):
        if _DOC_BOUNDARY in block:
            force_new = True
            # Log doc_boundary if we have content before it
            if current is not None and current.paragraphs:
                log_drop("doc_boundary", _DOC_BOUNDARY)
            block = block.replace(_DOC_BOUNDARY, "").strip()
            if not block:
                continue

        if not block.strip():
            continue

        # Check for scene breaks on the raw block FIRST (before markdown stripping/noise checks)
        # This catches ※ ※ ※, \* \* \*, ===, ---, and other decorative separators
        block_stripped = block.strip()
        if _SCENE_BREAK_RE.match(block_stripped):
            pending_break = current is not None and bool(current.paragraphs)
            log_drop("scene_break", block_stripped, pattern=_SCENE_BREAK_RE.pattern)
            continue

        is_md_heading = block.lstrip().startswith("#")
        para = _collapse(_strip_markdown(block))
        para = re.sub(
            r"^(\*[^*]+\*|SCP-\d+)\s+by qntm[.!]?$",
            r"\1",
            para,
            flags=re.I,
        )

        if cfg.drop_noise:
            para = _collapse(_INLINE_NOTE_RE.sub(" ", para))

        if cfg.drop_noise:
            noise_pattern = _is_noise(para, patterns)
            if noise_pattern:
                log_drop("noise_pattern", para, pattern=noise_pattern)
                continue
            promo_pattern = _is_promo(para)
            if promo_pattern:
                log_drop("promo", para, pattern=promo_pattern)
                continue

        # Check for scene-break-like paragraphs (short, no alphanumeric, matches patterns)
        # This catches ※ ※ ※, \* \* \*, and other decorative separators missed by _SCENE_BREAK_RE
        # Note: this runs on the processed paragraph (after markdown stripping)
        if _is_scene_break_like(para):
            pending_break = current is not None and bool(current.paragraphs)
            log_drop("scene_break", para, pattern=_SCENE_BREAK_RE.pattern)
            continue

        if not para or not any(c.isalnum() for c in para):
            log_drop("empty", para)
            continue

        plain = para.replace("*", "").strip()
        if _heading_of(plain, is_md_heading, first_in_doc=not seen_content):
            start_chapter(plain)
            pending_break = False
            force_new = False
            seen_content = True
            continue
        seen_content = True

        if current is None or force_new:
            start_chapter(None)
            force_new = False

        para_counter += 1
        current.paragraphs.append(
            Paragraph(index=para_counter, text=para, scene_break_before=pending_break)
        )
        pending_break = False

    return PreprocessResult(chapters=[c for c in chapters if c.paragraphs], drop_log=drop_log)


# --------------------------------------------------------------------------- #
# Convenience: full Stage 0
# --------------------------------------------------------------------------- #

def preprocess(
    source: str | Path, cfg: PreprocessConfig | None = None, *, is_text: bool = False
) -> PreprocessResult:
    """Run Stage 0: load → clean → chapter split. Returns merged corpus + drop_log."""
    cfg = cfg or PreprocessConfig()
    text = str(source) if is_text else load_source(source)
    return clean_and_split_chapters(text, cfg)


if __name__ == "__main__":
    import sys
    result = preprocess(sys.argv[1])
    print(f"{len(result.chapters)} chapters, {sum(len(c.paragraphs) for c in result.chapters)} paragraphs")
    print(f"Drop log: {len(result.drop_log)} entries")
    for c in result.chapters:
        print(f"  Ch{c.index}: {c.title or '(untitled)'} — {len(c.paragraphs)} paras")
    for d in result.drop_log[:10]:
        print(f"  DROP ch{d.chapter} p{d.paragraph} [{d.reason}]: {d.text_preview}")