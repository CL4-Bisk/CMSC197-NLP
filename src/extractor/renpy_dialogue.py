"""Say-statement parsing for static Ren'Py extraction."""
from __future__ import annotations

import ast
import html
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class SayStatement:
    speaker: Optional[str]
    text: str
    line_offset: int
    attributes: tuple[str, ...] = ()
    is_extend: bool = False
    leading_space: bool = False
    trailing_space: bool = False
    speaker_is_name: bool = False


_STRING_OPEN = re.compile(r"(?i:(?:br|rb|fr|rf|r|u|b|f)?)(\"\"\"|'''|\"|')")
_ALT_TEXT_RE = re.compile(r"\{alt\}.*?\{/alt\}", re.IGNORECASE | re.DOTALL)
_RENPY_TEXT_TAG_RE = re.compile(r"\{(?:/?[A-Za-z][\w-]*|/|=)[^{}]*\}")
_HTML_TAG_RE = re.compile(r"<!--.*?-->|</?[A-Za-z][^>]*>", re.DOTALL)
_SAY_KEYWORDS = {
    "call", "default", "define", "elif", "else", "extend", "if", "init",
    "jump", "label", "menu", "pass", "play", "python", "queue", "return",
    "scene", "show", "hide", "stop", "voice", "with", "while",
}


def _string_at(text: str, start: int) -> Optional[tuple[str, int]]:
    match = _STRING_OPEN.match(text, start)
    if not match:
        return None
    prefix_and_quote = match.group(0)
    quote = match.group(1)
    prefix = prefix_and_quote[:-len(quote)].lower()
    if "f" in prefix:
        return None

    index = match.end()
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text.startswith(quote, index):
            literal_end = index + len(quote)
            literal = text[start:literal_end]
            try:
                value = ast.literal_eval(literal)
            except (SyntaxError, ValueError):
                return None
            return (value, literal_end) if isinstance(value, str) else None
        index += 1
    return None


def _first_string_start(text: str, start: int = 0) -> Optional[int]:
    for match in _STRING_OPEN.finditer(text, start):
        return match.start()
    return None


def _normalize_say_text(text: str) -> str:
    text = _ALT_TEXT_RE.sub("", text)
    text = _RENPY_TEXT_TAG_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def parse_say_statement(
    lines: list[str], index: int
) -> Optional[SayStatement]:
    """Parse an attributed dialogue or unattributed narration statement."""
    line = lines[index]
    body = line.lstrip()
    if not body or body.startswith("#"):
        return None

    if _STRING_OPEN.match(body):
        source = body + ("\n" + "\n".join(lines[index + 1:]) if index + 1 < len(lines) else "")
        parsed = _string_at(source, 0)
        if parsed is None:
            return None
        text, end_offset = parsed
        following = re.match(r"\s+", body[end_offset:])
        if following is not None:
            speaker_text_start = end_offset + following.end()
            if _STRING_OPEN.match(body, speaker_text_start):
                dialogue = _string_at(source, speaker_text_start)
                if dialogue is not None:
                    dialogue_text, dialogue_end = dialogue
                    return SayStatement(
                        speaker=text,
                        text=_normalize_say_text(dialogue_text),
                        line_offset=source[
                            speaker_text_start:dialogue_end
                        ].count("\n"),
                        leading_space=bool(
                            dialogue_text and dialogue_text[0].isspace()
                        ),
                        trailing_space=bool(
                            dialogue_text and dialogue_text[-1].isspace()
                        ),
                        speaker_is_name=True,
                    )
        return SayStatement(
            speaker=None,
            text=_normalize_say_text(text),
            line_offset=source[:end_offset].count("\n"),
            leading_space=bool(text and text[0].isspace()),
            trailing_space=bool(text and text[-1].isspace()),
        )

    extend_match = re.match(r"extend\b(.*)$", body)
    is_extend = extend_match is not None
    if is_extend:
        speaker = None
        remainder = extend_match.group(1)
    else:
        speaker_match = re.match(r"([A-Za-z_]\w*)\b(.*)$", body)
        if not speaker_match:
            return None
        speaker, remainder = speaker_match.groups()
        if speaker.lower() in _SAY_KEYWORDS:
            return None

    string_start = _first_string_start(remainder)
    if string_start is None or "=" in remainder[:string_start]:
        return None
    source = remainder + (
        "\n" + "\n".join(lines[index + 1:]) if index + 1 < len(lines) else ""
    )
    parsed = _string_at(source, string_start)
    if parsed is None:
        return None
    text, end_offset = parsed
    line_offset = source[string_start:end_offset].count("\n")
    attributes = tuple(re.findall(r"[A-Za-z_]\w*", remainder[:string_start]))
    return SayStatement(
        speaker,
        _normalize_say_text(text),
        line_offset,
        attributes,
        is_extend,
        bool(text and text[0].isspace()),
        bool(text and text[-1].isspace()),
    )
