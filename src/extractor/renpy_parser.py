"""Static extraction of supported Ren'Py statements into the shared VNScript schema.

This parser reads source files without executing them. It preserves source locations
and extracts labels, scene backgrounds, character definitions, sprite expressions,
and say statements. Conditional and menu branches are collected in source order;
they are not executed as a playable route.
"""
from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.schema import (
    CharacterEntry,
    EmotionTag,
    LineType,
    PlotEvent,
    PipelineType,
    Scenario,
    ScriptLine,
    ScriptMeta,
    SourceRef,
    SourceType,
    VNScript,
)


class RenPySyntaxWarning(UserWarning):
    """A Ren'Py construct affects execution but is not interpreted by this parser."""


@dataclass
class _CharacterInfo:
    entry: CharacterEntry
    is_narrator: bool = False


@dataclass
class _SayStatement:
    speaker: Optional[str]
    text: str
    line_offset: int


_CHARACTER_DEF_RE = re.compile(
    r"^\s*(?:define|default)\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*$"
)
_LABEL_RE = re.compile(r"^\s*label\s+([\w.]+)(?:\s*\([^)]*\))?\s*:")
_STRING_OPEN = re.compile(r"(?i:(?:br|rb|fr|rf|r|u|b|f)?)(\"\"\"|'''|\"|')")
_SAY_KEYWORDS = {
    "call", "default", "define", "elif", "else", "if", "init", "jump",
    "label", "menu", "pass", "python", "return", "scene", "show", "hide",
    "stop", "with", "while",
}
_OPAQUE_BLOCK_RE = re.compile(r"^(?:screen\b|python\s*:|init\s+python\s*:)")
_FLOW_WARNING_RE = re.compile(r"^(?:if|elif|else|menu|jump|call|return|while)\b")


def _natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", value)]


def _read_sources(source: str | Path) -> tuple[list[tuple[str, str]], str]:
    path = Path(source)
    if path.is_dir():
        files = sorted(
            (item for item in path.rglob("*.rpy") if item.is_file()),
            key=lambda item: _natural_key(item.relative_to(path).as_posix()),
        )
        if not files:
            raise ValueError(f"No .rpy files found in {path}")
        return [
            (item.relative_to(path).as_posix(), item.read_text(encoding="utf-8-sig"))
            for item in files
        ], path.name
    if path.suffix.lower() != ".rpy":
        raise ValueError(f"Expected a .rpy file or a directory of .rpy files: {path}")
    return [(path.name, path.read_text(encoding="utf-8-sig"))], path.stem


def _call_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _character_definition(line: str) -> Optional[tuple[str, str, Optional[str], bool]]:
    match = _CHARACTER_DEF_RE.match(line)
    if not match:
        return None
    variable, expression = match.groups()
    try:
        call = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(call, ast.Call) or _call_name(call.func) != "Character":
        return None

    who_node = call.args[0] if call.args else next(
        (kw.value for kw in call.keywords if kw.arg in {"who", "name"}),
        None,
    )
    try:
        who = ast.literal_eval(who_node) if who_node is not None else None
    except (ValueError, TypeError):
        who = None
    if who is not None and not isinstance(who, str):
        who = None

    image_node = next((kw.value for kw in call.keywords if kw.arg == "image"), None)
    try:
        image_tag = ast.literal_eval(image_node) if image_node is not None else None
    except (ValueError, TypeError):
        image_tag = None
    if not isinstance(image_tag, str) or not image_tag:
        image_tag = None

    return variable, who or variable, image_tag, who is None


def _string_at(text: str, start: int) -> Optional[tuple[str, int]]:
    match = _STRING_OPEN.match(text, start)
    if not match:
        return None
    prefix_and_quote = match.group(0)
    quote = match.group(1)
    prefix = prefix_and_quote[:-len(quote)].lower()
    if "f" in prefix:
        return None

    content_start = match.end()
    index = content_start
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


def _parse_say_statement(lines: list[str], index: int) -> Optional[_SayStatement]:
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
        return _SayStatement(None, text, source[:end_offset].count("\n"))

    speaker_match = re.match(r"([A-Za-z_]\w*)\b(.*)$", body)
    if not speaker_match:
        return None
    speaker, remainder = speaker_match.groups()
    if speaker.lower() in _SAY_KEYWORDS or "=" in remainder:
        return None

    string_start = _first_string_start(remainder)
    if string_start is None:
        return None
    parsed = _string_at(remainder, string_start)
    if parsed is None:
        return None
    text, _ = parsed
    return _SayStatement(speaker, text, 0)


def _load_expression_map() -> dict[str, str]:
    config_path = Path(__file__).resolve().parents[2] / "configs" / "emotions.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    mapping = config.get("renpy_expression_map", {})
    if not isinstance(mapping, dict):
        raise ValueError(f"Invalid renpy_expression_map in {config_path}")
    return {str(tag).lower(): str(label) for tag, label in mapping.items()}


@dataclass
class _Parser:
    sources: list[tuple[str, str]]
    title: str
    expression_map: dict[str, str]
    characters: list[CharacterEntry] = field(default_factory=list)
    character_by_var: dict[str, _CharacterInfo] = field(default_factory=dict)
    character_by_tag: dict[str, _CharacterInfo] = field(default_factory=dict)
    events: list[PlotEvent] = field(default_factory=list)
    current_event: Optional[PlotEvent] = None
    line_counter: int = 0
    event_counter: int = 0
    scenario_counter: int = 0
    visible_emotions: dict[str, str] = field(default_factory=dict)
    menu_indents: list[int] = field(default_factory=list)

    def register_characters(self) -> None:
        for _, text in self.sources:
            for line in text.splitlines():
                definition = _character_definition(line)
                if definition is None:
                    continue
                variable, name, image_tag, is_narrator = definition
                if is_narrator:
                    self.character_by_var[variable] = _CharacterInfo(
                        CharacterEntry(id=f"narrator_{variable}", name=name), True
                    )
                    continue
                info = self._new_character(variable, name, image_tag)
                self.character_by_var[variable] = info

    def _new_character(
        self, variable: str, name: Optional[str] = None, image_tag: Optional[str] = None
    ) -> _CharacterInfo:
        existing = self.character_by_var.get(variable)
        if existing:
            return existing
        image_tag = image_tag or variable
        aliases = list(dict.fromkeys([variable, image_tag, name or variable]))
        entry = CharacterEntry(
            id=f"char_{len(self.characters) + 1:03d}",
            name=name or variable,
            aliases=aliases,
            renpy_var=variable,
            image_tag=image_tag,
        )
        info = _CharacterInfo(entry)
        self.characters.append(entry)
        self.character_by_var[variable] = info
        self.character_by_tag[image_tag.lower()] = info
        self.character_by_tag[variable.lower()] = info
        return info

    def _warn(self, source_name: str, line_number: int, message: str) -> None:
        warnings.warn(
            f"{source_name}:{line_number}: {message}",
            RenPySyntaxWarning,
            stacklevel=3,
        )

    def _new_event(self, label: Optional[str]) -> PlotEvent:
        self.event_counter += 1
        self.visible_emotions.clear()
        return PlotEvent(
            id=f"evt_{self.event_counter:03d}",
            label=label,
            scenarios=[],
        )

    def _ensure_event(self) -> PlotEvent:
        if self.current_event is None:
            self.current_event = self._new_event(None)
        return self.current_event

    def _new_scenario(self, background: Optional[str]) -> Scenario:
        self.scenario_counter += 1
        return Scenario(
            id=f"scn_{self.scenario_counter:03d}",
            name=background or "unspecified setting",
            background=background,
            lines=[],
        )

    def _ensure_scenario(self, event: PlotEvent) -> Scenario:
        if not event.scenarios:
            event.scenarios.append(self._new_scenario(None))
        return event.scenarios[-1]

    def _set_scene(self, event: PlotEvent, background: Optional[str]) -> None:
        scenario = self._ensure_scenario(event)
        if scenario.lines:
            scenario = self._new_scenario(background)
            event.scenarios.append(scenario)
        else:
            scenario.name = background or "unspecified setting"
            scenario.background = background
        self.visible_emotions.clear()

    def _character_for_tag(self, tag: str) -> _CharacterInfo:
        info = self.character_by_tag.get(tag.lower())
        if info is not None:
            return info
        return self._new_character(tag, tag, tag)

    def _append_line(
        self,
        event: PlotEvent,
        source_name: str,
        line_number: int,
        text: str,
        speaker_var: Optional[str],
    ) -> None:
        scenario = self._ensure_scenario(event)
        speaker_id = None
        line_type = LineType.NARRATION
        emotions: list[EmotionTag] = []

        if speaker_var:
            info = self.character_by_var.get(speaker_var)
            if info is None and speaker_var.lower() != "narrator":
                info = self._new_character(speaker_var)
            if info is not None and not info.is_narrator:
                speaker_id = info.entry.id
                line_type = LineType.DIALOGUE
                if speaker_id not in event.characters:
                    event.characters.append(speaker_id)
                emotion = self.visible_emotions.get(speaker_id)
                if emotion:
                    emotions.append(EmotionTag(label=emotion))

        self.line_counter += 1
        scenario.lines.append(
            ScriptLine(
                id=f"ln_{self.line_counter:06d}",
                text=text,
                type=line_type,
                speaker=speaker_id,
                emotions=emotions,
                source_ref=SourceRef(file=source_name, line=line_number),
            )
        )

    def _parse_source(self, source_name: str, text: str) -> None:
        lines = text.splitlines()
        opaque_indent: Optional[int] = None
        for index, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip())

            if opaque_indent is not None:
                if indent > opaque_indent:
                    continue
                opaque_indent = None
            if _OPAQUE_BLOCK_RE.match(stripped):
                opaque_indent = indent
                continue

            label_match = _LABEL_RE.match(raw_line)
            if label_match:
                if self.current_event is not None:
                    self.events.append(self.current_event)
                self.current_event = self._new_event(label_match.group(1))
                self.menu_indents.clear()
                continue

            while self.menu_indents and indent <= self.menu_indents[-1]:
                self.menu_indents.pop()

            if re.match(r"menu\s*:", stripped):
                self._warn(
                    source_name, index + 1,
                    "menu branches are not executed; their dialogue is collected in source order",
                )
                self.menu_indents.append(indent)
                continue
            if self.menu_indents and indent > self.menu_indents[-1]:
                if stripped.endswith(":") and (
                    stripped.startswith(("'", '"'))
                    or re.match(r"^\w+\s+['\"]", stripped)
                ):
                    continue

            if _FLOW_WARNING_RE.match(stripped):
                self._warn(
                    source_name, index + 1,
                    "control flow is not executed; extraction follows source order",
                )

            scene_match = re.match(r"scene(?:\s+(.*?))?\s*$", stripped)
            if scene_match:
                image_spec = (scene_match.group(1) or "").strip()
                image_spec = re.split(r"\s+(?:onlayer|at|with)\b", image_spec, maxsplit=1)[0].strip()
                self._set_scene(self._ensure_event(), image_spec or None)
                continue

            show_match = re.match(r"show\s+([A-Za-z_]\w*)(.*)$", stripped)
            if show_match and show_match.group(1) not in {"screen", "expression"}:
                tag, suffix = show_match.groups()
                info = self._character_for_tag(tag)
                event = self._ensure_event()
                if info.entry.id not in event.characters:
                    event.characters.append(info.entry.id)
                expression = re.split(r"\s+(?:at|onlayer|as|with)\b", suffix, maxsplit=1)[0]
                emotion = next(
                    (
                        self.expression_map[token.lower()]
                        for token in expression.split()
                        if token.lower() in self.expression_map
                    ),
                    None,
                )
                if emotion:
                    self.visible_emotions[info.entry.id] = emotion
                else:
                    self.visible_emotions.pop(info.entry.id, None)
                continue

            hide_match = re.match(r"hide\s+([A-Za-z_]\w*)", stripped)
            if hide_match:
                info = self.character_by_tag.get(hide_match.group(1).lower())
                if info:
                    self.visible_emotions.pop(info.entry.id, None)
                continue

            say = _parse_say_statement(lines, index)
            if say is not None:
                self._append_line(
                    self._ensure_event(),
                    source_name,
                    index + 1,
                    say.text,
                    say.speaker,
                )
                if say.line_offset:
                    self._warn(
                        source_name, index + 1,
                        "multi-line say strings are extracted, but source line references point to their opening line",
                    )

    def parse(self) -> VNScript:
        self.register_characters()
        for source_name, text in self.sources:
            self._parse_source(source_name, text)
        if self.current_event is not None:
            self.events.append(self.current_event)

        return VNScript(
            meta=ScriptMeta(
                title=self.title,
                source_type=SourceType.VISUAL_NOVEL,
                pipeline=PipelineType.PIPELINE_2,
                models={"extractor": "renpy-static-v1"},
            ),
            characters=self.characters,
            events=self.events,
        )


def parse_renpy_text(
    text: str,
    *,
    title: str = "script",
    source_name: str = "script.rpy",
) -> VNScript:
    """Parse in-memory Ren'Py source; useful for tests and small integrations."""
    parser = _Parser(
        sources=[(source_name, text)],
        title=title,
        expression_map=_load_expression_map(),
    )
    return parser.parse()


def extract_vnscript(source: str | Path) -> VNScript:
    """Extract VNScript JSON data from one `.rpy` file or a directory of scripts."""
    sources, title = _read_sources(source)
    parser = _Parser(
        sources=sources,
        title=title,
        expression_map=_load_expression_map(),
    )
    return parser.parse()
