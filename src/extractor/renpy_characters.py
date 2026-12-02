"""Character definitions and speaker lookup for static Ren'Py extraction."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Optional

from src.schema import CharacterEntry


@dataclass(frozen=True)
class CharacterDefinition:
    variable: str
    name: str
    image_tag: Optional[str]
    is_narrator: bool
    name_is_resolved: bool
    line_offset: int


@dataclass
class CharacterInfo:
    entry: CharacterEntry
    is_narrator: bool = False


_CHARACTER_DEF_START_RE = re.compile(
    r"^\s*(?:define|default)\s+([A-Za-z_]\w*)\s*=\s*(.*?)\s*$"
)
_CHARACTER_CALL_START_RE = re.compile(
    r"^(?:(?:[A-Za-z_]\w*)\s*\.\s*)*Character\s*\("
)


def _call_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _collect_character_expression(
    lines: list[str], start: int, first_line_expression: str
) -> Optional[tuple[str, int]]:
    expression_lines = []
    expected_closers: list[str] = []
    quote: Optional[str] = None
    triple_quote = False

    for line_index in range(start, len(lines)):
        line = first_line_expression if line_index == start else lines[line_index]
        expression_lines.append(line)
        position = 0

        while position < len(line):
            char = line[position]
            if quote is not None:
                if char == "\\":
                    position += 2
                    continue
                closing_quote = quote * (3 if triple_quote else 1)
                if line.startswith(closing_quote, position):
                    position += len(closing_quote)
                    quote = None
                    triple_quote = False
                    continue
                position += 1
                continue

            if char == "#":
                break
            if char in {"'", '"'}:
                triple_quote = line.startswith(char * 3, position)
                quote = char
                position += 3 if triple_quote else 1
                continue
            if char in "([{":
                expected_closers.append({"(": ")", "[": "]", "{": "}"}[char])
            elif char in ")]}":
                if not expected_closers or expected_closers.pop() != char:
                    return None
                if not expected_closers:
                    return "\n".join(expression_lines), line_index - start
            position += 1

    return None


def _static_character_name(node: Optional[ast.expr]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (
        isinstance(node, ast.Call)
        and _call_name(node.func) == "_"
        and len(node.args) == 1
        and not node.keywords
    ):
        return _static_character_name(node.args[0])
    return None


def parse_character_definition(
    lines: list[str], index: int
) -> Optional[CharacterDefinition]:
    """Parse one single- or multi-line Ren'Py Character definition."""
    match = _CHARACTER_DEF_START_RE.match(lines[index])
    if not match:
        return None
    variable, first_line_expression = match.groups()
    if not _CHARACTER_CALL_START_RE.match(first_line_expression):
        return None
    collected = _collect_character_expression(
        lines, index, first_line_expression
    )
    if collected is None:
        return None
    expression, line_offset = collected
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
    is_narrator = (
        isinstance(who_node, ast.Constant) and who_node.value is None
    )
    resolved_name = _static_character_name(who_node)
    name_is_resolved = is_narrator or resolved_name is not None

    image_node = next((kw.value for kw in call.keywords if kw.arg == "image"), None)
    try:
        image_tag = ast.literal_eval(image_node) if image_node is not None else None
    except (ValueError, TypeError):
        image_tag = None
    if not isinstance(image_tag, str) or not image_tag:
        image_tag = None

    return CharacterDefinition(
        variable=variable,
        name=resolved_name if resolved_name is not None else variable,
        image_tag=image_tag,
        is_narrator=is_narrator,
        name_is_resolved=name_is_resolved,
        line_offset=line_offset,
    )


@dataclass
class RenPyCharacterRegistry:
    """Collect declared characters and resolve Ren'Py speaker and image tags."""
    entries: list[CharacterEntry] = field(default_factory=list)
    by_variable: dict[str, CharacterInfo] = field(default_factory=dict)
    by_name: dict[str, CharacterInfo] = field(default_factory=dict)
    by_tag: dict[str, CharacterInfo] = field(default_factory=dict)

    def register_sources(
        self, sources: list[tuple[str, str]]
    ) -> list[tuple[str, int, str]]:
        definitions = []
        for source_name, text in sources:
            lines = text.splitlines()
            index = 0
            while index < len(lines):
                definition = parse_character_definition(lines, index)
                if definition is None:
                    index += 1
                    continue
                definitions.append((source_name, index + 1, definition))
                index += definition.line_offset + 1

        unresolved_names = []
        for source_name, line_number, definition in definitions:
            if definition.is_narrator:
                if definition.variable in self.by_variable:
                    continue
                self.by_variable[definition.variable] = CharacterInfo(
                    CharacterEntry(
                        id=f"narrator_{definition.variable}",
                        name=definition.name,
                    ),
                    True,
                )
                continue

            existing = self.by_variable.get(definition.variable)
            if existing is not None:
                continue

            name_key = definition.name.strip() if definition.name_is_resolved else ""
            if name_key:
                info = self.by_name.get(name_key)
                if info is not None:
                    self._register_alias(
                        definition.variable,
                        definition.name,
                        definition.image_tag,
                        info,
                    )
                else:
                    info = self.create(
                        definition.variable,
                        definition.name,
                        definition.image_tag,
                    )
                    self.by_name[name_key] = info
            else:
                self.create(
                    definition.variable,
                    definition.name,
                    definition.image_tag,
                )
                if not definition.name_is_resolved:
                    unresolved_names.append((
                        source_name,
                        line_number,
                        "could not resolve character name for Ren'Py "
                        f"variable '{definition.variable}'; using the "
                        "variable name",
                    ))
        return unresolved_names

    def _register_alias(
        self,
        variable: str,
        name: str,
        image_tag: Optional[str],
        info: CharacterInfo,
    ) -> None:
        image_tag = image_tag or variable
        self.by_variable[variable] = info
        self.by_tag[image_tag.lower()] = info
        self.by_tag[variable.lower()] = info
        self.by_name.setdefault(name.strip(), info)
        for alias in (variable, image_tag, name):
            if alias not in info.entry.aliases:
                info.entry.aliases.append(alias)

    def create(
        self,
        variable: str,
        name: Optional[str] = None,
        image_tag: Optional[str] = None,
    ) -> CharacterInfo:
        existing = self.by_variable.get(variable)
        if existing:
            return existing
        image_tag = image_tag or variable
        aliases = list(dict.fromkeys([variable, image_tag, name or variable]))
        entry = CharacterEntry(
            id=f"char_{len(self.entries) + 1:03d}",
            name=name or variable,
            aliases=aliases,
            renpy_var=variable,
            image_tag=image_tag,
        )
        info = CharacterInfo(entry)
        self.entries.append(entry)
        self.by_variable[variable] = info
        self.by_tag[image_tag.lower()] = info
        self.by_tag[variable.lower()] = info
        return info

    def for_tag(self, tag: str) -> Optional[CharacterInfo]:
        return self.by_tag.get(tag.lower())
