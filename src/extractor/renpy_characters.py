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


@dataclass
class CharacterInfo:
    entry: CharacterEntry
    is_narrator: bool = False


_CHARACTER_DEF_RE = re.compile(
    r"^\s*(?:define|default)\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*$"
)


def _call_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def parse_character_definition(line: str) -> Optional[CharacterDefinition]:
    """Parse a Ren'Py Character definition without evaluating its expression."""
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

    return CharacterDefinition(
        variable=variable,
        name=who or variable,
        image_tag=image_tag,
        is_narrator=who is None,
    )


@dataclass
class RenPyCharacterRegistry:
    """Collect declared and inferred characters and resolve Ren'Py speaker tags."""
    entries: list[CharacterEntry] = field(default_factory=list)
    by_variable: dict[str, CharacterInfo] = field(default_factory=dict)
    by_tag: dict[str, CharacterInfo] = field(default_factory=dict)

    def register_sources(self, sources: list[tuple[str, str]]) -> None:
        for _, text in sources:
            for line in text.splitlines():
                definition = parse_character_definition(line)
                if definition is None:
                    continue
                if definition.is_narrator:
                    self.by_variable[definition.variable] = CharacterInfo(
                        CharacterEntry(
                            id=f"narrator_{definition.variable}",
                            name=definition.name,
                        ),
                        True,
                    )
                else:
                    self.create(
                        definition.variable,
                        definition.name,
                        definition.image_tag,
                    )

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

    def for_tag(self, tag: str) -> CharacterInfo:
        info = self.by_tag.get(tag.lower())
        if info is not None:
            return info
        return self.create(tag, tag, tag)
