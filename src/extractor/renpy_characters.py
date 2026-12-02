"""Character identity and speaker lookup for static Ren'Py extraction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.schema import CharacterEntry
from src.extractor.renpy_character_definitions import (
    CharacterDefinition,
    parse_character_definition,
)

__all__ = [
    "CharacterDefinition",
    "CharacterInfo",
    "RenPyCharacterRegistry",
    "parse_character_definition",
]


@dataclass
class CharacterInfo:
    entry: CharacterEntry
    is_narrator: bool = False


@dataclass
class RenPyCharacterRegistry:
    """Collect declared characters and resolve Ren'Py speaker and image tags."""
    entries: list[CharacterEntry] = field(default_factory=list)
    by_variable: dict[str, CharacterInfo] = field(default_factory=dict)
    by_name: dict[str, CharacterInfo] = field(default_factory=dict)
    by_tag: dict[str, CharacterInfo] = field(default_factory=dict)

    @staticmethod
    def _collect_definitions(
        sources: list[tuple[str, str]],
    ) -> list[tuple[str, int, CharacterDefinition]]:
        definitions: list[tuple[str, int, CharacterDefinition]] = []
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
        return definitions

    def register_sources(
        self, sources: list[tuple[str, str]]
    ) -> list[tuple[str, int, str]]:
        definitions = self._collect_definitions(sources)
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
