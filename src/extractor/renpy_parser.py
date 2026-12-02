"""Static extraction of supported Ren'Py statements into the shared VNScript schema.

This parser reads source files without executing them. It preserves source locations
and extracts labels, scene backgrounds, character definitions, sprite expressions,
and say statements. Conditional and menu branches are collected in source order;
they are not executed as a playable route.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.schema import (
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
from src.extractor.renpy_character_definitions import parse_character_definition
from src.extractor.renpy_characters import (
    CharacterInfo,
    RenPyCharacterRegistry,
)
from src.extractor.renpy_dialogue import parse_say_statement
from src.extractor.renpy_emotion_state import BranchEmotionTracker
from src.extractor.renpy_statements import (
    is_alternative_branch,
    is_branch_block,
    is_flow_statement,
    is_menu_block,
    is_menu_choice,
    is_opaque_block_start,
    parse_hide_statement,
    parse_label,
    parse_scene_statement,
    parse_show_statement,
)


class RenPySyntaxWarning(UserWarning):
    """A Ren'Py construct affects execution but is not interpreted by this parser."""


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
    characters: RenPyCharacterRegistry = field(default_factory=RenPyCharacterRegistry)
    events: list[PlotEvent] = field(default_factory=list)
    current_event: Optional[PlotEvent] = None
    line_counter: int = 0
    event_counter: int = 0
    scenario_counter: int = 0
    emotion_state: BranchEmotionTracker = field(
        default_factory=BranchEmotionTracker
    )
    menu_indents: list[int] = field(default_factory=list)
    last_say_trailing_space: bool = False

    def register_characters(self) -> None:
        for source_name, line_number, message in self.characters.register_sources(
            self.sources
        ):
            self._warn(source_name, line_number, message)

    def _warn(self, source_name: str, line_number: int, message: str) -> None:
        warnings.warn(
            f"{source_name}:{line_number}: {message}",
            RenPySyntaxWarning,
            stacklevel=3,
        )

    def _new_event(self, label: Optional[str]) -> PlotEvent:
        self.event_counter += 1
        self.emotion_state.reset_for_event()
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
        self.emotion_state.mark_changed()
        self.emotion_state.visible_emotions.clear()

    def _character_for_tag(self, tag: str) -> Optional[CharacterInfo]:
        return self.characters.for_tag(tag)

    def _append_line(
        self,
        event: PlotEvent,
        source_name: str,
        line_number: int,
        text: str,
        speaker_var: Optional[str],
        say_attributes: tuple[str, ...] = (),
        *,
        speaker_is_name: bool = False,
        trailing_space: bool = False,
    ) -> None:
        scenario = self._ensure_scenario(event)
        speaker_id = None
        line_type = LineType.NARRATION
        emotions: list[EmotionTag] = []

        if speaker_var:
            info = (
                self.characters.by_name.get(speaker_var.strip())
                if speaker_is_name
                else self.characters.by_variable.get(speaker_var)
            )
            if info is None:
                line_type = LineType.DIALOGUE
                unresolved_speaker = (
                    f"speaker name '{speaker_var}'"
                    if speaker_is_name
                    else f"speaker variable '{speaker_var}'"
                )
                self._warn(
                    source_name,
                    line_number,
                    f"{unresolved_speaker} is not declared in the "
                    "parsed sources; keeping the line as dialogue without a "
                    "character ID",
                )
            elif not info.is_narrator:
                speaker_id = info.entry.id
                line_type = LineType.DIALOGUE
                if speaker_id not in event.characters:
                    event.characters.append(speaker_id)
                emotion = next(
                    (
                        self.expression_map[attribute.lower()]
                        for attribute in say_attributes
                        if attribute.lower() in self.expression_map
                    ),
                    self.emotion_state.visible_emotions.get(speaker_id),
                )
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
        self.last_say_trailing_space = trailing_space

    def _extend_previous_line(
        self,
        event: PlotEvent,
        source_name: str,
        line_number: int,
        text: str,
        leading_space: bool,
        trailing_space: bool,
    ) -> None:
        if not event.scenarios or not event.scenarios[-1].lines:
            self._warn(
                source_name,
                line_number,
                "extend has no preceding extracted say line; its text was skipped",
            )
            return

        previous_line = event.scenarios[-1].lines[-1]
        if text:
            separator = (
                " " if self.last_say_trailing_space or leading_space else ""
            )
            previous_line.text = f"{previous_line.text}{separator}{text}"
        self.last_say_trailing_space = trailing_space

    def _handle_control_flow(
        self,
        source_name: str,
        line_number: int,
        stripped: str,
        indent: int,
        menu_choice: bool,
        alternative_baseline: Optional[dict[str, str]],
        alternative_changes: set[str],
    ) -> bool:
        if is_menu_block(stripped):
            self._warn(
                source_name,
                line_number,
                "menu branches are not executed; their dialogue is collected in source order",
            )
            self.menu_indents.append(indent)
            self.emotion_state.begin_at(indent)
            return True
        if menu_choice:
            self.emotion_state.begin_at(
                indent, alternative_baseline, alternative_changes
            )
            return True

        if is_flow_statement(stripped):
            self._warn(
                source_name,
                line_number,
                "control flow is not executed; extraction follows source order",
            )
            if is_branch_block(stripped):
                self.emotion_state.begin_at(
                    indent, alternative_baseline, alternative_changes
                )
            else:
                self.emotion_state.mark_changed()
                self.emotion_state.visible_emotions.clear()
        return False

    def _handle_scene(self, stripped: str) -> bool:
        scene = parse_scene_statement(stripped)
        if scene is None:
            return False
        self._set_scene(self._ensure_event(), scene.background)
        return True

    def _handle_show(self, stripped: str) -> bool:
        show = parse_show_statement(stripped)
        if show is None:
            return False
        info = self._character_for_tag(show.tag)
        if info is None:
            return True

        event = self._ensure_event()
        if info.entry.id not in event.characters:
            event.characters.append(info.entry.id)
        self.emotion_state.mark_changed(info.entry.id)
        expression = re.split(
            r"\s+(?:at|onlayer|as|with)\b",
            show.suffix,
            maxsplit=1,
        )[0]
        emotion = next(
            (
                self.expression_map[token.lower()]
                for token in expression.split()
                if token.lower() in self.expression_map
            ),
            None,
        )
        if emotion:
            self.emotion_state.visible_emotions[info.entry.id] = emotion
        else:
            self.emotion_state.visible_emotions.pop(info.entry.id, None)
        return True

    def _handle_hide(self, stripped: str) -> bool:
        hide_tag = parse_hide_statement(stripped)
        if hide_tag is None:
            return False
        info = self.characters.by_tag.get(hide_tag.lower())
        if info:
            self.emotion_state.mark_changed(info.entry.id)
            self.emotion_state.visible_emotions.pop(info.entry.id, None)
        return True

    def _handle_say(
        self, lines: list[str], index: int, source_name: str
    ) -> Optional[int]:
        say = parse_say_statement(lines, index)
        if say is None:
            return None

        line_number = index + 1
        event = self._ensure_event()
        if say.is_extend:
            self._extend_previous_line(
                event,
                source_name,
                line_number,
                say.text,
                say.leading_space,
                say.trailing_space,
            )
        else:
            self._append_line(
                event,
                source_name,
                line_number,
                say.text,
                say.speaker,
                say.attributes,
                speaker_is_name=say.speaker_is_name,
                trailing_space=say.trailing_space,
            )
        if not say.line_offset:
            return None

        self._warn(
            source_name,
            line_number,
            "multi-line say strings are extracted, but source line references point to their opening line",
        )
        return index + say.line_offset

    def _parse_source(self, source_name: str, text: str) -> None:
        lines = text.splitlines()
        opaque_indent: Optional[int] = None
        multiline_end = -1
        self.emotion_state.discard_unfinished_source_branches()
        for index, raw_line in enumerate(lines):
            if index <= multiline_end:
                continue
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip())

            if opaque_indent is not None:
                if indent > opaque_indent:
                    continue
                opaque_indent = None
            if is_opaque_block_start(stripped):
                opaque_indent = indent
                continue

            definition = parse_character_definition(lines, index)
            if definition is not None:
                multiline_end = max(
                    multiline_end, index + definition.line_offset
                )
                continue

            label = parse_label(raw_line)
            if label is not None:
                if self.current_event is not None:
                    self.events.append(self.current_event)
                self.current_event = self._new_event(label)
                self.menu_indents.clear()
                continue

            while self.menu_indents and indent <= self.menu_indents[-1]:
                self.menu_indents.pop()

            menu_choice = is_menu_choice(
                stripped, indent, self.menu_indents
            )
            is_alternative = bool(
                is_alternative_branch(stripped) or menu_choice
            )
            alternative_baseline, alternative_changes = (
                self.emotion_state.close_at(
                    indent, alternative=is_alternative
                )
            )

            if self._handle_control_flow(
                source_name,
                index + 1,
                stripped,
                indent,
                menu_choice,
                alternative_baseline,
                alternative_changes,
            ):
                continue

            if self._handle_scene(stripped):
                continue

            if self._handle_show(stripped):
                continue

            if self._handle_hide(stripped):
                continue

            multiline_source_end = self._handle_say(lines, index, source_name)
            if multiline_source_end is not None:
                multiline_end = multiline_source_end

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
            characters=self.characters.entries,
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
