"""Small syntax recognizers for Ren'Py statements handled by the extractor."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


_LABEL_RE = re.compile(r"^\s*label\s+([\w.]+)(?:\s*\([^)]*\))?\s*:")
_OPAQUE_BLOCK_RE = re.compile(r"^(?:screen\b|python\s*:|init\s+python\s*:)")
_FLOW_WARNING_RE = re.compile(r"^(?:if|elif|else|menu|jump|call|return|while)\b")
_BRANCH_BLOCK_RE = re.compile(r"^(?:if|elif|else|while)\b")
_ALTERNATIVE_BRANCH_RE = re.compile(r"^(?:elif|else)\b")
_SCENE_RE = re.compile(r"scene(?:\s+(.*?))?\s*$")
_SHOW_RE = re.compile(r"show\s+([A-Za-z_]\w*)(.*)$")
_HIDE_RE = re.compile(r"hide\s+([A-Za-z_]\w*)")


@dataclass(frozen=True)
class SceneStatement:
    background: Optional[str]


@dataclass(frozen=True)
class ShowStatement:
    tag: str
    suffix: str


def parse_label(line: str) -> Optional[str]:
    match = _LABEL_RE.match(line)
    return match.group(1) if match else None


def is_opaque_block_start(line: str) -> bool:
    return bool(_OPAQUE_BLOCK_RE.match(line))


def is_flow_statement(line: str) -> bool:
    return bool(_FLOW_WARNING_RE.match(line))


def is_branch_block(line: str) -> bool:
    return bool(_BRANCH_BLOCK_RE.match(line))


def is_alternative_branch(line: str) -> bool:
    return bool(_ALTERNATIVE_BRANCH_RE.match(line))


def is_menu_block(line: str) -> bool:
    return bool(re.match(r"menu\s*:", line))


def is_menu_choice(
    line: str, indent: int, menu_indents: list[int]
) -> bool:
    return bool(
        menu_indents
        and indent > menu_indents[-1]
        and line.endswith(":")
        and (
            line.startswith(("'", '"'))
            or re.match(r"^\w+\s+['\"]", line)
        )
    )


def parse_scene_statement(line: str) -> Optional[SceneStatement]:
    match = _SCENE_RE.match(line)
    if not match:
        return None
    image_spec = (match.group(1) or "").strip()
    image_spec = re.split(r"\s+(?:onlayer|at|with)\b", image_spec, maxsplit=1)[0].strip()
    return SceneStatement(background=image_spec or None)


def parse_show_statement(line: str) -> Optional[ShowStatement]:
    match = _SHOW_RE.match(line)
    if not match:
        return None
    tag, suffix = match.groups()
    if tag in {"screen", "expression"}:
        return None
    return ShowStatement(tag=tag, suffix=suffix)


def parse_hide_statement(line: str) -> Optional[str]:
    match = _HIDE_RE.match(line)
    return match.group(1) if match else None
