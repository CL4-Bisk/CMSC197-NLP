"""Internal data models for Pipeline 1 v2.

These are the intermediate representations used between stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #

class SourceType(str, Enum):
    WEB_NOVEL = "web_novel"
    VISUAL_NOVEL = "visual_novel"


class PipelineType(str, Enum):
    PIPELINE_1 = "converter"
    PIPELINE_2 = "extractor"


# --------------------------------------------------------------------------- #
# Stage 0: Preprocess Models
# --------------------------------------------------------------------------- #

@dataclass
class Paragraph:
    """A cleaned paragraph with metadata."""
    index: int                              # 1-based within chapter
    text: str                               # Cleaned text, *italic* markers preserved
    scene_break_before: bool = False        # True if *** / --- preceded this paragraph


@dataclass
class Chapter:
    """A chapter containing paragraphs."""
    index: int                              # 1-based
    title: Optional[str] = None             # From heading or None
    paragraphs: list[Paragraph] = field(default_factory=list)


@dataclass
class DropLogEntry:
    chapter: int
    paragraph: int
    reason: str  # "noise_pattern" | "promo" | "inline_note" | "empty" | "scene_break" | "doc_boundary"
    text_preview: str
    pattern_matched: str | None = None


@dataclass
class PreprocessResult:
    chapters: list[Chapter]
    drop_log: list[DropLogEntry]


