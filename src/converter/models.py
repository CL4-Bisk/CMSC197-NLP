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

class TimeOfDay(str, Enum):
    MORNING = "morning"
    DAY = "day"
    AFTERNOON = "afternoon"
    SUNSET = "sunset"
    NIGHT = "night"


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


# --------------------------------------------------------------------------- #
# Stage 1: Character Models
# --------------------------------------------------------------------------- #

@dataclass
class Mention:
    """A character mention in the text."""
    text: str                      # Surface form: "Young Master Lin"
    chapter: int
    paragraph: int
    line_idx: int                  # Index in the RawLine list (0 for Stage 1)
    char_start: int
    char_end: int
    is_pronoun: bool = False       # True for "he"/"she"/"they"/"him"/"her"
    resolved_to: str | None = None # Character.id if pronoun resolved


@dataclass
class Character:
    """Internal character representation."""
    id: str                                    # Stable: hash(canonical_name)[:8]
    canonical_name: str                        # Title-stripped, most frequent: "Lin Feng"
    display_name: str                          # For UI: "Lin Feng" or "???"
    speaker_label: str                         # For script: "Lin Feng" / "???" / "the elder"
    aliases: list[str] = field(default_factory=list)  # Surface forms only (no pronouns)
    kind: str = "named"                        # "named" | "role"  (narrator is a role, not a kind)
    mentions: list[Mention] = field(default_factory=list)
    first_person: bool = False                 # True if character uses "I/me/my" in narration
    is_narrator: bool = False                  # True if character is the POV narrator

    def add_mention(self, mention: Mention) -> None:
        self.mentions.append(mention)
        if mention.text not in self.aliases and not mention.is_pronoun:
            self.aliases.append(mention.text)

    def mention_count(self) -> int:
        return len([m for m in self.mentions if not m.is_pronoun])

    def pronoun_count(self) -> int:
        return len([m for m in self.mentions if m.is_pronoun])


@dataclass
class CharacterInventory:
    characters: list[Character]
    narrator_id: Optional[str]
    registry: dict[str, Character]             # alias_lower → Character
    mention_index: list[Mention]               # All mentions, sorted by chapter/para/offset


# --------------------------------------------------------------------------- #
# Stage 2+ Models (placeholders for future stages)
# --------------------------------------------------------------------------- #

@dataclass
class RawLine:
    """Corpus B line (Stage 2 output)."""
    chapter: int
    paragraph: int
    text: str
    quoted: bool
    italic: bool
    char_start: int
    char_end: int
    scare_quote: bool = False
    scene_break_before: bool = False
    group_id: Optional[int] = None       # Quote + attribution group
    tag_of: Optional[int] = None         # Index of attribution tag line


@dataclass
class CuedLine:
    """Corpus C line (Stage 3 output)."""
    raw_line: RawLine
    mentions: list[Mention] = field(default_factory=list)
    loc_cue: Optional[str] = None
    time_cue: Optional[TimeOfDay] = None
    time_inherited: bool = False
    loc_inherited: bool = False
    pov_character: Optional[str] = None  # Character ID from explicit POV (italic/monologue)


@dataclass
class AttributedLine:
    """Corpus D line (Stage 4 output)."""
    cued_line: CuedLine
    speaker_id: Optional[str] = None
    speaker_conf: float = 0.0
    speaker_method: Optional[str] = None  # "tag" | "coref_tag" | "nearest" | "alternation" | "llm"


@dataclass
class DialogueLine:
    """Corpus E line (Stage 5 output)."""
    attributed_line: AttributedLine
    kind: str  # "narration" | "spoken" | "thought"
    is_thought: bool = False
    raw_text: str = ""          # Original before normalization
    stripped_tag: Optional[str] = None
    rewritten: bool = False


# --------------------------------------------------------------------------- #
# Stage 7: Scenario/Event Models
# --------------------------------------------------------------------------- #

@dataclass
class Scenario:
    """A narrative scenario (scene) — a contiguous segment of lines with consistent context."""
    id: str                          # e.g., "sc_001"
    name: str                        # Derived: "Library - Morning Confrontation"
    line_start: int                  # Global line index (inclusive)
    line_end: int                    # Global line index (inclusive)
    chapter: int                     # Primary chapter
    paragraphs: tuple[int, int]      # Para range (start, end)
    time_cue: Optional[TimeOfDay]    # Aggregated from lines
    loc_cue: Optional[str]           # Aggregated from lines
    pov_character: Optional[str]     # Character ID (from lines' pov_character or speaker)
    characters_present: set[str]     # Character IDs with dialogue/thought in scenario
    summary: str = ""                # 1-sentence summary (future LLM/rule-based)

    def line_count(self) -> int:
        return self.line_end - self.line_start + 1

    def contains_line(self, line_idx: int) -> bool:
        return self.line_start <= line_idx <= self.line_end


@dataclass
class Event:
    """A narrative event — a group of related scenarios (e.g., a chapter arc)."""
    id: str                          # e.g., "evt_001"
    name: str                        # "The Library Incident"
    scenario_ids: list[str]          # Ordered list of scenario IDs
    chapter_range: tuple[int, int]   # Spanning chapters (start, end)
    description: str = ""            # Multi-line summary (future LLM/rule-based)

    def scenario_count(self) -> int:
        return len(self.scenario_ids)


@dataclass
class SegmentResult:
    """Stage 7 output: scenarios and events."""
    scenarios: list[Scenario]
    events: list[Event]
    line_to_scenario: dict[int, str]  # line_idx -> scenario_id

    def get_scenario(self, line_idx: int) -> Optional[Scenario]:
        sc_id = self.line_to_scenario.get(line_idx)
        if sc_id:
            return next((s for s in self.scenarios if s.id == sc_id), None)
        return None


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_DIALOGUE_BOX_LIMIT = 280