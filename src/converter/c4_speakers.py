"""Pipeline 1 v2, Stage 4: Speaker Attribution (Corpus D).

Assigns speakers to dialogue lines using multiple strategies:
1. Explicit attribution tags (group_id / tag_of from Stage 2)
2. Grammatical subject parsing of attribution tags
3. Coreference resolution for pronouns
4. Nearest named character in context window
5. Alternation heuristic for two-speaker dialogue
6. LLM fallback for low-confidence cases (future)
"""
from __future__ import annotations

import re
from typing import Optional

from src.converter.config import SpeakerConfig
from src.converter.constants import (
    DEFAULT_ATTRIBUTION_VERBS,
    STRONG_ATTRIBUTION_VERBS,
    build_verb_config,
    make_attribution_regex,
    is_attribution_context,
)
from src.converter.models import (
    AttributedLine,
    Character,
    CharacterInventory,
    CuedLine,
    Mention,
)

# --------------------------------------------------------------------------- #
# Constants - built from shared attribution verbs
# --------------------------------------------------------------------------- #

# Build verb config for pattern matching
_VERB_CONFIG = build_verb_config()
_ATTRIBUTION_VERB_REGEX = make_attribution_regex(_VERB_CONFIG)

# Patterns for extracting speaker from attribution tag
_SPEAKER_PATTERNS = [
    # "Name said" / "Name asked" etc.
    (re.compile(r'^(.+?)\s+(?:' + _ATTRIBUTION_VERB_REGEX + r')\b', re.IGNORECASE), "pre"),
    # "said Name" / "asked Name" etc.
    (re.compile(r'^(?:' + _ATTRIBUTION_VERB_REGEX + r')\s+(.+)$', re.IGNORECASE), "post"),
    # "Name: " (colon attribution)
    (re.compile(r'^([^:]+):\s*$'), "colon"),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _extract_speaker_from_tag(text: str, characters: list[Character], last_speakers: list[str] | None = None) -> Optional[str]:
    """Extract speaker name from attribution tag text."""
    text = text.strip()
    text_lower = text.lower()

    # Check for first-person narrator tags: "I said", "I asked", "I thought", "I muttered", etc.
    # Uses the shared attribution verb regex so it covers all verbs (snorted, muttered, etc.)
    i_pattern = re.compile(r'^I\s+(?:' + _ATTRIBUTION_VERB_REGEX + r')\b', re.IGNORECASE)
    if i_pattern.search(text):
        # Find narrator character
        for c in characters:
            if c.kind == "narrator":
                return c.id
        # If no narrator character exists, fall through (will become UNKNOWN)
        # but log a warning (handled in caller)

    # First check for pronoun-based tags (he said, she said, they said)
    pronoun_pattern = re.compile(r'^(he|she|they)\s+(?:' + _ATTRIBUTION_VERB_REGEX + r')\b', re.IGNORECASE)
    pronoun_match = pronoun_pattern.search(text)
    if pronoun_match and last_speakers:
        # Use coreference - pronoun refers to last speaker
        return last_speakers[-1]

    # Also check for pronoun with leading whitespace (e.g., "  he said")
    pronoun_pattern_ws = re.compile(r'^\s*(he|she|they)\s+(?:' + _ATTRIBUTION_VERB_REGEX + r')\b', re.IGNORECASE)
    pronoun_match_ws = pronoun_pattern_ws.search(text)
    if pronoun_match_ws and last_speakers:
        return last_speakers[-1]

    # Check for explicit unknown speaker marker (???:, ???, etc.) - return None to fall through to "unknown"
    unknown_pattern = re.compile(r'^\??\s*:\s*$')
    if unknown_pattern.match(text):
        return None

    # Then check for name-based tags
    for pattern, tag_type in _SPEAKER_PATTERNS:
        match = pattern.search(text)
        if match:
            candidate = match.group(1).strip()
            # Fuzzy match to known character
            char_id = _match_candidate_to_character(candidate, characters)
            if char_id:
                return char_id
            # If candidate looks like an unknown marker but wasn't caught above
            if re.match(r'^\??$', candidate):
                return None
    return None


def _match_candidate_to_character(candidate: str, characters: list[Character]) -> Optional[str]:
    """Fuzzy match a candidate name to existing characters."""
    from rapidfuzz import fuzz

    candidate_norm = candidate.lower().strip()
    best_char = None
    best_score = 0

    for char in characters:
        for alias in char.aliases:
            alias_norm = alias.lower().strip()
            # Full name match
            score = fuzz.ratio(candidate_norm, alias_norm)
            if score > best_score and score >= 80:
                best_score = score
                best_char = char
            # Last name match (for "Young Master Lin" vs "Lin Feng")
            candidate_last = candidate_norm.split()[-1] if candidate_norm else ""
            alias_last = alias_norm.split()[-1] if alias_norm else ""
            if candidate_last and alias_last:
                score = fuzz.ratio(candidate_last, alias_last) + 10  # slight boost
                if score > best_score and score >= 80:
                    best_score = score
                    best_char = char
    return best_char.id if best_char else None


def _find_nearest_character(
    line_idx: int,
    cued_lines: list[CuedLine],
    characters: list[Character],
    window: int,
) -> Optional[str]:
    """Search backward for nearest named character in narration."""
    for i in range(line_idx - 1, max(-1, line_idx - window - 1), -1):
        cl = cued_lines[i]
        # Narration = not quoted dialogue (and not scare quote)
        if not (cl.raw_line.quoted and not cl.raw_line.scare_quote) and cl.mentions:
            # Return the first mentioned character in this narration line
            for mention in cl.mentions:
                if mention.resolved_to:
                    return mention.resolved_to
    return None


# --------------------------------------------------------------------------- #
# Main Pipeline
# --------------------------------------------------------------------------- #

def assign_speakers(
    cued_lines: list[CuedLine],
    characters: list[Character],
    inventory: CharacterInventory,
    config: SpeakerConfig | None = None,
) -> list[AttributedLine]:
    """
    Stage 4: Assign speaker_id to each dialogue line.

    Args:
        cued_lines: Corpus C lines from Stage 3
        characters: CharacterInventory.characters
        inventory: Full CharacterInventory (for registry lookup)
        config: SpeakerConfig

    Returns:
        list[AttributedLine] - Corpus D
    """
    config = config or SpeakerConfig()
    attributed: list[AttributedLine] = []
    last_speakers: list[str] = []  # For alternation heuristic

    # Track "I"-tag warnings
    narrator_exists = any(c.kind == "narrator" for c in characters)
    i_tag_count = 0
    i_tag_no_narrator_warned = False

    for i, cl in enumerate(cued_lines):
        # Only process dialogue lines
        if cl.raw_line.quoted and not cl.raw_line.scare_quote:
            speaker_id = None
            method = None
            confidence = 0.0

            # Strategy 1: Explicit attribution tag (via group_id / tag_of)
            if cl.raw_line.group_id is not None and cl.raw_line.tag_of is not None:
                tag_line = cued_lines[cl.raw_line.tag_of]
                tag_text = tag_line.raw_line.text.strip()

                # Check for "I" tags that would map to narrator
                i_tag_match = re.search(r'^I\s+(?:' + _ATTRIBUTION_VERB_REGEX + r')\b', tag_text, re.IGNORECASE)
                if i_tag_match:
                    i_tag_count += 1
                    narrator_exists = any(c.kind == "narrator" for c in characters)
                    if not narrator_exists and not i_tag_no_narrator_warned:
                        import warnings
                        warnings.warn(
                            f"Found 'I + speech verb' attribution tag ({i_tag_count} total) but no narrator character detected. "
                            f"These will be marked UNKNOWN. Consider enabling narrator detection in Stage 1.",
                            UserWarning,
                            stacklevel=2
                        )
                        i_tag_no_narrator_warned = True

                speaker_id = _extract_speaker_from_tag(tag_text, characters, last_speakers)
                if speaker_id:
                    method = "tag"
                    confidence = 0.95
                else:
                    # Check if tag is a pronoun tag (he/she/they said) - use coreference
                    pronoun_tag_match = re.match(r'^\s*(he|she|they)\s+(?:' + _ATTRIBUTION_VERB_REGEX + r')\b', tag_text, re.IGNORECASE)
                    if pronoun_tag_match and last_speakers:
                        speaker_id = last_speakers[-1]
                        method = "coref_tag"
                        confidence = 0.9

            # Strategy 2: Coreference - if line starts with pronoun
            if speaker_id is None:
                first_word = cl.raw_line.text.strip().split()[0].lower() if cl.raw_line.text.strip() else ""
                if first_word in {"he", "she", "they", "him", "her", "them"}:
                    if last_speakers:
                        speaker_id = last_speakers[-1]
                        method = "coref"
                        confidence = 0.85

            # Strategy 3: Nearest named character in narration
            if speaker_id is None:
                char = _find_nearest_character(i, cued_lines, characters, config.attribution_window)
                if char:
                    speaker_id = char
                    method = "nearest"
                    confidence = 0.7

            # Strategy 4: Alternation heuristic (A/B/A/B for two-speaker dialogue)
            if speaker_id is None and config.use_alternation and len(last_speakers) >= 2:
                recent_chars = set(last_speakers[-4:])
                if len(recent_chars) == 2:
                    for cid in recent_chars:
                        if cid != last_speakers[-1]:
                            speaker_id = cid
                            method = "alternation"
                            confidence = 0.6
                            break

            # Strategy 5: Single character in context (fallback)
            if speaker_id is None:
                # Find most recently mentioned character in nearby lines
                for j in range(max(0, i - config.attribution_window), i):
                    if cued_lines[j].mentions:
                        for mention in cued_lines[j].mentions:
                            if mention.resolved_to:
                                speaker_id = mention.resolved_to
                                method = "context"
                                confidence = 0.5
                                break
                        if speaker_id:
                            break

            # If we have an explicit attribution tag but couldn't resolve it, mark as unknown
            has_explicit_tag = cl.raw_line.group_id is not None and cl.raw_line.tag_of is not None
            if speaker_id is None and has_explicit_tag:
                method = "unknown"
                confidence = 0.0

            # Apply min_confidence threshold
            if speaker_id is not None and confidence < config.min_confidence:
                speaker_id = None
                method = "unknown"
                confidence = 0.0

            # Create attributed line
            attributed_line = AttributedLine(
                cued_line=cl,
                speaker_id=speaker_id,
                speaker_conf=confidence,
                speaker_method=method,
            )
            attributed.append(attributed_line)

            # Update speaker history (only for confident attributions)
            if speaker_id:
                last_speakers.append(speaker_id)
                if len(last_speakers) > 10:
                    last_speakers.pop(0)
        else:
            # Narration/scare quote lines - no speaker
            attributed.append(AttributedLine(
                cued_line=cl,
                speaker_id=None,
                speaker_conf=0.0,
                speaker_method=None,
            ))

    return attributed


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def cues_to_attributed(
    cued_lines: list[CuedLine],
    inventory: CharacterInventory,
    config: SpeakerConfig | None = None,
) -> list[AttributedLine]:
    """Run Stage 4 speaker assignment on cued lines."""
    return assign_speakers(cued_lines, inventory.characters, inventory, config)


if __name__ == "__main__":
    import sys
    from src.converter.c0_preprocess import preprocess
    from src.converter.c1_inventory import build_inventory, CharacterConfig
    from src.converter.c2_boundary import split_boundary
    from src.converter.c3_cues import annotate_cues
    from src.converter.config import load_config

    text = sys.argv[1] if len(sys.argv) > 1 else (
        "Chapter 1\n\n"
        'Lin Feng stood in the courtyard. "I will win," he said.\n\n'
        'The elder nodded. "Good."\n\n'
        'Young Master Lin smiled. "You have spirit."\n\n'
        '***\n\n'
        'Chapter 2\n\n'
        '"Who goes there?" a guard asked.\n\n'
        '"Just a traveler," Lin replied.'
    )

    cfg = load_config("configs/pipeline1.yaml")
    prep = preprocess(text, cfg.preprocess, is_text=True)
    inv = build_inventory(prep, cfg.characters)
    beats = split_boundary(prep, cfg.boundary)
    cues = annotate_cues(beats, inv, cfg.cues)
    attributed = cues_to_attributed(cues, inv, cfg.speaker)

    print(f"Attributed lines: {len(attributed)}")
    for i, al in enumerate(attributed):
        if al.speaker_id:
            char_name = next((c.canonical_name for c in inv.characters if c.id == al.speaker_id), al.speaker_id)
            print(f"  {i}: [{al.speaker_method}:{al.speaker_conf:.0%}] {char_name}: {al.cued_line.raw_line.text}")
        else:
            print(f"  {i}: [N] {al.cued_line.raw_line.text}")