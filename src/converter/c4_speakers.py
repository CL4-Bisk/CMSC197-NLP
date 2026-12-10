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
    TITLE_PREFIXES_WITH_PERIODS,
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
    """Fuzzy match a candidate name to existing characters.

    Priority:
    1. Exact/full-alias match (score 100) - always wins, but ONLY if unambiguous
       (single character has this exact alias)
    2. High-confidence fuzzy full-name match (>= 90) - only if unambiguous
    3. Surname match ONLY if unambiguous (single character with that surname)
       - Requires candidate to be multi-word (not a bare surname)
       - Compares candidate surname with character surname (not full strings)
    """
    from rapidfuzz import fuzz

    candidate_norm = candidate.lower().strip()

    # Strip known title prefixes (e.g., "Young Master Lin Feng" -> "Lin Feng")
    # This allows "Young Master Lin said" to match alias "Lin Feng"
    # Only strip if the remainder looks like a name (capitalized or multi-word)
    for prefix in TITLE_PREFIXES_WITH_PERIODS:
        prefix_norm = prefix.lower().strip()
        if candidate_norm.startswith(prefix_norm + " "):
            remainder = candidate_norm[len(prefix_norm) + 1:].strip()
            # Only strip if remainder looks like a name:
            # - Has at least one capitalized word (proper name), OR
            # - Has multiple words (full name)
            remainder_words = remainder.split()
            if any(w[0].isupper() for w in remainder_words if w) or len(remainder_words) >= 2:
                candidate_norm = remainder
                break  # Only strip the longest matching prefix

    candidate_words = candidate_norm.split()

    # Build alias map for efficient lookup
    alias_map = []  # (char, alias_norm, alias_words, alias_surname)
    for char in characters:
        for alias in char.aliases:
            alias_norm = alias.lower().strip()
            alias_words = alias_norm.split()
            alias_surname = alias_words[-1] if alias_words else ""
            alias_map.append((char, alias_norm, alias_words, alias_surname))

    # 1. Check for exact full-alias match (including full name)
    # Count how many characters have this exact alias
    exact_matches = []
    for char, alias_norm, alias_words, alias_surname in alias_map:
        if candidate_norm == alias_norm:
            exact_matches.append(char)

    # Only return if unambiguous (exactly one character has this alias)
    if len(exact_matches) == 1:
        return exact_matches[0].id

    # 2. High-confidence fuzzy full-name match (>= 90)
    # Also check for ambiguity - if multiple characters score >= 90, return None
    best_char = None
    best_score = 0
    ambiguous = False
    for char, alias_norm, alias_words, alias_surname in alias_map:
        score = fuzz.ratio(candidate_norm, alias_norm)
        if score >= 90:
            if score > best_score:
                best_score = score
                best_char = char
                ambiguous = False
            elif score == best_score:
                ambiguous = True

    if best_char and not ambiguous:
        return best_char.id

    # 3. Surname match - ONLY if:
    #    - Candidate has multiple words (not bare surname like "Feng")
    #    - There's exactly ONE character with that surname
    if len(candidate_words) >= 2:
        candidate_surname = candidate_words[-1]

        # Find all characters with this surname (deduplicate by character ID)
        surname_match_ids = set()
        for char, alias_norm, alias_words, alias_surname in alias_map:
            if alias_surname == candidate_surname:
                surname_match_ids.add(char.id)

        # Only use surname match if unambiguous (exactly one character)
        if len(surname_match_ids) == 1:
            char_id = next(iter(surname_match_ids))
            # Find the character object
            char = next(c for c in characters if c.id == char_id)
            # Surname-to-surname exact match (should be 100 if same)
            # Verify by checking surname-to-surname fuzzy ratio (should be 100)
            # And candidate has at least some overlap with character's aliases
            max_alias_score = 0
            for entry in alias_map:
                c, alias_norm, alias_words, alias_surname = entry
                if c == char:
                    # Full string fuzzy ratio
                    full_score = fuzz.ratio(candidate_norm, alias_norm)
                    # Surname-to-surname ratio
                    surname_score = fuzz.ratio(candidate_surname, alias_surname)
                    combined = full_score * 0.3 + surname_score * 0.7
                    if combined > max_alias_score:
                        max_alias_score = combined
            # Require reasonable combined score (>= 70)
            if max_alias_score >= 70:
                return char.id

    return None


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