"""Pipeline 1 v2, Stage 3: Cue Annotation (Corpus C).

Links mentions to CharacterInventory, detects location/time cues with inheritance,
and tracks explicit POV from italic/monologue lines.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from src.converterv2.config import CuesConfig
from src.converterv2.models import (
    CuedLine,
    Mention,
    RawLine,
    TimeOfDay,
    CharacterInventory,
)

# --------------------------------------------------------------------------- #
# Setting Keyword Dictionary (bidirectional: keyword → setting)
# --------------------------------------------------------------------------- #

SETTING_KEYWORDS: dict[str, list[str]] = {
    # Cultivation settings
    "sect courtyard": ["sect", "courtyard", "plaza", "training ground", "disciplinary hall", "main hall"],
    "training ground": ["training ground", "practice field", "sparring", "martial arena"],
    "alchemy lab": ["alchemy", "pill", "cauldron", "furnace", "elixir", "herb", "pill hall", "pill room"],
    "spirit beast forest": ["forest", "beast", "spirit beast", "woods", "trees", "ancient forest"],
    "ancient ruins": ["ruins", "ancient", "relic", "remains", "crumbling"],
    "secret realm": ["secret realm", "hidden realm", "pocket dimension", "trial ground"],
    "cultivation cave": ["cave", "cavern", "grotto", "cultivation chamber", "meditation cave"],
    "meditation chamber": ["meditation", "chamber", "quiet room", "seclusion"],
    "auction house": ["auction", "auction house", "bidding", "treasure pavilion"],
    "scripture pavilion": ["scripture", "pavilion", "library", "archive", "scroll", "technique"],
    "grand hall": ["grand hall", "main hall", "throne room", "great hall"],
    "throne room": ["throne", "dais", "imperial court", "audience hall"],
    "imperial palace": ["imperial", "palace", "forbidden city", "emperor"],
    # General settings
    "forest at night": ["forest at night", "dark woods", "moonlit forest", "night forest", "nighttime forest"],
    "forest day": ["forest day", "sunlit forest", "daytime woods", "day forest"],
    "mountain path": ["mountain", "path", "trail", "peak", "cliff", "summit"],
    "city street": ["city", "street", "market street", "avenue", "boulevard"],
    "restaurant": ["restaurant", "tea house", "teahouse", "wine shop", "inn"],
    "inn bedroom": ["inn", "bedroom", "room", "lodging", "guest room"],
    "tavern": ["tavern", "pub", "bar", "alehouse"],
    "market": ["market", "bazaar", "stalls", "merchant"],
    "battlefield": ["battlefield", "battle", "war", "frontline", "combat"],
    "cave": ["cave", "cavern", "underground", "tunnel"],
    "river": ["river", "stream", "creek", "water"],
    "lake": ["lake", "pond", "pool", "water"],
    "cliff": ["cliff", "precipice", "edge", "overlook"],
    "valley": ["valley", "ravine", "canyon", "gorge"],
    "desert": ["desert", "sand", "dunes", "wasteland"],
    "snowfield": ["snow", "ice", "frozen", "glacier", "tundra"],
    # Indoor
    "bedroom": ["bedroom", "bedchamber", "sleeping"],
    "study": ["study", "office", "workspace"],
    "meeting room": ["meeting", "conference", "council"],
    "dining hall": ["dining", "mess hall", "cafeteria", "feast"],
    "library": ["library", "archive", "books", "scrolls"],
    "laboratory": ["lab", "laboratory", "workshop", "forge"],
    "prison cell": ["prison", "cell", "dungeon", "jail"],
    "dungeon": ["dungeon", "cellar", "basement", "underground"],
}

# Reverse index: keyword → setting
_KEYWORD_TO_SETTING: dict[str, str] = {}
for setting, keywords in SETTING_KEYWORDS.items():
    for kw in keywords:
        _KEYWORD_TO_SETTING[kw.lower()] = setting


# --------------------------------------------------------------------------- #
# Time of Day Phrases
# --------------------------------------------------------------------------- #

TIME_PHRASES: dict[TimeOfDay, list[str]] = {
    TimeOfDay.MORNING: [
        "dawn", "sunrise", "early morning", "morning light", "first light",
        "break of day", "crack of dawn", "dewy morning", "morning mist",
        "mid-morning", "late morning",
    ],
    TimeOfDay.DAY: [
        "midday", "noon", "daytime", "broad daylight", "high sun",
        "sun high",
    ],
    TimeOfDay.AFTERNOON: [
        "afternoon", "late afternoon", "mid-afternoon", "waning afternoon",
        "early evening", "afternoon sun",
    ],
    TimeOfDay.SUNSET: [
        "sunset", "dusk", "twilight", "evening", "sun set", "golden hour",
        "fading light", "dim light", "nightfall approaches", "vesper",
    ],
    TimeOfDay.NIGHT: [
        "night", "midnight", "darkness", "pitch black", "moonlight",
        "starlight", "dead of night", "late night", "deep night",
        "witching hour", "small hours",
    ],
}


# --------------------------------------------------------------------------- #
# Embedding Model (lazy load)
# --------------------------------------------------------------------------- #

_embedding_model = None
_setting_embeddings = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _get_setting_embeddings():
    global _setting_embeddings
    if _setting_embeddings is None:
        model = _get_embedding_model()
        _setting_embeddings = model.encode(list(SETTING_KEYWORDS.keys()))
    return _setting_embeddings


# --------------------------------------------------------------------------- #
# Internal Helpers
# --------------------------------------------------------------------------- #

@dataclass
class _MatchCandidate:
    """A potential alias match with scoring."""
    char_id: str
    alias: str
    start: int
    end: int
    score: int
    context: str  # "quoted", "italic", "narration", "scare"


def _find_mention_candidates(
    line: RawLine,
    registry: dict[str, object],  # CharacterInventory.registry
    config: CuesConfig,
) -> list[_MatchCandidate]:
    """Find all alias matches in a line with context-weighted scoring."""
    candidates = []
    text = line.text
    text_lower = text.lower()

    # Determine context weights
    if line.quoted and not line.scare_quote:
        context = "quoted"
        base_weight = config.mention_linking.context_weights.quoted_dialogue
    elif line.italic:
        context = "italic"
        base_weight = config.mention_linking.context_weights.italic_thought
    elif line.scare_quote:
        context = "scare"
        base_weight = config.mention_linking.context_weights.scare_quote
    else:
        context = "narration"
        base_weight = config.mention_linking.context_weights.narration

    # Check for attribution tag nearby
    near_tag = False
    if hasattr(line, 'tag_of') and line.tag_of is not None:
        near_tag = True

    tag_bonus = config.mention_linking.context_weights.near_attribution_tag if near_tag else 0

    # Search for each alias in registry
    for alias_lower, character in registry.items():
        if alias_lower == "narrator":
            continue  # Skip narrator

        # Find all occurrences of this alias in the line text
        alias_len = len(alias_lower)
        if alias_len < 2:
            continue  # Skip single-char aliases

        start = 0
        while True:
            idx = text_lower.find(alias_lower, start)
            if idx == -1:
                break

            # Check word boundaries
            before_ok = idx == 0 or not text_lower[idx - 1].isalnum()
            after_ok = idx + alias_len >= len(text_lower) or not text_lower[idx + alias_len].isalnum()

            if before_ok and after_ok:
                score = base_weight + tag_bonus
                candidates.append(_MatchCandidate(
                    char_id=character.id,
                    alias=alias_lower,
                    start=idx,
                    end=idx + alias_len,
                    score=score,
                    context=context,
                ))

            start = idx + 1

    return candidates


def _resolve_overlapping_matches(candidates: list[_MatchCandidate]) -> list[_MatchCandidate]:
    """Resolve overlapping matches by keeping highest score."""
    if not candidates:
        return []

    # Sort by start, then by score descending
    candidates.sort(key=lambda c: (c.start, -c.score))

    resolved = []
    for cand in candidates:
        # Check overlap with already resolved
        overlap = False
        for r in resolved:
            if cand.start < r.end and cand.end > r.start:
                overlap = True
                break
        if not overlap:
            resolved.append(cand)

    return resolved


def _detect_setting_rules(text: str) -> Optional[str]:
    """Rule-based setting detection using keyword dictionary."""
    text_lower = text.lower()

    # Extract noun phrases (simple heuristic: capitalized sequences + common nouns)
    # For now, just check keywords
    best_setting = None
    best_score = 0

    for keyword, setting in _KEYWORD_TO_SETTING.items():
        if keyword in text_lower:
            # Longer keywords = more specific
            score = len(keyword)
            if score > best_score:
                best_score = score
                best_setting = setting

    return best_setting


def _detect_setting_embedding(text: str, threshold: float) -> Optional[str]:
    """Embedding-based setting detection."""
    if len(text.strip()) < 10:
        return None

    try:
        model = _get_embedding_model()
        setting_names = list(SETTING_KEYWORDS.keys())
        setting_embeds = _get_setting_embeddings()

        text_embed = model.encode([text])[0]

        sims = (setting_embeds @ text_embed) / (
            np.linalg.norm(setting_embeds, axis=1) * np.linalg.norm(text_embed) + 1e-8
        )

        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= threshold:
            return setting_names[best_idx]
    except Exception:
        pass
    return None


def _detect_time_rules(text: str) -> Optional[TimeOfDay]:
    """Rule-based time of day detection."""
    text_lower = text.lower()

    # Sort phrases by length descending to match longer phrases first
    all_phrases = []
    for tod, phrases in TIME_PHRASES.items():
        for phrase in phrases:
            all_phrases.append((phrase, tod))
    all_phrases.sort(key=lambda x: -len(x[0]))

    for phrase, tod in all_phrases:
        if phrase in text_lower:
            return tod
    return None


# --------------------------------------------------------------------------- #
# Main Pipeline
# --------------------------------------------------------------------------- #

import numpy as np  # noqa: E402


def annotate_cues(
    raw_lines: list[RawLine],
    inventory: CharacterInventory,
    config: CuesConfig | None = None,
) -> list[CuedLine]:
    """Stage 3: Annotate RawLines with mentions, location, time, and POV cues."""
    config = config or CuesConfig()

    cued_lines: list[CuedLine] = []
    current_setting: Optional[str] = None
    current_time: Optional[TimeOfDay] = None
    current_pov: Optional[str] = None

    for i, raw_line in enumerate(raw_lines):
        # Hard reset at scene breaks
        if raw_line.scene_break_before:
            current_setting = None
            current_time = None
            current_pov = None

        # 1. Mention Linking
        candidates = _find_mention_candidates(raw_line, inventory.registry, config)
        candidates = _resolve_overlapping_matches(candidates)

        mentions = []
        for cand in candidates:
            if cand.score >= config.mention_linking.min_match_score:
                mentions.append(Mention(
                    text=cand.alias,
                    chapter=raw_line.chapter,
                    paragraph=raw_line.paragraph,
                    line_idx=i,
                    char_start=raw_line.char_start + cand.start,
                    char_end=raw_line.char_start + cand.end,
                    is_pronoun=False,
                    resolved_to=cand.char_id,
                ))

        # Update current POV from mentions in this line (non-italic lines establish POV)
        if mentions and not raw_line.italic:
            current_pov = mentions[0].resolved_to

        # 2. Location Cue
        loc_cue = None
        loc_inherited = False

        if config.setting.method in ("rules", "hybrid"):
            loc_cue = _detect_setting_rules(raw_line.text)

        if loc_cue is None and config.setting.method in ("embedding", "hybrid"):
            loc_cue = _detect_setting_embedding(raw_line.text, config.setting.embedding_threshold)

        if loc_cue is None and config.setting.inherit:
            loc_cue = current_setting
            loc_inherited = True
        elif loc_cue is not None:
            current_setting = loc_cue
            loc_inherited = False

        # 3. Time Cue
        time_cue = None
        time_inherited = False

        if config.time.method in ("rules", "hybrid"):
            time_cue = _detect_time_rules(raw_line.text)

        # dateparser method would go here if implemented

        if time_cue is None and config.time.inherit:
            time_cue = current_time
            time_inherited = True
        elif time_cue is not None:
            current_time = time_cue
            time_inherited = False

        # 4. POV Detection
        pov_character = None
        if config.pov.track_explicit:
            if raw_line.italic:
                # Italic line: use current POV (from previous explicit mention)
                if mentions:
                    # Explicit mention in italic line overrides
                    pov_character = mentions[0].resolved_to
                    current_pov = pov_character
                else:
                    # No explicit mention: inherit current POV
                    pov_character = current_pov
            elif mentions:
                # Non-italic line with mentions: could be POV (narration focus)
                # But don't set pov_character for narration unless it's explicit
                pass

        # Build CuedLine
        cued_lines.append(CuedLine(
            raw_line=raw_line,
            mentions=mentions,
            loc_cue=loc_cue,
            time_cue=time_cue,
            time_inherited=time_inherited,
            loc_inherited=loc_inherited,
            pov_character=pov_character,
        ))

    return cued_lines


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def preprocess_to_cues(
    source: str,
    config: CuesConfig | None = None,
) -> tuple[list[CuedLine], CharacterInventory]:
    """Run Stage 0 + Stage 1 + Stage 2 + Stage 3."""
    from src.converterv2.c0_preprocess import preprocess
    from src.converterv2.c1_inventory import build_inventory, CharacterConfig
    from src.converterv2.c2_boundary import split_boundary

    prep_result = preprocess(source, config.preprocess if config else None, is_text=True)
    inventory = build_inventory(prep_result, config.characters if config else CharacterConfig())
    beats = split_boundary(prep_result, config.boundary if config else None)
    cues = annotate_cues(beats, inventory, config)
    return cues, inventory


if __name__ == "__main__":
    import sys
    from src.converterv2.c0_preprocess import preprocess
    from src.converterv2.c1_inventory import build_inventory, CharacterConfig
    from src.converterv2.c2_boundary import split_boundary, BoundaryConfig

    text = sys.argv[1] if len(sys.argv) > 1 else (
        "Chapter 1\n\n"
        'Lin Feng stood in the sect courtyard. "I will win," he said.\n\n'
        "*The morning light glinted on his blade,* he thought.\n\n"
        'The elder nodded. "Good."\n\n'
        "***\n\n"
        "The forest at night was dangerous. Lin Feng walked carefully.\n\n"
        '"Who goes there?" a guard asked.'
    )

    prep = preprocess(text, is_text=True)
    inv = build_inventory(prep, CharacterConfig(min_mentions_for_character=1))
    beats = split_boundary(prep)
    cues = annotate_cues(beats, inv)

    print(f"Characters: {len(inv.characters)}")
    for c in inv.characters:
        print(f"  {c.id}: {c.canonical_name}")

    print(f"\nCued Lines: {len(cues)}")
    for i, cl in enumerate(cues):
        tags = []
        if cl.raw_line.quoted: tags.append("Q")
        if cl.raw_line.italic: tags.append("I")
        if cl.raw_line.scare_quote: tags.append("SQ")
        if cl.raw_line.group_id: tags.append(f"G{cl.raw_line.group_id}")
        if cl.loc_cue: tags.append(f"LOC:{cl.loc_cue}")
        if cl.time_cue: tags.append(f"TIME:{cl.time_cue.value}")
        if cl.pov_character: tags.append(f"POV:{cl.pov_character}")
        tag_str = f"[{'/'.join(tags)}]" if tags else "[N]"
        mentions_str = ", ".join(f"{m.text}→{m.resolved_to}" for m in cl.mentions)
        print(f"  {i:2d} {tag_str} | {cl.raw_line.text}")
        if mentions_str:
            print(f"      mentions: {mentions_str}")