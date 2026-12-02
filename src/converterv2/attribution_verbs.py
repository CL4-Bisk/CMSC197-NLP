"""Attribution verb lists for dialogue tag detection.

Default English verbs + configurable additions from pipeline1.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

# Default attribution verbs (common in web novels)
DEFAULT_ATTRIBUTION_VERBS: list[str] = [
    # Speech
    "said", "asked", "replied", "answered", "responded",
    "whispered", "murmured", "muttered", "hissed",
    "shouted", "yelled", "screamed", "cried", "called",
    "exclaimed", "declared", "announced", "proclaimed",
    "stated", "noted", "remarked", "commented", "observed",
    "continued", "added", "went on", "paused",
    # Manner
    "laughed", "chuckled", "snorted", "scoffed", "sneered",
    "snarled", "growled", "grumbled", "complained",
    "sighed", "groaned", "moaned", "gasped",
    # Thought (for monologue)
    "thought", "wondered", "mused", "pondered", "considered",
    "realized", "remembered", "recalled",
    # Narration tags
    "narrated", "described", "explained",
]

# Verbs that strongly indicate attribution (vs. incidental)
STRONG_ATTRIBUTION_VERBS: set[str] = {
    "said", "asked", "replied", "answered", "responded",
    "whispered", "shouted", "yelled", "screamed", "cried",
    "exclaimed", "declared", "murmured", "hissed",
    "continued", "added",
}

# Patterns that are NOT attribution (false positive filters)
NON_ATTRIBUTION_PATTERNS: list[str] = [
    r"\b(say|said)\b.*\b(to|that|if|whether)\b",      # "say that...", "said to..."
    r"\b(tell|told)\b.*\b(me|him|her|them|us)\b",      # "told me..."
    r"\b(ask|asked)\b.*\b(about|for)\b",               # "asked about..."
    r"\b(called|named|dubbed)\b.*\b(it|him|her|them|this|that)\s+(a|an)\b",  # "called it a..."
    r"\b(known|named|called)\s+as\b",                   # "known as..."
]


@dataclass(frozen=True)
class AttributionVerbConfig:
    """Configuration for attribution verb detection."""
    verbs: tuple[str, ...] = tuple(DEFAULT_ATTRIBUTION_VERBS)
    case_sensitive: bool = False
    max_distance_chars: int = 200  # max chars from quote to tag

    @property
    def verb_set(self) -> set[str]:
        return set(v.lower() for v in self.verbs)

    @property
    def strong_verb_set(self) -> set[str]:
        return STRONG_ATTRIBUTION_VERBS


def build_verb_config(custom_verbs: Iterable[str] | None = None) -> AttributionVerbConfig:
    """Build config merging defaults with custom verbs."""
    verbs = list(DEFAULT_ATTRIBUTION_VERBS)
    if custom_verbs:
        verbs.extend(v for v in custom_verbs if v not in verbs)
    return AttributionVerbConfig(verbs=tuple(verbs))


def make_attribution_regex(config: AttributionVerbConfig) -> str:
    """Build regex pattern for attribution verb detection."""
    # Sort by length descending (longest match first)
    sorted_verbs = sorted(config.verb_set, key=len, reverse=True)
    # Escape for regex
    escaped = [re.escape(v) for v in sorted_verbs]
    return r"\b(" + "|".join(escaped) + r")\b"


import re  # noqa: E402

# Pre-compiled patterns for common non-attribution filters
_NON_ATTRIB_RE = [re.compile(p, re.I) for p in NON_ATTRIBUTION_PATTERNS]


def is_attribution_context(text: str, verb_match: re.Match, config: AttributionVerbConfig) -> bool:
    """Check if a verb match is actually an attribution tag (not incidental)."""
    verb = verb_match.group(0).lower()

    # Strong verbs are more likely to be attribution
    if verb in config.strong_verb_set:
        return True

    # Check false positive patterns around the match
    start, end = verb_match.span()
    context = text[max(0, start - 50):end + 50]
    for pattern in _NON_ATTRIB_RE:
        if pattern.search(context):
            return False

    return True


if __name__ == "__main__":
    # Quick test
    cfg = build_verb_config(["spoke", "uttered"])
    print(f"Verbs: {len(cfg.verbs)}")
    print(f"Regex: {make_attribution_regex(cfg)[:100]}...")