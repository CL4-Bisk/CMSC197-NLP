"""Shared constants for Pipeline 1 v2.

Single source of truth for verb lists, patterns, and other reusable constants
used across multiple stages.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.converter.models import TimeOfDay

DEFAULT_CANONICAL_EMOTIONS: frozenset[str] = frozenset({
    "neutral",
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
})


def load_canonical_emotions(path: str | Path = "configs/emotions.yaml") -> frozenset[str]:
    """Load the canonical emotion labels used by export and validation."""
    config_path = Path(path)
    if config_path.exists():
        with config_path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        configured = data.get("canonical_emotions")
        if configured:
            return frozenset(configured)
    return DEFAULT_CANONICAL_EMOTIONS


# --------------------------------------------------------------------------- #
# Attribution Verbs
# --------------------------------------------------------------------------- #

# Default attribution verbs (common in web novels)
DEFAULT_ATTRIBUTION_VERBS: tuple[str, ...] = (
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
)

# Verbs that strongly indicate attribution (vs. incidental)
STRONG_ATTRIBUTION_VERBS: frozenset[str] = frozenset({
    "said", "asked", "replied", "answered", "responded",
    "whispered", "shouted", "yelled", "screamed", "cried",
    "exclaimed", "declared", "murmured", "hissed",
    "continued", "added",
})

# Patterns that are NOT attribution (false positive filters)
NON_ATTRIBUTION_PATTERNS: tuple[str, ...] = (
    r"\b(say|said)\b.*\b(to|that|if|whether)\b",      # "say that...", "said to..."
    r"\b(tell|told)\b.*\b(me|him|her|them|us)\b",      # "told me..."
    r"\b(ask|asked)\b.*\b(about|for)\b",               # "asked about..."
    r"\b(called|named|dubbed)\b.*\b(it|him|her|them|this|that)\s+(a|an)\b",  # "called it a..."
    r"\b(known|named|called)\s+as\b",                   # "known as..."
)

# Pre-compiled patterns for common non-attribution filters
_NON_ATTRIB_RE: tuple[re.Pattern, ...] = tuple(
    re.compile(p, re.I) for p in NON_ATTRIBUTION_PATTERNS
)


@dataclass(frozen=True)
class AttributionVerbConfig:
    """Configuration for attribution verb detection."""
    verbs: tuple[str, ...] = DEFAULT_ATTRIBUTION_VERBS
    case_sensitive: bool = False
    max_distance_chars: int = 200  # max chars from quote to tag

    @property
    def verb_set(self) -> frozenset[str]:
        return frozenset(v.lower() for v in self.verbs)

    @property
    def strong_verb_set(self) -> frozenset[str]:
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


# --------------------------------------------------------------------------- #
# Title Prefixes (used in Stage 0, 1, 4)
# --------------------------------------------------------------------------- #

# Default title prefixes (xianxia/xuanhuan + general) — WITHOUT periods
DEFAULT_TITLE_PREFIXES: tuple[str, ...] = (
    # Compound prefixes (checked first, longest match wins)
    "young master", "senior brother", "junior brother", "senior sister", "junior sister",
    "sect master", "patriarch", "matriarch", "daoist master",
    # Cultivation titles
    "senior", "elder", "master", "lord", "lady",
    "prince", "princess", "emperor", "empress", "general", "commander",
    "ancestor", "daoist", "venerable", "reverend", "immortal", "cultivator",
    # Family/relation (REMOVED: "father", "mother", "son", "daughter" - too common as nouns)
    "brother", "sister", "uncle", "aunt", "grandfather", "grandmother",
    "cousin",
    # Generic
    "the", "mr", "mrs", "ms", "dr", "prof", "sir", "madam",
    # Japanese honorifics
    "san", "kun", "chan", "senpai", "sensei", "sama", "dono",
    "nii-san", "nee-san", "oniisan", "oneesan", "oniichan", "oneechan",
    "ojiisan", "obaasan", "ojisan", "obasan",
    # Korean honorifics
    "ssi", "nim", "gun", "yang",
    "oppa", "unnie", "hyung", "noona", "sunbae", "hubae",
    "ajusshi", "ajumma", "halabeoji", "halmeoni",
)

# Title prefixes WITH periods for stripping
TITLE_PREFIXES_WITH_PERIODS: tuple[str, ...] = DEFAULT_TITLE_PREFIXES + (
    "dr.", "mr.", "mrs.", "ms.", "prof.", "rev.", "fr.", "sr.", "br.",
)

# Role patterns for character detection
DEFAULT_ROLE_PATTERNS: tuple[str, ...] = (
    r"\bthe\s+(elder|master|patriarch|matriarch|senior|junior|ancestor|daoist|venerable|reverend|sage|immortal|cultivator|lord|lady|prince|princess|emperor|empress|general|commander|sect\s+master|guard|servant|maid|butler|steward|deacon|protector|enforcer|elder|disciple|student|apprentice)\b",
    r"\ba\s+(guard|servant|maid|butler|steward|deacon|protector|enforcer|elder|disciple|student|apprentice|warrior|soldier|knight|mage|priest|healer|assassin|thief|merchant|scholar|farmer|hunter)\b",
    r"\b(sect\s+master|clan\s+leader|family\s+head|tribe\s+chief|alliance\s+leader)\b",
)

# --------------------------------------------------------------------------- #
# Quote Pairs
# --------------------------------------------------------------------------- #

DEFAULT_QUOTE_PAIRS: dict[str, str] = {
    "“": "”",  # curly double
    '"': '"',   # straight double
    "«": "»",   # guillemets
}

CJK_QUOTE_PAIRS: dict[str, str] = {
    "「": "」",  # corner brackets
    "『": "』",  # double corner brackets
}

# Additional quote pairs (kept minimal to avoid false positives)
# These are opt-in via config; not in ALL_QUOTE_PAIRS by default
OPTIONAL_QUOTE_PAIRS: dict[str, str] = {
    "‹": "›",       # ‹ › (single guillemets)
    # The following are REMOVED from defaults due to false positives:
    # "[": "]",       # [ ] - captures [System], [Quest], etc.
    # "»": "«",       # » « - reverse guillemets, rarely used
    # "(": ")",       # ( ) - captures parentheticals like (quietly)
    # "{": "}",       # { } - braces
    # "《": "》",      # 《 》 - Chinese book title marks, not dialogue
    # "〈": "〉",      # 〈 〉 - Chinese angle brackets, not dialogue
}

# Default set used by pipeline (all standard pairs)
ALL_QUOTE_PAIRS: dict[str, str] = {**DEFAULT_QUOTE_PAIRS, **CJK_QUOTE_PAIRS, **OPTIONAL_QUOTE_PAIRS}


# --------------------------------------------------------------------------- #
# Scene Break Patterns
# --------------------------------------------------------------------------- #

SCENE_BREAK_PATTERNS: tuple[str, ...] = (
    r"^\s*\*{3,}\s*$",           # *** or ******
    r"^\s*\*\s*\*\s*\*\s*$",     # * * *
    r"^\s*-\s*-\s*-\s*$",        # - - -
    r"^\s*~\s*~\s*~\s*$",        # ~ ~ ~
    r"^\s*#{3,}\s*$",            # ### or #####
    r"^\s*\+{3,}\s*$",           # +++
    r"^\s*={3,}\s*$",            # ===
    r"^\s*[◆◇]{3,}\s*$",         # ◆◇◆ or ◆◆◆ etc.
    r"^\s*===\s*$",              # ===
    r"^\s*\+\+\+\s*$",           # +++
    r"^\s*[◆◇◆◇◆]\s*$",         # ◆◇◆◇◆
    r"^\s*[※★✱✲✳]{3,}\s*$",  # ※※※, ★★★, ✱✱✱, ✲✲✲, ✳✳✳ (contiguous)
    r"^\s*(?:[※★✱✲✳]\s*){3,}$",  # ※ ※ ※, ★ ★ ★, etc. (spaced, 3+ symbols)
    r"^\s*[-=~*+#◆◇※★✱✲✳]{3,}\s*$",  # General: short line of only symbols/whitespace with 3+ symbols
    # Single decorative symbols used as scene breaks (Royal Road, etc.)
    r"^\s*[\*⁂※•·]\s*$",
)

# --------------------------------------------------------------------------- #
# Chapter Heading Patterns
# --------------------------------------------------------------------------- #

CHAPTER_HEADING_PATTERNS: tuple[str, ...] = (
    r"^(?:chapter|ch\.?|episode|ep\.?|prologue|epilogue)\s+[\dIVXLC]+",  # Chapter 1, Ch. 12, Episode 3
    r"^(?:chapter|ch\.?|episode|ep\.?|prologue|epilogue)\s+[\w\s]+",     # Chapter Twelve, Prologue
    r"^#\s+(?:chapter|ch\.?|episode|ep\.?|prologue|epilogue)\s+",        # # Chapter 1
    r"^(?:volume|vol\.?|book)\s+\d+",                                     # Volume 1, Vol. 2
)


# --------------------------------------------------------------------------- #
# Setting Keyword Dictionary (Stage 3)
# --------------------------------------------------------------------------- #
# Single source of truth for setting detection keywords.
# Maps setting name -> list of keywords that indicate that setting.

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

# Reverse index: keyword -> setting (built at module load)
_KEYWORD_TO_SETTING: dict[str, str] = {}
for _setting, _keywords in SETTING_KEYWORDS.items():
    for _kw in _keywords:
        _KEYWORD_TO_SETTING[_kw.lower()] = _setting

# Default setting prototypes - derived from SETTING_KEYWORDS keys
DEFAULT_SETTING_PROTOTYPES: tuple[str, ...] = tuple(SETTING_KEYWORDS.keys())

# --------------------------------------------------------------------------- #
# Time of Day Phrases (Stage 3)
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
# Document Boundary
# --------------------------------------------------------------------------- #

DOC_BOUNDARY: str = "\f"  # inserted between EPUB documents / chapter files


# --------------------------------------------------------------------------- #
# NER / POS Constants (Stage 1+)
# --------------------------------------------------------------------------- #

# spaCy entity labels for person detection
PERSON_LABELS: frozenset[str] = frozenset({"PERSON", "PER"})

# Syntactic dependencies that indicate a person entity
PERSON_DEPS: frozenset[str] = frozenset({
    "nsubj", "nsubjpass", "dobj", "pobj", "appos", "conj", "nmod", "npadvmod"
})

# Japanese nickname suffixes (used in Stage 1 stripping, Stage 2 false positives)
NICKNAME_SUFFIXES: tuple[str, ...] = (
    "tan", "chan", "kun", "san", "sama", "sempai", "senpai", "sensei",
    "chin", "rin", "nyan", "pyon", "maru", "cchi", "cchan",
)

# Korean honorific particles (standalone false positives)
KOREAN_HONORIFICS: tuple[str, ...] = (
    "ssi", "nim", "gun", "yang", "oppa", "unnie", "hyung", "noona", "sunbae", "hubae",
    "ajusshi", "ajumma", "halabeoji", "halmeoni",
)

# Known false positives for POS-based extraction (interjections, particles, etc.)
POS_FALSE_POSITIVES: frozenset[str] = frozenset({
    # Japanese particles/suffixes (standalone)
    "tan", "chan", "kun", "san", "sama", "sempai", "senpai", "sensei",
    "chin", "rin", "nyan", "pyon", "maru", "cchi", "cchan",
    # Korean particles
    "ssi", "nim", "gun", "yang", "oppa", "unnie", "hyung", "noona", "sunbae", "hubae",
    # Interjections / discourse markers
    "anywho", "oho", "ehh", "umm", "uhh", "ahh", "ohh", "wow", "hey", "yo", "oi",
    "ah", "eh", "uh", "hm", "hmm", "aha", "ooh", "yay", "yikes", "oops", "whoa",
    "damn", "hell", "crap", "ugh", "argh", "phew", "whew",
    # Discourse / filler
    "anyway", "well", "so", "then", "now", "right", "okay", "ok",
    # Quote artifacts
    "「umm", "「ehh", "「that", "「uhh", "「ahh",
    # Common words mis-tagged as PROPN
    "the", "a", "an", "and", "but", "or", "if", "this", "that",
    "he", "she", "it", "they", "we", "you", "i",
})

# Pronouns (for coreference resolution)
# Includes 1st, 2nd, 3rd person pronouns for coref matching
PRONOUNS: frozenset[str] = frozenset({
    # 1st person
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    # 2nd person
    "you", "your", "yours", "yourself", "yourselves",
    # 3rd person
    "he", "she", "they", "him", "her", "them", "his", "hers", "theirs",
    "himself", "herself", "themselves", "it", "its", "itself",
})

# Pronouns that should NEVER become character or narrator names
# This stoplist prevents function words from being mistaken for names
PRONOUN_STOPLIST: frozenset[str] = frozenset({
    # 1st person
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "i'm", "i'd", "i'll", "i've",
    # 2nd person
    "you", "your", "yours", "yourself", "yourselves",
    # 3rd person
    "he", "she", "they", "him", "her", "them", "his", "hers", "theirs",
    "himself", "herself", "themselves", "it", "its", "itself",
    # Common contractions
    "he's", "she's", "it's", "they're", "we're", "you're",
    "he'd", "she'd", "it'd", "they'd", "we'd", "you'd",
    "he'll", "she'll", "it'll", "they'll", "we'll", "you'll",
})

# Common Chinese surnames (for name convention detection)
COMMON_CHINESE_SURNAMES: frozenset[str] = frozenset({
    "lin", "wang", "li", "zhang", "liu", "chen", "yang", "huang", "zhao", "wu",
    "zhou", "xu", "sun", "ma", "zhu", "hu", "guo", "he", "gao", "luo",
    "zheng", "liang", "xie", "tang", "song", "deng", "han", "feng", "cao",
    "peng", "xue", "ye", "lv", "yu", "jiang", "cai", "jia", "dong", "cheng",
})

# Common Chinese compound surnames
COMPOUND_CHINESE_SURNAMES: frozenset[str] = frozenset({
    "ouyang", "sima", "zhuge", "xiahou", "dongfang", "shangguan", "huangfu",
})


if __name__ == "__main__":
    # Quick test
    cfg = build_verb_config(["spoke", "uttered"])
    print(f"Verbs: {len(cfg.verbs)}")
    print(f"Regex length: {len(make_attribution_regex(cfg))}")
    print(f"Title prefixes: {len(TITLE_PREFIXES_WITH_PERIODS)}")
    print(f"Quote pairs: {list(ALL_QUOTE_PAIRS.keys())}")
