"""Configuration management for Pipeline 1 v2 (Converter).

Loads YAML configs, provides typed config objects for each stage,
and supports overrides via CLI/env.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional
import yaml


# --------------------------------------------------------------------------- #
# Default Constants
# --------------------------------------------------------------------------- #

# Default title prefixes (xianxia/xuanhuan + general) — WITHOUT periods
DEFAULT_TITLE_PREFIXES: tuple[str, ...] = (
    # Compound prefixes (checked first, longest match wins)
    "young master", "senior brother", "junior brother", "senior sister", "junior sister",
    "sect master", "patriarch", "matriarch", "daoist master",
    # Cultivation titles
    "senior", "elder", "master", "lord", "lady",
    "prince", "princess", "emperor", "empress", "general", "commander",
    "ancestor", "daoist", "venerable", "reverend", "sage", "immortal", "cultivator",
    # Family/relation
    "brother", "sister", "uncle", "aunt", "grandfather", "grandmother",
    "father", "mother", "son", "daughter", "cousin",
    # Generic
    "mr", "mrs", "ms", "dr", "prof", "sir", "madam",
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
TITLE_PREFIXES_WITH_PERIODS = DEFAULT_TITLE_PREFIXES + (
    "dr.", "mr.", "mrs.", "ms.", "prof.", "rev.", "fr.", "sr.", "br.",
)

# Role patterns
DEFAULT_ROLE_PATTERNS = (
    r"\bthe\s+(elder|master|patriarch|matriarch|senior|junior|ancestor|daoist|venerable|reverend|sage|immortal|cultivator|lord|lady|prince|princess|emperor|empress|general|commander|sect\s+master|guard|servant|maid|butler|steward|deacon|protector|enforcer|elder|disciple|student|apprentice)\b",
    r"\ba\s+(guard|servant|maid|butler|steward|deacon|protector|enforcer|elder|disciple|student|apprentice|warrior|soldier|knight|mage|priest|healer|assassin|thief|merchant|scholar|farmer|hunter)\b",
    r"\b(sect\s+master|clan\s+leader|family\s+head|tribe\s+chief|alliance\s+leader)\b",
)


# --------------------------------------------------------------------------- #
# Stage Configs (typed, frozen)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PreprocessConfig:
    single_newline_paragraphs: bool = False
    drop_noise: bool = True
    extra_noise_patterns: tuple[str, ...] = ()
    quote_pairs: dict[str, str] = field(default_factory=lambda: {
        "“": "”",  # “ ”
        '"': '"',
        "「": "」",  # 「 」
        "『": "』",  # 『 』
        "«": "»",  # « »
    })


@dataclass(frozen=True)
class CharacterConfig:
    ner_model: Literal["spacy_sm", "spacy_trf", "flair"] = "spacy_sm"
    coref_model: Literal["fastcoref", "lingmess", "none"] = "fastcoref"
    fuzzy_threshold: int = 85
    title_prefixes: tuple[str, ...] = TITLE_PREFIXES_WITH_PERIODS
    min_mentions_for_character: int = 2
    role_patterns: tuple[str, ...] = DEFAULT_ROLE_PATTERNS
    narrator_detection: bool = True
    narrator_min_consistency: float = 0.8


@dataclass(frozen=True)
class BeatsConfig:
    """Stage 2: Line splitting configuration."""
    sentence_splitter: Literal["spacy", "pysbd"] = "spacy"
    quote_pairs: dict[str, str] = field(default_factory=lambda: {
        "“": "”",
        '"': '"',
        "«": "»",
    })
    custom_attribution_verbs: tuple[str, ...] = ()
    max_attribution_distance: int = 200
    scare_quote_threshold: int = 4
    scare_quote_max_tag_distance: int = 200


@dataclass(frozen=True)
class MentionLinkingConfig:
    min_match_score: int = 8
    context_weights: "ContextWeights" = field(default_factory=lambda: ContextWeights())


@dataclass(frozen=True)
class ContextWeights:
    quoted_dialogue: int = 10
    italic_thought: int = 8
    narration: int = 0
    scare_quote: int = -5
    near_attribution_tag: int = 5


@dataclass(frozen=True)
class SettingConfig:
    method: Literal["rules", "embedding", "hybrid"] = "hybrid"
    embedding_threshold: float = 0.65
    keyword_dict_path: str = "auto"
    inherit: bool = True
    reset_on_scene_break: bool = True


@dataclass(frozen=True)
class TimeConfig:
    method: Literal["rules", "dateparser"] = "rules"
    inherit: bool = True
    reset_on_scene_break: bool = True


@dataclass(frozen=True)
class POVConfig:
    track_explicit: bool = True
    track_dialogue_speaker: bool = True


@dataclass(frozen=True)
class CuesConfig:
    """Stage 3: Cue annotation configuration."""
    mention_linking: MentionLinkingConfig = field(default_factory=MentionLinkingConfig)
    setting: SettingConfig = field(default_factory=SettingConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    pov: POVConfig = field(default_factory=POVConfig)


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration."""
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    characters: CharacterConfig = field(default_factory=CharacterConfig)
    beats: BeatsConfig = field(default_factory=BeatsConfig)
    cues: CuesConfig = field(default_factory=CuesConfig)

    # Runtime
    source_path: str = ""
    is_text: bool = False
    output_path: Optional[str] = None


# --------------------------------------------------------------------------- #
# Default Setting Prototypes
# --------------------------------------------------------------------------- #

DEFAULT_SETTING_PROTOTYPES: list[str] = [
    # Cultivation settings
    "sect courtyard", "training ground", "alchemy lab", "spirit beast forest",
    "ancient ruins", "secret realm", "cultivation cave", "meditation chamber",
    "auction house", "pill hall", "scripture pavilion", "disciplinary hall",
    "grand hall", "throne room", "palace garden", "imperial palace",
    # General settings
    "forest at night", "forest day", "mountain path", "city street",
    "restaurant", "inn bedroom", "tavern", "market", "battlefield",
    "cave", "river", "lake", "cliff", "valley", "desert", "snowfield",
    # Indoor
    "bedroom", "study", "meeting room", "dining hall", "library",
    "laboratory", "workshop", "prison cell", "dungeon",
]


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

_DOC_BOUNDARY = "\f"  # inserted between EPUB documents / chapter files


# --------------------------------------------------------------------------- #
# Config Loading
# --------------------------------------------------------------------------- #

def load_config(path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    return PipelineConfig(
        preprocess=_build_preprocess_config(raw.get("preprocess", {})),
        classifier=_build_classifier_config(raw.get("classifier", {})),
        characters=_build_character_config(raw.get("characters", {})),
        beats=_build_beats_config(raw.get("beats", {})),
        cues=_build_cues_config(raw.get("cues", {})),
        emotions=_build_emotion_config(raw.get("emotions", {})),
        segmenter=_build_segmenter_config(raw.get("segmenter", {})),
        exporter=_build_exporter_config(raw.get("exporter", {})),
    )


def _build_preprocess_config(cfg: dict) -> PreprocessConfig:
    return PreprocessConfig(
        single_newline_paragraphs=cfg.get("single_newline_paragraphs", False),
        drop_noise=cfg.get("drop_noise", True),
        extra_noise_patterns=tuple(cfg.get("extra_noise_patterns", [])),
        quote_pairs=cfg.get("quote_pairs", {}),
    )


def _build_character_config(cfg: dict) -> CharacterConfig:
    title_prefixes = cfg.get("title_prefixes", [])
    if not title_prefixes:
        title_prefixes = TITLE_PREFIXES_WITH_PERIODS
    return CharacterConfig(
        ner_model=cfg.get("ner_model", "spacy_sm"),
        coref_model=cfg.get("coref_model", "fastcoref"),
        fuzzy_threshold=cfg.get("fuzzy_threshold", 85),
        title_prefixes=tuple(title_prefixes),
        min_mentions_for_character=cfg.get("min_mentions_for_character", 2),
        role_patterns=tuple(cfg.get("role_patterns", [])),
        narrator_detection=cfg.get("narrator_detection", True),
        narrator_min_consistency=cfg.get("narrator_min_consistency", 0.8),
    )


def _build_beats_config(cfg: dict) -> BeatsConfig:
    quote_pairs = cfg.get("quote_pairs", {})
    if not quote_pairs:
        quote_pairs = {
            "“": "”",
            '"': '"',
            "«": "»",
        }
    return BeatsConfig(
        sentence_splitter=cfg.get("sentence_splitter", "spacy"),
        quote_pairs=quote_pairs,
        custom_attribution_verbs=tuple(cfg.get("custom_attribution_verbs", [])),
        max_attribution_distance=cfg.get("max_attribution_distance", 200),
        scare_quote_threshold=cfg.get("scare_quote_threshold", 4),
        scare_quote_max_tag_distance=cfg.get("scare_quote_max_tag_distance", 200),
    )


def _build_cues_config(cfg: dict) -> CuesConfig:
    ml_cfg = cfg.get("mention_linking", {})
    ctx_weights = ml_cfg.get("context_weights", {})
    mention_linking = MentionLinkingConfig(
        min_match_score=ml_cfg.get("min_match_score", 8),
        context_weights=ContextWeights(
            quoted_dialogue=ctx_weights.get("quoted_dialogue", 10),
            italic_thought=ctx_weights.get("italic_thought", 8),
            narration=ctx_weights.get("narration", 0),
            scare_quote=ctx_weights.get("scare_quote", -5),
            near_attribution_tag=ctx_weights.get("near_attribution_tag", 5),
        ),
    )

    setting_cfg = cfg.get("setting", {})
    setting = SettingConfig(
        method=setting_cfg.get("method", "hybrid"),
        embedding_threshold=setting_cfg.get("embedding_threshold", 0.65),
        keyword_dict_path=setting_cfg.get("keyword_dict_path", "auto"),
        inherit=setting_cfg.get("inherit", True),
        reset_on_scene_break=setting_cfg.get("reset_on_scene_break", True),
    )

    time_cfg = cfg.get("time", {})
    time_config = TimeConfig(
        method=time_cfg.get("method", "rules"),
        inherit=time_cfg.get("inherit", True),
        reset_on_scene_break=time_cfg.get("reset_on_scene_break", True),
    )

    pov_cfg = cfg.get("pov", {})
    pov = POVConfig(
        track_explicit=pov_cfg.get("track_explicit", True),
        track_dialogue_speaker=pov_cfg.get("track_dialogue_speaker", True),
    )

    return CuesConfig(
        mention_linking=mention_linking,
        setting=setting,
        time=time_config,
        pov=pov,
    )


def create_default_config() -> PipelineConfig:
    """Create a default configuration with all defaults."""
    return PipelineConfig(
        characters=CharacterConfig(title_prefixes=TITLE_PREFIXES_WITH_PERIODS),
    )


def merge_config(base: PipelineConfig, overrides: dict) -> PipelineConfig:
    """Merge override dict into base config (for CLI/env overrides)."""
    return PipelineConfig(
        preprocess=_merge_dataclass(base.preprocess, overrides.get("preprocess", {})),
        characters=_merge_dataclass(base.characters, overrides.get("characters", {})),
        source_path=overrides.get("source_path", base.source_path),
        is_text=overrides.get("is_text", base.is_text),
        output_path=overrides.get("output_path", base.output_path),
    )


def _merge_dataclass(obj, overrides: dict):
    """Create new dataclass instance with overrides applied."""
    if not overrides:
        return obj
    fields = {f.name: getattr(obj, f.name) for f in obj.__dataclass_fields__.values()}
    fields.update(overrides)
    return obj.__class__(**fields)