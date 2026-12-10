"""Configuration management for Pipeline 1 v2 (Converter).

Loads YAML configs, provides typed config objects for each stage,
and supports overrides via CLI/env.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional
import yaml

from src.converter.constants import (
    ALL_QUOTE_PAIRS,
    DEFAULT_ROLE_PATTERNS,
    DEFAULT_SETTING_PROTOTYPES,
    DOC_BOUNDARY,
    TITLE_PREFIXES_WITH_PERIODS,
)


# --------------------------------------------------------------------------- #
# Stage Configs (typed, frozen)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PreprocessConfig:
    single_newline_paragraphs: bool = False
    drop_noise: bool = True
    extra_noise_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class NarratorConfig:
    """Narrator (POV character) detection configuration (Stage 1).

    Analyzes NARRATION ONLY (text outside quotes) to identify the POV character.
    Does NOT create a separate narrator entity; marks existing character with
    is_narrator=True and first_person=True.
    """
    enabled: bool = True
    # First-person pronoun rate in narration (per 100 tokens outside quotes)
    min_fp_rate_per_100: float = 1.0
    # Minimum ratio of narration paragraphs containing first-person pronouns
    min_fp_paragraph_ratio: float = 0.15
    # Method to identify POV character from narration mentions
    pov_identification: Literal["most_mentioned", "first_person_pronoun"] = "first_person_pronoun"
    # Require both signals (AND) or either (OR) - True prevents false positives from isolated FP slip-ups
    require_both_signals: bool = True


@dataclass(frozen=True)
class CharacterConfig:
    ner_model: Literal["spacy_sm", "spacy_trf", "flair"] = "spacy_sm"
    coref_model: Literal["fastcoref", "lingmess", "none"] = "fastcoref"
    fuzzy_threshold: int = 85
    # Title prefixes matching configs/pipeline1.yaml (without periods; _strip_titles handles both)
    title_prefixes: tuple[str, ...] = (
        "young master", "senior brother", "junior brother", "senior sister", "junior sister",
        "sect master", "patriarch", "matriarch", "daoist master", "senior", "elder", "master",
        "lord", "lady", "prince", "princess", "emperor", "empress", "general", "commander",
        "ancestor", "daoist", "venerable", "reverend", "sage", "immortal", "cultivator",
        "brother", "sister", "uncle", "aunt", "grandfather", "grandmother", "father", "mother",
        "son", "daughter", "cousin", "mr", "mrs", "ms", "dr", "prof", "sir", "madam",
    )
    min_mentions_for_character: int = 2
    role_patterns: tuple[str, ...] = ()
    narrator: NarratorConfig = field(default_factory=NarratorConfig)
    # DEPRECATED: kept for backward compat, not used with new metrics
    narrator_detection: bool = True
    narrator_min_consistency: float = 0.8


@dataclass(frozen=True)
class BoundaryConfig:
    """Stage 2: Line splitting / boundary detection configuration."""
    sentence_splitter: Literal["spacy", "pysbd"] = "spacy"
    quote_pairs: dict[str, str] = field(default_factory=lambda: ALL_QUOTE_PAIRS)
    custom_attribution_verbs: tuple[str, ...] = ()
    max_attribution_distance: int = 200
    scare_quote_threshold: int = 4
    scare_quote_max_tag_distance: int = 200


@dataclass(frozen=True)
class SpeakerConfig:
    """Stage 4: Speaker attribution configuration."""
    attribution_window: int = 3
    use_alternation: bool = True
    # Minimum confidence to assign a speaker (below = unknown)
    min_confidence: float = 0.7
    # LLM fallback (future)
    llm_fallback: bool = False
    llm_model: str = "gpt-4o-mini"
    llm_confidence_threshold: float = 0.7


@dataclass(frozen=True)
class DialogueConfig:
    """Stage 5: Dialogue normalization configuration."""
    # D1: Classification method
    classifier: Literal["rules", "bart_zeroshot"] = "rules"
    confidence_threshold: float = 0.7
    device: str = "auto"
    batch_size: int = 16
    # D2: LLM rewriting (stubbed)
    llm_fallback: bool = False
    llm_model: str = "gpt-4o-mini"
    llm_confidence_threshold: float = 0.7
    # Quote merging
    merge_adjacent_same_speaker: bool = True
    # Thought classification
    thought_min_words: int = 3


@dataclass(frozen=True)
class MentionLinkingConfig:
    min_match_score: int = 3
    context_weights: "ContextWeights" = field(default_factory=lambda: ContextWeights())


@dataclass(frozen=True)
class ContextWeights:
    quoted_dialogue: int = 10
    italic_thought: int = 8
    narration: int = 3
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
    # First-person narrator: default POV = narrator_id for unquoted lines
    # Only active when a narrator character exists
    first_person_narrator: bool = True


@dataclass(frozen=True)
class CuesConfig:
    """Stage 3: Cue annotation configuration."""
    mention_linking: MentionLinkingConfig = field(default_factory=MentionLinkingConfig)
    setting: SettingConfig = field(default_factory=SettingConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    pov: POVConfig = field(default_factory=POVConfig)


@dataclass(frozen=True)
class EmotionConfig:
    model: Literal["nrc", "distilroberta", "go_emotions"] = "distilroberta"
    return_spans: bool = True
    min_words_for_emotion: int = 1
    dominant_top_k: int = 1
    device: str = "auto"
    batch_size: int = 16


@dataclass(frozen=True)
class SegmentConfig:
    """Stage 7: Scenario/Event segmentation configuration.

    Hard boundaries (always enforced):
    - scene_break_boundary: break at scene_break_before
    - chapter_boundary: break at chapter boundaries
    - location_change_boundary: break when loc_cue changes SIGNIFICANTLY (not inherited)

    Soft boundaries (only create segment if resulting segment meets min_segment_lines):
    - time_change_boundary: break when time_cue changes (explicit, not inherited)
    - pov_change_boundary: break when pov_character changes (explicit, not inherited)
    - character_presence_change: break when Jaccard similarity drops below threshold

    Embedding tiebreaker (optional):
    - use_embeddings: enable cosine-similarity drop detection
    - embedding_threshold: cosine similarity threshold for boundary

    Event grouping:
    - event_grouping: "chapter" | "time_gap" | "character_arc"
    - max_gap_lines: for "time_gap", gap > this starts new event
    """
    # Hard boundary triggers
    scene_break_boundary: bool = True
    chapter_boundary: bool = True
    location_change_boundary: bool = True

    # Soft boundary triggers (require min_segment_lines)
    time_change_boundary: bool = False
    pov_change_boundary: bool = False
    character_presence_change: bool = False

    # Character presence window
    presence_window: int = 5
    presence_jaccard_threshold: float = 0.3

    # Embedding tiebreaker (optional)
    use_embeddings: bool = True
    embedding_threshold: float = 0.65
    embedding_model: str = "all-MiniLM-L6-v2"

    # Minimum segment size
    min_segment_lines: int = 3

    # Event grouping
    event_grouping: Literal["chapter", "time_gap", "character_arc"] = "chapter"
    max_gap_lines: int = 50


@dataclass(frozen=True)
class ExporterConfig:
    format: Literal["json", "renpy", "both"] = "json"
    output_dir: str = "data/output"
    dialogue_box_limit: int = 280
    auto_split_long_lines: bool = True
    include_source_refs: bool = True
    include_emotions: bool = True
    include_stats: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration."""
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    characters: CharacterConfig = field(default_factory=CharacterConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    dialogue: DialogueConfig = field(default_factory=DialogueConfig)
    cues: CuesConfig = field(default_factory=CuesConfig)
    emotions: EmotionConfig = field(default_factory=EmotionConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    exporter: ExporterConfig = field(default_factory=ExporterConfig)

    # Runtime
    source_path: str = ""
    is_text: bool = False
    output_path: Optional[str] = None


# --------------------------------------------------------------------------- #
# Config Loading
# --------------------------------------------------------------------------- #

# Known top-level config sections
KNOWN_TOP_LEVEL_KEYS = {
    "preprocess", "characters", "boundary", "speaker", "dialogue",
    "cues", "emotions", "segment", "exporter",
}

# Known keys per section (for validation) - only direct keys, not nested structures
KNOWN_SECTION_KEYS = {
    "preprocess": {"single_newline_paragraphs", "drop_noise", "extra_noise_patterns"},
    "characters": {"ner_model", "coref_model", "fuzzy_threshold", "title_prefixes", "min_mentions_for_character",
                   "role_patterns", "narrator", "narrator_detection", "narrator_min_consistency"},
    "boundary": {"sentence_splitter", "quote_pairs", "custom_attribution_verbs", "max_attribution_distance",
                 "scare_quote_threshold", "scare_quote_max_tag_distance"},
    "speaker": {"attribution_window", "use_alternation", "min_confidence", "llm_fallback", "llm_model",
                "llm_confidence_threshold"},
    "dialogue": {"classifier", "confidence_threshold", "device", "batch_size", "llm_fallback", "llm_model",
                 "llm_confidence_threshold", "merge_adjacent_same_speaker", "thought_min_words"},
    "cues": {"mention_linking", "setting", "time", "pov"},
    "emotions": {"model", "return_spans", "min_words_for_emotion", "dominant_top_k", "device", "batch_size"},
    "segment": {"scene_break_boundary", "chapter_boundary", "time_change_boundary", "location_change_boundary", "pov_change_boundary",
                "character_presence_change", "presence_window", "presence_jaccard_threshold", "use_embeddings",
                "embedding_threshold", "embedding_model", "min_segment_lines", "min_segment_length",  # deprecated
                "event_grouping", "max_gap_lines"},
    "exporter": {"format", "output_dir", "dialogue_box_limit", "auto_split_long_lines", "include_source_refs",
                 "include_emotions", "include_stats"},
}


def _validate_config_keys(raw: dict, prefix: str = "") -> None:
    """Validate config keys, warn on unknown keys."""
    if prefix == "":
        # Top-level validation
        unknown = set(raw.keys()) - KNOWN_TOP_LEVEL_KEYS
        if unknown:
            import warnings
            warnings.warn(
                f"Unknown top-level config keys: {sorted(unknown)}",
                UserWarning,
                stacklevel=3,
            )
    else:
        # Section-level validation (direct keys only)
        known = KNOWN_SECTION_KEYS.get(prefix, set())
        unknown = set(raw.keys()) - known
        if unknown:
            import warnings
            warnings.warn(
                f"Unknown config keys in '{prefix}': {sorted(unknown)}",
                UserWarning,
                stacklevel=3,
            )


def load_config(path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    # Validate config keys
    _validate_config_keys(raw)
    for section in KNOWN_TOP_LEVEL_KEYS:
        if section in raw:
            _validate_config_keys(raw[section], section)

    return PipelineConfig(
        preprocess=_build_preprocess_config(raw.get("preprocess", {})),
        characters=_build_character_config(raw.get("characters", {})),
        boundary=_build_boundary_config(raw.get("boundary", {})),
        speaker=_build_speaker_config(raw.get("speaker", {})),
        dialogue=_build_dialogue_config(raw.get("dialogue", {})),
        cues=_build_cues_config(raw.get("cues", {})),
        emotions=_build_emotion_config(raw.get("emotions", {})),
        segment=_build_segment_config(raw.get("segment", {})),
        exporter=_build_exporter_config(raw.get("exporter", {})),
    )


def _build_preprocess_config(cfg: dict) -> PreprocessConfig:
    return PreprocessConfig(
        single_newline_paragraphs=cfg.get("single_newline_paragraphs", False),
        drop_noise=cfg.get("drop_noise", True),
        extra_noise_patterns=tuple(cfg.get("extra_noise_patterns", [])),
    )


def _build_character_config(cfg: dict) -> CharacterConfig:
    title_prefixes = cfg.get("title_prefixes", [])
    if not title_prefixes:
        title_prefixes = TITLE_PREFIXES_WITH_PERIODS

    # New nested narrator config
    narrator_cfg = cfg.get("narrator", {})
    narrator_config = NarratorConfig(
        enabled=narrator_cfg.get("enabled", True),
        min_fp_rate_per_100=narrator_cfg.get("min_fp_rate_per_100", 1.0),
        min_fp_paragraph_ratio=narrator_cfg.get("min_fp_paragraph_ratio", 0.15),
        pov_identification=narrator_cfg.get("pov_identification", "first_person_pronoun"),
        require_both_signals=narrator_cfg.get("require_both_signals", True),
    )

    # Backward compat: if old flat keys present and narrator not explicitly set, map them
    if "narrator" not in cfg:
        if cfg.get("narrator_detection", True) is False:
            narrator_config = NarratorConfig(enabled=False)
        elif "narrator_min_consistency" in cfg:
            # Old metric was paragraph-ratio (0.8); new metric is per-100-token-rate.
            # No direct mapping; warn if old key used without new config.
            import warnings
            warnings.warn(
                "narrator_min_consistency is deprecated; use narrator.min_fp_rate_per_100 instead",
                DeprecationWarning,
                stacklevel=2,
            )

    return CharacterConfig(
        ner_model=cfg.get("ner_model", "spacy_trf"),
        coref_model=cfg.get("coref_model", "fastcoref"),
        fuzzy_threshold=cfg.get("fuzzy_threshold", 85),
        title_prefixes=tuple(title_prefixes),
        min_mentions_for_character=cfg.get("min_mentions_for_character", 2),
        role_patterns=tuple(cfg.get("role_patterns", [])),
        narrator=narrator_config,
        narrator_detection=cfg.get("narrator_detection", True),
        narrator_min_consistency=cfg.get("narrator_min_consistency", 0.8),
    )


def _build_boundary_config(cfg: dict) -> BoundaryConfig:
    quote_pairs = cfg.get("quote_pairs", {})
    if not quote_pairs:
        quote_pairs = ALL_QUOTE_PAIRS
    return BoundaryConfig(
        sentence_splitter=cfg.get("sentence_splitter", "spacy"),
        quote_pairs=quote_pairs,
        custom_attribution_verbs=tuple(cfg.get("custom_attribution_verbs", [])),
        max_attribution_distance=cfg.get("max_attribution_distance", 200),
        scare_quote_threshold=cfg.get("scare_quote_threshold", 4),
        scare_quote_max_tag_distance=cfg.get("scare_quote_max_tag_distance", 200),
    )


def _build_speaker_config(cfg: dict) -> SpeakerConfig:
    return SpeakerConfig(
        attribution_window=cfg.get("attribution_window", 3),
        use_alternation=cfg.get("use_alternation", True),
        min_confidence=cfg.get("min_confidence", 0.7),
        llm_fallback=cfg.get("llm_fallback", False),
        llm_model=cfg.get("llm_model", "gpt-4o-mini"),
        llm_confidence_threshold=cfg.get("llm_confidence_threshold", 0.7),
    )


def _build_dialogue_config(cfg: dict) -> DialogueConfig:
    return DialogueConfig(
        classifier=cfg.get("classifier", "rules"),
        confidence_threshold=cfg.get("confidence_threshold", 0.7),
        device=cfg.get("device", "auto"),
        batch_size=cfg.get("batch_size", 16),
        llm_fallback=cfg.get("llm_fallback", False),
        llm_model=cfg.get("llm_model", "gpt-4o-mini"),
        llm_confidence_threshold=cfg.get("llm_confidence_threshold", 0.7),
        merge_adjacent_same_speaker=cfg.get("merge_adjacent_same_speaker", True),
        thought_min_words=cfg.get("thought_min_words", 3),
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


def _build_emotion_config(cfg: dict) -> EmotionConfig:
    return EmotionConfig(
        model=cfg.get("model", "distilroberta"),
        return_spans=cfg.get("return_spans", True),
        min_words_for_emotion=cfg.get("min_words_for_emotion", 1),
        dominant_top_k=cfg.get("dominant_top_k", 1),
        device=cfg.get("device", "auto"),
        batch_size=cfg.get("batch_size", 16),
    )


def _build_segment_config(cfg: dict) -> SegmentConfig:
    # Accept min_segment_lines (preferred) with min_segment_length as deprecated alias
    min_segment_lines = cfg.get("min_segment_lines")
    if min_segment_lines is None:
        min_segment_lines = cfg.get("min_segment_length", 3)
        if "min_segment_length" in cfg:
            import warnings
            warnings.warn(
                "min_segment_length is deprecated; use min_segment_lines instead",
                DeprecationWarning,
                stacklevel=2,
            )

    return SegmentConfig(
        scene_break_boundary=cfg.get("scene_break_boundary", True),
        time_change_boundary=cfg.get("time_change_boundary", True),
        location_change_boundary=cfg.get("location_change_boundary", True),
        pov_change_boundary=cfg.get("pov_change_boundary", True),
        character_presence_change=cfg.get("character_presence_change", True),
        presence_window=cfg.get("presence_window", 5),
        presence_jaccard_threshold=cfg.get("presence_jaccard_threshold", 0.3),
        use_embeddings=cfg.get("use_embeddings", True),
        embedding_threshold=cfg.get("embedding_threshold", 0.65),
        embedding_model=cfg.get("embedding_model", "all-MiniLM-L6-v2"),
        min_segment_lines=min_segment_lines,
        event_grouping=cfg.get("event_grouping", "chapter"),
        max_gap_lines=cfg.get("max_gap_lines", 50),
    )


def _build_exporter_config(cfg: dict) -> ExporterConfig:
    return ExporterConfig(
        format=cfg.get("format", "json"),
        output_dir=cfg.get("output_dir", "data/output"),
        dialogue_box_limit=cfg.get("dialogue_box_limit", 280),
        auto_split_long_lines=cfg.get("auto_split_long_lines", False),
        include_source_refs=cfg.get("include_source_refs", True),
        include_emotions=cfg.get("include_emotions", True),
        include_stats=cfg.get("include_stats", True),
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
        boundary=_merge_dataclass(base.boundary, overrides.get("boundary", {})),
        speaker=_merge_dataclass(base.speaker, overrides.get("speaker", {})),
        dialogue=_merge_dataclass(base.dialogue, overrides.get("dialogue", {})),
        cues=_merge_dataclass(base.cues, overrides.get("cues", {})),
        emotions=_merge_dataclass(base.emotions, overrides.get("emotions", {})),
        segment=_merge_dataclass(base.segment, overrides.get("segment", {})),
        exporter=_merge_dataclass(base.exporter, overrides.get("exporter", {})),
        source_path=overrides.get("source_path", base.source_path),
        is_text=overrides.get("is_text", base.is_text),
        output_path=overrides.get("output_path", base.output_path),
    )


def _merge_dataclass(obj, overrides: dict):
    """Create new dataclass instance with overrides applied recursively."""
    if not overrides:
        return obj
    fields = {}
    for f in obj.__dataclass_fields__.values():
        val = getattr(obj, f.name)
        # If override has nested dict for this field and field is a dataclass, recurse
        if f.name in overrides and isinstance(overrides[f.name], dict) and hasattr(val, '__dataclass_fields__'):
            fields[f.name] = _merge_dataclass(val, overrides[f.name])
        elif f.name in overrides:
            fields[f.name] = overrides[f.name]
        else:
            fields[f.name] = val
    return obj.__class__(**fields)