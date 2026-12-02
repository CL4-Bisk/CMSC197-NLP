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
class PipelineConfig:
    """Top-level pipeline configuration."""
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)

    # Runtime
    source_path: str = ""
    is_text: bool = False
    output_path: Optional[str] = None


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


def create_default_config() -> PipelineConfig:
    """Create a default configuration with all defaults."""
    return PipelineConfig(
        characters=CharacterConfig(title_prefixes=TITLE_PREFIXES_WITH_PERIODS),
    )


def merge_config(base: PipelineConfig, overrides: dict) -> PipelineConfig:
    """Merge override dict into base config (for CLI/env overrides)."""
    return PipelineConfig(
        preprocess=_merge_dataclass(base.preprocess, overrides.get("preprocess", {})),
    )


def _merge_dataclass(obj, overrides: dict):
    """Create new dataclass instance with overrides applied."""
    if not overrides:
        return obj
    fields = {f.name: getattr(obj, f.name) for f in obj.__dataclass_fields__.values()}
    fields.update(overrides)
    return obj.__class__(**fields)