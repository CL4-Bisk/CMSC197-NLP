"""Pipeline 1 v2, Stage 6: Emotion Annotation.

Annotates spoken and thought lines with emotion labels from a canonical set
(7 Ekman basic emotions + neutral). Supports two backends:
- NRCLex (word-level, no context, fast, no download)
- Transformers (j-hartmann/emotion-english-distilroberta-base, 7 Ekman labels, context-aware)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import yaml

from src.converter.config import EmotionConfig
from src.converter.models import AttributedLine, DialogueLine

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Canonical Emotion Labels (from emotions.yaml)
# --------------------------------------------------------------------------- #

CANONICAL_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "joy",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
)

# j-hartmann/emotion-english-distilroberta-base outputs these 7 labels
# They already match canonical (model was trained on Ekman)
HF_LABEL_TO_CANONICAL: dict[str, str] = {
    "neutral": "neutral",
    "joy": "joy",
    "sadness": "sadness",
    "anger": "anger",
    "fear": "fear",
    "surprise": "surprise",
    "disgust": "disgust",
}

# NRC Lexicon has 8 emotions (no neutral); map to canonical
NRC_TO_CANONICAL: dict[str, str] = {
    "anger": "anger",
    "anticipation": "surprise",  # closest match
    "disgust": "disgust",
    "fear": "fear",
    "joy": "joy",
    "negative": "sadness",  # negative sentiment ~ sadness
    "positive": "joy",      # positive sentiment ~ joy
    "sadness": "sadness",
    "surprise": "surprise",
    "trust": "joy",         # trust ~ positive ~ joy
}


# --------------------------------------------------------------------------- #
# Data Classes
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class EmotionPrediction:
    """Single emotion prediction for a line."""
    label: str                # canonical label (neutral, joy, sadness, anger, fear, surprise, disgust)
    confidence: float         # 0.0 - 1.0
    source_label: str         # original model label
    trigger_spans: Optional[list[tuple[int, int]]] = None  # (start_char, end_char) in line text


@dataclass
class EmotionResult:
    """Emotion predictions for one line."""
    line_index: int
    predictions: list[EmotionPrediction]


# --------------------------------------------------------------------------- #
# Model Protocol
# --------------------------------------------------------------------------- #

class EmotionModel:
    """Protocol for emotion models."""

    def predict(self, texts: list[str]) -> list[list[EmotionPrediction]]:
        """Predict emotions for a batch of texts.

        Returns: list of lists of EmotionPrediction (one list per input text)
        """
        raise NotImplementedError

    def predict_single(self, text: str) -> list[EmotionPrediction]:
        return self.predict([text])[0]


# --------------------------------------------------------------------------- #
# NRCLex Model (word-level, lexicon-based)
# --------------------------------------------------------------------------- #

class NRCModel(EmotionModel):
    """NRCLex wrapper for word-level emotion detection."""

    def __init__(self, return_spans: bool = True):
        self.return_spans = return_spans
        self._ensure_nltk_data()

    def _ensure_nltk_data(self):
        """Download required NLTK data if missing."""
        import nltk
        required = [
            ("tokenizers/punkt", "punkt"),
            ("corpora/wordnet", "wordnet"),
            ("corpora/omw-1.4", "omw-1.4"),
            ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ]
        for path, name in required:
            try:
                nltk.data.find(path)
            except LookupError:
                try:
                    nltk.download(name, quiet=True)
                except Exception:
                    pass  # Best effort; NRCLex may still work

    def predict(self, texts: list[str]) -> list[list[EmotionPrediction]]:
        try:
            from nrclex import NRCLex
        except ImportError:
            raise RuntimeError(
                "NRCLex not installed. Run: pip install nrclex"
            )

        results = []

        for text in texts:
            if not text.strip():
                results.append([])
                continue

            nrc = NRCLex()
            nrc.load_raw_text(text)

            # raw_emotion_scores contains raw counts per emotion
            raw_scores = nrc.raw_emotion_scores
            # affect_frequencies contains normalized percentages
            affect_freq = nrc.affect_frequencies

            # Filter to canonical emotions and get top-k
            predictions = []
            for nrc_label, score in raw_scores.items():
                canonical = NRC_TO_CANONICAL.get(nrc_label)
                if canonical and score > 0:
                    # Use normalized frequency as confidence
                    confidence = affect_freq.get(nrc_label, 0.0)

                    # Get word-level spans if requested
                    trigger_spans = None
                    if self.return_spans:
                        trigger_spans = self._find_word_spans(text, nrc_label, nrc)

                    predictions.append(EmotionPrediction(
                        label=canonical,
                        confidence=confidence,
                        source_label=nrc_label,
                        trigger_spans=trigger_spans,
                    ))

            # Sort by confidence, take top-k
            predictions.sort(key=lambda p: p.confidence, reverse=True)
            results.append(predictions)

        return results

    def _find_word_spans(self, text: str, emotion: str, nrc_obj) -> list[tuple[int, int]]:
        """Find character spans of words that trigger the given emotion."""
        spans = []
        try:
            # NRCLex has affect_dict with word -> list of emotions
            affect_dict = nrc_obj.affect_dict
            words = re.finditer(r'\b\w+\b', text.lower())
            for match in words:
                word = match.group()
                if word in affect_dict and emotion in affect_dict[word]:
                    spans.append((match.start(), match.end()))
        except Exception:
            pass
        return spans


# --------------------------------------------------------------------------- #
# Transformers Model (j-hartmann/emotion-english-distilroberta-base)
# --------------------------------------------------------------------------- #

class TransformersModel(EmotionModel):
    """HuggingFace transformers pipeline for emotion classification."""

    def __init__(
        self,
        model_name: str = "j-hartmann/emotion-english-distilroberta-base",
        device: str = "auto",
        batch_size: int = 16,
        top_k: int = 1,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.top_k = top_k
        self._model_key = "distilroberta_emotion"

    def _get_pipeline(self):
        from src.converter.model_manager import get_model
        return get_model(self._model_key)

    def predict(self, texts: list[str]) -> list[list[EmotionPrediction]]:
        pipe = self._get_pipeline()
        results = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_results = pipe(batch)

            for text, preds in zip(batch, batch_results):
                if not text.strip():
                    results.append([])
                    continue

                # Pipeline returns list of dicts: [{'label': 'joy', 'score': 0.92}, ...]
                predictions = []
                for pred in preds:
                    label = pred["label"].lower()
                    canonical = HF_LABEL_TO_CANONICAL.get(label, label)
                    predictions.append(EmotionPrediction(
                        label=canonical,
                        confidence=pred["score"],
                        source_label=label,
                        trigger_spans=None,  # No spans for transformer model
                    ))

                results.append(predictions)

        return results

    def release(self):
        """Release the model to free memory."""
        from src.converter.model_manager import release_model
        release_model(self._model_key)


# --------------------------------------------------------------------------- #
# GoEmotions Model (28 labels -> 7 canonical)
# --------------------------------------------------------------------------- #

# GoEmotions 28 labels to canonical 7 Ekman mapping
GOEMOTIONS_TO_CANONICAL: dict[str, str] = {
    "admiration": "joy",
    "amusement": "joy",
    "anger": "anger",
    "annoyance": "anger",
    "approval": "joy",
    "caring": "joy",
    "confusion": "surprise",
    "curiosity": "surprise",
    "desire": "joy",
    "disappointment": "sadness",
    "disapproval": "anger",
    "disgust": "disgust",
    "embarrassment": "fear",
    "excitement": "joy",
    "fear": "fear",
    "gratitude": "joy",
    "grief": "sadness",
    "joy": "joy",
    "love": "joy",
    "nervousness": "fear",
    "neutral": "neutral",
    "optimism": "joy",
    "pride": "joy",
    "realization": "surprise",
    "relief": "joy",
    "remorse": "sadness",
    "sadness": "sadness",
    "surprise": "surprise",
}


class GoEmotionsModel(EmotionModel):
    """HuggingFace transformers pipeline for GoEmotions (28 labels)."""

    def __init__(
        self,
        model_name: str = "SamLowe/roberta-base-go_emotions",
        device: str = "auto",
        batch_size: int = 16,
        top_k: int = 3,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.top_k = top_k
        self._model_key = "go_emotions"

    def _get_pipeline(self):
        from src.converter.model_manager import get_model
        return get_model(self._model_key)

    def predict(self, texts: list[str]) -> list[list[EmotionPrediction]]:
        pipe = self._get_pipeline()
        results = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_results = pipe(batch)

            for text, preds in zip(batch, batch_results):
                if not text.strip():
                    results.append([])
                    continue

                # Aggregate by canonical label (multiple GoEmotions labels may map to same canonical)
                canonical_scores: dict[str, float] = {}
                canonical_sources: dict[str, list[str]] = {}

                for pred in preds:
                    go_label = pred["label"].lower()
                    canonical = GOEMOTIONS_TO_CANONICAL.get(go_label, go_label)
                    score = pred["score"]

                    if canonical not in canonical_scores or score > canonical_scores[canonical]:
                        canonical_scores[canonical] = score
                        canonical_sources[canonical] = [go_label]
                    elif score == canonical_scores[canonical]:
                        canonical_sources[canonical].append(go_label)

                predictions = []
                for canonical, score in canonical_scores.items():
                    predictions.append(EmotionPrediction(
                        label=canonical,
                        confidence=score,
                        source_label="+".join(canonical_sources[canonical]),
                        trigger_spans=None,
                    ))

                predictions.sort(key=lambda p: p.confidence, reverse=True)
                results.append(predictions)

        return results

    def release(self):
        """Release the model to free memory."""
        from src.converter.model_manager import release_model
        release_model(self._model_key)


# --------------------------------------------------------------------------- #
# Model Factory
# --------------------------------------------------------------------------- #

def create_emotion_model(config: EmotionConfig) -> EmotionModel:
    """Create emotion model from config."""
    if config.model == "nrc":
        return NRCModel(return_spans=config.return_spans)
    elif config.model == "distilroberta":
        return TransformersModel(
            device=config.device,
            batch_size=config.batch_size,
            top_k=config.dominant_top_k,
        )
    elif config.model == "go_emotions":
        return GoEmotionsModel(
            device=config.device,
            batch_size=config.batch_size,
            top_k=config.dominant_top_k * 3,  # Need more to aggregate
        )
    else:
        raise ValueError(f"Unknown emotion model: {config.model}")


# --------------------------------------------------------------------------- #
# Main Pipeline Function
# --------------------------------------------------------------------------- #

def run_emotions(
    dialogue_lines: list[DialogueLine],
    config: EmotionConfig,
) -> list[DialogueLine]:
    """Run emotion annotation on dialogue lines (spoken + thought only).

    Modifies lines in-place by adding emotion predictions.
    Returns the same list for chaining.
    """
    # Initialize emotions for all spoken/thought lines
    for dl in dialogue_lines:
        if dl.kind in ("spoken", "thought"):
            dl.emotions = []

    # Filter to lines that should get emotions
    target_lines = [
        (i, dl) for i, dl in enumerate(dialogue_lines)
        if dl.kind in ("spoken", "thought")
        and len(dl.raw_text.split()) >= config.min_words_for_emotion
    ]

    if not target_lines:
        logger.info("No eligible lines for emotion annotation")
        return dialogue_lines

    texts = [dl.raw_text for _, dl in target_lines]

    logger.info(f"Running emotion model '{config.model}' on {len(texts)} lines")
    model = create_emotion_model(config)
    predictions = model.predict(texts)

    # Release model after prediction to free memory
    if hasattr(model, "release"):
        model.release()

    # Attach predictions to lines
    for (idx, dl), preds in zip(target_lines, predictions):
        if preds:
            top_k = preds[:config.dominant_top_k]
            dl.emotions = [
                {
                    "label": p.label,
                    "confidence": round(p.confidence, 4),
                    "source_label": p.source_label,
                    "trigger_spans": p.trigger_spans,
                }
                for p in top_k
            ]
        # else: already initialized to []

    # Log stats
    emotion_counts = {}
    for dl in dialogue_lines:
        for e in getattr(dl, "emotions", []):
            emotion_counts[e["label"]] = emotion_counts.get(e["label"], 0) + 1

    logger.info(f"Emotion distribution: {emotion_counts}")

    return dialogue_lines


# --------------------------------------------------------------------------- #
# CLI / Standalone Test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    from src.converter.c0_preprocess import preprocess
    from src.converter.c1_inventory import build_inventory, CharacterConfig
    from src.converter.c2_boundary import split_boundary, BoundaryConfig
    from src.converter.c3_cues import annotate_cues, CuesConfig
    from src.converter.c4_speakers import assign_speakers, SpeakerConfig
    from src.converter.c5_dialogue import attributed_to_dialogue, DialogueConfig
    from src.converter.config import load_config, PipelineConfig

    if len(sys.argv) < 2:
        print("Usage: python -m src.converter.c6_emotions <source>")
        sys.exit(1)

    source = sys.argv[1]
    config = load_config("configs/pipeline1.yaml")

    # Run full pipeline up to stage 5
    prep = preprocess(source)
    inventory = build_inventory(prep, config.characters)
    boundary_cfg = BoundaryConfig(
        sentence_splitter=config.boundary.sentence_splitter,
        quote_pairs=config.boundary.quote_pairs,
        custom_attribution_verbs=config.boundary.custom_attribution_verbs,
        max_attribution_distance=config.boundary.max_attribution_distance,
        scare_quote_threshold=config.boundary.scare_quote_threshold,
        scare_quote_max_tag_distance=config.boundary.scare_quote_max_tag_distance,
    )
    beats = split_boundary(prep, boundary_cfg)
    cues_cfg = CuesConfig(
        mention_linking=config.cues.mention_linking,
        setting=config.cues.setting,
        time=config.cues.time,
        pov=config.cues.pov,
    )
    cues = annotate_cues(beats, inventory, cues_cfg)
    speaker_cfg = SpeakerConfig(
        attribution_window=config.speaker.attribution_window,
        use_alternation=config.speaker.use_alternation,
        min_confidence=config.speaker.min_confidence,
        llm_fallback=config.speaker.llm_fallback,
        llm_model=config.speaker.llm_model,
        llm_confidence_threshold=config.speaker.llm_confidence_threshold,
    )
    attributed = assign_speakers(cues, inventory.characters, inventory, speaker_cfg)
    dialogue = attributed_to_dialogue(attributed, config.dialogue)

    # Run stage 6
    dialogue = run_emotions(dialogue, config.emotions)

    # Print results
    for dl in dialogue:
        if dl.kind in ("spoken", "thought") and getattr(dl, "emotions", None):
            speaker = dl.attributed_line.speaker_id or "?"
            print(f"[{speaker}] {dl.raw_text[:80]}")
            for e in dl.emotions:
                print(f"  -> {e['label']}: {e['confidence']:.3f} (src: {e['source_label']})")
                if e.get("trigger_spans"):
                    print(f"     spans: {e['trigger_spans']}")