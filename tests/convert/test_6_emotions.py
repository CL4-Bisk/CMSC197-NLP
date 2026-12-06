"""Tests for Pipeline 1 v2, Stage 6: Emotion Annotation."""

import pytest

from src.converter.c6_emotions import (
    EmotionConfig,
    EmotionPrediction,
    NRCModel,
    TransformersModel,
    GOEMOTIONS_TO_CANONICAL,
    HF_LABEL_TO_CANONICAL,
    NRC_TO_CANONICAL,
    run_emotions,
)
from src.converter.models import DialogueLine, AttributedLine, CuedLine, RawLine
from src.converter.config import DialogueConfig


# --------------------------------------------------------------------------- #
# Helper: Create minimal dialogue lines for testing
# --------------------------------------------------------------------------- #

def make_raw_line(text: str, kind: str = "spoken", speaker_id: str = "char_1") -> RawLine:
    return RawLine(
        chapter=1,
        paragraph=1,
        text=text,
        quoted=(kind == "spoken"),
        italic=(kind == "thought"),
        char_start=0,
        char_end=len(text),
        scare_quote=False,
        scene_break_before=False,
        group_id=None,
        tag_of=None,
    )

def make_dialogue_line(text: str, kind: str = "spoken", speaker_id: str = "char_1") -> DialogueLine:
    raw = make_raw_line(text, kind, speaker_id)
    cued = CuedLine(raw_line=raw, mentions=[], loc_cue=None, loc_inherited=False,
                    time_cue=None, time_inherited=False, pov_character=None)
    attributed = AttributedLine(cued_line=cued, speaker_id=speaker_id,
                                speaker_conf=0.9, speaker_method="tag")
    return DialogueLine(
        attributed_line=attributed,
        kind=kind,
        is_thought=(kind == "thought"),
        raw_text=text,
        stripped_tag=None,
        rewritten=False,
    )


# --------------------------------------------------------------------------- #
# Label Mapping Tests
# --------------------------------------------------------------------------- #

class TestLabelMappings:
    def test_hf_labels_to_canonical(self):
        for label in HF_LABEL_TO_CANONICAL:
            assert HF_LABEL_TO_CANONICAL[label] in ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]

    def test_nrc_to_canonical(self):
        for label in NRC_TO_CANONICAL:
            assert NRC_TO_CANONICAL[label] in ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]

    def test_goemotions_to_canonical(self):
        for label in GOEMOTIONS_TO_CANONICAL:
            assert GOEMOTIONS_TO_CANONICAL[label] in ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]


# --------------------------------------------------------------------------- #
# NRCModel Tests
# --------------------------------------------------------------------------- #

class TestNRCModel:
    @pytest.fixture
    def model(self):
        return NRCModel(return_spans=True)

    def test_predict_empty_text(self, model):
        results = model.predict([""])
        assert results == [[]]

    def test_predict_joy_text(self, model):
        results = model.predict(["I am so happy and excited!"])
        assert len(results) == 1
        preds = results[0]
        assert any(p.label == "joy" for p in preds)

    def test_predict_anger_text(self, model):
        results = model.predict(["I am furious and angry!"])
        assert len(results) == 1
        preds = results[0]
        assert any(p.label == "anger" for p in preds)

    def test_trigger_spans_returned(self, model):
        results = model.predict(["I am happy"])
        preds = results[0]
        joy_pred = next((p for p in preds if p.label == "joy"), None)
        if joy_pred:
            assert joy_pred.trigger_spans is not None
            # Should find "happy" span (character indices)
            assert len(joy_pred.trigger_spans) > 0

    def test_batch_predict(self, model):
        texts = ["I am happy", "I am sad", "I am angry"]
        results = model.predict(texts)
        assert len(results) == 3


# --------------------------------------------------------------------------- #
# TransformersModel Tests (smoke test only - requires model download)
# --------------------------------------------------------------------------- #

class TestTransformersModel:
    @pytest.mark.slow
    def test_predict_joy(self):
        model = TransformersModel(top_k=1)
        results = model.predict(["I am so happy and excited!"])
        assert len(results) == 1
        preds = results[0]
        # Should have at least one prediction
        assert len(preds) >= 1
        assert preds[0].label in ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]

    @pytest.mark.slow
    def test_batch_predict(self):
        model = TransformersModel(top_k=1)
        texts = ["I am happy", "I am sad"]
        results = model.predict(texts)
        assert len(results) == 2


# --------------------------------------------------------------------------- #
# run_emotions Pipeline Tests
# --------------------------------------------------------------------------- #

class TestRunEmotions:
    def test_skips_narration_lines(self):
        lines = [
            make_dialogue_line("He walked down the path.", kind="narration"),
            make_dialogue_line("I am happy!", kind="spoken"),
        ]
        config = EmotionConfig(model="nrc", dominant_top_k=1)
        result = run_emotions(lines, config)

        # Narration line should not have emotions
        assert not hasattr(result[0], "emotions") or result[0].emotions is None or result[0].emotions == []
        # Spoken line should have emotions
        assert hasattr(result[1], "emotions")
        assert result[1].emotions is not None
        assert len(result[1].emotions) > 0

    def test_skips_short_lines(self):
        lines = [
            make_dialogue_line("Hi.", kind="spoken"),  # Only 1 word, below default min_words_for_emotion=1... wait it's 1
        ]
        config = EmotionConfig(model="nrc", min_words_for_emotion=5, dominant_top_k=1)
        result = run_emotions(lines, config)
        # Short line should be skipped
        assert result[0].emotions == []

    def test_thought_lines_get_emotions(self):
        lines = [
            make_dialogue_line("I am afraid", kind="thought"),
        ]
        config = EmotionConfig(model="nrc", dominant_top_k=1)
        result = run_emotions(lines, config)
        assert hasattr(result[0], "emotions")
        assert result[0].emotions is not None
        assert len(result[0].emotions) > 0

    def test_dominant_top_k_limits_results(self):
        lines = [make_dialogue_line("I am happy and excited and joyful!", kind="spoken")]
        config = EmotionConfig(model="nrc", dominant_top_k=1)
        result = run_emotions(lines, config)
        assert len(result[0].emotions) <= 1

    def test_emotion_output_format(self):
        lines = [make_dialogue_line("I am happy!", kind="spoken")]
        config = EmotionConfig(model="nrc", dominant_top_k=1)
        result = run_emotions(lines, config)

        e = result[0].emotions[0]
        assert "label" in e
        assert "confidence" in e
        assert "source_label" in e
        assert "trigger_spans" in e
        assert isinstance(e["confidence"], float)
        assert 0.0 <= e["confidence"] <= 1.0


# --------------------------------------------------------------------------- #
# Config Tests
# --------------------------------------------------------------------------- #

class TestEmotionConfig:
    def test_defaults(self):
        cfg = EmotionConfig()
        assert cfg.model == "distilroberta"
        assert cfg.return_spans is True
        assert cfg.min_words_for_emotion == 1
        assert cfg.dominant_top_k == 1
        assert cfg.device == "auto"
        assert cfg.batch_size == 16


if __name__ == "__main__":
    pytest.main([__file__, "-v"])