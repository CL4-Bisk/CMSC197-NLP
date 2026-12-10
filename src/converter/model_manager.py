"""Model Manager for Pipeline 1 v2.

Provides centralized model loading, caching, and release to manage memory
when running multiple transformer models sequentially.
"""

from __future__ import annotations

import gc
import logging
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class ModelManager:
    """Thread-safe model manager with reference counting and explicit release."""

    _instance: Optional["ModelManager"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "ModelManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._models: dict[str, Any] = {}
        self._ref_counts: dict[str, int] = {}
        self._loaders: dict[str, Callable[[], Any]] = {}
        self._initialized = True

    def register_loader(self, name: str, loader: Callable[[], Any]) -> None:
        """Register a model loader function."""
        self._loaders[name] = loader

    def get_model(self, name: str) -> Any:
        """Get a model, loading it if necessary.

        Ref count is incremented only when the model is first loaded.
        Subsequent calls return the cached model without changing ref count.
        Call release_model once per stage that uses the model.
        """
        if name in self._models:
            return self._models[name]

        if name not in self._loaders:
            raise ValueError(f"No loader registered for model: {name}")

        logger.info(f"Loading model: {name}")
        model = self._loaders[name]()
        self._models[name] = model
        self._ref_counts[name] = 1
        return model

    def release_model(self, name: str) -> bool:
        """Release a model (decrement ref count, delete if zero)."""
        if name not in self._ref_counts:
            return False

        self._ref_counts[name] -= 1
        if self._ref_counts[name] <= 0:
            logger.info(f"Releasing model: {name}")
            model = self._models.pop(name, None)
            self._ref_counts.pop(name, None)
            # Try to free GPU memory if applicable
            if hasattr(model, "to"):
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            # Force garbage collection
            gc.collect()
            return True
        return False

    def release_all(self) -> None:
        """Release all models."""
        for name in list(self._models.keys()):
            self.release_model(name)
        # Call release until all are gone
        while self._models:
            for name in list(self._models.keys()):
                self.release_model(name)

    def is_loaded(self, name: str) -> bool:
        """Check if a model is currently loaded."""
        return name in self._models

    def get_loaded_models(self) -> list[str]:
        """Get list of currently loaded model names."""
        return list(self._models.keys())


# Global instance
_model_manager = ModelManager()


def get_model_manager() -> ModelManager:
    """Get the global model manager instance."""
    return _model_manager


def register_model_loader(name: str, loader: Callable[[], Any]) -> None:
    """Register a model loader with the global manager."""
    _model_manager.register_loader(name, loader)


def get_model(name: str) -> Any:
    """Get a model from the global manager."""
    return _model_manager.get_model(name)


def release_model(name: str) -> bool:
    """Release a model via the global manager."""
    return _model_manager.release_model(name)


def release_all_models() -> None:
    """Release all models via the global manager."""
    _model_manager.release_all()


# Pre-register standard model loaders
def _load_spacy_trf():
    import spacy
    return spacy.load("en_core_web_trf")


def _load_spacy_sm():
    import spacy
    return spacy.load("en_core_web_sm")


def _load_fastcoref():
    import fastcoref
    import fastcoref.coref_models.modeling_fcoref as mf

    @property
    def all_tied_weights_keys(self):
        twk = getattr(self, '_tied_weights_keys', None)
        if twk is None:
            return {}
        if isinstance(twk, set):
            return {k: None for k in twk}
        return twk

    mf.FCorefModel.all_tied_weights_keys = all_tied_weights_keys
    return fastcoref.FCoref()


def _load_lingmess():
    import fastcoref
    import fastcoref.coref_models.modeling_fcoref as mf

    # Reuse the same monkey-patch from _load_fastcoref
    if not hasattr(mf.FCorefModel, 'all_tied_weights_keys'):
        @property
        def all_tied_weights_keys(self):
            twk = getattr(self, '_tied_weights_keys', None)
            if twk is None:
                return {}
            if isinstance(twk, set):
                return {k: None for k in twk}
            return twk

        mf.FCorefModel.all_tied_weights_keys = all_tied_weights_keys

    return fastcoref.LingMessCoref()


def _load_sentence_transformer(model_name: str = "all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def _load_distilroberta_emotion(device: str = "auto"):
    from transformers import pipeline
    if device == "auto":
        try:
            import torch
            device = 0 if torch.cuda.is_available() else -1
        except ImportError:
            device = -1
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        device=device,
        top_k=1,
        return_all_scores=False,
    )


def _load_go_emotions(device: str = "auto"):
    from transformers import pipeline
    if device == "auto":
        try:
            import torch
            device = 0 if torch.cuda.is_available() else -1
        except ImportError:
            device = -1
    return pipeline(
        "text-classification",
        model="SamLowe/roberta-base-go_emotions",
        device=device,
        top_k=3,
        return_all_scores=False,
    )


# Register standard loaders
register_model_loader("spacy_trf", _load_spacy_trf)
register_model_loader("spacy_sm", _load_spacy_sm)
register_model_loader("fastcoref", _load_fastcoref)
register_model_loader("lingmess", _load_lingmess)
register_model_loader("sentence_transformer:all-MiniLM-L6-v2", lambda: _load_sentence_transformer("all-MiniLM-L6-v2"))
register_model_loader("distilroberta_emotion", lambda: _load_distilroberta_emotion("auto"))
register_model_loader("go_emotions", lambda: _load_go_emotions("auto"))
