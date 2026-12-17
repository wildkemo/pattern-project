"""Abstract base interface and numerical helpers shared across all 8 models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax for 2D arrays."""
    scaled = logits / max(temperature, 1e-8)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_class_weights(
    y: np.ndarray,
    num_classes: int,
    mode: str | None = "balanced_sqrt",
) -> np.ndarray:
    """Compute per-class sample weights for imbalanced emotion datasets.

    Modes:
      - None / "none": uniform weights (all 1.0)
      - "balanced": N / (C * count_c)
      - "balanced_sqrt": sqrt(N / (C * count_c)), normalized to mean 1.0
        (boosts Macro-F1 on rare emotions like grief/relief without hurting accuracy)
    """
    if mode is None or mode == "none":
        return np.ones(num_classes, dtype=np.float32)

    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = len(y) / (num_classes * counts)

    if mode == "balanced":
        weights = raw
    elif mode == "balanced_sqrt":
        weights = np.sqrt(raw)
    elif mode == "balanced_pow_0.25":
        weights = np.power(raw, 0.25)
    else:
        raise ValueError(f"Unknown class_weight mode: {mode}")

    weights = weights / np.mean(weights)
    return weights.astype(np.float32)


class EmotionModel(ABC):
    """Unified interface for all custom and pretrained emotion classifiers."""

    model_id: str
    display_name: str
    track: str  # "custom" | "pretrained"

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return (N, num_classes) probability distribution for normalized texts."""

    def predict(self, texts: list[str]) -> np.ndarray:
        """Return (N,) integer class predictions."""
        probs = self.predict_proba(texts)
        return np.argmax(probs, axis=1).astype(np.int64)

    @abstractmethod
    def num_parameters(self) -> int:
        """Return approximate number of learnable parameters."""

    @abstractmethod
    def save(self, artifact_dir: str | Path) -> None:
        """Save model weights and config into artifact_dir."""

    @classmethod
    @abstractmethod
    def load(cls, artifact_dir: str | Path) -> "EmotionModel":
        """Load model from artifact_dir."""

    def get_config(self) -> dict[str, Any]:
        """Return serializable metadata dictionary."""
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "track": self.track,
            "num_parameters": self.num_parameters(),
        }
