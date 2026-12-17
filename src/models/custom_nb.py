"""From-scratch Multinomial Naive Bayes classifier using NumPy & SciPy sparse ops."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from src.data.vectorizer import CustomTfidfVectorizer
from src.models.base import EmotionModel, softmax_np


class CustomMultinomialNB(EmotionModel):
    """Multinomial Naive Bayes with Laplace/Lidstone smoothing implemented from scratch.

    Computes:
      log P(c)         = log(count(c) / N)
      log P(w_j | c)   = log((sum_{i in c} x_{i,j} + alpha) / (sum_k sum_{i in c} x_{i,k} + alpha * V))
      score(x, c)      = log P(c) + sum_j x_j * log P(w_j | c)
    """

    model_id = "naive_bayes"
    display_name = "Multinomial Naive Bayes (Custom)"
    track = "custom"

    def __init__(
        self,
        alpha: float = 0.5,
        num_classes: int = 28,
        vectorizer: CustomTfidfVectorizer | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.num_classes = int(num_classes)
        self.vectorizer = vectorizer
        self.class_log_prior_: np.ndarray | None = None  # (C,)
        self.feature_log_prob_: np.ndarray | None = None  # (C, V)

    def fit_matrix(self, X: sparse.csr_matrix, y: np.ndarray) -> "CustomMultinomialNB":
        """Fit Naive Bayes parameters directly on a sparse feature matrix X."""
        n_samples, n_features = X.shape
        y = np.asarray(y, dtype=np.int64)

        # Build (C, N) one-hot indicator sparse matrix for fast vectorized class sums
        rows = y
        cols = np.arange(n_samples)
        one_hot = sparse.csr_matrix(
            (np.ones(n_samples, dtype=np.float64), (rows, cols)),
            shape=(self.num_classes, n_samples),
        )

        # Class counts and log priors
        class_counts = np.bincount(y, minlength=self.num_classes).astype(np.float64)
        self.class_log_prior_ = np.log(
            (class_counts + 1e-12) / float(n_samples)
        ).astype(np.float32)

        # Feature totals per class: (C, V)
        feature_counts = (one_hot @ X).toarray().astype(np.float64)
        smoothed_fc = feature_counts + self.alpha
        smoothed_totals = smoothed_fc.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_fc / smoothed_totals).astype(np.float32)
        return self

    def predict_log_proba_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        """Compute unnormalized log-posterior scores (N, C) for sparse matrix X."""
        if self.class_log_prior_ is None or self.feature_log_prob_ is None:
            raise RuntimeError("CustomMultinomialNB must be fitted before prediction.")
        return (X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict_proba_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        """Compute normalized posterior class probabilities (N, C) for sparse matrix X."""
        log_scores = self.predict_log_proba_matrix(X)
        return softmax_np(log_scores)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("Vectorizer is required for text-level predict_proba().")
        X = self.vectorizer.transform(texts)
        return self.predict_proba_matrix(X)

    def num_parameters(self) -> int:
        if self.feature_log_prob_ is None or self.class_log_prior_ is None:
            return 0
        return int(self.feature_log_prob_.size + self.class_log_prior_.size)

    def save(self, artifact_dir: str | Path) -> None:
        d = Path(artifact_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            d / "weights.npz",
            class_log_prior=self.class_log_prior_,
            feature_log_prob=self.feature_log_prob_,
        )
        if self.vectorizer is not None:
            self.vectorizer.save(d / "vectorizer")
        cfg = self.get_config()
        cfg.update({"alpha": self.alpha, "num_classes": self.num_classes})
        with (d / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "CustomMultinomialNB":
        d = Path(artifact_dir)
        with (d / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        vec = CustomTfidfVectorizer.load(d / "vectorizer") if (d / "vectorizer").exists() else None
        model = cls(
            alpha=cfg["alpha"],
            num_classes=cfg["num_classes"],
            vectorizer=vec,
        )
        weights = np.load(d / "weights.npz")
        model.class_log_prior_ = weights["class_log_prior"]
        model.feature_log_prob_ = weights["feature_log_prob"]
        return model
