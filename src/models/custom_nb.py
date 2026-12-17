"""From-scratch Multinomial & Complement Naive Bayes classifier using NumPy & SciPy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from src.data.vectorizer import CustomTfidfVectorizer
from src.models.base import EmotionModel, softmax_np


class CustomMultinomialNB(EmotionModel):
    """Multinomial / Complement Naive Bayes with Laplace smoothing implemented from scratch.

    Standard Multinomial NB (use_complement=False):
      log P(w_j | c) = log((N_{c,j} + alpha) / (N_c + alpha * V))
      score(x, c)    = prior_power * log P(c) + sum_j x_j * log P(w_j | c)

    Complement NB (use_complement=True, Rennie et al., 2003 — designed for imbalanced text):
      theta_{c,j}    = (N_{~c,j} + alpha) / (N_{~c} + alpha * V)
      w_{c,j}        = -log(theta_{c,j})  (L1-normalized per class)
      score(x, c)    = prior_power * log P(c) + sum_j x_j * w_{c,j}
    """

    model_id = "naive_bayes"
    display_name = "Multinomial Naive Bayes (Custom)"
    track = "custom"

    def __init__(
        self,
        alpha: float = 0.5,
        num_classes: int = 28,
        prior_power: float = 1.0,
        use_complement: bool = False,
        temperature: float = 1.0,
        vectorizer: CustomTfidfVectorizer | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.num_classes = int(num_classes)
        self.prior_power = float(prior_power)
        self.use_complement = bool(use_complement)
        self.temperature = float(temperature)
        self.vectorizer = vectorizer
        self.class_log_prior_: np.ndarray | None = None  # (C,)
        self.feature_log_prob_: np.ndarray | None = None  # (C, V)

    def fit_matrix(self, X: sparse.csr_matrix, y: np.ndarray) -> "CustomMultinomialNB":
        """Fit Naive Bayes parameters directly on a sparse feature matrix X."""
        n_samples, _ = X.shape
        y = np.asarray(y, dtype=np.int64)

        rows = y
        cols = np.arange(n_samples)
        one_hot = sparse.csr_matrix(
            (np.ones(n_samples, dtype=np.float64), (rows, cols)),
            shape=(self.num_classes, n_samples),
        )

        class_counts = np.bincount(y, minlength=self.num_classes).astype(np.float64)
        self.class_log_prior_ = np.log(
            (class_counts + 1e-12) / float(n_samples)
        ).astype(np.float32)

        feature_counts = (one_hot @ X).toarray().astype(np.float64)  # (C, V)

        if self.use_complement:
            # Complement counts: all documents NOT in class c
            total_fc = feature_counts.sum(axis=0, keepdims=True)
            comp_fc = total_fc - feature_counts
            smoothed_comp = comp_fc + self.alpha
            smoothed_totals = smoothed_comp.sum(axis=1, keepdims=True)
            # Negative log probability of complement, L1-normalized per class
            weights = -np.log(smoothed_comp / smoothed_totals)
            weights = weights / np.maximum(np.abs(weights).sum(axis=1, keepdims=True), 1e-12)
            # Scale back to comparable logit magnitude for calibrated softmax
            self.feature_log_prob_ = (weights * float(weights.shape[1])).astype(np.float32)
        else:
            smoothed_fc = feature_counts + self.alpha
            smoothed_totals = smoothed_fc.sum(axis=1, keepdims=True)
            self.feature_log_prob_ = np.log(smoothed_fc / smoothed_totals).astype(np.float32)

        return self

    def predict_log_proba_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        """Compute class scores (N, C) for sparse matrix X."""
        if self.class_log_prior_ is None or self.feature_log_prob_ is None:
            raise RuntimeError("CustomMultinomialNB must be fitted before prediction.")
        scores = X @ self.feature_log_prob_.T
        if self.prior_power != 0.0:
            scores = scores + (self.prior_power * self.class_log_prior_)
        return scores

    def calibrate_temperature(self, X_val: sparse.csr_matrix, y_val: np.ndarray) -> float:
        """Fit a scalar softmax temperature on validation NLL (preserves argmax, fixes probability scale)."""
        from scipy.optimize import minimize_scalar

        scores = self.predict_log_proba_matrix(X_val)
        y_val = np.asarray(y_val, dtype=np.int64)

        def nll(log_t: float) -> float:
            t = float(np.exp(log_t))
            p = np.clip(softmax_np(scores, temperature=t), 1e-12, 1.0)
            return -float(np.mean(np.log(p[np.arange(len(y_val)), y_val])))

        res = minimize_scalar(nll, bounds=(-6.0, 2.0), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self.temperature

    def predict_proba_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        """Compute normalized posterior class probabilities (N, C) for sparse matrix X."""
        log_scores = self.predict_log_proba_matrix(X)
        return softmax_np(log_scores, temperature=self.temperature)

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
        cfg.update(
            {
                "alpha": self.alpha,
                "num_classes": self.num_classes,
                "prior_power": self.prior_power,
                "use_complement": self.use_complement,
                "temperature": self.temperature,
            }
        )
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
            prior_power=cfg.get("prior_power", 1.0),
            use_complement=cfg.get("use_complement", False),
            temperature=cfg.get("temperature", 1.0),
            vectorizer=vec,
        )
        weights = np.load(d / "weights.npz")
        model.class_log_prior_ = weights["class_log_prior"]
        model.feature_log_prob_ = weights["feature_log_prob"]
        return model
