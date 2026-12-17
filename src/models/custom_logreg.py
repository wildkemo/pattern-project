"""From-scratch Multiclass Softmax Logistic Regression (NumPy + SciPy sparse)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score

from src.data.vectorizer import CustomTfidfVectorizer
from src.models.base import EmotionModel, compute_class_weights, softmax_np


class CustomSoftmaxLogisticRegression(EmotionModel):
    """Multiclass Softmax Logistic Regression trained from scratch via mini-batch Adam.

    Objective:
      L(W, b) = (1 / sum(w_i)) * sum_i w_i * (-log softmax(x_i W + b)_{y_i})
                + 0.5 * weight_decay * ||W||_F^2
    """

    model_id = "logistic_regression"
    display_name = "Softmax Logistic Regression (Custom)"
    track = "custom"

    def __init__(
        self,
        num_classes: int = 28,
        lr: float = 0.01,
        weight_decay: float = 5e-5,
        batch_size: int = 256,
        epochs: int = 40,
        patience: int = 6,
        label_smoothing: float = 0.0,
        class_weight: str | None = "balanced_pow_0.25",
        seed: int = 42,
        vectorizer: CustomTfidfVectorizer | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.label_smoothing = float(label_smoothing)
        self.class_weight = class_weight
        self.seed = int(seed)
        self.vectorizer = vectorizer

        self.W_: np.ndarray | None = None  # (V, C)
        self.b_: np.ndarray | None = None  # (C,)
        self.history_: list[dict[str, float]] = []

    def fit_matrix(
        self,
        X_train: sparse.csr_matrix,
        y_train: np.ndarray,
        X_val: sparse.csr_matrix | None = None,
        y_val: np.ndarray | None = None,
    ) -> "CustomSoftmaxLogisticRegression":
        """Train W and b with mini-batch Adam and early stopping on val Macro-F1."""
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X_train.shape
        y_train = np.asarray(y_train, dtype=np.int64)

        W = np.zeros((n_features, self.num_classes), dtype=np.float32)
        b = np.zeros(self.num_classes, dtype=np.float32)

        # Adam state
        m_W = np.zeros_like(W)
        v_W = np.zeros_like(W)
        m_b = np.zeros_like(b)
        v_b = np.zeros_like(b)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        class_w = compute_class_weights(y_train, self.num_classes, self.class_weight)

        best_val_f1 = -1.0
        best_W = W.copy()
        best_b = b.copy()
        no_improve = 0
        self.history_ = []

        indices = np.arange(n_samples)

        for epoch in range(1, self.epochs + 1):
            rng.shuffle(indices)
            epoch_loss = 0.0
            n_batches = 0
            # Smooth cosine learning-rate decay
            cos_factor = 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(self.epochs, 1)))
            epoch_lr = self.lr * (0.05 + 0.95 * cos_factor)

            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                Xb = X_train[batch_idx]
                yb = y_train[batch_idx]
                wb = class_w[yb]  # (B,)
                w_sum = float(np.sum(wb))

                logits = (Xb @ W) + b  # (B, C)
                probs = softmax_np(logits)

                # Label-smoothed target distribution
                if self.label_smoothing > 0.0:
                    targets = np.full_like(probs, self.label_smoothing / self.num_classes)
                    targets[np.arange(len(yb)), yb] += 1.0 - self.label_smoothing
                    loss = float(-np.sum(wb[:, None] * targets * np.log(np.clip(probs, 1e-12, 1.0))) / w_sum)
                    d_logits = (probs - targets) * (wb / w_sum)[:, None]
                else:
                    p_true = np.clip(probs[np.arange(len(yb)), yb], 1e-12, 1.0)
                    loss = float(-np.sum(wb * np.log(p_true)) / w_sum)
                    d_logits = probs
                    d_logits[np.arange(len(yb)), yb] -= 1.0
                    d_logits *= (wb / w_sum)[:, None]

                epoch_loss += loss
                n_batches += 1

                # Sparse matrix transpose multiply -> dense gradient (V, C)
                grad_W = np.asarray(Xb.T @ d_logits, dtype=np.float32) + self.weight_decay * W
                grad_b = np.sum(d_logits, axis=0, dtype=np.float32)

                # Adam update
                step += 1
                m_W = beta1 * m_W + (1.0 - beta1) * grad_W
                v_W = beta2 * v_W + (1.0 - beta2) * (grad_W * grad_W)
                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

                lr_t = epoch_lr * (np.sqrt(1.0 - beta2**step) / (1.0 - beta1**step))
                W -= lr_t * m_W / (np.sqrt(v_W) + eps)
                b -= lr_t * m_b / (np.sqrt(v_b) + eps)

            record = {"epoch": float(epoch), "train_loss": epoch_loss / max(n_batches, 1)}

            if X_val is not None and y_val is not None:
                val_preds = np.argmax((X_val @ W) + b, axis=1)
                val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
                record["val_macro_f1"] = val_f1
                if val_f1 > best_val_f1 + 1e-4:
                    best_val_f1 = val_f1
                    best_W = W.copy()
                    best_b = b.copy()
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        self.history_.append(record)
                        break

            self.history_.append(record)

        if X_val is not None and y_val is not None:
            self.W_, self.b_ = best_W, best_b
        else:
            self.W_, self.b_ = W, b
        return self

    def predict_proba_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("CustomSoftmaxLogisticRegression must be fitted first.")
        logits = (X @ self.W_) + self.b_
        return softmax_np(logits)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None:
            raise RuntimeError("Vectorizer is required for text-level predict_proba().")
        X = self.vectorizer.transform(texts)
        return self.predict_proba_matrix(X)

    def num_parameters(self) -> int:
        if self.W_ is None or self.b_ is None:
            return 0
        return int(self.W_.size + self.b_.size)

    def save(self, artifact_dir: str | Path) -> None:
        d = Path(artifact_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "weights.npz", W=self.W_, b=self.b_)
        if self.vectorizer is not None:
            self.vectorizer.save(d / "vectorizer")
        cfg = self.get_config()
        cfg.update(
            {
                "num_classes": self.num_classes,
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "patience": self.patience,
                "label_smoothing": self.label_smoothing,
                "class_weight": self.class_weight,
                "seed": self.seed,
            }
        )
        with (d / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "CustomSoftmaxLogisticRegression":
        d = Path(artifact_dir)
        with (d / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        vec = CustomTfidfVectorizer.load(d / "vectorizer") if (d / "vectorizer").exists() else None
        model = cls(
            num_classes=cfg["num_classes"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            epochs=cfg["epochs"],
            patience=cfg["patience"],
            label_smoothing=cfg.get("label_smoothing", 0.0),
            class_weight=cfg["class_weight"],
            seed=cfg["seed"],
            vectorizer=vec,
        )
        weights = np.load(d / "weights.npz")
        model.W_ = weights["W"]
        model.b_ = weights["b"]
        return model
