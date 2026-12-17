"""From-scratch Multiclass Linear SVM (One-vs-Rest L2-Hinge Loss, NumPy + SciPy)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score

from src.data.vectorizer import CustomTfidfVectorizer
from src.models.base import EmotionModel, compute_class_weights, softmax_np


class CustomLinearSVM(EmotionModel):
    """Multiclass Linear SVM trained from scratch with One-vs-Rest Squared Hinge Loss.

    Objective:
      For each sample i and class c, let t_{i,c} = +1 if y_i == c else -1,
      margin m_{i,c} = max(0, 1 - t_{i,c} * (x_i w_c + b_c)).
      L(W, b) = (1 / sum(w_i)) * sum_i w_i * sum_c m_{i,c}^2 + 0.5 * reg_lambda * ||W||_F^2
    """

    model_id = "linear_svm"
    display_name = "Linear SVM (Custom)"
    track = "custom"

    def __init__(
        self,
        num_classes: int = 28,
        lr: float = 0.05,
        reg_lambda: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 35,
        patience: int = 5,
        class_weight: str | None = "balanced_sqrt",
        temperature: float = 0.5,
        seed: int = 42,
        vectorizer: CustomTfidfVectorizer | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.lr = float(lr)
        self.reg_lambda = float(reg_lambda)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.class_weight = class_weight
        self.temperature = float(temperature)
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
    ) -> "CustomLinearSVM":
        """Optimize W and b via mini-batch Adam with early stopping on val Macro-F1."""
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X_train.shape
        y_train = np.asarray(y_train, dtype=np.int64)

        W = np.zeros((n_features, self.num_classes), dtype=np.float32)
        b = np.zeros(self.num_classes, dtype=np.float32)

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
            cos_factor = 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(self.epochs, 1)))
            epoch_lr = self.lr * (0.05 + 0.95 * cos_factor)

            for start in range(0, n_samples, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                Xb = X_train[batch_idx]
                yb = y_train[batch_idx]
                wb = class_w[yb]
                w_sum = float(np.sum(wb))

                # Targets T in {-1, +1} of shape (B, C)
                T = -np.ones((len(yb), self.num_classes), dtype=np.float32)
                T[np.arange(len(yb)), yb] = 1.0

                scores = (Xb @ W) + b  # (B, C)
                margins = np.maximum(0.0, 1.0 - T * scores)

                loss = float(np.sum(wb[:, None] * (margins * margins)) / w_sum)
                epoch_loss += loss
                n_batches += 1

                # d/d(scores) of w_i * max(0, 1 - t*s)^2 = -2 * w_i * t * margin
                d_scores = (-2.0 * (wb / w_sum)[:, None]) * T * margins
                grad_W = np.asarray(Xb.T @ d_scores, dtype=np.float32) + self.reg_lambda * W
                grad_b = np.sum(d_scores, axis=0, dtype=np.float32)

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

    def decision_function_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        if self.W_ is None or self.b_ is None:
            raise RuntimeError("CustomLinearSVM must be fitted first.")
        return (X @ self.W_) + self.b_

    def calibrate_temperature(self, X_val: sparse.csr_matrix, y_val: np.ndarray) -> float:
        """Fit a scalar softmax temperature on validation NLL (preserves argmax, calibrates confidence)."""
        from scipy.optimize import minimize_scalar

        margins = self.decision_function_matrix(X_val)
        y_val = np.asarray(y_val, dtype=np.int64)

        def nll(log_t: float) -> float:
            t = float(np.exp(log_t))
            p = np.clip(softmax_np(margins, temperature=t), 1e-12, 1.0)
            return -float(np.mean(np.log(p[np.arange(len(y_val)), y_val])))

        res = minimize_scalar(nll, bounds=(-4.0, 2.0), method="bounded")
        self.temperature = float(np.exp(res.x))
        return self.temperature

    def predict_proba_matrix(self, X: sparse.csr_matrix) -> np.ndarray:
        """Convert SVM decision margins to calibrated probabilities via temperature-scaled softmax."""
        margins = self.decision_function_matrix(X)
        return softmax_np(margins, temperature=self.temperature)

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
                "reg_lambda": self.reg_lambda,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "patience": self.patience,
                "class_weight": self.class_weight,
                "temperature": self.temperature,
                "seed": self.seed,
            }
        )
        with (d / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "CustomLinearSVM":
        d = Path(artifact_dir)
        with (d / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        vec = CustomTfidfVectorizer.load(d / "vectorizer") if (d / "vectorizer").exists() else None
        model = cls(
            num_classes=cfg["num_classes"],
            lr=cfg["lr"],
            reg_lambda=cfg["reg_lambda"],
            batch_size=cfg["batch_size"],
            epochs=cfg["epochs"],
            patience=cfg["patience"],
            class_weight=cfg["class_weight"],
            temperature=cfg.get("temperature", 0.5),
            seed=cfg["seed"],
            vectorizer=vec,
        )
        weights = np.load(d / "weights.npz")
        model.W_ = weights["W"]
        model.b_ = weights["b"]
        return model
