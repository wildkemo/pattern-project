"""Standardized evaluation metrics and artifact persistence shared by all 8 models."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def detect_hardware_label() -> str:
    """Return a readable string describing the training/benchmarking hardware."""
    try:
        import torch

        if torch.cuda.is_available():
            return f"GPU ({torch.cuda.get_device_name(0)})"
    except ImportError:
        pass
    return f"CPU ({platform.processor() or platform.machine()})"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Weighted-F1, Top-3 Accuracy, and per-class F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_proba = np.asarray(y_proba, dtype=np.float32)
    y_pred = np.argmax(y_proba, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Top-3 accuracy
    top3 = np.argsort(y_proba, axis=1)[:, -3:]
    top3_acc = float(np.mean([yt in row for yt, row in zip(y_true, top3)]))

    per_class = f1_score(
        y_true,
        y_pred,
        labels=list(range(len(label_names))),
        average=None,
        zero_division=0,
    )
    per_class_f1 = {
        lbl: round(float(score), 4) for lbl, score in zip(label_names, per_class)
    }

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "top3_accuracy": round(top3_acc, 4),
        "per_class_f1": per_class_f1,
    }


def save_evaluation_artifacts(
    artifact_dir: str | Path,
    *,
    model_id: str,
    display_name: str,
    track: str,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    label_names: list[str],
    train_time_sec: float,
    num_parameters: int,
    inference_ms_per_sample_cpu: float | None = None,
    hardware: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save standardized metrics.json and test_predictions.npz into artifact_dir."""
    d = Path(artifact_dir)
    d.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true, dtype=np.int64)
    y_proba = np.asarray(y_proba, dtype=np.float32)
    y_pred = np.argmax(y_proba, axis=1).astype(np.int64)

    metrics = compute_classification_metrics(y_true, y_proba, label_names)
    payload: dict[str, Any] = {
        "model_id": model_id,
        "display_name": display_name,
        "track": track,
        **metrics,
        "train_time_sec": round(float(train_time_sec), 2),
        "hardware": hardware or detect_hardware_label(),
        "num_parameters": int(num_parameters),
        "inference_ms_per_sample_cpu": (
            round(float(inference_ms_per_sample_cpu), 3)
            if inference_ms_per_sample_cpu is not None
            else None
        ),
    }
    if extra:
        payload["extra"] = extra

    with (d / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    np.savez_compressed(
        d / "test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba.astype(np.float16),
    )
    return payload
