"""Train and evaluate the custom Bidirectional LSTM + Attention model."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path, set_global_seed
from src.data.dataset import load_processed_splits
from src.evaluation.metrics import save_evaluation_artifacts
from src.models.custom_bilstm import CustomBiLSTMClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Custom Bi-LSTM + Attention")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional train cap for quick smoke test")
    args = parser.parse_args()

    cfg = load_config()
    set_global_seed(cfg["project"]["seed"])

    train_df, val_df, test_df, label_names = load_processed_splits()
    if args.max_samples:
        train_df = train_df.iloc[: args.max_samples]
        val_df = val_df.iloc[: max(200, args.max_samples // 5)]

    b_cfg = cfg["bilstm"]
    model = CustomBiLSTMClassifier(
        num_classes=len(label_names),
        min_freq=b_cfg["min_freq"],
        max_vocab_size=b_cfg["max_vocab_size"],
        max_length=b_cfg["max_length"],
        embedding_dim=b_cfg["embedding_dim"],
        hidden_dim=b_cfg["hidden_dim"],
        num_layers=b_cfg["num_layers"],
        dropout=b_cfg["dropout"],
        batch_size=b_cfg["batch_size"],
        lr=b_cfg["lr"],
        weight_decay=b_cfg["weight_decay"],
        epochs=args.epochs or b_cfg["epochs"],
        patience=b_cfg["patience"],
        label_smoothing=b_cfg.get("label_smoothing", 0.05),
        class_weight=b_cfg.get("class_weight", "balanced_pow_0.25"),
    )

    print(f"Training Custom Bi-LSTM on device={model.device}...")
    t0 = time.perf_counter()
    model.fit(
        train_df["text"].tolist(),
        train_df["label_id"].to_numpy(dtype=np.int64),
        val_df["text"].tolist(),
        val_df["label_id"].to_numpy(dtype=np.int64),
    )
    train_time = time.perf_counter() - t0

    out_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / model.model_id
    model.save(out_dir)

    test_texts = test_df["text"].tolist()
    y_test = test_df["label_id"].to_numpy(dtype=np.int64)
    y_proba = model.predict_proba(test_texts)

    # Measure inference latency
    t_inf = time.perf_counter()
    for text in test_texts[:100]:
        _ = model.predict_proba([text])
    inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / 100.0

    metrics = save_evaluation_artifacts(
        out_dir,
        model_id=model.model_id,
        display_name=b_cfg["display_name"],
        track=model.track,
        y_true=y_test,
        y_proba=y_proba,
        label_names=label_names,
        train_time_sec=train_time,
        num_parameters=model.num_parameters(),
        inference_ms_per_sample_cpu=inf_ms if model.device.type == "cpu" else None,
        extra={"epochs_run": len(model.history_), "vocab_size": len(model.vocab or {})},
    )
    print(f"\nBi-LSTM Done -> Test Acc={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | Time={train_time:.1f}s")


if __name__ == "__main__":
    main()
