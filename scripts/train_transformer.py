"""Train and evaluate pretrained HuggingFace Transformers (BERT, RoBERTa, DistilBERT, ALBERT)."""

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
from src.models.hf_transformer import HFTransformerClassifier


def train_single_transformer(
    model_key: str,
    cfg: dict,
    epochs_override: int | None = None,
    max_samples: int | None = None,
) -> None:
    set_global_seed(cfg["project"]["seed"])
    train_df, val_df, test_df, label_names = load_processed_splits()

    if max_samples:
        train_df = train_df.iloc[:max_samples]
        val_df = val_df.iloc[: max(100, max_samples // 5)]

    t_cfg = cfg["transformers"]
    m_cfg = t_cfg["models"][model_key]

    clf = HFTransformerClassifier(
        model_id=model_key,
        display_name=m_cfg["display_name"],
        pretrained_name=m_cfg["pretrained_name"],
        num_classes=len(label_names),
        max_length=t_cfg["max_length"],
        lr=m_cfg["lr"],
        weight_decay=t_cfg["weight_decay"],
        warmup_ratio=t_cfg["warmup_ratio"],
        batch_size=t_cfg["batch_size"],
        eval_batch_size=t_cfg["eval_batch_size"],
        epochs=epochs_override or t_cfg["epochs"],
        label_smoothing=t_cfg.get("label_smoothing", 0.05),
        class_weight=t_cfg.get("class_weight", "balanced_pow_0.25"),
    )

    print(f"\n=== Fine-tuning {m_cfg['display_name']} ({m_cfg['pretrained_name']}) on {clf.device} ===")
    t0 = time.perf_counter()
    clf.fit(
        train_df["text"].tolist(),
        train_df["label_id"].to_numpy(dtype=np.int64),
        val_df["text"].tolist(),
        val_df["label_id"].to_numpy(dtype=np.int64),
        label_names=label_names,
    )
    train_time = time.perf_counter() - t0

    out_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / model_key
    clf.save(out_dir)

    test_texts = test_df["text"].tolist()
    y_test = test_df["label_id"].to_numpy(dtype=np.int64)
    y_proba = clf.predict_proba(test_texts)

    metrics = save_evaluation_artifacts(
        out_dir,
        model_id=model_key,
        display_name=m_cfg["display_name"],
        track=clf.track,
        y_true=y_test,
        y_proba=y_proba,
        label_names=label_names,
        train_time_sec=train_time,
        num_parameters=clf.num_parameters(),
        inference_ms_per_sample_cpu=None,  # Benchmarked apples-to-apples locally via src/evaluation/benchmark.py
        extra={"pretrained_name": m_cfg["pretrained_name"], "history": clf.history_},
    )
    print(f"-> {m_cfg['display_name']} | Test Acc={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | Time={train_time:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune pretrained Transformers on GoEmotions")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["bert", "roberta", "distilbert", "albert", "all"],
        help="Which Transformer model to fine-tune",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional train cap for smoke test")
    args = parser.parse_args()

    cfg = load_config()
    targets = ["bert", "roberta", "distilbert", "albert"] if args.model == "all" else [args.model]
    for model_key in targets:
        train_single_transformer(model_key, cfg, epochs_override=args.epochs, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
