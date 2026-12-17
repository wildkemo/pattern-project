"""Aggregate standardized metrics.json across all trained models and generate comparison charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config, resolve_path

MODEL_ORDER = [
    "naive_bayes",
    "logistic_regression",
    "linear_svm",
    "bilstm",
    "bert",
    "roberta",
    "distilbert",
    "albert",
]


def load_all_metrics(artifacts_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Discover and load all artifacts/*/metrics.json files in canonical order."""
    cfg = load_config()
    root = resolve_path(artifacts_dir or cfg["paths"]["artifacts_dir"])
    if not root.exists():
        return []

    found: dict[str, dict[str, Any]] = {}
    for metrics_file in root.glob("*/metrics.json"):
        with metrics_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        found[data["model_id"]] = data

    ordered = [found[m] for m in MODEL_ORDER if m in found]
    for k, v in found.items():
        if k not in MODEL_ORDER:
            ordered.append(v)
    return ordered


def build_leaderboard_df(metrics_list: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert metrics dicts into a clean comparison DataFrame."""
    rows = []
    for m in metrics_list:
        rows.append(
            {
                "model_id": m["model_id"],
                "Model": m["display_name"],
                "Track": "From Scratch" if m["track"] == "custom" else "Pretrained",
                "Accuracy": m["accuracy"],
                "Macro F1": m["macro_f1"],
                "Weighted F1": m["weighted_f1"],
                "Top-3 Acc": m.get("top3_accuracy"),
                "Train Time (s)": m["train_time_sec"],
                "CPU Latency (ms)": m.get("inference_ms_per_sample_cpu"),
                "Parameters": m["num_parameters"],
                "Hardware": m.get("hardware", ""),
            }
        )
    return pd.DataFrame(rows)


def generate_comparison_report(
    artifacts_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
) -> Path:
    """Generate leaderboard CSV, Markdown summary, and publication-ready PNG figures."""
    cfg = load_config()
    out_dir = resolve_path(reports_dir or cfg["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_list = load_all_metrics(artifacts_dir)
    if not metrics_list:
        raise RuntimeError("No artifacts/*/metrics.json files found. Train at least one model first.")

    df = build_leaderboard_df(metrics_list)
    df.to_csv(out_dir / "leaderboard.csv", index=False)

    # Markdown table (pure Python, no optional tabulate dependency needed)
    view_df = df.drop(columns=["model_id"])
    headers = list(view_df.columns)
    md_lines = [
        "# Model Evaluation & Comparison Leaderboard\n",
        f"Models evaluated: **{len(df)} / 8**\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in view_df.iterrows():
        md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    md_lines.append("")
    (out_dir / "leaderboard.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 1. Accuracy vs Macro-F1 grouped bar chart
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df))
    width = 0.36
    ax.bar(x - width / 2, df["Accuracy"], width, label="Accuracy", color="#1f2937")
    ax.bar(x + width / 2, df["Macro F1"], width, label="Macro F1", color="#ef5350")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=25, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("GoEmotions (28-class Single-Label): Accuracy vs. Macro-F1")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_macro_f1.png", dpi=180)
    plt.close(fig)

    # 2. Trade-off scatter: Macro-F1 vs CPU Latency (if available)
    lat_df = df.dropna(subset=["CPU Latency (ms)"])
    if len(lat_df) >= 2:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        colors = {"From Scratch": "#2563eb", "Pretrained": "#ef5350"}
        for track, grp in lat_df.groupby("Track"):
            ax.scatter(
                grp["CPU Latency (ms)"],
                grp["Macro F1"],
                s=110,
                label=track,
                color=colors.get(track, "#333333"),
                alpha=0.9,
            )
            for _, row in grp.iterrows():
                ax.annotate(
                    row["Model"],
                    (row["CPU Latency (ms)"], row["Macro F1"]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=8.5,
                )
        ax.set_xscale("log")
        ax.set_xlabel("CPU Inference Latency (ms / sample, log scale)")
        ax.set_ylabel("Macro F1")
        ax.set_title("Performance vs. Inference Cost Trade-Off")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out_dir / "macro_f1_vs_latency.png", dpi=180)
        plt.close(fig)

    # 3. Per-class F1 heatmap across models
    per_class_rows = {}
    for m in metrics_list:
        if "per_class_f1" in m:
            per_class_rows[m["display_name"]] = m["per_class_f1"]
    if per_class_rows:
        hm_df = pd.DataFrame(per_class_rows)
        fig, ax = plt.subplots(figsize=(max(8, len(per_class_rows) * 1.4), 10))
        sns.heatmap(hm_df, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0.0, vmax=1.0, ax=ax)
        ax.set_title("Per-Emotion F1 Score Across Models")
        plt.tight_layout()
        fig.savefig(out_dir / "per_class_f1_heatmap.png", dpi=180)
        plt.close(fig)

    return out_dir
