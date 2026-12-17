"""GoEmotions dataset loading, single-label filtering, and split persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, resolve_path
from src.data.preprocess import normalize_text


def prepare_goemotions_splits(
    config: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Download GoEmotions (simplified), filter to single-label rows, normalize, and save."""
    from datasets import load_dataset

    cfg = config or load_config()
    out_dir = resolve_path(output_dir or cfg["paths"]["processed_data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = cfg["project"]["dataset_name"]
    dataset_config = cfg["project"]["dataset_config"]
    prep_cfg = cfg["preprocessing"]

    ds = load_dataset(dataset_name, dataset_config)
    label_names: list[str] = list(ds["train"].features["labels"].feature.names)

    split_map = {"train": "train", "validation": "val", "test": "test"}
    summary: dict[str, Any] = {
        "dataset": f"{dataset_name} ({dataset_config})",
        "num_classes": len(label_names),
        "labels": label_names,
        "splits": {},
    }

    for hf_split, out_name in split_map.items():
        raw_df = ds[hf_split].to_pandas()
        total_raw = len(raw_df)

        # Retain only rows with exactly 1 emotion label (Phase-1 Slide 5)
        single_mask = raw_df["labels"].apply(lambda x: len(x) == 1)
        filtered = raw_df.loc[single_mask].copy()
        filtered["label_id"] = filtered["labels"].apply(lambda x: int(x[0]))
        filtered["label_name"] = filtered["label_id"].apply(lambda i: label_names[i])
        filtered["raw_text"] = filtered["text"].astype(str)
        filtered["text"] = filtered["raw_text"].apply(
            lambda t: normalize_text(
                t,
                unescape_html=prep_cfg["unescape_html"],
                replace_urls=prep_cfg["replace_urls"],
                replace_reddit_handles=prep_cfg["replace_reddit_handles"],
            )
        )

        # Drop any rows that became empty after normalization
        filtered = filtered[filtered["text"].str.len() > 0].reset_index(drop=True)
        out_df = filtered[["id", "raw_text", "text", "label_id", "label_name"]]
        out_df.to_parquet(out_dir / f"{out_name}.parquet", index=False)

        counts = out_df["label_name"].value_counts().to_dict()
        summary["splits"][out_name] = {
            "raw_rows": int(total_raw),
            "retained_single_label_rows": int(len(out_df)),
            "dropped_multi_label_rows": int(total_raw - len(out_df)),
            "retention_rate": round(len(out_df) / total_raw, 4),
            "class_counts": {lbl: int(counts.get(lbl, 0)) for lbl in label_names},
        }

    # Save label map & dataset summary
    label_map = {
        "id2label": {str(i): lbl for i, lbl in enumerate(label_names)},
        "label2id": {lbl: i for i, lbl in enumerate(label_names)},
        "labels": label_names,
    }
    with (out_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    with (out_dir / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def load_processed_splits(
    processed_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load deterministic train, val, and test DataFrames plus ordered label list."""
    cfg = load_config()
    data_dir = resolve_path(processed_dir or cfg["paths"]["processed_data_dir"])

    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    with (data_dir / "label_map.json").open("r", encoding="utf-8") as f:
        label_names = json.load(f)["labels"]

    return train_df, val_df, test_df, label_names
