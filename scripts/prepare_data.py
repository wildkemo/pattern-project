"""Prepare deterministic single-label GoEmotions train/val/test splits."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, set_global_seed
from src.data.dataset import prepare_goemotions_splits


def main() -> None:
    cfg = load_config()
    set_global_seed(cfg["project"]["seed"])
    print("Downloading and preparing GoEmotions (simplified, single-label retained)...")
    summary = prepare_goemotions_splits(cfg)

    print(f"\nDataset: {summary['dataset']} | Classes: {summary['num_classes']}")
    for split_name, stats in summary["splits"].items():
        print(
            f"  - {split_name:5s}: {stats['retained_single_label_rows']:5d} retained / "
            f"{stats['raw_rows']:5d} raw ({stats['retention_rate']*100:.1f}%)"
        )
    print("\nSaved splits to data/processed/ successfully.")


if __name__ == "__main__":
    main()
