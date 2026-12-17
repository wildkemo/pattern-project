"""Project configuration loader and reproducibility helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "project_config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML project configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
