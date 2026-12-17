"""Offline-safe lazy-loading model registry with LRU caching for the Streamlit GUI."""

from __future__ import annotations

import gc
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path
from src.evaluation.compare import MODEL_ORDER
from src.models.base import EmotionModel
from src.models.custom_bilstm import CustomBiLSTMClassifier
from src.models.custom_logreg import CustomSoftmaxLogisticRegression
from src.models.custom_nb import CustomMultinomialNB
from src.models.custom_svm import CustomLinearSVM
from src.models.hf_transformer import HFTransformerClassifier

_CUSTOM_LOADERS = {
    "naive_bayes": CustomMultinomialNB,
    "logistic_regression": CustomSoftmaxLogisticRegression,
    "linear_svm": CustomLinearSVM,
    "bilstm": CustomBiLSTMClassifier,
}


class ModelRegistry:
    """Discovers trained artifacts and lazy-loads models with RAM-safe LRU eviction for Transformers."""

    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        max_transformers_in_ram: int = 2,
    ) -> None:
        cfg = load_config()
        self.artifacts_dir = resolve_path(artifacts_dir or cfg["paths"]["artifacts_dir"])
        self.max_transformers_in_ram = max(1, int(max_transformers_in_ram))
        self._light_cache: dict[str, EmotionModel] = {}
        self._transformer_cache: OrderedDict[tuple[str, bool], EmotionModel] = OrderedDict()

    def list_available_models(self) -> list[dict[str, Any]]:
        """Return metadata for every model whose weights and config exist locally."""
        if not self.artifacts_dir.exists():
            return []

        found: dict[str, dict[str, Any]] = {}
        for cfg_path in self.artifacts_dir.glob("*/config.json"):
            model_dir = cfg_path.parent
            with cfg_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            model_id = meta["model_id"]

            # Verify weights exist
            has_weights = (
                (model_dir / "weights.npz").exists()
                or (model_dir / "model.pt").exists()
                or (model_dir / "checkpoint").exists()
            )
            if has_weights:
                found[model_id] = meta

        ordered = [found[m] for m in MODEL_ORDER if m in found]
        for k, v in found.items():
            if k not in MODEL_ORDER:
                ordered.append(v)
        return ordered

    def get_model(self, model_id: str, quantize_int8: bool = False) -> EmotionModel:
        """Load and return the requested model, using LRU caching for heavy Transformers."""
        model_dir = self.artifacts_dir / model_id
        if not model_dir.exists():
            raise FileNotFoundError(f"Artifact directory not found for model '{model_id}': {model_dir}")

        if model_id in _CUSTOM_LOADERS:
            if model_id not in self._light_cache:
                loader_cls = _CUSTOM_LOADERS[model_id]
                self._light_cache[model_id] = loader_cls.load(model_dir)
            return self._light_cache[model_id]

        # Pretrained Transformer: LRU cache keyed by (model_id, quantize_int8)
        cache_key = (model_id, bool(quantize_int8))
        if cache_key in self._transformer_cache:
            self._transformer_cache.move_to_end(cache_key)
            return self._transformer_cache[cache_key]

        while len(self._transformer_cache) >= self.max_transformers_in_ram:
            _, evicted = self._transformer_cache.popitem(last=False)
            del evicted
            gc.collect()

        model = HFTransformerClassifier.load(
            model_dir, device="cpu", quantize_int8=quantize_int8
        )
        self._transformer_cache[cache_key] = model
        return model

    def clear_transformer_cache(self) -> None:
        """Free cached Transformer models from RAM."""
        self._transformer_cache.clear()
        gc.collect()
