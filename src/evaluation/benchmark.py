"""Standardized CPU inference latency benchmarking for fair apples-to-apples comparison."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.data.dataset import load_processed_splits
from src.inference.registry import ModelRegistry


def benchmark_all_available_models(n_samples: int = 100, quantize_int8: bool = False) -> dict[str, float]:
    """Measure local CPU single-sample latency (ms) for every completed model artifact and update metrics.json."""
    cfg = load_config()
    _, _, test_df, _ = load_processed_splits()
    sample_texts = test_df["text"].tolist()[:n_samples]

    registry = ModelRegistry(artifacts_dir=resolve_path(cfg["paths"]["artifacts_dir"]), max_transformers_in_ram=1)
    available = registry.list_available_models()
    results: dict[str, float] = {}

    for meta in available:
        model_id = meta["model_id"]
        print(f"Benchmarking CPU inference for {meta['display_name']} ({model_id})...")
        model = registry.get_model(model_id, quantize_int8=quantize_int8)
        # Warmup
        _ = model.predict_proba(sample_texts[:3])

        n_eval = min(n_samples, 30 if meta["track"] == "pretrained" else n_samples)
        t0 = time.perf_counter()
        for text in sample_texts[:n_eval]:
            _ = model.predict_proba([text])
        ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / n_eval
        results[model_id] = round(ms_per_sample, 3)

        metrics_path = resolve_path(cfg["paths"]["artifacts_dir"]) / model_id / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            key = "inference_ms_per_sample_cpu_int8" if quantize_int8 else "inference_ms_per_sample_cpu"
            data[key] = results[model_id]
            with metrics_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        print(f"  -> {results[model_id]:.2f} ms/sample")

    return results


if __name__ == "__main__":
    benchmark_all_available_models()
