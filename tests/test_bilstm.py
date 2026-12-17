"""Smoke test for CustomBiLSTMClassifier fit, predict_proba, and save/load round-trip."""

from __future__ import annotations

import numpy as np

from src.models.custom_bilstm import CustomBiLSTMClassifier


def test_bilstm_fit_save_load(tmp_path) -> None:
    train_texts = [
        "I am so happy and joyful today!",
        "This makes me furious and angry!",
        "I feel sad and heartbroken.",
        "Just an ordinary neutral note.",
    ] * 10
    y_train = np.array([0, 1, 2, 3] * 10, dtype=np.int64)

    val_texts = train_texts[:8]
    y_val = y_train[:8]

    clf = CustomBiLSTMClassifier(
        num_classes=4,
        min_freq=1,
        max_vocab_size=200,
        max_length=16,
        embedding_dim=16,
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        batch_size=8,
        epochs=2,
        patience=2,
        device="cpu",
    )
    clf.fit(train_texts, y_train, val_texts, y_val)

    probs = clf.predict_proba(val_texts)
    assert probs.shape == (len(val_texts), 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert clf.num_parameters() > 0

    clf.save(tmp_path / "bilstm")
    loaded = CustomBiLSTMClassifier.load(tmp_path / "bilstm", device="cpu")
    probs_loaded = loaded.predict_proba(val_texts)
    assert np.allclose(probs, probs_loaded, atol=1e-5)
