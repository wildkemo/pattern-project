"""Unit tests for shared preprocessing and custom TF-IDF vectorizer."""

from __future__ import annotations

import numpy as np

from src.data.preprocess import normalize_text
from src.data.vectorizer import CustomTfidfVectorizer


def test_normalize_text_preserves_emotion_cues() -> None:
    raw = "OMG!!! Check https://example.com/a?b=1 with u/alice on r/python &amp; celebrate 🎉"
    cleaned = normalize_text(raw)
    assert "<URL>" in cleaned
    assert "<USER>" in cleaned
    assert "<SUBREDDIT>" in cleaned
    assert "OMG!!!" in cleaned
    assert "&" in cleaned and "&amp;" not in cleaned
    assert "🎉" in cleaned


def test_normalize_text_whitespace_and_control_chars() -> None:
    raw = "  hello\u200b\tworld\n\n!  "
    assert normalize_text(raw) == "hello world !"


def test_custom_tfidf_fit_transform_and_save_load(tmp_path) -> None:
    docs = [
        "I am so happy today!!!",
        "I am so sad today",
        "happy happy joy!!!",
        "angry and disappointed",
    ]
    vec = CustomTfidfVectorizer(max_features=100, min_df=1, ngram_range=(1, 2))
    X = vec.fit_transform(docs)

    assert X.shape[0] == len(docs)
    assert X.shape[1] == len(vec.vocabulary_)
    # Check L2 row normalization
    norms = np.sqrt(np.asarray(X.power(2).sum(axis=1)).ravel())
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Save & load round-trip
    vec.save(tmp_path)
    loaded = CustomTfidfVectorizer.load(tmp_path)
    X_loaded = loaded.transform(docs)
    assert np.allclose(X.toarray(), X_loaded.toarray(), atol=1e-6)
