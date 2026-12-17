"""Unit tests verifying mathematical correctness & sklearn parity of custom classical models."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from scipy import sparse

from src.data.vectorizer import CustomTfidfVectorizer
from src.models.custom_logreg import CustomSoftmaxLogisticRegression
from src.models.custom_nb import CustomMultinomialNB
from src.models.custom_svm import CustomLinearSVM


def _make_synthetic_text_dataset():
    rng = np.random.default_rng(42)
    vocab_by_class = [
        ["happy", "joy", "awesome", "wonderful", "celebrate", "smile", "great"],
        ["angry", "furious", "hate", "annoying", "terrible", "rage", "mad"],
        ["sad", "grief", "cry", "heartbroken", "lonely", "sorry", "tears"],
        ["neutral", "okay", "report", "schedule", "meeting", "update", "notes"],
    ]
    texts, labels = [], []
    for c, words in enumerate(vocab_by_class):
        for _ in range(80):
            chosen = rng.choice(words, size=4, replace=True)
            texts.append(" ".join(chosen))
            labels.append(c)
    return texts, np.array(labels, dtype=np.int64)


def test_custom_nb_matches_sklearn(tmp_path) -> None:
    texts, y = _make_synthetic_text_dataset()
    vec = CustomTfidfVectorizer(max_features=500, min_df=1, ngram_range=(1, 1))
    X = vec.fit_transform(texts)

    custom_nb = CustomMultinomialNB(alpha=0.5, num_classes=4, vectorizer=vec).fit_matrix(X, y)
    sk_nb = MultinomialNB(alpha=0.5).fit(X, y)

    p_custom = custom_nb.predict_proba_matrix(X)
    p_sk = sk_nb.predict_proba(X)

    assert p_custom.shape == (len(texts), 4)
    assert np.allclose(p_custom.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(p_custom, p_sk, atol=1e-4)

    # Save & reload round-trip
    custom_nb.save(tmp_path / "nb")
    loaded = CustomMultinomialNB.load(tmp_path / "nb")
    assert np.allclose(loaded.predict_proba(texts[:10]), p_custom[:10], atol=1e-5)


def test_custom_logreg_and_svm_converge_and_match_sklearn(tmp_path) -> None:
    X_dense, y = make_classification(
        n_samples=400,
        n_features=40,
        n_informative=20,
        n_redundant=5,
        n_classes=4,
        random_state=42,
    )
    X_sp = sparse.csr_matrix(X_dense.astype(np.float32))

    # Logistic Regression parity
    custom_lr = CustomSoftmaxLogisticRegression(
        num_classes=4, lr=0.05, weight_decay=1e-3, epochs=40, batch_size=64, class_weight=None, seed=42
    ).fit_matrix(X_sp, y)
    sk_lr = LogisticRegression(max_iter=500, random_state=42).fit(X_dense, y)

    acc_custom_lr = float(np.mean(np.argmax(custom_lr.predict_proba_matrix(X_sp), axis=1) == y))
    acc_sk_lr = float(np.mean(sk_lr.predict(X_dense) == y))
    assert acc_custom_lr >= acc_sk_lr - 0.05

    # Linear SVM parity
    custom_svm = CustomLinearSVM(
        num_classes=4, lr=0.05, reg_lambda=1e-3, epochs=40, batch_size=64, class_weight=None, seed=42
    ).fit_matrix(X_sp, y)
    sk_svm = LinearSVC(random_state=42, max_iter=2000).fit(X_dense, y)

    acc_custom_svm = float(np.mean(np.argmax(custom_svm.predict_proba_matrix(X_sp), axis=1) == y))
    acc_sk_svm = float(np.mean(sk_svm.predict(X_dense) == y))
    assert acc_custom_svm >= acc_sk_svm - 0.05

    # Save & load checks
    custom_lr.save(tmp_path / "lr")
    loaded_lr = CustomSoftmaxLogisticRegression.load(tmp_path / "lr")
    assert np.allclose(loaded_lr.predict_proba_matrix(X_sp[:10]), custom_lr.predict_proba_matrix(X_sp[:10]), atol=1e-5)

    custom_svm.save(tmp_path / "svm")
    loaded_svm = CustomLinearSVM.load(tmp_path / "svm")
    assert np.allclose(loaded_svm.predict_proba_matrix(X_sp[:10]), custom_svm.predict_proba_matrix(X_sp[:10]), atol=1e-5)
