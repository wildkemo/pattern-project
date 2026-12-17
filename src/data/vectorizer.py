"""From-scratch sparse TF-IDF Vectorizer built with Python, NumPy, and SciPy.

Implements tokenization (preserving punctuation cues and emojis), n-gram
extraction, document-frequency thresholding, sublinear TF scaling, smooth IDF
weighting, and L2 row normalization without relying on scikit-learn.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import sparse

# Matches:
# - special tokens like <URL>, <USER>, <SUBREDDIT>
# - words including contractions (don't, i'm)
# - repeated expressive punctuation (!!!, ???, !?)
# - individual non-whitespace symbols / emojis
_TOKEN_RE = re.compile(
    r"<[A-Za-z]+>|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*|[!?]{2,}|[^\w\s]",
    re.UNICODE,
)


def tokenize_for_tfidf(text: str, lowercase: bool = False) -> list[str]:
    """Tokenize normalized text while preserving expressive punctuation and emojis."""
    if lowercase:
        text = text.lower()
    return _TOKEN_RE.findall(text)


def extract_ngrams(tokens: list[str], ngram_range: tuple[int, int]) -> list[str]:
    """Generate n-grams in [min_n, max_n] from a token list."""
    min_n, max_n = ngram_range
    if min_n == 1 and max_n == 1:
        return tokens
    out: list[str] = []
    n_tok = len(tokens)
    for n in range(min_n, max_n + 1):
        if n == 1:
            out.extend(tokens)
        elif n <= n_tok:
            out.extend(" ".join(tokens[i : i + n]) for i in range(n_tok - n + 1))
    return out


class CustomTfidfVectorizer:
    """From-scratch sparse TF-IDF vectorizer with sublinear TF and L2 normalization."""

    def __init__(
        self,
        max_features: int = 30000,
        min_df: int = 2,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        lowercase: bool = False,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.ngram_range = tuple(ngram_range)
        self.sublinear_tf = sublinear_tf
        self.lowercase = lowercase

        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray = np.array([], dtype=np.float32)

    def fit(self, texts: Iterable[str]) -> "CustomTfidfVectorizer":
        """Fit vocabulary and smooth IDF weights strictly on training texts."""
        doc_freq: Counter[str] = Counter()
        term_freq: Counter[str] = Counter()
        n_docs = 0

        for text in texts:
            n_docs += 1
            tokens = tokenize_for_tfidf(text, lowercase=self.lowercase)
            ngrams = extract_ngrams(tokens, self.ngram_range)
            term_freq.update(ngrams)
            doc_freq.update(set(ngrams))

        # Filter by min_df and keep top max_features by total frequency (tie-break alphabetically)
        candidates = [
            (term, term_freq[term], df)
            for term, df in doc_freq.items()
            if df >= self.min_df
        ]
        candidates.sort(key=lambda x: (-x[1], x[0]))
        if self.max_features is not None and len(candidates) > self.max_features:
            candidates = candidates[: self.max_features]

        self.vocabulary_ = {term: idx for idx, (term, _, _) in enumerate(candidates)}
        dfs = np.array([df for _, _, df in candidates], dtype=np.float64)

        # Smooth IDF: log((1 + N) / (1 + df)) + 1.0
        self.idf_ = (np.log((1.0 + n_docs) / (1.0 + dfs)) + 1.0).astype(np.float32)
        return self

    def transform(self, texts: Iterable[str]) -> sparse.csr_matrix:
        """Transform texts into an L2-normalized sparse TF-IDF CSR matrix."""
        if not self.vocabulary_:
            raise RuntimeError("CustomTfidfVectorizer must be fitted before transform().")

        vocab = self.vocabulary_
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        row_idx = 0
        for text in texts:
            tokens = tokenize_for_tfidf(text, lowercase=self.lowercase)
            ngrams = extract_ngrams(tokens, self.ngram_range)
            counts = Counter(ng for ng in ngrams if ng in vocab)
            for ng, cnt in counts.items():
                rows.append(row_idx)
                cols.append(vocab[ng])
                val = (1.0 + np.log(cnt)) if self.sublinear_tf else float(cnt)
                data.append(val)
            row_idx += 1

        mat = sparse.csr_matrix(
            (np.array(data, dtype=np.float32), (rows, cols)),
            shape=(row_idx, len(vocab)),
            dtype=np.float32,
        )

        # Multiply by IDF
        mat = mat.multiply(self.idf_).tocsr()

        # L2 normalize each row
        row_norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
        inv_norms = np.zeros_like(row_norms, dtype=np.float32)
        nonzero = row_norms > 0
        inv_norms[nonzero] = 1.0 / row_norms[nonzero]
        mat = sparse.diags(inv_norms).dot(mat).tocsr()
        return mat

    def fit_transform(self, texts: list[str]) -> sparse.csr_matrix:
        """Fit on texts and return their TF-IDF matrix."""
        self.fit(texts)
        return self.transform(texts)

    def save(self, directory: str | Path) -> None:
        """Persist vectorizer vocabulary, IDF weights, and config."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "ngram_range": list(self.ngram_range),
            "sublinear_tf": self.sublinear_tf,
            "lowercase": self.lowercase,
            "vocabulary": self.vocabulary_,
        }
        with (d / "vectorizer.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f)
        np.save(d / "idf.npy", self.idf_)

    @classmethod
    def load(cls, directory: str | Path) -> "CustomTfidfVectorizer":
        """Load a persisted CustomTfidfVectorizer."""
        d = Path(directory)
        with (d / "vectorizer.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        vec = cls(
            max_features=meta["max_features"],
            min_df=meta["min_df"],
            ngram_range=tuple(meta["ngram_range"]),
            sublinear_tf=meta["sublinear_tf"],
            lowercase=meta["lowercase"],
        )
        vec.vocabulary_ = {k: int(v) for k, v in meta["vocabulary"].items()}
        vec.idf_ = np.load(d / "idf.npy")
        return vec
