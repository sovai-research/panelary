"""Fold-local text features and fixed, integer token scoring. No model downloads."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

_WORD = re.compile(r"\b\w\w+\b")


def _terms(text: str, chars: bool) -> Iterator[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    if chars:
        for part in text.split():
            padded = f" {part} "
            for size in range(3, min(5, len(padded)) + 1):
                for start in range(len(padded) - size + 1):
                    yield padded[start : start + size]
    else:
        words = _WORD.findall(text)
        yield from words
        for i in range(1, len(words)):
            yield words[i - 1] + " " + words[i]


def _unit(rows: np.ndarray) -> np.ndarray:
    # Scale first to avoid overflow and underflow in the norm. Keep zero rows.
    peak = np.max(np.abs(rows), axis=1, keepdims=True)
    scaled = rows / np.where(peak == 0, 1.0, peak)
    norm = np.sqrt((scaled * scaled).sum(axis=1, keepdims=True))
    return scaled / np.where(norm == 0, 1.0, norm)


def _matrix(data: ArrayLike, name: str) -> np.ndarray:
    x = np.asarray(data)
    if x.ndim != 2 or x.shape[1] == 0 or x.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a two-dimensional real matrix with columns")
    x = np.asarray(x, dtype=np.float64, order="C")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _documents(data: Iterable[str]) -> list[str]:
    if isinstance(data, (str, bytes)):
        raise TypeError("Pass a collection of strings, even for a single document")
    rows = list(data)
    if not all(isinstance(row, str) for row in rows):
        raise TypeError("Each document must be a string")
    return rows


def text_features(
    train: Iterable[str],
    documents: Iterable[str],
    *,
    max_features: int = 4096,
    train_vectors: ArrayLike | None = None,
    vectors: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit word and character TF-IDF on a training fold and encode both sets.

    Parameters
    ----------
    train, documents
        Training strings and separate strings to score. For dated data, pass
        only training rows available at the decision cutoff. Refit per fold.
    max_features
        Vocabulary limit for each of the two lexical blocks, ranked by
        training document frequency with alphabetical ties.
    train_vectors, vectors
        Optional dense matrices of the same width, one row per string.
        Use a frozen encoder available at the cutoff, such as a local
        Model2Vec model. The caller is responsible for its training history.

    Returns
    -------
    tuple of numpy.ndarray
        Dense float64 training and scoring rows. Word unigrams and bigrams
        and within-word character 3–5 grams each get half the lexical weight
        in the dot product. When supplied, normalised vectors are appended
        and receive half the total weight. An unseen block stays zero.

    Raises
    ------
    ValueError
        For missing training terms, invalid sizes or incompatible vectors.

    Examples
    --------
    >>> x, z = text_features(["open account", "close card"], ["open card"])
    >>> x.shape[0], z.shape[0]
    (2, 1)
    """
    if (
        isinstance(max_features, bool)
        or not isinstance(max_features, (int, np.integer))
        or max_features < 1
    ):
        raise ValueError("max_features must be a positive integer")
    fit, test = _documents(train), _documents(documents)
    if not fit:
        raise ValueError("Supply at least one training document")
    if (train_vectors is None) != (vectors is None):
        raise ValueError("Supply train_vectors and vectors together")
    blocks: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    for chars in (False, True):
        df: Counter[str] = Counter()
        for row in fit:
            df.update(set(_terms(row, chars)))
        terms = sorted(df, key=lambda t: (-df[t], t))[:max_features]
        if not terms:
            continue
        vocab = {term: i for i, term in enumerate(terms)}
        idf = 1.0 + np.log((1.0 + len(fit)) / (1.0 + np.array([df[t] for t in terms])))
        for dest, rows in zip(blocks, (fit, test), strict=True):
            matrix = np.zeros((len(rows), len(terms)), dtype=np.float64)
            for i, row in enumerate(rows):
                for term, count in Counter(_terms(row, chars)).items():
                    j = vocab.get(term)
                    if j is not None:
                        matrix[i, j] = (1.0 + np.log(count)) * idf[j]
            dest.append(_unit(matrix))
    if not blocks[0]:
        raise ValueError("No training terms found")
    weight = 1.0 if vectors is None else 0.5
    factor = np.sqrt(weight / len(blocks[0]))
    for dest in blocks:
        for block in dest:
            block *= factor
    if train_vectors is not None and vectors is not None:
        a, b = _matrix(train_vectors, "train_vectors"), _matrix(vectors, "vectors")
        if len(a) != len(fit) or len(b) != len(test) or a.shape[1] != b.shape[1]:
            raise ValueError(
                "Align vectors with each set of documents and use equal widths"
            )
        for dest, values in zip(blocks, (a, b), strict=True):
            dest.append(_unit(values) * np.sqrt(0.5))
    return np.hstack(blocks[0]), np.hstack(blocks[1])


@dataclass(frozen=True, eq=False)
class TokenHead:
    """A fixed INT16 token-to-class table stored as two byte planes."""

    _high: np.ndarray
    _low: np.ndarray
    _scale: np.ndarray

    @property
    def nbytes(self) -> int:
        """Return the table and scale storage in bytes, excluding tokenisation."""
        return self._high.nbytes + self._low.nbytes + self._scale.nbytes

    def predict(
        self, token_ids: Iterable[ArrayLike], *, split: bool = True
    ) -> np.ndarray:
        """Return the first maximum class index for each sequence.

        Parameters
        ----------
        token_ids
            One non-empty sequence of integer vocabulary indices per example.
        split
            Read low bytes only for classes that can still win. False reads
            every byte. Both methods score the same quantised table.

        Returns
        -------
        numpy.ndarray
            One class index per input. This does not estimate probabilities.

        Raises
        ------
        ValueError
            If a sequence is empty or contains an invalid index.
        """
        return self._evaluate(token_ids, split)[0]

    def _evaluate(
        self, token_ids: Iterable[ArrayLike], split: bool
    ) -> tuple[np.ndarray, int]:
        labels = []
        reads = 0
        for row in token_ids:
            ids = np.asarray(row)
            if (
                ids.ndim != 1
                or not ids.size
                or ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() >= self._high.shape[0]
            ):
                raise ValueError(
                    "Use a non-empty sequence of in-range integer token IDs"
                )
            if ids.size > np.iinfo(
                np.int64
            ).max // 32768 or self._scale.max() > np.finfo(np.float64).max / (
                32768 * ids.size
            ):
                raise ValueError("Scores too large to accumulate safely")
            # Exact integer sums, even for repeated tokens. The omitted low
            # bytes contribute between 0 and 255 per token, including ties.
            high = self._high[ids].sum(axis=0, dtype=np.int64) * 256
            if split:
                lower = high * self._scale
                upper = (high + 255 * ids.size) * self._scale
                cols = np.flatnonzero(upper >= lower.max())
                if len(cols) == 1:
                    labels.append(int(cols[0]))
                    continue
            else:
                cols = np.arange(self._scale.size)
            low = self._low[np.ix_(ids, cols)].sum(axis=0, dtype=np.int64)
            reads += ids.size * cols.size
            labels.append(int(cols[((high[cols] + low) * self._scale[cols]).argmax()]))
        return np.asarray(labels, dtype=np.intp), reads


def token_head(scores: ArrayLike) -> TokenHead:
    """Quantise a fixed additive token classifier into a compact INT16 table.

    Parameters
    ----------
    scores
        One row per token, one column per class. For mean pooling with a
        bias-free linear classifier use the embedding table times the trained
        weights. Fit those weights only on the training fold. A lexical or
        contextual component cannot be folded into static token scores.

    Returns
    -------
    TokenHead
        A label-only classifier. Both byte paths agree on the quantised
        labels. Quantisation itself can change floating-point decisions.

    Raises
    ------
    ValueError
        For nonfinite scores or an invalid table shape.

    Examples
    --------
    Train a semantic-only head from the vector block of a hybrid feature
    matrix. The other columns remain available to a separate lexical model.

    >>> table = np.eye(2)
    >>> x, z = text_features(["cat", "dog"], ["dog"], train_vectors=table,
    ...                      vectors=table[[1]])
    >>> weights = x[:, -2:].T @ np.eye(2)
    >>> head = token_head(table @ weights)
    >>> head.predict([[1]]).tolist()
    [1]
    """
    x = _matrix(scores, "scores")
    if len(x) == 0 or x.shape[1] < 2:
        raise ValueError("Supply at least one token and two classes")
    peak = np.max(np.abs(x), axis=0)
    scale = np.maximum(peak / 32767, np.nextafter(0.0, 1.0))
    scale[peak == 0] = 1.0
    q = np.rint(x / scale).clip(-32767, 32767).astype(np.int16)
    high, low = (q >> 8).astype(np.int8), (q & 255).astype(np.uint8)
    for arr in (high, low, scale):
        arr.setflags(write=False)
    return TokenHead(high, low, scale)
