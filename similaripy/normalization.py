"""Normalizations and weightings of sparse matrices (row/column norms,
TF-IDF, BM25, binarize)."""

from math import e
from typing import Literal

import scipy.sparse as sps

from . import _core  # ty: ignore[missing-module-member]  (compiled, no stub)
from ._s_plus import SparseInput, _csr_output, _sparse

__all__ = ["binarize", "bm25", "bm25plus", "normalize", "tfidf"]

# ---- Private helpers ----


def _sparse_or_raise(X: SparseInput):
    """X's arrays for the core, which copies them canonical (float32 values,
    int32 indices) and checks the values (finite; non-negative for the term
    weightings).

    Raises:
        TypeError: If X is not a sparse matrix.
    """
    if not sps.issparse(X):
        raise TypeError("X must be a sparse matrix")
    return _sparse(X)


def _transformed(X: SparseInput, axis: int, op, **kwargs) -> sps.csr_array:
    """
    `op` (a `_core` normalization) on X's rows (axis 1) or columns (axis 0,
    column statistics in the core: no transposes): one GIL-free call copies X
    canonical, checks it and normalizes the copy.
    """
    m = _sparse_or_raise(X)
    indptr, indices, data = op(m=m, axis=axis, **kwargs)
    return _csr_output(data, indices, indptr, m.shape)


# ---- Public API ----


def normalize(
    X: sps.sparray | sps.spmatrix,
    *,
    norm: Literal["l1", "l2", "max"] = "l2",
    axis: int = 1,
) -> sps.csr_array:
    """
    Normalize a sparse matrix along rows or columns using L1, L2, or max-norm.

    Signed input is fine; rows of zeros (empty after canonicalization) stay
    unchanged.

    Args:
        X: sparse matrix; negative values are fine.
        norm: "l1" (sum of |x|), "l2" (sqrt of the sum of x^2) or "max"
            (the largest |x|).
        axis: 1 = normalize each row (default), 0 = each column.

    Returns:
        A new float32 CSR matrix (duplicates summed, no stored zeros: a value
            the operation makes 0 is dropped too); X never changes.

    Raises:
        TypeError: on a non-sparse X.
        ValueError: on a NaN or inf value, or an invalid `norm` or `axis`.
    """
    return _transformed(X, axis, _core.normalize, norm=norm)


def binarize(X: sps.sparray | sps.spmatrix) -> sps.csr_array:
    """
    Set every non-zero entry to 1.0 (set semantics): duplicates are summed
    first, then explicit zeros dropped. A negative value is an interaction
    too: it becomes 1.0.

    Same values as `binary=True` in the similarity functions, as a separate
    step: binarize only one of the two matrices, or binarize before another
    normalization.

    Args:
        X: sparse matrix; negative values count as interactions too.

    Returns:
        A new float32 CSR matrix (duplicates summed, explicit zeros dropped);
            X never changes.

    Raises:
        TypeError: on a non-sparse X.
        ValueError: on a NaN or inf value (checked before the values become 1).
    """
    m = _sparse_or_raise(X)
    indptr, indices, data = _core.binarize(m=m)
    return _csr_output(data, indices, indptr, m.shape)


def bm25(
    X: sps.sparray | sps.spmatrix,
    *,
    axis: int = 1,
    k1: float = 1.2,
    b: float = 0.75,
    logbase: float = e,
    tf_mode: Literal["binary", "raw", "sqrt", "freq", "log"] = "raw",
    idf_mode: Literal["unary", "base", "smooth", "prob", "bm25", "bm25_robertson"] = "bm25",
) -> sps.csr_array:
    """
    Apply BM25 normalization to a sparse matrix.

    Each entry becomes `idf * tf / (tf + k1 * (1 - b + b * len / avg_len))`, the
    Lucene / Elasticsearch / bm25s formula: positive with the default
    `idf_mode`, and without Robertson's `(k1 + 1)` factor, a constant that
    changes no ranking.

    Args:
        X: sparse matrix of term frequencies (e.g. the URM): values >= 0,
            checked after summing duplicates.
        axis: 1 = rows are the documents (default), 0 = columns.
        k1: term-frequency saturation, >= 0: higher saturates later.
        b: document-length normalization, in [0, 1] (0 = none).
        logbase: base of the IDF logarithm, > 1.
        tf_mode: term-frequency transform: "binary", "raw", "sqrt", "freq" or
            "log" (see the TF modes in the Normalizations guide).
        idf_mode: inverse document frequency: "unary", "base", "smooth", "prob",
            "bm25" (always > 0) or "bm25_robertson" (negative for terms in more
            than half the documents); see the IDF modes in the Normalizations guide.

    Returns:
        A new float32 CSR matrix (duplicates summed, no stored zeros: a value
            the operation makes 0 is dropped too); X never changes.

    Raises:
        TypeError: on a non-sparse X.
        ValueError: on a negative, NaN or inf value, an invalid `axis`,
            `tf_mode` or `idf_mode`, or a `logbase` <= 1, `k1` < 0 or `b`
            outside [0, 1].
    """
    return _transformed(
        X,
        axis,
        _core.bm25plus,
        k1=k1,
        b=b,
        delta=0.0,
        tf_mode=tf_mode,
        idf_mode=idf_mode,
        logbase=logbase,
        name="bm25",
    )


def bm25plus(
    X: sps.sparray | sps.spmatrix,
    *,
    axis: int = 1,
    k1: float = 1.2,
    b: float = 0.75,
    delta: float = 1.0,
    logbase: float = e,
    tf_mode: Literal["binary", "raw", "sqrt", "freq", "log"] = "raw",
    idf_mode: Literal["unary", "base", "smooth", "prob", "bm25", "bm25_robertson"] = "bm25",
) -> sps.csr_array:
    """
    Apply BM25+ normalization to a sparse matrix.

    Each entry becomes `idf * (tf / (tf + k1 * (1 - b + b * len / avg_len)) + delta)`:
    `bm25` plus `delta * idf`, with the same TF part as `bm25` (no `(k1 + 1)`
    factor): to rank like the paper's BM25+ with delta d, pass `delta=d / (k1 + 1)`.

    Args:
        X: sparse matrix of term frequencies (e.g. the URM): values >= 0,
            checked after summing duplicates.
        axis: 1 = rows are the documents (default), 0 = columns.
        k1: term-frequency saturation, >= 0: higher saturates later.
        b: document-length normalization, in [0, 1] (0 = none).
        delta: BM25+ lower bound added to every term weight, >= 0 (> 0 keeps rare
            terms in long documents from vanishing).
        logbase: base of the IDF logarithm, > 1.
        tf_mode: term-frequency transform: "binary", "raw", "sqrt", "freq" or
            "log" (see the TF modes in the Normalizations guide).
        idf_mode: inverse document frequency: "unary", "base", "smooth", "prob",
            "bm25" (always > 0) or "bm25_robertson" (negative for terms in more
            than half the documents); see the IDF modes in the Normalizations guide.

    Returns:
        A new float32 CSR matrix (duplicates summed, no stored zeros: a value
            the operation makes 0 is dropped too); X never changes.

    Raises:
        TypeError: on a non-sparse X.
        ValueError: on a negative, NaN or inf value, an invalid `axis`,
            `tf_mode` or `idf_mode`, or a `logbase` <= 1, `k1` < 0, `b`
            outside [0, 1] or `delta` < 0.
    """
    return _transformed(
        X,
        axis,
        _core.bm25plus,
        name="bm25plus",
        k1=k1,
        b=b,
        delta=delta,
        tf_mode=tf_mode,
        idf_mode=idf_mode,
        logbase=logbase,
    )


def tfidf(
    X: sps.sparray | sps.spmatrix,
    *,
    axis: int = 1,
    logbase: float = e,
    tf_mode: Literal["binary", "raw", "sqrt", "freq", "log"] = "sqrt",
    idf_mode: Literal["unary", "base", "smooth", "prob", "bm25", "bm25_robertson"] = "smooth",
) -> sps.csr_array:
    """
    Apply TF-IDF normalization to a sparse matrix.

    Args:
        X: sparse matrix of term frequencies (e.g. the URM): values >= 0,
            checked after summing duplicates.
        axis: 1 = rows are the documents (default), 0 = columns.
        logbase: base of the IDF logarithm, > 1.
        tf_mode: term-frequency transform: "binary", "raw", "sqrt", "freq" or
            "log" (see the TF modes in the Normalizations guide).
        idf_mode: inverse document frequency: "unary", "base", "smooth", "prob",
            "bm25" (always > 0) or "bm25_robertson" (negative for terms in more
            than half the documents); see the IDF modes in the Normalizations guide.

    Returns:
        A new float32 CSR matrix (duplicates summed, no stored zeros: a value
            the operation makes 0 is dropped too); X never changes.

    Raises:
        TypeError: on a non-sparse X.
        ValueError: on a negative, NaN or inf value, an invalid `axis`,
            `tf_mode` or `idf_mode`, or a `logbase` <= 1.
    """
    return _transformed(X, axis, _core.tfidf, tf_mode=tf_mode, idf_mode=idf_mode, logbase=logbase)
