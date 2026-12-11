"""
s_plus on the Rust core: argument checks, one `_core.similarity` call
(canonical copies + the S-Plus pipeline), output wrap.
"""

import contextlib
import os
import sys
import time
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.sparse as sp

from . import _core  # ty: ignore[missing-module-member]  (compiled, no stub)

# A caller's sparse input before `_canonical_csr`: any scipy sparse array or
# matrix, checked at runtime (`sp.issparse`). `Any` for type checkers:
# scipy-stubs gives sparray/spmatrix no attributes (.shape, .nnz, ...); after
# the canonical copy the prep works on `Csr` arrays.
SparseInput = Any

# Accumulator block in float32 entries (~1 MB), defined in the Rust core.
DEFAULT_BLOCK_SIZE: int = _core.DEFAULT_BLOCK_SIZE

# Wall time (s) of the last call's kernel (scoring, top-K, per-row un-permute
# + sort, compaction) and output build (matrix wrap). Read by the benchmark
# harness (benchmarks/workloads.py), which takes prep as total - kernel -
# output, so prep includes the wrappers' normalization. Racy under concurrent
# calls: read it only after serial calls.
_last_timings = {"kernel": 0.0, "output": 0.0}

# Kernel column order: 'popularity' (default, see `_s_plus`) or 'original'
# (no renumbering: ties go to the lower original column). Private switch for
# benchmarks and tests, not an API; don't flip it under concurrent calls.
_COLUMN_ORDER = "popularity"

# Largest nnz with an int32 CSR indptr; past it indptr is int64 (and a scipy
# matrix's indices too: scipy keeps one index dtype). A module constant so
# tests can lower it.
_MAX_INT32_NNZ = np.iinfo(np.int32).max


def _indptr_dtype(nnz: int) -> type[np.signedinteger]:
    """int32 while `nnz` fits (as scipy), else int64."""
    return np.int32 if nnz <= _MAX_INT32_NNZ else np.int64


def _csr_output(data, indices, indptr, shape) -> sp.csr_array:
    """The core's canonical CSR (sorted, summed, no zeros) wrapped without a
    copy: indptr by `_indptr_dtype` (past 2^31 - 1 entries scipy makes the
    indices int64 too), flagged canonical (skips scipy's re-checks)."""
    indptr = indptr.astype(_indptr_dtype(len(data)), copy=False)
    out = sp.csr_array((data, indices, indptr), shape=shape)
    out.has_canonical_format = True
    return out


class Sparse(NamedTuple):
    """A caller's matrix as scipy stores it, for `_core.canonical` /
    `_core.similarity` (read by attribute): `major` = indptr (COO: rows),
    `minor` = indices (COO: cols), int32 or int64; float32 or float64 data.
    Never trusted: the core checks the arrays and makes its copy canonical."""

    format: str
    shape: tuple[int, int]
    major: np.ndarray
    minor: np.ndarray
    data: np.ndarray


class Csr(NamedTuple):
    """A canonical CSR matrix's arrays (float32 data, int32 indices, int64
    indptr: the core's offsets; outputs follow `_indptr_dtype`)."""

    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    n_cols: int

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.indptr) - 1, self.n_cols


class Params(NamedTuple):
    """The scoring weights (`s_plus` arguments of the same names), read by
    attribute by `_core.similarity`."""

    tversky_weight: float
    cosine_weight: float
    popularity_weight: float
    tversky_alpha: float
    tversky_beta: float
    stabilized_shrink: float
    bayesian_shrink: float
    threshold: float


def _check_args(
    matrix1: SparseInput,
    matrix2: SparseInput,
    popularity_row: str | np.ndarray,
    popularity_neighbor: str | np.ndarray,
    k: int,
    exclude_neighbors: list | np.ndarray | SparseInput | None,
    include_neighbors: list | np.ndarray | SparseInput | None,
    format: str,
    weights: dict,
    inputs: dict,
    num_threads: int,
    block_size: int | Literal["auto"] | None,
) -> None:
    """
    Check the `s_plus` arguments that don't need the values, before the copy
    (fail fast): types, shapes and scalars. The rules on the values (id
    ranges, popularity, finite data, signed input, tversky) are the core's.

    `weights`: name -> value of every scalar that must be finite and >= 0.
    `inputs`: name -> (norm, exponent) of each side's input step.

    Raises:
        TypeError: If matrix1 or matrix2 are not sparse matrices.
        ValueError: If any parameter has invalid value or incompatible dimensions.
    """
    # Check matrix types
    if not sp.issparse(matrix1):
        raise TypeError("matrix1 must be a sparse matrix")
    if not sp.issparse(matrix2):
        raise TypeError("matrix2 must be a sparse matrix")

    # Check matrix dimensions
    if matrix1.shape[1] != matrix2.shape[0]:
        raise ValueError(
            f"Incompatible matrix shapes: matrix1.shape[1]={matrix1.shape[1]} "
            f"must equal matrix2.shape[0]={matrix2.shape[0]}"
        )

    if not _is_int(k) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    _check_popularity("popularity_row", popularity_row, matrix1.shape[0])
    _check_popularity("popularity_neighbor", popularity_neighbor, matrix2.shape[1])

    # Column selectors: a list/array is one set of column ids for every row, a
    # sparse matrix one row of columns per output row (the core checks the
    # shape too; here first, with Python's message).
    expected_shape = (matrix1.shape[0], matrix2.shape[1])
    for name, cols in (("exclude_neighbors", exclude_neighbors), ("include_neighbors", include_neighbors)):
        if cols is None:
            continue
        if isinstance(cols, (list, np.ndarray)):
            _ids(name, cols)
        elif not sp.issparse(cols):
            raise TypeError(f"{name} must be a sparse matrix, list, numpy array, or None")
        elif cols.nnz != 0 and cols.shape != expected_shape:
            raise ValueError(f"{name} shape {cols.shape} does not match expected shape {expected_shape}")
    # An empty include_neighbors would score nothing: None is "all columns". An empty
    # exclude_neighbors excludes nothing, the same as None.
    if (
        include_neighbors is not None
        and (np.size(include_neighbors) if isinstance(include_neighbors, (list, np.ndarray)) else include_neighbors.nnz)
        == 0
    ):
        raise ValueError("include_neighbors is empty: pass None to score all columns")

    # Check format
    if format not in ("coo", "csr"):
        raise ValueError(f"format must be 'coo' or 'csr', got '{format}'")

    # Every weight >= 0: the norms (sums of x^2), popularities (sums of |x|) and
    # cosine and popularity terms are then >= 0 on any finite input, and tversky's
    # denominator is kept > 0 by its rule in the core (with the rules for
    # signed input). Negative weights would flip signs or make NaN (a negative
    # base to a fractional power); an input exponent <= 0 would flatten (every
    # value 1) or invert the ranking.
    for name, value in weights.items():
        _check_scalar(name, value)
    for side, (norm, exponent) in inputs.items():
        if not (isinstance(norm, str) and norm in ("none", "l1")):
            raise ValueError(f"input_{side}_norm must be 'none' or 'l1', got {norm!r}")
        _check_scalar(f"input_{side}_exponent", exponent, strict=True)

    if not (
        block_size is None
        or (isinstance(block_size, str) and block_size == "auto")
        or (_is_int(block_size) and block_size > 0)
    ):
        raise ValueError(f"block_size must be 'auto', None (no blocking) or an integer > 0, got {block_size!r}")
    if not (_is_int(num_threads) and num_threads >= 0):
        raise ValueError(f"num_threads must be an integer >= 0, got {num_threads!r}")


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _check_scalar(name: str, value, strict: bool = False) -> None:
    """Finite and >= 0 (> 0 if `strict`)."""
    if not (np.isfinite(value) and (value > 0 if strict else value >= 0)):
        raise ValueError(f"{name} must be finite and {'>' if strict else '>='} 0, got {value}")


def _shrink_values(shrink: float, shrink_type: str, cosine: bool, denominator: bool) -> tuple[float, float, float]:
    """
    (stabilized, bayesian, additive) shrink. A shrink that would do nothing is
    0 (D135: a hyperparameter search samples knobs independently, so no error):
    additive is added to the cosine norms only, and stabilized without a
    denominator term would divide every score by the same constant.
    """
    if shrink_type not in ("stabilized", "bayesian", "additive"):
        raise ValueError("shrink_type must be one of 'stabilized', 'bayesian', or 'additive'")
    _check_scalar("shrink", shrink)
    if (shrink_type == "additive" and not cosine) or (shrink_type == "stabilized" and not denominator):
        shrink = 0.0
    stabilized, bayesian, additive = (
        shrink if shrink_type == t else 0.0 for t in ("stabilized", "bayesian", "additive")
    )
    return stabilized, bayesian, additive


def _ids(name: str, ids) -> np.ndarray:
    """`ids` as a flat int64 array (the core checks the range)."""
    ids = np.asarray(ids)
    if ids.size != 0 and not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(f"{name} must hold integer ids, got dtype {ids.dtype}")
    return np.ascontiguousarray(ids.ravel(), dtype=np.int64)


def _check_popularity(name: str, weights, n: int) -> None:
    """'none', 'sum' or n weights (the core checks the values: finite, >= 0,
    > 0 where used)."""
    if isinstance(weights, str):
        if weights not in ("none", "sum"):
            raise ValueError(f'{name} must be "none", "sum" or an array of length {n}, got {weights!r}')
        return
    w = np.asarray(weights)
    if w.shape != (n,):
        raise ValueError(f'{name} must be "none", "sum" or an array of length {n}, got shape {w.shape}')


def _sparse(matrix: SparseInput) -> Sparse:
    """
    `matrix`'s arrays as the core's one door in (`prep::canonical`) reads them:
    CSR / CSC / COO as they are, other formats via `tocsr()`, other value
    types (int, bool, float16, ...) one `astype(float32)`.
    """
    if matrix.format not in ("csr", "csc", "coo"):
        matrix = matrix.tocsr()
    if matrix.format == "coo":
        major, minor, data = matrix.row, matrix.col, matrix.data
    else:
        nnz = matrix.indptr[-1]  # scipy allows longer arrays past the last row
        major, minor, data = matrix.indptr, matrix.indices[:nnz], matrix.data[:nnz]
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float32)
    if major.dtype != minor.dtype or major.dtype not in (np.int32, np.int64):  # scipy never does this
        major, minor = major.astype(np.int64), minor.astype(np.int64)
    return Sparse(
        matrix.format,
        matrix.shape,
        np.ascontiguousarray(major),  # COO coords may be strided views
        np.ascontiguousarray(minor),
        np.ascontiguousarray(data),
    )


def _canonical_csr(matrix: SparseInput, num_threads: int) -> Csr:
    """
    The call's own canonical copy of `matrix`: CSR arrays, float32 values, int32
    indices, rows sorted, duplicates summed, no explicit zeros.
    Arrays, not a scipy matrix: the indptr is int64 (as the core reads it), and
    scipy would copy the indices to int64 too.
    Always a copy: the caller's matrix never changes, and every later step may
    change the arrays in place. Used by the normalizations and serving; the
    similarities copy inside `_core.similarity`.

    Explicit zeros are wrong in binary mode (they would become 1.0), and
    unsummed duplicates give wrong norms and binary counts. The Rust core
    (`_core.canonical`) reads CSR / CSC / COO arrays as they are and copies them
    once: values cast before duplicates are summed (zeros are dropped after the
    cast, so a float64 value below float32's range goes too), CSC and COO through one counting sort by row (no scipy `tocsr`
    temp). The copy is checked (rows sorted, no duplicates, no zeros) and made
    canonical only when it is not: scipy's `has_canonical_format` is never trusted.
    """
    indptr, indices, data = _core.canonical(m=_sparse(matrix), num_threads=num_threads)
    return Csr(data, indices, indptr, matrix.shape[1])


def _selector(name: str, cols) -> np.ndarray | Sparse | None:
    """A column selector for the core: int64 ids, a matrix's arrays, or None
    (no selector, or an empty matrix: an empty filter excludes nothing)."""
    if cols is None or (sp.issparse(cols) and cols.nnz == 0):
        return None
    return _sparse(cols) if sp.issparse(cols) else _ids(name, cols)


# ---- Entry point ----


def s_plus(
    matrix1: SparseInput,
    matrix2: SparseInput | None = None,
    popularity_row: str | np.ndarray = "none",
    popularity_neighbor: str | np.ndarray = "none",
    popularity_row_exponent: float = 0,
    popularity_neighbor_exponent: float = 0,
    input_row_norm: str = "none",
    input_neighbor_norm: str = "none",
    input_row_exponent: float = 1,
    input_neighbor_exponent: float = 1,
    tversky_weight: float = 0,
    cosine_weight: float = 0,
    popularity_weight: float = 0,
    tversky_alpha: float = 1,
    tversky_beta: float = 1,
    cosine_row_exponent: float = 0.5,
    cosine_neighbor_exponent: float = 0.5,
    k: int = 100,
    shrink: float = 0,
    shrink_type: str = "stabilized",
    threshold: float = 0,
    binary: bool = False,
    rows: list | np.ndarray | None = None,
    exclude_neighbors: list | np.ndarray | SparseInput | None = None,
    include_neighbors: list | np.ndarray | SparseInput | None = None,
    show_progress: bool = False,
    format: str = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> sp.csr_array | sp.coo_array:
    """
    Compute top-K similarity between rows of two sparse matrices using the S_Plus algorithm.

    The S_Plus algorithm combines multiple similarity metrics (Tversky, Cosine, Popularity)
    with configurable weights and supports various normalization strategies.

    Args:
        matrix1: First sparse matrix (typically item-user interactions); values finite
            in float32, negative values allowed (signed input: negative and 0.0
            scores are never results; docs/guide.md, "Signed Input").
        matrix2: Optional second matrix. If None, uses matrix1.T (self-similarity).
        popularity_row: Popularity for matrix1: 'none', 'sum', or custom array.
        popularity_neighbor: Popularity for matrix2: 'none', 'sum', or custom array.
        popularity_row_exponent: Power for popularity on matrix1.
        popularity_neighbor_exponent: Power for popularity on matrix2.
        input_row_norm: 'l1' scales each row of matrix1 to sum 1 in |x| (after
            `binary`, before the exponent); 'none' keeps the values.
        input_neighbor_norm: The same on each row of matrix2 (p3alpha / rp3beta's
            step back).
        input_row_exponent: Every value of matrix1 becomes sign(x) |x|^e (> 0; 1 =
            unchanged), after the norm. 'sum' popularity uses the values before both.
        input_neighbor_exponent: The same on matrix2.
        tversky_weight: Weight for Tversky similarity term.
        cosine_weight: Weight for Cosine similarity term.
        popularity_weight: Weight for Popularity term.
        tversky_alpha: Tversky parameter for matrix1.
        tversky_beta: Tversky parameter for matrix2.
        cosine_row_exponent: Cosine power exponent for matrix1.
        cosine_neighbor_exponent: Cosine power exponent for matrix2.
        k: Number of top similar items to keep per row.
        shrink: Shrinkage value; ignored where it would do nothing (`_shrink_values`).
        shrink_type: 'stabilized', 'bayesian' (not on signed input) or 'additive'.
        threshold: Minimum similarity threshold.
        binary: If True, treat all non-zero values as 1.0 (set theory).
        rows: Specific rows to compute (duplicates ignored). If None, compute all rows.
        exclude_neighbors: Columns to exclude from results (e.g., already seen items).
        include_neighbors: Columns to include in results (only compute these); None = all,
            an empty one raises ValueError.
        show_progress: Show progress bar during computation.
        format: Output matrix format: 'csr' or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation. Controls the trade-off
            between cache efficiency and multi-pass overhead.
            'auto' = the library's choice, from the output width, the L2 cache and the
            threads; may change in future versions (results are the same at any size).
            None = disabled (no blocking).
            int > 0 = explicit size in number of float32 entries.

    Returns:
        A sparse matrix of shape (n_rows, n_cols) in the specified format,
        containing the top-k similarity scores: at most k entries per row, rows
        sorted by column, canonical (`has_canonical_format`).

    Raises:
        ValueError: invalid shapes or parameters (see `_check_args`),
            a block_size other than 'auto', None or an int > 0, input values
            not finite in float32, a bayesian shrink on signed input
            (values < 0, not binary), or tversky_weight != 0 with tversky_alpha, tversky_beta whose tversky
            term can be <= 0 on weighted input, values out of float32 range
            for a score computed from pre-scaled inputs (the core's
            `similarity` rules), ids out of range.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink,
        shrink_type,
        cosine=cosine_weight != 0,
        denominator=tversky_weight != 0 or cosine_weight != 0 or popularity_weight != 0,
    )
    if matrix2 is None:
        matrix2 = matrix1.T

    _check_args(
        matrix1=matrix1,
        matrix2=matrix2,
        popularity_row=popularity_row,
        popularity_neighbor=popularity_neighbor,
        k=k,
        exclude_neighbors=exclude_neighbors,
        include_neighbors=include_neighbors,
        format=format,
        weights={
            "tversky_weight": tversky_weight,
            "cosine_weight": cosine_weight,
            "popularity_weight": popularity_weight,
            "tversky_alpha (tversky alpha)": tversky_alpha,
            "tversky_beta (tversky beta)": tversky_beta,
            "cosine_row_exponent": cosine_row_exponent,
            "cosine_neighbor_exponent": cosine_neighbor_exponent,
            "popularity_row_exponent": popularity_row_exponent,
            "popularity_neighbor_exponent (rp3beta beta)": popularity_neighbor_exponent,
            "threshold": threshold,
        },
        inputs={
            "row": (input_row_norm, input_row_exponent),
            "neighbor": (input_neighbor_norm, input_neighbor_exponent),
        },
        num_threads=num_threads,
        block_size=block_size,
    )

    if rows is not None:  # any order, duplicates ignored (the core sorts)
        rows = _ids("rows", rows)

    bar = _core.ProgressBar(_live_bar(), _columns()) if show_progress else None
    with bar or contextlib.nullcontext():  # closes on "Done" or "Failed"
        indptr, cols, vals, kernel_seconds = _core.similarity(
            m1=_sparse(matrix1),
            m2=_sparse(matrix2),
            k=k,
            params=Params(
                tversky_weight,
                cosine_weight,
                popularity_weight,
                tversky_alpha,
                tversky_beta,
                stabilized_shrink,
                bayesian_shrink,
                threshold,
            ),
            cosine_row_exponent=cosine_row_exponent,
            cosine_neighbor_exponent=cosine_neighbor_exponent,
            popularity_row_exponent=popularity_row_exponent,
            popularity_neighbor_exponent=popularity_neighbor_exponent,
            additive_shrink=additive_shrink,
            popularity_row=_pop(popularity_row),
            popularity_neighbor=_pop(popularity_neighbor),
            binary=binary,
            input_row=(input_row_norm == "l1", input_row_exponent),
            input_neighbor=(input_neighbor_norm == "l1", input_neighbor_exponent),
            rows=rows,
            exclude_neighbors=_selector("exclude_neighbors", exclude_neighbors),
            include_neighbors=_selector("include_neighbors", include_neighbors),
            block_size=block_size,
            column_order=_COLUMN_ORDER,
            num_threads=num_threads,
            progress=bar,
        )
        if bar is not None:
            bar.phase(f"Building {format} matrix", "build")
        output_start = time.perf_counter()
        out = _build_output(indptr, cols, vals, (matrix1.shape[0], matrix2.shape[1]), format)
        _last_timings.update(kernel=kernel_seconds, output=time.perf_counter() - output_start)
    return out


def _live_bar() -> bool:
    """Redraw one line on a terminal or in Jupyter; log lines elsewhere (files, CI)."""
    try:
        tty = sys.stderr.isatty()
    except (AttributeError, ValueError):  # no stderr, or closed
        tty = False
    return tty or "ipykernel" in sys.modules


def _columns() -> int | None:
    """stderr's terminal width; None for Jupyter, files and pipes."""
    try:  # isatty first: ipykernel's stream can give the launching terminal's fd
        return os.get_terminal_size(sys.stderr.fileno()).columns if sys.stderr.isatty() else None
    except (AttributeError, ValueError, OSError):
        return None


def _pop(weights):
    """'none' / 'sum' as they are, custom weights as float32."""
    return weights if isinstance(weights, str) else np.ascontiguousarray(weights, dtype=np.float32)


def _build_output(indptr, cols, vals, shape, format):
    """
    The core's CSR (int64 indptr, exact rows sorted by column, canonical: no
    duplicates, no zeros) wrapped without a copy: indptr narrowed to int32
    while it fits; COO rows from the indptr.
    """
    if format != "coo":
        return _csr_output(vals, cols, indptr, shape)
    rows = np.repeat(np.arange(shape[0], dtype=np.int32), np.diff(indptr))
    out = sp.coo_array((vals, (rows, cols)), shape=shape)
    out.has_canonical_format = True
    return out
