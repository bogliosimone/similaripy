"""Similarity functions: top-K item-item (or user-user) similarity matrices
from sparse inputs. Also at the top level (`sim.cosine`, as in 0.x)."""

import functools
from collections.abc import Callable
from typing import Literal, ParamSpec, TypeVar

import numpy as np
from scipy.sparse import coo_array, csr_array, sparray, spmatrix

from ._s_plus import _check_scalar
from ._s_plus import s_plus as _s_plus

__all__ = [
    "asymmetric_cosine",
    "cosine",
    "dice",
    "dot_product",
    "jaccard",
    "p3alpha",
    "rp3beta",
    "s_plus",
    "tversky",
]

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _renamed(old_to_new: dict[str, str]) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """A 0.x keyword renamed in 1.0 raises TypeError naming the new one (no alias:
    the break is loud, never silent). `functools.wraps` keeps the signature."""

    def wrap(f: Callable[_P, _R]) -> Callable[_P, _R]:
        name = getattr(f, "__name__")  # noqa: B009 (a Callable has no __name__ for ty)

        @functools.wraps(f)
        def checked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            for old in filter(old_to_new.__contains__, kwargs):  # the first one passed
                raise TypeError(
                    f"{name}() got the 0.x keyword {old!r}: renamed {old_to_new[old]!r} in 1.0 "
                    "(see the migration guide)"
                )
            return f(*args, **kwargs)

        return checked

    return wrap


# The shared keywords of the 9 similarities (N2 PR 2).
_RENAMED = {
    "target_rows": "rows",
    "target_cols": "include_neighbors",
    "filter_cols": "exclude_neighbors",
    "verbose": "show_progress",
    "format_output": "format",
}

_S_PLUS_RENAMED = _RENAMED | {
    "l1": "tversky_weight",
    "l2": "cosine_weight",
    "l3": "popularity_weight",
    "t1": "tversky_alpha",
    "t2": "tversky_beta",
    "c1": "cosine_row_exponent",
    "c2": "cosine_neighbor_exponent",
    "pop1": "popularity_row",
    "pop2": "popularity_neighbor",
    "beta1": "popularity_row_exponent",
    "beta2": "popularity_neighbor_exponent",
}


@_renamed(_RENAMED)
def dot_product(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k dot products between the rows of matrix1 and the columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "dot_product", cosine=False, denominator=False
    )
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


@_renamed(_RENAMED)
def cosine(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k cosine similarities between the rows of matrix1 and the columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "cosine", cosine=True, denominator=True
    )
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        cosine_weight=1,
        cosine_row_exponent=0.5,
        cosine_neighbor_exponent=0.5,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


@_renamed(_RENAMED)
def asymmetric_cosine(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    alpha: float = 0.5,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k asymmetric cosine similarities between the rows of matrix1 and the columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        alpha: Controls asymmetry in cosine weighting, in [0, 1]:
            `alpha=1` weighs only matrix1; `alpha=0.5` is symmetric.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "asymmetric_cosine", cosine=True, denominator=True
    )
    if not 0 <= alpha <= 1:  # cosine_neighbor_exponent = 1 - alpha must stay >= 0; also rejects NaN
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        cosine_weight=1,
        cosine_row_exponent=alpha,
        cosine_neighbor_exponent=1 - alpha,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


@_renamed(_RENAMED)
def tversky(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k Tversky similarities between the rows of matrix1 and the columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        alpha: Tversky weight for elements unique to matrix1 (>= 0).
        beta: Tversky weight for elements unique to matrix2 (>= 0). `alpha + beta = 1` is
            always safe; on weighted or signed input other values may raise ValueError
            (the pair rule in the Similarities guide).
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "tversky", cosine=False, denominator=True
    )
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        tversky_weight=1,
        tversky_alpha=alpha,
        tversky_beta=beta,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


@_renamed(_RENAMED)
def jaccard(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k Jaccard similarities (intersection over union) between the rows of matrix1 and the
    columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "jaccard", cosine=False, denominator=True
    )
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        tversky_weight=1,
        tversky_alpha=1,
        tversky_beta=1,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


@_renamed(_RENAMED)
def dice(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k Dice similarities between the rows of matrix1 and the columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "dice", cosine=False, denominator=True
    )
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        tversky_weight=1,
        tversky_alpha=0.5,
        tversky_beta=0.5,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


@_renamed(_RENAMED)
def p3alpha(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    alpha: float = 1.0,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k P3alpha similarities: a normalized 3-step random walk from the rows of matrix1 to the
    columns of matrix2.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input,
            an extension: rows are l1-normalized by the sum of |x|, so likes and dislikes
            share the walk's budget, and the power keeps the sign, sign(p) |p|^alpha; only
            positive scores are kept; shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        alpha: Exponent for transition probabilities to control popularity effect (> 0).
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    _check_scalar("alpha", alpha, strict=True)  # 0 makes every probability 1, < 0 inverts them
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "p3alpha", cosine=False, denominator=False
    )
    return _s_plus(
        matrix1=matrix1,
        matrix2=matrix2,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
        binary=binary,
        input_row_norm="l1",
        input_neighbor_norm="l1",
        input_row_exponent=alpha,
        input_neighbor_exponent=alpha,
    )


@_renamed(_RENAMED)
def rp3beta(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    alpha: float = 0.75,
    beta: float = 0.3,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k RP3beta similarities: P3alpha with a popularity penalization.

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input,
            an extension as in `p3alpha`; popularity is the column sum of |x|).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        alpha: Exponent for transition probabilities (> 0).
        beta: Exponent to penalize popularity based on matrix2's column sums of |x| (>= 0).
            The defaults (alpha 0.75, beta 0.3) are a starting point that held up on
            movies, music and fashion data; the best beta depends on the data
            (higher alpha wants lower beta): tune both.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `verbose`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    _check_scalar("alpha", alpha, strict=True)  # 0 makes every probability 1, < 0 inverts them
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink, shrink_type, "rp3beta", cosine=False, denominator=True
    )
    return _s_plus(
        matrix1=matrix1,
        matrix2=matrix2,
        popularity_weight=1,
        popularity_row="sum",
        popularity_neighbor="sum",
        popularity_row_exponent=0,
        popularity_neighbor_exponent=beta,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
        binary=binary,
        input_row_norm="l1",
        input_neighbor_norm="l1",
        input_row_exponent=alpha,
        input_neighbor_exponent=alpha,
    )


@_renamed(_S_PLUS_RENAMED)
def s_plus(
    matrix1: sparray | spmatrix,
    matrix2: sparray | spmatrix | None = None,
    *,
    tversky_weight: float = 0.5,
    cosine_weight: float = 0.5,
    popularity_weight: float = 0.0,
    tversky_alpha: float = 1.0,
    tversky_beta: float = 1.0,
    cosine_row_exponent: float = 0.5,
    cosine_neighbor_exponent: float = 0.5,
    popularity_row: Literal["none", "sum"] | np.ndarray = "sum",
    popularity_neighbor: Literal["none", "sum"] | np.ndarray = "sum",
    popularity_row_exponent: float = 1.0,
    popularity_neighbor_exponent: float = 0.3,
    input_row_norm: Literal["none", "l1"] = "none",
    input_neighbor_norm: Literal["none", "l1"] = "none",
    input_row_exponent: float = 1.0,
    input_neighbor_exponent: float = 1.0,
    k: int = 100,
    shrink: float = 0.0,
    shrink_type: Literal["stabilized", "bayesian", "additive"] = "stabilized",
    threshold: float = 0.0,
    binary: bool = False,
    rows: list[int] | np.ndarray | None = None,
    include_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    exclude_neighbors: list[int] | np.ndarray | sparray | spmatrix | None = None,
    show_progress: bool = False,
    format: Literal["csr", "coo"] = "csr",
    num_threads: int = 0,
    block_size: int | Literal["auto"] | None = "auto",
) -> csr_array | coo_array:
    """
    Top-k S-Plus similarities: Tversky and cosine normalizations with an RP3beta-style popularity
    penalization, each with its own weight. A row is a row of matrix1, a neighbor a
    column of matrix2 (a row of matrix1 when matrix2 is None). Every other similarity
    here is an s_plus setting (the preset table in the Similarities guide).

    Args:
        matrix1: (n_rows, d) sparse matrix, e.g. `URM.T` for item-item: values finite,
            negative ones allowed (signed input: only positive scores are kept;
            shrink_type='bayesian' raises).
        matrix2: (d, n_cols) sparse matrix; None = matrix1.T.
        tversky_weight: Strength (>= 0) of the Tversky term in the denominator.
        cosine_weight: Strength (>= 0) of the cosine term in the denominator.
        popularity_weight: Strength (>= 0) of the popularity term in the denominator.
        tversky_alpha: Tversky weight of the row side (a row of matrix1). With
            `tversky_weight != 0` the Tversky term must stay > 0: `tversky_alpha +
            tversky_beta = 1` is always safe; other values may raise ValueError (the
            Tversky pair rule in the Similarities guide).
        tversky_beta: Tversky weight of the neighbor side (a column of matrix2).
        cosine_row_exponent: Exponent (>= 0) of the row's sum of squares in the cosine term.
        cosine_neighbor_exponent: Exponent (>= 0) of the neighbor's sum of squares in the
            cosine term.
        popularity_row: Where the rows' popularity comes from: 'sum' (the sum of |x| over
            the row), 'none' (1 for every row), or a custom array of length n_rows
            (finite, >= 0; > 0 on rows with entries). 'sum' counts the values passed in
            (after `binary`), before the input norm and exponent: a popular item stays
            popular when the rows are l1-normalized.
        popularity_neighbor: Where the neighbors' popularity comes from: 'sum' (the sum
            of |x| over the column of matrix2, before the input step, as for the row),
            'none', or a custom array of length n_cols (finite, >= 0; > 0 on columns
            with entries).
        popularity_row_exponent: Exponent (>= 0) of the row's popularity; ignored when
            the popularity is 'none'.
        popularity_neighbor_exponent: Exponent (>= 0) of the neighbor's popularity;
            ignored when the popularity is 'none'. With 'sum' on binary input this is
            rp3beta's `beta` (the neighbor's degree).
        input_row_norm: 'l1' scales each row of matrix1 to sum 1 in |x| (transition
            probabilities, as p3alpha's first step); 'none' keeps the values. Applied
            before `input_row_exponent`.
        input_neighbor_norm: 'l1' scales each row of matrix2 to sum 1 in |x|: each
            feature's values over the neighbors (item-item on `URM.T`: each user's
            history), the random walk's step back. Not the neighbor's own vector (a
            column of matrix2). Applied before `input_neighbor_exponent`.
        input_row_exponent: Every value of matrix1 becomes sign(x) |x|^e (> 0; 1 = unchanged),
            after `input_row_norm`. p3alpha's `alpha`, with the norm 'l1'.
        input_neighbor_exponent: The same on matrix2, after `input_neighbor_norm`.
        k: Neighbors per row: the top-k scores kept in each output row.
        shrink: Shrinkage value (>= 0) that prevents instability when normalizations are small.
            A shrink_type that would do nothing for this similarity raises ValueError.
        shrink_type: Type of shrinkage: 'stabilized', 'bayesian', 'additive'.
        threshold: Minimum similarity value to retain (>= 0).
        binary: Binarize both inputs before the computation.
        rows: Row numbers of matrix1 to compute (positions, duplicates ignored); the
            output keeps its shape (n_rows, n_cols) and the other rows are empty.
            None = every row.
        include_neighbors: The only columns of the output that may be neighbors
            (positions in [0, n_cols), not ids), applied before top-k: a list or array
            (the same columns for every row) or a sparse matrix of the output's shape
            (a per-row mask: its non-zero entries). None = every column; an empty one
            raises ValueError. With exclude_neighbors too: the columns in
            include_neighbors and not in exclude_neighbors.
        exclude_neighbors: Columns of the output that are never neighbors (positions,
            not ids), applied before top-k, so each row still gets up to k neighbors
            from the rest: a list or array (every row) or a sparse matrix of the
            output's shape (per row; e.g. the URM to drop seen items). The diagonal
            (a row's own column, with matrix2=None) is a neighbor like any other:
            exclude it here to drop it.
        show_progress: Show a progress bar on sys.stderr.
        format: Output format, either 'csr' (default) or 'coo'.
        num_threads: Number of threads (0 = all cores on the shared rayon pool, or
            `RAYON_NUM_THREADS`; concurrent calls queue on it).
        block_size: Block size for column-blocked accumulation: 'auto' (the library's choice,
            from the output width, the L2 cache and the threads; may change in future versions),
            None = disabled, int > 0 = explicit size in float32 entries.

    Returns:
        Top-k similarities, shape (n_rows, n_cols), in `format` (CSR or COO).

    Raises:
        TypeError: on a non-sparse input, `rows` / `include_neighbors` /
            `exclude_neighbors` of a wrong type, or a 0.x keyword renamed in 1.0
            (`target_rows`, `l1`, `pop1`, ...: the error names the new one).
        ValueError: on inputs of mismatched shapes, non-finite values, an
            invalid parameter value, an empty `include_neighbors`, or a
            `shrink_type` that does nothing for this similarity.
    """
    stabilized_shrink, bayesian_shrink, additive_shrink = _shrink_values(
        shrink,
        shrink_type,
        "s_plus",
        cosine=cosine_weight != 0,
        denominator=tversky_weight != 0 or cosine_weight != 0 or popularity_weight != 0,
    )
    return _s_plus(
        matrix1,
        matrix2=matrix2,
        tversky_weight=tversky_weight,
        cosine_weight=cosine_weight,
        popularity_weight=popularity_weight,
        tversky_alpha=tversky_alpha,
        tversky_beta=tversky_beta,
        cosine_row_exponent=cosine_row_exponent,
        cosine_neighbor_exponent=cosine_neighbor_exponent,
        popularity_row=popularity_row,
        popularity_neighbor=popularity_neighbor,
        popularity_row_exponent=popularity_row_exponent,
        popularity_neighbor_exponent=popularity_neighbor_exponent,
        input_row_norm=input_row_norm,
        input_neighbor_norm=input_neighbor_norm,
        input_row_exponent=input_row_exponent,
        input_neighbor_exponent=input_neighbor_exponent,
        k=k,
        stabilized_shrink=stabilized_shrink,
        bayesian_shrink=bayesian_shrink,
        additive_shrink=additive_shrink,
        threshold=threshold,
        binary=binary,
        rows=rows,
        include_neighbors=include_neighbors,
        exclude_neighbors=exclude_neighbors,
        show_progress=show_progress,
        format=format,
        num_threads=num_threads,
        block_size=block_size,
    )


def _shrink_values(
    shrink: float, shrink_type: str, name: str, cosine: bool, denominator: bool
) -> tuple[float, float, float]:
    """
    (stabilized, bayesian, additive) shrink for a similarity. Rejects a shrink
    that would do nothing: additive is added to the cosine norms only, and
    stabilized without a normalization term divides every score by the same
    constant (ranking unchanged).
    """
    if shrink_type not in ("stabilized", "bayesian", "additive"):
        raise ValueError("shrink_type must be one of 'stabilized', 'bayesian', or 'additive'")
    _check_scalar("shrink", shrink)
    if shrink != 0 and shrink_type == "additive" and not cosine:
        raise ValueError(f"{name}: additive shrink only applies to a cosine term; use 'stabilized' or 'bayesian'")
    if shrink != 0 and shrink_type == "stabilized" and not denominator:
        raise ValueError(
            f"{name}: stabilized shrink without a normalization only rescales the scores (same ranking); use 'bayesian'"
        )
    stabilized, bayesian, additive = (
        shrink if shrink_type == t else 0.0 for t in ("stabilized", "bayesian", "additive")
    )
    return stabilized, bayesian, additive
