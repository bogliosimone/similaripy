"""Helpers shared by the test files: plain functions, `from _helpers import ...`."""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from similaripy import _core
from similaripy._s_plus import _sparse


def random_csr(n_rows=100, n_cols=50, density=0.05, seed=42):
    """A random float32 CSR array, values in [0, 1)."""
    rng = np.random.default_rng(seed)
    return sp.random_array((n_rows, n_cols), density=density, format="csr", dtype=np.float32, random_state=rng)


def raw_csr(rows, cols, vals, shape):
    """CSR of the (row, col, val) entries as given, grouped by row (stable): duplicates,
    column order and stored zeros kept, where scipy's (vals, (rows, cols)) form sums and sorts."""
    rows = np.asarray(rows)
    order = np.argsort(rows, kind="stable")
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=shape[0]))]).astype(rows.dtype)
    return sp.csr_array((np.asarray(vals)[order], np.asarray(cols)[order], indptr), shape=shape)


def canonical_csr(matrix, num_threads=0):
    """The core's canonical copy of a scipy matrix: its indptr, indices and data."""
    indptr, indices, data = _core.canonical(m=_sparse(matrix), num_threads=num_threads)
    return SimpleNamespace(indptr=indptr, indices=indices, data=data)


def same_answer(a, b):
    """Two (ids, scores) answers: the same ids and the same score bits."""
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1].view(np.int32), b[1].view(np.int32))


def same_answer_set(a, b):
    """`same_answer` up to order (sorted=False: the order can differ between calls)."""
    ia, ib = np.argsort(a[0], kind="stable"), np.argsort(b[0], kind="stable")
    return same_answer((a[0][ia], a[1][ia]), (b[0][ib], b[1][ib]))


def assert_same_csr(a, b):
    """Same indptr, indices and data values, entry for entry."""
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
