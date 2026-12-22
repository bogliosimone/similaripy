"""s_plus prep: input canonicalization, layout, selectors, output build, and the
regressions they fixed."""

import re

import numpy as np
import pytest
import scipy.sparse as sp
from _helpers import assert_same_csr, canonical_csr, raw_csr

import similaripy as sim


def _m(rows=60, cols=40, seed=0):
    return sp.random_array((rows, cols), density=0.2, format="csr", dtype=np.float32, rng=seed)


def _same(a, b):
    np.testing.assert_allclose(a.toarray(), b.toarray(), rtol=1e-6)


@pytest.mark.parametrize("selector", ["exclude_neighbors", "include_neighbors"])
def test_int64_indices_with_array_selector(selector):
    m = _m()
    m64 = m.copy()
    m64.indices, m64.indptr = m64.indices.astype(np.int64), m64.indptr.astype(np.int64)
    kw = {selector: [1, 2, 7], "k": 10, "show_progress": False}
    _same(sim.cosine(m64, **kw), sim.cosine(m, **kw))


def test_unsorted_m2_blocked_identity_permutation():
    # Column j is in the first 40 - j rows: popularity already descending, so
    # the popularity permutation is the identity: m2 must still be sorted
    # for blocking (regression: the sort used to be skipped).
    cnt = np.arange(40, 0, -1)
    rows = np.concatenate([np.arange(c) for c in cnt])
    cols = np.concatenate([np.full(c, j) for j, c in enumerate(cnt)])
    m2 = sp.csr_array((np.ones(len(rows), np.float32), (rows, cols)), shape=(50, 40))
    m2u = m2.copy()
    for r in range(m2u.shape[0]):
        s, e = m2u.indptr[r], m2u.indptr[r + 1]
        m2u.indices[s:e] = m2u.indices[s:e][::-1].copy()
    m2u.has_sorted_indices = False
    m1 = _m(30, 50, seed=1)
    ref = sim.dot_product(m1, m2, k=40, block_size=None, show_progress=False)
    out = sim.dot_product(m1, m2u, k=40, block_size=8, show_progress=False)
    _same(out, ref)


def test_inputs_not_mutated():
    m = _m()
    m.data[::7] = 0  # explicit zeros
    f = sp.csr_array(
        (np.array([1, 0, 1], np.float32), np.array([5, 3, 1]), np.array([0, 3] + [3] * 59)), shape=(60, 60)
    )
    m_before, f_before = (m.data.copy(), m.indices.copy()), (f.data.copy(), f.indices.copy())
    sim.cosine(m, k=5, binary=True, exclude_neighbors=f, include_neighbors=f.copy(), block_size=8, show_progress=False)
    for arr, before in zip((m.data, m.indices, f.data, f.indices), (*m_before, *f_before)):
        np.testing.assert_array_equal(arr, before)


def _input_formats():
    """One square matrix in each input form the core's canonical copy handles."""
    m = _m(40, 40, seed=6)
    zeros = m.copy()
    zeros.data[::5] = 0
    wide = m.astype(np.float64)
    wide.indices, wide.indptr = wide.indices.astype(np.int64), wide.indptr.astype(np.int64)
    unsorted = m.tocoo()
    order = np.random.default_rng(0).permutation(unsorted.nnz)
    unsorted = sp.coo_array((unsorted.data[order], (unsorted.row[order], unsorted.col[order])), shape=m.shape)
    return {
        "csr": m,
        "csr_zeros": zeros,
        "csr_f64_int64": wide,
        "csc": m.tocsc(),
        "coo_canonical": m.tocoo(),
        "coo_unsorted": unsorted,
    }


def _arrays(m):
    return [m.data, m.row, m.col] if m.format == "coo" else [m.data, m.indices, m.indptr]


@pytest.mark.parametrize("fmt", list(_input_formats()))
@pytest.mark.parametrize("name", ["dot_product", "cosine", "rp3beta"])
def test_inputs_not_mutated_any_format(name, fmt):
    # prep copies each input once, then works in place: the
    # caller's arrays never change, also as matrix2 (sorted in place) and when
    # the same object is both inputs
    m = _input_formats()[fmt]
    before = [a.copy() for a in _arrays(m)]
    f = getattr(sim, name)
    ref = f(m, m.T.tocsr(), k=5, show_progress=False)
    for kw in ({}, {"block_size": 8}):
        f(m, k=5, show_progress=False, **kw)
        out = f(m, m, k=5, show_progress=False, **kw)  # matrix2 = the caller's own (square) matrix
        _same(out, f(m, m.copy(), k=5, show_progress=False, **kw))
    _same(f(m, k=5, show_progress=False), ref)
    for a, b in zip(_arrays(m), before):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()


def test_binary_ignores_explicit_zeros():
    m = _m()
    clean = m.copy()
    m.data[::7] = 0
    clean.data[::7] = 0
    clean.eliminate_zeros()
    kw = {"k": 10, "binary": True, "show_progress": False}
    _same(sim.jaccard(m, **kw), sim.jaccard(clean, **kw))


@pytest.mark.parametrize("format", ["csr", "coo"])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_output_dtypes(format, index_dtype):
    m = _m()
    m.indices, m.indptr = m.indices.astype(index_dtype), m.indptr.astype(index_dtype)
    out = sim.cosine(m, k=10, show_progress=False, format=format, exclude_neighbors=[1, 2])
    assert out.format == format and out.data.dtype == np.float32
    idx = (out.indices,) if format == "csr" else out.coords
    assert all(i.dtype == np.int32 for i in idx)


def test_trailing_empty_rows():
    m = _m().tolil()
    m[-3:, :] = 0
    m = m.tocsr()
    m.eliminate_zeros()
    out = sim.cosine(m, k=5, show_progress=False)
    assert out.shape == (60, 60) and out.tocsr()[-3:].nnz == 0


def _csr_bytes(m):
    m = m.tocsr()
    return [(a.dtype, a.tobytes()) for a in (m.data, m.indices, m.indptr)]


@pytest.mark.parametrize("order", ["auto", "popularity", "original"])
@pytest.mark.parametrize("block_size", [None, 8, 64])
def test_tie_rule_independent_of_blocking(order, block_size):
    # Binary dot scores are small integers, so ties at the k-th place are
    # everywhere; the kept columns must not depend on block size or push order.
    # Ties go to the more popular column (m2 column count), then the lower id;
    # with the 'original' column order, to the lower id.
    m = _m(60, 300)
    k = 10
    b = sim.normalization.binarize(m)
    xy = (b.T @ b).toarray()
    pop = np.diff(b.tocsc().indptr) if order != "original" else np.zeros(m.shape[1])
    out = sim.dot_product(m.T, k=k, binary=True, block_size=block_size, column_order=order, show_progress=False).tocsr()
    for row in range(xy.shape[0]):
        cols = np.flatnonzero(xy[row])
        best = cols[np.lexsort((cols, -pop[cols], -xy[row, cols]))][:k]
        got = out.indices[out.indptr[row] : out.indptr[row + 1]]
        got = got[out.data[out.indptr[row] : out.indptr[row + 1]] != 0]
        assert sorted(got.tolist()) == sorted(best.tolist()), row


@pytest.mark.parametrize("name", sim.similarity.__all__)
def test_column_order_same_scores(name):
    # Every function passes it on; the k best scores of each row are the same bits in either order.
    m, func = _m(60, 300).T, getattr(sim, name)
    with pytest.raises(ValueError, match="column_order must be"):
        func(m, column_order="other")
    a, b = (func(m, k=10, binary=True, column_order=o) for o in ("popularity", "original"))
    for row in range(m.shape[0]):
        x, y = (np.sort(s.data[s.indptr[row] : s.indptr[row + 1]]) for s in (a, b))
        assert np.array_equal(x, y), row


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e39])  # 1e39: finite in f64, inf in f32
@pytest.mark.parametrize("side", ["matrix1", "matrix2"])
@pytest.mark.parametrize("binary", [False, True])
def test_rejects_non_finite_values(bad, side, binary):
    # Checked on the f32 values in both modes: binary must not turn NaN/inf into 1.0.
    m = _m(60, 40).astype(np.float64)
    bad_m = m.copy()
    bad_m.data[3] = bad
    m1, m2 = (bad_m, m.T) if side == "matrix1" else (m, bad_m.T)
    with pytest.raises(ValueError, match=f"{side} values must be finite"):
        sim.dot_product(m1, m2, k=5, binary=binary, show_progress=False)
    if bad != 1e39:  # the l1 normalization divides 1e39 back into range
        with pytest.raises(ValueError, match="values must be finite"):
            sim.p3alpha(bad_m, k=5, show_progress=False)  # checked after the wrapper's normalization


def _signed_m(seed=0):
    m = _m(60, 40, seed)
    m.data[::3] *= -1
    return m


@pytest.mark.parametrize(
    "name, kwargs, match",
    [
        ("cosine", {"shrink": 5, "shrink_type": "bayesian"}, "shrink_type='bayesian'.*not supported on signed"),
        ("dot_product", {"shrink": 5, "shrink_type": "bayesian"}, "shrink_type='bayesian'.*not supported on signed"),
        (
            "s_plus",
            {"tversky_weight": 1, "cosine_weight": 0, "tversky_alpha": 0.2, "tversky_beta": 0.2},
            "denominator <= 0 on some pairs of signed input",
        ),
        ("tversky", {"alpha": 0.2, "beta": 0.2}, "denominator <= 0 on some pairs of signed input"),
    ],
)
def test_signed_rejections(name, kwargs, match):
    f = getattr(sim, name)
    with pytest.raises(ValueError, match=match):
        f(_signed_m(), k=5, show_progress=False, **kwargs)
    # binary input is never signed: the same parameters run, as on the binarized matrix
    m = _signed_m()
    ones = sp.csr_array((np.ones(m.nnz, dtype=np.float32), m.indices, m.indptr), shape=m.shape)
    _same(f(m, k=5, binary=True, show_progress=False, **kwargs), f(ones, k=5, show_progress=False, **kwargs))


@pytest.mark.parametrize(
    "alpha, beta, data, ok",
    [
        # weighted non-negative: c = 1 - alpha - beta < 0 needs 4 alpha beta > c^2, c >= 0 is always safe
        (1, 1, "weighted", True),
        (0.5, 0.5, "weighted", True),
        (1, 0, "weighted", True),
        (0.5, 0.1, "weighted", True),
        (0.2, 0.2, "weighted", True),
        (3, 0.05, "weighted", False),
        # signed: c > 0 needs it too
        (1, 1, "signed", True),
        (0.5, 0.5, "signed", True),
        (1, 0, "signed", True),
        (0.5, 0.1, "signed", True),
        (0.2, 0.2, "signed", False),
        (3, 0.05, "signed", False),
        # binary: den >= |X & Y|, always safe
        (0.2, 0.2, "binary", True),
        (3, 0.05, "binary", True),
    ],
)
def test_tversky_denominator_rule(alpha, beta, data, ok):
    m = _signed_m() if data == "signed" else _m(60, 40)
    kw = {"alpha": alpha, "beta": beta, "k": 5, "binary": data == "binary", "show_progress": False}
    if ok:
        sim.tversky(m, **kw)
        sim.s_plus(
            m,
            tversky_weight=1,
            cosine_weight=0,
            tversky_alpha=alpha,
            tversky_beta=beta,
            k=5,
            binary=data == "binary",
            show_progress=False,
        )
    else:
        with pytest.raises(ValueError, match="tversky alpha, beta = "):
            sim.tversky(m, **kw)


def test_tversky_rule_exempts_one_valued_data():
    # 0/1 data without binary=True: den >= |X & Y| as in binary mode (review finding)
    m = _m(60, 40)
    m.data[:] = 1
    for alpha, beta in ((2, 0), (3, 0.05)):
        _same(
            sim.tversky(m, alpha=alpha, beta=beta, k=5, show_progress=False),
            sim.tversky(m, alpha=alpha, beta=beta, k=5, binary=True, show_progress=False),
        )


def test_weighted_tversky_rule_closes_negative_denominator():
    # (3, 0.05) on non-negative data: den = 3 (x - xy) + 0.05 (y - xy) + xy < 0 for a
    # pair with xy > x (it used to be dropped by the threshold); now a ValueError.
    m = sp.csr_array(np.array([[1, 0], [10, 10]], dtype=np.float32))
    x, y, xy = 1.0, 200.0, 10.0
    assert 3 * (x - xy) + 0.05 * (y - xy) + xy < 0
    with pytest.raises(ValueError, match="denominator <= 0"):
        sim.tversky(m, alpha=3, beta=0.05, show_progress=False)


def test_signed_popularity_sum_uses_abs():
    # popularity 'sum' = sum of |x|: on |m| (same pattern) the denominators are the same
    m = _signed_m()
    kw = {
        "tversky_weight": 0,
        "cosine_weight": 0,
        "popularity_weight": 1,
        "popularity_row": "sum",
        "popularity_neighbor": "sum",
        "popularity_row_exponent": 0.5,
        "popularity_neighbor_exponent": 0.5,
        "k": 60,
        "show_progress": False,
    }
    a = abs(m)
    xy, xy_abs = (m @ m.T).toarray(), (a @ a.T).toarray()
    den = np.divide(
        xy_abs, sim.s_plus(a, **kw).toarray(), out=np.zeros_like(xy_abs), where=xy_abs != 0
    )  # row x neighbor popularity per pair, from the non-negative run
    got = sim.s_plus(m, **kw).toarray()
    expected = np.divide(xy, den, out=np.zeros_like(xy), where=den != 0)
    expected[expected <= 0] = 0
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)


def _cancelling_selector(fmt):
    """60 x 60 selector: (0, 5) as +1/-1 duplicates (cancels), (0, 7) and (1, 3) kept, (2, 9) a stored 0."""
    rows, cols, vals = [0, 0, 0, 1, 2], [5, 7, 5, 3, 9], np.array([1, 1, -1, 1, 0], dtype=np.float32)
    if fmt == "coo":
        return sp.coo_array((vals, (rows, cols)), shape=(60, 60))
    return raw_csr(rows, cols, vals, (60, 60))


@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("selector", ["exclude_neighbors", "include_neighbors"])
def test_selector_matrix_uses_summed_values(fmt, selector):
    # An entry is selected iff its summed value is non-zero, in every format
    m = _m(60, 40)
    sel = _cancelling_selector(fmt)
    before = sel.copy()
    clean = sp.csr_array((np.ones(2, dtype=np.float32), ([0, 1], [7, 3])), shape=(60, 60))
    kw = {"k": 60, "show_progress": False}
    _same(sim.cosine(m, **{selector: sel}, **kw), sim.cosine(m, **{selector: clean}, **kw))
    np.testing.assert_array_equal(sel.data, before.data)  # caller's matrix untouched


@pytest.mark.parametrize("fmt", ["csr", "coo"])
def test_selector_matrix_all_cancelled(fmt):
    m = _m(60, 40)
    sel = _cancelling_selector(fmt)
    sel = sel.tocoo()
    keep = (sel.row == 0) & (sel.col == 5)
    sel = sp.coo_array((sel.data[keep], (sel.row[keep], sel.col[keep])), shape=sel.shape)
    sel = sel if fmt == "coo" else sp.csr_array((sel.data, sel.col, [0, 2] + [2] * 59), shape=sel.shape)
    kw = {"k": 10, "show_progress": False}
    _same(sim.cosine(m, exclude_neighbors=sel, **kw), sim.cosine(m, **kw))
    with pytest.raises(ValueError, match="include_neighbors is empty"):  # would score nothing, as an empty one
        sim.cosine(m, include_neighbors=sel, **kw)


_BAD_PARAMS = [
    ("dot_product", {"k": 0}, "k must be"),
    ("dot_product", {"k": 2.5}, "k must be"),
    ("dot_product", {"num_threads": -1}, "num_threads"),
    ("dot_product", {"block_size": 1.5}, "block_size"),
    ("dot_product", {"block_size": -1}, "block_size"),
    ("dot_product", {"block_size": 0}, "block_size must be 'auto'"),  # 0.7.0's auto
    ("dot_product", {"block_size": "big"}, "block_size"),
    ("dot_product", {"column_order": "clustered"}, "column_order must be 'auto', 'popularity' or 'original'"),
    ("dot_product", {"column_order": None}, "column_order must be"),
    ("dot_product", {"threshold": -0.1}, "threshold"),
    ("dot_product", {"threshold": np.nan}, "threshold"),
    ("dot_product", {"rows": [0, 60]}, "rows must be positions"),
    ("dot_product", {"rows": [0.0, 1.5]}, "integer ids"),
    ("dot_product", {"exclude_neighbors": [3, 60]}, "exclude_neighbors must be positions"),
    ("dot_product", {"include_neighbors": [-1]}, "include_neighbors must be positions"),
    ("cosine", {"shrink": -1}, "shrink must be"),
    ("cosine", {"shrink_type": "other"}, "shrink_type"),
    ("dot_product", {"k": True}, "k must be"),
    ("dot_product", {"format": "dense"}, "format"),
    ("dot_product", {"exclude_neighbors": {3}}, "exclude_neighbors must be"),
    ("dot_product", {"include_neighbors": sp.csr_array(np.eye(5, dtype=np.float32))}, "include_neighbors shape"),
    ("dot_product", {"matrix2": np.ones((60, 60))}, "matrix2 must be a sparse"),
    ("dot_product", {"matrix2": _m(40, 60)}, "Incompatible matrix shapes"),
    ("asymmetric_cosine", {"alpha": 1.5}, "alpha must be in"),
    ("tversky", {"alpha": -0.5}, "^alpha must be finite and >= 0"),
    ("p3alpha", {"alpha": 0}, "^alpha must be finite and > 0"),
    ("rp3beta", {"alpha": -1}, "^alpha must be finite and > 0"),
    ("rp3beta", {"beta": -0.5}, "^beta must be finite and >= 0"),
    ("rp3beta", {"popularity_neighbor": np.ones(5)}, "one weight per column \\(60\\), got 5"),
    ("rp3beta", {"popularity_neighbor": -np.ones(60)}, "finite and >= 0"),
    ("s_plus", {"alpha": 2}, "unexpected keyword argument 'alpha'"),  # 0.x dot power: removed in 1.0
    ("s_plus", {"input_row_exponent": 0}, "^input_row_exponent .* must be finite and > 0"),
    ("s_plus", {"input_neighbor_exponent": np.nan}, "^input_neighbor_exponent .* must be finite and > 0"),
    ("s_plus", {"input_row_norm": "l2"}, "input_row_norm must be 'none' or 'l1'"),
    ("s_plus", {"input_neighbor_norm": None}, "input_neighbor_norm must be 'none' or 'l1'"),
    ("s_plus", {"cosine_weight": -1}, "cosine_weight"),
    ("s_plus", {"cosine_row_exponent": np.inf}, "cosine_row_exponent"),
    ("s_plus", {"popularity_row_exponent": -1, "popularity_weight": 1}, "popularity_row_exponent"),
    ("s_plus", {"popularity_neighbor": np.ones(5)}, "one weight per column \\(60\\), got 5"),
    ("s_plus", {"popularity_neighbor": "max"}, "popularity_neighbor"),
    ("s_plus", {"popularity_row": None}, 'popularity_row must be "none", "sum"'),
    ("s_plus", {"popularity_row": np.zeros(60), "popularity_weight": 1}, "on every row/column with entries"),
    ("s_plus", {"popularity_neighbor": -np.ones(60), "popularity_weight": 1}, "finite and >= 0"),
]


@pytest.mark.parametrize("name, kwargs, match", _BAD_PARAMS)
def test_rejects_bad_parameters(name, kwargs, match):
    with pytest.raises((ValueError, TypeError), match=match):
        getattr(sim, name)(_m(60, 60), show_progress=False, **kwargs)


def test_rejects_dense_matrix1():
    with pytest.raises(TypeError, match="matrix1 must be a sparse"):
        sim.dot_product(np.ones((5, 5)), _m(5, 5), show_progress=False)


def test_zero_weight_on_empty_columns_accepted():
    # popularity as interaction counts is 0 for items nobody touched: never scored, so allowed.
    m = _m(60, 60)
    m = sp.csr_array(m.multiply((np.arange(60) != 7).astype(np.float32)))  # column 7 empty
    m.eliminate_zeros()
    counts = np.diff(m.tocsc().indptr).astype(np.float64)
    assert counts[7] == 0
    ones = np.where(counts == 0, 1.0, counts)
    kw = {"tversky_weight": 0, "cosine_weight": 0, "popularity_weight": 1, "popularity_neighbor_exponent": 0.5}
    kw |= {"k": 10, "show_progress": False}
    _same(sim.s_plus(m.T, m, popularity_neighbor=counts, **kw), sim.s_plus(m.T, m, popularity_neighbor=ones, **kw))


def test_sum_popularity_counts_the_raw_values():
    # 'sum' popularity is taken before the input step (rp3beta's degree): with
    # both sides l1-normalized it still equals the raw |x| sums passed as arrays
    # (close, not equal: the arrays round the sums to float32 before the power).
    m = _m(60, 60)
    m.data *= np.linspace(0.5, 3, m.nnz, dtype=np.float32)
    kw = {
        "tversky_weight": 0.5,
        "cosine_weight": 0.5,
        "popularity_weight": 1,
        "popularity_row_exponent": 0.5,
        "input_row_norm": "l1",
        "input_neighbor_norm": "l1",
        "input_neighbor_exponent": 0.7,
        "k": 60,
        "show_progress": False,
    }
    sums = np.abs(m).sum(axis=1)  # matrix2 = m.T: its column sums are m's row sums
    out = sim.s_plus(m, **kw)
    ref = sim.s_plus(m, popularity_row=sums, popularity_neighbor=sums, **kw)
    np.testing.assert_allclose(out.toarray(), ref.toarray(), rtol=1e-5)


def test_accepts_numpy_scalars_and_sequences():
    # Validation must not reject numpy types or tuples the old code took.
    m = _m(60, 60)
    ref = sim.s_plus(m, popularity_weight=1, popularity_row=list(np.arange(1, 61)), k=np.int64(5), show_progress=False)
    out = sim.s_plus(
        m,
        popularity_weight=1,
        popularity_row=tuple(np.arange(1, 61)),
        k=5,
        show_progress=np.True_,
        rows=np.arange(60, dtype=np.int64),
        num_threads=np.int32(0),
    )
    _same(out, ref)


def _with_duplicates(m, seed=0):
    """m's entries plus split copies (v = a + b) and cancelling pairs (+1, -1), shuffled within rows."""
    rng = np.random.default_rng(seed)
    coo = m.tocoo()
    r, c, v = coo.row, coo.col, coo.data
    split = rng.random(len(v)) < 0.3
    a = np.where(split, v * 0.25, v)
    rows = np.concatenate([r, r[split], [0, 0, 3, 3]])
    cols = np.concatenate([c, c[split], [m.shape[1] - 1] * 2 + [1] * 2])
    vals = np.concatenate([a, v[split] * 0.75, [1, -1, -2, 2]]).astype(np.float32)
    order = np.lexsort((rng.random(len(rows)), rows))  # rows grouped, columns shuffled
    return rows[order], cols[order], vals[order]


def test_coo_output_fed_back():
    # Feeding an output back (chained calls) must equal feeding its CSR form
    # (canonical already: the core skips its pass, prep.rs `canonical_hint_skips_the_pass`).
    m = sp.random_array((200, 60), density=0.01, format="csr", dtype=np.float32, rng=0)
    s = sim.cosine(m.T, k=20, format="coo", show_progress=False)  # rows shorter than k
    assert s.has_canonical_format
    ref = sim.dot_product(m, s.tocsr(), k=10, show_progress=False)
    _same(sim.dot_product(m, s, k=10, show_progress=False), ref)
    _same(sim.dot_product(m, s.tocsr(), k=10, show_progress=False), ref)


def test_canonical_coo_with_zeros():
    # A canonical COO (scipy's sum_duplicates) may keep explicit zeros: dropped as for CSR.
    m = _m(60, 40)
    coo = m.tocoo()
    coo.data[::7] = 0
    coo.sum_duplicates()
    assert coo.has_canonical_format and (coo.data == 0).any()
    clean = coo.tocsr()
    clean.eliminate_zeros()
    kw = {"k": 10, "binary": True, "show_progress": False}
    _same(sim.cosine(coo, **kw), sim.cosine(clean, **kw))


def _assert_canonical(out):
    """No padding or zeros, rows sorted with unique columns (scipy re-checks a fresh copy)."""
    assert out.has_canonical_format
    assert (out.data != 0).all()
    fresh = sp.csr_array((out.data, out.indices, out.indptr), shape=out.shape)
    assert fresh.has_canonical_format


@pytest.mark.parametrize("order", ["auto", "popularity", "original"])
@pytest.mark.parametrize("block_size", [None, 8])
def test_output_exact_and_canonical(order, block_size):
    # Rows packed (no padding), sorted by column, canonical in both
    # formats; blocked, permuted and unblocked give the same arrays exactly.
    m = sp.random_array((300, 60), density=0.03, format="csr", dtype=np.float32, rng=2)
    m = sp.csr_array(m.multiply((np.arange(60) != 5).astype(np.float32)))  # column 5 empty:
    m.eliminate_zeros()  # output row 5 empty
    kw = {"k": 15, "column_order": order, "show_progress": False}
    out = sim.cosine(m.T, block_size=block_size, format="csr", **kw)
    _assert_canonical(out)
    assert out.indptr[6] == out.indptr[5]
    ref = sim.cosine(m.T, block_size=None, format="csr", **kw)
    assert_same_csr(out, ref)
    coo = sim.cosine(m.T, block_size=block_size, format="coo", **kw)
    assert coo.has_canonical_format
    want = out.tocoo()
    for a in ("row", "col", "data"):
        np.testing.assert_array_equal(getattr(coo, a), getattr(want, a))


@pytest.mark.parametrize("fmt", ["csr", "coo"])
def test_duplicate_and_unsorted_rows(fmt):
    # Regression: a repeated target gave a row with every entry twice (scipy then summed them).
    m = _m(60, 40)
    kw = {"k": 5, "format": fmt, "show_progress": False}
    out = sim.cosine(m, rows=[30, 3, 1, 3, 30], **kw)
    ref = sim.cosine(m, rows=[1, 3, 30], **kw)
    assert out.nnz == ref.nnz == 15
    _same(out, ref)
    _assert_canonical(out.tocsr())


@pytest.mark.parametrize("fmt", ["csr", "coo"])
def test_underflowed_product_dropped(fmt):
    # 1e-30 * 1e-30 underflows to 0.0 in f32: the column was pushed again on its next
    # hit and came back twice, once as an explicit 0.0, in an output flagged canonical.
    m1 = sp.csr_array(np.array([[1e-30, 1.0]], dtype=np.float32))
    m2 = sp.csr_array(np.array([[1e-30, 0, 0], [1.0, 0, 0]], dtype=np.float32))
    out = sim.s_plus(m1, m2, k=5, format=fmt, show_progress=False).tocsr()
    np.testing.assert_array_equal(out.indices, [0])
    np.testing.assert_array_equal(out.data, [1.0])
    _assert_canonical(out)
    # an underflow alone leaves the row empty
    assert sim.dot_product(sp.csr_array(np.array([[1e-30], [1e-30]], dtype=np.float32)), show_progress=False).nnz == 0


def test_k_larger_than_columns():
    m = _m(60, 40)
    _same(sim.cosine(m, k=1000, show_progress=False), sim.cosine(m, k=60, show_progress=False))  # 60 output cols


_SIMILARITIES = [
    "dot_product",
    "cosine",
    "asymmetric_cosine",
    "tversky",
    "jaccard",
    "dice",
    "p3alpha",
    "rp3beta",
    "s_plus",
]
_NORMALIZATIONS = [
    ("normalize", {"norm": "l1"}),
    ("normalize", {"norm": "l2"}),
    ("normalize", {"norm": "max"}),
    ("binarize", {}),
    ("bm25", {}),
    ("bm25plus", {}),
    ("tfidf", {}),
]


def _non_canonical(seed=0):
    """(CSR with duplicates, unsorted columns and explicit zeros, its canonical form)."""
    m = _m(60, 40, seed)
    rows, cols, vals = _with_duplicates(m, seed)
    dup = raw_csr(rows, cols, vals, m.shape)
    assert not dup.has_canonical_format
    clean = sp.csr_array((vals, (rows, cols)), shape=m.shape)  # scipy sums duplicates
    clean.eliminate_zeros()
    return dup, clean


@pytest.mark.parametrize("name", _SIMILARITIES)
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("fmt", ["csr", "coo"])
@pytest.mark.parametrize("block_size", [None, 8])
def test_similarity_canonicalizes_input(name, binary, fmt, block_size):
    # Regression: CSR duplicates reached the kernel unsummed (wrong norms and binary counts).
    # p3alpha/rp3beta normalize (and take popularity) on the canonical copies
    dup, clean = _non_canonical()
    if fmt == "coo":
        dup = dup.tocoo()
    f = getattr(sim, name)
    kw = {"k": 10, "binary": binary, "block_size": block_size, "show_progress": False}
    _same(f(dup.T, **kw), f(clean.T, **kw))
    m2 = dup.T.asformat(fmt)  # a non-canonical matrix2 (CSR: duplicates, unsorted)
    _same(f(_m(60, 40), m2, **kw), f(_m(60, 40), clean.T, **kw))


@pytest.mark.parametrize("name, kw", _NORMALIZATIONS)
@pytest.mark.parametrize("axis", [0, 1])
def test_normalization_canonicalizes_input(name, kw, axis):
    # Regression: duplicates gave e.g. l2 row norms of 1.414 and negative bm25/tfidf weights
    from similaripy import normalization

    dup, clean = _non_canonical()
    f = getattr(normalization, name)
    if name != "binarize":
        kw = {**kw, "axis": axis}
    before = dup.data.copy()
    _same(f(dup, **kw), f(clean, **kw))
    np.testing.assert_array_equal(dup.data, before)  # never in place


@pytest.mark.parametrize(
    "name, scale, kw",
    [
        ("cosine", 1e-40, {}),  # the norm underflows float32: 1 / X is inf
        ("cosine", 3e38, {}),  # the norm overflows float32
        ("rp3beta", 1e-30, {"beta": 2.0}),  # pop^2 underflows
    ],
)
def test_product_form_out_of_range_raises(name, scale, kw):
    # float32 norms (as the kernel paths): out of range raises instead of empty rows
    m = _m(60, 40, seed=4)
    with pytest.raises(ValueError, match="out of float32 range"):
        getattr(sim, name)(m * np.float32(scale), k=10, show_progress=False, **kw)


@pytest.mark.parametrize("name, scale", [("cosine", 1e19), ("cosine", 1e-30), ("asymmetric_cosine", 1e-25)])
def test_product_form_float64_sums_in_range(name, scale):
    # sums of squares past float32's range (1e38 / 1e-60) fit the float64 sums:
    # the norms (their roots) do, so the scores are the unscaled ones
    m = _m(60, 40, seed=4)
    ref = getattr(sim, name)(m, k=10, show_progress=False)
    out = getattr(sim, name)(m * np.float32(scale), k=10, show_progress=False)
    np.testing.assert_allclose(out.toarray(), ref.toarray(), atol=1e-6)


def test_csr_arrays_longer_than_indptr():
    # scipy allows indices/data past indptr[-1]; they're not entries (regression:
    # the canonical route kept them once it stopped going through scipy's constructor)
    m = _m()
    ref = sim.cosine(m, k=10, show_progress=False)
    for tail in (np.zeros(5, np.float32), np.ones(5, np.float32)):
        long = m.copy()
        long.indices, long.data = np.r_[m.indices, np.zeros(5, m.indices.dtype)], np.r_[m.data, tail]
        assert long.has_canonical_format
        _same(sim.cosine(long, k=10, show_progress=False), ref)
        _same(sim.normalization.bm25(long), sim.normalization.bm25(m))


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "lil"])
def test_canonical_csr_indptr_int64(fmt):
    # the prep's own copy always has the core's int64 offsets (no widening in the bindings); outputs keep int32
    m = _m(20, 30).asformat(fmt)
    assert canonical_csr(m).indptr.dtype == np.int64
    assert sim.cosine(m, k=5, show_progress=False).indptr.dtype == np.int32


@pytest.mark.parametrize("case", ["blocked", "rp3beta", "selectors", "matrix_target", "coo_duplicates"])
def test_int64_indptr_path_same_values(case, monkeypatch):
    # Past 2^31 - 1 entries the output's indptr (and indices) are int64; the
    # canonical copies and selectors are int64 always. Forced with a limit of 0
    # (a real run needs ~26 GB). Same values as the int32 output.
    from similaripy import _s_plus

    m = _m(60, 40)
    m.data[::7] = 0  # explicit zeros: the Rust canonicalization pass
    coo = m.tocoo()
    dup = sp.coo_array((np.r_[coo.data, coo.data], (np.r_[coo.row, coo.row], np.r_[coo.col, coo.col])), shape=m.shape)
    run = {
        "blocked": lambda: sim.cosine(m, k=10, block_size=8, show_progress=False),
        "rp3beta": lambda: sim.rp3beta(m, k=10, alpha=0.8, beta=0.5, show_progress=False),
        "selectors": lambda: sim.cosine(
            m,
            k=10,
            exclude_neighbors=sp.eye_array(60, format="csr"),
            include_neighbors=list(range(0, 60, 2)),
            show_progress=False,
        ),
        "matrix_target": lambda: sim.cosine(
            m, k=10, include_neighbors=sp.eye_array(60, k=1, format="csr"), show_progress=False
        ),
        "coo_duplicates": lambda: sim.dot_product(dup, dup.T, k=10, show_progress=False),
    }[case]
    ref = run()
    monkeypatch.setattr(_s_plus, "_MAX_INT32_NNZ", 0)
    out = run()
    assert ref.indptr.dtype == np.int32 and out.indptr.dtype == out.indices.dtype == np.int64
    assert out.has_canonical_format
    assert_same_csr(out, ref)


@pytest.mark.parametrize(
    "name",
    ["similarity", "canonical", "normalize", "tfidf", "bm25plus"],
)
def test_core_bindings_keyword_only(name):
    # a swapped positional argument of the same type would pass silently
    from similaripy import _core

    with pytest.raises(TypeError, match="positional"):
        getattr(_core, name)(None)


@pytest.mark.parametrize(
    "target",
    [
        [],
        np.array([], dtype=np.int64),
        np.empty((5, 0), dtype=np.int64),
        sp.csr_array((20, 20), dtype=np.float32),
        sp.lil_array((20, 20)),
    ],
)
def test_empty_include_neighbors_raises(target):
    # An empty target would score nothing (0.7.0 scored every column): None = all columns
    m = _m(20, 30, seed=3)
    with pytest.raises(ValueError, match="include_neighbors is empty"):
        sim.cosine(m, m.T, k=5, include_neighbors=target, show_progress=False)


def test_empty_exclude_and_partly_empty_rows_accepted():
    m = _m(20, 30, seed=3)
    ref = sim.cosine(m, m.T, k=5, show_progress=False)
    _same(sim.cosine(m, m.T, k=5, exclude_neighbors=[], show_progress=False), ref)  # excludes nothing
    # a row with no target columns comes back empty, the others as usual
    target = sp.csr_array(np.vstack([np.zeros((1, 20)), np.ones((19, 20))]).astype(np.float32))
    out = sim.cosine(m, m.T, k=5, include_neighbors=target, show_progress=False)
    assert out[[0]].nnz == 0
    np.testing.assert_array_equal(out.toarray()[1:], ref.toarray()[1:])


# ---- `_core.canonical`: the core's one copy of CSR / CSC / COO ----


def _entries(n_rows=30, n_cols=20, nnz=400, seed=0):
    """(rows, cols, vals) with duplicates, cancelling pairs and explicit zeros;
    values exact in float32 whatever the summation order."""
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(0, n_rows, nnz), rng.integers(0, n_cols, nnz)
    vals = rng.choice([0.0, 1.0, -1.0, 2.5, -2.5], nnz)
    return rows, cols, vals, (n_rows, n_cols)


def _forms(rows, cols, vals, shape):
    """The same entries in every form `_core.canonical` reads, duplicates kept (lil: summed by scipy)."""
    shuffled = np.random.default_rng(1).permutation(len(vals))
    csr = raw_csr(rows, cols, vals, shape)
    return {
        "coo": sp.coo_array((vals, (rows, cols)), shape=shape),
        "coo_shuffled": sp.coo_array((vals[shuffled], (rows[shuffled], cols[shuffled])), shape=shape),
        "csr": csr,
        "csc": raw_csr(cols, rows, vals, shape[::-1]).T,  # also matrix2 of a self-similarity
        "lil": csr.copy().tolil(),  # tolil sums the duplicates of its source in place
    }


def _dense_canonical(rows, cols, vals, shape):
    dense = np.zeros(shape)
    np.add.at(dense, (rows, cols), vals)
    return sp.csr_array(dense)


@pytest.mark.parametrize("form", list(_forms(*_entries())))
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("data_dtype", [np.float32, np.float64, np.int64])
def test_canonical_csr_every_form(form, index_dtype, data_dtype):
    rows, cols, vals, shape = _entries()
    vals = vals.astype(data_dtype)
    m = _forms(rows.astype(index_dtype), cols.astype(index_dtype), vals, shape)[form]
    before = [a.copy() for a in _arrays(m)] if form != "lil" else None
    c = canonical_csr(m, 2)
    want = _dense_canonical(rows, cols, vals.astype(np.float32), shape)
    assert (c.data.dtype, c.indices.dtype, c.indptr.dtype) == (np.float32, np.int32, np.int64)
    assert len(c.indptr) == shape[0] + 1 and len(c.data) == len(c.indices) == c.indptr[-1]
    np.testing.assert_array_equal(c.indptr, want.indptr)
    np.testing.assert_array_equal(c.indices, want.indices)
    np.testing.assert_array_equal(c.data, want.data)
    if before is not None:  # the caller's arrays never change
        assert all(a.tobytes() == b.tobytes() for a, b in zip(_arrays(m), before))


def test_canonical_csr_ignores_scipy_hint():
    # scipy's has_canonical_format is never trusted: a (wrongly) flagged CSR is sorted too
    m = sp.csr_array((np.array([1.0, 2.0]), np.array([1, 0]), np.array([0, 2])), shape=(1, 2))
    assert canonical_csr(m).indices.tolist() == [0, 1]
    m.has_canonical_format = True
    assert canonical_csr(m).indices.tolist() == [0, 1]


def test_canonical_csr_csc_sums_in_stored_order():
    # float32 sums that depend on the order: a column holding row 0 three times
    # sums in stored order (as scipy's tocsr + a per-row sum), after the cast
    data = np.array([-1e8, 1e8, 1.0, 1e8, 1.0, -1e8])
    m = sp.csc_array((data, np.zeros(6, np.int32), np.array([0, 3, 6])), shape=(1, 2))
    c = canonical_csr(m)
    assert c.indices.tolist() == [0] and c.data.tolist() == [1.0]  # column 1: 1e8 + 1 - 1e8 = 0 in float32


def test_canonical_csr_float64_overflow_and_underflow():
    # cast before summing: past float32's range -> inf (the similarities' finite check reports it),
    # below it -> 0 (dropped)
    m = sp.coo_array((np.array([1e300, 1e-50, 1.0]), ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
    for form in (m, m.tocsr(), m.tocsc()):
        c = canonical_csr(form)
        assert c.indptr.tolist() == [0, 1, 2] and c.data.tolist() == [np.inf, 1.0]
    with pytest.raises(ValueError, match="must be finite"):
        sim.cosine(m.tocsr(), k=5, show_progress=False)
    # Regression: canonical input dropped zeros before the cast, so the
    # underflow stayed as an explicit 0.0 (binary: 1)
    out = sim.dot_product(sp.csr_array([[1e-50, 1.0], [1.0, 1.0]]), binary=True, show_progress=False)
    np.testing.assert_array_equal(out.toarray(), [[1, 1], [1, 2]])


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (5, 3)])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_canonical_csr_empty(shape, fmt):
    c = canonical_csr(sp.csr_array(shape, dtype=np.float32).asformat(fmt))
    assert c.indptr.tolist() == [0] * (shape[0] + 1) and len(c.data) == 0
    # entries that all cancel or are zero: nnz 0 after the copy
    zero = sp.coo_array((np.array([1.0, -1.0, 0.0]), ([0, 0, 1], [1, 1, 2])), shape=(5, 3)).asformat(fmt)
    assert canonical_csr(zero).indptr.tolist() == [0] * 6


def test_canonical_csr_unusual_arrays():
    # strided COO coords, int16 coords set by hand, arrays longer than nnz: as plain arrays
    rows, cols, vals, shape = _entries()
    want = _dense_canonical(rows, cols, vals, shape)
    strided = sp.coo_array((vals, (np.repeat(rows, 2)[::2], cols)), shape=shape)
    assert not strided.row.flags.c_contiguous
    small = sp.coo_array((vals, (rows, cols)), shape=shape)
    small.row, small.col = small.row.astype(np.int16), small.col.astype(np.int16)
    long = sp.csr_array((np.r_[want.data, 7.0], np.r_[want.indices, 0], want.indptr), shape=shape)
    for m in (strided, small, long):
        c = canonical_csr(m)
        np.testing.assert_array_equal(c.indices, want.indices)
        np.testing.assert_array_equal(c.data, want.data.astype(np.float32))


def test_core_canonical_rejects_bad_inputs():
    # the core's checks on arrays scipy would not build (the Python side passes scipy's)
    from similaripy import _core
    from similaripy._s_plus import Sparse

    def run(**kw):
        m = Sparse("csr", (1, 2), np.array([0, 2], np.int64), np.array([0, 1], np.int64), np.ones(2, np.float32))
        return _core.canonical(m=m._replace(**kw), num_threads=0)

    assert run()[1].tolist() == [0, 1]
    with pytest.raises(ValueError, match="^matrix: column index out of range"):
        run(minor=np.array([0, 2]))
    with pytest.raises(ValueError, match="indptr"):
        run(major=np.array([0, 1]))
    with pytest.raises(ValueError, match="row index out of range"):
        run(format="csc", shape=(1, 1), major=np.array([0, 2]))
    with pytest.raises(ValueError, match="same length"):
        run(format="coo", major=np.array([0]))
    with pytest.raises(ValueError, match="format"):
        run(format="bsr")
    assert run(minor=np.array([0, 1], np.int32))[1].tolist() == [0, 1]  # index widths mixed
    with pytest.raises(TypeError):
        run(minor=np.array([0, 1], np.uint8))  # not int32 / int64


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"input_row_norm": "l2"}, "input_row_norm must be 'none' or 'l1', got 'l2'"),
        ({"input_neighbor_norm": None}, "input_neighbor_norm must be 'none' or 'l1', got None"),
        ({"shrink_type": None}, "shrink_type must be one of 'stabilized', 'bayesian', or 'additive', got None"),
        ({"popularity_row": "max"}, 'popularity_row must be "none", "sum" or an array of length 3, got \'max\''),
        (
            {"popularity_row": np.ones((3, 1))},
            'popularity_row must be "none", "sum" or an array of length 3, got shape (3, 1)',
        ),
        ({"include_neighbors": []}, "include_neighbors is empty: pass None to score all columns"),
        ({"cosine_weight": np.nan}, "cosine_weight must be finite and >= 0, got NaN"),
        ({"matrix2": sp.coo_array((3,))}, "expected a 2-d sparse matrix, got shape (3,)"),
        ({"k": 0}, "k must be an integer >= 1, got 0"),
    ],
)
def test_bad_arguments_are_named_as_typed(kwargs, message):
    m = sp.csr_array(np.eye(3, dtype=np.float32))
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sim.s_plus(m, **kwargs)


@pytest.mark.parametrize("empty", [sp.csr_array((7, 2)), sp.coo_array((3,)), sp.csr_array((3, 2**33))])
def test_an_empty_exclude_matrix_of_any_shape_excludes_nothing(empty):
    m = _m()
    assert_same_csr(sim.cosine(m, exclude_neighbors=empty, format="csr"), sim.cosine(m, format="csr"))


@pytest.mark.parametrize("side", ["popularity_row", "popularity_neighbor"])
@pytest.mark.parametrize("value", [2.0, None])
def test_a_scalar_popularity_is_not_an_array_of_length_1(side, value):
    m = sp.csr_array(np.ones((1, 1), dtype=np.float32))
    with pytest.raises(ValueError, match=rf"^{side} must be .* of length 1, got shape \(\)$"):
        sim.s_plus(m, popularity_weight=1, **{side: value})


def test_unaligned_arrays_are_read():
    from similaripy.preprocessing import interactions_to_urm
    from similaripy.serving import SparseKNN

    def unaligned(a):
        out = np.frombuffer(bytearray(a.nbytes + 1), a.dtype, a.size, offset=1)
        out[:] = a
        assert not out.flags.aligned
        return out

    m = sp.csr_array(_m(40, 40), dtype=np.float64)
    odd = m.copy()
    odd.data, odd.indices, odd.indptr = unaligned(m.data), unaligned(m.indices), unaligned(m.indptr)
    assert_same_csr(sim.cosine(odd), sim.cosine(m))
    assert SparseKNN(odd).recommend([1, 2])[0].tolist() == SparseKNN(m).recommend([1, 2])[0].tolist()
    t = np.array([2.0, 1.0])
    for duplicates in ("sum", "last"):
        got = interactions_to_urm([1, 1], [5, 5], unaligned(t), timestamps=unaligned(t), duplicates=duplicates)[0]
        assert got.data.tolist() == ([3.0] if duplicates == "sum" else [2.0])


@pytest.mark.parametrize("n_rows", [2**31 + 1, 10**14, 2**61])
def test_huge_row_count_is_an_error(n_rows):
    # allocated from the shape alone: it killed the process, or panicked
    with pytest.raises(ValueError, match=r"^X: more than 2\^31 rows"):
        sim.normalization.normalize(sp.coo_array((n_rows, 3)))
    with pytest.raises(ValueError, match=r"^matrix1: more than 2\^31 rows"):
        sim.cosine(sp.coo_array((n_rows, 3)), sp.csr_array((3, 3)), show_progress=False)
