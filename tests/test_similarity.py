import inspect

import numpy as np
import pytest
import scipy.sparse as sp
from _helpers import random_csr, raw_csr

import similaripy as sim

# ---- Dense float64 reference: every pair's score from the formulas ----


def _dense_random_walk(A, alpha):
    """P3alpha walk scores: l1 rows by sum |x|, sign-preserving power, both sides."""

    def walk(M):
        M = M / np.maximum(np.abs(M).sum(axis=1, keepdims=True), 1e-300)
        return np.sign(M) * np.abs(M) ** alpha

    return walk(A) @ walk(A.T)


def _dense_scores(m, name, kw):
    """Scores of `getattr(sim, name)(m, **kw)` for every pair (m @ m.T, rows of m), in float64."""
    A = m.toarray().astype(np.float64)
    h = kw.get("shrink", 0.0)
    shrink_type = kw.get("shrink_type", "stabilized")
    stabilized, bayesian, additive = (h if shrink_type == t else 0.0 for t in ("stabilized", "bayesian", "additive"))
    sq = (A**2).sum(axis=1)
    pop = np.abs(A).sum(axis=1)
    if name in ("p3alpha", "rp3beta"):
        xy = _dense_random_walk(A, kw.get("alpha", 0.75 if name == "rp3beta" else 1.0))
        den = pop[None, :] ** kw.get("beta", 0.3) if name == "rp3beta" else None
    else:
        xy = A @ A.T
        if name == "dot_product":
            den = None
        elif name in ("cosine", "asymmetric_cosine"):
            c1 = kw.get("alpha", 0.5)
            den = np.outer((sq + additive) ** c1, (sq + additive) ** (1 - c1))
        elif name == "s_plus":

            def side(M, s):  # one side's input step, on the rows of M
                if kw.get(f"input_{s}_norm", "none") == "l1":
                    M = M / np.maximum(np.abs(M).sum(axis=1, keepdims=True), 1e-300)
                return np.sign(M) * np.abs(M) ** kw.get(f"input_{s}_exponent", 1.0)

            X, Y = side(A, "row"), side(A.T, "neighbor")  # matrix2 = A.T
            xy = X @ Y
            sx, sy = (X**2).sum(axis=1), (Y**2).sum(axis=0)
            l1, l2, l3 = (kw.get(f"{t}_weight", w) for t, w in (("tversky", 0.5), ("cosine", 0.5), ("popularity", 0.0)))
            p1, p2 = (
                pop ** kw.get(f"popularity_{s}_exponent", e)  # the raw values, before the input step
                if kw.get(f"popularity_{s}", "sum") == "sum"
                else np.ones_like(pop)
                for s, e in (("row", 1.0), ("neighbor", 0.3))
            )
            t1, t2 = kw.get("tversky_alpha", 1.0), kw.get("tversky_beta", 1.0)
            c1, c2 = kw.get("cosine_row_exponent", 0.5), kw.get("cosine_neighbor_exponent", 0.5)
            den = (
                l1 * (t1 * (sx[:, None] - xy) + t2 * (sy[None, :] - xy) + xy)
                + l2 * np.outer((sx + additive) ** c1, (sy + additive) ** c2)
                + l3 * np.outer(p1, p2)
            )
            if l1 == l2 == l3 == 0:
                den = None
        else:  # tversky family
            t = {"jaccard": (1, 1), "dice": (0.5, 0.5)}.get(name, (kw.get("alpha"), kw.get("beta")))
            den = t[0] * (sq[:, None] - xy) + t[1] * (sq[None, :] - xy) + xy
    if den is not None:
        xy_pow = xy
        xy = np.divide(xy, den + stabilized, out=np.zeros_like(xy), where=xy != 0)
    else:
        xy_pow = xy
    if bayesian:
        xy = xy * np.divide(xy_pow, xy_pow + bayesian, out=np.zeros_like(xy), where=xy_pow != 0)
    return xy


def _check_scores(out, scores, k, threshold=0.0):
    """Each row of `out` holds the min(k, #candidates) best positive scores >= threshold,
    at the right columns: compares values, so any choice among tied columns passes."""
    out = out.tocsr()
    for i in range(scores.shape[0]):
        cols = out.indices[out.indptr[i] : out.indptr[i + 1]]
        vals = out.data[out.indptr[i] : out.indptr[i + 1]]
        assert len(np.unique(cols)) == len(cols), i
        assert (vals > 0).all() and (vals >= threshold).all(), i  # no 0.0, no negatives
        best = np.sort(scores[i][(scores[i] > 0) & (scores[i] >= threshold)])[::-1]
        assert len(vals) == min(k, len(best)), i
        np.testing.assert_allclose(vals, scores[i, cols], rtol=1e-4, err_msg=str(i))
        np.testing.assert_allclose(np.sort(vals)[::-1], best[: len(vals)], rtol=1e-4, err_msg=str(i))


# ---- Every similarity x shrink type vs the dense reference ----

_CASES = [
    ("dot_product", {}),
    ("cosine", {}),
    ("asymmetric_cosine", {"alpha": 0.2}),
    ("jaccard", {}),
    ("dice", {}),
    ("tversky", {"alpha": 0.8, "beta": 0.4}),
    ("p3alpha", {"alpha": 0.8}),
    ("rp3beta", {"alpha": 0.8, "beta": 0.4}),
    ("rp3beta", {}),  # the defaults (alpha 0.75, beta 0.3)
    (
        "s_plus",
        {
            "tversky_weight": 0.5,
            "cosine_weight": 0.5,
            "popularity_weight": 1,
            "tversky_alpha": 0.8,  # unequal pairs: a row / neighbor swap changes the scores
            "tversky_beta": 0.6,
            "cosine_row_exponent": 0.3,
            "cosine_neighbor_exponent": 0.6,
            "popularity_neighbor_exponent": 0.4,
            # the input step on one side each: row l1 + power, neighbor power only
            "input_row_norm": "l1",
            "input_row_exponent": 0.8,
            "input_neighbor_exponent": 1.5,
        },
    ),
    # 'none' = 1 on that side: its exponent is ignored (accepted, not an error)
    (
        "s_plus",
        {
            "popularity_weight": 1,
            "popularity_row": "none",
            "popularity_row_exponent": 0.7,
            "popularity_neighbor_exponent": 0.4,
        },
    ),
]

# shrink types that do nothing for a similarity are ignored (test_shrink_that_does_nothing_is_ignored)
_NO_COSINE = {"dot_product", "tversky", "jaccard", "dice", "p3alpha", "rp3beta"}
_NO_DENOMINATOR = {"dot_product", "p3alpha"}
_CASE_SHRINKS = [
    pytest.param(name, kw, shrink_type, id=f"{name}-{shrink_type}")
    for name, kw in _CASES
    for shrink_type in (None, "stabilized", "bayesian", "additive")
    if not (shrink_type == "additive" and name in _NO_COSINE)
    and not (shrink_type == "stabilized" and name in _NO_DENOMINATOR)
]


@pytest.mark.parametrize("name, kw, shrink_type", _CASE_SHRINKS)
@pytest.mark.parametrize("k", [10, 400])
@pytest.mark.parametrize("block_size", [None, 64])
def test_similarity_matches_dense_reference(name, kw, shrink_type, k, block_size):
    # Regression (bayesian): without a normalization term it returned an empty matrix
    if shrink_type is not None:
        kw = {**kw, "shrink": 2.0, "shrink_type": shrink_type}
    m = random_csr(400, 300, density=0.03)
    out = getattr(sim, name)(m, k=k, block_size=block_size, show_progress=False, **kw)
    _check_scores(out, _dense_scores(m, name, kw), k)


# ---- Row and column selectors vs the dense reference ----


def _selector_case():
    m = random_csr(400, 300, density=0.03)
    ids = np.random.default_rng(42).choice(400, size=60, replace=False)
    return m, ids, _dense_scores(m, "cosine", {})


def test_rows():
    m, rows, scores = _selector_case()
    out = sim.cosine(m, k=10, rows=rows.tolist(), show_progress=False).tocsr()
    others = np.setdiff1d(np.arange(400), rows)
    assert np.diff(out.indptr)[others].sum() == 0
    _check_scores(out[np.sort(rows)], scores[np.sort(rows)], 10)


@pytest.mark.parametrize("selector", ["exclude_neighbors", "include_neighbors"])
def test_column_selector_array(selector):
    m, cols, scores = _selector_case()
    keep = np.zeros(400, dtype=bool)
    keep[cols] = True
    if selector == "exclude_neighbors":
        keep = ~keep
    out = sim.cosine(m, k=10, show_progress=False, **{selector: cols.tolist()})
    _check_scores(out, np.where(keep[None, :], scores, 0.0), 10)


def test_exclude_neighbors_matrix():
    # Real-world case: recommendations (URM @ item similarity) without the items each user has seen
    rng = np.random.default_rng(42)
    urm = sp.random_array((100, 200), density=0.05, format="csr", dtype=np.float32, random_state=rng)
    item_similarity = sp.random_array((200, 200), density=1, format="csr", dtype=np.float32, random_state=rng)
    out = sim.dot_product(urm, item_similarity, k=50, exclude_neighbors=urm, show_progress=False)
    scores = urm.toarray().astype(np.float64) @ item_similarity.toarray().astype(np.float64)
    scores[urm.toarray() != 0] = 0.0
    _check_scores(out, scores, 50)


# ---- Every similarity is an s_plus setting (docs/similarity.md, the preset table) ----

_WALK = {"tversky_weight": 0, "cosine_weight": 0, "input_row_norm": "l1", "input_neighbor_norm": "l1"}
_POP = np.random.default_rng(0).uniform(0.5, 2.0, 80)  # one weight per neighbor (m.T's 80 columns)
_PRESETS = [
    ("dot_product", {}, {"tversky_weight": 0, "cosine_weight": 0}),
    ("cosine", {}, {"tversky_weight": 0, "cosine_weight": 1}),
    (
        "asymmetric_cosine",
        {"alpha": 0.2},
        {"tversky_weight": 0, "cosine_weight": 1, "cosine_row_exponent": 0.2, "cosine_neighbor_exponent": 0.8},
    ),
    (
        "tversky",
        {"alpha": 0.8, "beta": 0.4},
        {"tversky_weight": 1, "cosine_weight": 0, "tversky_alpha": 0.8, "tversky_beta": 0.4},
    ),
    ("jaccard", {}, {"tversky_weight": 1, "cosine_weight": 0}),
    ("dice", {}, {"tversky_weight": 1, "cosine_weight": 0, "tversky_alpha": 0.5, "tversky_beta": 0.5}),
    ("p3alpha", {}, {**_WALK, "input_row_exponent": 1.0, "input_neighbor_exponent": 1.0}),
    ("p3alpha", {"alpha": 0.8}, {**_WALK, "input_row_exponent": 0.8, "input_neighbor_exponent": 0.8}),
    (
        "rp3beta",
        {},
        {
            **_WALK,
            "input_row_exponent": 0.75,
            "input_neighbor_exponent": 0.75,
            "popularity_weight": 1,
            "popularity_row_exponent": 0,
            "popularity_neighbor_exponent": 0.3,
        },
    ),
    (
        "rp3beta",
        {"alpha": 0.5, "beta": 0.6},
        {
            **_WALK,
            "input_row_exponent": 0.5,
            "input_neighbor_exponent": 0.5,
            "popularity_weight": 1,
            "popularity_row_exponent": 0,
            "popularity_neighbor_exponent": 0.6,
        },
    ),
    (
        "rp3beta",
        {"popularity_neighbor": _POP},
        {
            **_WALK,
            "input_row_exponent": 0.75,
            "input_neighbor_exponent": 0.75,
            "popularity_weight": 1,
            "popularity_neighbor": _POP,
            "popularity_row_exponent": 0,
            "popularity_neighbor_exponent": 0.3,
        },
    ),
]


@pytest.mark.parametrize("name, kw, preset", _PRESETS, ids=[f"{n}-{i}" for i, (n, _, _) in enumerate(_PRESETS)])
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("shrink_type", [None, "stabilized", "bayesian", "additive"])
def test_similarity_is_an_s_plus_preset(name, kw, preset, binary, shrink_type):
    # The same route (the private s_plus) with the same arguments: the same bits.
    # Pins the docs table and the s_plus defaults the presets rely on; each
    # shrink_type too (a no-op one ignored on both sides).
    m = random_csr(80, 30, density=0.1).tocsr()
    shrink = {} if shrink_type is None else {"shrink": 2.0, "shrink_type": shrink_type}
    a = getattr(sim, name)(m, binary=binary, show_progress=False, **kw, **shrink)
    b = sim.s_plus(m, binary=binary, show_progress=False, **preset, **shrink)
    for x, y in ((a.indptr, b.indptr), (a.indices, b.indices), (a.data, b.data)):
        np.testing.assert_array_equal(x, y)


# Shrinks with nothing to shrink (D135): additive without a cosine term, stabilized
# without a denominator term.
_IGNORED_SHRINKS = [
    *((name, {}, t) for name in ("dot_product", "p3alpha") for t in ("stabilized", "additive")),
    *((name, {}, "additive") for name in ("tversky", "jaccard", "dice", "rp3beta")),
    ("s_plus", {"cosine_weight": 0}, "additive"),
    ("s_plus", {"tversky_weight": 0, "cosine_weight": 0}, "stabilized"),
]


@pytest.mark.parametrize("name, kw, shrink_type", _IGNORED_SHRINKS)
def test_shrink_that_does_nothing_is_ignored(name, kw, shrink_type):
    # Not an error (a hyperparameter search samples shrink_type and the weights
    # independently): the no-shrink result, bit for bit.
    m = random_csr(80, 30, density=0.1).tocsr()
    f = getattr(sim, name)
    a = f(m, shrink=5.0, shrink_type=shrink_type, show_progress=False, **kw)
    b = f(m, show_progress=False, **kw)
    for x, y in ((a.indptr, b.indptr), (a.indices, b.indices), (a.data, b.data)):
        np.testing.assert_array_equal(x, y)


def test_binary_input_exponent_without_l1_stays_binary():
    # 1^e = 1: an input exponent without the l1 norm leaves binary input binary
    # (the core's `binary` flag for the score rules), the same scores as without it.
    m = random_csr(80, 30, density=0.1).tocsr()
    kw = {"binary": True, "show_progress": False}
    a = sim.s_plus(m, input_row_exponent=0.5, input_neighbor_exponent=2.0, **kw)
    b = sim.s_plus(m, **kw)
    for x, y in ((a.indptr, b.indptr), (a.indices, b.indices), (a.data, b.data)):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("name", ["p3alpha", "rp3beta"])
def test_binary_keeps_random_walk_normalization(name):
    # Regression: binary=True was applied after the l1 normalization and erased it
    from similaripy.normalization import binarize

    m = random_csr(80, 30, density=0.1).tocsr()
    f = getattr(sim, name)
    out = f(m, k=10, binary=True, show_progress=False)
    np.testing.assert_allclose(out.toarray(), f(binarize(m), k=10, show_progress=False).toarray(), rtol=1e-6)
    assert not np.allclose(out.toarray(), sim.dot_product(m, k=10, binary=True, show_progress=False).toarray())


# ---- Signed input: only positive scores >= threshold are results ----


def _drop_cancellation_noise(out, scores, eps=1e-6):
    """
    Exactly cancelled pairs (reference 0) may come back as float noise (~1e-8):
    cosine and rp3beta run as a dot product of pre-scaled inputs (core `similarity/scale.rs`),
    whose rounding doesn't cancel exactly. Drop results below eps whose
    reference is ~0 too; any other result is left to `_check_scores`.
    """
    out = out.tocsr(copy=True)
    rows = np.repeat(np.arange(out.shape[0]), np.diff(out.indptr))
    noise = (out.data < eps) & (np.abs(scores[rows, out.indices]) < eps)
    out.data[noise] = 0
    out.eliminate_zeros()
    return out


def _signed_matrix(seed=0, integer=True):
    """60 x 40, ~15% dense, values in -3..3 (exact f32 dot products) or standard normal."""
    rng = np.random.default_rng(seed)
    m = sp.random_array((60, 40), density=0.15, format="csr", dtype=np.float32, rng=rng)
    m.data = (rng.integers(-3, 4, m.nnz) if integer else rng.standard_normal(m.nnz)).astype(np.float32)
    m.eliminate_zeros()
    return m


_SIGNED_CASES = [
    ("dot_product", {}),
    ("cosine", {}),
    ("cosine", {"shrink": 2}),
    ("cosine", {"shrink": 2, "shrink_type": "additive"}),
    ("asymmetric_cosine", {"alpha": 0.2}),
    ("jaccard", {}),
    ("dice", {}),
    ("tversky", {"alpha": 0.3, "beta": 0.7}),
    ("tversky", {"alpha": 0.8, "beta": 0.6}),
    (
        "s_plus",
        {
            "tversky_weight": 0.5,
            "cosine_weight": 0.5,
            "popularity_weight": 1,
            "popularity_row_exponent": 0.3,
            "popularity_neighbor_exponent": 0.4,
        },
    ),
]


@pytest.mark.parametrize("name, kw", _SIGNED_CASES)
@pytest.mark.parametrize("block_size", [None, 8])
@pytest.mark.parametrize("k, threshold", [(5, 0.0), (60, 0.0), (60, 0.25)])  # 0.25: exact in f32 and f64
def test_signed_input_matches_dense_reference(name, kw, block_size, k, threshold):
    m = _signed_matrix()
    scores = _dense_scores(m, name, kw)
    A = m.toarray()
    assert (scores < 0).any() and ((np.abs(A) @ np.abs(A).T > 0) & (A @ A.T == 0)).any()  # cancelled pairs
    out = getattr(sim, name)(m, k=k, threshold=threshold, block_size=block_size, show_progress=False, **kw)
    if name in ("cosine", "asymmetric_cosine") and (not kw.get("shrink") or kw.get("shrink_type") == "additive"):
        out = _drop_cancellation_noise(out, scores)  # product form only (core `scale::product_form`)
    _check_scores(out, scores, k, threshold)


@pytest.mark.parametrize("name, kw", _SIGNED_CASES)
def test_signed_float_input_matches_dense_reference(name, kw):
    m = _signed_matrix(seed=1, integer=False)
    out = getattr(sim, name)(m, k=5, show_progress=False, **kw)
    _check_scores(out, _dense_scores(m, name, kw), 5, 0.0)


@pytest.mark.parametrize(
    "name, kw",
    [
        ("p3alpha", {"alpha": 0.8}),
        ("rp3beta", {"alpha": 0.8, "beta": 0.6}),
        # the input step under tversky + cosine: sign(x) |x|^e after the l1 norm by sum |x|
        (
            "s_plus",
            {
                "input_row_norm": "l1",
                "input_neighbor_norm": "l1",
                "input_row_exponent": 0.5,
                "input_neighbor_exponent": 0.5,
            },
        ),
    ],
)
@pytest.mark.parametrize("block_size", [None, 8])
@pytest.mark.parametrize("k", [5, 60])
@pytest.mark.parametrize("integer", [True, False])
def test_signed_random_walk_matches_dense_reference(name, kw, block_size, k, integer):
    # threshold 1e-4: well below the scores (~1e-2), above f32 residues of cancelled sums
    m = _signed_matrix(integer=integer)
    scores = _dense_scores(m, name, kw)
    assert (scores < -1e-4).any()
    out = getattr(sim, name)(m, k=k, threshold=1e-4, block_size=block_size, show_progress=False, **kw)
    _check_scores(out, scores, k, 1e-4)


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_rp3beta_popularity_on_summed_duplicates(fmt):
    # (3, -1) duplicates are one entry of 2 (pop 2), not |3| + |-1| = 4
    m = _signed_matrix()
    coo = m.tocoo()
    i = np.flatnonzero(coo.data > 0)[0]
    rows = np.append(coo.row, coo.row[i])
    cols = np.append(coo.col, coo.col[i])
    vals = np.append(coo.data, np.float32(-1))
    vals[i] += 1  # the pair sums to the original value
    if fmt == "coo":
        dup = sp.coo_array((vals, (rows, cols)), shape=m.shape)
    else:  # non-canonical CSR: the duplicate last in its row
        dup = raw_csr(rows, cols, vals, m.shape)
    before = dup.data.copy()
    np.testing.assert_array_equal(
        sim.rp3beta(dup, beta=0.6, show_progress=False).toarray(),
        sim.rp3beta(m, beta=0.6, show_progress=False).toarray(),
    )
    np.testing.assert_array_equal(dup.data, before)  # caller's matrix untouched


def test_signed_row_with_only_negative_scores_is_empty():
    m = sp.csr_array(np.array([[1, -1], [-1, 1], [1, 1]], dtype=np.float32))
    out = sim.dot_product(m, -m.T, k=3, show_progress=False)
    # row 0 . -row 0 = -2, row 0 . -row 1 = 2, row 0 . -row 2 = 0 (cancelled): only column 1
    np.testing.assert_array_equal(out.toarray(), [[0, 2, 0], [2, 0, 0], [0, 0, 0]])


# The weights each function passed to s_plus before they moved to the Rust
# presets (`_core.preset`): the presets must keep them.
_OLD_WEIGHTS = {
    ("dot_product", ()): {},
    ("cosine", ()): {"cosine_weight": 1, "cosine_row_exponent": 0.5, "cosine_neighbor_exponent": 0.5},
    ("asymmetric_cosine", (0.5,)): {"cosine_weight": 1, "cosine_row_exponent": 0.5, "cosine_neighbor_exponent": 0.5},
    ("asymmetric_cosine", (0.25,)): {"cosine_weight": 1, "cosine_row_exponent": 0.25, "cosine_neighbor_exponent": 0.75},
    ("tversky", (0.3, 0.7)): {"tversky_weight": 1, "tversky_alpha": 0.3, "tversky_beta": 0.7},
    ("jaccard", ()): {"tversky_weight": 1, "tversky_alpha": 1, "tversky_beta": 1},
    ("dice", ()): {"tversky_weight": 1, "tversky_alpha": 0.5, "tversky_beta": 0.5},
    ("p3alpha", (0.8,)): {
        "input_row_norm": "l1",
        "input_neighbor_norm": "l1",
        "input_row_exponent": 0.8,
        "input_neighbor_exponent": 0.8,
    },
    ("rp3beta", (0.8, 0.6)): {
        "popularity_weight": 1,
        "popularity_row": "sum",
        "popularity_neighbor": "sum",
        "popularity_row_exponent": 0,
        "popularity_neighbor_exponent": 0.6,
        "input_row_norm": "l1",
        "input_neighbor_norm": "l1",
        "input_row_exponent": 0.8,
        "input_neighbor_exponent": 0.8,
    },
}
# s_plus's own defaults (a dot product): what a preset sets where the old call set nothing
_S_PLUS_DEFAULTS = {
    "tversky_weight": 0, "cosine_weight": 0, "popularity_weight": 0, "tversky_alpha": 1, "tversky_beta": 1,
    "cosine_row_exponent": 0.5, "cosine_neighbor_exponent": 0.5, "popularity_row": "none", "popularity_neighbor": "none",
    "popularity_row_exponent": 0, "popularity_neighbor_exponent": 0, "input_row_norm": "none",
    "input_neighbor_norm": "none", "input_row_exponent": 1, "input_neighbor_exponent": 1,
}  # fmt: skip


@pytest.mark.parametrize(("name", "args"), list(_OLD_WEIGHTS))
def test_presets_keep_the_old_weights(name, args):
    want = _S_PLUS_DEFAULTS | _OLD_WEIGHTS[(name, args)]
    got = sim._core.preset(name, *args)
    assert got.keys() == want.keys()
    for key, value in want.items():  # equal as float32: the kernel's precision
        same = got[key] == value if isinstance(value, str) else np.float32(got[key]) == np.float32(value)
        assert same, (key, got[key], value)


def test_s_plus_defaults_are_the_rust_preset():
    defaults = inspect.signature(sim.s_plus).parameters
    for key, value in sim._core.preset("s_plus").items():
        want = defaults[key].default
        assert value == (want if isinstance(want, str) else np.float32(want)), key


def test_preset_returns_the_callers_values_only_where_it_uses_them():
    # 1e-50 rounds to float32 0, like the constant weights: only tversky_alpha is alpha
    alpha, beta = 1e-50, -1
    got = sim._core.preset("tversky", alpha, beta)
    assert got["tversky_alpha"] is alpha and got["tversky_beta"] is beta
    assert all(type(got[k]) is float and got[k] == 0 for k in ("cosine_weight", "popularity_weight"))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda m: sim.tversky(m, alpha=-0.1), r"tversky_alpha \(tversky alpha\) must be finite and >= 0, got -0.1$"),
        (lambda m: sim.tversky(m, beta=-1), r"tversky_beta \(tversky beta\) must be finite and >= 0, got -1$"),
        (lambda m: sim.rp3beta(m, beta=-0.3), r"\(rp3beta beta\) must be finite and >= 0, got -0.3$"),
    ],
)
def test_preset_arguments_reported_as_passed(call, message):
    # The preset hands back the caller's own alpha / beta, not their float32 rounding.
    m = sp.csr_array(np.eye(3, dtype=np.float32))
    with pytest.raises(ValueError, match=message):
        call(m)
