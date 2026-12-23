"""Serving engine: `SparseKNN` against a dense float64 reference."""

import inspect
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from _helpers import raw_csr, same_answer, same_answer_set

import similaripy as sim
from similaripy import _core
from similaripy.preprocessing import interactions_to_urm
from similaripy.serving import SparseKNN


def _S(n, signed, seed, density=0.3):
    """Small-integer S (exact sums in float32); the last two items have no
    column, item 0 has neither a row nor a column (dropped at build)."""
    rng = np.random.default_rng(seed)
    S = sp.random_array((n, n), density=density, rng=rng, format="csr", dtype=np.float64)
    S.data = np.round(S.data * 3 + 1)
    if signed:
        S.data *= rng.choice([-1, 1], size=S.nnz)
    keep = np.ones(n)
    keep[[0, n - 2, n - 1]] = 0
    S = sp.csr_array(S.multiply(keep))  # columns
    S = sp.csr_array(sp.diags_array(np.r_[0.0, np.ones(n - 1)]) @ S)  # row 0
    S.eliminate_zeros()
    return S


def _reference(S, ext, history, weights, k, exclude_history, include=None, exclude=None):
    """Top-k of score = h @ S (> 0), ties: more column entries, then lower column."""
    n = S.shape[0]
    D = S.toarray()
    counts = np.bincount(S.indices, minlength=n)
    pos = {e: i for i, e in enumerate(ext)}
    h = np.zeros(n)
    for j, e in enumerate(history):
        if e in pos:
            h[pos[e]] += 1.0 if weights is None else weights[j]
    scores = h @ D
    keep = scores > 0
    if exclude_history:
        keep[[pos[e] for e in history if e in pos]] = False
    if include is not None:
        keep &= np.isin(ext, include)
    if exclude is not None:
        keep &= ~np.isin(ext, exclude)
    cols = np.flatnonzero(keep)
    order = np.lexsort((cols, -counts[cols], -scores[cols]))[:k]
    return ext[cols[order]], scores[cols[order]]


def _same_parts(rec, want, n=None):
    """`rec`'s model parts == `want`'s (a model or its parts), the first `n`."""
    want = want._model.parts() if isinstance(want, SparseKNN) else want
    for a, b in zip(rec._model.parts()[:-1][:n], want[:-1][:n]):  # not the views: list_views()
        assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("n", [40, 150])  # 150: bitsets past one word
def test_matches_dense_reference(signed, external, n):
    S = _S(n, signed, seed=7, density=0.3 if n < 100 else 0.08)
    rng = np.random.default_rng(1)
    ext = np.arange(n)
    if external:  # random ids plus the int64 edge keys as real items
        ext = rng.choice(10**12, size=n, replace=False).astype(np.int64)
        ext[1:4] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max, -1]
    rec = SparseKNN(S, ids=ext if external else None)
    assert np.array_equal(rec.ids, ext)  # item 0 (no similarities) still listed
    unknown = -5 if external else n + 3
    for trial in range(30):
        hist = rng.choice(ext, size=rng.integers(0, 8))
        hist = np.append(hist, hist[:1])  # a duplicate
        hist = np.append(hist, [ext[0], unknown])  # no similarities + unknown: ignored
        weights = rng.integers(1, 4, size=hist.size).astype(np.float64) if trial % 2 else None
        include = np.r_[rng.choice(ext, size=n // 2, replace=False), unknown] if trial % 3 == 0 else None
        exclude = np.r_[rng.choice(ext, size=n // 5, replace=False), unknown] if trial % 4 == 0 else None
        k = int(rng.integers(0, n + 3))
        for exclude_history in (True, False):
            opts = {"k": k, "exclude_history": exclude_history, "exclude_ids": exclude}
            got = rec.recommend(hist, weights=weights, include_ids=include, **opts)
            want = _reference(S, ext, hist, weights, k, exclude_history, include, exclude)
            np.testing.assert_array_equal(got[0], want[0])
            np.testing.assert_allclose(got[1], want[1], rtol=1e-6)
            unsorted = rec.recommend(hist, weights=weights, include_ids=include, sorted=False, **opts)
            assert sorted(zip(unsorted[0], unsorted[1].view(np.int32))) == sorted(zip(got[0], got[1].view(np.int32)))
            if include is not None:  # trimmed S == a view == the per-call include (small integers under the head: bits)
                trimmed = SparseKNN(S, ids=ext if external else None, candidate_ids=include)
                assert same_answer(trimmed.recommend(hist, weights=weights, **opts), got)
                rec.set_view("inc", include, kind="include")
                assert same_answer(rec.recommend(hist, weights=weights, views=["inc"], **opts), got)
            if exclude is not None:  # an exclude view == the per-call exclude
                rec.set_view("exc", exclude, kind="exclude")
                opts["exclude_ids"] = None
                assert same_answer(
                    rec.recommend(hist, weights=weights, include_ids=include, views=["exc"], **opts), got
                )


def test_default_path_and_dtypes():
    rec = SparseKNN(_S(30, False, seed=3))
    ids, scores = rec.recommend([5, 6, 7], k=5)
    assert ids.dtype == np.int64 and scores.dtype == np.float32
    assert np.all(np.diff(scores) <= 0)
    assert not np.isin(ids, [5, 6, 7]).any()
    assert rec.recommend([], k=5)[0].size == 0
    assert rec.recommend([5], k=0)[0].size == 0
    assert 0 < rec.recommend([5, 6], k=2**62)[0].size < 30  # huge k clamped


def test_keyword_only_options():
    rec = SparseKNN(_S(30, False, seed=3))
    with pytest.raises(TypeError):
        rec.recommend([5, 6], None, 5)  # weights, k: by name
    with pytest.raises(TypeError):
        rec.recommend_batch([[5]], None, 5)
    with pytest.raises(TypeError):
        SparseKNN(_S(30, False, seed=3), np.arange(30))


def test_defaults_match_the_core():
    # k, exclude_history, sorted: the signatures' literals == the Rust core's
    # RecommendOptions::default(), its Request::default() (the server reads
    # that one: config.rs test, D-A2-3).
    for f in (SparseKNN.recommend, SparseKNN.recommend_batch):
        p = inspect.signature(f).parameters
        got = (p["k"].default, p["exclude_history"].default, p["sorted"].default)
        assert got == _core.REQUEST_DEFAULTS, f.__name__


def test_same_numbers_as_the_rust_crate():
    """The core README's workflow: `crates/similaripy-core/tests/knn.rs::same_numbers_as_python` asserts these numbers."""
    users = [10, 10, 20, 20, 30, 30, 40, 40, 40, 50, 50, 60, 60, 70, 70]
    items = [101, 102, 103, 105, 101, 103, 101, 102, 104, 102, 105, 104, 105, 103, 104]
    urm, _, item_ids = interactions_to_urm(users, items)
    S = sim.cosine(sim.normalization.bm25(urm).T, k=50, show_progress=False)
    model = SparseKNN(S.T, ids=item_ids)
    history = [101, 104]
    for weights, expected in [(None, [0.888391, 0.702886, 0.351443]), ([2.0, 0.5], [1.388391, 0.878607, 0.175721])]:
        ids, scores = model.recommend(history, weights=weights, k=3)
        assert ids.tolist() == [102, 103, 105]
        np.testing.assert_allclose(scores, expected, atol=1e-5)
    model.set_view("in-stock", [102, 103], kind="include")
    assert model.recommend(history, k=3, views=["in-stock"])[0].tolist() == [102, 103]
    np.testing.assert_allclose(model.score(history, [102, 103, 999]), [0.888391, 0.702886, 0.0], atol=1e-5)


def test_ids_property():
    S = _S(20, False, seed=2)
    assert np.array_equal(SparseKNN(S).ids, np.arange(20))
    rec = SparseKNN(S, ids=np.arange(100, 120))
    ids = rec.ids
    assert np.array_equal(ids, np.arange(100, 120)) and ids.dtype == np.int64
    with pytest.raises(ValueError):
        ids[0] = 5  # read-only


def test_unknown_ids_are_ignored():
    # 100 has no similarities (dropped internally), 7 is no item: both ignored, never an error
    rec = SparseKNN(_S(20, False, seed=2), ids=np.arange(100, 120))
    # (in a history, an exclude and a view: test_matches_dense_reference)
    assert same_answer(rec.recommend([105], include_ids=[7, 100], k=3), rec.recommend([105], include_ids=[], k=3))
    assert rec.recommend([105], include_ids=[], k=3)[0].size == 0


def test_float_bits_independent_of_order_and_duplicates():
    rng = np.random.default_rng(0)
    rec = SparseKNN(sp.random_array((200, 200), density=0.1, rng=rng, format="csr"))
    hist = rng.choice(200, size=30, replace=False)
    ids, scores = rec.recommend(hist, k=20)
    for other in (
        rec.recommend(hist[::-1], k=20),
        rec.recommend(np.concatenate([hist, hist[:5]]), weights=np.r_[np.full(30, 1.0), np.zeros(5)], k=20),
    ):
        assert same_answer(other, (ids, scores))
    w = np.ones(30)
    w[0] = 2.0  # [a, a] == [a] with weight 2.0
    assert same_answer(rec.recommend(np.r_[hist, hist[:1]], k=20), rec.recommend(hist, weights=w, k=20))


@pytest.mark.parametrize("block", [7, None])
def test_batch_matches_single_bits(block):
    rng = np.random.default_rng(4)
    S = sp.random_array((300, 300), density=0.05, rng=rng, format="csr")
    ext = rng.choice(10**9, size=300, replace=False)
    rec = SparseKNN(S, ids=ext, block_size=block)
    one_block = SparseKNN(S, ids=ext, block_size=None)
    users = 50
    hists = [rng.choice(ext, size=rng.integers(0, 15)) for _ in range(users)]
    hists[3] = np.r_[hists[3], -7]  # an unknown id
    weights = [None if u % 5 == 0 else rng.random(len(h)) * 3 for u, h in enumerate(hists)]
    weights[1] = np.zeros(len(hists[1]))  # zero weights: still history (seen)
    # include / exclude: one list for every user (one mask per batch), unknown ids ignored
    include = np.r_[rng.choice(ext, 150, replace=False), -5]
    exclude = list(rng.choice(ext, 30, replace=False)) + [-6]
    few = rng.choice(ext, 5, replace=False)
    for opts in (
        {},
        {"weights": weights},
        {"include_ids": include, "exclude_ids": exclude, "weights": weights},
        {"exclude_ids": exclude},
        {"include_ids": []},
        {"include_ids": few, "k": 50},  # k above what the include allows
        {"include_ids": include, "sorted": False, "exclude_history": False},
    ):
        opts = {"k": 10, **opts}
        got_ids, got_scores = rec.recommend_batch(hists, num_threads=2, **opts)
        assert len(got_ids) == len(got_scores) == users
        for u in range(users):
            single = {key: (v[u] if key == "weights" else v) for key, v in opts.items()}
            want = rec.recommend(hists[u], **single)
            assert (same_answer if opts.get("sorted", True) else same_answer_set)((got_ids[u], got_scores[u]), want)
            if len(opts) == 1:  # blocking never changes bits
                assert same_answer(one_block.recommend(hists[u], k=10), want)
            if "include_ids" in opts:
                assert np.isin(got_ids[u], opts["include_ids"]).all()


def test_batch_from_a_user_item_matrix():
    """The docs' recipe: URM rows -> histories; the same as dot_product(URM, S)."""
    import similaripy as sim

    rng = np.random.default_rng(6)
    URM = sp.random_array((40, 60), density=0.1, rng=rng, format="csr")
    S = sim.cosine(URM.T, k=20)
    item_ids = rng.choice(10**6, size=60, replace=False)
    rec = SparseKNN(S, ids=item_ids)
    histories = np.split(item_ids[URM.indices], URM.indptr[1:-1])
    weights = np.split(URM.data, URM.indptr[1:-1])
    ids, scores = rec.recommend_batch(histories, weights=weights, k=5)
    D = sim.dot_product(URM, S, k=5, exclude_neighbors=URM)
    for u in range(40):
        row = D[[u]]
        assert set(ids[u]) == set(item_ids[row.indices])
        np.testing.assert_allclose(np.sort(scores[u]), np.sort(row.data), rtol=1e-5)


def test_views_by_name_and_per_call():
    S = _S(60, False, seed=12)
    rec = SparseKNN(S)
    hist = [5, 6, 7, 8]
    full = list(rec.recommend(hist, k=60, exclude_history=False)[0])

    def top(**kw):
        return list(rec.recommend(hist, k=60, exclude_history=False, **kw)[0])

    a, b = list(range(0, 60, 2)), list(range(0, 60, 3))
    rec.set_view("a", a, kind="include")
    # a view AND the per-call include, minus the per-call exclude
    assert top(views=["a"], include_ids=b, exclude_ids=[12]) == [i for i in full if i % 6 == 0 and i != 12]
    # an exclude view: every item but its own
    rec.set_view("b", b, kind="exclude")
    assert top(views=["b"]) == [i for i in full if i % 3]
    # several views AND: a country, its blocked item, a package
    rec.set_view("country", range(30), kind="include")
    rec.set_view("blocked", [4, 12], kind="exclude")
    rec.set_view("package", range(10, 60, 2), kind="include")
    assert top(views=["country", "blocked", "package"]) == [i for i in full if 10 <= i < 30 and i % 2 == 0 and i != 12]
    assert top(views=["country", "blocked"]) == [i for i in full if i < 30 and i not in (4, 12)]
    assert top() == full  # no views named: every item
    # a change is seen by the next call
    rec.update_view("blocked", add=[14], remove=[12])
    assert top(views=["country", "blocked", "package"]) == [i for i in full if 10 <= i < 30 and i % 2 == 0 and i != 14]
    # candidate_ids trims for good: a view can't widen past it
    trimmed = SparseKNN(S, candidate_ids=a)
    trimmed.set_view("all", range(60), kind="include")
    assert set(trimmed.recommend(hist, k=60, exclude_history=False, views=["all"])[0]) <= set(a)
    # only unknown ids: an include view lets nothing through, an exclude view everything
    assert rec.set_view("none", [100, -1], kind="include")["allowed"] == 0
    assert top(views=["none"]) == []
    rec.set_view("none", [100, -1], kind="exclude")
    assert top(views=["none"]) == full


def test_views_per_call():
    # views= ANDs views: the same items and score bits as one view of the combination
    S = _S(60, False, seed=13)
    rec = SparseKNN(S)
    hists = [[5, 6, 7, 8], [1, 2], []]
    rec.set_view("country", range(40), kind="include")
    rec.set_view("package", range(0, 60, 2), kind="include")
    rec.set_view("stock", [10], kind="exclude")
    rec.set_view("c-p", range(0, 40, 2), kind="include")
    rec.set_view("c-p-s", [i for i in range(0, 40, 2) if i != 10], kind="include")
    for views, same in (
        (["country"], ["country"]),  # 1 mask
        (["country", "package"], ["c-p"]),  # 2 masks
        (["country", "package", "stock"], ["c-p-s"]),  # 3: one test per mask
    ):
        for h in hists:
            got = rec.recommend(h, k=60, include_ids=range(30), views=views)
            want = rec.recommend(h, k=60, include_ids=range(30), views=same)
            assert same_answer(got, want)
        ids, scores = rec.recommend_batch(hists, k=60, views=views)
        for u, h in enumerate(hists):
            assert same_answer((ids[u], scores[u]), rec.recommend(h, k=60, views=same))
        items = list(range(60))
        np.testing.assert_array_equal(rec.score(hists[0], items, views=views), rec.score(hists[0], items, views=same))
        got_b = rec.score_batch(hists, [items] * 3, views=views)
        for got, want in zip(got_b, rec.score_batch(hists, [items] * 3, views=same)):
            np.testing.assert_array_equal(got, want)


def test_views_validation():
    rec = SparseKNN(_S(10, False, seed=2))
    rec.set_view("v", [1], kind="exclude")
    for bad in ("v", b"v", [1], ["v", None], 5):
        with pytest.raises(TypeError, match="views"):
            rec.recommend([1], views=bad)
    calls = (
        lambda vs: rec.recommend([1], views=vs),
        lambda vs: rec.recommend_batch([[1]], views=vs),
        lambda vs: rec.score([1], [2], views=vs),
        lambda vs: rec.score_batch([[1]], [[2]], views=vs),
    )
    for call in calls:
        with pytest.raises(ValueError, match="views"):
            call(["v"] * 9)
        with pytest.raises(ValueError, match="no view named"):
            call(["w"])
        with pytest.raises(ValueError, match="no view named"):
            call(["Not a name"])
        call(["v"] * 8)
        call([])
    # any iterable, read once (a generator isn't consumed by the type check)
    full = rec.recommend([1, 2], k=10, exclude_history=False)[0]
    got = rec.recommend([1, 2], k=10, exclude_history=False, views=(x for x in ["v"]))[0]
    assert 1 not in got and list(got) == [i for i in full if i != 1]


def _micros(modified):
    """A record's `modified` as an int (the text compares as the time does)."""
    return int(np.datetime64(modified.rstrip("Z"), "us").astype(np.int64))


def test_view_changes_records_and_versions():
    ext = np.arange(100, 130)
    rec = SparseKNN(_S(30, False, seed=3), ids=ext)  # 100: dropped; 128, 129: no column
    assert rec.list_views() == []
    r1 = rec.set_view("stock", [101, 102, 102, 5], kind="include")
    assert {k: r1[k] for k in ("name", "kind", "version", "known", "allowed", "given", "unknown")} == {
        "name": "stock",
        "kind": "include",
        "version": 1,
        "known": 2,
        "allowed": 2,
        "given": 4,  # as passed: the duplicate counted
        "unknown": 1,
    }
    assert len(r1["modified"]) == 27 and r1["modified"].endswith("Z")  # 2026-12-03T10:07:03.123456Z
    # no change, no new version: the same kind and known ids (unknown ids aside), empty updates, ids already in
    for same in (
        lambda: rec.set_view("stock", [102, 101, 7], kind="include"),
        lambda: rec.update_view("stock"),
        lambda: rec.update_view("stock", add=[], remove=[]),
        lambda: rec.update_view("stock", add=[101], remove=[103, 5]),
    ):
        r = same()
        assert (r["version"], r["modified"]) == (1, r1["modified"])
    assert rec.update_view("stock", add=[5], remove=[6])["unknown"] == 2
    # a change: version + 1, a later modified
    r2 = rec.update_view("stock", add=[103], remove=[101])
    assert r2["version"] == 2 and r2["known"] == 2 and _micros(r2["modified"]) > _micros(r1["modified"])
    assert rec.get_view("stock")["ids"].tolist() == [102, 103]
    r3 = rec.set_view("stock", [102, 103], kind="exclude")  # the same ids, the other kind: a change
    assert r3["version"] == 3 and r3["allowed"] == 25  # 27 recommendable items
    assert [r["name"] for r in rec.list_views()] == ["stock"]
    assert rec.list_views()[0] == {k: v for k, v in r3.items() if k not in ("given", "unknown")}
    # delete, then create again: version 1, modified still later than any before
    rec.delete_view("stock")
    assert rec.list_views() == []
    r4 = rec.set_view("stock", [102], kind="include")
    assert r4["version"] == 1 and _micros(r4["modified"]) > _micros(r3["modified"])
    # list by name; get_view = set_view's arguments (copy a view)
    rec.set_view("blocked", [129, 120, 999], kind="exclude")
    assert [r["name"] for r in rec.list_views()] == ["blocked", "stock"]
    got = rec.get_view("blocked")
    assert got["kind"] == "exclude" and got["ids"].tolist() == [120, 129] and got["ids"].dtype == np.int64
    copy = rec.set_view("copy", **got)
    assert (copy["kind"], copy["known"], copy["allowed"]) == ("exclude", 2, 26)  # 129 has no column
    assert same_answer(rec.recommend([110, 111], views=["copy"]), rec.recommend([110, 111], views=["blocked"]))


def test_view_changes_errors():
    rec = SparseKNN(_S(10, False, seed=3))
    rec.set_view("v", [1], kind="include")
    for name in ("", "V", "a:b", "a" * 65, "é"):
        for call in (
            lambda n: rec.set_view(n, [1], kind="include"),
            lambda n: rec.update_view(n, add=[1]),
            rec.delete_view,
            rec.get_view,
        ):
            with pytest.raises(ValueError, match="view name"):
                call(name)
    rec.set_view("a" * 64, [1], kind="include")  # the longest name
    for call in (lambda: rec.update_view("w", add=[1]), lambda: rec.update_view("w"), lambda: rec.delete_view("w")):
        with pytest.raises(ValueError, match="no view named"):
            call()
    with pytest.raises(ValueError, match="no view named"):
        rec.get_view("w")
    with pytest.raises(ValueError, match="in both"):
        rec.update_view("v", add=[2, 3], remove=[3])
    with pytest.raises(ValueError, match="kind"):
        rec.set_view("v", [1], kind="both")
    # the two calls' keywords differ on purpose: one typed for the other is an error
    with pytest.raises(TypeError, match="kind"):
        rec.set_view("v", [1])
    with pytest.raises(TypeError):
        rec.update_view("v", [1])
    with pytest.raises(TypeError):
        rec.set_view("v", add=[1])
    with pytest.raises(TypeError):
        rec.set_view("v", [1.5], kind="include")
    with pytest.raises(TypeError):
        rec.update_view("v", add=[1.5])
    assert rec.list_views()[1]["version"] == 1  # "v": no failed call changed it


def test_block_size_validation():
    S = _S(10, False, seed=1)
    for ok in ("auto", None, 1, 1000):
        SparseKNN(S, block_size=ok)
    for bad in (0, -1, "big", 1.5, True):
        with pytest.raises(ValueError, match="block_size"):
            SparseKNN(S, block_size=bad)


def test_layout_validation():
    S = _S(10, False, seed=1)
    for ok in ("auto", "clustered", "popularity", "original"):
        SparseKNN(S, layout=ok)
    for bad in ("fast", "Auto", None, 1):
        with pytest.raises((ValueError, TypeError), match="layout"):
            SparseKNN(S, layout=bad)
    with pytest.raises(ValueError, match="^layout"):  # checked before block_size
        SparseKNN(S, layout="fast", block_size=0)


def test_layouts_same_scores_ties_by_internal_order(tmp_path):
    """Past the clustered head (16384 items): every order gives the same
    scores; ties go to the lower internal id (the documented tie rule). A
    trimmed model (`candidate_ids`) is ordered after the trim: its
    candidates with a column take the first internal ids (`n_active`), and it
    answers as the full S with the candidates as include (D116). A clustered
    tail survives pickle and save/load and doesn't depend on the threads."""
    n, k = 20_000, 50
    rng = np.random.default_rng(7)
    S = sp.random_array((n, n), density=4 / n, rng=rng, format="csr", dtype=np.float64)
    S.data = np.round(S.data * 3 + 1)  # small integers: exact sums in any order
    counts = np.bincount(S.indices, minlength=n)
    cand = rng.choice(n, size=n // 2, replace=False)
    hists = [rng.choice(n, size=30) for _ in range(20)]
    layout = {}
    for order in ("auto", "clustered", "popularity", "original"):
        for trim in (False, True):
            opts = {"layout": order, "candidate_ids": cand if trim else None}
            rec = SparseKNN(S, **opts)
            new_to_old = rec._model.parts()[3]
            if order == "clustered":
                rec.save_model(tmp_path / str(trim))
                for back in (pickle.loads(pickle.dumps(rec)), SparseKNN.load_model(tmp_path / str(trim))):
                    _same_parts(rec, back)
                assert np.array_equal(SparseKNN(S, **opts, num_threads=1)._model.parts()[3], new_to_old)
            if trim:
                n_cand = np.count_nonzero(counts[cand])
                assert (rec.n_ids, rec.n_recommendable) == (S.shape[0], n_cand)
                assert set(new_to_old[:n_cand]) == set(cand[counts[cand] > 0])
            else:
                layout[order] = new_to_old
            internal = np.full(n, -1)
            internal[new_to_old] = np.arange(len(new_to_old))
            for h in hists:
                scores = np.asarray(S[h].sum(axis=0)).ravel()
                keep = scores > 0
                keep[h] = False
                if trim:
                    keep &= np.isin(np.arange(n), cand)
                cols = np.flatnonzero(keep)
                best = cols[np.lexsort((internal[cols], -scores[cols]))[:k]]
                assert same_answer(rec.recommend(h, k=k), (best, scores[best].astype(np.float32))), (order, trim)
    pop, orig = layout["popularity"], layout["original"]
    assert np.all(np.diff(counts[pop]) <= 0)
    n_col = np.count_nonzero(counts)  # 'original': S's order, items with no column last
    assert np.all(counts[orig[:n_col]] > 0) and np.all(np.diff(orig[:n_col]) > 0) and np.all(np.diff(orig[n_col:]) > 0)
    assert np.array_equal(layout["auto"], layout["clustered"])
    assert np.array_equal(layout["clustered"][:16384], pop[:16384])
    assert not np.array_equal(layout["clustered"], pop)


def test_pickle_round_trip_keeps_layout_and_views():
    rng = np.random.default_rng(5)
    S = _S(80, True, seed=5)
    ext = rng.choice(10**9, size=80, replace=False)
    rec = SparseKNN(S, ids=ext, candidate_ids=ext[5:70], block_size=None)
    rec.set_view("stock", ext[10:60], kind="include")
    rec.update_view("stock", remove=ext[[10, 11]])
    rec.set_view("blocked", ext[[20, 21, 75]], kind="exclude")
    back = pickle.loads(pickle.dumps(rec))
    assert np.array_equal(back.ids, ext) and back._model.parts()[-2] is None  # block size as given
    assert back.list_views() == rec.list_views()  # versions and modified kept
    for _ in range(20):
        hist = rng.choice(ext, size=6)
        for views in (None, ["stock"], ["stock", "blocked"]):
            assert same_answer(rec.recommend(hist, k=15, views=views), back.recommend(hist, k=15, views=views))
    # a copy: changes on one don't reach the other; the copy's next change is later than the original's last
    last = max(_micros(r["modified"]) for r in rec.list_views())
    r = back.update_view("stock", add=ext[[10]])
    assert r["version"] == 3 and _micros(r["modified"]) > last
    assert rec.list_views()[1]["version"] == 2
    back.delete_view("blocked")
    assert [r["name"] for r in rec.list_views()] == ["blocked", "stock"]
    assert pickle.loads(pickle.dumps(SparseKNN(S))).list_views() == []


def test_repr():
    S = sp.csr_array(np.array([[0, 1, 2], [3, 0, 0], [0, 0, 4]], dtype=np.float32))
    rec = SparseKNN(S, ids=[10, 11, 12], candidate_ids=[10, 12], block_size=None)
    rec.set_view("v", [10], kind="include")
    # column 1 dropped by candidate_ids: S keeps the entries 2, 3, 4
    assert repr(rec) == "SparseKNN(ids=3, recommendable=2, nnz=3, views=1, block_size=None)"
    assert repr(SparseKNN(S, block_size=64)) == "SparseKNN(ids=3, recommendable=3, nnz=4, views=0, block_size=64)"
    S[0, 2] = S[2, 2] = 0  # column 2 empty: nobody's neighbour, never recommended
    assert "recommendable=2," in repr(SparseKNN(S))
    assert repr(SparseKNN(S)).endswith("block_size='auto')")


def test_pickled_views_are_checked():
    rec = SparseKNN(_S(70, False, seed=4))
    rec.set_view("v", range(30), kind="include")
    func, (cls, fmt, *parts) = rec.__reduce__()
    ((name, kind, version, modified, bits),) = parts[-1]
    assert func(cls, fmt, *parts[:-1], [(name, kind, version, modified, bits)]).list_views() == rec.list_views()
    for bad in (
        ("Bad name", kind, version, modified, bits),
        (name, "both", version, modified, bits),
        (name, kind, 0, modified, bits),
        (name, kind, version, 2**63, bits),  # past year 9999
        (name, kind, version, modified, bits[:-1]),  # one word short
        (name, kind, version, modified, np.r_[bits, np.zeros(1, bits.dtype)]),  # one word long, uint64
    ):
        with pytest.raises(ValueError):
            func(cls, fmt, *parts[:-1], [bad])
    with pytest.raises(ValueError, match="twice"):
        func(cls, fmt, *parts[:-1], [(name, kind, version, modified, bits)] * 2)


def test_pickle_from_another_version_is_refused():
    func, (cls, fmt, *parts) = SparseKNN(_S(10, False, seed=1)).__reduce__()
    assert func(cls, fmt, *parts).ids.size == 10
    for other in (fmt + 1, parts[0]):  # a newer tag; an untagged tuple (indptr first)
        with pytest.raises(ValueError, match="another similaripy version"):
            func(cls, other, *parts)


def test_rejects_bad_input():
    S = _S(10, False, seed=1)
    with pytest.raises(ValueError, match="square"):
        SparseKNN(sp.random_array((3, 4), density=0.5, format="csr"))
    with pytest.raises(ValueError, match="unique"):
        SparseKNN(S, ids=np.zeros(10, dtype=np.int64))
    with pytest.raises(ValueError, match="one id per item"):
        SparseKNN(S, ids=np.arange(3))
    with pytest.raises(TypeError, match="integer ids"):
        SparseKNN(S, ids=np.arange(10.0))
    rec = SparseKNN(S)
    with pytest.raises(TypeError, match="integer ids"):
        rec.recommend([1.9])
    with pytest.raises(TypeError, match="integer ids"):
        rec.recommend([1], include_ids=[1.5])
    with pytest.raises(ValueError, match="finite"):
        rec.recommend([5, 6], weights=[1.0, np.nan])
    for call in (rec.recommend, lambda h, **kw: rec.score(h, [1], **kw)):  # single: no user index
        with pytest.raises(ValueError, match=r"len\(weights\) != len\(history\)$"):
            call([5, 6], weights=[1.0])
    with pytest.raises(ValueError, match="k must"):
        rec.recommend([5], k=-1)
    # batch: lists with one entry per user, weights aligned with each history
    with pytest.raises(TypeError, match="one entry per user"):
        rec.recommend_batch(np.array([[5, 6]]))
    # include / exclude: one list for every user, never per user
    for rule in ([[1], [2]], [None, [1]], ([1], np.array([2])), np.array([[1], [2]])):
        with pytest.raises(TypeError, match="one list of item ids for every history"):
            rec.recommend_batch([[5], [6]], include_ids=rule)
    with pytest.raises(TypeError, match="weight 0"):
        rec.recommend_batch([[5], [6]], exclude_ids=[[1]])
    # one flat list, whatever its elements: numpy scalars, 0-d arrays, a tuple, a range
    want = rec.recommend_batch([[5], [6]], include_ids=[1, 7])
    for rule in ([np.int64(1), np.int64(7)], [np.array(1), np.array(7)], (1, 7)):
        assert all(map(same_answer, zip(*rec.recommend_batch([[5], [6]], include_ids=rule)), zip(*want)))
    with pytest.raises(ValueError, match=r"len\(weights\) != len\(history\) for user 1"):
        rec.recommend_batch([[5, 6], [6]], weights=[[1.0, 2.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        rec.recommend_batch([[5]], weights=[[np.inf]])
    # common mistakes get a message naming the argument
    with pytest.raises(TypeError, match="sparse"):
        SparseKNN(S.toarray())
    with pytest.raises(ValueError, match="history must be 1-d, got a scalar"):
        rec.recommend(5)
    with pytest.raises(ValueError, match="weights must be 1-d, got a scalar"):
        rec.recommend([5], weights=1.0)
    with pytest.raises(ValueError, match=r"histories\[0\] must be 1-d, got a scalar"):
        rec.recommend_batch([5, 6])
    with pytest.raises(ValueError, match=r"weights\[0\] must be 1-d, got a scalar"):
        rec.recommend_batch([[5]], weights=[1.0])
    with pytest.raises(TypeError, match=r"histories\[1\] is None"):
        rec.recommend_batch([[5], None])


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("block", [7, None])
def test_score_dense_reference_recommend_bits_and_masks(external, block):
    n = 60
    S = _S(n, True, seed=21)
    rng = np.random.default_rng(2)
    ext = rng.choice(10**9, size=n, replace=False) if external else np.arange(n)
    rec = SparseKNN(S, ids=ext if external else None, block_size=block)
    D = S.toarray()
    pos = {e: i for i, e in enumerate(ext)}
    unknown = -5 if external else n + 3
    items = np.r_[ext[::-1], ext[5], unknown]  # every item, a duplicate, an unknown id
    for trial in range(20):
        hist = rng.choice(ext, size=rng.integers(0, 10))
        w = rng.integers(-2, 4, size=hist.size).astype(np.float64) if trial % 2 else None
        h = np.zeros(n)
        for j, e in enumerate(hist):
            h[pos[e]] += 1.0 if w is None else w[j]
        want = np.r_[(h @ D)[::-1], (h @ D)[5], 0.0]
        got = rec.score(hist, items, weights=w)
        assert got.dtype == np.float32 and got.shape == items.shape
        np.testing.assert_array_equal(got, want)  # small integers: exact, negatives and zeros kept
        top = rec.recommend(hist, weights=w, k=n, exclude_history=False)
        assert np.array_equal(rec.score(hist, top[0], weights=w).view(np.int32), top[1].view(np.int32))
        # availability holds (a view, a trimmed build): 0.0 outside it
        a = rng.choice(ext, size=n // 2, replace=False)
        rec.set_view("inc", a, kind="include")
        rec.set_view("exc", np.setdiff1d(ext, a), kind="exclude")
        trimmed = SparseKNN(S, ids=ext if external else None, candidate_ids=a)
        for got in (
            rec.score(hist, items, weights=w, views=["inc"]),
            rec.score(hist, items, weights=w, views=["exc"]),
            trimmed.score(hist, items, weights=w),
        ):
            np.testing.assert_array_equal(got, np.where(np.isin(items, a), want, 0.0))
    assert rec.score([], items).tolist() == [0.0] * items.size
    assert rec.score([ext[5]], []).size == 0


def test_score_batch_matches_single_bits():
    rng = np.random.default_rng(8)
    S = sp.random_array((300, 300), density=0.05, rng=rng, format="csr")
    ext = rng.choice(10**9, size=300, replace=False)
    rec = SparseKNN(S, ids=ext, block_size=7)
    rec.set_view("v", ext[:30], kind="exclude")
    users = 40
    hists = [rng.choice(ext, size=rng.integers(0, 15)) for _ in range(users)]
    items = [rng.choice(ext, size=rng.integers(0, 50)) for _ in range(users)]
    weights = [None if u % 5 == 0 else rng.random(len(h)) * 3 for u, h in enumerate(hists)]
    for w in (None, weights):
        got = rec.score_batch(hists, items, weights=w, views=["v"], num_threads=2)
        assert len(got) == users
        for u in range(users):
            want = rec.score(hists[u], items[u], weights=None if w is None else w[u], views=["v"])
            assert np.array_equal(got[u].view(np.int32), want.view(np.int32))
    assert rec.score_batch([], []) == []


def test_score_rejects_bad_input():
    rec = SparseKNN(_S(10, False, seed=1))
    with pytest.raises(TypeError, match="ids must be integer ids"):
        rec.score([5], [1.5])
    with pytest.raises(ValueError, match="len"):
        rec.score([5, 6], [1], weights=[1.0])
    with pytest.raises(ValueError, match="finite"):
        rec.score([5], [1], weights=[np.nan])
    with pytest.raises(TypeError):
        rec.score([5], [1], [1.0])  # weights: by name
    with pytest.raises(ValueError, match="ids must have one entry per user"):
        rec.score_batch([[5], [6]], [[1]])
    with pytest.raises(TypeError, match=r"ids\[1\] is None"):
        rec.score_batch([[5], [6]], [[1], None])
    with pytest.raises(ValueError, match=r"len\(weights\) != len\(history\) for user 0"):
        rec.score_batch([[5, 6]], [[1]], weights=[[1.0]])


def test_caller_arrays_unchanged():
    S = _S(20, True, seed=5)
    hists = [np.array([3, 4, 5]), np.array([6])]
    before = [S.data.copy(), S.indices.copy(), S.indptr.copy()] + [h.copy() for h in hists]
    rec = SparseKNN(S)
    rec.recommend_batch(hists, weights=[np.ones(3), None])
    rec.recommend(hists[0], include_ids=hists[1])
    after = [S.data, S.indices, S.indptr] + hists
    assert all(np.array_equal(x, y) for x, y in zip(before, after))


def test_any_input_form_same_model():
    """Duplicates, explicit zeros, unsorted rows, other formats and dtypes:
    the same model as the canonical float32 CSR, array for array."""
    S = _S(40, True, seed=9)
    want = SparseKNN(S)._model.parts()
    coo = S.tocoo()
    # each entry as two exact halves, shuffled, plus explicit zeros
    rows = np.concatenate([coo.row, coo.row, [0, 3]])
    cols = np.concatenate([coo.col, coo.col, [1, 2]])
    vals = np.concatenate([coo.data / 2, coo.data / 2, [0.0, 0.0]])
    p = np.random.default_rng(1).permutation(rows.size)
    raw = raw_csr(rows[p], cols[p], vals[p], S.shape)  # rows grouped, columns shuffled, duplicates kept
    assert not raw.has_canonical_format
    raw_coo = sp.coo_array((vals, (rows, cols)), shape=S.shape)
    for m in (raw, raw_coo, S.tocsc(), S.astype(np.float64), sp.csr_matrix(S)):
        _same_parts(SparseKNN(m), want, 5)


def test_int64_indptr_input_same_model(monkeypatch):
    """S past 2^31 - 1 entries comes with an int64 indptr (forced with a limit
    of 0, CSR and COO routes): the same model; its indptr is int64 either way."""
    from similaripy import _s_plus

    S = _S(40, True, seed=9)
    want = SparseKNN(S)._model.parts()
    assert want[0].dtype == np.int64
    monkeypatch.setattr(_s_plus, "_MAX_INT32_NNZ", 0)
    S64 = S.copy()
    S64.indptr, S64.indices = S.indptr.astype(np.int64), S.indices.astype(np.int64)
    for m in (S64, S.tocoo()):
        _same_parts(SparseKNN(m), want, 5)


@pytest.mark.parametrize("mapped", [False, True])
def test_concurrent_calls_identical(tmp_path, mapped):
    """One model shared by threads (scratch per OS thread, GIL released), built or mapped from disk."""
    rng = np.random.default_rng(2)
    rec = SparseKNN(sp.random_array((500, 500), density=0.05, rng=rng, format="csr"))
    hists = [rng.choice(500, size=20) for _ in range(64)]
    incs = [None if i % 2 else rng.choice(500, size=200) for i in range(64)]
    want = [rec.recommend(h, k=10, include_ids=i) for h, i in zip(hists, incs)]
    if mapped:
        rec.save_model(tmp_path / "m")
        rec = SparseKNN.load_model(tmp_path / "m")
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(lambda hi: rec.recommend(hi[0], k=10, include_ids=hi[1]), list(zip(hists, incs)) * 4))
    for g, w in zip(got, want * 4):
        assert same_answer(g, w)


def test_empty_models():
    for S in (sp.csr_array((0, 0)), sp.csr_array((5, 5))):
        rec = SparseKNN(S)
        assert rec.ids.size == S.shape[0]
        assert rec.recommend([0, 1], k=3)[0].size == 0
        ids, scores = rec.recommend_batch([[0], []])
        assert [a.size for a in ids] == [0, 0] and [a.size for a in scores] == [0, 0]
        assert rec.recommend_batch([]) == ([], [])
        assert pickle.loads(pickle.dumps(rec)).ids.size == S.shape[0]
    rec = SparseKNN(_S(20, False, seed=6), candidate_ids=[])
    assert rec.recommend([5, 6, 7], k=5)[0].size == 0


def test_zero_as_a_real_external_id():
    S = _S(10, False, seed=8)
    ext = np.arange(10) * 7 - 14  # item 2 has id 0
    rec = SparseKNN(S, ids=ext)
    D = S.toarray()
    hist = [ext[j] for j in range(10) if D[j].any()][:3]
    want = _reference(S, ext, hist, None, 10, True)
    assert np.array_equal(rec.recommend(hist, k=10)[0], want[0])
    assert np.array_equal(rec.recommend([0], k=10)[0], _reference(S, ext, [0], None, 10, True)[0])


def test_reuse_after_an_error():
    rec = SparseKNN(_S(30, False, seed=10))
    want = rec.recommend([5, 6], k=5, include_ids=list(range(30)))
    with pytest.raises(ValueError, match="finite"):
        rec.recommend([5, 6], weights=[1.0, np.nan], k=5, include_ids=[3])
    assert same_answer(rec.recommend([5, 6], k=5, include_ids=list(range(30))), want)


def test_boundary_types():
    S = _S(10, False, seed=1)
    with pytest.raises(ValueError, match="fit in int64"):
        SparseKNN(S, ids=np.array([2**63] + list(range(9)), dtype=np.uint64))
    rec = SparseKNN(S)
    with pytest.raises(ValueError, match="fit in int64"):
        rec.recommend([2**63])
    with pytest.raises(ValueError, match="1-d"):
        rec.recommend([[5], [6]])
    assert rec.recommend(np.array([5, 6], dtype=np.uint32), k=2**70)[0].size > 0
    bad = sp.csr_array(np.array([[0.0, np.inf], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        SparseKNN(bad)
    with pytest.raises(ValueError, match="finite"):
        SparseKNN(sp.csr_array(np.array([[0.0, 1e300], [1.0, 0.0]])))


@pytest.mark.parametrize("mmap", [True, False])
@pytest.mark.parametrize("block_size", ["auto", None, 7])
def test_save_load_round_trip(tmp_path, mmap, block_size):
    rng = np.random.default_rng(11)
    keep = np.ones(80)
    keep[[3, 4, 5]] = 0
    S = _S(80, True, seed=11) @ sp.diags_array(keep)  # items 3-5: no column
    S = sp.diags_array(np.r_[np.ones(5), 0, np.ones(74)]) @ S  # item 5: no row either (dropped)
    ext = rng.choice(10**12, size=80, replace=False)
    rec = SparseKNN(S, ids=ext, candidate_ids=ext[2:75], block_size=block_size)
    rec.set_view("v", ext[5:60], kind="include")  # views aren't saved
    rec.save_model(tmp_path / "m")
    back = SparseKNN.load_model(tmp_path / "m", mmap=mmap, block_size=block_size)
    assert back.list_views() == []
    rec.delete_view("v")
    _same_parts(rec, back)
    assert back._model.parts()[-2] == block_size
    # The block size is a runtime setting, not saved (W1): `load` takes its own.
    assert SparseKNN.load_model(tmp_path / "m", mmap=mmap)._model.parts()[-2] == "auto"
    assert SparseKNN.load_model(tmp_path / "m", mmap=mmap, block_size=3)._model.parts()[-2] == 3
    with pytest.raises(ValueError, match="block_size"):
        SparseKNN.load_model(tmp_path / "m", mmap=mmap, block_size=0)
    for _ in range(20):
        hist = rng.choice(ext, size=8)
        a, b = rec.recommend(hist, k=15), back.recommend(hist, k=15)
        assert same_answer(a, b)
    hists = [rng.choice(ext, size=8) for _ in range(6)]
    got, want = back.recommend_batch(hists, k=5), rec.recommend_batch(hists, k=5)
    assert all(same_answer((gi, gs), (wi, ws)) for gi, gs, wi, ws in zip(*got, *want))
    assert np.array_equal(back.ids, ext)
    # plain .npy + JSON: inspectable without similaripy
    meta = json.loads((tmp_path / "m" / "meta.json").read_text())
    assert meta["format"] == 1 and meta["n_cols"] == 80
    assert meta["written_by"] == f"similaripy {sim.__version__}"
    # what save writes = the committed format-1 files: same keys, same files, same dtypes
    fixture = Path(__file__).parent / "data" / "sparseknn-format1"
    assert meta.keys() == json.loads((fixture / "meta.json").read_text()).keys()
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == sorted(p.name for p in fixture.iterdir())
    for f in fixture.glob("*.npy"):
        assert np.load(tmp_path / "m" / f.name).dtype == np.load(f).dtype, f.name
    assert np.array_equal(np.load(tmp_path / "m" / "item_ids.npy"), ext)
    assert np.load(tmp_path / "m" / "indptr.npy").dtype == np.int64  # one dtype, whatever S's nnz
    pairs = np.load(tmp_path / "m" / "pairs.npy")  # S's entries: a record array, (col, val) side by side
    assert pairs.dtype == np.dtype([("col", "<i4"), ("val", "<f4")])
    assert np.array_equal(pairs["col"], rec._model.parts()[1]) and np.array_equal(pairs["val"], rec._model.parts()[2])
    # pickling a loaded (mapped) model copies its arrays
    assert (
        pickle.loads(pickle.dumps(back)).recommend(ext[:4], k=3)[0].tolist() == back.recommend(ext[:4], k=3)[0].tolist()
    )


def test_load_files_written_by_numpy(tmp_path):
    """Headers as numpy writes them (padding for growth): load reads them."""
    S = _S(30, False, seed=12)
    rec = SparseKNN(S)
    rec.save_model(tmp_path / "m")
    for f in (tmp_path / "m").glob("*.npy"):
        np.save(f, np.load(f))
    back = SparseKNN.load_model(tmp_path / "m")
    assert np.array_equal(back.recommend([1, 2, 3])[0], rec.recommend([1, 2, 3])[0])


def test_save_only_into_a_new_or_empty_directory(tmp_path):
    a, b = SparseKNN(_S(20, False, seed=1)), SparseKNN(_S(20, False, seed=2))
    a.save_model(tmp_path / "m")
    mapped = SparseKNN.load_model(tmp_path / "m")
    want = mapped.recommend([1, 2], k=5)
    with pytest.raises(FileExistsError, match="new directory"):
        b.save_model(tmp_path / "m")  # a saved model is never replaced
    assert same_answer(mapped.recommend([1, 2], k=5), want)
    assert same_answer(SparseKNN.load_model(tmp_path / "m").recommend([1, 2], k=5), want)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError, match="new directory"):
        a.save_model(tmp_path / "other")
    assert sorted(p.name for p in (tmp_path / "other").iterdir()) == ["keep.txt"]
    (tmp_path / "empty").mkdir()
    a.save_model(tmp_path / "empty")  # an empty directory is fine
    a.save_model(tmp_path / "new" / "v1")  # parents are created
    assert same_answer(SparseKNN.load_model(tmp_path / "new" / "v1").recommend([1, 2], k=5), want)


def test_concurrent_saves_to_one_path_keep_one_model(tmp_path):
    """Two savers on one path aren't supported (all but one fail), but the one
    that wins keeps a complete model: a loser never removes it."""
    a = SparseKNN(_S(20, False, seed=1))

    def save():
        try:
            a.save_model(tmp_path / "m")
        except OSError:
            pass

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: save(), range(16)))
    assert same_answer(SparseKNN.load_model(tmp_path / "m").recommend([1, 2], k=5), a.recommend([1, 2], k=5))


def _corrupt(d, name, fn):
    np.save(d / f"{name}.npy", fn(np.load(d / f"{name}.npy")))


def _field(name, fn):
    """A `_corrupt` function changing one field of `pairs.npy`."""

    def f(a):
        a = a.copy()
        a[name] = fn(a[name])
        return a

    return f


def _meta(d, **kw):
    meta = json.loads((d / "meta.json").read_text())
    meta.update(kw)
    (d / "meta.json").write_text(json.dumps(meta))


def _swap_first_row(a):
    a = a.copy()
    a[[0, 1]] = a[[1, 0]]
    return a


@pytest.mark.parametrize(
    "corrupt, error",
    [
        (lambda d: (d / "pairs.npy").unlink(), FileNotFoundError),
        (lambda d: (d / "meta.json").unlink(), FileNotFoundError),
        (lambda d: (d / "pairs.npy").write_bytes((d / "pairs.npy").read_bytes()[:-8]), "file size"),
        (lambda d: (d / "pairs.npy").write_bytes((d / "pairs.npy").read_bytes() + b"\0" * 8), "file size"),
        (lambda d: (d / "pairs.npy").write_bytes(b"not numpy at all"), "npy"),
        (lambda d: _corrupt(d, "pairs", lambda a: a.astype([("col", "<i8"), ("val", "<f4")])), "col"),
        (lambda d: _corrupt(d, "indptr", lambda a: a.astype(np.int32)), "<i8"),
        (lambda d: _corrupt(d, "pairs", lambda a: a.astype([("col", "<i4"), ("val", ">f4")])), "val"),
        (lambda d: _corrupt(d, "pairs", lambda a: a["val"]), "col"),  # a plain float array
        (lambda d: _corrupt(d, "pairs", lambda a: np.asfortranarray(np.stack([a, a], axis=1))), "col"),
        (lambda d: np.save(d / "pairs.npy", np.array([1.0] * 3, dtype=object), allow_pickle=True), "col"),
        (lambda d: _corrupt(d, "indptr", lambda a: np.r_[a[0], a[2], a[1], a[3:]]), "monotone"),
        (lambda d: _corrupt(d, "indptr", lambda a: a[:-1]), "indptr"),
        (lambda d: _corrupt(d, "pairs", _field("col", lambda c: np.r_[999, c[1:]])), "range"),
        (lambda d: _corrupt(d, "pairs", _swap_first_row), "sorted"),
        (lambda d: _corrupt(d, "pairs", _field("col", lambda c: np.r_[c[1], c[1:]])), "sorted"),
        (lambda d: _corrupt(d, "pairs", _field("val", lambda v: np.r_[np.float32(np.nan), v[1:]])), "finite"),
        (lambda d: _corrupt(d, "item_columns", lambda a: np.r_[a[1], a[1:]].astype(np.int32)), "distinct"),
        (lambda d: _corrupt(d, "item_columns", lambda a: np.r_[-1, a[1:]].astype(np.int32)), "distinct"),
        (lambda d: _corrupt(d, "item_ids", lambda a: np.r_[a[1], a[1:]]), "unique"),
        (lambda d: _corrupt(d, "item_ids", lambda a: a[:-1]), "one id per item"),
        (lambda d: (d / "meta.json").write_text("{not json"), "meta.json"),
        (lambda d: (d / "meta.json").write_bytes(b'{"a": "\xff"}'), "meta.json"),  # not UTF-8
        (lambda d: _meta(d, format=2), "newer"),
        (lambda d: _meta(d, format="1"), "integer"),
        (lambda d: _meta(d, kind="UserKNN"), "not a saved"),
        (lambda d: _meta(d, n_items=3), "match"),
        (lambda d: _meta(d, n_cols=10), "one id per item"),
        (lambda d: _meta(d, n_cols=10**12), "one id per item"),  # checked before allocating
        (lambda d: _meta(d, item_ids=None), "true or false"),
    ],
)
def test_load_rejects_corrupted_files(tmp_path, corrupt, error):
    S = _S(40, False, seed=13)
    rec = SparseKNN(S, ids=np.arange(40) * 3 + 1)
    d = tmp_path / "m"
    rec.save_model(d)
    corrupt(d)
    for mmap in (True, False):
        if isinstance(error, str):
            with pytest.raises(ValueError, match=error):
                SparseKNN.load_model(d, mmap=mmap)
        else:
            with pytest.raises(error):
                SparseKNN.load_model(d, mmap=mmap)


def test_load_ignores_unknown_keys_and_files(tmp_path):
    """Forward compatibility: a later 1.x may add keys and files that don't
    change results; this version loads such a model and ignores them."""
    rec = SparseKNN(_S(40, False, seed=13), ids=np.arange(40) * 3 + 1)
    d = tmp_path / "m"
    rec.save_model(d)
    _meta(d, metadata={"git": "abc", "k": [1, 2]}, saved_at="2030-01-01T00:00:00Z", block_size=None)
    meta = json.loads((d / "meta.json").read_text())
    del meta["written_by"]  # free text for people, never required
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "README.txt").write_text("notes")
    np.save(d / "extra.npy", np.arange(3))
    back = SparseKNN.load_model(d)
    assert same_answer(back.recommend([4, 7, 10], k=5), rec.recommend([4, 7, 10], k=5))


@pytest.mark.parametrize("mmap", [True, False])
def test_loads_a_committed_format_1_model(mmap):
    # 1.x loads every older 1.x format: these files were written by format 1 and
    # stay as they are. Changing what the files mean bumps the format instead.
    model = SparseKNN.load_model(Path(__file__).parent / "data" / "sparseknn-format1", mmap=mmap)
    assert np.array_equal(model.ids, [10, 20, 30, 40, 50, 60, 70])
    f32 = lambda x: np.array(x, dtype=np.float32)
    assert same_answer(model.recommend([20, 40], k=3), ([30, 10, 50], f32([1.75, 0.75, 0.5])))
    got = model.recommend([10, 50, 70], weights=[1.0, 0.5, 3.0], k=3)
    assert same_answer(got, ([60, 40, 20], f32([1.0, 0.5, 0.5])))


def test_strided_and_float64_coo_input():
    """Non-contiguous arrays are fine; COO float64 duplicates are cast before
    they are summed, as for CSR input: same model either way."""
    rng = np.random.default_rng(3)
    rows, cols = rng.integers(0, 30, 400), rng.integers(0, 30, 400)
    vals = rng.random(400) * 1e3  # not exact in float32
    raw = raw_csr(rows, cols, vals, (30, 30))  # duplicates kept
    want = SparseKNN(raw)._model.parts()
    coo = sp.coo_array((vals, (rows, cols)), shape=(30, 30))
    d2, i2 = np.repeat(raw.data, 2), np.repeat(raw.indices, 2)
    strided = sp.csr_array((d2[::2], i2[::2], raw.indptr), shape=(30, 30))
    for m in (coo, strided):
        _same_parts(SparseKNN(m), want, 5)
