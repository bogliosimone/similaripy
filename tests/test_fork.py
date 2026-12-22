"""Load-then-fork: a child reuses no thread pool its parent started (their
workers don't survive fork()), and gets its parent's views as they were at
the fork. Every child runs under a timeout, so a hang fails the test instead
of CI."""

import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import similaripy as sim
from similaripy.normalization import bm25
from similaripy.serving import SparseKNN

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no fork() on Windows")

HIST = [[1, 2, 3], [4, 5], [6]]


def _m():
    return sp.random_array((300, 80), density=0.05, format="csr", dtype=np.float32, rng=0)


def _calls(m, model):
    """Every pool kind: the global pool, a cached pool (num_threads=2), a
    normalization, a serving batch (with a view: spawn pickles the model)."""
    return [
        (sim.cosine, (m.T,), {"k": 10}),
        (sim.cosine, (m.T,), {"k": 10, "num_threads": 2}),
        (bm25, (m,), {}),
        (SparseKNN.recommend_batch, (model, HIST), {}),
        (SparseKNN.recommend_batch, (model, HIST), {"views": ["v"]}),
    ]


def _same(a, b):
    """Same matrix bits, or the same (ids, scores) lists of arrays."""
    if sp.issparse(a):
        return a.dtype == b.dtype and (a != b).nnz == 0
    return all(np.array_equal(x, y) for xs, ys in zip(a, b, strict=True) for x, y in zip(xs, ys, strict=True))


@pytest.mark.parametrize("method", [m for m in ("fork", "spawn", "forkserver") if m in mp.get_all_start_methods()])
def test_child_after_parallel_calls(method):
    m = _m()
    model = SparseKNN(sim.cosine(m.T, k=10))
    model.set_view("v", range(0, 80, 2), kind="include")
    calls = _calls(m, model)
    expected = [f(*a, **kw) for f, a, kw in calls]  # the parent starts every pool first
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # 3.12+: fork() of a multi-threaded process
        with mp.get_context(method).Pool(1) as pool:
            got = [r.get(timeout=60) for r in [pool.apply_async(f, a, kw) for f, a, kw in calls]]
    for g, e in zip(got, expected, strict=True):
        assert _same(g, e)


def _forked(fn, lock=None):
    """fn() in an os.fork() child killed by SIGALRM after 60 s; its exit code.
    `lock`: held at the fork, released in the parent only (in the child it may
    be broken: another thread was waiting for it)."""
    pid = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        if lock:
            lock.acquire()
        try:
            pid = os.fork()
        finally:
            if lock and pid != 0:
                lock.release()
    if pid == 0:
        signal.alarm(60)
        code = 2  # an exception: the child never returns into pytest
        try:
            code = 0 if fn() else 1
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)  # -14: SIGALRM, a hang


def test_mmap_model_then_fork(tmp_path):
    # gunicorn --preload: the parent loads (mmap) and serves; the forked child
    # serves from the same mapping, single and batch
    SparseKNN(sim.cosine(_m().T, k=10)).save_model(tmp_path / "m")
    model = SparseKNN.load_model(tmp_path / "m")
    ids, scores = model.recommend_batch(HIST)
    one = model.recommend(HIST[0])

    def child():
        i, s = model.recommend_batch(HIST)
        o = model.recommend(HIST[0])
        return _same((i, s), (ids, scores)) and _same(([o[0]], [o[1]]), ([one[0]], [one[1]]))

    assert _forked(child) == 0


def test_fork_of_a_fork():
    # a grandchild rebuilds again (its pid is neither the parent's nor the child's)
    m = _m()
    expected = sim.cosine(m.T, k=10, num_threads=2)
    sim.cosine(m.T, k=10)

    def grandchild():
        return _same(sim.cosine(m.T, k=10, num_threads=2), expected) and _same(sim.cosine(m.T, k=10), expected)

    def child():
        sim.cosine(m.T, k=10, num_threads=2)  # the child's own cached pool
        return _forked(grandchild) == 0 and grandchild()

    assert _forked(child) == 0


def test_views_then_fork():
    # the child serves its parent's views and changes its own copy
    model = SparseKNN(sim.cosine(_m().T, k=10))
    model.set_view("v", range(0, 80, 2), kind="include")
    want = model.recommend_batch(HIST, views=["v"])
    records = model.list_views()

    def child():
        same = model.list_views() == records and _same(model.recommend_batch(HIST, views=["v"]), want)
        r = model.update_view("v", remove=range(0, 80, 4))
        ids = np.concatenate(model.recommend_batch(HIST, views=["v"])[0])
        return same and r["version"] == 2 and all(i % 4 == 2 for i in ids)

    assert _forked(child) == 0
    assert model.list_views() == records


def test_fork_between_another_threads_view_changes():
    # another thread keeps changing views, but no call is in flight at the
    # fork (docs/serving.md: after one in the middle of a change, the child can
    # miss a view or crash): the child sees the views after one change and can
    # change them itself
    model = SparseKNN(sim.cosine(_m().T, k=10))
    states = [range(0, 80, 2), range(1, 80, 2)]
    model.set_view("v", states[0], kind="include")
    want = []
    for ids in states:
        model.set_view("v", ids, kind="include")
        want.append(model.recommend_batch(HIST, views=["v"]))
    stop = threading.Event()
    lock = threading.Lock()  # held around each change and each fork

    def writer():
        i = 0
        while not stop.is_set():
            with lock:
                model.set_view("v", states[i % 2], kind="include")
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    try:

        def child():
            got = model.recommend_batch(HIST, views=["v"])
            ok = any(_same(got, w) for w in want)
            model.set_view("v", states[0], kind="include")
            model.set_view("w", [1], kind="exclude")
            return ok and _same(model.recommend_batch(HIST, views=["v"]), want[0])

        codes = [_forked(child, lock) for _ in range(5)]
    finally:
        stop.set()
        t.join()
    assert codes == [0] * 5


def test_batch_keeps_the_views_of_its_start():
    # a child's calls share one pool: a batch that waits for it still answers
    # with the views as they were when it was called
    n = 2000
    model = SparseKNN(sp.random_array((n, n), density=0.1, format="csr", dtype=np.float32, rng=0))
    model.set_view("v", range(0, n, 2), kind="include")
    want = model.recommend_batch(HIST, views=["v"])
    want_scores = model.score_batch(HIST, HIST, views=["v"])
    busy = [np.arange(n)] * 6000

    def child():
        os.environ["RAYON_NUM_THREADS"] = "1"  # the child's pool: one batch keeps it busy
        got = {}

        def call(name, f, *args, **kw):
            got[name] = f(*args, **kw)

        calls = [("recs", model.recommend_batch, HIST), ("scores", model.score_batch, HIST, HIST)]
        threads = [threading.Thread(target=call, args=("busy", model.recommend_batch, busy))]
        threads += [threading.Thread(target=call, args=c, kwargs={"views": ["v"]}) for c in calls]
        for t in threads:
            t.start()
            time.sleep(0.2)
        model.delete_view("v")
        for t in threads:
            t.join()
        return _same(got["recs"], want) and all(map(np.array_equal, got["scores"], want_scores))

    assert _forked(child) == 0
