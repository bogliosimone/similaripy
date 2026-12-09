import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import scipy.sparse as sp

import similaripy as sim
from similaripy.serving import SparseKNN

N_THREADS = 8
ROUNDS = 4


def _matrix():
    return sp.random(2000, 500, density=0.02, format="csr", dtype=np.float32, random_state=42)


def _calls(m):
    return {
        "dot_product": lambda: sim.dot_product(m, k=50, show_progress=False, num_threads=2),
        "cosine": lambda: sim.cosine(m, k=50, show_progress=False, num_threads=2),
        # default threads: the rayon global pool, shared by all callers
        "cosine_all_threads": lambda: sim.cosine(m, k=50, show_progress=False),
        "rp3beta": lambda: sim.rp3beta(m, k=50, show_progress=False, num_threads=2),
        "s_plus": lambda: sim.s_plus(m, k=50, show_progress=False, num_threads=2),
        "bm25": lambda: sim.normalization.bm25(m),
        "normalize": lambda: sim.normalization.normalize(m),
        # serving: one shared model, batch on 2 threads and on the global pool
        "recommend_batch": lambda: _as_csr(*_REC.recommend_batch(_histories(m), k=20, num_threads=2)),
        "recommend_batch_all_threads": lambda: _as_csr(*_REC.recommend_batch(_histories(m), k=20)),
        "recommend": lambda: sp.csr_array(np.bincount(_REC.recommend(m.indices[:40], k=20)[0], minlength=500)[None, :]),
    }


_REC = SparseKNN(sim.cosine(_matrix().T, k=50, show_progress=False))


def _histories(m):
    m = sp.csr_array(m)
    return np.split(m.indices, m.indptr[1:-1])


def _as_csr(ids, scores):
    """Batch results (one list per user) as a users x 500 matrix, to compare bits."""
    indptr = np.r_[0, np.cumsum([len(i) for i in ids])]
    return sp.csr_array((np.concatenate(scores), np.concatenate(ids), indptr), shape=(len(ids), 500))


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="free-threaded build only")
def test_gil_stays_disabled():
    # importing a module not marked freethreading_compatible re-enables the GIL
    assert not sys._is_gil_enabled()


def test_concurrent_calls_match_serial():
    m = _matrix()
    calls = _calls(m)
    expected = {name: fn().toarray() for name, fn in calls.items()}

    def run(name):
        return name, calls[name]().toarray()

    jobs = [name for name in calls for _ in range(ROUNDS)] * 2
    with ThreadPoolExecutor(N_THREADS) as pool:
        for name, got in pool.map(run, jobs):
            np.testing.assert_array_equal(got, expected[name], err_msg=name)  # same machine: same bits
    # inputs are never modified
    np.testing.assert_array_equal(m.toarray(), _matrix().toarray())


def test_view_writers_and_readers_at_once():
    # rule 5: concurrent changes to one view lose none (compare-and-swap);
    # readers meanwhile see versions that only grow
    rec = SparseKNN(sim.cosine(_matrix().T, k=50, show_progress=False))
    known = rec.set_view("all", range(500), kind="include")["known"]  # items the model has
    rec.set_view("v", [], kind="include")
    hist = _histories(_matrix())[:50]

    def write(t):
        for i in range(t, 500, N_THREADS):
            rec.update_view("v", add=[i])

    def read(_):
        seen = 0
        for _ in range(30):
            rec.recommend_batch(hist, k=20, views=["v", "all"])
            rec.recommend(hist[0], k=20, views=["v"])
            version = next(r["version"] for r in rec.list_views() if r["name"] == "v")
            assert version >= seen
            seen = version

    with ThreadPoolExecutor(2 * N_THREADS) as pool:
        jobs = [pool.submit(write, t) for t in range(N_THREADS)] + [pool.submit(read, t) for t in range(N_THREADS)]
        for job in jobs:
            job.result()
    v = next(r for r in rec.list_views() if r["name"] == "v")
    assert v["known"] == known and v["version"] == 1 + known  # one version per added known id
    assert rec.get_view("v")["ids"].tolist() == rec.get_view("all")["ids"].tolist()


def test_a_batch_uses_one_picture_of_the_views():
    # rule 5: a writer flips view "v" between two states; every batch answers
    # all its users from one of them, never a mix
    rec = SparseKNN(sim.cosine(_matrix().T, k=50, show_progress=False))
    hist = _histories(_matrix())[:200]
    states = [range(0, 500, 2), range(1, 500, 2)]
    want = []
    for ids in states:
        rec.set_view("v", ids, kind="include")
        want.append(_as_csr(*rec.recommend_batch(hist, k=20, views=["v"])).toarray())
    stop = threading.Event()

    def write():
        i = 0
        while not stop.is_set():
            rec.set_view("v", states[i % 2], kind="include")
            i += 1

    def read(_):
        for _ in range(20):
            got = _as_csr(*rec.recommend_batch(hist, k=20, views=["v"], num_threads=2)).toarray()
            assert any(np.array_equal(got, w) for w in want)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        with ThreadPoolExecutor(N_THREADS) as pool:
            list(pool.map(read, range(N_THREADS)))
    finally:
        stop.set()
        writer.join()


def _non_canonical_coo():
    """Shuffled COO with duplicates, past the 2^16-entry leaf size: canonicalized in parallel."""
    rng = np.random.default_rng(7)
    n = 150_000
    rows, cols = rng.integers(0, 2000, n), rng.integers(0, 500, n)
    return sp.coo_array((rng.random(n).astype(np.float32), (rows, cols)), shape=(2000, 500))


def _bits(x):
    x = x.tocsr()
    return x.data.tobytes(), x.indices.tobytes(), x.indptr.tobytes()


@pytest.mark.parametrize("name", ["dot_product", "cosine", "rp3beta", "s_plus"])
def test_similarity_identical_across_threads_and_blocking(name):
    # Same version, same machine: the result never depends on thread count or blocking
    m = _non_canonical_coo()
    f = getattr(sim, name)
    runs = [
        _bits(f(m, k=50, show_progress=False, num_threads=n, block_size=bs)) for n in (1, 4, 0) for bs in (None, 64)
    ]
    assert all(r == runs[0] for r in runs[1:])


_NORMALIZE_SCRIPT = """
import hashlib, numpy as np, scipy.sparse as sp, similaripy as sim
rng = np.random.default_rng(7)
n = 150_000
m = sp.coo_array((rng.random(n).astype(np.float32),
                  (rng.integers(0, 2000, n), rng.integers(0, 500, n))), shape=(2000, 500)).tocsr()
for x in (sim.normalization.normalize(m, norm='l2'), sim.normalization.tfidf(m), sim.normalization.bm25(m), sim.normalization.bm25plus(m)):
    print(hashlib.sha256(x.data.tobytes() + x.indices.tobytes() + x.indptr.tobytes()).hexdigest())
"""


def test_normalization_identical_across_threads(tmp_path):
    # Normalizations run on the global pool, sized once per process: one child per size.
    # cwd outside the repo: `python -c` puts the cwd first on sys.path, and the source
    # tree's `similaripy/` (no compiled _core) would shadow the installed package.
    import os
    import subprocess

    def run(n):
        env = {**os.environ, "RAYON_NUM_THREADS": str(n)}
        r = subprocess.run(
            [sys.executable, "-c", _NORMALIZE_SCRIPT],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        return r.stdout

    assert run(1) == run(4)
