"""Smoke test of the benchmark harness (benchmarks/): every workload on the synthetic dataset, one round.

Needs numpy/scipy only (the CI test group). Skipped where benchmarks/ isn't
shipped (sdist) and in cibuildwheel's per-wheel tests (it tests the scripts,
not the wheel; the CI test jobs run it). Only benchmarks/ goes on sys.path, never the
repo root: that would import the source tree's similaripy (no _core).
"""

import functools
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
pytestmark = pytest.mark.skipif(
    not BENCH.is_dir() or os.environ.get("CIBUILDWHEEL") == "1", reason="benchmarks/ not shipped, or a wheel test"
)


@pytest.fixture(autouse=True)
def _unload_harness():
    """Drop the harness modules after each test: their generic names (run, report, compare) mustn't leak."""
    yield
    for name, mod in list(sys.modules.items()):
        if Path(getattr(mod, "__file__", None) or "/").parent == BENCH:
            del sys.modules[name]


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(BENCH))
    monkeypatch.chdir(tmp_path)  # spawned children must not import the source tree (no _core)
    import run as bench_run

    def call(*args):
        path = bench_run.main(
            [*args, "--dataset", "synthetic", "--warmup", "0", "--quiet", "--output-dir", str(tmp_path)]
        )
        return json.loads(Path(path).read_text())

    return call


def test_similarity_report(run):
    rep = run("similarity", "--similarities", "cosine", "rp3beta_bayesian", "--rounds", "2")
    assert rep["schema_version"] == 1
    assert rep["dataset"]["key"] == "synthetic-10k"
    assert rep["build"]["has_phase_timer"]
    base = {"k": 100, "num_threads": 0, "format": "csr", "show_progress": False}
    assert rep["cases"]["cosine"]["params"] == base
    assert rep["cases"]["rp3beta_bayesian"]["params"] == {
        **base,
        "alpha": 0.8,
        "beta": 0.6,
        "shrink": 10,
        "shrink_type": "bayesian",
    }
    for case in rep["cases"].values():
        assert len(case["rounds"]) == 2
        assert case["out_nnz"] > 0
        m = case["median"]
        assert m["total"] > 0 and m["kernel"] > 0
        assert m["prep"] == pytest.approx(m["total"] - m["kernel"] - m["output"], abs=1e-3)


def test_params_recorded_are_params_passed(run, monkeypatch):
    import workloads

    import similaripy as sim

    seen = []

    def spy(X, **kwargs):
        seen.append(kwargs)
        return sim.cosine(X, **kwargs)

    monkeypatch.setitem(workloads.SIMILARITIES, "spy", (spy, {"shrink": 10, "shrink_type": "bayesian"}))
    rep = run("similarity", "--similarities", "spy", "--threshold", "0.01", "--block-size", "none")
    assert seen and all(kw == rep["cases"]["spy"]["params"] for kw in seen)
    assert seen[0]["shrink"] == 10 and seen[0]["threshold"] == 0.01 and seen[0]["block_size"] is None


def test_option_an_entry_fixes_is_an_error(run):
    # The old harness passed shrink= to every call and silently overrode the entry's
    with pytest.raises(SystemExit, match="fixes"):
        run("similarity", "--similarities", "cosine_bayesian", "--shrink", "5")
    rep = run("similarity", "--similarities", "cosine", "--shrink", "5")
    assert rep["cases"]["cosine"]["params"]["shrink"] == 5


def _needs_peak_memory():
    if sys.platform != "darwin":
        pytest.importorskip("psutil")  # peak memory off macOS (the bench group, not the test group)


def test_similarity_rss(run):
    _needs_peak_memory()
    rep = run("similarity", "--similarities", "cosine", "--rss")
    assert rep["cases"]["cosine"]["rss_peak_mb"] >= 0 and rep["cases"]["cosine"]["rss_base_mb"] > 0


def test_recommend(run):
    rep = run("recommend", "--model-k", "20", "--k", "10")
    assert set(rep["cases"]) == {"recommend", "recommend_filter_seen"}
    assert rep["cases"]["recommend_filter_seen"]["params"]["exclude_neighbors"].startswith("<csr_array")
    assert rep["info"]["s_nnz"] > 0


def test_recommend_rss(run):
    _needs_peak_memory()
    rep = run("recommend", "--model-k", "20", "--k", "10", "--rss")
    assert rep["cases"]["recommend_filter_seen"]["rss_peak_mb"] >= 0
    assert "model_path" not in rep["config"]  # the children's S file isn't a setting


def test_bad_arguments_fail_before_running(run):
    with pytest.raises(SystemExit, match="duplicate"):
        run("similarity", "--similarities", "cosine", "cosine")
    for args in (["--reps", "0"], ["--rounds", "0"], ["--tag", "a/b"]):
        with pytest.raises(SystemExit):
            run("small", *args)


def test_cached_urm_gets_int32_indices(monkeypatch, tmp_path):
    # A cache written before the int32 rule loads with int32 indices too
    monkeypatch.syspath_prepend(str(BENCH))
    import loaders
    import scipy.sparse as sp

    monkeypatch.setattr(loaders, "CACHE", tmp_path)
    m = sp.random(50, 40, density=0.1, format="csr", random_state=0)
    m.indices, m.indptr = m.indices.astype("int64"), m.indptr.astype("int64")
    sp.save_npz(tmp_path / "old.npz", m)
    URM = loaders._cached("old", None, verbose=False)
    assert URM.indices.dtype == URM.indptr.dtype == "int32"


def test_otto_counts_every_event_type(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(BENCH))
    import loaders

    def ev(aid, kind):
        return {"aid": aid, "ts": 1661200010000, "type": kind}

    rows = [{"session": 7, "events": [ev(30, "clicks"), ev(30, "carts"), ev(5, "orders")]}]
    rows.append({"session": 2, "events": [ev(5, "clicks")]})
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    URM = loaders._otto(False, path)
    # rows: sessions 2, 7; columns: aids 5, 30 (sorted vocabularies); a repeated aid sums
    assert URM.dtype == np.float32 and URM.toarray().tolist() == [[1, 0], [1, 2]]


def test_small_every_case(run):
    rep = run("small", "--cases", "all", "--reps", "1", "--rounds", "1")
    assert {"cosine_k10", "cosine_filter_array", "cosine_2x2_concurrent"} <= set(rep["cases"])
    assert rep["cases"]["cosine_k10"]["params"]["k"] == 10
    assert rep["cases"]["cosine_noblock"]["params"]["block_size"] is None


def test_serve_modes(run):
    rep = run(
        "serve", "--mode", "latency", "block", "--requests", "200", "--caps", "50", "none",
        "--block-threads", "1", "2", "2", "--model-k", "20", "--k", "10", "--rounds", "1",
    )  # fmt: skip
    cases = rep["cases"]
    assert {"latency_cap50_warm", "latency_capnone_cold", "block_default_t2", "block_one_t1"} <= set(cases)
    assert rep["info"]["block_threads"] == [1, 2]  # duplicates dropped
    assert cases["latency_cap50_warm"]["p99_us"] >= cases["latency_cap50_warm"]["p50_us"] > 0


def test_serve_concurrent(run):
    rep = run(
        "serve", "--mode", "concurrent", "--callers", "1", "3", "3", "--requests", "60",
        "--model-k", "20", "--k", "10", "--rounds", "1",
    )  # fmt: skip
    cases = rep["cases"]
    assert {"concurrent_default_c1", "concurrent_one_c3"} <= set(cases) and rep["info"]["callers"] == [1, 3]
    c = cases["concurrent_default_c3"]
    assert c["p99_us"] >= c["p50_us"] > 0 and c["requests_per_s"] > 0
    assert c["cpu_us_per_request"] >= 0  # Windows: the CPU clock ticks every ~15 ms, a tiny run can read 0


def test_serve_concurrent_caps(run):
    # --concurrent-caps: one case pair per cap and caller count; "none" keeps the old names; the cap is recorded
    rep = run(
        "serve", "--mode", "concurrent", "--callers", "2", "--concurrent-caps", "5", "none", "--requests", "40",
        "--model-k", "20", "--k", "10", "--rounds", "1",
    )  # fmt: skip
    cases = rep["cases"]
    assert {"concurrent_default_cap5_c2", "concurrent_one_cap5_c2", "concurrent_default_c2"} <= set(cases)
    assert (
        cases["concurrent_one_cap5_c2"]["params"]["cap"] == "5"
        and cases["concurrent_default_c2"]["params"]["cap"] == "none"
    )


def test_serve_block_size(run, monkeypatch):
    # --block-size reaches the timed model (the one-block control stays None); 'auto' passes nothing
    import compat

    seen, real = [], compat.SparseKNN
    monkeypatch.setattr(compat, "SparseKNN", lambda S, **kw: seen.append(kw) or real(S, **kw))
    args = ("serve", "--mode", "block", "--block-threads", "1", "--model-k", "20", "--k", "10", "--rounds", "1")
    rep = run(*args, "--block-size", "16")
    assert seen == [{"block_size": 16}, {"block_size": None}]
    assert rep["info"]["block_size"] == 16 and rep["info"]["block_control"] is False
    seen.clear()
    assert run(*args)["info"]["block_size"] == "auto" and seen == [{}, {"block_size": None}]


def test_serve_model_cache(run, monkeypatch, tmp_path):
    # --model-cache: the first run builds and saves S, the next one serves the saved S; off by default
    import loaders

    monkeypatch.setattr(loaders, "CACHE", tmp_path / "cache")
    args = ("serve", "--mode", "block", "--block-threads", "1", "--model-k", "20", "--k", "10", "--rounds", "1")
    first = run(*args, "--model-cache")
    saved = next((tmp_path / "cache" / "models").glob("*.npz"))
    mtime = saved.stat().st_mtime_ns
    second = run(*args, "--model-cache")
    assert saved.stat().st_mtime_ns == mtime  # served from the cache, not rebuilt
    assert first["info"]["model_cache"] == second["info"]["model_cache"]
    assert first["info"]["s_nnz"] == second["info"]["s_nnz"] > 0
    assert list((tmp_path / "cache" / "models").glob("*.npz"))
    assert "model_cache" not in run(*args)["info"]
    # Another URM under the same key is refused, not served
    meta = saved.with_suffix(".json")
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "urm": {"shape": [1, 1], "nnz": 1, "checksum": ""}}))
    with pytest.raises(SystemExit):
        run(*args, "--model-cache")


def test_serve_item_order(run, monkeypatch):
    # --item-order reaches every model (the one-block control too); unset passes nothing
    import compat

    seen, real = [], compat.SparseKNN
    monkeypatch.setattr(compat, "SparseKNN", lambda S, **kw: seen.append(kw) or real(S, **kw))
    args = ("serve", "--mode", "block", "--block-threads", "1", "--model-k", "20", "--k", "10", "--rounds", "1")
    assert run(*args, "--item-order", "original")["info"]["item_order"] == "original"
    assert seen == [{"layout": "original"}, {"layout": "original", "block_size": None}]
    # SIMILARIPY_BENCH_ITEM_ORDER = the default when the flag is unset (one wheel, two sides); the flag wins
    monkeypatch.setenv("SIMILARIPY_BENCH_ITEM_ORDER", "popularity")
    seen.clear()
    assert run(*args)["info"]["item_order"] == "popularity"
    assert run(*args, "--item-order", "original")["info"]["item_order"] == "original"
    assert [kw["layout"] for kw in seen] == ["popularity"] * 2 + ["original"] * 2
    monkeypatch.delenv("SIMILARIPY_BENCH_ITEM_ORDER")
    # --candidates N trims every model to the N most popular items
    seen.clear()
    rep = run(*args, "--candidates", "50")
    assert rep["info"]["candidates"] == 50 and rep["info"]["n_active"] <= 50
    assert [kw["candidate_ids"].size for kw in seen] == [50, 50]
    assert run(*args)["info"]["item_order"] is None


def test_serve_transpose(run, monkeypatch):
    # --transpose serves S.T, recorded; the cached S stays S
    import compat

    seen, real = [], compat.SparseKNN
    monkeypatch.setattr(compat, "SparseKNN", lambda S, **kw: seen.append(S.copy()) or real(S, **kw))
    args = ("serve", "--mode", "latency", "--caps", "10", "--requests", "20", "--model-k", "20", "--rounds", "1")
    plain, flipped = run(*args), run(*args, "--transpose")
    assert (plain["info"]["transpose"], flipped["info"]["transpose"]) == (False, True)
    assert (seen[1] != seen[0].T).nnz == 0 and (seen[1] != seen[0]).nnz > 0  # cosine k=20: S isn't symmetric


def test_serve_load(run, monkeypatch):
    # --load mmap / read: every model saved and loaded back with that mmap flag and its own block size (not
    # saved: W1; 'auto' passes nothing), recorded
    import compat

    seen, real = [], compat.SparseKNN.load_model.__func__
    monkeypatch.setattr(
        compat.SparseKNN,
        "load_model",
        classmethod(lambda cls, p, mmap, **kw: seen.append((mmap, kw)) or real(cls, p, mmap=mmap, **kw)),
    )
    args = ("serve", "--mode", "latency", "concurrent", "--caps", "10", "--requests", "20", "--model-k", "20")
    args += ("--rounds", "1", "--callers", "2")
    assert run(*args)["info"]["load"] == "build" and seen == []
    for how, flag in (("mmap", True), ("read", False)):
        seen.clear()
        assert run(*args, "--load", how)["info"]["load"] == how
        assert seen == [(flag, {}), (flag, {"block_size": None})]  # the timed model, the one-block control


def test_serve_build(run):
    _needs_peak_memory()
    rep = run("serve", "--mode", "build", "--model-k", "20", "--rounds", "1")
    assert rep["cases"]["build"]["rss_peak_mb"] >= 0 and rep["cases"]["build"]["median"]["total"] > 0


def test_workload_defaults(monkeypatch):
    # set_defaults on one subparser once changed the shared parent's defaults: recommend ran on synthetic
    monkeypatch.syspath_prepend(str(BENCH))
    import run as bench_run

    p = bench_run.parser()
    assert p.parse_args(["small"]).dataset is None and p.parse_args(["recommend"]).dataset is None


def test_abba_and_compare(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(BENCH))
    monkeypatch.chdir(tmp_path)
    import abba
    import compare

    small = ["small", "--cases", "dot_product", "--reps", "1", "--rounds", "1", "--warmup", "0"]
    abba.main(
        ["--base", sys.executable, "--cand", sys.executable, "--tag", "t", "--output-dir", str(tmp_path), "--", *small]
    )
    out = json.loads((tmp_path / "abba_t.json").read_text())
    assert len(out["pairs"]["total"]["dot_product"]) == 2
    runs = sorted(tmp_path.glob("t-*.json"))
    notes = [json.loads(f.read_text())["config"]["note"] for f in runs]
    assert sorted(notes) == ["abba t base pair 1", "abba t base pair 2", "abba t cand pair 1", "abba t cand pair 2"]
    capsys.readouterr()
    compare.main([str(runs[0]), str(runs[1]), "--metric", "kernel"])
    assert "dot_product" in capsys.readouterr().out
    # The same tag again would mix the earlier reports into the pairs: refused before running
    with pytest.raises(SystemExit):
        abba.main(
            [
                "--base",
                sys.executable,
                "--cand",
                sys.executable,
                "--tag",
                "t",
                "--output-dir",
                str(tmp_path),
                "--",
                *small,
            ]
        )


def test_abba_several_candidates(monkeypatch, tmp_path):
    # One base run per pair shared by every candidate, order rotated pair to pair; one summary per candidate
    monkeypatch.syspath_prepend(str(BENCH))
    monkeypatch.chdir(tmp_path)
    import abba

    small = ["small", "--cases", "dot_product", "--reps", "1", "--rounds", "1", "--warmup", "0"]
    py = sys.executable
    abba.main(
        ["--base", py, "--cand", f"a={py}", "--cand", f"b={py}", "--tag", "m", "--output-dir", str(tmp_path)]
        + ["--", *small]
    )
    for c in ("a", "b"):
        out = json.loads((tmp_path / f"abba_m-{c}.json").read_text())
        assert len(out["pairs"]["total"]["dot_product"]) == 2
    runs = sorted(tmp_path.glob("m-*.json"), key=lambda f: f.stat().st_mtime_ns)
    notes = [json.loads(f.read_text())["config"]["note"] for f in runs]
    assert notes == [
        f"abba m {s} pair {i}" for i, s in [(1, "base"), (1, "a"), (1, "b"), (2, "b"), (2, "a"), (2, "base")]
    ]
    # Several candidates must be named, uniquely, and not "base": refused before running
    for cands in ([py, py], [f"base={py}", f"a={py}"], [f"a={py}", f"a={py}"], [f"a-1={py}", f"b={py}"]):
        with pytest.raises(SystemExit):
            abba.main(["--base", py, *(a for c in cands for a in ("--cand", c)), "--tag", "x", "--", *small])


GATE_OS = pytest.mark.skipif(sys.platform == "win32", reason="gate.py samples load and CPU with ps: macOS and Linux")


@GATE_OS
def test_gate_dry(monkeypatch, tmp_path):
    # The quick gate's plumbing on the synthetic dataset, + an --extra step: every step runs both builds, the verdict
    # covers every case, serving metrics included (p99, CPU per request)
    monkeypatch.syspath_prepend(str(BENCH))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SIMILARIPY_BENCH_DATA", str(tmp_path / "cache"))  # --model-cache writes there
    import gate

    gate.SAMPLE_S, gate.BURST_SHARE = 1, 2.0  # no reruns: background load on a test machine is not the point
    py = sys.executable
    args = ["quick", "--base", py, "--cand", py, "--tag", "g", "--pairs", "1", "--dry", "--output-dir", "out"]
    gate.main([*args, "--threads", "6", "--extra", "y50m-recommend"])  # c6 below: not the machine's count
    steps = (tmp_path / "out" / "steps.tsv").read_text().splitlines()[1:]
    assert [s.split("\t")[3] for s in steps] == ["0"] * (len(gate.steps("quick")) + 1)
    verdict = (tmp_path / "out" / "verdict.md").read_text()
    for step, case in (
        ("y50m-kernel", "cosine"),
        ("y500m-kernel", "rp3beta_bayesian"),
        ("y500m-kernel", "cosine_stabilized"),
        ("y500m-block", "block_one_t6"),
        ("y50m-recommend", "recommend"),
        ("y500m-lat", "latency_cap50_cold"),
        ("y500m-lat", "latency_cap10_warm"),  # D101 caps: 10 / 50 / 200 / none
        ("y500m-lat", "latency_cap200_cold"),
        ("y500m-lat", "latency_capnone_warm"),
    ):
        assert f"| {step} | {case} |" in verdict
    for metric in ("total", "p99_us", "cpu_us_per_request"):
        assert f"| y50m-conc | concurrent_default_c6 | {metric} |" in verdict
    assert len((tmp_path / "out" / "timeline.tsv").read_text().splitlines()) > 1
    assert gate.p_cores() >= 1  # the --threads default: P-cores on macOS, every core elsewhere
    # Extras run after the tier in table order, once; the full tier holds them all
    names = [name for _, name, _ in gate.steps("quick", extra=["y50m-recommend", "ml32m-kernel", "y500m-lat"])]
    assert names[len(gate.steps("quick")) :] == ["ml32m-kernel", "y50m-recommend"]
    full = {name: a for _, name, a in gate.steps("full", extra=["ml32m-lat"])}
    assert len(full) == len(gate.steps("full")) and {"y500m-lat", "y50m-conc", "y50m-recommend"} <= set(full)
    assert full["y500m-lat"] == ["serve", *gate.Y500, *full["ml32m-lat"][1 + len(gate.ML) :]]


@GATE_OS
def test_gate_rerun_refuse_and_cpu_time(monkeypatch, tmp_path):
    # A step hit by background CPU is rerun once and the rerun stands in for it; a second run in the same
    # dir is refused; ps's CPU time parses on both platforms
    monkeypatch.syspath_prepend(str(BENCH))
    monkeypatch.chdir(tmp_path)
    import gate

    assert gate.cpu_seconds("1-02:03:04") == 93784 and gate.cpu_seconds("12:34.56") == 754.56
    monkeypatch.setattr(gate, "SAMPLE_S", 0.2)
    monkeypatch.setattr(gate, "background_cpu", lambda *a: 500.0)
    monkeypatch.setattr(gate, "steps", lambda *a: [(1, "small", ["small", "--cases", "dot_product", "--reps", "1"])])
    args = ["quick", "--base", sys.executable, "--cand", sys.executable, "--tag", "r", "--output-dir", "out"]
    gate.main(args)
    steps = [s.split("\t")[0] for s in (tmp_path / "out" / "steps.tsv").read_text().splitlines()[1:]]
    assert steps == ["r-small", "r-small-rerun"]
    rows = [r for r in (tmp_path / "out" / "verdict.md").read_text().splitlines() if r.startswith("| small |")]
    assert rows and all(r.rstrip(" |").endswith("noisy rerun") for r in rows)
    with pytest.raises(SystemExit):
        gate.main(args)


CROSSLIB = ["sparse_dot_topn", "sp_matmul_rs", "implicit", "sklearn", "lenskit", "scipy"]


def _crosslib(name, monkeypatch):
    """The library's adapter, or a skip (the libraries come from the overlay: make bench-crosslib-test)."""
    monkeypatch.syspath_prepend(str(BENCH))
    import libraries

    lib = libraries.LIBRARIES[name]
    for module in {lib.module} | {e.split(":")[0] for e in lib.entries.values()}:  # scipy's cosine is sklearn's
        pytest.importorskip(module)
    return lib, "1" if name == "scipy" else "2"  # LensKit's threads are set once per process: one count


@pytest.fixture
def small_urm(monkeypatch):
    """The synthetic dataset at the mapping check's size (3000 x 1500): scipy's full product and a dense
    float64 reference stay small."""
    monkeypatch.syspath_prepend(str(BENCH))
    import loaders

    URM = loaders.make_urm(n_users=3000, n_items=1500, nnz=90_000)
    monkeypatch.setattr(loaders, "make_urm", lambda: URM)
    return URM


@pytest.mark.parametrize("name", CROSSLIB)
def test_crosslib_check_and_params(run, small_urm, monkeypatch, name):
    lib, threads = _crosslib(name, monkeypatch)
    seen = {}  # entry -> kwargs of every call

    for entry in set(lib.entries.values()):
        module, attr = entry.split(":")
        real = getattr(importlib.import_module(module), attr)
        if isinstance(real, type):
            # A class: wrap its __init__ in place (replacing the class would break the library's own
            # references to it, e.g. implicit's CosineRecommender.fit calls ItemItemRecommender.fit)
            def spy_init(entry, cls, init):
                @functools.wraps(init)  # sklearn reads the __init__ signature
                def wrapped(self, *args, **kwargs):
                    if type(self) is cls:
                        seen.setdefault(entry, []).append(kwargs)
                    init(self, *args, **kwargs)

                return wrapped

            monkeypatch.setattr(real, "__init__", spy_init(entry, real, real.__init__))
        else:

            def call(*args, _entry=entry, _real=real, **kwargs):
                seen.setdefault(_entry, []).append(kwargs)
                return _real(*args, **kwargs)

            monkeypatch.setattr(importlib.import_module(module), attr, call)
    rep = run("crosslib", "--library", name, "--threads", threads, "--check", "--rounds", "2")
    assert set(rep["cases"]) == set(lib.similarities)
    params = {c: {k: v for k, v in case["params"].items() if k != "input"} for c, case in rep["cases"].items()}
    for entry in set(lib.entries.values()):  # params recorded == params passed, at every entry point
        recorded = [params[c] for c, e in lib.entries.items() if e == entry]
        calls = seen.get(entry, [])
        assert all(kw in recorded for kw in calls) and all(p in calls for p in recorded)
    assert rep["info"]["library"] == name and rep["info"]["threads"] == int(threads)
    for case in rep["cases"].values():
        assert len(case["rounds"]) == 2 and all(r["check"]["failures"] == 0 for r in case["rounds"])
        assert case["check"]["overlap"] > 0.95
    if name == "lenskit":
        assert rep["cases"]["cosine_binary"]["dataset_s"] > 0


@pytest.mark.parametrize("name", CROSSLIB)
def test_crosslib_vs_dense_float64(small_urm, monkeypatch, name):
    # The check above rests on similaripy: this one on a dense float64 reference
    lib, threads = _crosslib(name, monkeypatch)
    import scipy.sparse as sp
    import workloads

    k = 100
    for similarity in lib.similarities:
        URM = small_urm.copy()
        if similarity == "cosine_binary":
            URM.data[:] = 1
        D = URM.T.toarray().astype(np.float64)
        if similarity != "dot_product":
            D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-300)
        full = D @ D.T
        top = np.argpartition(-full, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(full.shape[0]), k)
        ref = sp.csr_array((np.take_along_axis(full, top, axis=1).ravel(), (rows, top.ravel())), shape=full.shape)
        ref.eliminate_zeros()
        _, call = lib.prepare(URM, similarity, k, int(threads), lib.entry(similarity))
        out, _ = call()
        check = workloads.check_output(lib, ref, out, k)
        assert check["failures"] == 0, (similarity, check["first_failures"])


def test_compare_forgives_scores_below_the_cut_off(monkeypatch):
    # A library with a cut-off (LensKit min_sim 1e-6) drops a reference score far below it: not a failure
    monkeypatch.syspath_prepend(str(BENCH))
    import scipy.sparse as sp
    from parity_kernel import compare

    ref = sp.csr_array(np.array([[0.0, 0.5, 4e-7]]))
    new = sp.csr_array(np.array([[0.0, 0.5, 0.0]]))
    assert compare(ref, new, 100, threshold=1e-6)[2] == []
    assert compare(ref, new, 100)[2]  # no cut-off: still a failure
