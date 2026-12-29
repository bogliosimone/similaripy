"""`similaripy.tuning`: the search space, `build` against the same steps by hand, `histories` against a
plain-Python reference. A small fake trial stands for Optuna's (one test runs a real study, if installed)."""

import datetime
import json
import math

import numpy as np
import pytest

import similaripy as sim
from similaripy import normalization, similarity, tuning
from similaripy.preprocessing import interactions_to_urm, time_decay
from similaripy.serving import SparseKNN

DAY = 86_400
SIMILARITIES = similarity.__all__


class FakeTrial:
    """The three methods `suggest` calls, on a random generator; `asked` = the parameters searched."""

    def __init__(self, seed=0):
        self.rng, self.asked = np.random.default_rng(seed), {}

    def suggest_float(self, name, low, high, *, log=False):
        self.asked[name] = (low, high, log)
        x = math.exp(self.rng.uniform(math.log(low), math.log(high))) if log else self.rng.uniform(low, high)
        return min(max(x, low), high)

    def suggest_int(self, name, low, high, *, log=False):
        return round(self.suggest_float(name, low, high, log=log))

    def suggest_categorical(self, name, choices):
        self.asked[name] = list(choices)
        return choices[self.rng.integers(len(choices))]


def _log(n=3000, seed=0):
    """Users 0..59, items 1000, 1007, ... (popular ones first), 300 days, many repeated pairs."""
    rng = np.random.default_rng(seed)
    users, items = rng.integers(0, 60, n), (rng.zipf(1.3, n) % 70) * 7 + 1000
    return users, items, np.datetime64("2026-01-01T00:00:00") + rng.integers(0, 300 * DAY, n)


def _same(a, b, histories, weights):
    """The two models give the same answers, bit for bit."""
    for x, y in zip(
        a.recommend_batch(histories, weights=weights, k=20), b.recommend_batch(histories, weights=weights, k=20)
    ):
        assert [r.tolist() for r in x] == [r.tolist() for r in y]


@pytest.mark.parametrize("name", SIMILARITIES)
@pytest.mark.parametrize("decay", [True, False])
def test_every_similarity_runs(name, decay):
    users, items, ts = _log()
    seen = {u: set(items[users == u].tolist()) for u in np.unique(users).tolist()}
    for seed in range(8):
        params = tuning.suggest(FakeTrial(seed), name, decay=decay)
        assert json.loads(json.dumps(params)) == params
        t = ts if decay else None
        model = tuning.build(params, users, items, timestamps=t)
        user_ids, histories, weights = tuning.histories(params, users, items, timestamps=t)
        assert user_ids.tolist() == sorted(seen)
        ids, scores = model.recommend_batch(histories, weights=weights, k=10)
        for u, h, r, s in zip(user_ids.tolist(), histories, ids, scores):
            assert set(h.tolist()) == seen[u] and not seen[u] & set(r.tolist()) and np.isfinite(s).all()
        assert any(len(r) for r in ids)


def test_space_covers_the_similarity_functions():
    """Every similarity of the library, with arguments its function takes."""
    assert sorted(tuning._OWN) == sorted(SIMILARITIES)
    X = interactions_to_urm(*_log()[:2])[0]
    for name in SIMILARITIES:
        params = tuning.suggest(FakeTrial(), name)
        own = {a: params[a] for a in tuning._OWN[name]}
        getattr(similarity, name)(X.T, k=5, **own)  # TypeError on an unknown argument


def test_build_is_the_steps_by_hand():
    users, items, ts = _log()
    params = tuning.suggest(
        FakeTrial(),
        "cosine",
        space={
            "model_half_life": 40,
            "normalization": "bm25",
            "bm25_k1": 0.9,
            "k": 15,
            "shrink": 3.5,
            "similarity_exponent": 0.5,
            "similarity_norm": "l1",
            "transpose": True,
        },
    )
    w = time_decay(ts, reference=ts.max(), scale=40 * DAY)
    URM, _, item_ids = interactions_to_urm(users, items, w, timestamps=ts, duplicates="last")
    S = similarity.cosine(normalization.bm25(URM, k1=0.9).T, k=15, shrink=3.5)
    S.data **= 0.5
    by_hand = SparseKNN(normalization.normalize(S, norm="l1").T, ids=item_ids)
    _, histories, weights = tuning.histories(params, users, items, timestamps=ts)
    _same(tuning.build(params, users, items, timestamps=ts), by_hand, histories, weights)

    # another graph: no decay (each pair counts once), tf-idf, S itself, the similarity's own arguments
    fixed = {"normalization": "tfidf", "k": 9, "shrink": 0, "alpha": 0.7, "beta": 0.4, "similarity_norm": "none"}
    params = tuning.suggest(FakeTrial(), "rp3beta", decay=False, space=fixed)
    URM = normalization.tfidf(normalization.binarize(URM), idf_mode="bm25")
    by_hand = SparseKNN(similarity.rp3beta(URM.T, k=9, alpha=0.7, beta=0.4), ids=item_ids)
    _same(tuning.build(params, users, items), by_hand, histories, weights)

    # s_plus: every argument away from its default, with the decayed weights of a repeated pair summed
    own = {
        "tversky_weight": 0.3,
        "popularity_weight": 0.2,
        "tversky_alpha": 0.6,
        "tversky_beta": 0.5,
        "cosine_row_exponent": 0.4,
        "cosine_neighbor_exponent": 0.7,
        "popularity_row_exponent": 0.2,
        "popularity_neighbor_exponent": 0.3,
        "input_neighbor_norm": "l1",
        "input_row_norm": "l1",
        "input_neighbor_exponent": 0.8,
        "input_row_exponent": 0.9,
    }
    assert own.keys() == tuning._OWN["s_plus"].keys()
    arguments = {**own, "k": 12, "shrink": 0.4, "shrink_type": "bayesian"}
    steps = {"duplicates": "sum", "model_half_life": 40, "normalization": "bm25", "bm25_b": 0.2, "transpose": False}
    params = tuning.suggest(FakeTrial(), "s_plus", space={**arguments, **steps})
    URM = normalization.bm25(interactions_to_urm(users, items, w)[0], b=0.2)
    by_hand = SparseKNN(similarity.s_plus(URM.T, cosine_weight=0.7, **arguments), ids=item_ids)
    _same(tuning.build(params, users, items, timestamps=ts), by_hand, histories, weights)


def test_reference_and_duplicates():
    users, items, ts = _log()
    space = {"normalization": "bm25", "model_half_life": 20, "k": 50, "shrink": 5, "transpose": False}
    params = tuning.suggest(FakeTrial(), "cosine", space=space)
    _, histories, weights = tuning.histories(params, users, items, timestamps=ts)
    model = tuning.build(params, users, items, timestamps=ts)
    _same(model, tuning.build(params, users, items, timestamps=ts, reference=ts.max()), histories, weights)
    late = tuning.build(params, users, items, timestamps=ts, reference=np.datetime64("2030-01-01"))
    batch = {"weights": weights, "k": 5}
    a, b = model.recommend_batch(histories, **batch), late.recommend_batch(histories, **batch)
    assert any(x.tolist() != y.tolist() for x, y in zip(a[1], b[1]))  # BM25 and the shrink see the size of the weights

    # "sum": the weights of a repeated pair add up
    params = tuning.suggest(FakeTrial(), "cosine", decay=False, space={"duplicates": "sum"})
    _, histories, weights = tuning.histories(params, [1, 1, 1], [10, 11, 10])
    assert histories[0].tolist() == [10, 11] and weights[0].tolist() == [2.0, 1.0]
    params = tuning.suggest(FakeTrial(), "cosine", decay=False)
    assert tuning.histories(params, [1, 1, 1], [10, 11, 10])[2][0].tolist() == [1.0, 1.0]


def test_histories_match_reference():
    """Each item's last event, aged from the user's latest one; the live formula of the docs."""
    users, items, ts = _log()
    params = tuning.suggest(FakeTrial(), "cosine", space={"history_half_life": 12.5})
    user_ids, histories, weights = tuning.histories(params, users, items, timestamps=ts)
    for u, h, w in zip(user_ids, histories, weights):
        mine = users == u
        last = {}
        for i, t in sorted(zip(items[mine].tolist(), ts[mine])):
            last[i] = t
        days = [(ts[mine].max() - last[i]) / np.timedelta64(1, "D") for i in h.tolist()]
        assert h.tolist() == sorted(last)
        np.testing.assert_allclose(w, 0.5 ** (np.array(days) / 12.5), rtol=1e-5)
    # one live user alone: the same as in the batch
    mine = users == user_ids[7]
    one = tuning.histories(params, users[mine], items[mine], timestamps=ts[mine])
    assert one[1][0].tolist() == histories[7].tolist() and one[2][0].tolist() == weights[7].tolist()


def test_python_datetimes():
    """One live user's events as plain lists; none yet = no history."""
    params = tuning.suggest(FakeTrial(), "cosine", space={"history_half_life": 1})
    days = [datetime.datetime(2026, 1, 1), datetime.datetime(2026, 1, 3)]
    _, histories, weights = tuning.histories(params, [1, 1], [10, 11], timestamps=days)
    assert histories[0].tolist() == [10, 11] and weights[0].tolist() == [0.25, 1.0]
    user_ids, histories, weights = tuning.histories(params, [], [], timestamps=[])
    assert (user_ids.tolist(), histories, weights) == ([], [], [])
    for wrong in ([d.replace(tzinfo=datetime.UTC) for d in days], ["2026-01-01", days[1]]):
        with pytest.raises(TypeError, match="must be datetimes"):
            tuning.histories(params, [1, 1], [10, 11], timestamps=wrong)


def test_an_item_every_user_has():
    """Its weight stays above 0 under both normalizations (the default TF-IDF one is negative: refused by
    some Tversky pairs, lost to the others)."""
    users, items = np.repeat(np.arange(8), 2), np.stack([np.full(8, 1), np.arange(8) % 3 + 2], axis=1).ravel()
    assert (normalization.tfidf(interactions_to_urm(users, items)[0]).data < 0).any()
    for name in SIMILARITIES:
        for kind in ("tfidf", "bm25"):
            params = tuning.suggest(FakeTrial(3), name, decay=False, space={"normalization": kind, "k": 5})
            ids, _ = tuning.build(params, users, items).recommend([2], k=5)
            assert 1 in ids, (name, kind)


def test_fully_decayed_items_stay_seen():
    """A weight that is 0 in float32 would drop the item from the history, and recommend it again."""
    ts = np.array(["2020-01-01", "2026-01-01"], "datetime64[s]")
    params = tuning.suggest(FakeTrial(), "cosine", space={"history_half_life": 0.25})
    assert time_decay(ts, reference=ts[1], scale=0.25 * DAY)[0] == 0
    _, histories, weights = tuning.histories(params, [5, 5], [10, 11], timestamps=ts)
    assert histories[0].tolist() == [10, 11] and 0 < weights[0][0] < 1e-20 and weights[0][1] == 1


def test_default_space():
    """The whole space of every similarity: a change here changes every user's search."""
    common = {
        "duplicates": "last",
        "model_half_life": (0.25, 10_000.0),
        "history_half_life": (0.25, 10_000.0),
        "normalization": ["none", "tfidf", "bm25"],
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
        "k": (5, 1000),
        "shrink": (0.1, 1000.0),
        "shrink_type": "stabilized",
        "similarity_exponent": 1.0,
        "similarity_norm": "none",
        "transpose": True,
    }
    symmetric = {"similarity_exponent": (0.25, 2.0), "transpose": [False, True]}
    graph = {"similarity_norm": "l1", "transpose": False}
    own = {
        "dot_product": {**graph, "shrink": 0.0, "similarity_exponent": (0.25, 2.0)},
        "cosine": symmetric,
        "asymmetric_cosine": {"alpha": (0.0, 1.0)},
        "tversky": {"alpha": (0.0, 2.0), "beta": (0.0, 2.0)},
        "jaccard": symmetric,
        "dice": symmetric,
        "p3alpha": {**graph, "shrink": 0.0, "alpha": (0.1, 2.0)},
        "rp3beta": {**graph, "alpha": (0.1, 2.0), "beta": (0.0, 2.0)},
        "s_plus": {
            "tversky_weight": (0.0, 1.0),
            "popularity_weight": (1e-4, 1e4),
            "tversky_alpha": (0.0, 2.0),
            "tversky_beta": (0.0, 2.0),
            "cosine_row_exponent": (0.0, 1.0),
            "cosine_neighbor_exponent": (0.0, 1.0),
            "popularity_row_exponent": (0.0, 2.5),
            "popularity_neighbor_exponent": (0.0, 1.0),
            "input_neighbor_norm": ["none", "l1"],
            "input_row_norm": ["none", "l1"],
            "input_neighbor_exponent": (0.1, 1.5),
            "input_row_exponent": (0.1, 1.5),
        },
    }
    assert sorted(own) == sorted(SIMILARITIES)
    log = {"model_half_life", "history_half_life", "k", "shrink", "similarity_exponent", "popularity_weight"}
    for name in SIMILARITIES:
        space = {**common, **own[name]}
        assert tuning._default_space(name, True) == space, name
        no_decay = {n: v for n, v in space.items() if not n.endswith("half_life")}
        assert tuning._default_space(name, False) == no_decay, name
        # what the trial is asked is that space
        for seed in range(10):
            trial = FakeTrial(seed)
            params = tuning.suggest(trial, name)
            for n, asked in trial.asked.items():
                assert asked == (space[n] if isinstance(space[n], list) else (*space[n], n in log)), (name, n)
            assert all(params[n] == v for n, v in space.items() if not isinstance(v, (list, tuple)))


def test_defaults_are_rounded():
    for seed in range(50):
        p = tuning.suggest(FakeTrial(seed), "rp3beta")
        assert p["shrink"] == float(f"{p['shrink']:.2g}") and p["model_half_life"] == float(
            f"{p['model_half_life']:.2g}"
        )
        assert p["alpha"] == round(p["alpha"], 2) and p["k"] == int(float(f"{p['k']:.2g}")) and 5 <= p["k"] <= 1000


def test_own_space_is_kept_as_given():
    ks = {tuning.suggest(FakeTrial(s), "cosine", space={"k": (101, 104)})["k"] for s in range(60)}
    assert ks == {101, 102, 103, 104}
    for seed in range(100):
        p = tuning.suggest(
            FakeTrial(seed), "tversky", space={"alpha": (0.0, 0.1), "beta": (1.8, 2.0), "shrink": [1, 7]}
        )
        assert 1.8 <= p["beta"] <= 2.0 and p["shrink"] in (1, 7)  # not moved, although the pair isn't valid
    p = tuning.suggest(FakeTrial(), "cosine", space={"k": np.int64(50), "transpose": np.True_, "shrink": np.float64(2)})
    assert (p["k"], p["transpose"], p["shrink"]) == (50, True, 2.0) and json.dumps(p)
    p = tuning.suggest(FakeTrial(), "cosine", space={"history_half_life": math.inf})  # one decay off
    ts = np.array(["2020-01-01", "2026-01-01"], "datetime64[s]")
    assert tuning.histories(p, [5, 5], [10, 11], timestamps=ts)[2][0].tolist() == [1.0, 1.0]


def test_parameters_only_searched_when_they_count():
    space = {"bm25_k1": (0.5, 3.0), "bm25_b": (0.0, 1.0)}
    trial = FakeTrial()
    p = tuning.suggest(trial, "cosine", space={**space, "normalization": "tfidf"})
    assert not trial.asked.keys() & space.keys() and (p["bm25_k1"], p["bm25_b"]) == (1.2, 0.75)
    tuning.suggest(trial, "cosine", space={**space, "normalization": "bm25"})
    assert space.keys() <= trial.asked.keys()
    seen = set()
    for seed in range(60):
        p = tuning.suggest(FakeTrial(seed), "s_plus")
        row, neighbor = p["input_row_norm"], p["input_neighbor_norm"]
        seen.add((row, neighbor))
        assert row == "none" or neighbor == "l1"
        assert (row == "l1" or p["input_row_exponent"] == 1) and (neighbor == "l1" or p["input_neighbor_exponent"] == 1)
        assert p["cosine_weight"] == 1 - p["tversky_weight"]
    assert seen == {("none", "none"), ("none", "l1"), ("l1", "l1")}
    p = tuning.suggest(
        FakeTrial(), "s_plus", space={"input_neighbor_norm": "none", "input_neighbor_exponent": (0.4, 0.6)}
    )
    assert 0.4 <= p["input_neighbor_exponent"] <= 0.6  # the caller's own counts without the L1 step too


@pytest.mark.parametrize("name", ["tversky", "s_plus"])
def test_tversky_pairs_are_valid(name):
    """The default space never gives a pair the core refuses, on weighted input, with s_plus's L1 step too."""
    rng = np.random.default_rng(0)
    X = sim.normalization.bm25(interactions_to_urm(rng.integers(0, 30, 400), rng.integers(0, 20, 400))[0]).T
    a, b = tuning._TVERSKY_PAIR[name]
    moved = 0
    for seed in range(1000):
        p = tuning.suggest(FakeTrial(seed), name)
        own = {x: p[x] for x in tuning._OWN[name]}
        getattr(similarity, name)(X, k=3, **own)
        moved += p[b] != round(p[b], 2)
        assert 0 <= p[a] <= 2 and 0 <= p[b] <= 2
    assert moved  # some pairs needed it


def test_suggest_rejects():
    def bad(error, match, name="cosine", **kw):
        with pytest.raises(error, match=match):
            tuning.suggest(FakeTrial(), name, **kw)

    bad(ValueError, "similarity must be one of", "cosin")
    bad(ValueError, r"doesn't take here: \['kk'\]", space={"kk": 5})
    bad(ValueError, "doesn't take", space={"alpha": 0.5})  # another similarity's
    bad(ValueError, "doesn't take", decay=False, space={"model_half_life": 5})
    bad(ValueError, "doesn't take", "s_plus", space={"cosine_weight": 0.5})
    bad(ValueError, "one of .*bm25", space={"normalization": "BM25"})
    bad(ValueError, "one of .*bm25", space={"normalization": ["none", "bm52"]})
    bad(ValueError, "one of .*bm25", space={"normalization": ("none", "bm25")})
    bad(ValueError, "one of", space={"transpose": 1})
    bad(TypeError, "takes numbers", space={"k": "10"})
    bad(TypeError, "takes numbers", space={"shrink": True})
    bad(TypeError, "takes numbers", space={"shrink": None})
    bad(ValueError, "low > 0", space={"shrink": (0, 10)})
    bad(ValueError, "range", space={"bm25_b": (1.0, 0.0)})
    bad(ValueError, "finite", space={"history_half_life": (1, math.inf)})
    bad(ValueError, "range", space={"k": (5, 10, 20)})


def test_build_and_histories_reject():
    users, items, ts = _log(200)
    params = tuning.suggest(FakeTrial(), "cosine")
    for f in (tuning.build, tuning.histories):
        with pytest.raises(ValueError, match="pass timestamps"):
            f(params, users, items)
        for wrong in (ts.astype("int64"), ts.astype(str)):
            with pytest.raises(TypeError, match="must be datetimes"):
                f(params, users, items, timestamps=wrong)
        with pytest.raises(ValueError, match="study.best_params"):
            f({"k": 5}, users, items, timestamps=ts)
        with pytest.raises(ValueError, match=r"missing \['k'\], unknown \['K'\]"):
            f({("K" if n == "k" else n): v for n, v in params.items()}, users, items, timestamps=ts)
        for wrong in ({"normalization": "BM25"}, {"similarity_norm": "L1"}, {"transpose": 1}):
            with pytest.raises(ValueError, match="must be one of"):
                f({**params, **wrong}, users, items, timestamps=ts)
        with pytest.raises(ValueError, match="similarity must be one of"):
            f({**params, "similarity": "cosin"}, users, items, timestamps=ts)
        with pytest.raises(ValueError):
            f(params, users, items, timestamps=ts[:-1])
        with pytest.raises(ValueError):
            f(params, users, items, timestamps=np.r_[ts[:-1], np.datetime64("NaT", "s")])
    with pytest.raises(TypeError, match="reference must be a datetime"):  # another model, silently
        tuning.build(params, users, items, timestamps=ts, reference="user_latest")
    # no shrink, and items last seen 140 half-lives ago: their weights leave the float32 range
    params = tuning.suggest(
        FakeTrial(), "cosine", space={"shrink": 0, "model_half_life": 0.25, "normalization": "none"}
    )
    old = np.array(["2026-01-01", "2026-01-01", "2026-02-05"], "datetime64[s]")
    with pytest.raises(ValueError, match="float32 range"):
        tuning.build(params, [1, 1, 2], [10, 11, 12], timestamps=old)
    # without a decay the timestamps aren't read: the same call works for both
    params = tuning.suggest(FakeTrial(), "cosine", decay=False)
    tuning.build(params, users, items, timestamps=ts.astype("int64"))
    before = users.copy(), items.copy(), ts.copy()
    tuning.build(tuning.suggest(FakeTrial(), "cosine"), users, items, timestamps=ts)
    assert all((a == b).all() for a, b in zip(before, (users, items, ts)))  # the caller's arrays never change


@pytest.mark.filterwarnings("ignore:Argument ``group``")  # experimental in Optuna
def test_optuna_study():
    optuna = pytest.importorskip("optuna")
    users, items, ts = _log()

    def objective(trial):
        params = tuning.suggest(trial, "cosine", space={"bm25_k1": (0.5, 3.0)})
        trial.set_user_attr("params", params)
        model = tuning.build(params, users, items, timestamps=ts)
        _, histories, weights = tuning.histories(params, users, items, timestamps=ts)
        return float(np.mean([s.sum() for s in model.recommend_batch(histories, weights=weights, k=5)[1]]))

    sampler = optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=5, seed=0)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=15)
    best = study.best_trial
    assert tuning.suggest(best, "cosine", space={"bm25_k1": (0.5, 3.0)}) == best.user_attrs["params"]
