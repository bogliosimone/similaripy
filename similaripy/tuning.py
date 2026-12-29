"""
Helpers to tune an item-KNN model (experimental: it may change with a
migration note). One import path: `from similaripy import tuning`.

`suggest` draws one configuration from a ready search space, `build` makes the
model of a configuration, `histories` the user histories to recommend from.
The split, the metric and the search loop stay yours: nothing here sees your
validation data. Made for Optuna, but not a dependency: `suggest` only calls
the `suggest_*` methods of the trial it gets.

A configuration (`params`) is a plain dict, ready for JSON, with every step:
one event per user and item, a time decay, a normalization of the user rows,
the similarity, then an exponent and a row normalization of its values.
"""

import datetime
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import normalization, similarity
from .preprocessing import interactions_to_urm, time_decay, urm_to_histories
from .serving import SparseKNN

__all__ = ["build", "histories", "suggest"]

# The search space, written as a caller writes `space`: a tuple is a range, a list the choices,
# anything else a fixed value. Every name is a key of `params`.

# The arguments that only some similarities have.
_OWN: dict[str, dict[str, Any]] = {
    "dot_product": {},
    "cosine": {},
    "asymmetric_cosine": {"alpha": (0.0, 1.0)},
    "tversky": {"alpha": (0.0, 2.0), "beta": (0.0, 2.0)},
    "jaccard": {},
    "dice": {},
    "p3alpha": {"alpha": (0.1, 2.0)},
    "rp3beta": {"alpha": (0.1, 2.0), "beta": (0.0, 2.0)},
    "s_plus": {
        "tversky_weight": (0.0, 1.0),  # cosine_weight = 1 - tversky_weight: the shrink sets the scale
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
_SYMMETRIC = ("cosine", "jaccard", "dice")
# No denominator of the similarity levels their rows: L1 by row does (then S is served, not S.T).
_UNSCALED = ("dot_product", "p3alpha", "rp3beta")
_NO_SHRINK = ("dot_product", "p3alpha")  # the default shrink type does nothing there

_HALF_LIFE = (0.25, 10_000.0)  # days; the top is as good as no decay

# Drawn on a log scale; the other numbers on a linear one.
_LOG = {
    "bm25_k1",
    "history_half_life",
    "k",
    "model_half_life",
    "popularity_weight",
    "shrink",
    "similarity_exponent",
}
_CHOICES: dict[str, list] = {
    "duplicates": ["last", "sum"],
    "normalization": ["none", "tfidf", "bm25"],
    "shrink_type": ["stabilized", "bayesian", "additive"],
    "similarity_norm": ["none", "l1"],
    "transpose": [False, True],
    "input_neighbor_norm": ["none", "l1"],
    "input_row_norm": ["none", "l1"],
}
# Searched only next to a value of another parameter, else fixed: name -> (that parameter, its value, the fixed value).
_ONLY_WITH = {
    "bm25_k1": ("normalization", "bm25", 1.2),
    "bm25_b": ("normalization", "bm25", 0.75),
    "input_row_norm": ("input_neighbor_norm", "l1", "none"),
    "input_neighbor_exponent": ("input_neighbor_norm", "l1", 1.0),
    "input_row_exponent": ("input_row_norm", "l1", 1.0),
}
_TVERSKY_PAIR = {"tversky": ("alpha", "beta"), "s_plus": ("tversky_alpha", "tversky_beta")}

# The weight of an event that decayed to nothing: its item still counts as seen.
_SEEN = 1e-30


def _default_space(name: str, decay: bool) -> dict[str, Any]:
    """The space of one similarity, in the order the steps run."""
    if name not in _OWN:
        raise ValueError(f"similarity must be one of {list(_OWN)}, got {name!r}")
    exponent = (0.25, 2.0) if name in (*_SYMMETRIC, "dot_product") else 1.0
    return {
        "duplicates": "last",
        **({"model_half_life": _HALF_LIFE, "history_half_life": _HALF_LIFE} if decay else {}),
        "normalization": _CHOICES["normalization"],
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
        "k": (5, 1000),
        "shrink": 0.0 if name in _NO_SHRINK else (0.1, 1000.0),
        "shrink_type": "stabilized",
        **_OWN[name],
        "similarity_exponent": exponent,
        "similarity_norm": "l1" if name in _UNSCALED else "none",
        # S or S.T: the data decides for the symmetric ones; for the asymmetric ones their own arguments do its job
        "transpose": _CHOICES["transpose"] if name in _SYMMETRIC else name not in _UNSCALED,
    }


def _plain(x):
    """A numpy scalar as its Python value (JSON takes no other)."""
    return x.item() if isinstance(x, np.generic) else x


def _is_choice(name: str, x) -> bool:
    return any(type(x) is type(c) and x == c for c in _CHOICES[name])  # the type too: 1 == True


def _checked(name: str, spec):
    """A caller's entry of `space`, in Python values; an error names the parameter."""
    if isinstance(spec, tuple):
        if name in _CHOICES:
            raise ValueError(f"space[{name!r}] must be one of {_CHOICES[name]}, or a list of them, got {spec!r}")
        if len(spec) != 2:
            raise ValueError(f"space[{name!r}] must be a (low, high) range, a list or one value, got {spec!r}")
        out = tuple(_plain(x) for x in spec)
    else:
        out = [_plain(x) for x in spec] if isinstance(spec, list) else _plain(spec)
    for x in out if isinstance(out, (list, tuple)) else [out]:
        if name in _CHOICES:
            if not _is_choice(name, x):
                raise ValueError(f"space[{name!r}] must be one of {_CHOICES[name]}, or a list of them, got {spec!r}")
        elif not isinstance(x, (int, float)) or isinstance(x, bool):
            raise TypeError(f"space[{name!r}] takes numbers, got {spec!r}")
    if isinstance(out, tuple) and not (out[0] <= out[1] and (out[0] > 0 or name not in _LOG) and math.isfinite(out[1])):
        log = " with low > 0 (a log scale)" if name in _LOG else ""
        raise ValueError(f"space[{name!r}] must be a finite (low, high) range{log}, got {spec!r}")
    return out


def _draw(trial, name: str, spec, tidy: bool):
    """The value of one parameter. `tidy`: 2 significant digits on a log scale, 2 decimals on a linear one."""
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)
    if not isinstance(spec, tuple):
        return spec
    low, high = spec
    log = name in _LOG
    x = (trial.suggest_int if name == "k" else trial.suggest_float)(name, low, high, log=log)
    if tidy:
        x = min(max(type(x)(float(f"{x:.2g}")) if log else round(x, 2), low), high)
    return x


def _valid_beta(alpha: float, beta: float) -> float:
    """`beta` moved into the range where the Tversky denominator is > 0 for every pair of weighted rows
    (4 alpha beta > (1 - alpha - beta)^2 once alpha + beta > 1), 1% off its ends (float32 in the core)."""
    if alpha + beta <= 1:
        return beta
    low, high = (alpha**0.5 - 1) ** 2, (alpha**0.5 + 1) ** 2
    margin = 0.01 * (high - low)
    return min(max(beta, low + margin), high - margin)


def suggest(trial: Any, similarity: str, *, decay: bool = True, space: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    One configuration to try, drawn from the search space of a similarity.

    Examples:
        ```python
        def objective(trial):
            params = tuning.suggest(trial, "rp3beta")
            trial.set_user_attr("params", params)  # the configuration as built: keep it, not study.best_params
            model = tuning.build(params, train.user, train.item, timestamps=train.ts)
            user_ids, histories, weights = tuning.histories(params, train.user, train.item, timestamps=train.ts)
            ids, _ = model.recommend_batch(histories, weights=weights, k=10)
            return my_metric(user_ids, ids)  # yours

        # change or fix a part of the space: the rest keeps its default
        params = tuning.suggest(trial, "rp3beta", space={"k": (5, 200), "normalization": ["none", "bm25"], "beta": 0.4})
        ```

    Args:
        trial: an Optuna trial, or any object with its `suggest_float`,
            `suggest_int` and `suggest_categorical`.
        similarity: the name of a function of `similaripy.similarity`, e.g.
            "asymmetric_cosine" or "rp3beta" (good ones to start with).
        decay: weight the events by their age, in the model and in the
            histories (`build` and `histories` then need timestamps).
        space: replaces the default of the parameters it names: a tuple
            `(low, high)` is a range, a list the choices, anything else a
            fixed value. Used exactly as given; the defaults are rounded (2
            significant digits, or 2 decimals on a linear scale). "bm25_k1"
            and "bm25_b" count only when BM25 is drawn.

            Every similarity: "duplicates" ("last" event of a user and item,
            or their "sum"), "model_half_life" and "history_half_life" (days,
            a fixed `math.inf` = no decay), "normalization" ("none", "tfidf"
            with `idf_mode="bm25"`, "bm25"),
            "bm25_k1", "bm25_b", "k", "shrink", "shrink_type",
            "similarity_exponent", "similarity_norm" ("none", "l1"),
            "transpose" (serve `S.T`), and the similarity's own arguments,
            e.g. "alpha".

    Returns:
        params: every step with its value, for `build` and `histories`; only
            Python strings, numbers and booleans.

    Raises:
        TypeError: on a value of `space` that isn't a number where one is
            needed.
        ValueError: on an unknown similarity, a name or a choice in `space`
            that doesn't exist, or an empty range.

    Note:
        The Tversky arguments must keep a positive denominator: the default
        `beta` is moved to the closest valid value for its `alpha`. With your
        own `beta`, `build` raises on a pair that isn't valid.
    """
    defaults = _default_space(similarity, decay)
    space = {} if space is None else space
    if unknown := sorted(set(space) - set(defaults), key=str):
        raise ValueError(f"space has names {similarity!r} doesn't take here: {unknown}; it takes {list(defaults)}")
    specs = {**defaults, **{name: _checked(name, spec) for name, spec in space.items()}}

    params: dict[str, Any] = {"similarity": similarity, "decay": decay}
    for name, spec in specs.items():
        if name in _ONLY_WITH and isinstance(spec, (list, tuple)):
            other, value, fixed = _ONLY_WITH[name]
            # A caller's own input_* choice counts without the L1 step too; BM25's arguments never do without BM25.
            if params[other] != value and (name not in space or other == "normalization"):
                params[name] = fixed
                continue
        params[name] = _draw(trial, name, spec, tidy=name not in space)

    if similarity in _TVERSKY_PAIR:
        alpha, beta = _TVERSKY_PAIR[similarity]
        if beta not in space:
            params[beta] = _valid_beta(params[alpha], params[beta])
    if similarity == "s_plus":
        params["cosine_weight"] = 1.0 - params["tversky_weight"]
    return params


def _check_params(params: dict[str, Any]) -> None:
    """Every key of a configuration, and no other: a missing step would change the model silently."""
    if not isinstance(params, dict) or not {"similarity", "decay"} <= params.keys():
        raise ValueError(
            "params must be a dict from `tuning.suggest` (with Optuna, keep it with `trial.set_user_attr`: "
            "`study.best_params` misses the fixed steps and holds the values before rounding)"
        )
    known = {"similarity", "decay", *_default_space(params["similarity"], params["decay"])}
    if params["similarity"] == "s_plus":
        known.add("cosine_weight")
    if params.keys() != known:
        missing, unknown = sorted(known - params.keys()), sorted(params.keys() - known, key=str)
        raise ValueError(f"params must be a dict from `tuning.suggest`: missing {missing}, unknown {unknown}")
    for name in _CHOICES.keys() & known:  # e.g. "BM25" from an edited file would mean no normalization
        if not _is_choice(name, params[name]):
            raise ValueError(f"params[{name!r}] must be one of {_CHOICES[name]}, got {params[name]!r}")


def _urm(params, users, items, timestamps, half_life: str, reference, floor: float = 0.0):
    """The URM of the events, decayed, repeated pairs merged, with its id maps. `reference` as in `time_decay`,
    None = the latest event."""
    if not params["decay"]:
        return interactions_to_urm(users, items, duplicates=params["duplicates"])
    if timestamps is None:
        raise ValueError("these params decay the events: pass timestamps, or tune with `suggest(..., decay=False)`")
    t = np.asarray(timestamps)
    naive = t.dtype.kind == "O" and all(isinstance(x, datetime.datetime) and x.tzinfo is None for x in t.flat)
    if naive or not t.size:  # a list of Python datetimes, e.g. one live user's; or no event yet
        t = t.astype("datetime64[us]")
    if t.dtype.kind != "M":  # numbers would need a unit, and a wrong one is silent
        raise TypeError(
            f"timestamps must be datetimes, got dtype {t.dtype} (numbers: `.astype('datetime64[s]')`, or [ms]; "
            "strings: `pd.to_datetime`; timezone-aware: `.dt.tz_convert(None)`)"
        )
    if reference is None:
        reference = t.max() if t.size else np.datetime64(0, "s")
    by_user = users if isinstance(reference, str) else None  # "user_latest"
    w = time_decay(t, reference=reference, scale=params[half_life] * 86_400, users=by_user)
    return interactions_to_urm(users, items, np.maximum(w, floor), timestamps=t, duplicates=params["duplicates"])


def build(
    params: dict[str, Any],
    users: ArrayLike,
    items: ArrayLike,
    *,
    timestamps: ArrayLike | None = None,
    reference: np.datetime64 | datetime.datetime | None = None,
) -> SparseKNN:
    """
    The model of a configuration, from one entry per event.

    Examples:
        ```python
        model = tuning.build(params, log.user, log.item, timestamps=log.ts)
        model.save_model("models/v1")  # keep params next to it, e.g. as JSON
        ```

    Args:
        params: a configuration from `suggest`.
        users: one integer user id per event.
        items: one integer item id per event.
        timestamps: one datetime per event; needed with a decay, not read
            without one.
        reference: the time the ages of the events are measured from; None =
            the latest event. Set it if a wrong date in the future would make
            every other event look old; events after it count as new.

    Returns:
        model: a `SparseKNN` with your item ids.

    Raises:
        TypeError: on timestamps or a reference that aren't datetimes, or
            non-integer ids.
        ValueError: on params that `suggest` didn't make, a decay without
            timestamps, lengths that don't match, or values a similarity
            refuses (e.g. out of the float32 range, with no shrink and a very
            short half-life).
    """
    _check_params(params)
    if isinstance(reference, str):  # `time_decay`'s "user_latest" is for histories
        raise TypeError(f"reference must be a datetime or None, got {reference!r}")
    URM, _, item_ids = _urm(params, users, items, timestamps, "model_half_life", reference)
    if params["normalization"] == "bm25":
        URM = normalization.bm25(URM, k1=params["bm25_k1"], b=params["bm25_b"])
    elif params["normalization"] == "tfidf":
        # The default IDF ("smooth") is <= 0 for an item nearly every user has: this one is the same but there
        URM = normalization.tfidf(URM, idf_mode="bm25")
    name = params["similarity"]
    arguments = [*_OWN[name], "k", "shrink", "shrink_type", *(["cosine_weight"] if name == "s_plus" else [])]
    items_users = URM.T  # ty: ignore[invalid-attribute-access]  (scipy-stubs: no .T on a csr_array)
    S = getattr(similarity, name)(items_users, **{a: params[a] for a in arguments})
    if params["similarity_exponent"] != 1:
        S.data **= params["similarity_exponent"]
    if params["similarity_norm"] == "l1":
        S = normalization.normalize(S, norm="l1")
    if params["transpose"]:
        S = S.T  # ty: ignore[invalid-attribute-access]
    return SparseKNN(S, ids=item_ids)


def histories(
    params: dict[str, Any],
    users: ArrayLike,
    items: ArrayLike,
    *,
    timestamps: ArrayLike | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Each user's history with its weights, as a configuration wants it, for
    `SparseKNN.recommend_batch`.

    Examples:
        ```python
        user_ids, histories, weights = tuning.histories(params, log.user, log.item, timestamps=log.ts)
        ids, scores = model.recommend_batch(histories, weights=weights, k=10)  # element u: user_ids[u]
        ```

    Args:
        params: the configuration of the model.
        users: one integer user id per event.
        items: one integer item id per event.
        timestamps: one datetime per event; needed with a decay (ages are
            measured from each user's latest event), not read without one.

    Returns:
        user_ids: int64, sorted: `user_ids[u]` is the user of element `u`.
        histories: one int64 array of distinct item ids per user, in id order
            (to shorten a history, keep its largest weights).
        weights: one float32 array of weights per user, all above 0: an item
            that decayed to nothing still counts as seen.

    Raises:
        TypeError: on timestamps that aren't datetimes, or non-integer ids.
        ValueError: on params that `suggest` didn't make, a decay without
            timestamps, or lengths that don't match.
    """
    _check_params(params)
    URM, user_ids, item_ids = _urm(params, users, items, timestamps, "history_half_life", "user_latest", floor=_SEEN)
    return user_ids, *urm_to_histories(URM, item_ids=item_ids)
