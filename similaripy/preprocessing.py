"""
From interaction logs to the matrices the similarities and the serving engine
take: `interactions_to_urm` (log -> URM + id maps), `interactions_to_histories`
and `urm_to_histories` (log or URM rows -> `recommend_batch` input), and
`time_decay` / `rank_decay` (one decay weight per event, offline and for a
live history). One import path: `from similaripy.preprocessing import ...`.

Ids are integers everywhere, with the same rules as `similaripy.serving`
(strings: map them at your edge, e.g. `pd.factorize`). The caller's arrays
never change. The grouping (a counting sort by user, then each user's row in
parallel) runs in the Rust core.
"""

import datetime
from typing import Literal

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike

from . import _core  # ty: ignore[missing-module-member]  (compiled, no stub)
from ._s_plus import _csr_output, _sparse
from .serving import _check_1d, _check_ids, _opt_ids

__all__ = ["interactions_to_histories", "interactions_to_urm", "rank_decay", "time_decay", "urm_to_histories"]


def _numbers(name: str, x, dtype) -> np.ndarray:
    """A contiguous copy in `dtype`; numbers or bool only (no strings, even numeric ones, as for ids)."""
    a = np.asarray(x)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"{name} must be numbers, got dtype {a.dtype}")
    _check_1d(name, a)
    return np.require(a, dtype, ["C", "A"])  # aligned too: the binding reads it in place


def _timestamps(timestamps) -> np.ndarray:
    """float64, datetime64 of any unit as seconds."""
    t = np.asarray(timestamps)
    if t.dtype.kind == "M":
        t = (t - np.datetime64(0, "s")) / np.timedelta64(1, "s")  # epoch seconds; NaT -> NaN, an error in the core
    elif t.dtype.kind in "iuf":
        t = np.require(np.atleast_1d(t), np.float64, ["C", "A"])  # a scalar = one event
    else:
        raise TypeError(
            f"timestamps must be numbers or datetime64, got dtype {t.dtype} "
            "(strings: `pd.to_datetime` first; timezone-aware: `.dt.tz_convert(None)` first)"
        )
    _check_1d("timestamps", t)
    return t


def _log_ids(name: str, ids) -> np.ndarray:
    """`ids` as the core reads them: int32 in place, any other integer type as int64."""
    ids = _check_ids(name, ids)
    return np.require(ids, ids.dtype if ids.dtype == np.int32 else np.int64, ["C", "A"])


def interactions_to_urm(
    users: ArrayLike,
    items: ArrayLike,
    values: ArrayLike | None = None,
    *,
    timestamps: ArrayLike | None = None,
    duplicates: Literal["sum", "first", "last"] = "sum",
) -> tuple[sp.csr_array, np.ndarray, np.ndarray]:
    """
    The user-item matrix (URM) from one entry per event, with the id maps.

    Examples:
        ```python
        URM, user_ids, item_ids = interactions_to_urm(log.user, log.item)
        # with a time decay: each event weighted by its own age, then summed
        w = time_decay(log.ts, reference=cutoff, scale=30 * 86400)
        URM, user_ids, item_ids = interactions_to_urm(log.user, log.item, w)
        ```

    Args:
        users: one integer user id per event; gaps and unaligned ids are fine.
        items: one integer item id per event.
        values: one finite value per event, e.g. a rating, an event weight
            or a decay weight; None = 1.0 each.
        timestamps: one per event (numbers or datetime64), only to order
            "first" / "last" (ties: input order); None = input order.
        duplicates: what a repeated (user, item) pair keeps: "sum" adds the
            values (counts), "first" / "last" keep the earliest / latest
            event's value.

    Returns:
        URM: float32 CSR matrix (users x items), duplicates merged, pairs
            whose value is 0 in float32 not stored.
        user_ids: int64, sorted: `user_ids[u]` is your id of row `u`.
        item_ids: int64, sorted: `item_ids[j]` is your id of column `j`;
            pass it to `SparseKNN(S, ids=item_ids)`.

    Raises:
        TypeError: on non-integer ids, non-numeric values or timestamps
            of another type.
        ValueError: on lengths that don't match, non-finite values or
            timestamps.

    Note:
        Memory: about 20 bytes per event above the inputs (+ 8 with
        timestamps), plus the output; built in the Rust core.
    """
    indptr, indices, data, user_ids, item_ids = _core.interactions_to_urm(
        users=_log_ids("users", users),
        items=_log_ids("items", items),
        values=None if values is None else _numbers("values", values, np.float64),
        timestamps=None if timestamps is None else _timestamps(timestamps),
        duplicates=duplicates,
    )
    return _csr_output(data, indices, indptr, (user_ids.size, item_ids.size)), user_ids, item_ids


def _lists(offsets, ids, weights) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The core's flat histories as one array of ids and one of weights per user (views, no copy)."""
    if len(offsets) == 1:
        return [], []
    return np.split(ids, offsets[1:-1]), np.split(weights, offsets[1:-1])


def interactions_to_histories(
    users: ArrayLike,
    items: ArrayLike,
    weights: ArrayLike | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Each user's events as a history for `SparseKNN.recommend_batch`, straight
    from the log, e.g. a holdout set: no matrix and no id mapping (ids the
    model doesn't have are ignored by `recommend`).

    Every event stays. Repeated items: `recommend` sums their weights, the
    same scores as through a URM. Events with weight 0 (a decay that reached
    0): they add nothing to the scores, cost almost nothing, and
    `exclude_history` still keeps their items out of the answer.

    Examples:
        ```python
        user_ids, histories, weights = interactions_to_histories(test.user, test.item)
        ids, scores = model.recommend_batch(histories, weights=weights, k=20)  # element u: user_ids[u]
        ```

    Args:
        users: one integer user id per event.
        items: one integer item id per event.
        weights: one finite weight per event, e.g. a `time_decay` /
            `rank_decay`; None = 1.0 each.

    Returns:
        user_ids: int64, sorted: `user_ids[u]` is the user of element `u`.
        histories: one int64 array of item ids per user, in input order.
        weights: one float32 array of weights per user.

    Raises:
        TypeError: on non-integer ids or non-numeric weights.
        ValueError: on lengths that don't match or non-finite weights.
    """
    user_ids, histories = _core.interactions_to_histories(
        users=_log_ids("users", users),
        items=_log_ids("items", items),
        weights=None if weights is None else _numbers("weights", weights, np.float32),
    )
    return user_ids, *_lists(*histories)


def urm_to_histories(URM, *, item_ids: ArrayLike | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Each row of a URM as a history for `SparseKNN.recommend_batch`, e.g. every
    training user, or a benchmark dataset given as a matrix.

    Examples:
        ```python
        histories, weights = urm_to_histories(URM, item_ids=item_ids)
        ids, scores = model.recommend_batch(histories, weights=weights, k=20)  # element u: row u
        ```

    Args:
        URM: user-item sparse matrix; its values become the weights
            (explicit zeros and values that are 0 in float32 dropped).
        item_ids: your id of each column (the `item_ids` of
            `interactions_to_urm`); None = column indices (for `SparseKNN(S)`
            without `ids`).

    Returns:
        histories: one int64 array of item ids per row.
        weights: one float32 array of the row's values per row.

    Raises:
        TypeError: on a non-sparse URM or non-integer `item_ids`.
        ValueError: on `item_ids` without one id per column.
    """
    if not sp.issparse(URM):
        raise TypeError("URM must be a sparse matrix")
    return _lists(*_core.urm_to_histories(urm=_sparse(URM), item_ids=_opt_ids("item_ids", item_ids)))


# ---- Time and rank decay: one weight per event ----


def _scale(scale) -> float:
    """A float, durations as seconds (the core checks it)."""
    if isinstance(scale, np.timedelta64):
        scale = scale / np.timedelta64(1, "s")
    elif hasattr(scale, "total_seconds"):  # datetime.timedelta, pd.Timedelta
        scale = scale.total_seconds()
    return float(scale)


def time_decay(
    timestamps: ArrayLike,
    *,
    reference: float | str | np.datetime64 | datetime.datetime,
    scale: float | np.timedelta64 | datetime.timedelta,
    shape: Literal["exponential", "power", "linear", "step"] = "exponential",
    exponent: float | None = None,
    users: ArrayLike | None = None,
) -> np.ndarray:
    """
    The decay weight of each event from its age in time: age = reference -
    timestamp. Multiply the weights into the values of `interactions_to_urm`
    (offline), or pass them as `weights` to `recommend` (online): one
    formula for both.

    Examples:
        ```python
        # offline: the same reference for every user
        w = time_decay(log.ts, reference=cutoff, scale=30 * 86400)  # half-life 30 days
        URM, user_ids, item_ids = interactions_to_urm(log.user, log.item, w)

        # online: one live history, from the user's latest event
        w = time_decay(history_ts, reference=history_ts.max(), scale=30 * 86400)
        ids, scores = model.recommend(history, weights=w)
        ```

    Args:
        timestamps: one per event: numbers, or datetime64 (read as seconds).
        reference: where age 0 is. A time, the same for every event (a
            number in the timestamps' units, or a datetime for datetime
            timestamps), or "user_latest": each user's latest event (needs
            `users`).
        scale: in the timestamps' units, or a duration (`np.timedelta64`,
            `datetime.timedelta`, `pd.Timedelta`); `np.inf` = no decay.
        shape: "exponential" (scale = half-life), "power" (half-life, longer
            tail), "linear" (0 from age = scale) or "step" (a window); see
            the Preprocessing guide for the formulas.
        exponent: the power-law p (> 0), for shape "power" only; None = 1.
        users: one integer id per event, for `reference="user_latest"` only.

    Returns:
        weights: float32, one per event, in input order; a negative age (an
            event after the reference, e.g. clock skew online) counts as 0.

    Raises:
        TypeError: on a datetime reference with numeric timestamps, or the
            other way round.
        ValueError: on non-finite timestamps, a bad shape, scale or
            exponent, or `users` without `reference="user_latest"` (or the other
            way round).
    """
    scale = _scale(scale)
    dates = np.asarray(timestamps).dtype.kind == "M"
    t = _timestamps(timestamps)
    if isinstance(reference, str):
        if reference != "user_latest":
            raise ValueError(f"reference must be a time or 'user_latest', got {reference!r}")
        if users is None:
            raise ValueError("reference='user_latest' needs users (one id per event)")
        ref, by_user = 0.0, _log_ids("users", users)
    else:
        if users is not None:
            raise ValueError("users applies to reference='user_latest' only")
        if isinstance(reference, datetime.datetime):  # also pd.Timestamp
            if reference.tzinfo is not None:
                raise TypeError("reference must be timezone-naive (as the timestamps), e.g. `.tz_convert(None)`")
            reference = np.datetime64(reference)
        ref = np.asarray(reference)
        if (ref.dtype.kind == "M") != dates:  # e.g. ms timestamps vs a date: every age wrong, silently
            raise TypeError("reference and timestamps must both be datetimes or both be numbers (same units)")
        ref = float((ref - np.datetime64(0, "s")) / np.timedelta64(1, "s")) if dates else float(ref)
        by_user = None
    return _core.time_decay(timestamps=t, reference=ref, users=by_user, shape=shape, scale=scale, exponent=exponent)


def rank_decay(
    *,
    users: ArrayLike | None = None,
    scale: float,
    timestamps: ArrayLike | None = None,
    shape: Literal["exponential", "power", "linear", "step"] = "exponential",
    exponent: float | None = None,
) -> np.ndarray:
    """
    The decay weight of each event from its recency rank: its position in
    its user's history counted back from the latest (0 = the latest, 1 = the
    one before, ...; events, not distinct items), not a position in a ranked
    list. Multiply the weights into the values of `interactions_to_urm`
    (offline), or pass them as `weights` to `recommend` (online).

    Examples:
        ```python
        # offline: each user's 200 latest events
        w = rank_decay(users=log.user, scale=200, shape="step")
        URM, user_ids, item_ids = interactions_to_urm(log.user, log.item, w)

        # online: one user's live history, so no users; the timestamps order it
        w = rank_decay(timestamps=history_ts, scale=200, shape="step")
        ids, scores = model.recommend(history, weights=w)
        ```

    Args:
        users: one integer user id per event; None = all events are one
            history (then `timestamps` is needed).
        scale: in events: the half-life (exponential, power), the cut-off
            (linear) or the window (step); `np.inf` = no decay.
        timestamps: one per event, to order each user's events (ties: the
            later row is the more recent); None = input order, oldest first.
        shape: as in `time_decay`, with ages in events.
        exponent: the power-law p (> 0), for shape "power" only; None = 1.

    Returns:
        weights: float32, one per event, in input order.

    Raises:
        TypeError: on non-integer ids or a duration as `scale`.
        ValueError: on neither `users` nor `timestamps`, lengths that don't
            match, non-finite timestamps, a bad shape, scale or exponent.
    """
    if isinstance(scale, np.timedelta64) or hasattr(scale, "total_seconds"):
        raise TypeError("rank_decay's scale is a number of events, not a duration (time_decay takes durations)")
    scale = _scale(scale)
    t = None if timestamps is None else _timestamps(timestamps)
    ids = None if users is None else _log_ids("users", users)
    return _core.rank_decay(users=ids, timestamps=t, shape=shape, scale=scale, exponent=exponent)
