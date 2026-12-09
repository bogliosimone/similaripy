"""
Serving engine, the online half: `SparseKNN`, a prepared item-KNN model built
once from a square sparse similarity matrix S (computed offline by the similarity functions, e.g. `sim.cosine`),
then the top-k items of one history (`recommend`) or of many
(`recommend_batch`), or the scores of given items (`score`, `score_batch`), in
Rust without the GIL. One import path:
`from similaripy.serving import SparseKNN`.

Everything is in the caller's item ids (`ids`, or S's column indices
without them); ids the model doesn't have are ignored. The internal layout
(items in the `layout`, items with no row and no column dropped) never shows
beyond the order of exactly tied scores.

Build: the Rust core reads S's arrays in place (cast here only when their
dtypes aren't int32/float32) and copies S once into the model, made canonical
on the way (rows sorted, duplicates summed, zeros dropped). Peak memory: S
plus the model.

Availability, three levels: `candidate_ids` at build trims S before the
items are ordered, so the candidates take the first internal ids (permanent
until rebuilt); named views (`set_view`, `update_view`), one bit per item,
kept in the model and changed while it serves, named per call (`views=`);
`include_ids=` / `exclude_ids=` per call. They combine with AND.
"""

from typing import Literal

import numpy as np
from scipy.sparse import issparse, sparray, spmatrix

from . import _core  # ty: ignore[missing-module-member]  (compiled, no stub)
from ._s_plus import SparseInput, _canonical_csr

__all__ = ["SparseKNN"]

_INT64_MAX = np.iinfo(np.int64).max
# What `__reduce__` writes: pickles are same-version only, this makes another
# version's pickle a clear error instead of a misread.
_PICKLE_FORMAT = 1


def _check_ids(name, ids) -> np.ndarray:
    """The ids as a 1-d array, as given (no copy when already one); integer
    ids only (a float id is a bug, not an id), uint64 only within int64's
    range (no silent wrap)."""
    a = np.asarray(ids)
    _check_1d(name, a)
    if a.size == 0:
        return np.empty(0, dtype=np.int64)
    if a.dtype.kind not in "iu":
        raise TypeError(
            f"{name} must be integer ids, got dtype {a.dtype} (map other ids to integers first, e.g. pd.factorize)"
        )
    # int(): exact; numpy 1.x compares uint64 with a Python int as float64 (2**63 == 2**63 - 1)
    if a.dtype.kind == "u" and int(a.max()) > _INT64_MAX:
        raise ValueError(f"{name} must fit in int64, got {a.max()}")
    return a


def _check_1d(name, a):
    if a.ndim == 0:
        raise ValueError(f"{name} must be 1-d, got a scalar")
    if a.ndim > 1:
        raise ValueError(f"{name} must be 1-d, got shape {a.shape}")


def _ids(name, ids) -> np.ndarray:
    """A private 1-d int64 copy of `_check_ids`."""
    return np.array(_check_ids(name, ids), dtype=np.int64)


def _opt_ids(name, ids):
    return None if ids is None else _ids(name, ids)


def _shared_ids(name, ids):
    """`recommend_batch`'s include_ids / exclude_ids: one list for every history."""
    per_user = (isinstance(ids, np.ndarray) and ids.ndim > 1) or (
        isinstance(ids, (list, tuple))
        and any(x is None or isinstance(x, (list, tuple)) or getattr(x, "ndim", 0) > 0 for x in ids)
    )
    if per_user:
        raise TypeError(
            f"{name} must be one list of item ids for every history, not one per user "
            "(to exclude items for one user, add them to that user's history with weight 0, "
            "with exclude_history=True)"
        )
    return _opt_ids(name, ids)


def _weights(weights, name="weights"):
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float32)
    _check_1d(name, w)
    return np.array(w)


def _views(views):
    """`views=` as a list of names; None stays None (the core checks the names)."""
    if views is None:
        return None
    if not isinstance(views, (str, bytes)):
        try:
            views = list(views)  # any iterable, read once
        except TypeError:
            pass
        else:
            if all(isinstance(v, str) for v in views):
                return views
    raise TypeError(f"views must be a list of view names, e.g. ['in-stock'], got {type(views).__name__}")


def _check_k(k):
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    return min(int(k), _INT64_MAX)  # clamped to the item count in Rust


def _per_user(name, lists, n=None, convert=None, allow_none=True):
    """One entry per user, flattened: (offsets int64, values, flags of the
    None entries or None). `n`: the expected user count; `convert(name, x)`
    one entry (errors name it, e.g. `histories[3]`)."""
    if isinstance(lists, np.ndarray) or not isinstance(lists, (list, tuple)):
        raise TypeError(f"{name} must be a list with one entry per user, got {type(lists).__name__}")
    if n is not None and len(lists) != n:
        raise ValueError(f"{name} must have one entry per user ({n}), got {len(lists)}")
    convert = convert or _ids
    if not allow_none and any(x is None for x in lists):
        raise TypeError(f"{name}[{[x is None for x in lists].index(True)}] is None: pass [] for no items")
    arrays = [None if x is None else convert(f"{name}[{i}]", x) for i, x in enumerate(lists)]
    none = np.fromiter((a is None for a in arrays), bool, len(arrays))
    lens = np.fromiter((0 if a is None else a.size for a in arrays), np.int64, len(arrays))
    parts = [a for a in arrays if a is not None and a.size]
    flat = np.concatenate(parts) if parts else convert(name, [])
    return np.r_[0, np.cumsum(lens)].astype(np.int64), flat, (none if none.any() else None)


def _histories(histories, weights):
    """`histories` and `weights` (one entry per user, an entry may be None:
    all 1.0) flat: (offsets, ids, weights aligned with ids or None)."""
    offsets, ids, _ = _per_user("histories", histories, allow_none=False)
    n = len(offsets) - 1
    if weights is None:
        return offsets, ids, None
    w_offsets, w, none = _per_user("weights", weights, n, convert=lambda nm, x: _weights(x, nm))
    sizes, given = np.diff(offsets), ~none if none is not None else np.ones(n, bool)
    if (bad := np.flatnonzero(given & (np.diff(w_offsets) != sizes))).size:
        raise ValueError(f"len(weights) != len(history) for user {bad[0]}")
    if not given.all():  # None entries: weight 1.0
        full = np.ones(ids.size, dtype=np.float32)
        full[np.repeat(given, sizes)] = w
        w = full
    return offsets, ids, w


def _csr_arrays(S: SparseInput, num_threads):
    """S's size and CSR arrays as contiguous indptr int64 / int32 /
    float32, copied only when the
    dtype or layout differs (the build reads them in place and never changes
    them). Other formats take the similarity functions' route
    (`_canonical_csr`: one copy, values cast before duplicates are summed), so
    the model doesn't depend on the input format."""
    if not issparse(S):
        raise TypeError(f"S must be a scipy sparse matrix or array, got {type(S).__name__}")
    n = S.shape[0]
    if S.ndim != 2 or S.shape[1] != n:
        raise ValueError(f"S must be square (item x item), got shape {S.shape}")
    if S.format != "csr":
        S = _canonical_csr(S, num_threads)
    nnz = int(S.indptr[-1])
    with np.errstate(over="ignore"):  # inf: rejected by the build's finite check
        data = np.ascontiguousarray(S.data[:nnz], dtype=np.float32)
    return (
        n,
        np.ascontiguousarray(S.indptr, dtype=np.int64),
        np.ascontiguousarray(S.indices[:nnz], dtype=np.int32),
        data,
    )


class SparseKNN:
    """
    Item-KNN recommendations from an item-item similarity matrix S, or from any
    square sparse KNN graph ("Beyond items" in the Serving guide).

    `score[j] = sum_i w_i * S[i, j]` over the history items `i`; the best `k`
    items with a positive score, best first (ties: see `layout`). Ids
    are yours (`ids`) everywhere; ids the model doesn't have are
    ignored. S never changes after the build; the model's views
    (`set_view`) change only through its view methods. Safe to share across
    threads: each call reads the views once, as they are when it starts (a
    batch for every user), and releases the GIL. A pickle holds the model
    and its views as they are (a copy: it doesn't follow later changes);
    `save_model` writes the model only.

    Args:
        S: square sparse item-item matrix, e.g. `sim.cosine(URM.T, k=100).T`
            (see "Orientation of S" in the Serving guide).
        ids: one unique int64 id per item: `ids[j]` is your id for column j
            of S (e.g. the `item_ids` of `interactions_to_urm`); None = the
            ids are S's column indices.
        candidate_ids: only these items can ever be recommended, whatever
            the orientation of S: the other columns are dropped from the model
            (less memory and work; changing it means a rebuild). The `layout`
            is computed on the trimmed S, so the candidates sit together in
            memory. Histories still use every item. None = all. For items
            that are never available, if S is recomputed anyway and served as
            S, `include_neighbors` is better: it keeps k available neighbours per
            item, where `candidate_ids` drops them after the top-k (see
            "Orientation of S" in the Serving guide).
        layout: how items are laid out in memory: speed only, results
            are the same up to the order of exactly tied scores and float
            rounding in the last bits. 'auto' (recommended) = the library's
            choice for recommender catalogs, today 'clustered'; it may change
            between versions. 'clustered' = the most popular items first, the
            rest grouped by their most popular neighbour (fewer cache misses
            on large catalogs). 'popularity' = most entries in the column of S
            first, then the lower column. 'original' = S's own column order
            (usually slower on large catalogs; can help when S's ids already
            group similar items). Exactly tied scores follow the layout: under
            'clustered' the more popular item wins among the most popular
            ones, otherwise the order is unspecified; under 'popularity' the
            more popular item, under 'original' the lower column. Fixed at
            build: saved and pickled with the model.
        block_size: column block size of every request, as the similarity
            functions': 'auto' (the library's choice), None (no blocking) or
            an int > 0. Results are the same; blocking is faster under
            concurrent requests, no blocking for a lone request on an idle
            machine. A runtime setting: pickled, not saved (`load_model` takes
            its own).
        num_threads: threads for the build (0 = all).

    Raises:
        TypeError: on a dense S, or non-integer `ids` or `candidate_ids`.
        ValueError: on a non-square S, `ids` without one unique id per
            item, or an unknown `layout`.

    Note:
        S is read in place during the build (not copied first): don't
        change it from another thread meanwhile.
    """

    def __init__(
        self,
        S: sparray | spmatrix,
        *,
        ids: list[int] | np.ndarray | None = None,
        candidate_ids: list[int] | np.ndarray | None = None,
        layout: Literal["auto", "clustered", "popularity", "original"] = "auto",
        block_size: int | Literal["auto"] | None = "auto",
        num_threads: int = 0,
    ):
        n, indptr, indices, data = _csr_arrays(S, num_threads)
        ext = None
        if ids is not None:
            ext = _ids("ids", ids)
            if ext.shape != (n,):
                raise ValueError(f"ids must have one id per item ({n}), got shape {np.shape(ids)}")
        keep = None
        if candidate_ids is not None:  # a flag per column; unknown ids ignored
            cand = _ids("candidate_ids", candidate_ids)
            if ext is not None:
                keep = np.isin(ext, cand)
            else:
                keep = np.zeros(n, dtype=bool)
                keep[cand[(cand >= 0) & (cand < n)]] = True
        self._model = _core.ServeModel(
            indptr=indptr,
            indices=indices,
            data=data,
            n=n,
            ext=ext,
            keep=keep,
            layout=layout,
            block_size=block_size,
            num_threads=num_threads,
        )

    @classmethod
    def _wrap(cls, model):
        rec = cls.__new__(cls)
        rec._model = model
        return rec

    @property
    def ids(self) -> np.ndarray:
        """The id of each item (column of S), read-only: the `ids` given, or
        `arange(n)` without them."""
        ids = getattr(self, "_ids", None)
        if ids is None:
            ids = self._model.item_ids()
            if ids is None:
                ids = np.arange(self._model.n_cols, dtype=np.int64)
            ids.flags.writeable = False
            self._ids = ids
        return ids

    def set_view(self, name: str, ids: list[int] | np.ndarray, *, kind: Literal["include", "exclude"]) -> dict:
        """
        Creates view `name`, or replaces it whole: a named list of item ids
        for `views=` in any later call. An "include" view lets only its items
        through, an "exclude" view all items but its own. Used at once:
        calls that already started keep the views they started with.

        Setting the same kind and the same ids the model knows (unknown ids
        aside) changes nothing: the record comes back with the same
        `version`.

        Examples:
            A block list, then the items in stock, named together:

            ```python
            model.set_view("blocked", blocked_ids, kind="exclude")
            model.set_view("in-stock", stock_ids, kind="include")
            ids, scores = model.recommend(history, views=["in-stock", "blocked"])
            ```

        Args:
            name: 1 to 64 characters of a-z, 0-9, _ and -.
            ids: item ids; ids the model doesn't have are ignored.
            kind: "include" or "exclude", required: a default would turn a
                forgotten block list into "only the blocked items".

        Returns:
            record: the view's record (as `list_views`) plus `given` (ids
                passed, duplicates counted) and `unknown` (those the model
                doesn't have).

        Raises:
            TypeError: on non-integer ids.
            ValueError: on a bad name or kind.
        """
        return self._model.set_view(name, _ids("ids", ids), kind=kind)

    def update_view(
        self,
        name: str,
        *,
        add: list[int] | np.ndarray | None = None,
        remove: list[int] | np.ndarray | None = None,
    ) -> dict:
        """
        Adds ids to and removes ids from view `name`'s list in one change,
        e.g. "item 7 is out of stock, item 9 is back". For an "exclude" view,
        `add` blocks more items. Ids already in (or out) and ids the model
        doesn't have change nothing; a call that changes nothing keeps the
        `version`.

        Examples:
            ```python
            model.update_view("in-stock", add=[9], remove=[7])
            ```

        Args:
            name: an existing view.
            add: ids to add to the list.
            remove: ids to remove from the list.

        Returns:
            record: as `set_view`'s, `given` and `unknown` counting `add` and
                `remove` together.

        Raises:
            TypeError: on non-integer ids.
            ValueError: on a bad name, no view `name`, or an id in both
                `add` and `remove`.
        """
        return self._model.update_view(name, add=_opt_ids("add", add), remove=_opt_ids("remove", remove))

    def delete_view(self, name: str) -> None:
        """
        Removes view `name`. Calls that already started keep it; later calls
        naming it fail. Created again, it starts at version 1.

        Args:
            name: an existing view.

        Raises:
            ValueError: on a bad name or no view `name`.
        """
        self._model.delete_view(name)

    def get_view(self, name: str) -> dict:
        """
        View `name`'s list and kind, the arguments `set_view` takes: so
        `model.set_view(other, **model.get_view(name))` copies a view.

        Args:
            name: an existing view.

        Returns:
            view: `{"ids": ..., "kind": ...}`: the ids of its list the model
                has (int64, ascending) and "include" or "exclude".

        Raises:
            ValueError: on a bad name or no view `name`.
        """
        kind, ids = self._model.get_view(name)
        return {"ids": ids, "kind": kind}

    def list_views(self) -> list[dict]:
        """
        Every view's record, by name; `[]` when there are none.

        Returns:
            records: one dict per view: `name`; `kind`; `version` (1 when
                created, +1 at each `set_view` / `update_view` that changes
                it); `modified` (the time of that change, UTC text with
                microseconds, e.g. "2026-12-03T10:07:03.123456Z" (a made-up
                value), later than every earlier change of this model's
                views, deletes included (a pickled copy continues from its
                views' latest));
                `known` (the ids of its list the model has); `allowed` (the
                items it lets through among those that can be recommended).
                The pair (`version`, `modified`) tells one state of a view
                from another, also across a delete.
        """
        return self._model.list_views()

    def recommend(
        self,
        history: list[int] | np.ndarray,
        *,
        weights: list[float] | np.ndarray | None = None,
        k: int = 10,
        exclude_history: bool = True,
        include_ids: list[int] | np.ndarray | None = None,
        exclude_ids: list[int] | np.ndarray | None = None,
        views: list[str] | None = None,
        sorted: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The top `k` items for one history.

        Args:
            history: item ids. Order doesn't change the scores; with a server
                cap (`limits.max_history`), `history_policy` says which end
                is kept. A duplicate adds its weight.
            weights: one finite weight per id (None = all 1.0).
            k: results wanted; fewer when fewer items score > 0.
            exclude_history: never recommend a history item.
            include_ids: only these items can be recommended (None = all).
            exclude_ids: never recommend these items.
            views: names of views (`set_view`), at most 8: an item must be
                allowed by every one too (AND). Two masks in all (the views
                and `include_ids`) cost what one costs; three or more cost
                +15..+50% per request: for a combination served often, set
                it as one view.
            sorted: best first; False returns the same items in an
                unspecified order, which can differ between calls (e.g. this
                and `recommend_batch`: 'auto' picks the block size per call).
                No final sort: up to ~2x faster at k >= 1000 for short
                histories (the sort is most of the work there); a few % at
                k ~ 100.

        Returns:
            ids: int64, your item ids, best first (unless `sorted=False`).
            scores: float32, one per id.

        Raises:
            TypeError: on non-integer ids, or `views` that isn't a list of
                names.
            ValueError: on a negative `k`, weights without one per id, more
                than 8 `views` or a name with no view.
        """
        k = _check_k(k)
        return self._model.recommend(
            _ids("history", history),
            _weights(weights),
            k=k,
            exclude_history=exclude_history,
            include=_opt_ids("include_ids", include_ids),  # the core's names (include_ids from PR 5)
            exclude=_opt_ids("exclude_ids", exclude_ids),
            views=_views(views),
            sorted=sorted,
        )

    def recommend_batch(
        self,
        histories: list[list[int] | np.ndarray],
        *,
        weights: list[list[float] | np.ndarray | None] | None = None,
        k: int = 10,
        exclude_history: bool = True,
        include_ids: list[int] | np.ndarray | None = None,
        exclude_ids: list[int] | np.ndarray | None = None,
        views: list[str] | None = None,
        sorted: bool = True,
        num_threads: int = 0,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        `recommend` for many histories at once, in parallel: element u of the
        result equals `recommend(histories[u], weights=weights[u], ...)` bit
        for bit (with `sorted=False`: the same items and scores, maybe in
        another order).

        Args:
            histories: a list with one array of item ids per user.
            weights: None, or a list with one array of weights per user (an
                entry may be None: all 1.0).
            include_ids: only these items can be recommended, for every user
                (None = all).
            exclude_ids: never recommend these items, for every user. To
                exclude items for one user, add them to that user's history
                with weight 0 and keep `exclude_history=True` (they add
                nothing to the scores and are excluded with the history).
            k: as `recommend`, for every user.
            exclude_history: as `recommend`, for every user.
            views: as `recommend`, for every user: the views as they are
                when the call starts.
            sorted: as `recommend`, for every user.
            num_threads: 0 = all cores (one shared pool), n = n threads.

        Returns:
            ids: one int64 array of item ids per user.
            scores: one float32 array of scores per user.

        Raises:
            TypeError: on non-integer ids, a None history (pass [] for no
                items), `include_ids` / `exclude_ids` given per user, or `views` that
                isn't a list of names.
            ValueError: on a negative `k`, lists without one entry per
                user, weights without one per history id, more than 8
                `views` or a name with no view.
        """
        k = _check_k(k)
        offsets, ids, w = _histories(histories, weights)
        n = len(offsets) - 1
        out_offsets, out_ids, out_scores = self._model.batch(
            offsets,
            ids,
            w,
            _shared_ids("include_ids", include_ids),
            _shared_ids("exclude_ids", exclude_ids),
            k=k,
            exclude_history=exclude_history,
            views=_views(views),
            sorted=sorted,
            num_threads=num_threads,
        )
        if n == 0:  # np.split would give one empty piece
            return [], []
        cuts = out_offsets[1:-1]
        return np.split(out_ids, cuts), np.split(out_scores, cuts)

    def score(
        self,
        history: list[int] | np.ndarray,
        ids: list[int] | np.ndarray,
        *,
        weights: list[float] | np.ndarray | None = None,
        views: list[str] | None = None,
    ) -> np.ndarray:
        """
        The scores of the given ids for one history, e.g. as a ranking
        feature for candidates from other retrievers: `score[j] = sum_i w_i *
        S[i, j]`, the same bits as `recommend`'s score of j. Every item gets
        its score, in your order: no top-k, no threshold, history items
        included, zero and negative scores as they are.

        0.0 for an item the model doesn't have, one outside `candidate_ids`,
        or one a view in `views` excludes (a view's rules hold here too;
        compute training features with the views you serve). To tell an unknown item from
        a zero score: `np.isin(ids, model.ids)`.

        Args:
            history: item ids, as `recommend`'s.
            ids: the item ids to score; duplicates are scored again.
            weights: one finite weight per history id (None = all 1.0).
            views: as `recommend`'s: an item one of them excludes scores 0.0.

        Returns:
            scores: float32, one per id.

        Raises:
            TypeError: on non-integer ids, or `views` that isn't a list of
                names.
            ValueError: on weights without one per history id, more than 8
                `views` or a name with no view.
        """
        return self._model.score(_ids("history", history), _weights(weights), _ids("ids", ids), views=_views(views))

    def score_batch(
        self,
        histories: list[list[int] | np.ndarray],
        ids: list[list[int] | np.ndarray],
        *,
        weights: list[list[float] | np.ndarray | None] | None = None,
        views: list[str] | None = None,
        num_threads: int = 0,
    ) -> list[np.ndarray]:
        """
        `score` for many histories at once, in parallel: element u equals
        `score(histories[u], ids[u], weights=weights[u])` bit for bit.

        Args:
            histories: a list with one array of item ids per user.
            ids: a list with one array of item ids to score per user.
            weights: None, or a list with one array of weights per user (an
                entry may be None: all 1.0).
            views: as `score`, for every user: the views as they are when
                the call starts.
            num_threads: 0 = all cores (one shared pool), n = n threads.

        Returns:
            scores: one float32 array per user, aligned with its ids.

        Raises:
            TypeError: on non-integer ids, a None history or ids list
                (pass [] for no items), or `views` that isn't a list of
                names.
            ValueError: on lists without one entry per user, weights
                without one per history id, more than 8 `views` or a name
                with no view.
        """
        offsets, flat, w = _histories(histories, weights)
        n = len(offsets) - 1
        id_offsets, id_flat, _ = _per_user("ids", ids, n, allow_none=False)
        scores = self._model.score_batch(
            offsets, flat, w, id_offsets, id_flat, views=_views(views), num_threads=num_threads
        )
        if n == 0:  # np.split would give one empty piece
            return []
        return np.split(scores, id_offsets[1:-1])

    def save_model(self, path) -> None:
        """
        Saves the model to a new directory, for `SparseKNN.load_model` in this
        or any later 1.x version. A saved model is never replaced: save each
        version to its own directory and switch what the workers load. The views
        are not saved: availability changes faster than a model version, so
        set them after `load_model`. Details: the Serving guide.

        Args:
            path: the directory: missing (created) or empty.

        Raises:
            FileExistsError: on a non-empty directory.
        """
        from . import __version__

        self._model.save(path, f"similaripy {__version__}")

    @classmethod
    def load_model(cls, path, *, mmap: bool = True, block_size: int | Literal["auto"] | None = "auto") -> "SparseKNN":
        """
        A model saved by `save_model`, checked before use.

        Args:
            path: the directory written by `save_model`.
            mmap: map the files read-only: one copy in the OS page cache,
                shared by every process that loads them, and fast to load.
                False reads them into memory (e.g. on a network file system).
            block_size: as `SparseKNN`'s (not saved with the model).

        Returns:
            model: the `SparseKNN`.

        Raises:
            FileNotFoundError: on a missing directory or file.
            ValueError: on a corrupted or unsupported file, or an invalid `block_size`.

        Note:
            Load files you trust: the check makes a corrupted file an error,
            not a crash, but doesn't guard against resource exhaustion.
            With `mmap=True` the files must not change while the model is
            in use: changing or truncating a mapped file is undefined
            behaviour (a crash or wrong results), not an error. Save new
            versions to a new directory, or load with `mmap=False`.
        """
        return cls._wrap(_core.ServeModel.load(path, mmap, block_size))

    def __repr__(self) -> str:
        # recommendable: items with an entry in their column of S (after the
        # `candidate_ids` trim), the only ones that can be returned; views aside
        m = self._model
        return (
            f"SparseKNN(items={m.n_cols}, recommendable={m.n_active}, nnz={m.nnz}, "
            f"views={len(m.list_views())}, block_size={m.block_size!r})"
        )

    def __reduce__(self):
        # Same-version pickles only: the model's arrays, re-checked on load
        # (as a saved model); block size as given; the views as they are now,
        # each with its version and modified (a copy: it doesn't follow this
        # model's later changes).
        return (_from_parts, (type(self), _PICKLE_FORMAT, *self._model.parts()))


def _from_parts(cls, pickle_format, *parts):
    if not isinstance(pickle_format, int) or pickle_format != _PICKLE_FORMAT:
        raise ValueError(
            "a SparseKNN pickled by another similaripy version: rebuild it, or move models between versions "
            "with save_model() / SparseKNN.load_model()"
        )
    return cls._wrap(_core.ServeModel.from_parts(*parts))
