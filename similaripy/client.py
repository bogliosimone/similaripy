"""
A client of `similaripy-server` (experimental, like the server itself: it may
change with a migration note). One import path:
`from similaripy.client import Client`.

`Client` makes the calls of `similaripy.serving.SparseKNN` on a server: the
same names, arguments, defaults, results and exception types, so the same
request gives the same ids and scores in process and through the server.
HTTP / JSON on the standard library: no new dependency; gRPC for the request
calls with `transport='grpc'` (`pip install similaripy[grpc]`).

Failures raise Python's own exceptions, as `SparseKNN` does: `TypeError` for a
wrong type, `ValueError` for a bad value (an unknown view, a bad `k`, bad
weights), checked here before anything is sent or answered by the server. The
client adds `ConnectionError` and `TimeoutError`, and `ServerError` for
anything else the server answers (a refused limit, e.g. `k` over the server's
cap). A value error the server answers is a `ServerError` and a `ValueError`
at once.
"""

import functools
import http.client
import importlib
import json
import os
import random
import select
import socket
import ssl
import sysconfig
import threading
import time
import types
import urllib.parse
import weakref
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

from .serving import _check_k, _histories, _ids, _opt_ids, _per_user, _shared_ids, _views, _weights

__all__ = ["Client", "ServerError"]


class ServerError(Exception):
    """
    An answer of `similaripy-server` that refuses a call: branch on `code`, a
    fixed string of the server's contract (e.g. 'k_over_max'; None for an
    answer that isn't the server's, e.g. a proxy's page), show `message` to
    people. `request_id` joins it with the server's log.

    The server's answers for a bad value (`unknown_view`, `too_many_views`)
    are raised as a `ServerError` that is also a `ValueError`, the exception
    `SparseKNN` raises for the same call.

    Attributes:
        status: the HTTP status, e.g. 400.
        code: the server's error code, or None.
        message: the server's message.
        request_id: the request's id, or None.
    """

    def __init__(self, status: int, code: str | None, message: str, request_id: str | None):
        super().__init__(f"{status} {code}: {message} (request_id {request_id})")
        self.status = status
        self.code = code
        self.message = message
        self.request_id = request_id


class _ServerValueError(ServerError, ValueError):
    """A bad value the server found: `ValueError` in process too (rule 13)."""


# The server's codes for what SparseKNN raises as ValueError
# (`bad_weights`: a wrong length or a non-finite weight, both checked here first;
# `weight_over_max`, |w| > 1e30, is a server-only limit: a ServerError)
_VALUE_CODES = frozenset(
    {"unknown_view", "too_many_views", "bad_weights", "bad_view_name", "bad_view_kind", "bad_view_update"}
)

# No answer that a retry can't fix: a name that doesn't resolve, a refused certificate.
_FINAL = (socket.gaierror, ssl.SSLCertVerificationError)

# Errors of a kept-alive connection the server closed while idle: the request
# never reached it, so it is sent again once on a new connection.
_STALE = (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)

# Every client, to drop its connections in a forked child: a socket shared by
# two processes mixes their requests and answers.
_CLIENTS: "weakref.WeakSet[Client]" = weakref.WeakSet()


def _after_fork():
    for c in list(_CLIENTS):
        c._reset()


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_after_fork)


class Client:
    """
    A client of `similaripy-server`: `recommend`, `score`, their batches and the view calls
    as `SparseKNN`'s, over HTTP / JSON. The answers are the bits of
    `SparseKNN.load_model` on the server's model with the same views.

    The request calls go to the server's address; the view writes and
    `get_view` to the writer's (`views.write_addr`, with its `token`): one
    client per address. `list_views` works on both.

    Safe to share across threads: calls take a kept-alive connection from a
    pool of at most `max_connections` (a call waits while all are in use), so
    one client per server is enough. A forked child starts with no
    connections.

    Args:
        url: the server's request address, e.g. 'http://127.0.0.1:8080'
            (https: behind a TLS proxy; the server itself has no TLS). A
            path is a prefix of every route.
        token: the writer's `SIMILARIPY_VIEWS_TOKEN`, sent as
            `Authorization: Bearer` on the view calls (never on the
            request calls, never shown); one trailing newline is dropped.
        verify: an https url's certificate check: True (the system's
            certificates; with gRPC, grpcio's own), the path of a CA file
            (PEM), e.g. a private CA's, or an `ssl.SSLContext` (HTTP only:
            e.g. client certificates). Never off.
        transport: 'http' (HTTP / JSON), or 'grpc' for `recommend`,
            `score` and their batches (the server's port takes both; the
            other calls stay HTTP / JSON). gRPC needs
            `pip install similaripy[grpc]` (no free-threaded build of
            grpcio yet), a url without a path prefix, and a client created
            after a fork (gRPC's channels don't survive one).
        timeout: seconds to connect, to wait for each answer, and to wait
            for a free connection.
        max_connections: the most connections open at once.
        max_retries: times a call is tried again on no answer (a refused
            connection, a timeout, a cut answer) or a 503 (e.g. a load
            balancer with no ready server), after about 0.1 s, 0.2 s,
            0.4 s, ... (each 50-100% of that, at random, so many clients
            don't retry in step);
            other error answers never are, nor are view writes, a name that
            doesn't resolve or a refused certificate.

    Raises:
        ImportError: on `transport='grpc'` without `similaripy[grpc]`.
        OSError: on a `verify` CA file that can't be read (`ssl.SSLError`
            on one that isn't PEM certificates).
        ValueError: on a bad `url`, `token` (1 or more printable ASCII
            characters without spaces), `verify` (or one other than True
            with an http url), `transport` (or 'grpc' with a path prefix or
            an `ssl.SSLContext`), `timeout`,
            `max_connections` or `max_retries`.

    Examples:
        ```python
        from similaripy.client import Client

        with Client("http://127.0.0.1:8080") as client:
            ids, scores = client.recommend([10, 20], k=3)
        ```
    """

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        *,
        token: str | None = None,
        verify: bool | str | os.PathLike | ssl.SSLContext = True,
        transport: str = "http",
        timeout: float = 10.0,
        max_connections: int = 10,
        max_retries: int = 0,
    ):
        u = urllib.parse.urlsplit(url)
        try:
            u.port  # noqa: B018 (raises on a bad port)
        except ValueError:
            u = None
        if u is None or u.scheme not in ("http", "https") or not u.hostname or u.username or u.query or u.fragment:
            raise ValueError(f"url must be http://host[:port][/prefix] or https://..., got {url!r}")
        if any(ch <= " " or ch == "\x7f" for ch in u.netloc + u.path):
            raise ValueError(f"url must have no spaces or control characters, got {url!r}")
        if token is not None:
            t = token.removesuffix("\n") if isinstance(token, str) else None
            if not (t and all("!" <= ch <= "~" for ch in t)):
                raise ValueError("token must be 1 or more printable ASCII characters without spaces")  # never echoed
            token = t
        if transport not in ("http", "grpc"):
            raise ValueError(f"transport must be 'http' or 'grpc', got {transport!r}")
        if transport == "grpc" and u.path.rstrip("/"):
            raise ValueError(f"transport='grpc' takes no path prefix, got {url!r}")
        if not (verify is True or isinstance(verify, (str, os.PathLike, ssl.SSLContext))):
            raise ValueError(f"verify must be True, a CA file path or an ssl.SSLContext, got {verify!r}")
        if verify is not True and u.scheme != "https":
            raise ValueError(f"verify is for an https url, got {url!r}")
        if transport == "grpc" and isinstance(verify, ssl.SSLContext):
            raise ValueError("transport='grpc' takes verify=True or a CA file path, not an ssl.SSLContext")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
            raise ValueError(f"timeout must be a positive number of seconds, got {timeout!r}")
        for name, n, low in (("max_connections", max_connections, 1), ("max_retries", max_retries, 0)):
            if isinstance(n, bool) or not isinstance(n, int) or n < low:
                raise ValueError(f"{name} must be an integer >= {low}, got {n!r}")
        self.url = url
        ca = isinstance(verify, (str, os.PathLike))
        if u.scheme == "https":
            # a CA file is checked here, on both transports: raises on a missing or bad file
            ctx = verify if isinstance(verify, ssl.SSLContext) else None
            if ca:
                ctx = ssl.create_default_context(cafile=verify)
            self._cls = functools.partial(http.client.HTTPSConnection, context=ctx)
        else:
            self._cls = http.client.HTTPConnection
        self._host = u.netloc
        self._prefix = u.path.rstrip("/")
        self._timeout = float(timeout)
        self._max_connections = max_connections
        self._max_retries = max_retries
        self._auth = None if token is None else f"Bearer {token}"
        self._grpc: Any = _import_grpc() if transport == "grpc" else None  # (grpc, message classes)
        if self._grpc is not None:
            self._target = u.netloc if u.port else f"{u.netloc}:{443 if u.scheme == 'https' else 80}"
            self._tls = u.scheme == "https"
            self._roots = Path(verify).read_bytes() if ca else None  # a CA file (PEM), checked above
        self._opened = False  # gRPC channels were opened in this process (also closed since)
        self._reset()
        _CLIENTS.add(self)

    def _reset(self):
        """A new, empty pool (also in a forked child: the parent's sockets and
        locks are not this process's)."""
        self._idle: list[http.client.HTTPConnection] = []  # LIFO: the warmest first
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(self._max_connections)
        # gRPC: a child of a process that used this client's channels can't use gRPC (grpcio's
        # fork support is off), even channels opened after the fork
        self._forked = self._opened
        self._channels = None

    def __repr__(self) -> str:
        return f"Client({self.url!r})"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Closes the idle connections (call it with no call in flight); a
        later call opens a new one."""
        with self._lock:
            idle, self._idle = self._idle, []
            channels, self._channels = self._channels, None
        for c in idle:
            c.close()
        for ch, _ in channels or ():
            ch.close()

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
        request_id: str | None = None,
        return_info: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """
        The top `k` items for one history (`POST /v1/recommend`), as
        `SparseKNN.recommend`.

        Args:
            history: item ids. Order doesn't change the scores; with a server
                cap (`limits.max_history_ids`), `history_policy` says which end
                is kept.
            weights: one finite weight per id (None = all 1.0).
            k: results wanted; fewer when fewer items score > 0.
            exclude_history: never recommend a history item.
            include_ids: only these items can be recommended (None = all).
            exclude_ids: never recommend these items.
            views: names of the server's views, at most 8: an item must be
                allowed by every one.
            sorted: best first; False returns the same items in an
                unspecified order.
            request_id: the call's id, sent as `x-request-id` (None: the
                server makes one), e.g. to join later events to this answer.
            return_info: also return the answer's info.

        Returns:
            ids: int64, your item ids, best first (unless `sorted=False`).
            scores: float32, one per id (a score past float32's range comes
                back as nan over JSON, which has no inf; inf over gRPC).
            info: with `return_info=True` only: `request_id`, `model`, `k`,
                `sorted`, `views` and the `history` numbers (`given`,
                `unknown`, `truncated`).

        Raises:
            TypeError: on non-integer ids, a non-bool `exclude_history` or
                `sorted`, or `views` that isn't a list of names.
            ValueError: on a negative `k`, weights without one finite weight
                per id, a bad `request_id` (1-128 printable ASCII characters
                without spaces), more than 8 `views` or a name with no view.
            ServerError: on another refusal of the server (e.g. `k` over its
                `limits.max_k`, a weight over 1e30 in magnitude).
            ConnectionError: on no answer (e.g. a refused connection).
            TimeoutError: on no answer within `timeout`.
        """
        # SparseKNN's order of checks, so a call with two errors raises the same one
        k = _check_k(k)
        history, w = _ids("history", history), _weights(weights)
        body = {
            "history": history.tolist(),
            "k": k,
            "include_ids": _json_ids("include_ids", include_ids),
            "exclude_ids": _json_ids("exclude_ids", exclude_ids),
            "views": _views(views),
            "exclude_history": _bool(exclude_history),
            "sorted": _bool(sorted),
            "weights": _json_weights(w, history),
        }
        status, headers, a = self._call("POST", "/v1/recommend", body, request_id)
        try:
            ids, scores = np.array(a["ids"], dtype=np.int64), np.array(a["scores"], dtype=np.float32)
        except (KeyError, TypeError, ValueError):
            raise _not_the_servers(status, headers, a) from None
        del a["ids"], a["scores"]
        return (ids, scores, a) if return_info else (ids, scores)

    def score(
        self,
        history: list[int] | np.ndarray,
        ids: list[int] | np.ndarray,
        *,
        weights: list[float] | np.ndarray | None = None,
        views: list[str] | None = None,
        request_id: str | None = None,
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """
        The scores of the given ids for one history (`POST /v1/score`), as
        `SparseKNN.score`: one per id, in your order; 0.0 for an id the model
        doesn't have or a view excludes.

        Args:
            history: item ids, as `recommend`'s.
            ids: the item ids to score (at most the server's
                `limits.max_score_ids`).
            weights: one finite weight per history id (None = all 1.0).
            views: names of the server's views, as `recommend`'s.
            request_id: the call's id, as `recommend`'s.
            return_info: also return the answer's info.

        Returns:
            scores: float32, one per id.
            info: with `return_info=True` only: as `recommend`'s, without
                `k` and `sorted`.

        Raises:
            TypeError: on non-integer ids, or `views` that isn't a list of
                names.
            ValueError: on weights without one finite weight per history
                id, a bad `request_id`, more than 8 `views` or a name with
                no view.
            ServerError: on another refusal of the server (e.g. more `ids`
                than its `limits.max_score_ids`).
            ConnectionError: on no answer.
            TimeoutError: on no answer within `timeout`.
        """
        history, w = _ids("history", history), _weights(weights)  # SparseKNN's order of checks
        body = {
            "history": history.tolist(),
            "ids": _ids("ids", ids).tolist(),
            "views": _views(views),
            "weights": _json_weights(w, history),
        }
        status, headers, a = self._call("POST", "/v1/score", body, request_id)
        try:
            scores = np.array(a["scores"], dtype=np.float32)
        except (KeyError, TypeError, ValueError):
            raise _not_the_servers(status, headers, a) from None
        del a["scores"]
        return (scores, a) if return_info else scores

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
        request_id: str | None = None,
        return_info: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
        """
        `recommend` for many histories in one request (`POST
        /v1/recommend_batch`), as `SparseKNN.recommend_batch`: element u
        equals `recommend(histories[u], weights=weights[u], ...)`.

        One call is one request, never split: a batch over the server's
        `limits.max_batch` (or a body over `limits.max_body_bytes`) is
        refused; split it into several calls, which also spreads it over the
        server's threads (a batch runs on one, query after query).

        Args:
            histories: a list with one array of item ids per user.
            weights: None, or a list with one array of weights per user (an
                entry may be None: all 1.0).
            k: as `recommend`, for every user.
            exclude_history: as `recommend`, for every user.
            include_ids: only these items can be recommended, for every user
                (None = all).
            exclude_ids: never recommend these items, for every user.
            views: as `recommend`, for every user.
            sorted: as `recommend`, for every user.
            request_id: the call's id, as `recommend`'s.
            return_info: also return the answer's info.

        Returns:
            ids: one int64 array of item ids per user.
            scores: one float32 array of scores per user.
            info: with `return_info=True` only: `request_id`, `model`, `k`,
                `sorted`, `views`, and `results`: one `{"history": ...}`
                per user, as `recommend`'s.

        Raises:
            TypeError: as `SparseKNN.recommend_batch`.
            ValueError: as `SparseKNN.recommend_batch`, and on a bad
                `request_id`.
            ServerError: on another refusal of the server (e.g. more
                histories than its `limits.max_batch`); its message names
                the query, e.g. `queries[3]: ...`.
            ConnectionError: on no answer.
            TimeoutError: on no answer within `timeout`.
        """
        k = _check_k(k)  # SparseKNN's order of checks
        queries, w = _queries(histories, weights)
        body = {
            "queries": queries,
            "k": k,
            "include_ids": _json_ids("include_ids", _shared_ids("include_ids", include_ids)),
            "exclude_ids": _json_ids("exclude_ids", _shared_ids("exclude_ids", exclude_ids)),
            "views": _views(views),
            "exclude_history": _bool(exclude_history),
            "sorted": _bool(sorted),
        }
        _finite(w)
        status, headers, a = self._call("POST", "/v1/recommend_batch", body, request_id)
        try:
            _same_count(a, queries)
            ids = [np.array(q.pop("ids"), dtype=np.int64) for q in a["results"]]
            scores = [np.array(q.pop("scores"), dtype=np.float32) for q in a["results"]]
        except (KeyError, TypeError, ValueError, AttributeError):
            raise _not_the_servers(status, headers, a) from None
        return (ids, scores, a) if return_info else (ids, scores)

    def score_batch(
        self,
        histories: list[list[int] | np.ndarray],
        ids: list[list[int] | np.ndarray],
        *,
        weights: list[list[float] | np.ndarray | None] | None = None,
        views: list[str] | None = None,
        request_id: str | None = None,
        return_info: bool = False,
    ) -> list[np.ndarray] | tuple[list[np.ndarray], dict[str, Any]]:
        """
        `score` for many histories in one request (`POST /v1/score_batch`),
        as `SparseKNN.score_batch`: element u equals `score(histories[u],
        ids[u], weights=weights[u])`. One call is one request, as
        `recommend_batch`'s.

        Args:
            histories: a list with one array of item ids per user.
            ids: a list with one array of item ids to score per user.
            weights: None, or a list with one array of weights per user (an
                entry may be None: all 1.0).
            views: as `score`, for every user.
            request_id: the call's id, as `recommend`'s.
            return_info: also return the answer's info.

        Returns:
            scores: one float32 array per user, aligned with its ids.
            info: with `return_info=True` only: as `recommend_batch`'s,
                without `k` and `sorted`.

        Raises:
            TypeError: as `SparseKNN.score_batch`.
            ValueError: as `SparseKNN.score_batch`, and on a bad
                `request_id`.
            ServerError: on another refusal of the server, as
                `recommend_batch`'s.
            ConnectionError: on no answer.
            TimeoutError: on no answer within `timeout`.
        """
        queries, w = _queries(histories, weights, ids)
        body = {"queries": queries, "views": _views(views)}
        _finite(w)
        status, headers, a = self._call("POST", "/v1/score_batch", body, request_id)
        try:
            _same_count(a, queries)
            scores = [np.array(q.pop("scores"), dtype=np.float32) for q in a["results"]]
        except (KeyError, TypeError, ValueError, AttributeError):
            raise _not_the_servers(status, headers, a) from None
        return (scores, a) if return_info else scores

    def set_view(
        self,
        name: str,
        ids: list[int] | np.ndarray,
        *,
        kind: Literal["include", "exclude"],
        request_id: str | None = None,
    ) -> dict:
        """
        Creates view `name` on the writer, or replaces it whole
        (`PUT /v1/views/{name}`), as `SparseKNN.set_view`; every instance
        reading the views store serves it within `views.reload_interval`.

        Unlike in process, a change only to ids the model doesn't have is a
        change: the store keeps them for a later model, so `version` + 1.

        Args:
            name: 1 to 64 characters of a-z, 0-9, _ and -.
            ids: item ids; ids the model doesn't have are kept, not served.
            kind: "include" or "exclude", required.
            request_id: the call's id, as `recommend`'s.

        Returns:
            record: the view's record (as `list_views`, without `error`) plus
                `given` (ids passed) and `unknown` (those the model doesn't
                have).

        Raises:
            TypeError: on non-integer ids, or a `name` or `kind` that isn't a
                str.
            ValueError: on a bad name or kind.
            ServerError: on another refusal (e.g. `write_busy`: another write
                is running, retry; `unauthorized`; `not_found` on the request
                address).
            ConnectionError: on no answer (never sent again: retry yourself).
            TimeoutError: on no answer within `timeout`.
        """
        ids = _ids("ids", ids)  # SparseKNN's order of checks
        _str(name), _str(kind)
        if kind not in ("include", "exclude"):
            raise ValueError(f'kind must be "include" or "exclude", got {_dbg(kind)}')
        return self._write("PUT", name, {"ids": ids.tolist(), "kind": kind}, request_id)

    def update_view(
        self,
        name: str,
        *,
        add: list[int] | np.ndarray | None = None,
        remove: list[int] | np.ndarray | None = None,
        request_id: str | None = None,
    ) -> dict:
        """
        Adds ids to and removes ids from view `name`'s list in one change on
        the writer (`PATCH /v1/views/{name}`), as `SparseKNN.update_view`.

        Args:
            name: an existing view.
            add: ids to add to the list.
            remove: ids to remove from the list.
            request_id: the call's id, as `recommend`'s.

        Returns:
            record: as `set_view`'s.

        Raises:
            TypeError: on non-integer ids or a `name` that isn't a str.
            ValueError: on a bad name, no view `name`, or an id in both `add`
                and `remove`.
            ServerError: as `set_view`'s.
            ConnectionError: on no answer (never sent again).
            TimeoutError: on no answer within `timeout`.
        """
        body = {"add": _json_ids("add", add), "remove": _json_ids("remove", remove)}
        return self._write("PATCH", name, body, request_id)

    def delete_view(self, name: str, *, request_id: str | None = None) -> None:
        """
        Removes view `name` on the writer (`DELETE /v1/views/{name}`), as
        `SparseKNN.delete_view`.

        Args:
            name: an existing view.
            request_id: the call's id, as `recommend`'s.

        Raises:
            TypeError: on a `name` that isn't a str.
            ValueError: on a bad name or no view `name`.
            ServerError: as `set_view`'s.
            ConnectionError: on no answer (never sent again).
            TimeoutError: on no answer within `timeout`.
        """
        self._write("DELETE", name, None, request_id)

    def get_view(self, name: str, *, request_id: str | None = None) -> dict:
        """
        View `name`'s list and kind on the writer (`GET /v1/views/{name}`),
        as `SparseKNN.get_view`: `client.set_view(other, **client.get_view(name))`
        copies a view.

        Args:
            name: an existing view.
            request_id: the call's id, as `recommend`'s.

        Returns:
            view: `{"ids": ..., "kind": ...}`: the ids of its list the model
                has (int64, ascending) and "include" or "exclude".

        Raises:
            TypeError: on a `name` that isn't a str.
            ValueError: on a bad name or no view `name`.
            ServerError: on another refusal (e.g. `not_found` on the request
                address).
            ConnectionError: on no answer.
            TimeoutError: on no answer within `timeout`.
        """
        status, headers, a = self._call("GET", _view_path(name), None, request_id)
        try:
            return {"ids": np.array(a["ids"], dtype=np.int64), "kind": a["kind"]}
        except (KeyError, TypeError, ValueError):
            raise _not_the_servers(status, headers, a) from None

    def list_views(self, *, request_id: str | None = None) -> list[dict]:
        """
        Every view's record, by name (`GET /v1/views`), as
        `SparseKNN.list_views`, plus `error`.

        Args:
            request_id: the call's id, as `recommend`'s.

        Returns:
            records: one dict per view, `SparseKNN.list_views`' keys plus
                `error`: None, or why the view's file failed to read (the
                view is served as it was; never read: `kind`, `version`,
                `modified`, `known` and `allowed` are None).

        Raises:
            ServerError: on a refusal (e.g. `unauthorized` on the writer).
            ConnectionError: on no answer.
            TimeoutError: on no answer within `timeout`.
        """
        status, headers, a = self._call("GET", "/v1/views", None, request_id)
        if not isinstance(a.get("views"), list):
            raise _not_the_servers(status, headers, a)
        return a["views"]

    def health(self) -> bool:
        """
        Whether the server's process answers, e.g. for a probe.

        Returns:
            alive: True while the server's process answers (`GET /health`),
                False on no answer.
        """
        return self._probe("/health")

    def ready(self) -> bool:
        """
        Whether the server takes requests (not draining), e.g. for a probe.

        Returns:
            ready: True while the server takes requests (`GET /ready`), False
                while it drains or doesn't answer.
        """
        return self._probe("/ready")

    def _write(self, method, name, body, request_id):
        """A view write: sent once (LC5: a write that landed and timed out
        would be sent twice; a second DELETE answers `unknown_view`)."""
        status, headers, a = self._call(method, _view_path(name), body, request_id, write=True)
        if method == "DELETE":
            return None
        if not isinstance(a.get("version"), int):
            raise _not_the_servers(status, headers, a)
        return a

    def _probe(self, path):
        try:
            return self._send("GET", path, None, None)[0] == 200
        except OSError:  # no answer (TimeoutError and ConnectionError too)
            return False

    def _send(self, method, path, body, request_id, write=False):
        """One request on a pooled connection: (status, headers, raw body). A
        kept-alive connection the server closed while idle is replaced once;
        a write takes a new connection (never sent twice)."""
        headers = {} if request_id is None else {"x-request-id": _request_id(request_id)}
        if self._auth is not None and path.startswith("/v1/views"):
            headers["authorization"] = self._auth
        data = None
        if body is not None:
            data = json.dumps({k: v for k, v in body.items() if v is not None}).encode()
            headers["content-type"] = "application/json"
        if not self._slots.acquire(timeout=self._timeout):
            raise TimeoutError(f"{self.url}: no free connection within {self._timeout} s (max_connections)")
        try:
            return self._send_on_pool(method, path, data, headers, write)
        finally:
            self._slots.release()

    def _send_on_pool(self, method, path, data, headers, write):
        """`_send` on a connection of the pool (a slot held)."""
        for attempt in (0, 1):
            c = None
            # ponytail: a write opens a new connection and closes it after (one connect, writes
            # are rare), so a stale idle one can't fail it and it is never resent
            if attempt == 0 and not write:
                with self._lock:
                    c = self._idle.pop() if self._idle else None
            reused = c is not None
            if c is None:
                c = self._cls(self._host, timeout=self._timeout)
            try:
                sent = _request(c, method, self._prefix + path, data, headers)
                r = c.getresponse()
                raw = r.read()
            except _STALE:
                c.close()
                if reused and attempt == 0:
                    # the server closed it while idle (`timeouts.header_read`): the older idle
                    # ones too, so the second try takes a new connection
                    self.close()
                    continue
                raise
            except (TimeoutError, ConnectionError):
                c.close()
                raise
            except (http.client.HTTPException, OSError) as e:  # not HTTP, a cut answer, DNS, TLS
                c.close()
                raise ConnectionError(f"{self.url}: {e!r}") from e
            except BaseException:
                c.close()  # half a request or answer on it: never reuse
                raise
            if r.will_close or not sent or write:
                c.close()
            else:
                with self._lock:
                    self._idle.append(c)
            return r.status, r.headers, raw
        raise AssertionError("unreachable")

    def _call(self, method, path, body=None, request_id=None, write=False):
        if self._grpc is not None and path in _RPCS:
            return self._grpc_call(path, body, request_id)
        tries = 1 if write else self._max_retries + 1
        for attempt in range(tries):
            last = attempt == tries - 1
            try:
                status, headers, raw = self._send(method, path, body, request_id, write)
            except OSError as e:
                if last or isinstance(e.__cause__, _FINAL):
                    raise
            else:
                if status == 204 and method == "DELETE":
                    return status, headers, None
                if status == 200:
                    try:
                        answer = json.loads(raw)
                    except ValueError:
                        answer = None
                    if isinstance(answer, dict):
                        return status, headers, answer
                    raise _server_error(status, headers, raw)  # not the server's answer
                if status != 503 or last:
                    raise _server_error(status, headers, raw)
            time.sleep(_backoff(attempt))
        raise AssertionError("unreachable")

    def _grpc_call(self, path, body, request_id):
        """`_call` over gRPC: the same body in, the same answer dict out."""
        grpc, pb = self._grpc
        req = _RPCS[path][1]
        metadata = () if request_id is None else (("x-request-id", _request_id(request_id)),)
        msg = getattr(pb, req)(**_pb_body(body))
        tries = self._max_retries + 1
        for attempt in range(tries):
            stubs = self._channel()[1]
            try:
                answer, call = stubs[path].with_call(msg, timeout=self._timeout, metadata=metadata)
            except grpc.RpcError as e:
                code = e.code()
                if code == grpc.StatusCode.UNAVAILABLE and attempt < tries - 1:
                    time.sleep(_backoff(attempt))
                    continue
                if code == grpc.StatusCode.UNAVAILABLE:
                    raise ConnectionError(f"{self.url}: {e.details()}") from None
                if code == grpc.StatusCode.DEADLINE_EXCEEDED:
                    raise TimeoutError(f"{self.url}: no answer within {self._timeout} s") from None
                meta = dict(e.trailing_metadata() or ())
                err = meta.get("x-error-code")
                cls = _ServerValueError if err in _VALUE_CODES else ServerError
                raise cls(
                    _GRPC_STATUS.get(code.name, 500), err, e.details() or code.name, meta.get("x-request-id")
                ) from None
            return 200, dict(call.initial_metadata() or ()), _pb_dict(answer)
        raise AssertionError("unreachable")

    def _channel(self):
        """The next of `max_connections` channels (round-robin; each its own
        connection, so its own server thread), opened on the first call."""
        if self._forked:
            raise RuntimeError("a gRPC Client can't be used after a fork: create it in the child")
        with self._lock:
            if self._channels is None:
                grpc, pb = self._grpc
                # own subchannel pool: else the channels share one connection; no receive limit
                # (grpcio's 4 MiB refuses a large batch's answer; the server caps k and batch)
                opts = [("grpc.use_local_subchannel_pool", 1), ("grpc.max_receive_message_length", -1)]
                self._channels, self._opened = [], True
                for _ in range(self._max_connections):
                    if self._tls:
                        ch = grpc.secure_channel(self._target, grpc.ssl_channel_credentials(self._roots), options=opts)
                    else:
                        ch = grpc.insecure_channel(self._target, options=opts)
                    stubs = {
                        path: ch.unary_unary(
                            f"/similaripy.v1.Recommender/{rpc}",
                            request_serializer=getattr(pb, req).SerializeToString,
                            response_deserializer=getattr(pb, resp).FromString,
                        )
                        for path, (rpc, req, resp) in _RPCS.items()
                    }
                    self._channels.append((ch, stubs))
                self._next = 0
            self._next = (self._next + 1) % len(self._channels)
            return self._channels[self._next]


# The request routes over gRPC: (rpc, request message, answer message)
_RPCS = {
    "/v1/recommend": ("Recommend", "RecommendRequest", "RecommendResponse"),
    "/v1/score": ("Score", "ScoreRequest", "ScoreResponse"),
    "/v1/recommend_batch": ("RecommendBatch", "RecommendBatchRequest", "RecommendBatchResponse"),
    "/v1/score_batch": ("ScoreBatch", "ScoreBatchRequest", "ScoreBatchResponse"),
}

# A gRPC refusal's JSON status (docs/server.md, gRPC): one ServerError.status for both transports
_GRPC_STATUS = {"INVALID_ARGUMENT": 400, "OUT_OF_RANGE": 413, "CANCELLED": 408, "INTERNAL": 500}


def _backoff(attempt):
    """0.1 s * 2**attempt, 50-100% of it at random ("equal jitter"): clients
    that lost the server together don't all retry at the same instant."""
    return 0.1 * 2**attempt * random.uniform(0.5, 1.0)


def _import_grpc():
    """(grpc, the proto's message classes), built in a private descriptor pool:
    protobuf's default pool takes one definition per file and message name, so
    generated code there would clash with a user's own stubs of another
    version of the server's proto."""
    try:
        # optional, so not in the lint environment (nor typed: protobuf's classes are generated)
        grpc, descriptor_pb2, descriptor_pool, message_factory = map(
            importlib.import_module,
            (
                "grpc",
                "google.protobuf.descriptor_pb2",
                "google.protobuf.descriptor_pool",
                "google.protobuf.message_factory",
            ),
        )
    except ImportError as e:
        hint = "transport='grpc' needs `pip install similaripy[grpc]`"
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            hint += " (grpcio has no free-threaded build yet: use transport='http')"
        raise ImportError(hint) from e
    pool = descriptor_pool.DescriptorPool()
    for f in descriptor_pb2.FileDescriptorSet.FromString(_PROTO.read_bytes()).file:
        pool.AddSerializedFile(f.SerializeToString())
    names = {name for rpc in _RPCS.values() for name in rpc[1:]}
    pb = {n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"similaripy.v1.{n}")) for n in names}
    return grpc, types.SimpleNamespace(**pb)


# The server's proto, compiled (see _proto/__init__.py)
_PROTO = Path(__file__).parent / "_proto" / "recommender.binpb"


def _pb_body(body):
    """A JSON body as the proto's fields: no Nones, `include_ids` an `IdList`
    (absent = every item, empty = none), `k` in uint32 (the server caps it far
    below)."""
    out = {k: v for k, v in body.items() if v is not None}
    if "include_ids" in out:
        out["include_ids"] = {"ids": out["include_ids"]}
    if "k" in out:
        out["k"] = min(out["k"], 2**32 - 1)
    return out


def _pb_dict(m):
    """A proto answer as the JSON answer's dict (the same keys and values)."""
    out = {}
    for f in m.DESCRIPTOR.fields:
        v = getattr(m, f.name)
        if isinstance(v, str) or not hasattr(v, "__len__"):  # a scalar or a message
            out[f.name] = _pb_dict(v) if f.message_type is not None else v
        else:
            out[f.name] = [_pb_dict(x) for x in v] if f.message_type is not None else list(v)
    return out


# Bodies past this size ask first (`Expect: 100-continue`, curl's threshold): a
# refusal before the body is read (409 `write_busy`, 401, 413) closes the
# connection, which mid-body reaches the client as a reset, not as the answer.
_EXPECT_BYTES = 1 << 20


def _request(c, method, url, data, headers):
    """`c.request`, a large body sent only on the server's 100 Continue (or
    after 1 s of silence, as curl): False when the server refused first and
    the body was never sent (the connection is then closed)."""
    # ponytail: plain HTTP only (an SSL socket can't peek); https sends at once
    if data is None or len(data) <= _EXPECT_BYTES or isinstance(c, http.client.HTTPSConnection):
        c.request(method, url, data, headers)
        return True
    c.putrequest(method, url)
    for k, v in {**headers, "content-length": str(len(data)), "expect": "100-continue"}.items():
        c.putheader(k, v)
    c.endheaders()
    if select.select([c.sock], [], [], 1.0)[0]:
        head = c.sock.recv(64, socket.MSG_PEEK)
        if not head.startswith(b"HTTP/1.1 100 "):
            return False  # the final answer already: getresponse reads it
        # ponytail: "HTTP/1.1 100 Continue\r\n\r\n" arrives in one segment (25 bytes)
        c.sock.recv(head.index(b"\r\n\r\n") + 4)
    c.send(data)
    return True


def _not_the_servers(status, headers, answer):
    """A 200 JSON object without the contract's fields (e.g. a proxy's)."""
    return ServerError(status, None, json.dumps(answer)[:256], headers.get("x-request-id"))


def _server_error(status, headers, raw):
    try:
        e = json.loads(raw)["error"]
        code, message, rid = e["code"], e["message"], e["request_id"]
    except (ValueError, KeyError, TypeError):
        text = raw.decode(errors="replace").strip()[:256] or "(no body)"
        return ServerError(status, None, text, headers.get("x-request-id"))
    cls = _ServerValueError if code in _VALUE_CODES else ServerError
    return cls(status, code, message, rid)


def _request_id(rid):
    """The server keeps 1-128 printable ASCII characters without spaces (else
    replaces the id: a silent log-join miss), so anything else is an error here."""
    if not (isinstance(rid, str) and 1 <= len(rid) <= 128 and all("!" <= ch <= "~" for ch in rid)):
        raise ValueError(f"request_id must be 1-128 printable ASCII characters without spaces, got {rid!r}")
    return rid


def _not_instance(x, typ):
    what = "'None'" if x is None else f"{type(x).__name__!r} object"  # PyO3's wording
    return TypeError(f"{what} is not an instance of {typ!r}")


def _bool(x):
    """A bool as `SparseKNN` takes it (the JSON server would answer a
    `bad_json` ServerError, not SparseKNN's TypeError)."""
    if not isinstance(x, (bool, np.bool_)):
        raise _not_instance(x, "bool")
    return bool(x)


def _str(x):
    if not isinstance(x, str):
        raise _not_instance(x, "str")
    return x


def _dbg(s):
    """`s` quoted as the core's messages quote it (Rust's `{:?}`; the same
    for printable text and the usual escapes)."""
    return json.dumps(s, ensure_ascii=False)


def _view_path(name):
    """`/v1/views/{name}`, the name checked here: an empty name or one with a
    `/` would reach another route."""
    if not (1 <= len(_str(name)) <= 64 and all(ch in _NAME_CHARS for ch in name)):
        raise ValueError(f"view name {_dbg(name)}: 1-64 of a-z 0-9 _ -")
    return f"/v1/views/{name}"


_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")


def _json_ids(name, ids):
    a = _opt_ids(name, ids)
    return None if a is None else a.tolist()


def _json_weights(w, history):
    """`_weights`'s float32 weights as SparseKNN's core checks them: one per
    history id, finite (JSON has no NaN / inf); sent as their exact values,
    which the server reads back to the same float32."""
    if w is None:
        return None
    if w.size != history.size:
        raise ValueError("len(weights) != len(history)")
    _finite(w)
    return w.tolist()


def _finite(w):
    """JSON has no NaN / inf: SparseKNN's core error, raised here."""
    if w is not None and not np.isfinite(w).all():
        raise ValueError("weights must be finite")


def _same_count(a, queries):
    """One result per query sent (else not the server's answer)."""
    if not isinstance(a["results"], list) or len(a["results"]) != len(queries):
        raise ValueError


def _queries(histories, weights, ids=...):
    """SparseKNN's batch checks (`_histories`, then `ids` per user), then one
    JSON query per history: (queries, the flat weights or None)."""
    offsets, flat, w = _histories(histories, weights)
    cuts = list(zip(offsets[:-1].tolist(), offsets[1:].tolist()))
    hs = flat.tolist()
    queries = [{"history": hs[a:b]} for a, b in cuts]
    if w is not None:
        ws = w.tolist()
        for q, (a, b) in zip(queries, cuts):
            q["weights"] = ws[a:b]
    if ids is not ...:  # score_batch's (None too: SparseKNN's TypeError)
        id_offsets, id_flat, _ = _per_user("ids", ids, len(queries), allow_none=False)
        xs = id_flat.tolist()
        for q, a, b in zip(queries, id_offsets[:-1].tolist(), id_offsets[1:].tolist()):
            q["ids"] = xs[a:b]
    return queries, w
