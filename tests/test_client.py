"""`similaripy.server.Client` against the real `similaripy-server` binary
(SIMILARIPY_SERVER_BIN: built by CI's client workflow from the same commit,
`cargo build -p similaripy-server` locally; unset = those tests skip), and its
argument checks, errors and connection pool (no server needed)."""

import contextlib
import inspect
import os
import re
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from similaripy.server import Client, ServerError
from similaripy.serving import SparseKNN

MODEL = Path(__file__).parent / "data" / "sparseknn-format1"  # items 10, 20, ..., 70


def _same(a, b):
    """Equal ids and equal score bits."""
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1].view(np.int32), b[1].view(np.int32))


def _same_set(a, b):
    """sorted=False: the same (id, score bits) pairs, in any order."""
    pairs = lambda r: sorted(zip(r[0].tolist(), r[1].view(np.int32).tolist()))
    return pairs(a) == pairs(b)


def _wait(pred, what, timeout=10.0):
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.05)


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    """A server on MODEL, a free port, idle keep-alive connections closed after 1 s."""
    binary = os.environ.get("SIMILARIPY_SERVER_BIN")
    if not binary:
        pytest.skip("SIMILARIPY_SERVER_BIN not set (cargo build -p similaripy-server)")
    log = tmp_path_factory.mktemp("server") / "stderr.log"
    args = [binary, "--model", str(MODEL), "--model.name", "fmt1", "--addr", "127.0.0.1:0"]
    args += ["--timeouts.header_read", "1"]
    with open(log, "w") as err:
        proc = subprocess.Popen(args, stderr=err)
    try:

        def addr():
            assert proc.poll() is None, log.read_text()  # exited: its error
            m = re.search(r"listening on (\S+)", log.read_text())
            return m and m.group(1)

        _wait(addr, "the server's address")
        yield f"http://{addr()}"
    finally:
        proc.terminate()
        proc.wait(10)


@pytest.fixture
def client(url):
    with Client(url) as c:
        yield c


@pytest.fixture(scope="module")
def model():
    return SparseKNN.load_model(MODEL)


CASES = [
    ([20, 40], {}),
    ([10, 50, 70], {"weights": [1.0, 0.5, 3.0]}),
    ([10, 20, 99], {"weights": [1.0, -1.0, 2.0], "exclude_history": False}),  # 99: unknown, a dislike
    ([20, 40], {"include": [10, 30, 60]}),
    ([20, 40], {"include": []}),  # [] = no item, not "every item"
    ([20, 40], {"exclude": [30]}),
    ([20, 40], {"weights": np.array([0.1, 1 / 3], dtype=np.float64)}),  # rounded to float32 as in process
    ([], {}),
]


@pytest.mark.parametrize("history, opts", CASES)
def test_same_answer_as_the_library(client, model, history, opts):
    for k in (0, 1, 3, 10):
        got = client.recommend(np.array(history, dtype=np.int64), k=k, **opts)
        assert got[0].dtype == np.int64 and got[1].dtype == np.float32
        assert _same(got, model.recommend(history, k=k, **opts)), k
        unsorted = client.recommend(history, k=k, sorted=False, **opts)
        assert _same_set(unsorted, model.recommend(history, k=k, sorted=False, **opts)), k
    w = opts.get("weights")
    ids = [70, 10, 99, 10, 30]
    got = client.score(history, ids, weights=w)
    assert got.dtype == np.float32 and np.array_equal(
        got.view(np.int32), model.score(history, ids, weights=w).view(np.int32)
    )


def test_defaults_are_the_library_defaults(client, model):
    """k 10, sorted, history excluded: the request's defaults, sent by the client (rule 1)."""
    assert _same(client.recommend([20, 40]), model.recommend([20, 40]))


def test_return_info_and_request_id(client):
    ids, scores, info = client.recommend([20, 40, 99], k=3, request_id="abc-1", return_info=True)
    assert ids.tolist() == [30, 10, 50]
    assert info["request_id"] == "abc-1" and info["model"]["name"] == "fmt1"
    assert info["k"] == 3 and info["sorted"] is True and info["views"] == []
    assert info["history"] == {"given": 3, "truncated": 0, "unknown": 1}
    assert "ids" not in info and "scores" not in info
    scores, info = client.score([20, 99], [30], return_info=True)
    assert scores.shape == (1,) and info["history"]["unknown"] == 1 and "scores" not in info
    assert re.fullmatch(r"\S{1,128}", info["request_id"])  # made by the server


@pytest.mark.parametrize(
    "call, code, value_error",
    [
        (lambda c: c.recommend([20], k=5000), "k_over_max", False),
        (lambda c: c.score([20], list(range(100_000))), "ids_over_max", False),
        (lambda c: c.recommend([20], views=["nope"]), "unknown_view", True),
        (lambda c: c.score([20], [30], views=["nope"]), "unknown_view", True),
        (lambda c: c.recommend([20], views=["a"] * 9), "too_many_views", True),
    ],
)
def test_server_errors(client, model, call, code, value_error):
    """A refused limit is a ServerError; a bad value the server finds is a ServerError and the
    ValueError SparseKNN raises for the same call (rule 13)."""
    with pytest.raises(ServerError) as e:
        call(client)
    assert e.value.status == 400 and e.value.code == code and e.value.message and e.value.request_id
    assert isinstance(e.value, ValueError) == value_error
    if value_error:
        with pytest.raises(ValueError):
            call(model)
    assert client.recommend([20], k=1)[0].tolist() == [30]  # the connection still works


def test_request_id_of_an_error(client):
    with pytest.raises(ServerError, match="k_over_max") as e:
        client.recommend([20], k=5000, request_id="mine-7")
    assert e.value.request_id == "mine-7"


def _raises_like_the_library(model, client, call, exc):
    with pytest.raises(exc) as want:
        call(model)
    with pytest.raises(exc) as got:
        call(client)
    assert type(got.value) is type(want.value) and str(got.value) == str(want.value)


@pytest.mark.parametrize(
    "call, exc",
    [
        (lambda m: m.recommend([1.5]), TypeError),
        (lambda m: m.recommend([[1, 2]]), ValueError),
        (lambda m: m.recommend([1], k=-1), ValueError),
        (lambda m: m.recommend([1], k=2.0), ValueError),
        (lambda m: m.recommend([1, 2], weights=[1.0]), ValueError),
        (lambda m: m.recommend([1, 2], weights=[]), ValueError),  # gRPC's "no weights": refused here
        (lambda m: m.score([1], [2], weights=[np.nan]), ValueError),
        (lambda m: m.recommend([1], weights=[np.inf]), ValueError),
        (lambda m: m.recommend([1], sorted=1), TypeError),
        (lambda m: m.recommend([1], exclude_history="yes"), TypeError),
        (lambda m: m.recommend([1], include=[0.5]), TypeError),
        (lambda m: m.score([1], ["a"]), TypeError),
        (lambda m: m.recommend([1], views="eu"), TypeError),
        (lambda m: m.recommend([1], views=["eu", 3]), TypeError),
        (lambda m: m.recommend([1], sorted=None), TypeError),
        # two errors: the one SparseKNN checks first
        (lambda m: m.recommend([1, 2], weights=[1.0], sorted=1), TypeError),
        (lambda m: m.recommend([1.5], k=-1), ValueError),
        (lambda m: m.score([1, 2], [3], weights=[1.0], views="x"), TypeError),
    ],
)
def test_bad_arguments_raise_as_the_library_and_never_reach_the_server(model, call, exc):
    """Checked before sending, with SparseKNN's exception and message (the JSON server would
    answer a bad_json ServerError instead). Nothing listens on port 9: a call that got through
    would raise ConnectionError."""
    _raises_like_the_library(model, Client("http://127.0.0.1:9"), call, exc)


def test_bad_client_arguments():
    c = Client("http://127.0.0.1:9")
    for bad in ("", "a b", "é-1", "x" * 129):  # the server would replace them: a silent log-join miss
        with pytest.raises(ValueError, match="request_id"):
            c.recommend([1], request_id=bad)
    for u in ("127.0.0.1:8080", "ftp://h", "http://", "http://h:abc", "http://u:p@h", "http://h/?x=1"):
        with pytest.raises(ValueError, match="url must be"):
            Client(u)
    for u in ("http://a b:80", "http://h/a b"):  # (a tab: urlsplit drops it, as browsers do)
        with pytest.raises(ValueError, match="no spaces"):
            Client(u)
    for kwargs, match in [
        ({"transport": "grpc"}, "transport"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"max_connections": 0}, "max_connections"),
        ({"max_retries": -1}, "max_retries"),
        ({"max_retries": 1.0}, "max_retries"),
    ]:
        with pytest.raises(ValueError, match=match):
            Client(**kwargs)


def test_same_signatures_as_the_library():
    """Rule 13: every call both have takes SparseKNN's arguments with its defaults, plus
    request_id and return_info (no num_threads: the server has its own threads)."""
    extra = ["request_id=None", "return_info=False"]
    for name in ("recommend", "score"):
        params = lambda f: [
            str(p.replace(annotation=inspect.Parameter.empty)) for p in inspect.signature(f).parameters.values()
        ]
        lib = [s for s in params(getattr(SparseKNN, name)) if not s.startswith("num_threads")]
        assert params(getattr(Client, name)) == lib + extra, name


def test_threads_share_a_client(url, model):
    hists = [[10, 20], [30], [40, 50, 60], [70, 10]] * 8
    with Client(url, max_connections=3) as c:
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda h: c.recommend(h, k=3), hists))
        assert all(_same(g, model.recommend(h, k=3)) for g, h in zip(got, hists))
        assert 1 <= len(c._idle) <= 3  # the pool's cap
        c.close()
        assert c._idle == [] and c.recommend([20], k=1)[0].tolist() == [30]  # reopens
        assert len(c._idle) == 1


def test_idle_connections_closed_by_the_server_are_replaced(url):
    """timeouts.header_read = 1 s: the server closes idle kept-alive connections; the next call
    drops every idle one and reconnects once instead of failing (several were idle: the second
    try must not take another dead one)."""
    with Client(url) as c:
        barrier = threading.Barrier(3)

        def call(_):
            barrier.wait()  # three calls at once: three connections
            return c.recommend([20], k=1)[0].tolist()

        with ThreadPoolExecutor(3) as pool:
            assert list(pool.map(call, range(3))) == [[30]] * 3
        idle = list(c._idle)
        assert len(idle) == 3
        time.sleep(1.5)
        assert c.recommend([20], k=1)[0].tolist() == [30]
        assert c._idle and not set(map(id, c._idle)) & set(map(id, idle))  # the old ones are gone


def test_health_ready_and_connection_failures(url):
    with Client(url) as c:
        assert c.health() and c.ready()
    dead = Client("http://127.0.0.1:9", timeout=1.0)  # discard port: refused
    assert not dead.health() and not dead.ready()
    with pytest.raises(ConnectionError):
        dead.recommend([1])
    retrying = Client("http://127.0.0.1:9", timeout=1.0, max_retries=2)
    t = time.monotonic()
    with pytest.raises(ConnectionError):
        retrying.recommend([1])
    assert time.monotonic() - t >= 0.3  # 0.1 s + 0.2 s of backoff
    with pytest.raises(ConnectionError):  # DNS: an OSError, raised as ConnectionError
        Client("http://does-not-exist.invalid", timeout=1.0).recommend([1])


def test_no_answer_is_a_timeout():
    """A peer that accepts and never answers (the OS accepts into the backlog)."""
    s = socket.create_server(("127.0.0.1", 0))
    try:
        c = Client(f"http://127.0.0.1:{s.getsockname()[1]}", timeout=0.3)
        with pytest.raises(TimeoutError):
            c.recommend([1])
        assert not c.health()
    finally:
        s.close()


def _serve(reply, times=2):
    """A peer that answers every request with `reply`, then closes."""
    s = socket.create_server(("127.0.0.1", 0))

    def run():
        for _ in range(times):
            conn, _ = s.accept()
            conn.settimeout(5)
            conn.recv(65536)
            conn.sendall(reply)
            # Drain until the client closes: on Windows, closing with unread bytes sends a reset
            # that can reach the client before the reply is read.
            conn.shutdown(socket.SHUT_WR)
            with contextlib.suppress(OSError):
                while conn.recv(65536):
                    pass
            conn.close()
        s.close()

    threading.Thread(target=run, daemon=True).start()
    return f"http://127.0.0.1:{s.getsockname()[1]}"


@pytest.mark.parametrize("reply", [b"+OK redis\r\n", b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{"])
def test_not_http_or_cut_answers_are_connection_errors(reply):
    url = _serve(reply)
    with pytest.raises(ConnectionError):
        Client(url).recommend([1])
    assert not Client(url).health()


def _http(status, body, headers=b""):
    return b"HTTP/1.1 %d X\r\nContent-Length: %d\r\nConnection: close\r\n%s\r\n%s" % (status, len(body), headers, body)


@pytest.mark.parametrize(
    "reply, want",
    [
        (_http(200, b"<html>portal</html>"), (200, None, "<html>portal</html>", None)),
        (_http(200, b""), (200, None, "(no body)", None)),  # an unserved route's fallback (until B4)
        (_http(200, b"[1]"), (200, None, "[1]", None)),
        (_http(200, b'{"status": "ok"}'), (200, None, '{"status": "ok"}', None)),  # JSON, not the contract's
        (_http(200, b'{"ids": [1]}'), (200, None, '{"ids": [1]}', None)),  # half the contract's
        (
            _http(502, b"<html>Bad Gateway</html>", b"x-request-id: p-1\r\n"),
            (502, None, "<html>Bad Gateway</html>", "p-1"),
        ),
    ],
)
def test_answers_that_are_not_the_servers(reply, want):
    """Something in front of the server (a proxy), or not the contract's answer: code None."""
    with pytest.raises(ServerError) as e:
        Client(_serve(reply, 1)).recommend([1])
    assert (e.value.status, e.value.code, e.value.message, e.value.request_id) == want
    assert not isinstance(e.value, ValueError)


def test_retries_a_draining_server_only(monkeypatch):
    """503 is tried again, other error answers never are."""
    answers = []

    def fake_send(self, method, path, body, request_id):
        return answers.pop(0), {}, b'{"error": {"code": "x", "message": "m", "request_id": "r"}}'

    monkeypatch.setattr(Client, "_send", fake_send)
    c = Client(max_retries=2)
    answers[:] = [503, 503, 400]
    with pytest.raises(ServerError) as e:
        c.recommend([1])
    assert e.value.status == 400 and answers == []
    answers[:] = [400, 200]
    with pytest.raises(ServerError):
        c.recommend([1])
    assert answers == [200]
    answers[:] = [503, 503, 503]
    with pytest.raises(ServerError) as e:
        c.recommend([1])
    assert e.value.status == 503 and answers == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_forked_child_opens_its_own_connections(url):
    """The parent's kept-alive socket is not the child's: the child starts with none."""
    with Client(url) as c:
        assert c.recommend([20], k=1)[0].tolist() == [30] and len(c._idle) == 1
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # the child: report and leave without pytest's teardown, whatever happens
            try:
                ok = c._idle == [] and c.recommend([20], k=1)[0].tolist() == [30]
                os.write(w, b"1" if ok else b"0")
            finally:
                os._exit(0)
        os.close(w)
        try:
            assert os.read(r, 1) == b"1"  # b"" if the child failed: EOF, no hang
        finally:
            os.close(r)
            os.waitpid(pid, 0)
        assert c.recommend([20], k=1)[0].tolist() == [30]  # the parent's still works


def test_waiting_for_a_free_connection_is_bounded_by_the_timeout():
    """Every connection in use for longer than `timeout`: TimeoutError, not an endless wait."""
    c = Client(_serve(_http(502, b"up"), 1), timeout=0.2, max_connections=1)
    c._slots.acquire()  # the one connection is in use
    t = time.monotonic()
    with pytest.raises(TimeoutError, match="no free connection"):
        c.recommend([1])
    assert 0.2 <= time.monotonic() - t < 1.0
    c._slots.release()
    with pytest.raises(ServerError):  # free again: the call goes out
        c.recommend([1])
