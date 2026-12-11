"""`similaripy.client.Client` against the real `similaripy-server` binary
(SIMILARIPY_SERVER_BIN: built by CI's client workflow from the same commit,
`cargo build -p similaripy-server` locally; unset = those tests skip), and its
argument checks, errors and connection pool (no server needed)."""

import contextlib
import http.client
import inspect
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from _helpers import same_answer, same_answer_set

from similaripy import client as client_module
from similaripy.client import Client, ServerError
from similaripy.serving import SparseKNN

MODEL = Path(__file__).parent / "data" / "sparseknn-format1"  # items 10, 20, ..., 70


def _wait(pred, what, timeout=10.0):
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.05)


def _server(tmp_path_factory, *extra, env=None, model=MODEL):
    """A server on `model`, free ports, idle keep-alive connections closed after 1 s: (process,
    stderr log)."""
    binary = os.environ.get("SIMILARIPY_SERVER_BIN")
    if not binary:
        pytest.skip("SIMILARIPY_SERVER_BIN not set (cargo build -p similaripy-server)")
    log = tmp_path_factory.mktemp("server") / "stderr.log"
    args = [binary, "--model", str(model), "--model.name", "fmt1", "--addr", "127.0.0.1:0"]
    args += ["--timeouts.header_read", "1", *extra]
    with open(log, "w") as err:
        proc = subprocess.Popen(args, stderr=err, env=None if env is None else {**os.environ, **env})
    return proc, log


def _addr(proc, log, pattern):
    def addr():
        assert proc.poll() is None, log.read_text()  # exited: its error
        m = re.search(pattern, log.read_text())
        return m and m.group(1)

    _wait(addr, pattern)
    return f"http://{addr()}"


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    proc, log = _server(tmp_path_factory)
    try:
        yield _addr(proc, log, r"listening on (\S+)")
    finally:
        proc.terminate()
        proc.wait(10)


TOKEN = "tok-1"  # a made-up test token


@pytest.fixture(scope="module")
def writer(tmp_path_factory):
    """A writer (views.write_addr, a token) on an empty views folder: (request url, write url)."""
    store = tmp_path_factory.mktemp("views")
    args = ["--views.path", str(store), "--views.write_addr", "127.0.0.1:0"]
    proc, log = _server(tmp_path_factory, *args, env={"SIMILARIPY_VIEWS_TOKEN": TOKEN})
    try:
        yield _addr(proc, log, r"listening on (\S+)"), _addr(proc, log, r"view writes on (\S+)")
    finally:
        proc.terminate()
        proc.wait(10)


def _has_grpc():
    try:
        import grpc  # noqa: F401
    except ImportError:
        return False
    return True


# Every request-call test runs on both transports (client.yml installs similaripy[grpc])
TRANSPORTS = ["http", pytest.param("grpc", marks=pytest.mark.skipif(not _has_grpc(), reason="no grpcio"))]


@pytest.fixture(params=TRANSPORTS)
def client(url, request):
    with Client(url, transport=request.param) as c:
        yield c


@pytest.fixture(scope="module")
def model():
    return SparseKNN.load_model(MODEL)


CASES = [
    ([20, 40], {}),
    ([10, 50, 70], {"weights": [1.0, 0.5, 3.0]}),
    ([10, 20, 99], {"weights": [1.0, -1.0, 2.0], "exclude_history": False}),  # 99: unknown, a dislike
    ([20, 40], {"include_ids": [10, 30, 60]}),
    ([20, 40], {"include_ids": []}),  # [] = no item, not "every item"
    ([20, 40], {"exclude_ids": [30]}),
    ([20, 40], {"weights": np.array([0.1, 1 / 3], dtype=np.float64)}),  # rounded to float32 as in process
    ([], {}),
]


@pytest.mark.parametrize("history, opts", CASES)
def test_same_answer_as_the_library(client, model, history, opts):
    for k in (0, 1, 3, 10):
        got = client.recommend(np.array(history, dtype=np.int64), k=k, **opts)
        assert got[0].dtype == np.int64 and got[1].dtype == np.float32
        assert same_answer(got, model.recommend(history, k=k, **opts)), k
        unsorted = client.recommend(history, k=k, sorted=False, **opts)
        assert same_answer_set(unsorted, model.recommend(history, k=k, sorted=False, **opts)), k
    w = opts.get("weights")
    ids = [70, 10, 99, 10, 30]
    got = client.score(history, ids, weights=w)
    assert got.dtype == np.float32 and np.array_equal(
        got.view(np.int32), model.score(history, ids, weights=w).view(np.int32)
    )


def test_defaults_are_the_library_defaults(client, model):
    """k 10, sorted, history excluded: the request's defaults, sent by the client (rule 1)."""
    assert same_answer(client.recommend([20, 40]), model.recommend([20, 40]))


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
        (lambda c: c.score([20], list(range(100_000))), "score_ids_over_max", False),
        (lambda c: c.recommend([20], views=["nope"]), "unknown_view", True),
        (lambda c: c.score([20], [30], views=["nope"]), "unknown_view", True),
        (lambda c: c.recommend([20], views=["a"] * 9), "too_many_views", True),
        (lambda c: c.recommend([20], weights=[1e31]), "weight_over_max", False),  # in process: no limit
        (lambda c: c.recommend_batch([[20]] * 65), "batch_over_max", False),  # never split by the client
        (lambda c: c.score_batch([[20]] * 65, [[30]] * 65), "batch_over_max", False),
        (lambda c: c.recommend_batch([[20], [30]], views=["nope"]), "unknown_view", True),
        (lambda c: c.score_batch([[20]], [[30]], views=["nope"]), "unknown_view", True),
        (lambda c: c.recommend_batch([[20], [30]], k=5000), "k_over_max", False),
        (lambda c: c.recommend_batch([[20], [30]], weights=[None, [1e31]]), "weight_over_max", False),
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
    else:
        call(model)
    assert client.recommend([20], k=1)[0].tolist() == [30]  # the connection still works


def test_request_id_of_an_error(client):
    with pytest.raises(ServerError, match="k_over_max") as e:
        client.recommend([20], k=5000, request_id="mine-7")
    assert e.value.request_id == "mine-7"


def test_batches_same_answer_as_the_library(client, model):
    """Every CASES history in one batch, its weights per user (None: all 1.0); the shared
    options as recommend's."""
    hists = [h for h, _ in CASES]
    weights = [o.get("weights") for _, o in CASES]
    ids = [[70, 10, 99, 10, 30]] * len(hists)
    for opts in ({}, {"include_ids": [10, 30, 60]}, {"exclude_ids": [30], "exclude_history": False}):
        for k in (0, 3, 10):
            got = client.recommend_batch(hists, weights=weights, k=k, **opts)
            want = model.recommend_batch(hists, weights=weights, k=k, **opts)
            assert len(got[0]) == len(hists) and all(map(same_answer, zip(*got), zip(*want))), (opts, k)
            got = client.recommend_batch(hists, weights=weights, k=k, sorted=False, **opts)
            want = model.recommend_batch(hists, weights=weights, k=k, sorted=False, **opts)
            assert all(map(same_answer_set, zip(*got), zip(*want))), (opts, k)
    got, want = client.score_batch(hists, ids, weights=weights), model.score_batch(hists, ids, weights=weights)
    assert all(g.dtype == np.float32 and np.array_equal(g.view(np.int32), w.view(np.int32)) for g, w in zip(got, want))
    assert client.recommend_batch([]) == ([], []) and client.score_batch([], []) == []


def test_batch_return_info(client):
    ids, scores, info = client.recommend_batch([[20, 40, 99], [30]], k=2, request_id="b-1", return_info=True)
    assert [i.tolist() for i in ids] == [[30, 10], [20, 40]] and len(scores) == 2
    assert info["request_id"] == "b-1" and info["model"]["name"] == "fmt1"
    assert info["k"] == 2 and info["sorted"] is True and info["views"] == []
    assert info["results"] == [
        {"history": {"given": 3, "truncated": 0, "unknown": 1}},
        {"history": {"given": 1, "truncated": 0, "unknown": 0}},
    ]
    scores, info = client.score_batch([[20], [99]], [[30], [30, 40]], return_info=True)
    assert [s.size for s in scores] == [1, 2] and [q["history"]["unknown"] for q in info["results"]] == [0, 1]
    assert "k" not in info and re.fullmatch(r"\S{1,128}", info["request_id"])


def test_batch_errors_name_the_query(client):
    with pytest.raises(ServerError, match=r"queries\[1\]") as e:
        client.recommend_batch([[20], [30]], weights=[None, [1e31]], request_id="b-2")
    assert e.value.code == "weight_over_max" and e.value.request_id == "b-2"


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
        (lambda m: m.recommend([1], include_ids=[0.5]), TypeError),
        (lambda m: m.score([1], ["a"]), TypeError),
        (lambda m: m.recommend([1], views="eu"), TypeError),
        (lambda m: m.recommend([1], views=["eu", 3]), TypeError),
        (lambda m: m.recommend([1], sorted=None), TypeError),
        # two errors: the one SparseKNN checks first
        (lambda m: m.recommend([1, 2], weights=[1.0], sorted=1), TypeError),
        (lambda m: m.recommend([1.5], k=-1), ValueError),
        (lambda m: m.score([1, 2], [3], weights=[1.0], views="x"), TypeError),
        (lambda m: m.recommend_batch(np.array([[1, 2]])), TypeError),
        (lambda m: m.recommend_batch([[1], None]), TypeError),
        (lambda m: m.recommend_batch([[1], [1.5]]), TypeError),
        (lambda m: m.recommend_batch([[1], [2, 3]], weights=[None, [1.0]]), ValueError),
        (lambda m: m.recommend_batch([[1], [2]], weights=[[1.0]]), ValueError),
        (lambda m: m.recommend_batch([[1], [2]], weights=[None, [np.nan]]), ValueError),
        (lambda m: m.recommend_batch([[1]], k=-1), ValueError),
        (lambda m: m.recommend_batch([[1]], include_ids=[[1], [2]]), TypeError),
        (lambda m: m.recommend_batch([[1]], exclude_ids=[0.5]), TypeError),
        (lambda m: m.recommend_batch([[1]], sorted=1), TypeError),
        (lambda m: m.recommend_batch([[1]], views="eu"), TypeError),
        (lambda m: m.score_batch([[1]], [[2], [3]]), ValueError),
        (lambda m: m.score_batch([[1]], [None]), TypeError),
        (lambda m: m.score_batch([[1]], None), TypeError),
        (lambda m: m.score_batch([[1]], [[2.5]]), TypeError),
        (lambda m: m.score_batch([[1]], [[2]], weights=[[np.inf]]), ValueError),
        # two errors: the one SparseKNN checks first
        (lambda m: m.recommend_batch([[1.5]], k=-1), ValueError),
        (lambda m: m.recommend_batch([[1]], weights=[[1.0, 2.0]], include_ids=[[1]]), ValueError),
        (lambda m: m.score_batch([[1.5]], [None]), TypeError),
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
        ({"transport": "grpcs"}, "transport"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"max_connections": 0}, "max_connections"),
        ({"max_retries": -1}, "max_retries"),
        ({"max_retries": 1.0}, "max_retries"),
        ({"verify": False}, "verify must be"),  # never off
        ({"verify": None}, "verify must be"),
        ({"verify": "ca.pem"}, "verify is for an https url"),
    ]:
        with pytest.raises(ValueError, match=match):
            Client(**kwargs)


def test_same_signatures_as_the_library():
    """Rule 13: every call both have takes SparseKNN's arguments with its defaults, plus
    request_id (and return_info for the request calls; no num_threads: the server has its own
    threads)."""
    params = lambda f: [
        f"{p.kind.name} {p.replace(annotation=inspect.Parameter.empty)}"
        for p in inspect.signature(f).parameters.values()
    ]
    calls = ("recommend", "score", "recommend_batch", "score_batch")
    for name in (*calls, "set_view", "update_view", "delete_view", "get_view", "list_views"):
        extra = ["request_id=None", "return_info=False"] if name in calls else ["request_id=None"]
        extra = [f"KEYWORD_ONLY {e}" for e in extra]
        lib = [s for s in params(getattr(SparseKNN, name)) if "num_threads" not in s]
        assert params(getattr(Client, name)) == lib + extra, name


def test_threads_share_a_client(url, model):
    hists = [[10, 20], [30], [40, 50, 60], [70, 10]] * 8
    if _has_grpc():
        with Client(url, transport="grpc", max_connections=3) as c, ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda h: c.recommend(h, k=3), hists))
            assert all(same_answer(g, model.recommend(h, k=3)) for g, h in zip(got, hists))
            assert len(c._channels) == 3
    with Client(url, max_connections=3) as c:
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda h: c.recommend(h, k=3), hists))
        assert all(same_answer(g, model.recommend(h, k=3)) for g, h in zip(got, hists))
        assert 1 <= len(c._idle) <= 3  # the pool's cap
        c.close()
        assert c._idle == [] and c.recommend([20], k=1)[0].tolist() == [30]  # reopens
        assert len(c._idle) == 1


def test_idle_connections_closed_by_the_server_are_replaced(url):
    """timeouts.header_read = 1 s: the server closes idle kept-alive connections; the next call
    drops every idle one and reconnects once instead of failing (several were idle: the second
    try must not take another dead one)."""
    with Client(url) as c:
        barrier = threading.Barrier(3, timeout=10)

        class Held(http.client.HTTPConnection):
            def connect(self):
                # each call holds its new connection until all three are open: three connections,
                # even when one call would have finished before the third one started (CI flake)
                super().connect()
                barrier.wait()

        c._cls = Held
        with ThreadPoolExecutor(3) as pool:
            assert list(pool.map(lambda _: c.recommend([20], k=1)[0].tolist(), range(3))) == [[30]] * 3
        c._cls = http.client.HTTPConnection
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
    assert time.monotonic() - t >= 0.15  # 0.1 s + 0.2 s of backoff, at least half of each
    with pytest.raises(ConnectionError):  # DNS: an OSError, raised as ConnectionError
        Client("http://does-not-exist.invalid", timeout=1.0).recommend([1])


def test_backoff_is_jittered():
    """Equal jitter: 50-100% of 0.1 s * 2**n, so clients that lost the server together spread out."""
    waits = [client_module._backoff(2) for _ in range(200)]
    assert all(0.2 <= w <= 0.4 for w in waits) and len(set(waits)) > 100


def _tls_peer(tmp_path, reply):
    """A TLS peer on 127.0.0.1 with a fresh self-signed certificate (its own CA) that answers
    `reply` to every connection: (url, the certificate's path)."""
    if not shutil.which("openssl"):
        pytest.skip("no openssl to make a certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    made = subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
         "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
        check=False, capture_output=True,
    )  # fmt: skip
    if made.returncode:
        pytest.skip("this openssl can't make the certificate (-addext)")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    s = socket.create_server(("127.0.0.1", 0))

    def run():
        while True:
            try:
                conn, _ = s.accept()
            except OSError:
                return  # closed
            try:
                with ctx.wrap_socket(conn, server_side=True) as t:
                    t.settimeout(5)
                    t.recv(65536)
                    t.sendall(reply)
            except OSError:
                pass  # the client refused the certificate

    threading.Thread(target=run, daemon=True).start()
    return f"https://127.0.0.1:{s.getsockname()[1]}", cert, s


def test_verify_with_a_private_ca(tmp_path):
    """verify= a CA file (or an SSLContext) trusts a private CA; the default refuses it, at once
    (a refused certificate is never retried)."""
    url, cert, s = _tls_peer(tmp_path, _http(200, b"ok"))
    try:
        assert Client(url, verify=str(cert)).health() and Client(url, verify=cert).health()
        assert Client(url, verify=ssl.create_default_context(cafile=cert)).health()
        assert not Client(url).health()
        t = time.monotonic()
        with pytest.raises(ConnectionError, match="CERTIFICATE_VERIFY_FAILED"):
            Client(url, max_retries=3).recommend([1])
        assert time.monotonic() - t < 0.3  # no backoff: not retried
    finally:
        s.close()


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


@pytest.mark.parametrize("body", [b'{"results": []}', b'{"results": {"a": 1}}', b'{"results": [1]}'])
def test_batch_answers_that_are_not_the_servers(body):
    """One result per query sent, or it is not the server's answer (no silent misalignment)."""
    with pytest.raises(ServerError) as e:
        Client(_serve(_http(200, body), 1)).recommend_batch([[1]])
    assert e.value.code is None and e.value.message == body.decode()


def test_retries_a_draining_server_only(monkeypatch):
    """503 is tried again, other error answers never are."""
    answers = []

    def fake_send(self, method, path, body, request_id, write=False):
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


# --- views: the writer (views.write_addr) against SparseKNN doing the same calls


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """C3: a seeded model of 2000 items (ids 3, 10, 17, ...; signed scores) served with small
    blocks on 2 threads, and a writer for its views: (model, request url, write url)."""
    rng = np.random.default_rng(7)
    n = 2000
    S = sp.random(n, n, density=0.01, format="csr", dtype=np.float32, rng=rng)
    S.data -= 0.2
    path = tmp_path_factory.mktemp("synthetic") / "model"
    SparseKNN(S, ids=np.arange(n) * 7 + 3).save_model(path)
    store = tmp_path_factory.mktemp("views")
    args = ["--views.path", str(store), "--views.write_addr", "127.0.0.1:0"]
    args += ["--server.block_size", "64", "--server.threads", "2", "--limits.max_batch", "512"]
    proc, log = _server(tmp_path_factory, *args, env={"SIMILARIPY_VIEWS_TOKEN": TOKEN}, model=path)
    try:
        req_url, write_url = _addr(proc, log, r"listening on (\S+)"), _addr(proc, log, r"view writes on (\S+)")
        yield SparseKNN.load_model(path), req_url, write_url
    finally:
        proc.terminate()
        proc.wait(10)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_same_answers_as_the_library_on_a_larger_model(synthetic, transport):
    """C3, the client's CI check: random histories, weights and options, with views, single and
    batch calls; sorted = the same bits, unsorted = the same set."""
    m, req_url, write_url = synthetic
    rng = np.random.default_rng(11)
    ids = m.ids
    pick = lambda size: rng.choice(ids, size, replace=False)
    with Client(write_url, token=TOKEN) as w, Client(req_url, transport=transport) as c:
        stock, blocked = pick(1500), pick(100)
        for x in (w, m):
            x.set_view("stock", stock, kind="include")
            x.set_view("blocked", blocked, kind="exclude")
        hists = [pick(rng.integers(0, 40)) for _ in range(40)]
        weights = [None if i % 3 == 0 else rng.normal(size=h.size).astype(np.float32) for i, h in enumerate(hists)]
        to_score = [rng.choice(ids, 30) for _ in hists]
        for views in (None, ["stock"], ["stock", "blocked"]):
            for opts in ({"k": 10}, {"k": 100, "include_ids": pick(500)}, {"k": 2000, "exclude_ids": pick(300)}):
                opts = {**opts, "views": views}
                for srt, same in ((True, same_answer), (False, same_answer_set)):
                    got = c.recommend_batch(hists, weights=weights, sorted=srt, **opts)
                    want = m.recommend_batch(hists, weights=weights, sorted=srt, **opts)
                    assert all(map(same, zip(*got), zip(*want))), (views, opts, srt)
                    for h, wt, g in list(zip(hists, weights, zip(*got)))[:5]:
                        assert same(c.recommend(h, weights=wt, sorted=srt, **opts), g)
            got = c.score_batch(hists, to_score, weights=weights, views=views)
            want = m.score_batch(hists, to_score, weights=weights, views=views)
            assert all(np.array_equal(g.view(np.int32), x.view(np.int32)) for g, x in zip(got, want)), views
            assert np.array_equal(c.score(hists[1], to_score[1], weights=weights[1], views=views), got[1])


@pytest.mark.skipif(not _has_grpc(), reason="no grpcio")
def test_grpc_answers_and_info_are_the_https(url):
    """The same ids, score bits and info dict (built from the proto) on both transports."""
    with Client(url) as h, Client(url, transport="grpc") as g:
        for call in (
            lambda c: c.recommend([20, 40, 99], k=3, request_id="t-1", return_info=True),
            lambda c: c.score([20, 99], [30, 70], weights=[1.0, 2.0], request_id="t-2", return_info=True),
            lambda c: c.recommend_batch([[20, 40], [], [99]], k=2, request_id="t-3", return_info=True),
            lambda c: c.score_batch([[20], [30]], [[30], [10, 70]], request_id="t-4", return_info=True),
        ):
            a, b = call(h), call(g)
            assert a[-1] == b[-1] and list(map(_bits, a[:-1])) == list(map(_bits, b[:-1]))


def _bits(x):
    """An array, or a list of them, as (dtype, bytes): equal ids and score bits."""
    return [(a.dtype, a.tobytes()) for a in (x if isinstance(x, list) else [x])]


@pytest.mark.skipif(not _has_grpc(), reason="no grpcio")
def test_grpc_large_answer_and_failures(synthetic, url):
    """An answer past grpcio's default 4 MiB receive limit; no answer = ConnectionError /
    TimeoutError as on HTTP; a path prefix can't be routed."""
    m, req_url, _ = synthetic
    rng = np.random.default_rng(3)
    hists = [rng.choice(m.ids, 400, replace=False) for _ in range(400)]
    with Client(req_url, transport="grpc") as g:
        got = g.recommend_batch(hists, k=2000, exclude_history=False)
    assert sum(i.size for i in got[0]) * 12 > 4 << 20  # ids + scores bytes: past 4 MiB
    want = m.recommend_batch(hists, k=2000, exclude_history=False)
    assert all(map(same_answer, zip(*got), zip(*want)))
    with pytest.raises(ConnectionError):
        Client("http://127.0.0.1:9", transport="grpc", timeout=1.0).recommend([1])
    s = socket.create_server(("127.0.0.1", 0))  # accepts, never answers
    try:
        with pytest.raises(TimeoutError):
            Client(f"http://127.0.0.1:{s.getsockname()[1]}", transport="grpc", timeout=0.3).recommend([1])
    finally:
        s.close()
    with pytest.raises(ValueError, match="path prefix"):
        Client(url + "/api", transport="grpc")
    with pytest.raises(ValueError, match="not an ssl.SSLContext"):
        Client("https://h", transport="grpc", verify=ssl.create_default_context())
    with pytest.raises(ssl.SSLError):  # a CA file that isn't one: at once, as over HTTP
        Client("https://h", transport="grpc", verify=Path(__file__))


@pytest.mark.skipif(not _has_grpc(), reason="no grpcio")
def test_grpc_beside_a_users_own_stubs_of_another_proto_version(url):
    """A user's stubs of the server's proto with one more field, in protobuf's default pool (as
    generated code puts them): the client's private pool doesn't clash with them."""
    from google.protobuf import descriptor_pb2, descriptor_pool

    raw = (Path(client_module.__file__).parent / "_proto" / "recommender.binpb").read_bytes()
    f = descriptor_pb2.FileDescriptorSet.FromString(raw).file[0]
    f.message_type[0].field.add(name="added_later", number=99, type=9, label=1)
    with contextlib.suppress(TypeError):  # already there (a rerun in this process)
        descriptor_pool.Default().AddSerializedFile(f.SerializeToString())
    with Client(url, transport="grpc") as g:
        assert g.recommend([20, 40], k=3)[0].tolist() == [30, 10, 50]


def test_grpc_missing_is_an_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "grpc", None)  # `import grpc` raises ImportError
    with pytest.raises(ImportError, match=r"similaripy\[grpc\]"):
        Client(transport="grpc")


@pytest.mark.skipif(not hasattr(os, "fork") or not _has_grpc(), reason="no fork or no grpcio")
def test_a_grpc_client_is_refused_after_a_fork(url):
    """grpcio's channels don't survive a fork (its fork support is off): a clear error in the
    child, also for channels closed before the fork; the parent's client still works."""
    with Client(url, transport="grpc") as c:
        assert c.recommend([20], k=1)[0].tolist() == [30]
        c.close()
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                try:
                    c.recommend([20], k=1)
                    os.write(w, b"0")
                except RuntimeError as e:
                    os.write(w, b"1" if "fork" in str(e) else b"0")
            finally:
                os._exit(0)
        os.close(w)
        try:
            assert os.read(r, 1) == b"1"
        finally:
            os.close(r)
            os.waitpid(pid, 0)
        assert c.recommend([20], k=1)[0].tolist() == [30]


def _record(r):
    """A record without what differs by design: `modified` (the time) and `error` (server only)."""
    return {k: v for k, v in r.items() if k not in ("modified", "error")}


def _server_raises_like_the_library(model, client, call):
    """A bad value only the server can see (no such view, an id in add and remove): a
    ServerError that is SparseKNN's ValueError, with its message."""
    with pytest.raises(ValueError) as want:
        call(model)
    with pytest.raises(ServerError) as got:
        call(client)
    assert isinstance(got.value, ValueError) and got.value.message == str(want.value)


def test_views_same_as_the_library(writer):
    req_url, write_url = writer
    m = SparseKNN.load_model(MODEL)
    with Client(write_url, token=TOKEN) as w, Client(req_url) as c:
        both = lambda f: (f(w), f(m))
        for f in (
            lambda x: x.set_view("stock", [10, 30, 50, 99], kind="include"),
            lambda x: x.set_view("blocked", np.array([60], dtype=np.int32), kind="exclude"),
            lambda x: x.update_view("stock", add=[70], remove=[10]),
            lambda x: x.update_view("stock", add=[30]),  # no change: version kept
            lambda x: x.update_view("stock"),
            lambda x: x.set_view("stock", [30, 50, 70, 99], kind="include"),  # the same set
        ):
            got, want = both(f)
            assert _record(got) == _record(want) and "error" not in got
        got, want = both(lambda x: x.get_view("stock"))
        assert got["kind"] == want["kind"] and got["ids"].dtype == np.int64
        assert np.array_equal(got["ids"], want["ids"])
        listed = w.list_views()
        assert listed == c.list_views()  # the request address lists the same
        assert [_record(r) for r in listed] == [_record(r) for r in m.list_views()] and all(
            r["error"] is None for r in listed
        )
        for views in (["stock"], ["blocked"], ["stock", "blocked"]):
            assert same_answer(c.recommend([20, 40], views=views), m.recommend([20, 40], views=views))
            assert np.array_equal(c.score([20], [30, 60, 70], views=views), m.score([20], [30, 60, 70], views=views))
        # unknown ids only: a change in the store (kept for a later model), none in process
        got, want = both(lambda x: x.update_view("stock", add=[999]))
        assert got["version"] == want["version"] + 1 and got["unknown"] == want["unknown"] == 1
        copy = w.get_view("stock")
        assert w.set_view("copy", **copy)["known"] == copy["ids"].size  # get_view's answer is set_view's arguments
        for name in ("stock", "blocked", "copy"):
            assert w.delete_view(name) is None
        assert w.list_views() == [] == c.list_views()


@pytest.mark.parametrize(
    "call, exc",
    [
        (lambda m: m.set_view("A", [1], kind="include"), ValueError),
        (lambda m: m.set_view("", [1], kind="include"), ValueError),
        (lambda m: m.set_view("a/b", [1], kind="include"), ValueError),  # would reach another route
        (lambda m: m.set_view("é\n", [1], kind="include"), ValueError),
        (lambda m: m.set_view("x" * 65, [1], kind="include"), ValueError),
        (lambda m: m.set_view("a", [1], kind="x"), ValueError),
        (lambda m: m.set_view(5, [1], kind="include"), TypeError),
        (lambda m: m.set_view("a", [1], kind=None), TypeError),
        (lambda m: m.set_view("a", [1.5], kind="include"), TypeError),
        (lambda m: m.update_view("A", add=[1]), ValueError),
        (lambda m: m.update_view("a", remove=[0.5]), TypeError),
        (lambda m: m.get_view(None), TypeError),
        (lambda m: m.delete_view("a b"), ValueError),
        # two errors: the one SparseKNN checks first
        (lambda m: m.set_view("A", [1], kind="x"), ValueError),
        (lambda m: m.set_view(5, [1.5], kind=None), TypeError),
        (lambda m: m.update_view(5, add=[1.5]), TypeError),
    ],
)
def test_bad_view_arguments_raise_as_the_library_and_never_reach_the_server(call, exc):
    _raises_like_the_library(SparseKNN.load_model(MODEL), Client("http://127.0.0.1:9", token=TOKEN), call, exc)


def test_view_values_only_the_server_sees(writer):
    m = SparseKNN.load_model(MODEL)
    with Client(writer[1], token=TOKEN) as w:
        for x in (w, m):
            x.set_view("a", [10], kind="include")
        for call in (
            lambda x: x.get_view("nope"),
            lambda x: x.delete_view("nope"),
            lambda x: x.update_view("nope", add=[10]),
            lambda x: x.update_view("a", add=[20], remove=[20]),
            lambda x: x.update_view("nope", add=[20], remove=[20]),  # both: the overlap first
        ):
            _server_raises_like_the_library(m, w, call)
        w.delete_view("a")


def test_view_calls_on_the_wrong_address_or_token(writer):
    req_url, write_url = writer
    with Client(req_url, token=TOKEN) as c:  # the request address serves no view call but the list
        for call in (lambda: c.set_view("a", [10], kind="include"), lambda: c.get_view("a")):
            with pytest.raises(ServerError) as e:
                call()
            assert e.value.status == 404 and e.value.code == "not_found" and not isinstance(e.value, ValueError)
    for token in (None, "wrong"):
        with Client(write_url, token=token) as w:
            for call in (w.list_views, lambda: w.set_view("a", [10], kind="include")):
                with pytest.raises(ServerError) as e:
                    call()
                assert e.value.status == 401 and e.value.code == "unauthorized"
    with Client(write_url, token=TOKEN + "\n") as w:  # a secret file's newline: dropped, as the server does
        assert w.list_views() == []


def test_bad_tokens():
    for token in ("", "\n", "a b", "é", "a\tb", 5):
        with pytest.raises(ValueError, match="token") as e:
            Client(token=token)
        assert "a b" not in str(e.value)  # never echoed
    assert TOKEN not in repr(Client(token=TOKEN))


def _hold_the_write_slot(write_url):
    """A write whose body never finishes: the writer's one write slot is taken."""
    host, port = write_url.removeprefix("http://").rsplit(":", 1)
    s = socket.create_connection((host, int(port)))
    s.sendall(b"PUT /v1/views/held HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\n" % TOKEN.encode())
    s.sendall(b"Content-Length: 100\r\n\r\n{")
    return s


@pytest.mark.parametrize("n", [10, 300_000])  # 300k ids: a body past 1 MiB asks first
def test_a_refused_write_is_the_servers_answer(writer, n):
    """write_busy / unauthorized close the connection unread: a large body asks first
    (Expect: 100-continue), so the refusal arrives as itself, not as a reset mid-body."""
    ids = list(range(n))
    held = _hold_the_write_slot(writer[1])
    try:
        time.sleep(0.2)
        with Client(writer[1], token=TOKEN) as w:
            for _ in range(2):  # the refused connection is dropped, not pooled
                with pytest.raises(ServerError) as e:
                    w.set_view("big", ids, kind="exclude")
                assert e.value.status == 409 and e.value.code == "write_busy"
    finally:
        held.close()
    with Client(writer[1], token="wrong") as w, pytest.raises(ServerError, match="unauthorized"):
        w.set_view("big", ids, kind="exclude")
    with Client(writer[1], token=TOKEN) as w:
        _wait(lambda: _set_or_busy(w, ids), "the held write to end")
        t = time.monotonic()
        assert w.set_view("big", ids[::-1], kind="exclude")["given"] == n  # no change, no 1 s wait
        assert time.monotonic() - t < 0.9
        w.delete_view("big")


def _set_or_busy(w, ids):
    try:
        return w.set_view("big", ids, kind="exclude")["given"] == len(ids)
    except ServerError as e:
        assert e.code == "write_busy"
        return False


def test_writes_are_sent_once_reads_retried(monkeypatch):
    """A write is never sent again (one that landed and timed out would be applied twice, and a
    second DELETE answers unknown_view); reads retry as the request calls; DNS never."""
    sends = []

    def no_answer(self, method, *args, **kwargs):
        sends.append(method)
        raise ConnectionError("no answer")

    monkeypatch.setattr(Client, "_send", no_answer)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    c = Client(max_retries=2, token=TOKEN)
    for call in (
        lambda: c.set_view("a", [1], kind="include"),
        lambda: c.update_view("a", add=[1]),
        lambda: c.delete_view("a"),
    ):
        sends.clear()
        with pytest.raises(ConnectionError):
            call()
        assert len(sends) == 1
    for call in (lambda: c.get_view("a"), c.list_views):
        sends.clear()
        with pytest.raises(ConnectionError):
            call()
        assert sends == ["GET"] * 3
    monkeypatch.undo()
    tries = []
    orig = Client._send_on_pool
    monkeypatch.setattr(Client, "_send_on_pool", lambda self, *a: tries.append(1) or orig(self, *a))
    with pytest.raises(ConnectionError):
        Client("http://does-not-exist.invalid", timeout=1.0, max_retries=2).recommend([1])
    assert len(tries) == 1


def test_a_write_after_idle_takes_a_new_connection(writer):
    """The writer closed the idle connection (timeouts.header_read = 1 s): a write never uses
    it, so it neither fails on it nor is sent again."""
    with Client(writer[1], token=TOKEN) as w:
        assert w.list_views() == [] and len(w._idle) == 1
        time.sleep(1.5)
        assert w.set_view("fresh", [10], kind="include")["version"] == 1
        for _ in range(3):
            w.update_view("fresh", add=[20])
        w.delete_view("fresh")
        assert len(w._idle) <= 1  # a write's connection is closed, never pooled
