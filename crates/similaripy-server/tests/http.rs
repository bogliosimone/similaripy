//! The server over real HTTP on a loopback port: responses equal core
//! `serving::recommend` as the Python binding calls it (block resolved for
//! every core busy; the server's block differs on purpose: same bits), JSON
//! f32 parsed as Python + numpy do, edge rejections, a panicking connection,
//! metrics; gRPC on the same port: the same answers (ids and f32 bits) as
//! JSON, proto3 presence rules, errors as status codes; the answer's context
//! (model, request id, k, sorted, history counts) and same request -> same
//! bytes; hardening: graceful shutdown (in-flight requests
//! finish, new connections refused, grace), header-read / first-request /
//! keep-alive timeouts, and the binary's exit 0 on SIGTERM. `/v1/score`
//! (JSON and gRPC): the same bits as core `serving::score` (Python's
//! `SparseKNN.score`) and as recommend's scores, views, the history cap,
//! presence rules, errors and metrics.

use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::time::Duration;

use axum::http::{Method, StatusCode};
use axum::routing::get;
use bytes::Bytes;
use serde::Deserialize;
use similaripy_core::BlockSize;
use similaripy_core::preprocessing::Sparse;
use similaripy_core::serving::{Build, Model, Request, recommend, score};
use similaripy_core::serving::{Modified, ViewKind};
use similaripy_server::client::{call, connect, metric, send, send_with};
use similaripy_server::config::HistoryPolicy;
use similaripy_server::pb::recommender_client::RecommenderClient;
use similaripy_server::pb::{IdList, RecommendRequest, ScoreRequest};
use similaripy_server::view_file::ViewFile;
use similaripy_server::{App, Config, proto_from_json, router, serve};
use tonic::Code;
use tonic::transport::Channel;

const N: usize = 60;

/// xorshift64: deterministic data without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A random S over N items (float values: the bits matter), external ids
/// 1000 + 7i. Deterministic: two calls build equal models.
fn model() -> Model {
    model_times(1.0)
}

/// `model()` with every similarity times `f` (same ids, same n_recommendable).
fn model_times(f: f32) -> Model {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut indptr, mut indices, mut data) = (vec![0i64], vec![], vec![]);
    for _ in 0..N {
        let mut cols: Vec<i32> = (0..8).map(|_| rng.below(N) as i32).collect();
        cols.sort_unstable();
        cols.dedup();
        for c in cols {
            indices.push(c);
            data.push((rng.unit() + 0.01) * f);
        }
        indptr.push(indices.len() as i64);
    }
    let s = Sparse::csr((N, N), &indptr, &indices, &data);
    let ext: Vec<i64> = (0..N as i64).map(|i| 1000 + 7 * i).collect();
    Model::new(
        s,
        &Build {
            ids: Some(&ext),
            ..Build::default()
        },
    )
    .unwrap()
}

fn config(threads: usize) -> Config {
    let mut c = Config::default();
    c.server.threads = threads;
    // Several blocks here, one block in the Python reference: same bits.
    c.server.block_size = BlockSize::Size(16.try_into().unwrap());
    c.limits.max_history_ids = 20;
    c.limits.max_k = 50;
    c.model.name = "knn-test".into();
    c
}

/// A server on a free loopback port (its threads live until the test
/// process ends); `with_panic` adds a `/panic` route.
fn start(cfg: Config, with_panic: bool) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let mut r = router(app.clone());
    if with_panic {
        r = r.route("/panic", get(panics));
    }
    std::thread::spawn(move || serve(listener, None, app, r, std::future::pending()));
    addr
}

fn block_on<F: Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(f)
}

/// `POST /v1/recommend`'s answer, every field (unknown ones are an error:
/// the shape is the contract).
#[derive(Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct Reply {
    ids: Vec<i64>,
    scores: Vec<f32>,
    model: ModelInfo,
    request_id: String,
    k: usize,
    sorted: bool,
    views: Vec<String>,
    history: History,
}

#[derive(Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct ModelInfo {
    name: String,
}

#[derive(Deserialize, Debug, PartialEq, Clone, Copy)]
#[serde(deny_unknown_fields)]
struct History {
    given: u64,
    truncated: u64,
    unknown: u64,
}

/// An error's body, every field (the shape is the contract).
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct ErrorBody {
    error: ErrorInfo,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct ErrorInfo {
    code: String,
    message: String,
    request_id: String,
}

/// `text`'s error, its request id the header's.
fn error_of(h: &axum::http::HeaderMap, text: &str) -> ErrorInfo {
    let e = serde_json::from_str::<ErrorBody>(text)
        .unwrap_or_else(|e| panic!("{e}: {text}"))
        .error;
    assert_eq!(h["x-request-id"], e.request_id.as_str(), "{text}");
    e
}

/// A gRPC error's `x-error-code`.
fn grpc_code(e: &tonic::Status) -> &str {
    e.metadata()
        .get("x-error-code")
        .map_or("", |v| v.to_str().unwrap())
}

impl Reply {
    /// (ids, score bits)
    fn answer(&self) -> (Vec<i64>, Vec<u32>) {
        assert_eq!(self.ids.len(), self.scores.len(), "one score per id");
        let bits = self.scores.iter().map(|s| s.to_bits()).collect();
        (self.ids.clone(), bits)
    }
}

/// Python's call: `SparseKNN.recommend` → `serving::recommend` with the block
/// resolved for every core busy (`SparseKnn`).
fn python(m: &Model, req: &Request) -> (Vec<i64>, Vec<u32>) {
    let block = BlockSize::Auto.resolve(m.n_recommendable(), usize::MAX);
    let (mut ids, mut scores) = (vec![], vec![]);
    recommend(m, block, req, &mut ids, &mut scores).unwrap();
    (ids, scores.iter().map(|s| s.to_bits()).collect())
}

async fn post(addr: SocketAddr, body: &str) -> (StatusCode, String) {
    let mut c = connect(addr).await.unwrap();
    let (status, b) = send(&mut c, "/v1/recommend", Some(Bytes::from(body.to_string())))
        .await
        .unwrap();
    (status, String::from_utf8(b.to_vec()).unwrap())
}

async fn get_text(addr: SocketAddr, path: &str) -> String {
    let mut c = connect(addr).await.unwrap();
    let (status, b) = send(&mut c, path, None).await.unwrap();
    assert_eq!(status, StatusCode::OK);
    String::from_utf8(b.to_vec()).unwrap()
}

#[test]
fn same_ids_and_bits_as_python_recommend() {
    for policy in [HistoryPolicy::KeepFirst, HistoryPolicy::KeepLast] {
        same_bits_as_python_recommend(policy);
    }
}

/// 200 random requests under `policy`: the server keeps one end of a history
/// past max_history_ids = 20, the reference cuts the same end.
fn same_bits_as_python_recommend(policy: HistoryPolicy) {
    let mut cfg = config(2);
    cfg.limits.history_policy = policy;
    let addr = start(cfg, false);
    let reference = model();
    let mut rng = Rng(42);
    block_on(async {
        for case in 0..200 {
            let len = 1 + rng.below(30); // past max_history_ids = 20 sometimes
            // Some unknown ids (ignored), some duplicates.
            let ids: Vec<i64> = (0..len)
                .map(|_| 1000 + rng.below(N + 5) as i64 * 7)
                .collect();
            // signed: a negative weight is a dislike (docs: Dislikes)
            let weights: Option<Vec<f32>> =
                (case % 2 == 0).then(|| (0..len).map(|_| rng.unit() * 4.0 - 1.0).collect());
            let include: Option<Vec<i64>> =
                (case % 5 == 1).then(|| (0..30).map(|_| 1000 + rng.below(N) as i64 * 7).collect());
            let exclude: Option<Vec<i64>> =
                (case % 7 == 2).then(|| (0..5).map(|_| 1000 + rng.below(N) as i64 * 7).collect());
            let (k, exclude_history) = (1 + rng.below(50), case % 3 != 0);
            let body = serde_json::json!({
                "history": ids, "weights": weights, "k": k, "exclude_history": exclude_history,
                "include_ids": include, "exclude_ids": exclude,
            });
            let (status, text) = post(addr, &body.to_string()).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let got: Reply = serde_json::from_str(&text).unwrap();
            // The server keeps one end, max_history_ids (and their weights).
            // Cut ids are still seen: excluded under exclude_history.
            let cut = len.saturating_sub(20);
            let kept = match policy {
                HistoryPolicy::KeepLast => cut..len,
                _ => 0..len - cut,
            };
            let mut excluded = exclude.clone();
            if exclude_history && cut > 0 {
                let e = excluded.get_or_insert_default();
                e.extend(&ids[..kept.start]);
                e.extend(&ids[kept.end..]);
            }
            let want = python(
                &reference,
                &Request {
                    history: &ids[kept.clone()],
                    weights: weights.as_deref().map(|w| &w[kept.clone()]),
                    k,
                    exclude_history,
                    include_ids: include.as_deref(),
                    exclude_ids: excluded.as_deref(),
                    ..Default::default()
                },
            );
            assert_eq!(got.answer(), want, "{policy:?} case {case}: {body}");
        }
    });
}

#[test]
fn defaults_when_not_sent() {
    // The request's defaults are Python's (rule 1: k 10, exclude_history and
    // sorted true), absent or null alike: Python's answer, in its order.
    let addr = start(config(1), false);
    let reference = model();
    let ids = [1000, 1007, 1014, 1070];
    let req = Request {
        history: &ids,
        ..Default::default()
    };
    let want = python(&reference, &req);
    assert_eq!(want.0.len(), 10);
    block_on(async {
        for body in [
            r#"{"history": [1000, 1007, 1014, 1070]}"#,
            r#"{"history": [1000, 1007, 1014, 1070], "k": null, "sorted": null}"#,
        ] {
            let (status, text) = post(addr, body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let got: Reply = serde_json::from_str(&text).unwrap();
            assert!(got.sorted && got.k == 10, "{text}");
            assert_eq!(got.answer(), want, "{body}");
        }
    });
}

/// Requests: a weight's JSON decimal → f32 as `numpy.float32(json.loads(..))`
/// does (correctly rounded f64, then rounded to f32), through the server:
/// decimals just above an f32 halfway point are where serde's direct f32
/// parse rounds otherwise. Responses: an f32 the server writes, read back
/// that way, keeps its bits: every finite f32 but one (±7.038531e-26: f64 then
/// f32 rounds twice; checked exhaustively in review, accepted).
#[test]
fn json_f32_parsed_as_python() {
    let addr = start(config(1), false);
    let reference = model();
    let mut rng = Rng(7);
    block_on(async {
        for _ in 0..300 {
            // Halfway between two f32 in [1, 2): exact in f64 (24 fractional
            // binary digits = 24 decimals); a trailing 1 puts it just above.
            let a = 1.0 + rng.unit();
            let mid = (f64::from(a) + f64::from(f32::from_bits(a.to_bits() + 1))) / 2.0;
            let random = f64::from(rng.unit()) * 10.0 + 1e-9;
            for s in [
                format!("{mid:.40}"),
                format!("{mid:.40}1"),
                format!("{random:e}"),
            ] {
                let body = format!(r#"{{"history": [1000], "weights": [{s}], "k": 50}}"#);
                let (status, text) = post(addr, &body).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                let got: Reply = serde_json::from_str(&text).unwrap();
                let w = [s.parse::<f64>().unwrap() as f32];
                let req = Request {
                    history: &[1000],
                    weights: Some(&w),
                    k: 50,
                    ..Default::default()
                };
                assert_eq!(got.answer(), python(&reference, &req), "{s}");
            }
        }
    });
    for _ in 0..100_000 {
        let f = f32::from_bits(rng.next() as u32 & 0x7f7f_ffff); // finite
        let text = serde_json::to_string(&f).unwrap();
        let back = text.parse::<f64>().unwrap() as f32;
        assert_eq!(back.to_bits(), f.to_bits(), "{text}");
    }
}

/// `errors_total{code}`'s non-zero series: code -> count.
fn errors_by_code(m: &str) -> BTreeMap<&str, u64> {
    m.lines()
        .filter_map(|l| l.strip_prefix("similaripy_server_errors_total{code=\""))
        .filter_map(|l| l.split_once("\"} "))
        .map(|(c, v)| (c, v.parse().unwrap()))
        .filter(|&(_, v)| v > 0)
        .collect()
}

#[test]
fn edge_rejections() {
    let addr = start(config(1), false);
    block_on(async {
        for (body, status, code, msg) in [
            (
                r#"{"history": [1000], "weight": [2.0]}"#,
                400,
                "bad_json",
                "unknown field",
            ),
            (
                r#"{"history": [1000], "k": 51}"#,
                400,
                "k_over_max",
                "max_k",
            ),
            // The pre-1.0 name: a clear error, never an empty history.
            (r#"{"ids": [1000]}"#, 400, "bad_json", "unknown field `ids`"),
            // The worker's two checks, one code (Code::BadWeights).
            (
                r#"{"history": [1000, 1007], "weights": [1.0]}"#,
                400,
                "bad_weights",
                "len(weights)",
            ),
            // Finite, but over MAX_WEIGHT: the edge (sums would overflow), a
            // code of its own (Python has no such limit)
            (
                r#"{"history": [1000], "weights": [-1e31]}"#,
                400,
                "weight_over_max",
                "|weight| over 1e30",
            ),
            (r#"{"history": "x"}"#, 400, "bad_json", "invalid type"),
            (r#"{"k": 3}"#, 400, "bad_json", "missing field"),
            (r#"{"history": [1"#, 400, "bad_json", "EOF"),
        ] {
            let (got, h, text) = post_with(addr, body, &[]).await;
            assert_eq!(got.as_u16(), status, "{body:.80}: {text}");
            let e = error_of(&h, &text);
            assert_eq!(e.code, code, "{body:.80}: {text}");
            assert!(e.message.contains(msg), "{body:.80}: {text}");
        }
        // The worker's other weights check: the same code.
        let body = r#"{"history": [1000], "weights": [1e39]}"#;
        let (_, h, text) = post_with(addr, body, &[]).await;
        let e = error_of(&h, &text);
        assert_eq!(
            (&e.code[..], e.message.contains("finite")),
            ("bad_weights", true),
            "{text}"
        );
        let m = get_text(addr, "/metrics").await;
        // Counted by code, at the edge or from the worker alike.
        let want = [
            ("bad_json", 5),
            ("k_over_max", 1),
            ("bad_weights", 2),
            ("weight_over_max", 1),
        ];
        assert_eq!(errors_by_code(&m), BTreeMap::from(want), "{m}");
    });
}

/// Tonic's fallback answers any unknown path 200 with no body: a probe on
/// `/healthz` would pass forever.
#[test]
fn unknown_paths_are_404_and_unknown_grpc_methods_unimplemented() {
    use std::io::Write;
    let addr = start(config(1), false);
    // Unknown gRPC service and method: gRPC's own error, HTTP 200.
    for path in ["/x.Y/Z", "/similaripy.v1.Recommender/Nope"] {
        let mut s = raw(addr);
        write!(
            s,
            "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/grpc+proto\r\n\
             Content-Length: 0\r\n\r\n"
        )
        .unwrap();
        let text = read_head(&mut s);
        assert!(text.starts_with("HTTP/1.1 200"), "{path}: {text}");
        assert!(text.contains("grpc-status: 12\r\n"), "{path}: {text}");
    }
    block_on(async {
        for (method, path, body) in [
            (Method::GET, "/healthz", None),
            (Method::POST, "/v1/recomend", Some(r#"{"history": [1000]}"#)),
            (Method::DELETE, "/", None),
        ] {
            let (s, h, v) = call_json(addr, method, path, body, &[]).await;
            assert_eq!(s, StatusCode::NOT_FOUND, "{path}: {v}");
            let e = error_of(&h, &v.to_string());
            assert_eq!(e.code, "not_found", "{path}");
            assert!(e.message.contains(path), "{}", e.message);
        }
        // A known path with a wrong method: still axum's 405.
        let (s, _, _) = call_json(addr, Method::GET, "/v1/recommend", None, &[]).await;
        assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED);
        let m = get_text(addr, "/metrics").await;
        assert_eq!(
            errors_by_code(&m),
            BTreeMap::from([("not_found", 3)]),
            "{m}"
        );
    });
}

#[test]
fn a_panicking_request_leaves_its_thread_serving() {
    let addr = start(config(1), true);
    block_on(async {
        let mut c = connect(addr).await.unwrap();
        assert!(send(&mut c, "/panic", None).await.is_err());
        // The one thread serves the next connection, its worker clean.
        let (status, text) = post(addr, r#"{"history": [1000, 1007]}"#).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(get_text(addr, "/health").await, "ok");
    });
}

#[test]
fn connections_gauge_counts_open_connections() {
    let addr = start(config(1), false);
    block_on(async {
        let open = |m: String| metric(&m, "similaripy_server_open_connections").unwrap();
        // Two held (a request each: accepted and handed to the thread) +
        // the scrape's own.
        let mut a = connect(addr).await.unwrap();
        let mut b = connect(addr).await.unwrap();
        for c in [&mut a, &mut b] {
            send(c, "/health", None).await.unwrap();
        }
        let m = get_text(addr, "/metrics").await;
        assert_eq!(open(m.clone()), 3.0);
        // Accepted so far: the two and the scrape's.
        assert_eq!(
            metric(&m, "similaripy_server_accepted_connections_total"),
            Some(3.0)
        );
        drop((a, b));
        // Closed once the server reads their FIN: only the scrape's.
        let t = std::time::Instant::now();
        while open(get_text(addr, "/metrics").await) != 1.0 {
            assert!(t.elapsed() < Duration::from_secs(5), "never back to 1");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
}

/// `empty_results_total`: recommend queries answered with no items (an empty
/// history, all ids unknown, a batch's each), not score calls.
#[test]
fn empty_answers_are_counted() {
    let addr = start(config(1), false);
    block_on(async {
        let empty = |m: &str| metric(m, "similaripy_server_empty_results_total").unwrap();
        assert_eq!(empty(&get_text(addr, "/metrics").await), 0.0);
        post(addr, r#"{"history": [1000, 1007]}"#).await; // items
        post(addr, r#"{"history": []}"#).await;
        post(addr, r#"{"history": [5, 99]}"#).await; // unknown ids only
        let batch = r#"{"queries": [{"history": []}, {"history": [1000]}]}"#;
        let (s, _, t) = post_to_with(addr, "/v1/recommend_batch", batch, &[]).await;
        assert_eq!(s, StatusCode::OK, "{t}");
        let (s, _, t) = post_score(addr, r#"{"history": [], "ids": [1000]}"#).await;
        assert_eq!(s, StatusCode::OK, "{t}");
        assert_eq!(empty(&get_text(addr, "/metrics").await), 3.0);
    });
}

#[test]
fn metrics_count_served_requests_per_thread() {
    let addr = start(config(2), false);
    block_on(async {
        // Two connections: round-robin puts one on each thread. Warm-up
        // requests are not counted.
        let long: Vec<i64> = (0..25).map(|i| 1000 + 7 * i).collect();
        post(addr, r#"{"history": [1000, 1007, 99]}"#).await;
        post(addr, &serde_json::json!({ "history": long }).to_string()).await;
        let m = get_text(addr, "/metrics").await;
        // The model's gauges: its catalog and the ids an answer can hold.
        let model = model();
        assert_eq!(
            metric(&m, "similaripy_server_ids"),
            Some(model.n_ids() as f64),
            "{m}"
        );
        assert_eq!(
            metric(&m, "similaripy_server_recommendable"),
            Some(model.n_recommendable() as f64),
            "{m}"
        );
        for line in [
            "similaripy_server_threads 2\n",
            "similaripy_server_block_size 16\n",
            "similaripy_server_queries_total{thread=\"0\"} 1\n",
            "similaripy_server_queries_total{thread=\"1\"} 1\n",
            "similaripy_server_truncated_total 1\n",
            "similaripy_server_history_ids_total 23\n", // 3 + the 20 kept
            "similaripy_server_known_ids_total 22\n",   // 99 is unknown
            "similaripy_server_compute_seconds_count{endpoint=\"recommend\",transport=\"http\"} 2\n",
            "similaripy_server_compute_seconds_count{endpoint=\"recommend\",transport=\"grpc\"} 0\n",
            "similaripy_server_request_seconds_bucket{endpoint=\"recommend\",transport=\"http\",le=\"1\"} 2\n",
            "similaripy_server_request_seconds_bucket{endpoint=\"recommend\",transport=\"http\",le=\"+Inf\"} 2\n",
            "similaripy_server_max_connections 1024\n",
            // No views.path
            "similaripy_server_view_last_check_timestamp_seconds 0\n",
        ] {
            assert!(m.contains(line), "{line:?} not in\n{m}");
        }
        // Per server thread only (the write address's slot counts errors).
        assert!(!m.contains("queries_total{thread=\"2\"}"), "{m}");
        // This scrape's own connection; the two posts' are closed (or
        // closing: the server may not have seen their FIN yet).
        let open = metric(&m, "similaripy_server_open_connections").unwrap();
        assert!((1.0..=3.0).contains(&open), "{m}");
        let info = format!(
            "similaripy_server_info{{version=\"{}\",model=\"knn-test\"}} 1\n",
            env!("CARGO_PKG_VERSION")
        );
        assert!(m.contains(&info), "{info:?} not in\n{m}");
        #[cfg(unix)]
        assert!(
            metric(&m, "process_cpu_seconds_total").is_some_and(|s| s > 0.0),
            "{m}"
        );
        // After 2026-01-01, not in the future
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        assert!(
            metric(&m, "process_start_time_seconds").is_some_and(|s| (1.767e9..=now).contains(&s)),
            "{m}"
        );
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        assert!(
            metric(&m, "process_resident_memory_bytes").is_some_and(|b| b > 1e6),
            "{m}"
        );
        assert_eq!(
            metric(&m, "similaripy_server_compute_seconds_count"),
            Some(2.0)
        );
    });
}

async fn panics() -> &'static str {
    panic!("a handler panic (test)")
}

async fn grpc(addr: SocketAddr) -> RecommenderClient<Channel> {
    RecommenderClient::connect(format!("http://{addr}"))
        .await
        .unwrap()
}

/// (ids, score bits) of a gRPC answer.
async fn ask(c: &mut RecommenderClient<Channel>, q: RecommendRequest) -> (Vec<i64>, Vec<u32>) {
    let r = c.recommend(q).await.unwrap().into_inner();
    (r.ids, r.scores.iter().map(|s| s.to_bits()).collect())
}

/// (ids, score bits) of a JSON answer.
async fn ask_json(addr: SocketAddr, body: &str) -> (Vec<i64>, Vec<u32>) {
    let (status, text) = post(addr, body).await;
    assert_eq!(status, StatusCode::OK, "{body}: {text}");
    serde_json::from_str::<Reply>(&text).unwrap().answer()
}

/// A batch's answers are the single calls', bit for bit, over JSON and gRPC:
/// the options shared (k, include_ids / exclude_ids, views, sorted or not), per
/// query its history (one cut past max_history_ids, one empty, unknown ids)
/// and weights; the score batch the same. 0 queries, the batch cap, a bad
/// query named by its index.
#[test]
fn batch_answers_are_the_single_answers() {
    for policy in [HistoryPolicy::KeepFirst, HistoryPolicy::KeepLast] {
        batch_answers_are_single(policy);
    }
}

/// The batch check under `policy` (a history past max_history_ids is cut at
/// the same end in a batch and alone).
fn batch_answers_are_single(policy: HistoryPolicy) {
    let (mut cfg, _d) = views_config(2);
    cfg.limits.max_batch = 5;
    cfg.limits.history_policy = policy;
    let addr = start(cfg, false);
    let item = |i: usize| 1000 + 7 * (i % N) as i64;
    let histories: Vec<(Vec<i64>, Option<Vec<f64>>)> = vec![
        (vec![item(1), item(2), 5], None),
        // Past max_history_ids = 20: cut, the cut ids still excluded.
        (
            (0..25).map(|i| item(i * 2)).collect(),
            Some((0..25).map(|i| 0.5 + f64::from(i) / 10.0).collect()),
        ),
        (vec![], None),
        (
            vec![item(10), item(11), item(12)],
            Some(vec![1.0, 2.0, 0.1]),
        ),
    ];
    let include: Vec<i64> = (0..N).step_by(3).map(item).collect();
    let options = [
        String::new(),
        r#""k": 50"#.into(),
        // Items the "even" view allows (an exclude it already drops is a no-op)
        format!(
            r#""k": 7, "views": ["even"], "exclude_ids": {:?}"#,
            [4, 6, 8, 14, 16, 50, 52].map(item)
        ),
        format!(r#""k": 50, "include_ids": {include:?}, "sorted": false"#),
        r#""exclude_history": false, "views": ["even", "head"]"#.into(),
        r#""include_ids": []"#.into(),
    ];
    let query = |(h, w): &(Vec<i64>, Option<Vec<f64>>)| match w {
        Some(w) => format!(r#""history": {h:?}, "weights": {w:?}"#),
        None => format!(r#""history": {h:?}"#),
    };
    let with = |a: String, b: &str| match b {
        "" => format!("{{{a}}}"),
        b => format!("{{{a}, {b}}}"),
    };
    let json = |path: &'static str, body: String| async move {
        let (s, _, t) = post_to_with(addr, path, &body, &[]).await;
        assert_eq!(s, StatusCode::OK, "{body}: {t}");
        serde_json::from_str::<serde_json::Value>(&t).unwrap()
    };
    block_on(async {
        let mut g = grpc(addr).await;
        for opts in &options {
            let qs: Vec<String> = histories
                .iter()
                .map(|q| format!("{{{}}}", query(q)))
                .collect();
            let batch = format!(r#""queries": [{}]"#, qs.join(", "));
            let b = json("/v1/recommend_batch", with(batch, opts)).await;
            let mut gb = similaripy_server::pb::RecommendBatchRequest::default();
            for (u, q) in histories.iter().enumerate() {
                let single = with(query(q), opts);
                let s = json("/v1/recommend", single.clone()).await;
                let a = &b["results"][u];
                for key in ["ids", "scores", "history"] {
                    assert_eq!(a[key], s[key], "{opts} query {u} {key}");
                }
                for key in ["k", "sorted", "views", "model"] {
                    assert_eq!(b[key], s[key], "{opts} {key}");
                }
                // gRPC: the same request, its options once.
                let p = proto_from_json(single.as_bytes()).unwrap();
                gb.queries.push(similaripy_server::pb::RecommendQuery {
                    history: p.history.clone(),
                    weights: p.weights.clone(),
                });
                gb.k = p.k;
                gb.exclude_history = p.exclude_history;
                gb.include_ids = p.include_ids.clone();
                gb.exclude_ids = p.exclude_ids.clone();
                gb.sorted = p.sorted;
                gb.views = p.views.clone();
            }
            let singles: Vec<_> = gb
                .queries
                .iter()
                .map(|q| RecommendRequest {
                    history: q.history.clone(),
                    weights: q.weights.clone(),
                    k: gb.k,
                    exclude_history: gb.exclude_history,
                    include_ids: gb.include_ids.clone(),
                    exclude_ids: gb.exclude_ids.clone(),
                    sorted: gb.sorted,
                    views: gb.views.clone(),
                })
                .collect();
            let r = g.recommend_batch(gb).await.unwrap().into_inner();
            assert_eq!(r.results.len(), histories.len());
            for (u, (a, q)) in r.results.iter().zip(singles).enumerate() {
                let bits = a.scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    (a.ids.clone(), bits),
                    ask(&mut g, q).await,
                    "{opts} grpc {u}"
                );
                // JSON's answer, the same bits.
                let ids: Vec<i64> = serde_json::from_value(b["results"][u]["ids"].clone()).unwrap();
                assert_eq!(a.ids, ids);
            }
        }

        // Scores: per query its ids, the views shared.
        let ids = [item(3), item(4), 5, item(3), item(40)];
        for views in ["", r#""views": ["even"]"#] {
            let qs: Vec<String> = histories
                .iter()
                .map(|q| format!("{{{}, \"ids\": {ids:?}}}", query(q)))
                .collect();
            let batch = format!(r#""queries": [{}]"#, qs.join(", "));
            let b = json("/v1/score_batch", with(batch, views)).await;
            for (u, q) in histories.iter().enumerate() {
                let single = with(format!("{}, \"ids\": {ids:?}", query(q)), views);
                let s = json("/v1/score", single).await;
                for key in ["scores", "history"] {
                    assert_eq!(b["results"][u][key], s[key], "{views} score {u} {key}");
                }
                assert_eq!(b["views"], s["views"]);
            }
            let views: Vec<String> = serde_json::from_value(b["views"].clone()).unwrap();
            let gq = similaripy_server::pb::ScoreBatchRequest {
                queries: histories
                    .iter()
                    .map(|(h, w)| similaripy_server::pb::ScoreQuery {
                        history: h.clone(),
                        weights: w.iter().flatten().map(|&x| x as f32).collect(),
                        ids: ids.to_vec(),
                    })
                    .collect(),
                views: views.clone(),
            };
            let r = g.score_batch(gq).await.unwrap().into_inner();
            for (u, a) in r.results.iter().enumerate() {
                let (h, w) = &histories[u];
                let one = ScoreRequest {
                    history: h.clone(),
                    weights: w.iter().flatten().map(|&x| x as f32).collect(),
                    ids: ids.to_vec(),
                    views: views.clone(),
                };
                let s = g.score(one).await.unwrap().into_inner();
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.scores), bits(&s.scores), "grpc score {u}");
                assert_eq!(a.history, s.history);
            }
        }

        // No queries: no answers, the context.
        let b = json("/v1/recommend_batch", r#"{"queries": []}"#.into()).await;
        assert_eq!(b["results"], serde_json::json!([]));
        assert_eq!(b["k"], 10);
        let b = json("/v1/score_batch", r#"{"queries": []}"#.into()).await;
        assert_eq!(b["results"], serde_json::json!([]));
        let r = g
            .recommend_batch(similaripy_server::pb::RecommendBatchRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert!(r.results.is_empty());

        // Over limits.max_batch = 5: refused, both formats.
        let six = format!(
            r#"{{"queries": [{}]}}"#,
            [r#"{"history": [1000]}"#; 6].join(",")
        );
        let (s, h, t) = post_to_with(addr, "/v1/recommend_batch", &six, &[]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let e = error_of(&h, &t);
        assert!(
            e.code == "batch_over_max" && e.message.contains("max_batch = 5"),
            "{t}"
        );
        let many = similaripy_server::pb::RecommendBatchRequest {
            queries: vec![Default::default(); 6],
            ..Default::default()
        };
        let e = g.recommend_batch(many).await.unwrap_err();
        assert_eq!(
            (e.code(), grpc_code(&e)),
            (Code::InvalidArgument, "batch_over_max")
        );

        // One bad query fails the call; the message names it.
        let bad =
            r#"{"queries": [{"history": [1000]}, {"history": [1000, 1007], "weights": [1]}]}"#;
        let (s, h, t) = post_to_with(addr, "/v1/recommend_batch", bad, &[]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let e = error_of(&h, &t);
        assert!(
            e.code == "bad_weights" && e.message.starts_with("queries[1]: "),
            "{t}"
        );
        let bad = r#"{"queries": [{"history": [1000], "ids": [1000, 1000]}], "views": ["nope"]}"#;
        let (s, h, t) = post_to_with(addr, "/v1/score_batch", bad, &[]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!(error_of(&h, &t).code, "unknown_view", "{t}");
        // Too many ids in query 1: refused before any query runs (no
        // score_batch compute sample below).
        let over = vec!["1000"; 10_001].join(",");
        let bad = format!(
            r#"{{"queries": [{{"history": [1000], "ids": [1000]}}, {{"history": [1000], "ids": [{over}]}}]}}"#
        );
        let (s, h, t) = post_to_with(addr, "/v1/score_batch", &bad, &[]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let e = error_of(&h, &t);
        assert!(
            e.code == "score_ids_over_max" && e.message.starts_with("queries[1]: 10001 ids"),
            "{t}"
        );

        // The batch endpoints' own series.
        let m = get_text(addr, "/metrics").await;
        for line in [
            "similaripy_server_compute_seconds_count{endpoint=\"recommend_batch\",transport=\"http\"} 7\n",
            "similaripy_server_compute_seconds_count{endpoint=\"recommend_batch\",transport=\"grpc\"} 6\n",
            "similaripy_server_compute_seconds_count{endpoint=\"score_batch\",transport=\"http\"} 2\n",
            "similaripy_server_compute_seconds_count{endpoint=\"score_batch\",transport=\"grpc\"} 2\n",
        ] {
            assert!(m.contains(line), "{line:?} not in\n{m}");
        }
    });
}

#[test]
fn grpc_answers_equal_json() {
    // Random requests both ways on one port: sorted / unsorted, weighted,
    // empty histories, k past the candidates, histories past max_history_ids
    // (cut ids still excluded), include_ids / exclude_ids.
    let addr = start(config(2), false);
    let mut rng = Rng(11);
    block_on(async {
        let mut c = grpc(addr).await;
        let mut sizes = [0usize; 3]; // empty answers, short answers, cut histories
        for case in 0..300 {
            let len = rng.below(31);
            let ids: Vec<i64> = (0..len)
                .map(|_| 1000 + rng.below(N + 5) as i64 * 7)
                .collect();
            // signed: a negative weight is a dislike (docs: Dislikes)
            let weights: Option<Vec<f32>> =
                (case % 2 == 0).then(|| (0..len).map(|_| rng.unit() * 4.0 - 1.0).collect());
            let include: Option<Vec<i64>> =
                (case % 5 == 1).then(|| (0..30).map(|_| 1000 + rng.below(N) as i64 * 7).collect());
            let exclude: Option<Vec<i64>> =
                (case % 7 == 2).then(|| (0..5).map(|_| 1000 + rng.below(N) as i64 * 7).collect());
            let k = 1 + rng.below(50);
            let body = serde_json::json!({
                "history": ids, "weights": weights, "k": k,
                "exclude_history": case % 3 != 0, "include_ids": include, "exclude_ids": exclude,
                "sorted": case % 4 != 3,
            })
            .to_string();
            let want = ask_json(addr, &body).await;
            let got = ask(&mut c, proto_from_json(body.as_bytes()).unwrap()).await;
            assert_eq!(got, want, "case {case}: {body}");
            sizes[0] += want.0.is_empty() as usize;
            sizes[1] += (!want.0.is_empty() && want.0.len() < k) as usize;
            sizes[2] += (len > 20) as usize;
        }
        assert!(sizes.iter().all(|&n| n > 5), "{sizes:?}");
    });
}

#[test]
fn grpc_presence_rules() {
    let addr = start(config(1), false);
    let ids = vec![1000, 1007, 1014, 1070];
    block_on(async {
        let mut c = grpc(addr).await;
        // Nothing but ids: JSON's defaults (k 10, exclude_history, sorted).
        let only_ids = RecommendRequest {
            history: ids.clone(),
            ..Default::default()
        };
        let defaults = ask(&mut c, only_ids.clone()).await;
        assert_eq!(defaults.0.len(), 10);
        assert_eq!(
            defaults,
            ask_json(addr, r#"{"history": [1000, 1007, 1014, 1070]}"#).await
        );
        // Empty weights = not sent = unweighted.
        let unweighted = RecommendRequest {
            weights: vec![],
            ..only_ids.clone()
        };
        assert_eq!(ask(&mut c, unweighted).await, defaults);
        // include absent = every item; an empty IdList = no item.
        let none = RecommendRequest {
            include_ids: Some(IdList { ids: vec![] }),
            ..only_ids.clone()
        };
        assert_eq!(ask(&mut c, none).await, (vec![], vec![]));
        let json = ask_json(
            addr,
            r#"{"history": [1000, 1007, 1014, 1070], "include_ids": []}"#,
        )
        .await;
        assert_eq!(json, (vec![], vec![]));
        // An empty history: an empty answer, not an error.
        let empty = ask(&mut c, RecommendRequest::default()).await;
        assert_eq!(empty, (vec![], vec![]));
    });
}

/// A raw gRPC `Recommend` on an h2 connection with this `grpc-timeout`
/// (tonic's client would time the call out itself): (`grpc-status`,
/// `x-error-code`, the echoed `x-request-id`), from the headers or the
/// trailers.
async fn recommend_with_timeout(
    s: &mut hyper::client::conn::http2::SendRequest<http_body_util::Full<Bytes>>,
    addr: SocketAddr,
    timeout: &str,
) -> (String, String, String) {
    use http_body_util::BodyExt;
    let q = RecommendRequest {
        history: vec![1000, 1007],
        ..Default::default()
    };
    let msg = prost::Message::encode_to_vec(&q);
    let mut body = vec![0u8];
    body.extend((msg.len() as u32).to_be_bytes());
    body.extend(msg);
    let req =
        axum::http::Request::post(format!("http://{addr}/similaripy.v1.Recommender/Recommend"))
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .header("grpc-timeout", timeout)
            .header("x-request-id", "dl-1")
            .body(http_body_util::Full::new(Bytes::from(body)))
            .unwrap();
    let (parts, b) = s.send_request(req).await.unwrap().into_parts();
    let trailers = b
        .collect()
        .await
        .unwrap()
        .trailers()
        .cloned()
        .unwrap_or_default();
    let get = |k: &str| {
        let v = parts.headers.get(k).or(trailers.get(k));
        v.map_or("", |v| v.to_str().unwrap()).to_string()
    };
    (get("grpc-status"), get("x-error-code"), get("x-request-id"))
}

#[test]
fn grpc_deadline_passed_is_not_computed() {
    let addr = start(config(1), false);
    block_on(async {
        let io = hyper_util::rt::TokioIo::new(tokio::net::TcpStream::connect(addr).await.unwrap());
        let (mut s, conn) =
            hyper::client::conn::http2::handshake(hyper_util::rt::TokioExecutor::new(), io)
                .await
                .unwrap();
        tokio::spawn(conn);
        // 1 ns: run out by the time the handler runs, always (4 = DEADLINE_EXCEEDED).
        // Not pinned here: the deadline counts from the headers read, not the
        // handler's start (hyper 1.12 `proto/h2/server.rs` calls the service,
        // `Stamp`, as it accepts a stream; the router's `call` runs at the turn).
        assert_eq!(
            recommend_with_timeout(&mut s, addr, "1n").await,
            ("4".into(), "deadline_exceeded".into(), "dl-1".into())
        );
        // A live deadline, and a malformed one (ignored): answered
        for t in ["10S", "5x"] {
            assert_eq!(
                recommend_with_timeout(&mut s, addr, t).await,
                ("0".into(), "".into(), "dl-1".into()),
                "{t}"
            );
        }
        let m = get_text(addr, "/metrics").await;
        assert_eq!(
            errors_by_code(&m),
            BTreeMap::from([("deadline_exceeded", 1)])
        );
        // The expired call was never computed: 2 computes for 3 calls
        for want in [
            "similaripy_server_compute_seconds_count{endpoint=\"recommend\",transport=\"grpc\"} 2\n",
            "similaripy_server_request_seconds_count{endpoint=\"recommend\",transport=\"grpc\"} 3\n",
        ] {
            assert!(m.contains(want), "{want}");
        }
    });
}

#[test]
fn grpc_errors_are_status_codes() {
    let addr = start(config(1), false);
    block_on(async {
        let mut c = grpc(addr).await;
        for (q, code, msg) in [
            (
                RecommendRequest {
                    history: vec![1000],
                    k: Some(51),
                    ..Default::default()
                },
                "k_over_max",
                "max_k",
            ),
            (
                RecommendRequest {
                    history: vec![1000, 1007],
                    weights: vec![1.0],
                    ..Default::default()
                },
                "bad_weights",
                "len(weights)",
            ),
        ] {
            let e = c.recommend(q).await.unwrap_err();
            assert_eq!(e.code(), Code::InvalidArgument, "{e:?}");
            assert_eq!(grpc_code(&e), code, "{e:?}");
            assert!(e.message().contains(msg), "{e:?}");
        }
        // After the errors the connection still serves; JSON on the same port too.
        let q = RecommendRequest {
            history: vec![1000, 1007],
            ..Default::default()
        };
        assert!(!ask(&mut c, q).await.0.is_empty());
        assert!(
            !ask_json(addr, r#"{"history": [1000, 1007]}"#)
                .await
                .0
                .is_empty()
        );
        let m = get_text(addr, "/metrics").await;
        for line in [
            "similaripy_server_errors_total{code=\"k_over_max\"} 1\n",
            "similaripy_server_errors_total{code=\"bad_weights\"} 1\n",
            "similaripy_server_compute_seconds_count{endpoint=\"recommend\",transport=\"grpc\"} 2\n",
            "similaripy_server_compute_seconds_count{endpoint=\"recommend\",transport=\"http\"} 1\n",
            "similaripy_server_request_seconds_count{endpoint=\"recommend\",transport=\"grpc\"} 3\n",
        ] {
            assert!(m.contains(line), "{line:?} not in\n{m}");
        }
        // Label-aware reads sum the formats.
        assert_eq!(
            metric(&m, "similaripy_server_compute_seconds_count"),
            Some(3.0)
        );
    });
}

#[test]
fn history_policy_reject_and_config() {
    let mut cfg = config(1);
    cfg.limits.history_policy = HistoryPolicy::Reject;
    let addr = start(cfg.clone(), false);
    let ids: Vec<i64> = (0..20).map(|i| 1000 + 7 * i).collect(); // = max_history_ids
    block_on(async {
        let mut c = grpc(addr).await;
        let q = RecommendRequest {
            history: ids.clone(),
            k: Some(50),
            ..Default::default()
        };
        // reject: one id past max_history_ids is a 400 / INVALID_ARGUMENT.
        let long = [&ids[..], &[1140]].concat();
        let body = serde_json::json!({ "history": long }).to_string();
        let (status, h, text) = post_with(addr, &body, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        let e = error_of(&h, &text);
        assert_eq!(e.code, "history_ids_over_max", "{text}");
        assert!(
            e.message.contains("21 history ids > max_history_ids = 20"),
            "{text}"
        );
        let e = c
            .recommend(RecommendRequest { history: long, ..q })
            .await
            .unwrap_err();
        assert_eq!(e.code(), Code::InvalidArgument, "{e:?}");
        assert_eq!(grpc_code(&e), "history_ids_over_max", "{e:?}");
        let m = get_text(addr, "/metrics").await;
        let want = BTreeMap::from([("history_ids_over_max", 2)]);
        assert_eq!(errors_by_code(&m), want, "{m}");
        assert!(m.contains("similaripy_server_truncated_total 0\n"), "{m}");
        // GET /config: the resolved config.
        let got: Config = serde_json::from_str(&get_text(addr, "/config").await).unwrap();
        assert_eq!(got, cfg);
    });
}

#[test]
fn max_body_bytes() {
    let mut cfg = config(1);
    cfg.limits.max_body_bytes = 200;
    let addr = start(cfg, false);
    block_on(async {
        let mut c = grpc(addr).await;
        // A body over max_body_bytes: 413 / OUT_OF_RANGE. JSON's: with the
        // request id (`error_of`), from its Content-Length, before the body.
        let big = format!(r#"{{"history": [{}1]}}"#, "1,".repeat(100));
        let (status, h, text) = post_with(addr, &big, &[]).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
        let e = error_of(&h, &text);
        assert_eq!(e.code, "body_too_large");
        assert!(e.message.contains("max_body_bytes"), "{text}");
        let big = RecommendRequest {
            history: vec![i64::MAX; 30], // 270 bytes
            ..Default::default()
        };
        let e = c.recommend(big).await.unwrap_err();
        assert_eq!(e.code(), Code::OutOfRange, "{e:?}");
        // tonic's, before our handler: no code (documented), never counted
        assert_eq!(grpc_code(&e), "", "{e:?}");
        // The connection still serves; JSON on the same port too.
        let q = RecommendRequest {
            history: vec![1000, 1007],
            ..Default::default()
        };
        assert!(!ask(&mut c, q).await.0.is_empty());
        assert!(
            !ask_json(addr, r#"{"history": [1000, 1007]}"#)
                .await
                .0
                .is_empty()
        );
        let m = get_text(addr, "/metrics").await;
        let want = BTreeMap::from([("body_too_large", 1)]); // JSON's only
        assert_eq!(errors_by_code(&m), want, "{m}");
    });
}

/// A `POST /v1/recommend` answer with the response headers.
async fn post_with(
    addr: SocketAddr,
    body: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, String) {
    post_to_with(addr, "/v1/recommend", body, headers).await
}

/// A JSON answer from `path`, with the response headers.
async fn post_to_with(
    addr: SocketAddr,
    path: &str,
    body: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, String) {
    let mut c = connect(addr).await.unwrap();
    let body = Some(Bytes::from(body.to_string()));
    let (status, h, b) = send_with(&mut c, path, body, headers).await.unwrap();
    (status, h, String::from_utf8(b.to_vec()).unwrap())
}

#[test]
fn no_history_cap_by_default() {
    // The shipped limits: max_history_ids 0 = the whole history, as Python;
    // 1500 ids (past the warm-up's 1000), nothing cut.
    let mut cfg = config(1);
    cfg.limits.max_history_ids = Config::default().limits.max_history_ids;
    let addr = start(cfg, false);
    let ids: Vec<i64> = (0..1500).map(|i| 1000 + 7 * (i % (N as i64 + 3))).collect();
    let body = serde_json::json!({ "history": ids, "k": 7 }).to_string();
    block_on(async {
        let (status, text) = post(addr, &body).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let got: Reply = serde_json::from_str(&text).unwrap();
        assert_eq!((got.history.given, got.history.truncated), (1500, 0));
        let req = Request {
            history: &ids,
            k: 7,
            ..Default::default()
        };
        assert_eq!(got.answer(), python(&model(), &req));
    });
}

#[test]
fn context_and_history_counts() {
    // max_history_ids 20, the default keep_first: 25 ids sent, the last 5 cut
    // (an unknown id among them not counted); among the 20 used, 1420
    // (twice) and 5 are unknown.
    let addr = start(config(1), false);
    let mut ids: Vec<i64> = vec![1420, 5, 1420];
    ids.extend((0..17).map(|i| 1000 + 7 * i));
    ids.extend([1427, 1000, 1007, 1014, 1021]);
    assert_eq!(ids.len(), 25);
    let body = serde_json::json!({ "history": ids, "k": 7, "sorted": false }).to_string();
    block_on(async {
        let (status, h, text) = post_with(addr, &body, &[("x-request-id", "abc-1")]).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let got: Reply = serde_json::from_str(&text).unwrap();
        let history = History {
            given: 25,
            truncated: 5,
            unknown: 3,
        };
        assert_eq!(got.model.name, "knn-test");
        assert_eq!(got.request_id, "abc-1");
        assert_eq!((got.k, got.sorted, &got.views[..]), (7, false, &[][..]));
        assert_eq!(got.history, history);
        // keep_last, the same history reversed (oldest first): the same ids
        // kept and cut, so the same counts and items (all of them: k 50;
        // the sum order differs, so not the score bits).
        let mut last = config(1);
        last.limits.history_policy = HistoryPolicy::KeepLast;
        let last = start(last, false);
        let items = |text: &str| {
            let r: Reply = serde_json::from_str(text).unwrap();
            let mut ids = r.ids.clone();
            ids.sort();
            (r.history, ids)
        };
        let first_k50 = serde_json::json!({ "history": &ids, "k": 50 }).to_string();
        let rev: Vec<i64> = ids.iter().rev().copied().collect();
        let last_k50 = serde_json::json!({ "history": rev, "k": 50 }).to_string();
        let (_, _, a) = post_with(addr, &first_k50, &[]).await;
        let (status, _, b) = post_with(last, &last_k50, &[]).await;
        assert_eq!(status, StatusCode::OK, "{b}");
        let (a, b) = (items(&a), items(&b));
        assert_eq!(a.0, history);
        // Fewer than k items score > 0: no tie at the cut-off to swap.
        assert!(!a.1.is_empty() && a.1.len() < 50, "{a:?}");
        assert_eq!(a, b);
        let timing = h["server-timing"].to_str().unwrap();
        assert!(timing.starts_with("compute;dur="), "{timing}");
        timing["compute;dur=".len()..].parse::<f64>().unwrap();
        // gRPC: the same context, the id from the metadata.
        let mut c = grpc(addr).await;
        let mut q = tonic::Request::new(proto_from_json(body.as_bytes()).unwrap());
        q.metadata_mut()
            .insert("x-request-id", "abc-2".parse().unwrap());
        let r = c.recommend(q).await.unwrap();
        assert_eq!(r.metadata().get("x-request-id").unwrap(), "abc-2");
        let r = r.into_inner();
        assert_eq!(r.model.unwrap().name, "knn-test");
        assert_eq!(
            (r.request_id.as_str(), r.k, r.sorted, r.views.len()),
            ("abc-2", 7, false, 0)
        );
        let h = r.history.unwrap();
        assert_eq!((h.given, h.truncated, h.unknown), (25, 5, 3));
        // Exactly max_history_ids: nothing cut.
        let at_max = serde_json::json!({ "history": &ids[..20] }).to_string();
        let (_, _, text) = post_with(addr, &at_max, &[]).await;
        let got: Reply = serde_json::from_str(&text).unwrap();
        assert_eq!(
            (
                got.history.given,
                got.history.truncated,
                got.history.unknown
            ),
            (20, 0, 3)
        );
    });
}

#[test]
fn request_id_kept_if_printable_else_generated() {
    let addr = start(config(2), false);
    let body = r#"{"history": [1000, 1007]}"#;
    let long = "a".repeat(129);
    block_on(async {
        let ask = |id: Option<&'static str>| async move {
            let h: Vec<(&str, &str)> = id.map(|v| ("x-request-id", v)).into_iter().collect();
            let (status, h, text) = post_with(addr, body, &h).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let got: Reply = serde_json::from_str(&text).unwrap();
            assert_eq!(h["x-request-id"], got.request_id[..]);
            got.request_id
        };
        let max = "b".repeat(128).leak();
        assert_eq!(ask(Some("req-42/x")).await, "req-42/x");
        assert_eq!(ask(Some(max)).await, *max);
        // Generated: <16 hex>-<thread>-<counter>, one process part, all distinct.
        let mut seen = vec![];
        for id in [
            None,
            Some("has space"),
            Some(long.clone().leak()),
            Some(""),
            Some("tab\tx"),
        ] {
            seen.push(ask(id).await);
        }
        for id in &seen {
            let p: Vec<&str> = id.split('-').collect();
            assert_eq!(p.len(), 3, "{id}");
            assert!(
                p[0].len() == 16 && p[0].bytes().all(|b| b.is_ascii_hexdigit()),
                "{id}"
            );
            assert!(p[0] == seen[0].split('-').next().unwrap(), "{id}");
            p[1].parse::<usize>().unwrap();
            p[2].parse::<u64>().unwrap();
        }
        let mut distinct = seen.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), seen.len(), "{seen:?}");
        // Errors carry it too: JSON header, gRPC status metadata.
        let (status, h, text) = post_with(
            addr,
            r#"{"history": [], "k": 51}"#,
            &[("x-request-id", "e1")],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error_of(&h, &text).request_id, "e1");
        let mut c = grpc(addr).await;
        let mut q = tonic::Request::new(RecommendRequest {
            k: Some(51),
            ..Default::default()
        });
        q.metadata_mut()
            .insert("x-request-id", "e2".parse().unwrap());
        let e = c.recommend(q).await.unwrap_err();
        assert_eq!(e.metadata().get("x-request-id").unwrap(), "e2");
    });
}

#[test]
fn same_request_same_bytes() {
    // Ties go to the lower internal id, fixed per model: the same request
    // (and request id) gets the same bytes, on either thread, sorted or not.
    let addr = start(config(2), false);
    block_on(async {
        for sorted in [true, false] {
            let body = serde_json::json!({
                "history": [1000, 1007, 1014, 1070, 1077, 1300], "k": 40, "sorted": sorted,
            })
            .to_string();
            let h = [("x-request-id", "same")];
            let mut answers = vec![];
            for _ in 0..6 {
                // a new connection each: the acceptor deals them round-robin
                let (status, _, text) = post_with(addr, &body, &h).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                answers.push(text);
            }
            assert!(answers.iter().all(|a| *a == answers[0]), "{answers:?}");
            let mut grpc_answers = vec![];
            for _ in 0..4 {
                // a channel (connection) each: both threads
                let mut c = grpc(addr).await;
                let mut q = tonic::Request::new(proto_from_json(body.as_bytes()).unwrap());
                q.metadata_mut()
                    .insert("x-request-id", "same".parse().unwrap());
                grpc_answers.push(c.recommend(q).await.unwrap().into_inner());
            }
            assert!(grpc_answers.iter().all(|a| *a == grpc_answers[0]));
        }
    });
}

/// A views folder (`views.path`) in the temp dir, removed on drop: one
/// `NAME.view` file per view, as the writer (B4) will leave them.
struct ViewsDir(std::path::PathBuf);

impl Drop for ViewsDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl ViewsDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let d = std::env::temp_dir().join(format!("similaripy-http-views-{pid}-{n}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        ViewsDir(d)
    }

    fn path(&self, file: &str) -> std::path::PathBuf {
        self.0.join(file)
    }

    /// Any bytes as `file`, written in place.
    fn write(&self, file: &str, bytes: impl AsRef<[u8]>) {
        std::fs::write(self.path(file), bytes).unwrap();
    }

    /// View `name` = `ids`, a new state (version + 1, a later `modified`),
    /// as the writer does it: a temp file renamed over the old one.
    fn put(&self, name: &str, kind: ViewKind, ids: &[i64]) -> ViewFile {
        use std::sync::atomic::{AtomicU64, Ordering};
        static VERSION: AtomicU64 = AtomicU64::new(1);
        let version = VERSION.fetch_add(1, Ordering::Relaxed);
        let f = ViewFile {
            kind,
            version,
            modified: Modified::from_micros(1_764_000_000_000_000 + version).unwrap(),
            ids: ids.to_vec(),
        };
        let tmp = format!(".{name}.view.tmp");
        self.write(&tmp, f.encode());
        std::fs::rename(self.path(&tmp), self.path(&format!("{name}.view"))).unwrap();
        f
    }

    fn read(&self, name: &str) -> ViewFile {
        ViewFile::decode(&std::fs::read(self.path(&format!("{name}.view"))).unwrap()).unwrap()
    }

    fn remove(&self, name: &str) {
        std::fs::remove_file(self.path(&format!("{name}.view"))).unwrap();
    }
}

fn even_items() -> Vec<i64> {
    (0..N as i64).step_by(2).map(|i| 1000 + 7 * i).collect()
}

fn odd_items() -> Vec<i64> {
    (1..N as i64).step_by(2).map(|i| 1000 + 7 * i).collect()
}

/// Views over `model()` in a folder: `even` = include the even items (+ two
/// ids the model doesn't have, a duplicate), `head` = exclude the first 10.
fn views_config(threads: usize) -> (Config, ViewsDir) {
    let d = ViewsDir::new();
    let mut even = even_items();
    even.extend([5, 6, 1000]);
    d.put("even", ViewKind::Include, &even);
    d.put(
        "head",
        ViewKind::Exclude,
        &(0..10).map(|i| 1000 + 7 * i).collect::<Vec<_>>(),
    );
    let mut c = config(threads);
    c.views.path = d.0.clone();
    (c, d)
}

/// The core view `name` stands for: its file in `d` ("" = the whole model).
fn core_view(m: &Model, name: &str, d: &ViewsDir) -> Model {
    if name.is_empty() {
        return m.clone();
    }
    let f = d.read(name);
    match f.kind {
        ViewKind::Include => m.view(Some(&f.ids), None),
        ViewKind::Exclude => m.view(None, Some(&f.ids)),
    }
}

/// Requests' `views` in the tests: none, one, both.
const VIEW_SETS: [&[&str]; 4] = [&[], &["even"], &["head"], &["even", "head"]];

/// What a request naming `names` answers from: the first view's core model
/// (or the whole model), the others as `Request::views`.
fn core_views(m: &Model, names: &[&str], d: &ViewsDir) -> (Model, Vec<Model>) {
    let first = core_view(m, names.first().copied().unwrap_or(""), d);
    let rest = names.iter().skip(1).map(|n| core_view(m, n, d)).collect();
    (first, rest)
}

/// `views`: the masks are every named view ANDed (with include_ids /
/// exclude_ids too: the core's answer, bit for bit); names echoed in both
/// formats; each served name counted; > MAX_VIEWS = too_many_views, an
/// unknown name = unknown_view (neither counted as served).
#[test]
fn views_are_anded() {
    let (cfg, files) = views_config(2);
    let addr = start(cfg, false);
    let reference = model();
    let mut rng = Rng(11);
    let names = ["even", "head"];
    let (mut want_served, mut json_ok) = ([0.0; 2], 0);
    block_on(async {
        let mut c = grpc(addr).await;
        for case in 0..200 {
            let len = 1 + rng.below(20);
            let ids: Vec<i64> = (0..len).map(|_| 1000 + rng.below(N) as i64 * 7).collect();
            let views: Vec<String> = (0..case % 5)
                .map(|_| names[rng.below(2)].to_string())
                .collect();
            let include: Option<Vec<i64>> =
                (case % 3 == 1).then(|| (0..30).map(|_| 1000 + rng.below(N) as i64 * 7).collect());
            let exclude: Option<Vec<i64>> =
                (case % 7 == 2).then(|| (0..8).map(|_| 1000 + rng.below(N) as i64 * 7).collect());
            let k = 1 + rng.below(50);
            let body = serde_json::json!({
                "history": ids, "k": k, "include_ids": include, "exclude_ids": exclude, "views": views,
            })
            .to_string();
            let extra: Vec<Model> = views
                .iter()
                .map(|n| core_view(&reference, n, &files))
                .collect();
            let extra: Vec<&Model> = extra.iter().collect();
            let want = python(
                &reference,
                &Request {
                    history: &ids,
                    k,
                    include_ids: include.as_deref(),
                    exclude_ids: exclude.as_deref(),
                    views: &extra,
                    ..Default::default()
                },
            );
            let (status, text) = post(addr, &body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let got: Reply = serde_json::from_str(&text).unwrap();
            assert_eq!(got.answer(), want, "JSON case {case}: {body}");
            assert_eq!(got.views, views, "{body}");
            let q = proto_from_json(body.as_bytes()).unwrap();
            let r = c.recommend(q).await.unwrap().into_inner();
            let got_bits = r.scores.iter().map(|s| s.to_bits()).collect();
            assert_eq!((r.ids, got_bits), want, "gRPC case {case}: {body}");
            assert_eq!(r.views, views);
            // score: the same masks (0 where any excludes)
            let items: Vec<i64> = (0..5).map(|_| 1000 + rng.below(N) as i64 * 7).collect();
            let sbody = serde_json::json!({ "history": ids, "ids": items, "views": views });
            let (status, _, text) = post_score(addr, &sbody.to_string()).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let got: ScoreReply = serde_json::from_str(&text).unwrap();
            let swant = python_score(
                &reference,
                &similaripy_core::serving::ScoreRequest {
                    history: &ids,
                    ids: &items,
                    views: &extra,
                    ..Default::default()
                },
            );
            assert_eq!(bits(&got.scores), swant, "score case {case}");
            assert_eq!(got.views, views);
            // served: each listed name, per request (3 here)
            for n in views.iter().map(String::as_str) {
                want_served[names.iter().position(|x| *x == n).unwrap()] += 3.0;
            }
            json_ok += 1;
        }
        assert_eq!(json_ok, 200);
        // Too many names; an unknown one: 400 / INVALID_ARGUMENT, not served.
        let nine = vec!["even"; 9];
        for (views, code) in [
            (nine, "too_many_views"),
            (vec!["even", "nope"], "unknown_view"),
        ] {
            let body = serde_json::json!({ "history": [1000], "views": views }).to_string();
            let (status, h, text) = post_with(addr, &body, &[]).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
            assert_eq!(error_of(&h, &text).code, code, "{text}");
            let q = proto_from_json(body.as_bytes()).unwrap();
            let e = c.recommend(q).await.unwrap_err();
            assert_eq!((e.code(), grpc_code(&e)), (Code::InvalidArgument, code));
            let (status, h, text) = post_score(
                addr,
                &serde_json::json!({ "history": [1000], "ids": [1000], "views": views })
                    .to_string(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
            assert_eq!(error_of(&h, &text).code, code, "{text}");
        }
        let m = get_text(addr, "/metrics").await;
        for (n, want) in names.iter().zip(want_served) {
            let key = format!("similaripy_server_view_queries_total{{view=\"{n}\"}}");
            assert_eq!(metric(&m, &key), Some(want), "{n}: {m}");
        }
        let want = BTreeMap::from([("too_many_views", 3), ("unknown_view", 3)]);
        assert_eq!(errors_by_code(&m), want, "{m}");
    });
}

/// `GET /v1/views`: `{"views": [records]}`, by name (the contract's shape).
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct ViewList {
    views: Vec<ViewRecord>,
}

#[derive(Deserialize, Debug, Clone, PartialEq)]
#[serde(deny_unknown_fields)]
struct ViewRecord {
    name: String,
    kind: Option<String>,
    version: Option<u64>,
    modified: Option<String>,
    known: Option<usize>,
    allowed: Option<usize>,
    error: Option<String>,
}

/// The listing by name (checked sorted).
async fn views_listing(addr: SocketAddr) -> std::collections::BTreeMap<String, ViewRecord> {
    let v: ViewList = serde_json::from_str(&get_text(addr, "/v1/views").await).unwrap();
    let names: Vec<&String> = v.views.iter().map(|r| &r.name).collect();
    assert!(names.is_sorted(), "{names:?}");
    v.views.into_iter().map(|r| (r.name.clone(), r)).collect()
}

/// The record of view `name` loaded from `f`, with these counts.
fn record(name: &str, f: &ViewFile, known: usize, allowed: usize) -> ViewRecord {
    ViewRecord {
        name: name.into(),
        kind: Some(f.kind.as_str().into()),
        version: Some(f.version),
        modified: Some(f.modified.to_string()),
        known: Some(known),
        allowed: Some(allowed),
        error: None,
    }
}

#[test]
fn no_view_is_the_whole_model_unknown_name_and_views_listing() {
    let (cfg, files) = views_config(1);
    let addr = start(cfg, false);
    let reference = model();
    let ids = [1000i64, 1014, 1021];
    let req = |m: &Model| {
        python(
            m,
            &Request {
                history: &ids,
                ..Default::default()
            },
        )
    };
    block_on(async {
        // Absent, null and [] = the whole model (no default view); `view`
        // is gone (1.0: an unknown field).
        for body in [
            r#"{"history": [1000, 1014, 1021]}"#,
            r#"{"history": [1000, 1014, 1021], "views": null}"#,
            r#"{"history": [1000, 1014, 1021], "views": []}"#,
        ] {
            let (_, text) = post(addr, body).await;
            let got: Reply = serde_json::from_str(&text).unwrap();
            assert_eq!(
                (got.answer(), got.views.len()),
                (req(&reference), 0),
                "{body}"
            );
        }
        let (_, text) = post(
            addr,
            r#"{"history": [1000, 1014, 1021], "views": ["even"]}"#,
        )
        .await;
        let got: Reply = serde_json::from_str(&text).unwrap();
        assert_eq!(got.views, ["even"]);
        assert_eq!(got.answer(), req(&core_view(&reference, "even", &files)));
        let mut c = grpc(addr).await;
        let q = RecommendRequest {
            history: ids.to_vec(),
            ..Default::default()
        };
        let r = c.recommend(q.clone()).await.unwrap().into_inner();
        let bits = r.scores.iter().map(|s| s.to_bits()).collect();
        assert_eq!((r.views.len(), (r.ids, bits)), (0, req(&reference)));
        let even = RecommendRequest {
            views: vec!["even".into()],
            ..q.clone()
        };
        let r = c.recommend(even).await.unwrap().into_inner();
        assert_eq!(r.views, ["even"]);
        // Unknown: 400 / INVALID_ARGUMENT, counted as a bad request; a
        // history past max_history_ids is rejected before the cut (not counted
        // as truncated).
        let long: Vec<i64> = (0..30).map(|i| 1000 + 7 * i).collect();
        let body = serde_json::json!({"history": long, "views": ["nope"]}).to_string();
        let (status, h, text) = post_with(addr, &body, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let e = error_of(&h, &text);
        assert_eq!(e.code, "unknown_view", "{text}");
        assert!(e.message.contains("unknown view \"nope\""), "{text}");
        let e = c
            .recommend(RecommendRequest {
                views: vec!["nope".into()],
                ..q
            })
            .await
            .unwrap_err();
        assert_eq!(e.code(), Code::InvalidArgument);
        assert_eq!(grpc_code(&e), "unknown_view", "{e:?}");
        let m = get_text(addr, "/metrics").await;
        let want = BTreeMap::from([("unknown_view", 2)]);
        assert_eq!(errors_by_code(&m), want, "{m}");
        assert_eq!(metric(&m, "similaripy_server_truncated_total"), Some(0.0));
        // even: 1 JSON + 1 gRPC; no views and unknown names aren't counted.
        let even = "similaripy_server_view_queries_total{view=\"even\"}";
        assert_eq!(metric(&m, even), Some(2.0), "{m}");
        let head = "similaripy_server_view_queries_total{view=\"head\"}";
        assert_eq!(metric(&m, head), Some(0.0));
        // A served view's state as gauges.
        let gauge =
            |g: &str, v: &str| metric(&m, &format!("similaripy_server_{g}{{view=\"{v}\"}}"));
        let f = files.read("even");
        assert_eq!(gauge("view_allowed", "even"), Some((N / 2) as f64), "{m}");
        assert_eq!(gauge("view_version", "even"), Some(f.version as f64));
        assert_eq!(
            gauge("view_modified_microseconds", "even"),
            Some(f.modified.micros() as f64)
        );
        assert_eq!(gauge("view_allowed", "head"), Some((N - 10) as f64));
        // The listing: the records (even: two ids the model doesn't have,
        // one duplicate).
        let v = views_listing(addr).await;
        assert_eq!(v.keys().collect::<Vec<_>>(), ["even", "head"]);
        assert_eq!(v["even"], record("even", &files.read("even"), N / 2, N / 2));
        assert_eq!(v["head"], record("head", &files.read("head"), 10, N - 10));
    });
}

#[test]
fn swap_serves_new_views_from_the_next_request() {
    let (mut cfg, files) = views_config(2);
    // No checks on a timer: this tests `swap` alone.
    cfg.views.reload_interval = 0.0;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let addr = start_app(&app);
    let head = r#"{"history": [1000, 1014, 1021], "k": 50, "views": ["head"]}"#;
    let q = Request {
        history: &[1000, 1014, 1021],
        k: 50,
        ..Default::default()
    };
    block_on(async {
        let before = ask_json(addr, EVEN).await;
        assert!(all_of(&before.0, 0));
        // The file now holds the odd items: served only after the swap
        // (which reads every file again).
        files.put("even", ViewKind::Include, &odd_items());
        assert_eq!(ask_json(addr, EVEN).await, before);
        let even = "similaripy_server_view_queries_total{view=\"even\"}";
        assert_eq!(metric(&get_text(addr, "/metrics").await, even), Some(2.0));
        // Another model: every view rebuilt over it, `head` (unchanged
        // file) too: a mask is per model, never shared across a swap.
        let other = model_times(3.0);
        app.swap(model_times(3.0)).await.unwrap();
        let want = python(&core_view(&other, "head", &files), &q);
        assert_eq!(ask_json(addr, head).await, want);
        // Counters survive the swap.
        assert_eq!(metric(&get_text(addr, "/metrics").await, even), Some(2.0));
        // Both threads (round-robin per connection) take the new state.
        for _ in 0..4 {
            let after = ask_json(addr, EVEN).await;
            assert!(all_of(&after.0, 1), "{after:?}");
        }
        // A broken file: no mask over the new model to keep, so the view is
        // listed unloaded and a request naming it is a 400; the others serve.
        files.write("even.view", "x\n");
        app.swap(model()).await.unwrap();
        let (status, h, text) = post_with(addr, EVEN, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        let e = error_of(&h, &text);
        assert_eq!(e.code, "unknown_view", "{text}");
        assert!(
            e.message.contains("not loaded") && e.message.contains("line 1"),
            "{text}"
        );
        let v = views_listing(addr).await;
        assert_eq!((v["even"].allowed, v["even"].kind.as_deref()), (None, None));
        assert_eq!(
            ask_json(addr, head).await,
            python(&core_view(&model(), "head", &files), &q)
        );
    });
}

// ---- view reload ----

/// `app` served on a free loopback port (threads live until the test ends).
fn start_app(app: &Arc<App>) -> SocketAddr {
    start_with(app, None)
}

/// `app` served, `writes` its write address.
fn start_with(app: &Arc<App>, writes: Option<TcpListener>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (r, app) = (router(app.clone()), app.clone());
    std::thread::spawn(move || serve(listener, writes, app, r, std::future::pending()));
    addr
}

const EVEN: &str = r#"{"history": [1000, 1014, 1021], "k": 50, "views": ["even"]}"#;

/// `app` served (`start_app`) with its write address on another free port:
/// (request address, write address).
fn start_writer(app: &Arc<App>) -> (SocketAddr, SocketAddr) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let w = l.local_addr().unwrap();
    (start_with(app, Some(l)), w)
}

/// Whether a 0o500 folder refuses this process a write (not as root, e.g.
/// in a container): the read-only store checks run only then.
#[cfg(unix)]
fn read_only_holds(dir: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    let mode = |m| std::fs::set_permissions(dir, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o500);
    let probe = dir.join(".probe");
    let refused = std::fs::write(&probe, "x").is_err();
    let _ = std::fs::remove_file(&probe);
    mode(0o700);
    if !refused {
        eprintln!("skipped: a read-only folder takes writes here (root?)");
    }
    refused
}

/// One call on a new connection: (status, headers, JSON body or null).
async fn call_json(
    at: SocketAddr,
    method: Method,
    path: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
    let mut c = connect(at).await.unwrap();
    let body = body.map(|b| Bytes::from(b.to_string()));
    let (s, h, b) = call(&mut c, method, path, body, headers).await.unwrap();
    let v = serde_json::from_slice(&b).unwrap_or(serde_json::Value::Null);
    (s, h, v)
}

/// The ids of a recommend answer for `views` (on the request address).
async fn served_ids(addr: SocketAddr, views: &str) -> (StatusCode, serde_json::Value) {
    let body = format!(r#"{{"history": [1000, 1014, 1021], "k": 50, "views": [{views}]}}"#);
    let (s, _, text) = post_with(addr, &body, &[]).await;
    (s, serde_json::from_str(&text).unwrap())
}

#[test]
fn view_writes_put_and_delete() {
    let (mut cfg, d) = views_config(1);
    d.write("broken.view", "x\n");
    cfg.views.write_addr = "127.0.0.1:0".into();
    cfg.views.max_views = 4;
    cfg.limits.max_view_body_bytes = 4096;
    cfg.timeouts.view_write = 0.5;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let (addr, w) = start_writer(&app);
    let put = |name: &str, body: String| {
        let path = format!("/v1/views/{name}");
        async move { call_json(w, Method::PUT, &path, Some(&body), &[]).await }
    };
    let ids_json = |ids: &[i64]| serde_json::to_string(ids).unwrap();
    block_on(async {
        // A new view: in the store, served here at once (the writer reads
        // its own writes); the call's counts as passed (a duplicate, an
        // unknown id).
        let mut odd = odd_items();
        odd.extend([odd[0], 5]);
        let body = format!(r#"{{"ids": {}, "kind": "include"}}"#, ids_json(&odd));
        let (s, _, b) = put("odd", body).await;
        assert_eq!(s, StatusCode::OK, "{b}");
        let f = d.read("odd");
        assert_eq!((f.kind, f.version), (ViewKind::Include, 1));
        let mut set = odd.clone();
        set.sort_unstable();
        set.dedup();
        assert_eq!(f.ids, set);
        let n = odd_items().len();
        let want = serde_json::json!({
            "name": "odd", "kind": "include", "version": 1, "modified": f.modified.to_string(),
            "known": n, "allowed": n, "given": n + 2, "unknown": 1,
        });
        assert_eq!(b, want);
        let (s, a) = served_ids(addr, r#""odd""#).await;
        assert_eq!(s, StatusCode::OK);
        let ids: Vec<i64> = serde_json::from_value(a["ids"].clone()).unwrap();
        assert!(all_of(&ids, 1), "{ids:?}");
        // The same kind and set (another order): no write, version kept.
        let mut shuffled = set.clone();
        shuffled.reverse();
        let body = format!(r#"{{"ids": {}, "kind": "include"}}"#, ids_json(&shuffled));
        let (s, _, b) = put("odd", body).await;
        assert_eq!(
            (s, &b["version"], &b["modified"]),
            (StatusCode::OK, &1.into(), &want["modified"])
        );
        assert_eq!(d.read("odd"), f);
        // A change: version 2, a later `modified`.
        let body = format!(r#"{{"ids": {}, "kind": "exclude"}}"#, ids_json(&set));
        let (s, _, b) = put("odd", body).await;
        assert_eq!(
            (s, &b["version"], &b["kind"]),
            (StatusCode::OK, &2.into(), &"exclude".into())
        );
        let g = d.read("odd");
        assert!(g.modified > f.modified);
        let (_, a) = served_ids(addr, r#""odd""#).await;
        let ids: Vec<i64> = serde_json::from_value(a["ids"].clone()).unwrap();
        assert!(all_of(&ids, 0), "{ids:?}");
        // The next check reads nothing again: held as written.
        assert!(!app.reload_views().await, "held as written");
        // A bad file: repaired (version 1, nothing held), its error cleared.
        let (s, _, b) = put("broken", r#"{"ids": [1000], "kind": "exclude"}"#.into()).await;
        assert_eq!((s, &b["version"]), (StatusCode::OK, &1.into()), "{b}");
        let listed = views_listing(addr).await;
        assert_eq!(listed["broken"].error, None);
        // Client errors: nothing written.
        for (body, code) in [
            (r#"{"ids": [1], "kind": "both"}"#, "bad_view_kind"),
            (r#"{"ids": [1]}"#, "bad_json"),
            (r#"{"ids": [1], "kind": "include", "x": 1}"#, "bad_json"),
            ("[", "bad_json"),
        ] {
            let (s, _, b) = put("odd", body.into()).await;
            assert_eq!(
                (s, &b["error"]["code"]),
                (StatusCode::BAD_REQUEST, &code.into()),
                "{body}"
            );
        }
        let (s, _, b) = put("Odd", "{}".into()).await;
        assert_eq!(b["error"]["code"], "bad_view_name", "{s}");
        assert_eq!(d.read("odd"), g);
        // even, head, broken, odd: a fifth name is past max_views = 4.
        let (s, _, b) = put("fifth", r#"{"ids": [], "kind": "exclude"}"#.into()).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::CONFLICT, &"views_over_max".into())
        );
        assert!(!d.path("fifth.view").exists());
        // Over limits.max_view_body_bytes: 413, the connection closed.
        let big = format!(
            r#"{{"ids": {}, "kind": "include"}}"#,
            ids_json(&vec![1000; 2000])
        );
        let (s, h, b) = put("odd", big).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::PAYLOAD_TOO_LARGE, &"body_too_large".into())
        );
        assert_eq!(h["connection"], "close");
        assert!(
            b["error"]["message"]
                .as_str()
                .unwrap()
                .contains("limits.max_view_body_bytes")
        );
        // One write at a time: a write whose body is late holds the slot; the
        // next is refused before its body (409, connection closed); the late
        // one ends at timeouts.view_write (408), then writes go through again.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut slow = tokio::net::TcpStream::connect(w).await.unwrap();
        slow.write_all(b"PUT /v1/views/odd HTTP/1.1\r\nhost: x\r\ncontent-length: 40\r\n\r\n{")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let (s, h, b) = put("odd", r#"{"ids": [], "kind": "include"}"#.into()).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::CONFLICT, &"write_busy".into())
        );
        assert_eq!(h["connection"], "close");
        let mut late = vec![0; 4096];
        let n = slow.read(&mut late).await.unwrap();
        let late = String::from_utf8_lossy(&late[..n]);
        assert!(
            late.starts_with("HTTP/1.1 408") && late.contains("timeouts.view_write"),
            "{late}"
        );
        let (s, _, b) = put("odd", r#"{"ids": [], "kind": "include"}"#.into()).await;
        assert_eq!((s, &b["version"]), (StatusCode::OK, &3.into()), "{b}");
        // The store fails (a read-only folder): 503, nothing changed.
        #[cfg(unix)]
        if read_only_holds(&d.0) {
            use std::os::unix::fs::PermissionsExt;
            let mode = |m| std::fs::set_permissions(&d.0, std::fs::Permissions::from_mode(m));
            mode(0o500).unwrap();
            let (s, _, b) = put("odd", r#"{"ids": [1000], "kind": "include"}"#.into()).await;
            let (s2, _, b2) = call_json(w, Method::DELETE, "/v1/views/odd", None, &[]).await;
            mode(0o700).unwrap();
            assert_eq!(
                (s, &b["error"]["code"]),
                (StatusCode::SERVICE_UNAVAILABLE, &"store_error".into()),
                "{b}"
            );
            assert_eq!(
                (s2, &b2["error"]["code"]),
                (StatusCode::SERVICE_UNAVAILABLE, &"store_error".into()),
                "{b2}"
            );
            assert_eq!(d.read("odd").version, 3);
            assert_eq!(views_listing(addr).await["odd"].version, Some(3));
        }
        // DELETE: gone from the store and from here at once; again: 404.
        let (s, h, _) = call_json(w, Method::DELETE, "/v1/views/odd", None, &[]).await;
        assert_eq!(s, StatusCode::NO_CONTENT);
        assert!(h.contains_key("x-request-id"));
        assert!(!d.path("odd.view").exists());
        let (s, a) = served_ids(addr, r#""odd""#).await;
        assert_eq!(
            (s, &a["error"]["code"]),
            (StatusCode::BAD_REQUEST, &"unknown_view".into())
        );
        let (s, _, b) = call_json(w, Method::DELETE, "/v1/views/odd", None, &[]).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::NOT_FOUND, &"unknown_view".into())
        );
        // A file not listed here yet (no check since): deleted all the same.
        d.put("late", ViewKind::Include, &[1000]);
        let (s, _, _) = call_json(w, Method::DELETE, "/v1/views/late", None, &[]).await;
        assert_eq!(s, StatusCode::NO_CONTENT);
        assert!(!d.path("late.view").exists());
        // A view listed with an error only (never loaded) can be deleted.
        d.write("bad.view", "x\n");
        assert!(app.reload_views().await || views_listing(addr).await.contains_key("bad"));
        let (s, _, _) = call_json(w, Method::DELETE, "/v1/views/bad", None, &[]).await;
        assert_eq!(s, StatusCode::NO_CONTENT);
        assert!(!views_listing(addr).await.contains_key("bad"));
        // A check after the writes reads nothing again (held as written).
        assert!(!app.reload_views().await);
    });
}

#[test]
fn view_writes_past_max_and_other_methods() {
    // max_views 2: "even" and "head" served; "aaa" added to the folder past
    // it (by hand: outside the contract) is listed with an error.
    let (mut cfg, d) = views_config(1);
    cfg.views.write_addr = "127.0.0.1:0".into();
    cfg.views.max_views = 2;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let (_, w) = start_writer(&app);
    block_on(async {
        d.put("aaa", ViewKind::Exclude, &[1000]);
        app.reload_views().await;
        let ex = Some(r#"{"ids": [1000], "kind": "exclude"}"#);
        let (s, _, b) = call_json(w, Method::PUT, "/v1/views/aaa", ex, &[]).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::CONFLICT, &"views_over_max".into())
        );
        // The message says the next check serves it if a slot frees up.
        let msg = b["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains("at the last check") && msg.contains("reload_interval"),
            "{msg}"
        );
        let add = Some(r#"{"add": [1000]}"#);
        let (s, _, b) = call_json(w, Method::PATCH, "/v1/views/aaa", add, &[]).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::CONFLICT, &"views_over_max".into())
        );
        // Not served here either.
        let (s, _, b) = call_json(w, Method::GET, "/v1/views/aaa", None, &[]).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::NOT_FOUND, &"unknown_view".into())
        );
        // A method the route doesn't take: JSON 404 `not_found`, as any route.
        for (method, path) in [
            (Method::POST, "/v1/views/even"),
            (Method::DELETE, "/v1/views"),
        ] {
            let (s, h, b) = call_json(w, method.clone(), path, Some("{}"), &[]).await;
            assert_eq!(
                (s, &b["error"]["code"]),
                (StatusCode::NOT_FOUND, &"not_found".into()),
                "{method} {path}"
            );
            let msg = b["error"]["message"].as_str().unwrap();
            assert!(msg.contains("not a method of the write address"), "{msg}");
            assert!(h.contains_key("x-request-id"));
        }
    });
}

#[test]
fn view_writes_patch() {
    let (mut cfg, d) = views_config(1);
    d.write("broken.view", "x\n");
    cfg.views.write_addr = "127.0.0.1:0".into();
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let (_, w) = start_writer(&app);
    let patch = |name: &str, body: &str| {
        let (path, body) = (format!("/v1/views/{name}"), body.to_string());
        async move { call_json(w, Method::PATCH, &path, Some(&body), &[]).await }
    };
    let get_ids = || async {
        let (_, _, b) = call_json(w, Method::GET, "/v1/views/even", None, &[]).await;
        serde_json::from_value::<Vec<i64>>(b["ids"].clone()).unwrap()
    };
    block_on(async {
        let f = d.read("even");
        let odd = odd_items();
        // Add three ids (one twice): the file has them and keeps the ids the
        // model doesn't know (5, 6); the counts are the call's.
        let body = format!(r#"{{"add": [{0}, {1}, {2}, {0}]}}"#, odd[0], odd[1], odd[2]);
        let (s, _, b) = patch("even", &body).await;
        assert_eq!(s, StatusCode::OK, "{b}");
        assert_eq!(
            (&b["version"], &b["given"], &b["unknown"]),
            (&(f.version + 1).into(), &4.into(), &0.into())
        );
        let g = d.read("even");
        assert!(g.ids.contains(&5) && g.ids.contains(&6) && g.ids.contains(&odd[2]));
        assert_eq!(g.kind, ViewKind::Include);
        assert!(get_ids().await.contains(&odd[1]));
        // No change (ids already in, ids already out, nothing, nulls): no
        // write, version kept.
        let none = format!(r#"{{"add": [{}], "remove": [{}]}}"#, odd[0], odd[5]);
        for body in [none.as_str(), "{}", r#"{"add": null, "remove": []}"#] {
            let (s, _, b) = patch("even", body).await;
            assert_eq!(
                (s, &b["version"]),
                (StatusCode::OK, &(f.version + 1).into()),
                "{body}"
            );
        }
        assert_eq!(d.read("even"), g);
        // Removing an id the model doesn't know is a change (the store has it).
        let (s, _, b) = patch("even", r#"{"remove": [5]}"#).await;
        assert_eq!(
            (s, &b["version"], &b["unknown"]),
            (StatusCode::OK, &(f.version + 2).into(), &1.into())
        );
        assert!(!d.read("even").ids.contains(&5));
        // Errors: nothing written.
        let both = format!(r#"{{"add": [{0}], "remove": [{0}]}}"#, odd[0]);
        let (s, _, b) = patch("even", &both).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::BAD_REQUEST, &"bad_view_update".into())
        );
        let (s, _, b) = patch("nope", "{}").await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::NOT_FOUND, &"unknown_view".into())
        );
        let (s, _, b) = patch("broken", r#"{"add": [1000]}"#).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::SERVICE_UNAVAILABLE, &"store_error".into())
        );
        assert_eq!(std::fs::read(d.path("broken.view")).unwrap(), b"x\n");
        let (s, _, b) = patch("even", r#"{"add": [1], "kind": "exclude"}"#).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::BAD_REQUEST, &"bad_json".into())
        );
        assert_eq!(d.read("even").version, f.version + 2);
        assert!(!app.reload_views().await, "held as written");
    });
}

#[test]
fn app_new_rejects_zero_threads() {
    // the library entry checks it too, not only the CLI parser: the
    // acceptor divides by the thread count
    let e = App::new(model(), config(0)).err().unwrap();
    assert!(e.contains("server.threads must be >= 1"), "{e}");
}

#[test]
fn write_address_reads_and_token() {
    let (mut cfg, d) = views_config(1);
    cfg.views.write_addr = "127.0.0.1:0".into();
    let mut no_store = cfg.clone();
    no_store.views.path = Default::default();
    let e = App::new(model(), no_store).err().unwrap();
    assert!(e.contains("views.write_addr needs views.path"), "{e}");
    // A writer's start: a put cut short (its staging file) is removed; the
    // probe leaves nothing; a store that takes no write is a start error.
    d.write("even.view#3", "similaripy-view 1\n");
    d.write("notes.md#2", "kept");
    // A fresh one may be a live writer's (a rollout): kept until older than
    // timeouts.view_write.
    let mut quick = cfg.clone();
    quick.timeouts.view_write = 0.05;
    drop(App::new(model(), cfg.clone()).unwrap());
    assert!(d.path("even.view#3").exists());
    std::thread::sleep(Duration::from_millis(100));
    drop(App::new(model(), quick).unwrap());
    assert!(!d.path("even.view#3").exists() && d.path("notes.md#2").exists());
    assert!(!d.path(".similaripy-write-probe").exists());
    #[cfg(unix)]
    if read_only_holds(&d.0) {
        use std::os::unix::fs::PermissionsExt;
        let mode = |m| std::fs::set_permissions(&d.0, std::fs::Permissions::from_mode(m));
        mode(0o500).unwrap();
        let e = App::new(model(), cfg.clone()).err();
        mode(0o700).unwrap();
        assert!(e.unwrap().contains("not writable"));
    }
    let empty = App::new(model(), cfg.clone())
        .unwrap()
        .views_token(Some(vec![]));
    assert!(empty.err().unwrap().contains("empty"));
    // One trailing newline dropped (a secret file written with `echo`);
    // a token only a newline is empty; any other byte a header can't carry
    // is a start error, naming its position, never the token.
    let token = |t: &[u8]| {
        App::new(model(), cfg.clone())
            .unwrap()
            .views_token(Some(t.to_vec()))
            .err()
    };
    assert!(token(b"\r\n").unwrap().contains("empty"));
    for (t, at) in [
        (&b"s3cret\n\n"[..], "byte 7"),
        (b"s3 cret", "byte 3"),
        (b"\ts3cret", "byte 1"),
        ("s3cr\u{e9}t".as_bytes(), "byte 5"),
    ] {
        let e = token(t).unwrap();
        assert!(e.contains(at) && !e.contains("s3c"), "{e}");
    }
    let app = App::new(model(), cfg).unwrap();
    let app = Arc::new(app.views_token(Some(b"s3cret\r\n".to_vec())).unwrap());
    let (addr, w) = start_writer(&app);
    let auth = ("authorization", "Bearer s3cret");
    block_on(async {
        // No token, a wrong one, another scheme: 401 before anything else
        // (any route, any method), the connection closed.
        let wrong = [
            (Method::GET, "/v1/views", vec![]),
            (
                Method::PUT,
                "/v1/views/even",
                vec![("authorization", "Bearer s3cre")],
            ),
            (
                Method::DELETE,
                "/v1/views/even",
                vec![("authorization", "s3cret")],
            ),
            (
                Method::GET,
                "/nope",
                vec![("authorization", "Bearer S3CRET")],
            ),
        ];
        let refused = wrong.len() as u64;
        for (method, path, h) in wrong {
            let (s, h, b) = call_json(w, method.clone(), path, None, &h).await;
            assert_eq!(s, StatusCode::UNAUTHORIZED, "{method} {path}");
            assert_eq!(h["connection"], "close");
            assert_eq!(b["error"]["code"], "unauthorized");
            assert_eq!(
                b["error"]["request_id"],
                h["x-request-id"].to_str().unwrap()
            );
        }
        // The write address's errors are counted with the rest.
        let m = get_text(addr, "/metrics").await;
        let want = BTreeMap::from([("unauthorized", refused)]);
        assert_eq!(errors_by_code(&m), want, "{m}");
        // GET /v1/views: the request address's list.
        let (s, _, b) = call_json(w, Method::GET, "/v1/views", None, &[auth]).await;
        assert_eq!(s, StatusCode::OK);
        let listed: serde_json::Value =
            serde_json::from_str(&get_text(addr, "/v1/views").await).unwrap();
        assert_eq!(b, listed);
        // GET /v1/views/{name}: the ids the model knows (5 and 6 aren't),
        // ascending, and the kind; what PUT takes.
        let (s, h, b) = call_json(w, Method::GET, "/v1/views/even", None, &[auth]).await;
        assert_eq!(s, StatusCode::OK);
        assert!(h.contains_key("x-request-id"));
        assert_eq!(
            b,
            serde_json::json!({"ids": even_items(), "kind": "include"})
        );
        let (s, _, b) = call_json(w, Method::GET, "/v1/views/head", None, &[auth]).await;
        assert_eq!((s, &b["kind"]), (StatusCode::OK, &"exclude".into()));
        // No such view: 404 here (a path); a bad name: 400.
        let (s, _, b) = call_json(w, Method::GET, "/v1/views/nope", None, &[auth]).await;
        assert_eq!(
            (s, &b["error"]["code"]),
            (StatusCode::NOT_FOUND, &"unknown_view".into())
        );
        let (s, _, b) = call_json(w, Method::GET, "/v1/views/Even", None, &[auth]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!(b["error"]["code"], "bad_view_name");
        // Another route: 404 `not_found` naming the request address; the
        // client's request id echoed.
        let h = [auth, ("x-request-id", "w-1")];
        let (s, rh, b) = call_json(w, Method::POST, "/v1/recommend", Some(EVEN), &h).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        assert_eq!(b["error"]["code"], "not_found");
        assert!(
            b["error"]["message"]
                .as_str()
                .unwrap()
                .contains("server.addr")
        );
        assert_eq!(
            (&rh["x-request-id"], &b["error"]["request_id"]),
            (&"w-1".parse().unwrap(), &"w-1".into())
        );
        // The request address: /v1/views/{name} (any method) is 404
        // `not_found`, naming the write address.
        for method in [Method::GET, Method::PUT, Method::PATCH, Method::DELETE] {
            let (s, h, b) = call_json(addr, method.clone(), "/v1/views/even", None, &[]).await;
            assert_eq!(s, StatusCode::NOT_FOUND, "{method}");
            assert_eq!(b["error"]["code"], "not_found");
            assert!(
                b["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("views.write_addr")
            );
            assert_eq!(
                b["error"]["request_id"],
                h["x-request-id"].to_str().unwrap()
            );
        }
    });
    // Without a token: every call goes through.
    let (mut cfg, _d2) = views_config(1);
    cfg.views.write_addr = "127.0.0.1:0".into();
    let (_, w) = start_writer(&Arc::new(App::new(model(), cfg).unwrap()));
    block_on(async {
        let (s, _, b) = call_json(w, Method::GET, "/v1/views/even", None, &[]).await;
        assert_eq!((s, &b["kind"]), (StatusCode::OK, &"include".into()));
    });
    drop(d);
}

/// The answer's ids are items 1000 + 7i with i of `parity` (0 even, 1 odd).
fn all_of(ids: &[i64], parity: i64) -> bool {
    !ids.is_empty() && ids.iter().all(|id| (id - 1000) / 7 % 2 == parity)
}

#[test]
fn view_reload_serves_a_new_file_from_the_next_request() {
    let (mut cfg, files) = views_config(2);
    cfg.views.reload_interval = 0.1;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let addr = start_app(&app);
    block_on(async {
        assert!(all_of(&ask_json(addr, EVEN).await.0, 0));
        let f = files.put("even", ViewKind::Include, &odd_items());
        // The views thread's next check (100 ms): bounded wait, then every
        // serving thread.
        let t = std::time::Instant::now();
        while !all_of(&ask_json(addr, EVEN).await.0, 1) {
            assert!(t.elapsed() < Duration::from_secs(10), "never reloaded");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        for _ in 0..4 {
            assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        }
        let even = &views_listing(addr).await["even"];
        assert_eq!((even.version, even.known), (Some(f.version), Some(N / 2)));
        let m = get_text(addr, "/metrics").await;
        assert_eq!(
            metric(&m, "similaripy_server_view_reloads_total"),
            Some(1.0),
            "{m}"
        );
        let last = metric(&m, "similaripy_server_view_last_reload_timestamp_seconds").unwrap();
        assert!(last > 1.7e9, "{m}");
    });
}

/// A check installs only changed files; a bad file (not the format, cut,
/// empty) keeps the view's last good state, listed with its error and
/// counted once per change.
#[test]
fn view_reload_only_on_a_change_and_a_bad_file_keeps_its_view() {
    // No timer (reload_interval 0): `reload_views` called here.
    let (mut cfg, files) = views_config(1);
    cfg.views.reload_interval = 0.0;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let addr = start_app(&app);
    let errors = |view| format!("similaripy_server_view_reload_errors_total{{view=\"{view}\"}}");
    let reloads = "similaripy_server_view_reloads_total";
    let last = "similaripy_server_view_last_reload_timestamp_seconds";
    let checked = "similaripy_server_view_last_check_timestamp_seconds";
    block_on(async {
        // The start read is a check; one that changed nothing is one too.
        let at_start = metric(&get_text(addr, "/metrics").await, checked).unwrap();
        assert!(at_start > 1.7e9);
        assert!(!app.reload_views().await, "nothing changed");
        let m = get_text(addr, "/metrics").await;
        assert!(metric(&m, checked).unwrap() >= at_start, "{m}");
        assert_eq!(metric(&m, last), Some(0.0), "{m}");
        // Written in place (same inode): its bytes changed.
        let good = files.put("even", ViewKind::Include, &odd_items());
        assert!(app.reload_views().await);
        assert!(!app.reload_views().await, "already read");
        assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        // A broken `even` file and an edited `head` file: `even` keeps its
        // state, `head` reloads.
        files.write("even.view", "x\n");
        files.put("head", ViewKind::Exclude, &[1000]);
        assert!(app.reload_views().await);
        assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        let v = views_listing(addr).await;
        let e = v["even"].error.clone().unwrap();
        assert!(e.contains("line 1"), "{e}");
        let kept = ViewRecord {
            error: Some(e),
            ..record("even", &good, N / 2, N / 2)
        };
        assert_eq!(v["even"], kept);
        assert_eq!(v["head"], record("head", &files.read("head"), 1, N - 1));
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &errors("even")), Some(1.0), "{m}");
        assert_eq!(metric(&m, &errors("head")), Some(0.0), "{m}");
        assert_eq!(metric(&m, reloads), Some(2.0), "{m}");
        // Unchanged bad file: not read or counted again.
        assert!(!app.reload_views().await);
        files.put("head", ViewKind::Exclude, &[1000, 1007]);
        assert!(app.reload_views().await);
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &errors("even")), Some(1.0), "{m}");
        assert_eq!(metric(&m, reloads), Some(3.0), "{m}");
        // Only a failure (a file cut short): listed and counted as an
        // error, not a reload (the last-reload time stays: a staleness alert
        // still fires).
        let before = metric(&m, last);
        let mut cut = good.encode();
        cut.pop();
        files.write("even.view", &cut);
        assert!(!app.reload_views().await, "a failure alone is not a reload");
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &errors("even")), Some(2.0), "{m}");
        assert_eq!((metric(&m, reloads), metric(&m, last)), (Some(3.0), before));
        let e = views_listing(addr).await["even"].error.clone().unwrap();
        assert!(e.contains("cut"), "{e}");
        assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        // An empty file: the same error, not counted again.
        files.write("even.view", "");
        assert!(!app.reload_views().await);
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &errors("even")), Some(2.0), "{m}");
        assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        // Ids the model doesn't have (another id space): allows 0, served
        // as such.
        files.put("even", ViewKind::Include, &[5, 6]);
        assert!(app.reload_views().await);
        let v = views_listing(addr).await;
        assert_eq!((v["even"].allowed, &v["even"].error), (Some(0), &None));
        assert!(ask_json(addr, EVEN).await.0.is_empty());
        // Fixed: served, error cleared.
        files.put("even", ViewKind::Include, &even_items());
        assert!(app.reload_views().await);
        assert!(all_of(&ask_json(addr, EVEN).await.0, 0));
        assert!(
            views_listing(addr)
                .await
                .values()
                .all(|v| v.error.is_none())
        );
        // Written in place, read half-way (its first bytes complete, the ids
        // cut): bad; once the write ends (same first bytes, more of them):
        // read again and served.
        let odd = ViewFile {
            kind: ViewKind::Include,
            version: 1_000_000,
            modified: Modified::from_micros(1_765_000_000_000_000).unwrap(),
            ids: odd_items(),
        }
        .encode();
        assert!(odd.len() > 192 + 20, "{}", odd.len());
        files.write("even.view", &odd[..192 + 20]);
        assert!(!app.reload_views().await);
        assert!(views_listing(addr).await["even"].error.is_some());
        files.write("even.view", &odd);
        assert!(app.reload_views().await);
        assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        assert_eq!(views_listing(addr).await["even"].version, Some(1_000_000));
    });
}

/// The folder: a new name is added, a view gone two checks in a row is
/// removed (its metric series too; a re-added name restarts at 0), a file
/// gone for one check only (`rm` + `cp`) changes nothing.
#[test]
fn view_folder_adds_and_removes_views_after_two_checks() {
    let (mut cfg, files) = views_config(1);
    cfg.views.reload_interval = 0.0;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let addr = start_app(&app);
    let series = |view| format!("similaripy_server_view_queries_total{{view=\"{view}\"}}");
    block_on(async {
        // Added: served from the next request on.
        files.put("odd", ViewKind::Include, &odd_items());
        assert!(app.reload_views().await);
        let odd = r#"{"history": [1000, 1014, 1021], "k": 50, "views": ["odd"]}"#;
        assert!(all_of(&ask_json(addr, odd).await.0, 1));
        assert!(all_of(&ask_json(addr, EVEN).await.0, 0));
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &series("odd")), Some(1.0), "{m}");
        // rm + cp: absent for one check, back before the next: kept as is.
        let even = std::fs::read(files.path("even.view")).unwrap();
        files.remove("even");
        assert!(!app.reload_views().await, "one check absent: no change");
        assert!(all_of(&ask_json(addr, EVEN).await.0, 0));
        files.write("even.view", &even);
        assert!(!app.reload_views().await, "the same bytes back: no change");
        assert!(all_of(&ask_json(addr, EVEN).await.0, 0));
        // Gone two checks in a row: removed, its series with it.
        files.remove("odd");
        assert!(!app.reload_views().await);
        assert!(all_of(&ask_json(addr, odd).await.0, 1));
        assert!(app.reload_views().await);
        let (status, h, text) = post_with(addr, odd, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        assert_eq!(error_of(&h, &text).code, "unknown_view");
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &series("odd")), None, "{m}");
        assert!(!views_listing(addr).await.contains_key("odd"));
        // Re-added: its counters start at 0.
        files.put("odd", ViewKind::Include, &odd_items());
        assert!(app.reload_views().await);
        let m = get_text(addr, "/metrics").await;
        assert_eq!(metric(&m, &series("odd")), Some(0.0), "{m}");
    });
}

/// A Kubernetes ConfigMap mounted as the views folder: `even.view` ->
/// `..data/even.view`, `..data` -> `..<version>` (sub-folders: not
/// listed); an update writes a new version folder and renames a new
/// `..data` link over the old one.
#[cfg(unix)]
#[test]
fn view_reload_follows_a_configmap_symlink_swap() {
    use std::os::unix::fs::symlink;
    let dir = ViewsDir::new();
    let version = |name: &str, ids: &[i64], v: u64| {
        std::fs::create_dir_all(dir.path(name)).unwrap();
        let f = ViewFile {
            kind: ViewKind::Include,
            version: v,
            modified: Modified::from_micros(1_764_000_000_000_000 + v).unwrap(),
            ids: ids.to_vec(),
        };
        std::fs::write(dir.path(name).join("even.view"), f.encode()).unwrap();
    };
    version("..v1", &even_items(), 1);
    symlink("..v1", dir.path("..data")).unwrap();
    symlink("..data/even.view", dir.path("even.view")).unwrap();
    let mut cfg = config(1);
    cfg.views.path = dir.0.clone();
    cfg.views.reload_interval = 0.0;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let addr = start_app(&app);
    block_on(async {
        assert!(all_of(&ask_json(addr, EVEN).await.0, 0));
        assert_eq!(views_listing(addr).await.len(), 1);
        version("..v2", &odd_items(), 2);
        symlink("..v2", dir.path("..data_tmp")).unwrap();
        std::fs::rename(dir.path("..data_tmp"), dir.path("..data")).unwrap();
        std::fs::remove_dir_all(dir.path("..v1")).unwrap();
        assert!(app.reload_views().await);
        assert!(all_of(&ask_json(addr, EVEN).await.0, 1));
        assert!(!app.reload_views().await);
    });
}

/// A view check racing a model swap never reinstalls the older model.
#[test]
fn view_reload_never_rolls_back_a_swapped_model() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
    let (mut cfg, files) = views_config(1);
    cfg.views.reload_interval = 0.0;
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let addr = start_app(&app);
    let files = Arc::new(files);
    let (stop, reloads) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicUsize::new(0)),
    );
    let reloader = {
        let (app, stop, reloads, files) =
            (app.clone(), stop.clone(), reloads.clone(), files.clone());
        std::thread::spawn(move || {
            // Every check a change: head's file alternates 9 / 10 ids.
            for i in 0.. {
                if stop.load(Relaxed) {
                    break;
                }
                let n = 9 + i % 2;
                files.put(
                    "head",
                    ViewKind::Exclude,
                    &(0..n).map(|i| 1000 + 7 * i).collect::<Vec<_>>(),
                );
                // False when a swap read the file first: counted too.
                block_on(app.reload_views());
                reloads.fetch_add(1, Relaxed);
            }
        })
    };
    let ids = [1000, 1014, 1021];
    let q = Request {
        history: &ids,
        k: 50,
        ..Default::default()
    };
    let whole = r#"{"history": [1000, 1014, 1021], "k": 50}"#;
    block_on(async {
        for f in 2..=30 {
            app.swap(model_times(f as f32)).await.unwrap();
            // Two checks done since: one began after the swap, so a check
            // that read the older model has landed too.
            let r = reloads.load(Relaxed);
            while reloads.load(Relaxed) < r + 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            let want = python(&model_times(f as f32), &q);
            assert_eq!(
                ask_json(addr, whole).await,
                want,
                "rolled back after swap {f}"
            );
        }
    });
    stop.store(true, Relaxed);
    reloader.join().unwrap();
    // The views too are over the last model.
    let last = model_times(30.0);
    block_on(async {
        assert_eq!(
            ask_json(addr, EVEN).await,
            python(&core_view(&last, "even", &files), &q)
        );
    });
}

/// At start: a view whose file is bad (here: empty, or not the format) is
/// listed unloaded with its error (never a start error: a bad file on a
/// shared volume must not crash-loop every pod) and a request naming it is
/// a 400 with the error; other files, sub-folders and bad names are not
/// views; a hand-written file in the documented format loads; more views
/// than `max_views` is a start error, a file added past it later never
/// replaces a served view; an unreadable folder is a start error.
#[test]
fn view_folder_rules_at_start() {
    let (mut cfg, files) = views_config(1);
    files.write(
        "head.view",
        "similaripy-view 1\nkind exclude\nversion 0\nmodified 2026-12-02T10:07:03.123456Z\n\
         count 0\n",
    );
    files.write("empty.view", "");
    // The format as the docs show it.
    files.write(
        "doc.view",
        "similaripy-view 1\nkind include\nversion 42\nmodified 2026-12-02T10:07:03.123456Z\n\
         count 3\n1000\n1007\n1000\n",
    );
    for ignored in [
        ".even2.view.tmp",
        "notes.md",
        "odd.txt",
        "odd.view.bak",
        "InStock.view",
        "in.stock.view",
        "bad name.view",
        ".hidden.view",
    ] {
        files.write(ignored, files.read("even").encode());
    }
    std::fs::create_dir(files.path("sub.view")).unwrap();
    let app = Arc::new(App::new(model(), cfg.clone()).unwrap());
    let addr = start_app(&app);
    block_on(async {
        let v = views_listing(addr).await;
        assert_eq!(
            v.keys().collect::<Vec<_>>(),
            ["doc", "empty", "even", "head"]
        );
        let unloaded = |name: &str, error: &str| {
            let r = &v[name];
            let e = r.error.as_deref().unwrap_or_default();
            assert!(e.contains(error), "{name}: {e}");
            assert_eq!(
                (&r.kind, r.version, &r.modified, r.known, r.allowed),
                (&None, None, &None, None, None)
            );
        };
        unloaded("head", "line 3");
        unloaded("empty", "cut");
        assert_eq!(
            v["doc"],
            ViewRecord {
                name: "doc".into(),
                kind: Some("include".into()),
                version: Some(42),
                modified: Some("2026-12-02T10:07:03.123456Z".into()),
                known: Some(2),
                allowed: Some(2),
                error: None,
            }
        );
        assert_eq!(v["even"].allowed, Some(N / 2));
        for name in ["head", "empty"] {
            let body = format!(r#"{{"history": [1000], "views": ["{name}"]}}"#);
            let (status, h, text) = post_with(addr, &body, &[]).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
            let e = error_of(&h, &text);
            assert!(
                e.code == "unknown_view" && e.message.contains("not loaded"),
                "{text}"
            );
            // In `views` too.
            let body = format!(r#"{{"history": [1000], "views": ["even", "{name}"]}}"#);
            let (status, _, text) = post_with(addr, &body, &[]).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        }
        let m = get_text(addr, "/metrics").await;
        let errors = "similaripy_server_view_reload_errors_total{view=\"head\"}";
        assert_eq!(metric(&m, errors), Some(1.0), "{m}");
        // Fixed: loaded at the next check.
        files.put("head", ViewKind::Exclude, &[1000]);
        assert!(app.reload_views().await);
        assert_eq!(views_listing(addr).await["head"].allowed, Some(N - 1));
    });
    // The cap: more views than the limit at start is a start error.
    cfg.views.max_views = 2;
    let e = App::new(model(), cfg.clone()).err().unwrap();
    assert!(
        e.contains("holds 4 views") && e.contains("views.max_views = 2"),
        "{e}"
    );
    // At the limit, then a file added past it (first by name): listed with
    // an error, the served views kept; a freed place serves it.
    cfg.views.max_views = 4;
    let app = Arc::new(App::new(model(), cfg.clone()).unwrap());
    let addr = start_app(&app);
    block_on(async {
        files.put("aaa", ViewKind::Exclude, &[1000]);
        assert!(!app.reload_views().await, "nothing served changed");
        let v = views_listing(addr).await;
        let e = v["aaa"].error.as_deref().unwrap_or_default();
        assert!(e.contains("views.max_views = 4"), "{e}");
        assert_eq!(v["aaa"].allowed, None);
        assert_eq!(v["doc"].allowed, Some(2));
        assert_eq!(v["even"].allowed, Some(N / 2));
        // `doc` deleted: gone after two checks, then `aaa` takes its place.
        std::fs::remove_file(files.path("doc.view")).unwrap();
        app.reload_views().await;
        app.reload_views().await;
        app.reload_views().await;
        let v = views_listing(addr).await;
        assert!(!v.contains_key("doc"), "{v:?}");
        assert_eq!(v["aaa"].allowed, Some(N - 1));
    });
    // The folder itself must be readable.
    cfg.views.path = "/nonexistent/similaripy-views".into();
    let e = App::new(model(), cfg).err().unwrap();
    assert!(
        e.contains("views.path /nonexistent/similaripy-views"),
        "{e}"
    );
}

// ---- hardening ----

/// A server with test routes `/slow` (400 ms) and `/hang` (30 s), stopped
/// by sending on the returned channel; the handle gives `serve`'s result.
fn start_stoppable(
    cfg: Config,
) -> (
    SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    std::thread::JoinHandle<std::io::Result<()>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let sleep = |ms| {
        move || async move {
            tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
            "slept"
        }
    };
    let r = router(app.clone())
        .route("/slow", get(sleep(400)))
        .route("/hang", get(sleep(30_000)));
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let h = std::thread::spawn(move || {
        serve(listener, None, app, r, async {
            let _ = stopped.await;
        })
    });
    (addr, stop, h)
}

fn timeouts(threads: usize, header_read: f64, drain: f64, grace: f64) -> Config {
    let mut c = config(threads);
    c.timeouts.header_read = header_read;
    c.timeouts.drain_delay = drain;
    c.timeouts.shutdown_grace = grace;
    c
}

/// A raw connection (HTTP/1.1 by hand: the closing is what's tested).
fn raw(addr: SocketAddr) -> std::net::TcpStream {
    let s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    s
}

/// Everything until the server closes (a reset counts as closed; a read
/// timeout fails the test).
fn read_to_close(s: &mut std::net::TcpStream) -> String {
    use std::io::{ErrorKind, Read};
    let mut buf = vec![];
    match s.read_to_end(&mut buf) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
        Err(e) => panic!("not closed: {e} after {:?}", String::from_utf8_lossy(&buf)),
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn get_raw(addr: SocketAddr, path: &str) -> std::net::TcpStream {
    use std::io::Write;
    let mut s = raw(addr);
    write!(s, "GET {path} HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    s
}

/// Waits (up to 3 s) until a connect is refused: the listener is closed.
fn wait_refused(addr: SocketAddr) {
    let t = std::time::Instant::now();
    while std::net::TcpStream::connect(addr).is_ok() {
        assert!(t.elapsed().as_secs() < 3, "still accepting");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn shutdown_finishes_in_flight_requests_and_refuses_new_connections() {
    let (addr, stop, h) = start_stoppable(timeouts(2, 30.0, 0.0, 5.0));
    let mut slow = get_raw(addr, "/slow");
    // An idle keep-alive connection: closed at once by the shutdown
    let mut idle = get_raw(addr, "/health");
    std::thread::sleep(std::time::Duration::from_millis(100));
    let t = std::time::Instant::now();
    stop.send(()).unwrap();
    wait_refused(addr);
    // The response in flight completes, then the connection closes.
    let text = read_to_close(&mut slow);
    assert!(
        text.starts_with("HTTP/1.1 200") && text.ends_with("slept"),
        "{text}"
    );
    assert!(read_to_close(&mut idle).ends_with("ok"));
    h.join().unwrap().unwrap();
    // Within the grace: done when the slow request was (~0.3 s left)
    assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
}

/// `serve` returns (and the process exits) only after a view write in flight.
#[test]
fn shutdown_finishes_a_view_write_in_flight() {
    use std::io::Write;
    let (mut cfg, dir) = views_config(1);
    cfg.timeouts.shutdown_grace = 5.0;
    cfg.views.write_addr = "127.0.0.1:0".into();
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let bind = || TcpListener::bind("127.0.0.1:0").unwrap();
    let (listener, writes) = (bind(), bind());
    let w = writes.local_addr().unwrap();
    let r = router(app.clone());
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let h = std::thread::spawn(move || {
        serve(listener, Some(writes), app, r, async {
            let _ = stopped.await;
        })
    });
    let body = r#"{"ids": [1000], "kind": "include"}"#;
    let mut s = raw(w);
    write!(
        s,
        "PUT /v1/views/late HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        &body[..10]
    )
    .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(200));
    stop.send(()).unwrap();
    wait_refused(w);
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert!(!h.is_finished(), "returned with a write in flight");
    s.write_all(&body.as_bytes()[10..]).unwrap();
    let text = read_to_close(&mut s);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert_eq!(dir.read("late").ids, [1000]);
    h.join().unwrap().unwrap();
}

#[test]
fn drain_delay_keeps_accepting_with_ready_503() {
    let (addr, stop, h) = start_stoppable(timeouts(1, 30.0, 1.5, 5.0));
    assert!(read_head(&mut get_raw(addr, "/ready")).ends_with("ok"));
    let t = std::time::Instant::now();
    stop.send(()).unwrap();
    // Draining: new connections still served; /ready 503, /health ok
    let ready = loop {
        let text = read_head(&mut get_raw(addr, "/ready"));
        if text.starts_with("HTTP/1.1 503") {
            break text;
        }
        assert!(t.elapsed().as_secs_f64() < 1.0, "{text}");
    };
    assert!(ready.ends_with("draining"), "{ready}");
    assert!(read_head(&mut get_raw(addr, "/health")).ends_with("ok"));
    wait_refused(addr);
    assert!(t.elapsed().as_secs_f64() >= 1.4, "{:?}", t.elapsed());
    h.join().unwrap().unwrap();
}

/// The response's head and body as far as `Content-Length` says (the
/// connection stays open).
fn read_head(s: &mut std::net::TcpStream) -> String {
    use std::io::Read;
    let mut buf = vec![];
    let mut b = [0u8; 1024];
    loop {
        let n = s.read(&mut b).unwrap();
        assert!(n > 0, "closed: {:?}", String::from_utf8_lossy(&buf));
        buf.extend_from_slice(&b[..n]);
        let text = String::from_utf8_lossy(&buf).into_owned();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let len: usize = head
                .lines()
                .find_map(|l| {
                    l.to_lowercase()
                        .strip_prefix("content-length: ")
                        .map(|v| v.parse().unwrap())
                })
                .unwrap();
            if body.len() >= len {
                return text;
            }
        }
    }
}

#[test]
fn shutdown_grace_closes_what_is_left() {
    let (addr, stop, h) = start_stoppable(timeouts(1, 30.0, 0.0, 0.3));
    let mut hang = get_raw(addr, "/hang");
    std::thread::sleep(std::time::Duration::from_millis(100));
    let t = std::time::Instant::now();
    stop.send(()).unwrap();
    h.join().unwrap().unwrap();
    let took = t.elapsed().as_secs_f64();
    assert!((0.25..2.0).contains(&took), "{took}");
    // Closed with no response
    assert_eq!(read_to_close(&mut hang), "");
}

#[test]
fn slow_silent_and_idle_connections_closed_after_header_read() {
    use std::io::Write;
    let (addr, _stop, _h) = start_stoppable(timeouts(2, 0.3, 0.0, 5.0));
    let cases: [(&str, &[u8]); 4] = [
        ("silent", b""),
        ("one preface byte", b"P"),
        ("most of h2's preface", b"PRI * HTTP/2.0\r\n"),
        (
            "half the headers",
            b"POST /v1/recommend HTTP/1.1\r\nHost: t\r\n",
        ),
    ];
    for (name, sent) in cases {
        let mut s = raw(addr);
        s.write_all(sent).unwrap();
        let t = std::time::Instant::now();
        read_to_close(&mut s);
        let took = t.elapsed().as_secs_f64();
        assert!((0.25..2.5).contains(&took), "{name}: closed after {took}");
    }
    // A keep-alive connection: served, then closed when idle past header_read
    let mut s = get_raw(addr, "/health");
    assert!(read_head(&mut s).ends_with("ok"));
    let t = std::time::Instant::now();
    assert_eq!(read_to_close(&mut s), "");
    let took = t.elapsed().as_secs_f64();
    assert!((0.25..2.5).contains(&took), "idle: closed after {took}");
    // Requests in time keep a connection open past header_read
    let mut s = get_raw(addr, "/health");
    for _ in 0..3 {
        assert!(read_head(&mut s).ends_with("ok"));
        std::thread::sleep(std::time::Duration::from_millis(200));
        write!(s, "GET /health HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    }
    assert!(read_head(&mut s).ends_with("ok"));
    // h2 (preface + an empty SETTINGS frame) without a request yet: stays
    // open like an idle gRPC channel
    let mut h2 = raw(addr);
    h2.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n").unwrap();
    h2.write_all(&[0, 0, 0, 4, 0, 0, 0, 0, 0]).unwrap();
    assert!(open_for(&mut h2, std::time::Duration::from_millis(900)));
}

/// True if `s` is still open after `d` (bytes the server sends are read).
fn open_for(s: &mut std::net::TcpStream, d: std::time::Duration) -> bool {
    use std::io::{ErrorKind, Read};
    let end = std::time::Instant::now() + d;
    let mut b = [0u8; 1024];
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return true;
        }
        s.set_read_timeout(Some(left)).unwrap();
        match s.read(&mut b) {
            Ok(0) => return false,
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                return true;
            }
            Err(_) => return false,
        }
    }
}

#[test]
fn json_body_not_sent_in_time_is_408() {
    use std::io::Write;
    let (addr, _stop, _h) = start_stoppable(timeouts(1, 0.3, 0.0, 5.0));
    let mut s = raw(addr);
    let head = "POST /v1/recommend HTTP/1.1\r\nHost: t\r\nContent-Length: 100\r\n\r\n";
    write!(s, "{head}{{\"ids\": [").unwrap();
    let t = std::time::Instant::now();
    let text = read_head(&mut s);
    let took = t.elapsed().as_secs_f64();
    assert!(text.starts_with("HTTP/1.1 408"), "{text}");
    assert!(text.to_lowercase().contains("x-request-id: "), "{text}");
    assert!(text.contains(r#""code":"body_timeout""#), "{text}");
    assert!((0.25..2.5).contains(&took), "{took}");
    let m = read_head(&mut get_raw(addr, "/metrics"));
    let want = BTreeMap::from([("body_timeout", 1)]);
    assert_eq!(errors_by_code(&m), want, "{m}");
}

#[test]
fn declared_body_over_the_limit_is_413_at_once() {
    use std::io::Write;
    // A 408 would take header_read (5 s): a 413 comes before the body.
    let mut cfg = timeouts(1, 5.0, 0.0, 5.0);
    cfg.limits.max_body_bytes = 100;
    let (addr, _stop, _h) = start_stoppable(cfg);
    let mut s = raw(addr);
    let n = 101;
    let head = format!("POST /v1/recommend HTTP/1.1\r\nHost: t\r\nContent-Length: {n}\r\n\r\n");
    write!(s, "{head}{{\"history\": [").unwrap();
    let t = std::time::Instant::now();
    let text = read_head(&mut s);
    assert!(text.starts_with("HTTP/1.1 413"), "{text}");
    assert!(text.contains(r#""code":"body_too_large""#), "{text}");
    assert!(text.to_lowercase().contains("x-request-id: "), "{text}");
    assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
    // No Content-Length (chunked): axum's limit as it streams, same answer.
    let mut s = raw(addr);
    let chunk = "1".repeat(200);
    let head = "POST /v1/recommend HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n";
    write!(s, "{head}c8\r\n{chunk}\r\n").unwrap();
    let text = read_head(&mut s);
    assert!(text.starts_with("HTTP/1.1 413"), "{text}");
    assert!(text.contains(r#""code":"body_too_large""#), "{text}");
    // Expect: 100-continue (curl, bodies over 1 MiB): the 413, and the
    // connection closed at once (no drain waiting for a body never sent).
    let mut s = raw(addr);
    let head = "POST /v1/recommend HTTP/1.1\r\nHost: t\r\nContent-Length: 5000\r\n\
        Expect: 100-continue\r\n\r\n";
    write!(s, "{head}").unwrap();
    let t = std::time::Instant::now();
    let text = read_to_close(&mut s);
    assert!(text.starts_with("HTTP/1.1 413"), "{text}");
    assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
}

/// The binary on a saved model, in both log formats with access lines on:
/// one request's access line, then SIGTERM → logs, exit 0 within the grace.
#[cfg(unix)]
#[test]
fn binary_logs_access_and_exits_0_on_sigterm() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};
    for format in ["text", "json"] {
        let dir = std::env::temp_dir().join(format!(
            "similaripy-server-bin-{}-{format}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        model().save(&dir.join("v1"), "test").unwrap();
        // Served through a symlink: loaded from the directory it names.
        std::os::unix::fs::symlink("v1", dir.join("current")).unwrap();
        /// Killed and its model removed however the test ends.
        struct Child(std::process::Child, std::path::PathBuf);
        impl Drop for Child {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
                let _ = std::fs::remove_dir_all(&self.1);
            }
        }
        let link = dir.join("current");
        let resolved = dir.join("v1").canonicalize().unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_similaripy-server"))
            .args(["--model", link.to_str().unwrap(), "--addr", "127.0.0.1:0"])
            .args(["--server.threads", "1", "--timeouts.shutdown_grace", "3"])
            .args(["--log.access", "true", "--log.format", format])
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut child = Child(child, dir);
        let child = &mut child.0;
        let mut log = BufReader::new(child.stderr.take().unwrap()).lines();
        let addr: SocketAddr = loop {
            let line = log.next().expect("a listening line").unwrap();
            // JSON: the text is the line's `msg`
            let line = match format {
                "json" => serde_json::from_str::<serde_json::Value>(&line).unwrap()["msg"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                _ => line,
            };
            if let Some((_, a)) = line.split_once("listening on ") {
                let shown = format!("= {} (", resolved.display());
                assert!(line.contains(&shown), "{line}");
                break a.trim().parse().unwrap();
            }
        };
        assert!(read_head(&mut get_raw(addr, "/ready")).ends_with("ok"));
        let mut s = raw(addr);
        let body = r#"{"history": [1000, 1007]}"#;
        write!(
            s,
            "POST /v1/recommend HTTP/1.1\r\nHost: t\r\nx-request-id: acc-1\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        assert!(read_head(&mut s).starts_with("HTTP/1.1 200"));
        let mut idle = get_raw(addr, "/health");
        assert!(read_head(&mut idle).ends_with("ok"));
        let t = std::time::Instant::now();
        // SAFETY: a signal to our own child
        assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
        let status = loop {
            if let Some(s) = child.try_wait().unwrap() {
                break s;
            }
            assert!(t.elapsed().as_secs() < 3, "no exit within the grace");
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let rest: Vec<String> = log.map_while(Result::ok).collect();
        assert_eq!(status.code(), Some(0), "{rest:?}");
        assert!(rest.iter().any(|l| l.contains("SIGTERM")), "{rest:?}");
        assert!(rest.iter().any(|l| l.contains("stopped")), "{rest:?}");
        // The request's access line: its id, endpoint, transport, code.
        let access = |l: &String| match format {
            "text" => l.contains("access: request acc-1 recommend http ok ") && l.ends_with(" ms"),
            _ => serde_json::from_str::<serde_json::Value>(l).is_ok_and(|v| {
                (
                    &v["msg"],
                    &v["request_id"],
                    &v["endpoint"],
                    &v["transport"],
                    &v["code"],
                ) == (
                    &"access".into(),
                    &"acc-1".into(),
                    &"recommend".into(),
                    &"http".into(),
                    &"ok".into(),
                ) && v["ms"].is_f64()
            }),
        };
        assert_eq!(
            rest.iter().filter(|l| access(l)).count(),
            1,
            "{format}: {rest:?}"
        );
    }
}

/// `POST /v1/score`'s answer, every field.
#[derive(Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
struct ScoreReply {
    scores: Vec<f32>,
    model: ModelInfo,
    request_id: String,
    views: Vec<String>,
    history: History,
}

/// A `POST /v1/score` answer with the response headers.
async fn post_score(addr: SocketAddr, body: &str) -> (StatusCode, axum::http::HeaderMap, String) {
    post_to_with(addr, "/v1/score", body, &[]).await
}

/// Python's `SparseKNN.score` (on the view's model): score bits.
fn python_score(m: &Model, req: &similaripy_core::serving::ScoreRequest) -> Vec<u32> {
    let block = BlockSize::Auto.resolve(m.n_recommendable(), usize::MAX);
    bits(&score(m, block, req).unwrap())
}

fn bits(s: &[f32]) -> Vec<u32> {
    s.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn score_same_bits_as_python_on_views_json_and_grpc() {
    let (cfg, files) = views_config(2);
    let addr = start(cfg, false);
    let reference = model();
    let mut rng = Rng(11);
    block_on(async {
        let mut c = grpc(addr).await;
        for case in 0..300 {
            let len = 1 + rng.below(30); // past max_history_ids = 20 sometimes
            // Unknown ids (history and items), duplicates.
            let ids: Vec<i64> = (0..len)
                .map(|_| 1000 + rng.below(N + 5) as i64 * 7)
                .collect();
            // signed: a negative weight is a dislike (docs: Dislikes)
            let weights: Option<Vec<f32>> =
                (case % 2 == 0).then(|| (0..len).map(|_| rng.unit() * 4.0 - 1.0).collect());
            let items: Vec<i64> = (0..rng.below(40))
                .map(|_| 1000 + rng.below(N + 5) as i64 * 7)
                .collect();
            let names = VIEW_SETS[case % 4];
            // The default history_policy, keep_first: the first 20 kept.
            let cut = len.saturating_sub(20);
            let used = &ids[..len - cut];
            let (m, rest) = core_views(&reference, names, &files);
            let rest: Vec<&Model> = rest.iter().collect();
            let req = similaripy_core::serving::ScoreRequest {
                history: used,
                weights: weights.as_deref().map(|w| &w[..len - cut]),
                ids: &items,
                views: &rest,
            };
            let want = python_score(&m, &req);
            let known = reference.ids().unwrap();
            let unknown = used.iter().filter(|i| !known.contains(i)).count() as u64;
            let history = History {
                given: len as u64,
                truncated: cut as u64,
                unknown,
            };
            let views: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            let body = serde_json::json!({
                "history": ids, "weights": weights, "ids": items, "views": views,
            })
            .to_string();
            let (status, h, text) = post_score(addr, &body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            assert!(h.contains_key("server-timing"));
            let got: ScoreReply = serde_json::from_str(&text).unwrap();
            assert_eq!(bits(&got.scores), want, "JSON case {case}: {body}");
            assert_eq!((&got.views, got.history), (&views, history), "{body}");
            assert_eq!(got.request_id, h["x-request-id"].to_str().unwrap());
            assert_eq!(got.model.name, "knn-test");
            let q = ScoreRequest {
                history: ids.clone(),
                weights: weights.clone().unwrap_or_default(),
                ids: items.clone(),
                views: views.clone(),
            };
            let r = c.score(q).await.unwrap().into_inner();
            assert_eq!(bits(&r.scores), want, "gRPC case {case}: {body}");
            assert_eq!(r.views, views);
            let rh = r.history.unwrap();
            assert_eq!(
                (rh.given, rh.truncated, rh.unknown),
                (len as u64, cut as u64, unknown)
            );
        }
    });
}

#[test]
fn score_equals_recommend_scores() {
    // Every item recommend returns (k = all, history kept) scores the same bits.
    let addr = start(config(1), false);
    block_on(async {
        let body = r#"{"history": [1000, 1007, 1014, 1070], "weights": [1, 0.5, 2, 0.25],
            "k": 50, "exclude_history": false}"#;
        let (ids, want) = ask_json(addr, body).await;
        assert!(ids.len() > 10);
        let body = serde_json::json!({
            "history": [1000, 1007, 1014, 1070], "weights": [1, 0.5, 2, 0.25], "ids": ids,
        });
        let (status, _, text) = post_score(addr, &body.to_string()).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let got: ScoreReply = serde_json::from_str(&text).unwrap();
        assert_eq!(bits(&got.scores), want);
    });
}

#[test]
fn score_presence_rules_errors_and_metrics() {
    let mut cfg = config(1);
    cfg.limits.max_score_ids = 3;
    let addr = start(cfg, false);
    block_on(async {
        let ok = |text: &str| serde_json::from_str::<ScoreReply>(text).unwrap();
        // views absent / null = the whole model; weights null = unweighted;
        // no id = no score; unknown ids 0; history.unknown exact with no
        // scorable id.
        let (s, _, t) = post_score(addr, r#"{"history": [1000, 5], "ids": []}"#).await;
        assert_eq!(s, StatusCode::OK, "{t}");
        let r = ok(&t);
        assert!(r.scores.is_empty());
        assert_eq!((r.views.len(), r.history.unknown), (0, 1));
        let (s, _, t) = post_score(
            addr,
            r#"{"history": [1000], "weights": null, "ids": [4, 1007, 4], "views": null}"#,
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{t}");
        assert_eq!(ok(&t).scores[0], 0.0);
        assert_eq!(ok(&t).scores[2], 0.0);
        // Empty history: all zeros.
        let (s, _, t) = post_score(addr, r#"{"history": [], "ids": [1000]}"#).await;
        assert_eq!((s, ok(&t).scores), (StatusCode::OK, vec![0.0]));
        // 25 ids (cut to 20) with 20 weights: the wrong length,
        // though it matches the kept ids (both endpoints).
        let cut_w = serde_json::json!({
            "history": (0..25).map(|i| 1000 + 7 * i).collect::<Vec<i64>>(),
            "weights": vec![1.0; 20], "ids": [1000],
        })
        .to_string();
        let (s, h, t) = post_with(addr, &cut_w.replace(r#""ids":[1000]"#, r#""k":3"#), &[]).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{t}");
        assert_eq!(error_of(&h, &t).code, "bad_weights", "{t}");
        for (body, code, msg) in [
            (cut_w.as_str(), "bad_weights", "len(history) = 25"),
            (r#"{"history": [1000]}"#, "bad_json", "missing field `ids`"),
            (
                r#"{"history": [1000], "ids": [], "k": 3}"#,
                "bad_json",
                "unknown field",
            ),
            (
                r#"{"history": [1000], "items": [1]}"#,
                "bad_json",
                "unknown field `items`",
            ),
            (
                r#"{"history": [1000], "ids": [1, 2, 3, 4]}"#,
                "score_ids_over_max",
                "4 ids > max_score_ids = 3",
            ),
            (
                r#"{"history": [1000, 1007], "weights": [1], "ids": [1]}"#,
                "bad_weights",
                "len(weights)",
            ),
            (
                r#"{"history": [1000], "ids": [1], "views": ["nope"]}"#,
                "unknown_view",
                "nope",
            ),
        ] {
            let (s, h, t) = post_score(addr, body).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {t}");
            let e = error_of(&h, &t);
            assert_eq!(e.code, code, "{body}: {t}");
            assert!(e.message.contains(msg), "{body}: {t}");
        }
        let mut c = grpc(addr).await;
        // gRPC: an empty weights list = unweighted; no views = the whole model.
        let q = ScoreRequest {
            history: vec![1000, 1007],
            ids: vec![1014],
            ..Default::default()
        };
        let r = c.score(q).await.unwrap().into_inner();
        assert_eq!(r.scores.len(), 1);
        assert!(r.views.is_empty());
        for (q, code) in [
            (
                ScoreRequest {
                    ids: vec![1; 4],
                    ..Default::default()
                },
                "score_ids_over_max",
            ),
            (
                ScoreRequest {
                    history: vec![1000, 1007],
                    weights: vec![f32::NAN, 1.0],
                    ..Default::default()
                },
                "bad_weights",
            ),
        ] {
            let e = c.score(q).await.unwrap_err();
            assert_eq!(e.code(), Code::InvalidArgument, "{e:?}");
            assert_eq!(grpc_code(&e), code, "{e:?}");
            assert!(e.metadata().contains_key("x-request-id"));
        }
        let m = get_text(addr, "/metrics").await;
        for line in [
            // JSON: 3 served + bad_weights (computed) + unknown_view (not);
            // gRPC: 1 served + bad_weights.
            "similaripy_server_compute_seconds_count{endpoint=\"score\",transport=\"http\"} 4\n",
            "similaripy_server_compute_seconds_count{endpoint=\"score\",transport=\"grpc\"} 2\n",
            "similaripy_server_request_seconds_count{endpoint=\"score\",transport=\"http\"} 10\n",
            "similaripy_server_request_seconds_count{endpoint=\"score\",transport=\"grpc\"} 3\n",
            "similaripy_server_compute_seconds_count{endpoint=\"recommend\",transport=\"http\"} 0\n",
        ] {
            assert!(m.contains(line), "{line:?} not in\n{m}");
        }
        let want = [
            ("bad_weights", 4),
            ("bad_json", 3),
            ("score_ids_over_max", 2),
            ("unknown_view", 1),
        ];
        assert_eq!(errors_by_code(&m), BTreeMap::from(want), "{m}");
    });
}

/// The OpenAPI spec (openapi.json), its `$ref`s resolved.
struct Spec(serde_json::Value);

impl Spec {
    fn load() -> Self {
        Spec(serde_json::from_str(include_str!("../openapi.json")).unwrap())
    }

    fn resolve<'a>(&'a self, s: &'a serde_json::Value) -> &'a serde_json::Value {
        match s["$ref"].as_str() {
            Some(r) => self.0.pointer(r.trim_start_matches('#')).unwrap(),
            None => s,
        }
    }

    /// `path`'s `method` schema: its request body (`status` None) or its
    /// JSON answer with `status`.
    fn schema(&self, path: &str, method: &str, status: Option<&str>) -> &serde_json::Value {
        let op = &self.0["paths"][path][method];
        let s = match status {
            None => &op["requestBody"]["content"]["application/json"]["schema"],
            Some(c) => &self.resolve(&op["responses"][c])["content"]["application/json"]["schema"],
        };
        assert!(!s.is_null(), "{method} {path} {status:?} not in the spec");
        self.resolve(s)
    }

    /// `v`'s keys at every level are the schema's properties: every
    /// `required` one present, none outside `properties` (maps:
    /// `additionalProperties`' schema per value; nullable / oneOf: the
    /// object branch).
    fn check(&self, s: &serde_json::Value, v: &serde_json::Value, at: &str) {
        let s = self.resolve(s);
        if let Some(alts) = s["oneOf"].as_array() {
            if !v.is_null() {
                let obj = alts
                    .iter()
                    .map(|a| self.resolve(a))
                    .find(|a| a["type"] == "object");
                if let Some(o) = obj {
                    self.check(o, v, at);
                }
            }
            return;
        }
        match v {
            serde_json::Value::Object(o) => {
                if let Some(props) = s["properties"].as_object() {
                    for k in o.keys() {
                        assert!(
                            props.contains_key(k),
                            "{at}.{k}: in the answer, not the spec"
                        );
                    }
                    for r in s["required"].as_array().into_iter().flatten() {
                        let r = r.as_str().unwrap();
                        assert!(
                            o.contains_key(r),
                            "{at}.{r}: required in the spec, not answered"
                        );
                    }
                    for (k, x) in o {
                        self.check(&props[k], x, &format!("{at}.{k}"));
                    }
                } else if s["additionalProperties"].is_object() {
                    for (k, x) in o {
                        self.check(&s["additionalProperties"], x, &format!("{at}.{k}"));
                    }
                }
            }
            serde_json::Value::Array(a) if s["items"].is_object() => {
                for x in a {
                    self.check(&s["items"], x, &format!("{at}[]"));
                }
            }
            _ => {}
        }
    }
}

/// The fields a JSON endpoint accepts, from serde's unknown-field error
/// ("unknown field `x`, expected one of `a`, `b`").
async fn accepted_fields(addr: SocketAddr, path: &str) -> std::collections::BTreeSet<String> {
    accepted_fields_in(addr, path, r#"{"zz_not_a_field": 1}"#).await
}

/// `accepted_fields` of the object holding `zz_not_a_field` in `body` (a
/// batch's query).
async fn accepted_fields_in(
    addr: SocketAddr,
    path: &str,
    body: &'static str,
) -> std::collections::BTreeSet<String> {
    let mut c = connect(addr).await.unwrap();
    let body = Some(Bytes::from_static(body.as_bytes()));
    let (_, _, b) = send_with(&mut c, path, body, &[]).await.unwrap();
    let text = String::from_utf8(b.to_vec()).unwrap();
    let msg = serde_json::from_str::<ErrorBody>(&text)
        .unwrap()
        .error
        .message;
    // serde: "expected one of `a`, `b`, `c`", or "expected `a` or `b`".
    let list = msg
        .split_once("expected ")
        .unwrap_or_else(|| panic!("{msg}"))
        .1;
    list.split('`')
        .skip(1)
        .step_by(2)
        .map(String::from)
        .collect()
}

#[test]
fn openapi_spec_matches_the_server() {
    let spec = Spec::load();
    assert_eq!(spec.0["openapi"], "3.1.0");
    // Every request example fits its schema (no unknown key, every required one).
    for (path, item) in spec.0["paths"].as_object().unwrap() {
        for (method, op) in item.as_object().unwrap() {
            let ex = &op["requestBody"]["content"]["application/json"]["example"];
            if !ex.is_null() {
                let at = format!("{method} {path} example");
                spec.check(spec.schema(path, method, None), ex, &at);
            }
        }
    }
    let (cfg, _files) = views_config(1);
    let addr = start(cfg, false);
    block_on(async {
        // Requests: the spec's properties = the fields the server accepts;
        // each required one is required.
        for (path, minimal) in [
            ("/v1/recommend", r#"{"history": [1000]}"#),
            ("/v1/score", r#"{"history": [1000], "ids": [1007]}"#),
            (
                "/v1/recommend_batch",
                r#"{"queries": [{"history": [1000]}]}"#,
            ),
            (
                "/v1/score_batch",
                r#"{"queries": [{"history": [1000], "ids": [1007]}]}"#,
            ),
        ] {
            let s = spec.schema(path, "post", None);
            let props: std::collections::BTreeSet<String> = s["properties"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
            assert_eq!(props, accepted_fields(addr, path).await, "{path}");
            assert_eq!(s["additionalProperties"], false, "{path}");
            let mut c = connect(addr).await.unwrap();
            let body = Some(Bytes::from(minimal));
            let (st, _, _) = send_with(&mut c, path, body, &[]).await.unwrap();
            assert_eq!(
                st,
                StatusCode::OK,
                "{path}: the spec's required fields alone"
            );
            for r in s["required"].as_array().unwrap() {
                let mut v: serde_json::Value = serde_json::from_str(minimal).unwrap();
                v.as_object_mut().unwrap().remove(r.as_str().unwrap());
                let (st, h, t) = post_to_with(addr, path, &v.to_string(), &[]).await;
                assert_eq!(st, StatusCode::BAD_REQUEST, "{path} without {r}");
                assert!(error_of(&h, &t).message.contains("missing field"), "{t}");
            }
        }
        // A batch's query: the same, one level down.
        for (path, minimal) in [
            ("/v1/recommend_batch", r#"{"history": [1000]}"#),
            ("/v1/score_batch", r#"{"history": [1000], "ids": [1007]}"#),
        ] {
            let s =
                spec.resolve(&spec.schema(path, "post", None)["properties"]["queries"]["items"]);
            let props: std::collections::BTreeSet<String> = s["properties"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
            let body = r#"{"queries": [{"zz_not_a_field": 1}]}"#;
            assert_eq!(props, accepted_fields_in(addr, path, body).await, "{path}");
            assert_eq!(s["additionalProperties"], false, "{path}");
            for r in s["required"].as_array().unwrap() {
                let mut v: serde_json::Value = serde_json::from_str(minimal).unwrap();
                v.as_object_mut().unwrap().remove(r.as_str().unwrap());
                let body = format!(r#"{{"queries": [{v}]}}"#);
                let (st, h, t) = post_to_with(addr, path, &body, &[]).await;
                assert_eq!(st, StatusCode::BAD_REQUEST, "{path} query without {r}");
                assert!(error_of(&h, &t).message.contains("missing field"), "{t}");
            }
        }
        // Answers: every key in the spec and every required one answered.
        let full = r#"{"history": [1000, 1007, 5], "weights": [1, 2, 3], "k": 3,
            "exclude_history": true, "include_ids": null, "exclude_ids": [1014], "sorted": true,
            "views": ["head", "even"]}"#;
        let answers = [
            (
                "/v1/recommend",
                "200",
                post_to_with(addr, "/v1/recommend", full, &[]).await,
            ),
            (
                "/v1/views",
                "200",
                (
                    StatusCode::OK,
                    Default::default(),
                    get_text(addr, "/v1/views").await,
                ),
            ),
            (
                "/v1/score",
                "200",
                post_score(
                    addr,
                    r#"{"history": [1000], "ids": [1007], "views": ["even", "head"]}"#,
                )
                .await,
            ),
            (
                "/v1/recommend",
                "400",
                post_to_with(addr, "/v1/recommend", "{", &[]).await,
            ),
            (
                "/v1/score",
                "400",
                post_to_with(addr, "/v1/score", r#"{"history": []}"#, &[]).await,
            ),
            (
                "/v1/recommend_batch",
                "200",
                post_to_with(
                    addr,
                    "/v1/recommend_batch",
                    r#"{"queries": [{"history": [1000, 1007], "weights": [1, 2]}, {"history": []}],
                        "k": 3, "exclude_history": true, "include_ids": null, "exclude_ids": [1014],
                        "sorted": true, "views": ["head", "even"]}"#,
                    &[],
                )
                .await,
            ),
            (
                "/v1/score_batch",
                "200",
                post_to_with(
                    addr,
                    "/v1/score_batch",
                    r#"{"queries": [{"history": [1000], "weights": [2], "ids": [1007]}],
                        "views": ["even"]}"#,
                    &[],
                )
                .await,
            ),
            (
                "/v1/recommend_batch",
                "400",
                post_to_with(
                    addr,
                    "/v1/recommend_batch",
                    r#"{"queries": [], "k": 99999}"#,
                    &[],
                )
                .await,
            ),
            (
                "/v1/score_batch",
                "400",
                post_to_with(addr, "/v1/score_batch", "[]", &[]).await,
            ),
        ];
        for (path, status, (st, _, text)) in answers {
            assert_eq!(st.as_str(), status, "{path}: {text}");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            let method = if path == "/v1/views" { "get" } else { "post" };
            spec.check(spec.schema(path, method, Some(status)), &v, path);
        }
        let v: serde_json::Value = serde_json::from_str(&get_text(addr, "/config").await).unwrap();
        spec.check(spec.schema("/config", "get", Some("200")), &v, "/config");
        // Every route in the spec answers (text ones: 200).
        for path in ["/health", "/ready", "/metrics"] {
            assert!(spec.0["paths"][path]["get"]["responses"]["200"].is_object());
            get_text(addr, path).await;
        }
        // Every route and method of the spec: checked above.
        let checked = [
            ("/v1/recommend", "post"),
            ("/v1/score", "post"),
            ("/v1/recommend_batch", "post"),
            ("/v1/score_batch", "post"),
            ("/config", "get"),
            ("/health", "get"),
            ("/ready", "get"),
            ("/metrics", "get"),
            ("/v1/views", "get"),
            // The write address: openapi_spec_matches_the_writer
            ("/v1/views/{name}", "put"),
            ("/v1/views/{name}", "patch"),
            ("/v1/views/{name}", "delete"),
            ("/v1/views/{name}", "get"),
        ];
        let mut in_spec = std::collections::BTreeSet::new();
        for (path, item) in spec.0["paths"].as_object().unwrap() {
            for method in item.as_object().unwrap().keys() {
                if ["get", "post", "put", "patch", "delete"].contains(&method.as_str()) {
                    in_spec.insert((path.as_str(), method.as_str()));
                }
            }
        }
        let listed: std::collections::BTreeSet<_> = checked.iter().copied().collect();
        assert_eq!(in_spec, listed);
    });
}

#[test]
fn openapi_spec_matches_the_writer() {
    let spec = Spec::load();
    let (mut cfg, d) = views_config(1);
    d.write("broken.view", "x\n");
    cfg.views.write_addr = "127.0.0.1:0".into();
    cfg.limits.max_view_body_bytes = 1024;
    let app = App::new(model(), cfg)
        .unwrap()
        .views_token(Some(b"t".to_vec()));
    let (_, w) = start_writer(&Arc::new(app.unwrap()));
    let auth = ("authorization", "Bearer t");
    let p = "/v1/views/{name}";
    block_on(async {
        // Request bodies: the spec's properties = the fields the writer
        // accepts (serde's unknown-field message); each required one required.
        for (method, minimal) in [
            (Method::PUT, r#"{"ids": [1000], "kind": "include"}"#),
            (Method::PATCH, "{}"),
        ] {
            let m = method.as_str().to_lowercase();
            let s = spec.schema(p, &m, None);
            assert_eq!(s["additionalProperties"], false, "{m}");
            let props: std::collections::BTreeSet<String> = s["properties"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
            let zz = Some(r#"{"zz_not_a_field": 1}"#);
            let (_, _, b) = call_json(w, method.clone(), "/v1/views/x1", zz, &[auth]).await;
            let msg = b["error"]["message"].as_str().unwrap();
            // "expected one of `a`, `b`, `c`" or "expected `a` or `b`"
            let accepted: std::collections::BTreeSet<String> = msg
                .split_once("expected ")
                .unwrap_or_else(|| panic!("{msg}"))
                .1
                .split('`')
                .skip(1)
                .step_by(2)
                .map(String::from)
                .collect();
            assert_eq!(props, accepted, "{m}");
            for r in s["required"].as_array().into_iter().flatten() {
                let mut v: serde_json::Value = serde_json::from_str(minimal).unwrap();
                v.as_object_mut().unwrap().remove(r.as_str().unwrap());
                let body = v.to_string();
                let (st, _, b) =
                    call_json(w, method.clone(), "/v1/views/x1", Some(&body), &[auth]).await;
                assert_eq!(st, StatusCode::BAD_REQUEST, "{m} without {r}");
                assert!(
                    b["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("missing field")
                );
            }
        }
        // Answers: each status in the spec's responses, each body its schema.
        let big = format!(r#"{{"ids": {:?}, "kind": "include"}}"#, vec![1000; 300]);
        // (method, view name, body, headers, status)
        type Call<'a> = (
            Method,
            &'a str,
            Option<&'a str>,
            &'a [(&'a str, &'a str)],
            u16,
        );
        let calls: [Call; 13] = [
            (
                Method::PUT,
                "x1",
                Some(r#"{"ids": [1000, 5], "kind": "include"}"#),
                &[auth],
                200,
            ),
            (
                Method::PATCH,
                "x1",
                Some(r#"{"add": [1007]}"#),
                &[auth],
                200,
            ),
            (Method::GET, "x1", None, &[auth], 200),
            (
                Method::PUT,
                "x1",
                Some(r#"{"ids": [], "kind": "both"}"#),
                &[auth],
                400,
            ),
            (Method::PUT, "x1", Some(&big), &[auth], 413),
            (
                Method::PATCH,
                "x1",
                Some(r#"{"add": [1], "remove": [1]}"#),
                &[auth],
                400,
            ),
            (Method::PATCH, "nope", Some("{}"), &[auth], 404),
            (
                Method::PATCH,
                "broken",
                Some(r#"{"add": [1]}"#),
                &[auth],
                503,
            ),
            (Method::GET, "nope", None, &[auth], 404),
            (Method::GET, "Bad", None, &[auth], 400),
            (Method::DELETE, "x1", None, &[], 401),
            (Method::DELETE, "x1", None, &[auth], 204),
            (Method::DELETE, "x1", None, &[auth], 404),
        ];
        for (method, name, body, h, want) in calls {
            let m = method.as_str().to_lowercase();
            let path = format!("/v1/views/{name}");
            let (st, _, b) = call_json(w, method, &path, body, h).await;
            assert_eq!(st.as_u16(), want, "{m} {path}: {b}");
            let status = st.as_str();
            let r = spec.resolve(&spec.0["paths"][p][&m]["responses"][status]);
            assert!(r.is_object(), "{m} {p} {status}: not in the spec");
            if want != 204 {
                spec.check(spec.schema(p, &m, Some(status)), &b, &format!("{m} {path}"));
            }
        }
        let (st, _, b) = call_json(w, Method::GET, "/v1/views", None, &[auth]).await;
        assert_eq!(st, StatusCode::OK);
        spec.check(
            spec.schema("/v1/views", "get", Some("200")),
            &b,
            "/v1/views (writer)",
        );
    });
}

#[test]
fn oversized_bodies_get_their_413_and_the_connection_keeps_serving() {
    // The server answers 413 at once and reads the rest of the body after
    // it: a client still sending gets the 413, not a reset (before: about
    // 1 run in 5 of edge_rejections), and the connection serves on.
    let mut cfg = config(1);
    cfg.limits.max_body_bytes = 4096;
    let addr = start(cfg, false);
    block_on(async {
        let mut c = connect(addr).await.unwrap();
        // About 4x the limit: well within the drain's cap (8x).
        let big = Bytes::from(format!(r#"{{"history": [{}1]}}"#, "1,".repeat(2 * 4096)));
        for i in 0..50 {
            let (status, h, b) = send_with(&mut c, "/v1/recommend", Some(big.clone()), &[])
                .await
                .unwrap_or_else(|e| panic!("round {i}: {e}"));
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "round {i}");
            let e = error_of(&h, std::str::from_utf8(&b).unwrap());
            assert_eq!(e.code, "body_too_large");
            let ok = Some(Bytes::from_static(br#"{"history": [1000]}"#));
            let (status, _, _) = send_with(&mut c, "/v1/recommend", ok, &[]).await.unwrap();
            assert_eq!(
                status,
                StatusCode::OK,
                "round {i}: same connection after a 413"
            );
        }
    });
}

#[test]
fn error_messages_are_cut_to_256_bytes_json_and_grpc() {
    let addr = start(config(1), false);
    let name = "v".repeat(100_000);
    block_on(async {
        let body = format!(r#"{{"history": [1000], "views": ["{name}"]}}"#);
        let (status, h, text) = post_with(addr, &body, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let e = error_of(&h, &text);
        assert_eq!(e.code, "unknown_view");
        assert!(
            e.message.len() <= 256 && e.message.ends_with("..."),
            "{}",
            e.message.len()
        );
        // gRPC: the message is a header; uncut, it would pass the client's
        // 16 KB limit and read as a protocol error, not INVALID_ARGUMENT.
        let q = RecommendRequest {
            history: vec![1000],
            views: vec![name],
            ..Default::default()
        };
        let e = grpc(addr).await.recommend(q).await.unwrap_err();
        assert_eq!(e.code(), Code::InvalidArgument, "{e:?}");
        assert_eq!(grpc_code(&e), "unknown_view");
        assert!(e.message().len() <= 256, "{}", e.message().len());
    });
}

/// A response's head (to its blank line), or what came before a close.
fn read_until_blank_line(s: &mut std::net::TcpStream) -> String {
    use std::io::Read;
    let mut buf = vec![];
    let mut b = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = s.read(&mut b).unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&b[..n]);
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn grpc_body_not_sent_in_time_is_cancelled_body_timeout() {
    use std::io::Write;
    let (addr, _stop, _h) = start_stoppable(timeouts(1, 0.3, 0.0, 5.0));
    // Over HTTP/1.1: the gRPC routes answer any protocol, so the deadline
    // must cover it too (h2 goes through the same route layer).
    let mut s = raw(addr);
    let head = "POST /similaripy.v1.Recommender/Recommend HTTP/1.1\r\nHost: t\r\n\
                content-type: application/grpc\r\nte: trailers\r\nx-request-id: slow-1\r\n\
                Content-Length: 100\r\n\r\n";
    write!(s, "{head}\0\0\0").unwrap();
    let t = std::time::Instant::now();
    let text = read_until_blank_line(&mut s).to_lowercase();
    let took = t.elapsed().as_secs_f64();
    assert!(text.starts_with("http/1.1 200"), "{text}");
    assert!(text.contains("grpc-status: 1\r\n"), "CANCELLED: {text}");
    assert!(text.contains("x-error-code: body_timeout"), "{text}");
    assert!(text.contains("x-request-id: slow-1"), "{text}");
    assert!((0.25..2.5).contains(&took), "{took}");
    let m = read_head(&mut get_raw(addr, "/metrics"));
    let want = BTreeMap::from([("body_timeout", 1)]);
    assert_eq!(errors_by_code(&m), want, "{m}");
}

#[test]
fn h2_settings_are_the_pinned_limits() {
    use std::io::{Read, Write};
    let addr = start(config(1), false);
    let mut s = raw(addr);
    // The client preface and an empty SETTINGS frame
    s.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0")
        .unwrap();
    // The server's first frame is its SETTINGS
    let mut head = [0u8; 9];
    s.read_exact(&mut head).unwrap();
    assert_eq!(head[3], 0x4, "not SETTINGS: {head:?}");
    let len = u32::from_be_bytes([0, head[0], head[1], head[2]]) as usize;
    let mut body = vec![0u8; len];
    s.read_exact(&mut body).unwrap();
    let settings: std::collections::BTreeMap<u16, u32> = body
        .chunks(6)
        .map(|c| {
            let id = u16::from_be_bytes([c[0], c[1]]);
            (id, u32::from_be_bytes([c[2], c[3], c[4], c[5]]))
        })
        .collect();
    assert_eq!(
        settings.get(&0x3),
        Some(&64),
        "MAX_CONCURRENT_STREAMS: {settings:?}"
    );
    assert_eq!(
        settings.get(&0x6),
        Some(&16384),
        "MAX_HEADER_LIST_SIZE: {settings:?}"
    );
}

#[test]
fn at_max_connections_a_new_one_waits_until_one_closes() {
    use std::io::Read;
    let mut cfg = timeouts(1, 10.0, 0.0, 5.0);
    cfg.limits.max_connections = 2;
    let (addr, _stop, _h) = start_stoppable(cfg);
    let first = raw(addr);
    let _second = raw(addr);
    let mut third = get_raw(addr, "/health");
    third
        .set_read_timeout(Some(std::time::Duration::from_millis(300)))
        .unwrap();
    let mut b = [0u8; 64];
    let e = third.read(&mut b).unwrap_err();
    assert!(
        matches!(
            e.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ),
        "answered at the cap: {e}"
    );
    drop(first);
    third
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    assert!(read_head(&mut third).starts_with("HTTP/1.1 200"));
}

#[test]
fn a_panicking_h2_stream_leaves_its_connection_serving() {
    use axum::body::Body;
    use axum::http::Request;
    use hyper_util::rt::{TokioExecutor, TokioIo};
    let addr = start(config(1), true);
    block_on(async {
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (mut send, conn) =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(tcp))
                .await
                .unwrap();
        tokio::spawn(conn);
        let get = |path: &str| Request::get(path).body(Body::empty()).unwrap();
        // The stream is reset; the connection lives
        assert!(send.send_request(get("/panic")).await.is_err());
        let r = send.send_request(get("/health")).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        // gRPC on the same thread still answers
        let q = RecommendRequest {
            history: vec![1000, 1007],
            ..Default::default()
        };
        assert!(!ask(&mut grpc(addr).await, q).await.0.is_empty());
    });
}
