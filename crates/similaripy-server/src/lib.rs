//! The server (experimental; released as its own artifact, `server-v*` tags):
//! `POST /v1/recommend`, `/v1/score`, `/v1/recommend_batch` and
//! `/v1/score_batch` (JSON), gRPC `similaripy.v1.Recommender/Recommend`,
//! `/Score`, `/RecommendBatch` and `/ScoreBatch` (proto/; the JSON
//! endpoints' OpenAPI spec: openapi.json), `GET /v1/views`, `GET /metrics`,
//! `GET /health` (liveness: always ok), `GET /ready` (readiness: 503 once
//! draining), `GET /config` (the resolved [`Config`]), all on one port and N
//! threads, each a single-threaded tokio runtime with its own `Worker`. An
//! acceptor hands connections round-robin to the threads (with keep-alive a
//! connection stays on its thread for life; HTTP/1.1 or h2c by the client's
//! preface); a request runs to completion on the thread that read it, its
//! `Worker` used synchronously from a `thread_local`. JSON and gRPC run the
//! same `App::run`: same limits, cut and answers. Named views: a request's
//! `views`, ANDed; the model and its views are one serving state behind one
//! swappable pointer. A request's defaults are Python's (`k` 10, `sorted`
//! true, `exclude_history` true), never a deployment's. Hardening: header-read timeouts,
//! graceful shutdown (`serve`'s `shutdown`). A writer (`views.write_addr`)
//! also serves the view writes on that address, on a thread of its own
//! (`serve`'s `writes`; the `SIMILARIPY_VIEWS_TOKEN` token).

use std::cell::{Cell, RefCell};
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::net::TcpListener;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release,
};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::time::{Duration, Instant, SystemTime};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use http_body_util::BodyExt;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use serde::{Deserialize, Serialize};
use similaripy_core::serving::ViewTable;
use similaripy_core::serving::{MAX_VIEWS, Model, Request, ScoreRequest, Stats, Worker};
use similaripy_core::{Error, Reason};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub use config::Config;
use config::{HistoryPolicy, secs};
pub use metrics::mark_start;

use metrics::{Counter, Endpoint, Transport};

pub mod client;
pub mod config;
pub mod log;
mod metrics;
pub mod view_file;
mod views;
mod writes;

/// The gRPC messages, client and server (build.rs, from proto/).
pub mod pb {
    tonic::include_proto!("similaripy.v1");
}

/// `limits.max_body_bytes`' default: request bodies over it are rejected
/// (JSON 413, gRPC OUT_OF_RANGE).
pub const BODY_LIMIT: usize = 1 << 20;

/// HTTP/2 streams per connection (hyper's default: 200). Each may hold a
/// body of up to `limits.max_body_bytes`, so 64 MB per connection by
/// default; 64 = loadgen's default callers sharing one channel.
const H2_MAX_STREAMS: u32 = 64;

/// Error messages are cut to this many bytes: they may echo client input (a
/// view name, a JSON field), and gRPC's travels in a header (clients'
/// default header limit: 16 KB).
const MAX_MESSAGE: usize = 256;

/// A weight over this in magnitude is rejected (`bad_weights`): finite, but
/// a few of them overflow f32 sums to inf / NaN scores.
// ponytail: a sanity bound, not a proof: 1000 weights of 1e30 times
// similarities over ~3e5 still overflow; nobody weights an event 1e30.
const MAX_WEIGHT: f32 = 1e30;

/// The warm-up's history length and `k` (at most), and its score ids (at
/// most): fixed, not the limits (LB9).
const WARM_HISTORY: usize = 1000;
const WARM_SCORE_IDS: usize = 10_000;

/// The request id's header (HTTP) and metadata key (gRPC).
const X_REQUEST_ID: &str = "x-request-id";

/// A gRPC call's deadline header (`Stamp`).
const GRPC_TIMEOUT: HeaderName = HeaderName::from_static("grpc-timeout");

/// gRPC's metadata key for an error's `Code` (JSON: `error.code`).
const X_ERROR_CODE: &str = "x-error-code";

/// Why a request has no answer: JSON `error.code`, gRPC `x-error-code`
/// The strings are a contract: new ones may come, none change. A new one
/// goes last, and into `Code::ALL` (`errors_total{code}`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Code {
    /// Not valid JSON, an unknown or missing field, a wrong type.
    BadJson,
    /// The body couldn't be read (not its size, not its time).
    BadBody,
    KOverMax,
    /// A score request with more `ids` than `limits.max_score_ids`.
    ScoreIdsOverMax,
    /// A batch with more queries than `limits.max_batch`.
    BatchOverMax,
    /// Over `max_history_ids` under `history_policy = reject`.
    HistoryIdsOverMax,
    UnknownView,
    /// More than `MAX_VIEWS` names in a request's `views`.
    TooManyViews,
    /// Weights the core refuses (`Reason::Weights`: length, finite; test
    /// `edge_rejections`; recommend and score); a cut history's weights of
    /// the wrong length are rejected at the edge.
    BadWeights,
    /// A finite weight over `MAX_WEIGHT` in magnitude: the server's own
    /// limit (sums would overflow), not one Python has.
    WeightOverMax,
    BodyTimeout,
    BodyTooLarge,
    Internal,
    /// No such route on this address.
    NotFound,
    /// The write address: no token, or not the one set.
    Unauthorized,
    /// A view name outside the one rule (`Reason::ViewName`).
    BadViewName,
    /// A view kind other than include / exclude.
    BadViewKind,
    /// An id in both `add` and `remove`; a view at the last `version`.
    BadViewUpdate,
    /// A new view name past `views.max_views`.
    ViewsOverMax,
    /// Another view write is running (one at a time).
    WriteBusy,
    /// The views store failed; nothing changed.
    StoreError,
    /// gRPC: the call's `grpc-timeout` ran out before its turn (not
    /// computed: its client already gave up).
    DeadlineExceeded,
}

impl Code {
    /// Every code, in declaration order (`ALL[c as usize] == c`): a new
    /// code goes last, here too (`metrics::CODES` + 1).
    const ALL: [Code; metrics::CODES] = [
        Code::BadJson,
        Code::BadBody,
        Code::KOverMax,
        Code::ScoreIdsOverMax,
        Code::BatchOverMax,
        Code::HistoryIdsOverMax,
        Code::UnknownView,
        Code::TooManyViews,
        Code::BadWeights,
        Code::WeightOverMax,
        Code::BodyTimeout,
        Code::BodyTooLarge,
        Code::Internal,
        Code::NotFound,
        Code::Unauthorized,
        Code::BadViewName,
        Code::BadViewKind,
        Code::BadViewUpdate,
        Code::ViewsOverMax,
        Code::WriteBusy,
        Code::StoreError,
        Code::DeadlineExceeded,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Code::BadJson => "bad_json",
            Code::BadBody => "bad_body",
            Code::KOverMax => "k_over_max",
            Code::ScoreIdsOverMax => "score_ids_over_max",
            Code::BatchOverMax => "batch_over_max",
            Code::HistoryIdsOverMax => "history_ids_over_max",
            Code::UnknownView => "unknown_view",
            Code::TooManyViews => "too_many_views",
            Code::BadWeights => "bad_weights",
            Code::WeightOverMax => "weight_over_max",
            Code::BodyTimeout => "body_timeout",
            Code::BodyTooLarge => "body_too_large",
            Code::Internal => "internal",
            Code::NotFound => "not_found",
            Code::Unauthorized => "unauthorized",
            Code::BadViewName => "bad_view_name",
            Code::BadViewKind => "bad_view_kind",
            Code::BadViewUpdate => "bad_view_update",
            Code::ViewsOverMax => "views_over_max",
            Code::WriteBusy => "write_busy",
            Code::StoreError => "store_error",
            Code::DeadlineExceeded => "deadline_exceeded",
        }
    }

    fn http(self) -> StatusCode {
        match self {
            Code::BodyTimeout => StatusCode::REQUEST_TIMEOUT,
            Code::BodyTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Code::Internal => StatusCode::INTERNAL_SERVER_ERROR,
            Code::NotFound => StatusCode::NOT_FOUND,
            Code::Unauthorized => StatusCode::UNAUTHORIZED,
            Code::ViewsOverMax | Code::WriteBusy => StatusCode::CONFLICT,
            Code::StoreError => StatusCode::SERVICE_UNAVAILABLE,
            Code::DeadlineExceeded => StatusCode::GATEWAY_TIMEOUT,
            _ => StatusCode::BAD_REQUEST,
        }
    }

    fn grpc(self) -> tonic::Code {
        match self {
            Code::BodyTooLarge => tonic::Code::OutOfRange,
            // As tonic's own server timeout
            Code::BodyTimeout => tonic::Code::Cancelled,
            Code::Internal => tonic::Code::Internal,
            Code::DeadlineExceeded => tonic::Code::DeadlineExceeded,
            _ => tonic::Code::InvalidArgument,
        }
    }
}

/// A request with no answer: its `Code` and a message for people.
struct Fail(Code, String);

impl From<Error> for Fail {
    /// The core's kinds a request can meet as their client codes; anything
    /// else is a server error (`internal`, logged).
    fn from(e: Error) -> Self {
        let code = match &e {
            Error::Request(Reason::Weights, _) => Code::BadWeights,
            Error::Request(Reason::TooManyViews, _) => Code::TooManyViews,
            Error::Request(Reason::UnknownView, _) => Code::UnknownView,
            Error::Request(Reason::ViewName, _) => Code::BadViewName,
            Error::Request(Reason::ViewKind, _) => Code::BadViewKind,
            Error::Request(Reason::ViewUpdate, _) => Code::BadViewUpdate,
            _ => Code::Internal,
        };
        Fail(code, e.to_string())
    }
}

/// Now, Unix seconds as f64 bits (an `AtomicU64` timestamp).
fn now_bits() -> u64 {
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    now.as_secs_f64().to_bits()
}

/// `message` cut to `MAX_MESSAGE` bytes (at a char boundary), "..." marking a cut.
fn short(mut message: String) -> String {
    if message.len() > MAX_MESSAGE {
        let mut end = MAX_MESSAGE - 3;
        while !message.is_char_boundary(end) {
            end -= 1;
        }
        message.truncate(end);
        message.push_str("...");
    }
    message
}

impl Fail {
    /// The message prefixed with the batch query it is about.
    fn at(self, u: usize) -> Self {
        Fail(self.0, format!("queries[{u}]: {}", self.1))
    }

    /// `{"error": {"code", "message", "request_id"}}` with the code's status.
    fn json(self, app: &App, request_id: &str) -> Response {
        let status = self.0.http();
        self.json_as(app, status, request_id)
    }

    /// `json` with another status (the write address: `unknown_view` 404).
    fn json_as(self, app: &App, status: StatusCode, request_id: &str) -> Response {
        self.sent(app, request_id);
        let Fail(code, message) = self;
        let message = short(message);
        let body = serde_json::json!({
            "error": {"code": code.as_str(), "message": message, "request_id": request_id}
        });
        json(status, &body)
    }

    /// The code's status, the message, `x-error-code` in the metadata.
    fn grpc(self, app: &App, request_id: &str) -> tonic::Status {
        self.sent(app, request_id);
        let Fail(code, message) = self;
        let mut s = tonic::Status::new(code.grpc(), short(message));
        s.metadata_mut().insert(
            X_ERROR_CODE,
            tonic::metadata::AsciiMetadataValue::from_static(code.as_str()),
        );
        s
    }

    /// Every error sent is counted (`errors_total{code}`, this thread's);
    /// server errors (a 500, the store's 503) also logged, client errors
    /// only counted.
    fn sent(&self, app: &App, request_id: &str) {
        app.thread_metrics().error(self.0 as usize);
        if matches!(self.0, Code::Internal | Code::StoreError) {
            let code = self.0.as_str();
            log::error(format_args!("request {request_id}: {code}: {}", self.1));
        }
    }
}

/// What is served: the model and its named views (the core's table over
/// it: one unit, a model swap installs both) and each name's side data.
/// Replaced whole by `App::install` when the model or the set of names
/// changes; a view change goes through the table (one pointer swap).
struct Served {
    model: Model,
    table: Arc<ViewTable>,
    sides: Arc<views::Sides>,
}

/// What every thread shares: the config, the metrics, the serving state.
pub struct App {
    cfg: Config,
    block: usize,
    /// The model's `n_recommendable` at start: `block` was resolved from it.
    n_recommendable: usize,
    metrics: Box<[metrics::Thread]>,
    /// The serving state. Each thread keeps an `Arc` of it and loads
    /// `version` once per request (one atomic load, no lock); after a
    /// `swap` its next request takes the new one, in-flight requests keep
    /// theirs.
    // ponytail: an idle thread holds the old state until its next request;
    // 1.1's hot swap nudges idle threads if an old model must be freed.
    state: Mutex<Arc<Served>>,
    version: AtomicU64,
    /// The views store (None: no `views.path`, views in memory only).
    store: Option<views::Store>,
    /// Held through a whole swap or check, never by a serving thread: one
    /// at a time, so a check fills the table it then serves, never an
    /// older one. Holds what the last check saw of the store.
    reader: tokio::sync::Mutex<views::Reader>,
    /// Checks that installed or removed a view, the last one (Unix seconds
    /// as f64 bits, 0 = none).
    reloads: AtomicU64,
    last_reload: AtomicU64,
    /// The last check that listed the store (Unix seconds as f64 bits, 0 =
    /// none).
    last_check: AtomicU64,
    /// Open connections on `server.addr` (`Slot`s alive), and accepted
    /// since start (the acceptor's alone).
    connections: Arc<AtomicUsize>,
    accepted: AtomicU64,
    /// `log.access`: the slowest calls' threshold in seconds, None = off.
    access_min: Option<f64>,
    /// Set by `serve` on shutdown: `/ready` answers 503, the views thread
    /// stops.
    draining: AtomicBool,
    stop: tokio::sync::watch::Sender<bool>,
    /// `SIMILARIPY_VIEWS_TOKEN` (`views_token`): every call on the write
    /// address needs it as `Authorization: Bearer`; None = no check.
    token: Option<Box<[u8]>>,
    /// One view write at a time (`write_busy` for the next, before its body).
    write_slot: Semaphore,
}

impl App {
    /// The app serving `model` with the views in `cfg.views.path` (read
    /// here: a store that doesn't list is an error; a bad view file is
    /// listed with its error, logged by `describe_views`). Not from inside
    /// a tokio runtime: the first check runs on a runtime of its own.
    pub fn new(model: Model, mut cfg: Config) -> Result<Self, String> {
        cfg.model.fill_name();
        cfg.check_timeouts()?;
        cfg.check_limits()?;
        let cfg_access_min = cfg.log.access.then_some(cfg.log.access_min_ms / 1000.0);
        if !cfg.views.write_addr.is_empty() && cfg.views.path.as_os_str().is_empty() {
            return Err("views.write_addr needs views.path: the store it writes".into());
        }
        let block = cfg
            .server
            .block_size
            .resolve(model.n_recommendable(), cfg.server.threads);
        // One per server thread, then the write address's (`THREAD` there).
        let metrics = (0..=cfg.server.threads)
            .map(|_| Default::default())
            .collect();
        let store = match cfg.views.path.as_os_str().is_empty() {
            true => None,
            false => Some(views::open(&cfg.views.path)?),
        };
        let table = Arc::new(ViewTable::new(&model));
        let mut reader = views::Reader::default();
        let mut sides = views::Sides::new();
        if let Some(store) = &store {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            if !cfg.views.write_addr.is_empty() {
                let stale = secs(cfg.timeouts.view_write);
                for line in rt.block_on(views::ready_to_write(store, stale))? {
                    log::warning(line);
                }
            }
            let threads = cfg.server.threads;
            let check = views::check(store, &cfg.views, &table, &mut sides, &mut reader, threads);
            // The views themselves: `describe_views`, after the config.
            let lines = rt.block_on(check)?.lines;
            // More views than the limit: a config to fix (delete views on
            // the writer first, or raise it), not views to drop by name.
            let past = reader.past_max();
            if past > 0 {
                let (max, n) = (cfg.views.max_views, cfg.views.max_views + past);
                return Err(format!(
                    "views.path holds {n} views, views.max_views = {max}: delete views (on the \
                     writer, with the old limit) or raise views.max_views"
                ));
            }
            for (level, line) in lines {
                if !line.starts_with("view ") {
                    log::line(level, line);
                }
            }
        }
        let checked = match store {
            Some(_) => now_bits(),
            None => 0,
        };
        Ok(Self {
            n_recommendable: model.n_recommendable(),
            state: Mutex::new(Arc::new(Served {
                model,
                table,
                sides: Arc::new(sides),
            })),
            cfg,
            block,
            metrics,
            version: AtomicU64::new(0),
            store,
            reader: tokio::sync::Mutex::new(reader),
            reloads: AtomicU64::new(0),
            last_reload: AtomicU64::new(0),
            last_check: AtomicU64::new(checked),
            connections: Arc::default(),
            accepted: AtomicU64::new(0),
            access_min: cfg_access_min,
            draining: AtomicBool::new(false),
            stop: tokio::sync::watch::channel(false).0,
            token: None,
            write_slot: Semaphore::new(1),
        })
    }

    /// The write address's token (main: `SIMILARIPY_VIEWS_TOKEN`). One
    /// trailing `\n` or `\r\n` is dropped (a secret file written with
    /// `echo`); empty (a secret that didn't arrive must not open the writer)
    /// or a byte a header can't carry (never matched: every call 401) is an
    /// error. The message never shows the token.
    pub fn views_token(mut self, token: Option<Vec<u8>>) -> Result<Self, String> {
        let Some(mut t) = token else {
            self.token = None;
            return Ok(self);
        };
        if t.ends_with(b"\n") {
            t.pop();
            if t.ends_with(b"\r") {
                t.pop();
            }
        }
        if t.is_empty() {
            return Err("SIMILARIPY_VIEWS_TOKEN is set but empty".into());
        }
        if let Some(i) = t.iter().position(|b| !b.is_ascii_graphic()) {
            return Err(format!(
                "SIMILARIPY_VIEWS_TOKEN: byte {} is not printable ASCII (a space, a control \
                 character or non-ASCII): a token travels in an HTTP header",
                i + 1
            ));
        }
        self.token = Some(t.into_boxed_slice());
        Ok(self)
    }

    /// Serves `model` with the store's views, every one read again over it
    /// (a mask is per model), from each thread's next request on (1.1's
    /// model hot swap calls this); the names' counters are kept. An error
    /// leaves the served state as it was.
    // ponytail: the workers' block size was resolved from the first model's
    // n_recommendable: another count is refused, not re-resolved (1.1's hot
    // swap re-resolves it per worker if models of other sizes must swap).
    pub async fn swap(&self, model: Model) -> Result<(), String> {
        if model.n_recommendable() != self.n_recommendable {
            return Err(format!(
                "recommendable ids {} != {} at start: restart to serve it",
                model.n_recommendable(),
                self.n_recommendable
            ));
        }
        let mut reader = self.reader.lock().await;
        let table = Arc::new(ViewTable::new(&model));
        let mut sides = (*self.state().sides).clone();
        if let Some(store) = &self.store {
            let held = reader.forget();
            let threads = self.cfg.server.threads;
            let check = views::check(
                store,
                &self.cfg.views,
                &table,
                &mut sides,
                &mut reader,
                threads,
            );
            if let Err(e) = check.await {
                // The served table still matches what was held.
                reader.remember(held);
                return Err(e);
            }
            self.last_check.store(now_bits(), Relaxed);
        }
        self.install(Served {
            model,
            table,
            sides: Arc::new(sides),
        });
        Ok(())
    }

    /// Checks the store over the served model: installs new and changed
    /// views, removes those gone two checks in a row, from each thread's
    /// next request on; one whose file fails keeps what it served (logged
    /// and counted once per change, its `error` in `GET /v1/views`); a store
    /// that doesn't list keeps every view (logged once). True if a view was
    /// installed or removed (a failed read alone: false, not counted as a
    /// reload).
    pub async fn reload_views(&self) -> bool {
        let Some(store) = &self.store else {
            return false;
        };
        let mut reader = self.reader.lock().await;
        // Under `reader`: no swap can serve another model before ours lands.
        let s = self.state();
        let mut sides = (*s.sides).clone();
        let threads = self.cfg.server.threads;
        let r = views::check(
            store,
            &self.cfg.views,
            &s.table,
            &mut sides,
            &mut reader,
            threads,
        )
        .await;
        let r = match r {
            Ok(r) => {
                self.last_check.store(now_bits(), Relaxed);
                if std::mem::replace(&mut reader.failed, false) {
                    log::info("reload: views.path lists again");
                }
                r
            }
            Err(e) => {
                if !std::mem::replace(&mut reader.failed, true) {
                    log::error(format_args!("reload: {e} (keeping every view)"));
                }
                return false;
            }
        };
        self.keep_sides(&s, sides);
        if r.changed {
            self.last_reload.store(now_bits(), Relaxed);
            self.reloads.fetch_add(1, Relaxed);
        }
        for (level, line) in r.lines {
            log::line(level, format_args!("reload: {line}"));
        }
        r.changed
    }

    /// `sides` served with `s`'s model and table if its names changed (a
    /// view added or removed; a view's change alone is the table's).
    fn keep_sides(&self, s: &Served, sides: views::Sides) {
        if !sides.keys().eq(s.sides.keys()) {
            self.install(Served {
                model: s.model.clone(),
                table: s.table.clone(),
                sides: Arc::new(sides),
            });
        }
    }

    /// `s` served from each thread's next request on.
    fn install(&self, s: Served) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *state = Arc::new(s);
        // Under the lock: a thread that sees this version gets this state
        // (or a newer one).
        self.version.fetch_add(1, Release);
    }

    /// The current state (a lock: start-up, scrapes, a thread after a swap).
    fn state(&self) -> Arc<Served> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The start-up log's view lines (none without views).
    pub fn describe_views(&self) -> Vec<(log::Level, String)> {
        let s = self.state();
        views::describe(&s.table, &s.sides, s.model.n_kept())
    }

    /// The column block size every worker resolved (`Worker::new` with the
    /// same model, setting and thread count), 0 = one block.
    pub fn block(&self) -> usize {
        self.block
    }

    /// The calling thread's metrics (a server thread's, or the write
    /// address's), as `serve` / `serve_writes` set `THREAD`. A router run
    /// outside them writes thread 0's slot: two writers there can lose counts.
    fn thread_metrics(&self) -> &metrics::Thread {
        &self.metrics[THREAD.get()]
    }

    /// One call on this thread: `f` gets its context (`Ctx`), the request's
    /// named `views` (at most `MAX_VIEWS`) resolved once, from one picture
    /// of the table: every query of a batch sees the same views.
    fn with_call<T>(
        &self,
        views: &[String],
        f: impl FnOnce(&mut Ctx) -> Result<T, Fail>,
    ) -> Result<T, Fail> {
        if views.len() > MAX_VIEWS {
            let n = views.len();
            return Err(Fail(
                Code::TooManyViews,
                format!("{n} views > {MAX_VIEWS} per request"),
            ));
        }
        LOCAL.with_borrow_mut(|l| {
            let l = l.as_mut().expect("a request on a server thread");
            // The version first, then the state (as new or newer)
            let v = self.version.load(Acquire);
            if v != l.version {
                l.state = self.state();
                l.version = v;
            }
            let Local {
                worker,
                base,
                ids,
                scores,
                state,
                ..
            } = l;
            // A name not in the folder, or a view that failed to load.
            // A name not in the table: never loaded (its error) or unknown.
            let unknown = |name: &str| {
                let e = match state.sides.get(name).and_then(|s| s.error()) {
                    Some(e) => format!("view {name:?} is not loaded: {e}"),
                    None => format!("unknown view {name:?} (GET /v1/views lists them)"),
                };
                Fail(Code::UnknownView, e)
            };
            // One picture of the views for the call (a pointer load), only
            // when it names some (gate window #2: c10 without views +2% CPU
            // with the load); on the stack: no allocation.
            let picture;
            let mut extra = [&state.model; MAX_VIEWS];
            if !views.is_empty() {
                picture = state.table.load();
                for (slot, name) in extra.iter_mut().zip(views) {
                    match picture.get(name) {
                        Some(v) => *slot = v.model(),
                        None => return Err(unknown(name)),
                    }
                }
            }
            let mut c = Ctx {
                worker,
                base: *base,
                ids,
                scores,
                state,
                views: &extra[..views.len()],
            };
            f(&mut c)
        })
    }

    /// One history (whole, with its weights) through the edge checks, the
    /// history cap and the worker (`call`, given the kept ids and weights,
    /// the call's views and the cleared outputs) over the served model: the answer in
    /// `c.ids` / `c.scores`, its history numbers returned. The worker's time
    /// is added to `spent` whenever it ran (a refused history too: the
    /// compute histogram counts worker calls).
    #[allow(clippy::too_many_arguments)]
    fn query(
        &self,
        m: &metrics::Thread,
        c: &mut Ctx,
        history: &[i64],
        weights: Option<&[f32]>,
        views: &[String],
        call: impl FnOnce(
            &mut Worker,
            &Model,
            &[&Model],
            Cut,
            &mut Vec<i64>,
            &mut Vec<f32>,
        ) -> Result<(), Error>,
        spent: &mut Option<Duration>,
    ) -> Result<History, Fail> {
        let limits = &self.cfg.limits;
        let n = history.len();
        let cut = limits.history_cut(n);
        let kept = limits.history_kept(n);
        if cut > 0 {
            if limits.history_policy == HistoryPolicy::Reject {
                return Err(Fail(
                    Code::HistoryIdsOverMax,
                    format!(
                        "{n} history ids > max_history_ids = {}",
                        limits.max_history_ids
                    ),
                ));
            }
            m.truncated();
        }
        // Weights of another length aren't cut: the worker rejects them,
        // unless they match the kept ids (it can't see the cut): here.
        if let Some(w) = weights
            && cut > 0
            && w.len() != n
        {
            let e = format!("len(weights) = {} != len(history) = {n}", w.len());
            return Err(Fail(Code::BadWeights, e));
        }
        // Finite only: the worker rejects inf / NaN with its own message
        let huge = |w: &&f32| w.is_finite() && w.abs() > MAX_WEIGHT;
        if let Some(w) = weights.and_then(|w| w.iter().find(huge)) {
            let e = format!("weight {w:e}: |weight| over {MAX_WEIGHT:e}");
            return Err(Fail(Code::WeightOverMax, e));
        }
        // Weights of another length go whole to the worker (it rejects
        // them); only a cut history's (checked above) are sliced.
        let kept = Cut {
            weights: weights.map(|w| if cut > 0 { &w[kept.clone()] } else { w }),
            ids: &history[kept],
        };
        c.ids.clear();
        c.scores.clear();
        let model = &c.state.model;
        let before = c.worker.stats();
        let t = Instant::now();
        let r = call(
            &mut *c.worker,
            model,
            c.views,
            kept,
            &mut *c.ids,
            &mut *c.scores,
        );
        *spent = Some(spent.unwrap_or_default() + t.elapsed());
        let stats = c.worker.stats();
        m.set_stats(stats.since(c.base));
        // This query's counts: the worker's counters, before vs after.
        let d = stats.since(before);
        let history = History {
            given: n as u64,
            truncated: cut as u64,
            unknown: d.ids - d.known_ids,
        };
        r?;
        let t = THREAD.get();
        // ponytail: a view put before the check installs its name's side
        // data is not counted (one check's window).
        for name in views {
            if let Some(s) = c.state.sides.get(name) {
                s.served[t].add();
            }
        }
        Ok(history)
    }

    /// `log.access`: the call started at `t` (its outcome `r`), when at
    /// least `log.access_min_ms` slow. Off: one branch.
    #[inline]
    fn access<R>(&self, t: Instant, id: &str, e: Endpoint, p: Transport, r: &Result<R, Fail>) {
        if let Some(min) = self.access_min {
            let s = t.elapsed().as_secs_f64();
            if s >= min {
                let code = match r {
                    Ok(_) => "ok",
                    Err(f) => f.0.as_str(),
                };
                let (e, p) = (
                    metrics::ENDPOINTS[e as usize],
                    metrics::TRANSPORTS[p as usize],
                );
                log::access(id, e, p, code, s);
            }
        }
    }

    /// `q.k` within `limits.max_k`.
    fn check_k(&self, k: usize) -> Result<(), Fail> {
        let max = self.cfg.limits.max_k;
        within(k, max, Code::KOverMax, "max_k", format_args!("k = {k}"))
    }

    /// A score request's ids within `limits.max_score_ids` (never cut).
    fn check_ids(&self, n: usize) -> Result<(), Fail> {
        let max = self.cfg.limits.max_score_ids;
        within(
            n,
            max,
            Code::ScoreIdsOverMax,
            "max_score_ids",
            format_args!("{n} ids"),
        )
    }

    /// A batch's queries within `limits.max_batch`.
    fn check_batch(&self, n: usize) -> Result<(), Fail> {
        let max = self.cfg.limits.max_batch;
        within(
            n,
            max,
            Code::BatchOverMax,
            "max_batch",
            format_args!("{n} queries"),
        )
    }

    /// The exclude list a recommend with `q`'s options sends the worker for
    /// a history of `n` ids: its cut ids, on either side of the kept ones
    /// (still excluded under `exclude_history`, the policy keeping one end),
    /// and `exclude`; None when nothing is cut (no allocation).
    fn cut_exclude(&self, q: &Request, n: usize, exclude: Option<&[i64]>) -> Option<Vec<i64>> {
        let limits = &self.cfg.limits;
        let cut = limits.history_cut(n);
        let keeps = limits.history_policy != HistoryPolicy::Reject;
        (cut > 0 && q.exclude_history && keeps).then(|| {
            let kept = limits.history_kept(n);
            [
                &q.history[..kept.start],
                &q.history[kept.end..],
                exclude.unwrap_or_default(),
            ]
            .concat()
        })
    }

    /// One query (recommend, score): `query` with `call` over `history`,
    /// the worker's time recorded under `e`, the answer through `encode`.
    #[allow(clippy::too_many_arguments)]
    fn single<T>(
        &self,
        m: &metrics::Thread,
        p: Transport,
        e: Endpoint,
        history: &[i64],
        weights: Option<&[f32]>,
        views: &[String],
        call: impl FnOnce(
            &mut Worker,
            &Model,
            &[&Model],
            Cut,
            &mut Vec<i64>,
            &mut Vec<f32>,
        ) -> Result<(), Error>,
        encode: impl FnOnce(&Answer) -> T,
    ) -> Result<T, Fail> {
        self.with_call(views, |c| {
            let mut spent = None;
            let r = self.query(m, c, history, weights, views, call, &mut spent);
            let compute = spent.unwrap_or_default();
            if spent.is_some() {
                m.compute[e as usize][p as usize].record(compute);
            }
            let history = r?;
            if matches!(e, Endpoint::Recommend) && c.ids.is_empty() {
                m.empty();
            }
            Ok(encode(&Answer {
                ids: &c.ids[..],
                scores: &c.scores[..],
                views,
                history,
                compute,
            }))
        })
    }

    /// A batch's `n` queries in order on this thread, one picture of the
    /// views (`one(c, u, spent)` runs query u through `query` and hands its
    /// answer out), the queries' summed worker time recorded under `e` and
    /// returned. One bad query fails the call (its message names it).
    fn batch(
        &self,
        m: &metrics::Thread,
        p: Transport,
        e: Endpoint,
        views: &[String],
        n: usize,
        mut one: impl FnMut(&mut Ctx, usize, &mut Option<Duration>) -> Result<(), Fail>,
    ) -> Result<Duration, Fail> {
        self.with_call(views, |c| {
            let mut spent = None;
            let r = (0..n).try_for_each(|u| one(c, u, &mut spent).map_err(|f| f.at(u)));
            if let Some(d) = spent {
                m.compute[e as usize][p as usize].record(d);
            }
            r.map(|()| spent.unwrap_or_default())
        })
    }

    /// `q` (the whole history): `k` checked, then `query` with
    /// `Worker::recommend`; cut ids are still seen (excluded with the
    /// request's own: an allocation only for a cut history).
    fn recommend<T>(
        &self,
        m: &metrics::Thread,
        p: Transport,
        q: &Request,
        views: &[String],
        encode: impl FnOnce(&Answer) -> T,
    ) -> Result<T, Fail> {
        self.check_k(q.k)?;
        // Built before `query` (outside the compute timer, as score's):
        // `query` cuts the same ids (`Limits::history_kept`).
        let exclude = self.cut_exclude(q, q.history.len(), q.exclude_ids);
        let call = recommend_call(q, exclude.as_deref().or(q.exclude_ids));
        let e = Endpoint::Recommend;
        self.single(m, p, e, q.history, q.weights, views, call, encode)
    }

    /// The scores of `ids` (at most `limits.max_score_ids`) for a history:
    /// `query` with `Worker::score`.
    #[allow(clippy::too_many_arguments)]
    fn score<T>(
        &self,
        m: &metrics::Thread,
        p: Transport,
        history: &[i64],
        weights: Option<&[f32]>,
        items: &[i64],
        views: &[String],
        encode: impl FnOnce(&Answer) -> T,
    ) -> Result<T, Fail> {
        self.check_ids(items.len())?;
        let call = score_call(items);
        self.single(m, p, Endpoint::Score, history, weights, views, call, encode)
    }

    /// Many histories with `q`'s options (its `history` / `weights` unused):
    /// the batch size and `k` checked, then each query through the single
    /// call's path (`batch`; its include_ids / exclude_ids per query, as a
    /// single call's: no mask of the whole catalog; query u's answer = the
    /// single call's, bit for bit), `each` getting its answer.
    fn recommend_batch(
        &self,
        m: &metrics::Thread,
        p: Transport,
        q: &Request,
        queries: &[(&[i64], Option<&[f32]>)],
        views: &[String],
        mut each: impl FnMut(&[i64], &[f32], History),
    ) -> Result<Duration, Fail> {
        self.check_batch(queries.len())?;
        self.check_k(q.k)?;
        // ponytail: a large shared include_ids is set per query (O(len) each);
        // one masked model per batch wins only for a big include_ids x many
        // queries: add it (by size) if that case is measured.
        let e = Endpoint::RecommendBatch;
        self.batch(m, p, e, views, queries.len(), |c, u, spent| {
            let (history, weights) = queries[u];
            let one = Request { history, ..*q };
            let exclude = self.cut_exclude(&one, history.len(), q.exclude_ids);
            let call = recommend_call(q, exclude.as_deref().or(q.exclude_ids));
            let h = self.query(m, c, history, weights, views, call, spent)?;
            if c.ids.is_empty() {
                m.empty();
            }
            each(&c.ids[..], &c.scores[..], h);
            Ok(())
        })
    }

    /// `recommend_batch` for scores: per query (history, weights, ids at
    /// most `limits.max_score_ids`), the views shared.
    fn score_batch(
        &self,
        m: &metrics::Thread,
        p: Transport,
        queries: &[ScoreQ],
        views: &[String],
        mut each: impl FnMut(&[f32], History),
    ) -> Result<Duration, Fail> {
        self.check_batch(queries.len())?;
        // Before any query runs, as the single call's (ids, then views)
        for (u, &(_, _, items)) in queries.iter().enumerate() {
            self.check_ids(items.len()).map_err(|f| f.at(u))?;
        }
        let e = Endpoint::ScoreBatch;
        self.batch(m, p, e, views, queries.len(), |c, u, spent| {
            let (history, weights, items) = queries[u];
            let call = score_call(items);
            let h = self.query(m, c, history, weights, views, call, spent)?;
            each(&c.scores[..], h);
            Ok(())
        })
    }

    fn recommend_json(
        &self,
        m: &metrics::Thread,
        body: &[u8],
        request_id: &str,
    ) -> Result<Response, Fail> {
        let q: Query = parse(body)?;
        let weights = f32s(q.weights);
        let req = Request {
            history: &q.history,
            weights: weights.as_deref(),
            k: q.k.unwrap_or(default_k()),
            exclude_history: q.exclude_history,
            include_ids: q.include_ids.as_deref(),
            exclude_ids: q.exclude_ids.as_deref(),
            sorted: q.sorted.unwrap_or(default_sorted()),
            ..Default::default()
        };
        let views = q.views.as_deref().unwrap_or_default();
        self.recommend(m, Transport::Http, &req, views, |a| {
            let reply = Reply {
                ids: a.ids,
                scores: a.scores,
                model: ModelInfo {
                    name: &self.cfg.model.name,
                },
                request_id,
                k: req.k,
                sorted: req.sorted,
                views: a.views,
                history: a.history,
            };
            timed(json_bytes(reply.body()), a.compute)
        })
    }

    fn score_json(
        &self,
        m: &metrics::Thread,
        body: &[u8],
        request_id: &str,
    ) -> Result<Response, Fail> {
        let q: ScoreQuery = parse(body)?;
        let weights = f32s(q.weights);
        let w = weights.as_deref();
        self.score(
            m,
            Transport::Http,
            &q.history,
            w,
            &q.ids,
            q.views.as_deref().unwrap_or_default(),
            |a| {
                let reply = ScoreReply {
                    scores: a.scores,
                    model: ModelInfo {
                        name: &self.cfg.model.name,
                    },
                    request_id,
                    views: a.views,
                    history: a.history,
                };
                timed(json(StatusCode::OK, &reply), a.compute)
            },
        )
    }

    fn recommend_batch_json(
        &self,
        m: &metrics::Thread,
        body: &[u8],
        request_id: &str,
    ) -> Result<Response, Fail> {
        let mut q: BatchQuery = parse(body)?;
        let weights: Vec<_> = q
            .queries
            .iter_mut()
            .map(|x| f32s(x.weights.take()))
            .collect();
        let queries: Vec<_> = q
            .queries
            .iter()
            .zip(&weights)
            .map(|(x, w)| (&x.history[..], w.as_deref()))
            .collect();
        let req = Request {
            k: q.k.unwrap_or(default_k()),
            exclude_history: q.exclude_history,
            include_ids: q.include_ids.as_deref(),
            exclude_ids: q.exclude_ids.as_deref(),
            sorted: q.sorted.unwrap_or(default_sorted()),
            ..Default::default()
        };
        let views = q.views.as_deref().unwrap_or_default();
        let mut out = BatchBody::new();
        let compute = self.recommend_batch(
            m,
            Transport::Http,
            &req,
            &queries,
            views,
            |ids, scores, h| {
                out.answer(h, |v| {
                    v.extend_from_slice(b"\"ids\":[");
                    push_ids(v, ids);
                    v.extend_from_slice(b"],\"scores\":[");
                    push_scores(v, scores);
                    v.push(b']');
                })
            },
        )?;
        let tail = BatchTail {
            model: ModelInfo {
                name: &self.cfg.model.name,
            },
            request_id,
            k: req.k,
            sorted: req.sorted,
            views,
        };
        Ok(timed(json_bytes(out.finish(&tail)), compute))
    }

    fn score_batch_json(
        &self,
        m: &metrics::Thread,
        body: &[u8],
        request_id: &str,
    ) -> Result<Response, Fail> {
        let mut q: ScoreBatchQuery = parse(body)?;
        let weights: Vec<_> = q
            .queries
            .iter_mut()
            .map(|x| f32s(x.weights.take()))
            .collect();
        let queries: Vec<_> = q
            .queries
            .iter()
            .zip(&weights)
            .map(|(x, w)| (&x.history[..], w.as_deref(), &x.ids[..]))
            .collect();
        let views = q.views.as_deref().unwrap_or_default();
        let mut out = BatchBody::new();
        let compute = self.score_batch(m, Transport::Http, &queries, views, |scores, h| {
            out.answer(h, |v| {
                v.extend_from_slice(b"\"scores\":[");
                push_scores(v, scores);
                v.push(b']');
            })
        })?;
        let tail = ScoreBatchTail {
            model: ModelInfo {
                name: &self.cfg.model.name,
            },
            request_id,
            views,
        };
        Ok(timed(json_bytes(out.finish(&tail)), compute))
    }

    fn recommend_grpc(
        &self,
        m: &metrics::Thread,
        q: &pb::RecommendRequest,
        request_id: &str,
    ) -> Result<pb::RecommendResponse, Fail> {
        let req = Request {
            history: &q.history,
            // proto3: an empty list is not sent; unweighted
            weights: (!q.weights.is_empty()).then_some(&q.weights[..]),
            k: q.k.map_or(default_k(), |k| k as usize),
            exclude_history: q.exclude_history.unwrap_or(default_exclude_history()),
            include_ids: q.include_ids.as_ref().map(|l| &l.ids[..]),
            exclude_ids: (!q.exclude_ids.is_empty()).then_some(&q.exclude_ids[..]),
            sorted: q.sorted.unwrap_or(default_sorted()),
            ..Default::default()
        };
        // One copy of the answer; prost's default codec encodes it
        self.recommend(m, Transport::Grpc, &req, &q.views, |a| {
            pb::RecommendResponse {
                ids: a.ids.to_vec(),
                scores: a.scores.to_vec(),
                model: Some(self.model_info()),
                request_id: request_id.to_string(),
                k: req.k as u32, // <= max_k: checked in recommend
                sorted: req.sorted,
                views: a.views.to_vec(),
                history: Some(a.history.into()),
            }
        })
    }

    fn score_grpc(
        &self,
        m: &metrics::Thread,
        q: &pb::ScoreRequest,
        request_id: &str,
    ) -> Result<pb::ScoreResponse, Fail> {
        let weights = (!q.weights.is_empty()).then_some(&q.weights[..]);
        self.score(
            m,
            Transport::Grpc,
            &q.history,
            weights,
            &q.ids,
            &q.views,
            |a| pb::ScoreResponse {
                scores: a.scores.to_vec(),
                model: Some(self.model_info()),
                request_id: request_id.to_string(),
                views: a.views.to_vec(),
                history: Some(a.history.into()),
            },
        )
    }

    fn recommend_batch_grpc(
        &self,
        m: &metrics::Thread,
        q: &pb::RecommendBatchRequest,
        request_id: &str,
    ) -> Result<pb::RecommendBatchResponse, Fail> {
        let req = Request {
            k: q.k.map_or(default_k(), |k| k as usize),
            exclude_history: q.exclude_history.unwrap_or(default_exclude_history()),
            include_ids: q.include_ids.as_ref().map(|l| &l.ids[..]),
            exclude_ids: (!q.exclude_ids.is_empty()).then_some(&q.exclude_ids[..]),
            sorted: q.sorted.unwrap_or(default_sorted()),
            ..Default::default()
        };
        // proto3: an empty weights list is not sent; unweighted
        let queries: Vec<_> = q
            .queries
            .iter()
            .map(|x| {
                (
                    &x.history[..],
                    (!x.weights.is_empty()).then_some(&x.weights[..]),
                )
            })
            .collect();
        let mut answers = Vec::with_capacity(queries.len());
        self.recommend_batch(
            m,
            Transport::Grpc,
            &req,
            &queries,
            &q.views,
            |ids, scores, h| {
                answers.push(pb::RecommendResult {
                    ids: ids.to_vec(),
                    scores: scores.to_vec(),
                    history: Some(h.into()),
                })
            },
        )?;
        Ok(pb::RecommendBatchResponse {
            results: answers,
            model: Some(self.model_info()),
            request_id: request_id.to_string(),
            k: req.k as u32, // <= max_k: checked in recommend_batch
            sorted: req.sorted,
            views: q.views.clone(),
        })
    }

    fn score_batch_grpc(
        &self,
        m: &metrics::Thread,
        q: &pb::ScoreBatchRequest,
        request_id: &str,
    ) -> Result<pb::ScoreBatchResponse, Fail> {
        let queries: Vec<_> = q
            .queries
            .iter()
            .map(|x| {
                let w = (!x.weights.is_empty()).then_some(&x.weights[..]);
                (&x.history[..], w, &x.ids[..])
            })
            .collect();
        let mut answers = Vec::with_capacity(queries.len());
        self.score_batch(m, Transport::Grpc, &queries, &q.views, |scores, h| {
            answers.push(pb::ScoreResult {
                scores: scores.to_vec(),
                history: Some(h.into()),
            })
        })?;
        Ok(pb::ScoreBatchResponse {
            results: answers,
            model: Some(self.model_info()),
            request_id: request_id.to_string(),
            views: q.views.clone(),
        })
    }

    fn model_info(&self) -> pb::ModelInfo {
        pb::ModelInfo {
            name: self.cfg.model.name.clone(),
        }
    }

    /// One request per path a worker takes, at a fixed size (LB9: 1000 history
    /// ids, include bits, k and score ids up to 1000 / 10 000 within the
    /// limits; not the history cap, which is none by default): buffers made
    /// before the first accept, no first-request spike for usual requests.
    fn warm(&self, model: &Model, w: &mut Worker) -> Result<(), Error> {
        // The model's ids, repeated up to `n`.
        let ext = |n: usize| -> Vec<i64> {
            match model.ids() {
                Some(e) => e.iter().copied().cycle().take(n).collect(),
                None => (0..model.n_kept() as i64).cycle().take(n).collect(),
            }
        };
        let ids = ext(WARM_HISTORY.min(model.n_kept()));
        let (mut out_ids, mut out_scores) = (Vec::new(), Vec::new());
        for include in [None, Some(&ids[..])] {
            let req = Request {
                history: &ids,
                k: self.cfg.limits.max_k.min(WARM_HISTORY),
                include_ids: include,
                ..Default::default()
            };
            w.recommend(model, &req, &mut out_ids, &mut out_scores)?;
        }
        // The candidate buffer at the usual largest size.
        let items = ext(self.cfg.limits.max_score_ids.min(WARM_SCORE_IDS));
        let req = ScoreRequest {
            history: &ids,
            ids: &items,
            ..Default::default()
        };
        w.score(model, &req, &mut out_scores)?;
        Ok(())
    }
}

/// `POST /v1/recommend`'s body; defaults = Python's `SparseKNN.recommend`
/// (the core's `Request::default()`). Unknown fields are an error (a typo
/// like "weight" would otherwise serve unweighted).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    /// The history ids (Python's `history`; past `max_history_ids`,
    /// `history_policy` says which end is kept).
    history: Vec<i64>,
    #[serde(default)]
    /// f64 as sent, rounded to f32 after (numpy's two steps).
    weights: Option<Vec<f64>>,
    /// Absent or null = the default (as `sorted`; `exclude_history` takes
    /// no null).
    #[serde(default)]
    k: Option<usize>,
    #[serde(default = "default_exclude_history")]
    exclude_history: bool,
    #[serde(default)]
    include_ids: Option<Vec<i64>>,
    #[serde(default)]
    exclude_ids: Option<Vec<i64>>,
    #[serde(default)]
    sorted: Option<bool>,
    /// Named views, ANDed (at most `MAX_VIEWS`); absent or null = none.
    #[serde(default)]
    views: Option<Vec<String>>,
}

/// A `POST /v1/recommend` body as the gRPC request with the same answer
/// (loadgen, tests): weights rounded to f32 as the server does, `include_ids`
/// kept apart from an empty list. A JSON `"weights": []` (a 400 in JSON for
/// a non-empty history) becomes unweighted.
pub fn proto_from_json(body: &[u8]) -> Result<pb::RecommendRequest, serde_json::Error> {
    let q: Query = serde_json::from_slice(body)?;
    Ok(pb::RecommendRequest {
        weights: q
            .weights
            .unwrap_or_default()
            .iter()
            .map(|&x| x as f32)
            .collect(),
        k: q.k.map(|k| k.try_into().unwrap_or(u32::MAX)),
        exclude_history: Some(q.exclude_history),
        include_ids: q.include_ids.map(|ids| pb::IdList { ids }),
        exclude_ids: q.exclude_ids.unwrap_or_default(),
        sorted: q.sorted,
        views: q.views.unwrap_or_default(),
        history: q.history,
    })
}

/// `POST /v1/score`'s body (unknown fields are an error, as `Query`'s).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreQuery {
    /// As `Query`'s.
    history: Vec<i64>,
    #[serde(default)]
    weights: Option<Vec<f64>>,
    /// The ids to score, in the answer's order.
    ids: Vec<i64>,
    /// As `Query`'s.
    #[serde(default)]
    views: Option<Vec<String>>,
}

/// `POST /v1/recommend_batch`'s body: per query its history and weights
/// (as `Query`'s), the options shared by every query (as `Query`'s, the
/// same defaults). Unknown fields are an error.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchQuery {
    queries: Vec<HistoryOnly>,
    #[serde(default)]
    k: Option<usize>,
    #[serde(default = "default_exclude_history")]
    exclude_history: bool,
    #[serde(default)]
    include_ids: Option<Vec<i64>>,
    #[serde(default)]
    exclude_ids: Option<Vec<i64>>,
    #[serde(default)]
    sorted: Option<bool>,
    #[serde(default)]
    views: Option<Vec<String>>,
}

/// One query of a recommend batch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoryOnly {
    history: Vec<i64>,
    #[serde(default)]
    weights: Option<Vec<f64>>,
}

/// `POST /v1/score_batch`'s body: per query its history, weights and ids,
/// the views shared.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreBatchQuery {
    queries: Vec<ScoreOnly>,
    #[serde(default)]
    views: Option<Vec<String>>,
}

/// One query of a score batch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreOnly {
    history: Vec<i64>,
    #[serde(default)]
    weights: Option<Vec<f64>>,
    ids: Vec<i64>,
}

/// A recommend batch's context, after its answers (as `Reply`'s).
#[derive(Serialize)]
struct BatchTail<'a> {
    model: ModelInfo<'a>,
    request_id: &'a str,
    k: usize,
    sorted: bool,
    views: &'a [String],
}

/// A score batch's context, after its answers.
#[derive(Serialize)]
struct ScoreBatchTail<'a> {
    model: ModelInfo<'a>,
    request_id: &'a str,
    views: &'a [String],
}

/// A JSON body as `T`, else `bad_json`.
fn parse<'a, T: Deserialize<'a>>(body: &'a [u8]) -> Result<T, Fail> {
    serde_json::from_slice(body).map_err(|e| Fail(Code::BadJson, e.to_string()))
}

/// Python's rounding: numpy.float32(a Python float), not serde's direct f32
/// parse (it rounds a decimal just above an f32 halfway point up, numpy's
/// f64 → f32 to even; test json_f32_parsed_as_python).
fn f32s(w: Option<Vec<f64>>) -> Option<Vec<f32>> {
    w.map(|w| w.iter().map(|&x| x as f32).collect())
}

/// `r` with the worker's time as `Server-Timing`.
fn timed(mut r: Response, compute: Duration) -> Response {
    let timing = format!("compute;dur={:.3}", compute.as_secs_f64() * 1e3);
    r.headers_mut().insert(
        HeaderName::from_static("server-timing"),
        HeaderValue::try_from(timing).expect("ASCII"),
    );
    r
}

/// The history a worker call gets: the ids `limits.history_policy` keeps
/// past `max_history_ids` (`Limits::history_kept`).
struct Cut<'a> {
    ids: &'a [i64],
    weights: Option<&'a [f32]>,
}

/// One call's context on a server thread (`App::with_call`).
struct Ctx<'a> {
    worker: &'a mut Worker,
    /// The worker's stats after warm-up.
    base: Stats,
    /// Reused outputs: a query's answer.
    ids: &'a mut Vec<i64>,
    scores: &'a mut Vec<f32>,
    state: &'a Served,
    /// The call's named views, resolved once.
    views: &'a [&'a Model],
}

/// A score batch's query: its history, weights and the ids to score.
type ScoreQ<'a> = (&'a [i64], Option<&'a [f32]>, &'a [i64]);

/// `Worker::recommend` with `q`'s options and `exclude` (the cut ids and
/// the request's own) as `App::query`'s call: single and batch alike.
#[allow(clippy::type_complexity)]
fn recommend_call<'a>(
    q: &'a Request<'a>,
    exclude: Option<&'a [i64]>,
) -> impl FnOnce(&mut Worker, &Model, &[&Model], Cut, &mut Vec<i64>, &mut Vec<f32>) -> Result<(), Error>
+ 'a {
    move |w, model, views, c, ids, scores| {
        let req = Request {
            history: c.ids,
            weights: c.weights,
            exclude_ids: exclude,
            views,
            ..*q
        };
        w.recommend(model, &req, ids, scores)
    }
}

/// `Worker::score` of `items` as `App::query`'s call.
#[allow(clippy::type_complexity)]
fn score_call(
    items: &[i64],
) -> impl FnOnce(&mut Worker, &Model, &[&Model], Cut, &mut Vec<i64>, &mut Vec<f32>) -> Result<(), Error>
+ '_ {
    move |w, model, views, c, _, scores| {
        let req = ScoreRequest {
            history: c.ids,
            weights: c.weights,
            ids: items,
            views,
        };
        w.score(model, &req, scores)
    }
}

/// A request's defaults when it leaves a field out: the core's (Python's).
fn default_k() -> usize {
    Request::default().k
}

fn default_exclude_history() -> bool {
    Request::default().exclude_history
}

fn default_sorted() -> bool {
    Request::default().sorted
}

/// A served answer, borrowed from the worker's buffers.
struct Answer<'a> {
    ids: &'a [i64],
    scores: &'a [f32],
    /// The request's `views`, as sent.
    views: &'a [String],
    history: History,
    compute: Duration,
}

/// The request's history ids (proto `History`): as sent, cut past
/// `max_history_ids`, not in the model among the rest (per occurrence).
#[derive(Serialize, Clone, Copy)]
struct History {
    given: u64,
    truncated: u64,
    unknown: u64,
}

impl From<History> for pb::History {
    fn from(h: History) -> Self {
        pb::History {
            given: h.given,
            truncated: h.truncated,
            unknown: h.unknown,
        }
    }
}

/// `POST /v1/recommend`'s answer: the ids and their scores (Python's two
/// arrays), then the request's context.
#[derive(Serialize)]
struct Reply<'a> {
    ids: &'a [i64],
    scores: &'a [f32],
    model: ModelInfo<'a>,
    request_id: &'a str,
    k: usize,
    sorted: bool,
    views: &'a [String],
    history: History,
}

/// `POST /v1/score`'s answer: the scores in the ids' order, then the
/// request's context (as `Reply`'s).
#[derive(Serialize)]
struct ScoreReply<'a> {
    scores: &'a [f32],
    model: ModelInfo<'a>,
    request_id: &'a str,
    views: &'a [String],
    history: History,
}

/// `Reply` without its lists: the context `Reply::body` writes through serde.
#[derive(Serialize)]
struct ReplyTail<'a> {
    model: &'a ModelInfo<'a>,
    request_id: &'a str,
    k: usize,
    sorted: bool,
    views: &'a [String],
    history: History,
}

/// Copies `src` (at most 24 bytes) with fixed-size moves, no `memmove` call; returns its length.
///
/// # Safety
/// `dst` has `src.len()` writable bytes.
#[inline(always)]
unsafe fn put(dst: *mut u8, src: &[u8]) -> usize {
    let (n, p) = (src.len(), src.as_ptr());
    debug_assert!(n <= 24);
    // SAFETY: every read is inside `src`, every write inside `dst[..n]` (overlapping 8 / 4-byte moves).
    unsafe {
        if n >= 8 {
            dst.cast::<u64>()
                .write_unaligned(p.cast::<u64>().read_unaligned());
            if n > 16 {
                dst.add(8)
                    .cast::<u64>()
                    .write_unaligned(p.add(8).cast::<u64>().read_unaligned());
            }
            dst.add(n - 8)
                .cast::<u64>()
                .write_unaligned(p.add(n - 8).cast::<u64>().read_unaligned());
        } else if n >= 4 {
            dst.cast::<u32>()
                .write_unaligned(p.cast::<u32>().read_unaligned());
            dst.add(n - 4)
                .cast::<u32>()
                .write_unaligned(p.add(n - 4).cast::<u32>().read_unaligned());
        } else {
            for i in 0..n {
                dst.add(i).write(*p.add(i));
            }
        }
    }
    n
}

/// JSON bytes per id: <= 20 digits + a comma; per score: <= 24 (zmij's
/// whole buffer) + a comma.
const ID_BYTES: usize = 21;
const SCORE_BYTES: usize = 25;

/// `ids` as JSON numbers, comma-separated, appended to `v` (`Reply::body`'s
/// writer).
#[inline(always)]
fn push_ids(v: &mut Vec<u8>, ids: &[i64]) {
    v.reserve(ids.len() * ID_BYTES);
    let mut ib = itoa::Buffer::new();
    // SAFETY: the capacity covers ID_BYTES per id; each writes at most that.
    unsafe {
        let mut p = v.as_mut_ptr().add(v.len());
        let start = p;
        for &id in ids {
            p = p.add(put(p, ib.format(id).as_bytes()));
            p.write(b',');
            p = p.add(1);
        }
        let n = p.offset_from(start) as usize - usize::from(p != start); // the last comma
        v.set_len(v.len() + n);
    }
}

/// `scores` as JSON numbers (non-finite: null), comma-separated, appended
/// to `v`.
#[inline(always)]
fn push_scores(v: &mut Vec<u8>, scores: &[f32]) {
    v.reserve(scores.len() * SCORE_BYTES);
    let mut fb = zmij::Buffer::new();
    // SAFETY: the capacity covers SCORE_BYTES per score; each writes at most that.
    unsafe {
        let mut p = v.as_mut_ptr().add(v.len());
        let start = p;
        for &score in scores {
            let text = if score.is_finite() {
                fb.format_finite(score)
            } else {
                "null"
            };
            p = p.add(put(p, text.as_bytes()));
            p.write(b',');
            p = p.add(1);
        }
        let n = p.offset_from(start) as usize - usize::from(p != start);
        v.set_len(v.len() + n);
    }
}

/// `n` within limit `name` = `max`, else `code`: "`what` > `name` = `max`".
fn within(
    n: usize,
    max: usize,
    code: Code,
    name: &str,
    what: std::fmt::Arguments,
) -> Result<(), Fail> {
    if n > max {
        return Err(Fail(code, format!("{what} > {name} = {max}")));
    }
    Ok(())
}

/// A JSON body already written.
fn json_bytes(v: Vec<u8>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        v,
    )
        .into_response()
}

/// `tail`'s fields after the last field of the object `v` is writing (its
/// closing `}` with them): serde writes `{...}`, its `{` overwritten by `,`.
fn push_tail(v: &mut Vec<u8>, tail: &impl Serialize) {
    let at = v.len();
    serde_json::to_writer(&mut *v, tail).expect("plain numbers and strings serialize");
    v[at] = b',';
}

/// A batch's JSON answer: `{"results":[` result by result (`answer` writes
/// one object's fields), then `tail`'s fields; checked as valid JSON in
/// debug builds (tests compare it with the single answers).
struct BatchBody(Vec<u8>, bool);

impl BatchBody {
    fn new() -> Self {
        let mut v = Vec::with_capacity(256);
        v.extend_from_slice(b"{\"results\":[");
        Self(v, false)
    }

    /// One answer: `{` + `fields` + `,"history":{...}}`.
    fn answer(&mut self, h: History, fields: impl FnOnce(&mut Vec<u8>)) {
        let v = &mut self.0;
        if self.1 {
            v.push(b',');
        }
        self.1 = true;
        v.push(b'{');
        fields(v);
        v.extend_from_slice(b",\"history\":");
        serde_json::to_writer(&mut *v, &h).expect("plain numbers serialize");
        v.push(b'}');
    }

    fn finish(mut self, tail: &impl Serialize) -> Vec<u8> {
        let v = &mut self.0;
        v.push(b']');
        push_tail(v, tail);
        debug_assert!(serde_json::from_slice::<serde::de::IgnoredAny>(v).is_ok());
        self.0
    }
}

impl Reply<'_> {
    /// The same bytes as `serde_json::to_vec(self)`: the two lists written
    /// straight into one reserved buffer, the context through serde. serde's
    /// writer checks the Vec and calls `memmove` per token: at k 2000 20.0 ns
    /// per id + score vs 13.7 here (microbenchmark, lane B window #1; the
    /// 1-list objects body it replaced: 27.8 vs 14.6). Checked against serde
    /// on every answer in debug builds and by `reply_body_is_serde_json_bytes`.
    fn body(&self) -> Vec<u8> {
        const HEAD: &[u8] = b"{\"ids\":[";
        const MID: &[u8] = b"],\"scores\":[";
        // Every field by name: a new one is a compile error here, not a silent drop.
        let Reply {
            ids,
            scores,
            model,
            request_id,
            k,
            sorted,
            views,
            history,
        } = self;
        let n = HEAD.len() + MID.len() + ids.len() * ID_BYTES + scores.len() * SCORE_BYTES + 256;
        let mut v: Vec<u8> = Vec::with_capacity(n);
        v.extend_from_slice(HEAD);
        push_ids(&mut v, ids);
        v.extend_from_slice(MID);
        push_scores(&mut v, scores);
        v.push(b']');
        let tail = ReplyTail {
            model,
            request_id,
            k: *k,
            sorted: *sorted,
            views,
            history: *history,
        };
        push_tail(&mut v, &tail);
        debug_assert_eq!(v, serde_json::to_vec(self).unwrap());
        v
    }
}

#[derive(Serialize)]
struct ModelInfo<'a> {
    name: &'a str,
}

/// The client's id if it is 1-128 printable ASCII bytes (no spaces), else a
/// new one: `<process>-<thread>-<counter>`, the process part a random 64-bit
/// value drawn at the first request (replicas started in the same second
/// differ: the served log joins on it).
fn request_id(sent: Option<&[u8]>) -> String {
    if let Some(v) = sent
        && (1..=128).contains(&v.len())
        && v.iter().all(|b| (0x21..=0x7e).contains(b))
    {
        return String::from_utf8(v.to_vec()).expect("ASCII");
    }
    static PROCESS: OnceLock<u64> = OnceLock::new();
    let process = *PROCESS.get_or_init(|| {
        // std's RandomState keys come from the OS's randomness
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        RandomState::new().hash_one((std::process::id(), nanos))
    });
    let n = COUNTER.get();
    COUNTER.set(n + 1);
    format!("{process:016x}-{}-{n}", THREAD.get())
}

fn with_request_id(mut r: Response, id: &str) -> Response {
    let v = HeaderValue::from_str(id).expect("checked or generated: printable ASCII");
    r.headers_mut().insert(X_REQUEST_ID, v);
    r
}

fn json(status: StatusCode, body: &impl Serialize) -> Response {
    let bytes = serde_json::to_vec(body).expect("plain numbers and strings serialize");
    (status, [(header::CONTENT_TYPE, "application/json")], bytes).into_response()
}

/// A server thread's own state.
struct Local {
    worker: Worker,
    /// The serving state as of `version` (`App::state`).
    state: Arc<Served>,
    version: u64,
    /// The worker's stats after warm-up (not served requests).
    base: Stats,
    /// Reused outputs (the worker replaces them per call).
    ids: Vec<i64>,
    scores: Vec<f32>,
}

thread_local! {
    static THREAD: Cell<usize> = const { Cell::new(0) };
    /// Request ids this thread generated.
    static COUNTER: Cell<u64> = const { Cell::new(0) };
    static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
}

/// The routes, over `app`: JSON (bodies limited by `read_body`) and gRPC
/// (tonic's decode limit, `grpc_deadline`).
pub fn router(app: Arc<App>) -> Router {
    let limit = app.cfg.limits.max_body_bytes;
    let grpc = pb::recommender_server::RecommenderServer::new(Grpc(app.clone()))
        .max_decoding_message_size(limit);
    let grpc = tonic::service::Routes::new(grpc)
        .into_axum_router()
        .route_layer(axum::middleware::from_fn_with_state(
            app.clone(),
            grpc_deadline,
        ));
    Router::new()
        .route("/v1/recommend", post(recommend))
        .route("/v1/score", post(score))
        .route("/v1/recommend_batch", post(recommend_batch))
        .route("/v1/score_batch", post(score_batch))
        .route("/metrics", get(metrics))
        .route("/health", get(|| async { "ok" }))
        .route("/ready", get(ready))
        .route("/config", get(config))
        .route("/v1/views", get(views))
        .route("/v1/views/{name}", any(writes::elsewhere))
        .merge(grpc.with_state(()))
        // After the merge: it replaces tonic's own (a 200 to any request).
        .fallback(not_found)
        .with_state(app)
}

/// An unknown path: 404 `not_found`; for a gRPC call (its content-type)
/// tonic's own answer, `UNIMPLEMENTED` (HTTP 200, as gRPC has it).
async fn not_found(State(app): State<Arc<App>>, req: axum::extract::Request) -> Response {
    let grpc = req
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|v| v.as_bytes().starts_with(b"application/grpc"));
    if grpc {
        return tonic::Status::unimplemented("").into_http();
    }
    let id = request_id(req.headers().get(X_REQUEST_ID).map(|v| v.as_bytes()));
    let e = format!(
        "{} {}: not a route of server.addr (probes: /health, /ready)",
        req.method(),
        req.uri().path()
    );
    with_request_id(Fail(Code::NotFound, e).json(&app, &id), &id)
}

/// A gRPC call not answered within `timeouts.header_read` of its headers:
/// CANCELLED, `body_timeout` (a dribbled body; tonic reads it with no
/// deadline; the JSON routes' is in `read_body`). Any protocol: the gRPC
/// routes answer HTTP/1.1 too. The deadline covers the handler as well
/// (microseconds).
async fn grpc_deadline(
    State(app): State<Arc<App>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let sent = req.headers().get(X_REQUEST_ID).cloned();
    let deadline = secs(app.cfg.timeouts.header_read);
    match tokio::time::timeout(deadline, next.run(req)).await {
        Ok(r) => r,
        Err(_) => {
            let id = request_id(sent.as_ref().map(|v| v.as_bytes()));
            let e = "request body not received within timeouts.header_read";
            let mut s = Fail(Code::BodyTimeout, e.into()).grpc(&app, &id);
            let v = id.parse().expect("checked or generated: printable ASCII");
            s.metadata_mut().insert(X_REQUEST_ID, v);
            s.into_http()
        }
    }
}

async fn recommend(State(app): State<Arc<App>>, req: axum::extract::Request) -> Response {
    post_json(&app, req, Endpoint::Recommend).await
}

async fn score(State(app): State<Arc<App>>, req: axum::extract::Request) -> Response {
    post_json(&app, req, Endpoint::Score).await
}

async fn recommend_batch(State(app): State<Arc<App>>, req: axum::extract::Request) -> Response {
    post_json(&app, req, Endpoint::RecommendBatch).await
}

async fn score_batch(State(app): State<Arc<App>>, req: axum::extract::Request) -> Response {
    post_json(&app, req, Endpoint::ScoreBatch).await
}

/// A JSON endpoint: the body read, answered (or the error), the request id
/// on both.
async fn post_json(app: &App, req: axum::extract::Request, e: Endpoint) -> Response {
    let t = Instant::now();
    let m = &app.metrics[THREAD.get()];
    let id = request_id(req.headers().get(X_REQUEST_ID).map(|v| v.as_bytes()));
    let r = match read_body(app, req).await {
        Ok(body) => {
            let r = match e {
                Endpoint::Recommend => app.recommend_json(m, &body, &id),
                Endpoint::Score => app.score_json(m, &body, &id),
                Endpoint::RecommendBatch => app.recommend_batch_json(m, &body, &id),
                Endpoint::ScoreBatch => app.score_batch_json(m, &body, &id),
            };
            m.total[e as usize][Transport::Http as usize].record(t.elapsed());
            r
        }
        Err(f) => Err(f),
    };
    app.access(t, &id, e, Transport::Http, &r);
    with_request_id(r.unwrap_or_else(|f| f.json(app, &id)), &id)
}

/// A JSON endpoint's body: over `limits.max_body_bytes` 413 at once (a
/// declared Content-Length before reading, else as it streams), not within
/// header_read of its headers 408 (a dribbled body would hold the
/// connection; hyper's timer covers headers only), unreadable 400. The rest
/// of an oversized body is read and dropped after the 413 (`drain`).
async fn read_body(app: &App, req: axum::extract::Request) -> Result<Bytes, Fail> {
    let limit = (app.cfg.limits.max_body_bytes, "limits.max_body_bytes");
    let deadline = (secs(app.cfg.timeouts.header_read), "timeouts.header_read");
    read_limited(req, limit, deadline, true).await
}

/// `read_body` with its own limit and deadline (and their config keys, for
/// the messages); `drain` false: the rest of an oversized body isn't read
/// (the caller closes the connection).
async fn read_limited(
    req: axum::extract::Request,
    (limit, limit_key): (usize, &str),
    (deadline, deadline_key): (Duration, &str),
    drain_rest: bool,
) -> Result<Bytes, Fail> {
    let declared = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok()?.parse::<u64>().ok());
    // A client waiting for `100 Continue` never sends the body after a 413:
    // no drain (it would hold the connection until header_read).
    let expects = req.headers().contains_key(header::EXPECT);
    let mut body = req.into_body();
    if let Some(n) = declared.filter(|&n| n > limit as u64) {
        if !expects && drain_rest {
            drain(body, limit, deadline);
        }
        let e = format!("body of {n} bytes > {limit_key} = {limit}");
        return Err(Fail(Code::BodyTooLarge, e));
    }
    // One chunk (the usual small JSON body) is kept as is (no copy, no
    // allocation), more are joined.
    let (mut first, mut joined) = (None::<Bytes>, Vec::new());
    let mut size = 0;
    let read = async {
        while let Some(frame) = body.frame().await {
            let Ok(data) = frame.map_err(|e| e.to_string())?.into_data() else {
                continue; // trailers
            };
            size += data.len();
            if size > limit {
                return Ok(false);
            }
            match first.take() {
                None if joined.is_empty() => first = Some(data),
                f => {
                    joined.extend_from_slice(&f.unwrap_or_default());
                    joined.extend_from_slice(&data);
                }
            }
        }
        Ok(true)
    };
    match tokio::time::timeout(deadline, read).await {
        Ok(Ok(true)) => Ok(first.unwrap_or_else(|| Bytes::from(joined))),
        Ok(Ok(false)) => {
            if drain_rest {
                drain(body, limit, deadline);
            }
            let e = format!("body over {limit_key} = {limit}");
            Err(Fail(Code::BodyTooLarge, e))
        }
        Ok(Err(e)) => Err(Fail(Code::BadBody, e)),
        Err(_) => {
            let e = format!("request body not received within {deadline_key}");
            Err(Fail(Code::BodyTimeout, e))
        }
    }
}

/// Reads and drops the rest of a rejected body in the background (up to
/// 8 x `limit` bytes, within `deadline`): closing a connection with unread
/// bytes makes the OS reset it, and a client still sending would lose the
/// 413 (nginx's lingering close). Past either bound the connection closes.
fn drain(mut body: axum::body::Body, limit: usize, deadline: Duration) {
    let cap = limit.saturating_mul(8);
    tokio::spawn(tokio::time::timeout(deadline, async move {
        let mut n = 0;
        while let Some(Ok(frame)) = body.frame().await {
            n += frame.data_ref().map_or(0, |d| d.len());
            if n > cap {
                break;
            }
        }
    }));
}

struct Grpc(Arc<App>);

#[tonic::async_trait]
impl pb::recommender_server::Recommender for Grpc {
    async fn recommend(
        &self,
        r: tonic::Request<pb::RecommendRequest>,
    ) -> Result<tonic::Response<pb::RecommendResponse>, tonic::Status> {
        self.call(r, Endpoint::Recommend, App::recommend_grpc)
    }

    async fn score(
        &self,
        r: tonic::Request<pb::ScoreRequest>,
    ) -> Result<tonic::Response<pb::ScoreResponse>, tonic::Status> {
        self.call(r, Endpoint::Score, App::score_grpc)
    }

    async fn recommend_batch(
        &self,
        r: tonic::Request<pb::RecommendBatchRequest>,
    ) -> Result<tonic::Response<pb::RecommendBatchResponse>, tonic::Status> {
        self.call(r, Endpoint::RecommendBatch, App::recommend_batch_grpc)
    }

    async fn score_batch(
        &self,
        r: tonic::Request<pb::ScoreBatchRequest>,
    ) -> Result<tonic::Response<pb::ScoreBatchResponse>, tonic::Status> {
        self.call(r, Endpoint::ScoreBatch, App::score_batch_grpc)
    }
}

impl Grpc {
    /// `f` timed, the request id in its answer's or error's metadata. Handler
    /// time excludes the request's decode and the response's encode (tonic's,
    /// around this): compare formats on CPU per request.
    fn call<Q, R>(
        &self,
        r: tonic::Request<Q>,
        e: Endpoint,
        f: fn(&App, &metrics::Thread, &Q, &str) -> Result<R, Fail>,
    ) -> Result<tonic::Response<R>, tonic::Status> {
        let t = Instant::now();
        let m = &self.0.metrics[THREAD.get()];
        let id = request_id(r.metadata().get(X_REQUEST_ID).map(|v| v.as_bytes()));
        let r = match r.extensions().get::<Deadline>() {
            Some(&Deadline(d)) if t >= d => Err(Fail(
                Code::DeadlineExceeded,
                "the call's grpc-timeout ran out before its turn: not computed".into(),
            )),
            _ => f(&self.0, m, r.get_ref(), &id),
        };
        m.total[e as usize][Transport::Grpc as usize].record(t.elapsed());
        self.0.access(t, &id, e, Transport::Grpc, &r);
        let v: tonic::metadata::AsciiMetadataValue =
            id.parse().expect("checked or generated: printable ASCII");
        match r {
            Ok(r) => {
                let mut r = tonic::Response::new(r);
                r.metadata_mut().insert(X_REQUEST_ID, v);
                Ok(r)
            }
            Err(f) => {
                let mut e = f.grpc(&self.0, &id);
                e.metadata_mut().insert(X_REQUEST_ID, v);
                Err(e)
            }
        }
    }
}

/// A call's deadline: its `grpc-timeout` from the moment hyper read its
/// headers (`Stamp`). Calls read wait in turn on their connection's thread
/// (an h2 connection's read together): a call whose client gave up while it
/// waited is answered `DEADLINE_EXCEEDED`, not computed. The wait in the
/// socket, before hyper reads a call, isn't seen. JSON handlers ignore it.
#[derive(Clone, Copy)]
struct Deadline(Instant);

/// The service hyper calls as it reads a request's headers (the router's
/// own `call` waits for the request's turn): stamps a `Deadline`.
#[derive(Clone)]
struct Stamp<S>(S);

impl<S, B> hyper::service::Service<axum::http::Request<B>> for Stamp<S>
where
    S: hyper::service::Service<axum::http::Request<B>>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn call(&self, mut req: axum::http::Request<B>) -> Self::Future {
        if let Some(d) = req
            .headers()
            .get(&GRPC_TIMEOUT)
            .and_then(|v| grpc_timeout(v.as_bytes()))
        {
            let at = Instant::now().checked_add(d);
            if let Some(at) = at {
                req.extensions_mut().insert(Deadline(at));
            }
        }
        self.0.call(req)
    }
}

/// gRPC's `grpc-timeout`: 1-8 digits and a unit (H M S m u n); anything
/// else = no deadline.
fn grpc_timeout(v: &[u8]) -> Option<Duration> {
    let (&unit, digits) = v.split_last()?;
    if digits.is_empty() || digits.len() > 8 || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let n: u64 = std::str::from_utf8(digits).ok()?.parse().ok()?;
    Some(match unit {
        b'H' => Duration::from_secs(n * 3600),
        b'M' => Duration::from_secs(n * 60),
        b'S' => Duration::from_secs(n),
        b'm' => Duration::from_millis(n),
        b'u' => Duration::from_micros(n),
        b'n' => Duration::from_nanos(n),
        _ => return None,
    })
}

/// Readiness: 503 once `serve` is shutting down (the load balancer stops
/// sending; liveness, `/health`, stays ok so the pod isn't killed mid-drain).
async fn ready(State(app): State<Arc<App>>) -> (StatusCode, &'static str) {
    match app.draining.load(Relaxed) {
        false => (StatusCode::OK, "ok"),
        true => (StatusCode::SERVICE_UNAVAILABLE, "draining"),
    }
}

async fn config(State(app): State<Arc<App>>) -> Response {
    json(StatusCode::OK, &app.cfg)
}

/// `GET /v1/views`: every view's record and its last read error, by name.
async fn views(State(app): State<Arc<App>>) -> Response {
    let s = app.state();
    let body = serde_json::json!({ "views": views::entries(&s.table, &s.sides) });
    json(StatusCode::OK, &body)
}

async fn metrics(State(app): State<Arc<App>>) -> String {
    let s = app.state();
    let codes = Code::ALL.map(Code::as_str);
    let info = metrics::Info {
        codes: &codes,
        panics: log::PANICS.load(Relaxed),
        version: env!("CARGO_PKG_VERSION"),
        model: &app.cfg.model.name,
        threads: app.cfg.server.threads,
        block: app.block,
        ids: s.model.n_ids(),
        recommendable: s.model.n_recommendable(),
        views: views::entries(&s.table, &s.sides)
            .into_iter()
            .map(|e| {
                let side = s.sides.get(&e.name);
                let requests = side.map_or(0, |v| v.served.iter().map(Counter::get).sum());
                let errors = side.map_or(0, |v| v.errors.load(Relaxed));
                let state = s.table.load().get(&e.name).map(|v| {
                    let r = v.record(&e.name);
                    [r.allowed as u64, r.version, r.modified.micros()]
                });
                metrics::ViewLine {
                    name: e.name,
                    requests,
                    errors,
                    state,
                }
            })
            .collect(),
        view_reloads: app.reloads.load(Relaxed),
        last_view_reload: f64::from_bits(app.last_reload.load(Relaxed)),
        last_view_check: f64::from_bits(app.last_check.load(Relaxed)),
        connections: app.connections.load(Relaxed),
        accepted: app.accepted.load(Relaxed),
        max_connections: app.cfg.limits.max_connections,
    };
    metrics::render(&app.metrics, &info)
}

/// Serves `router` (`router(app)`, tests add routes) on `listener` with
/// `app`'s threads, each warmed before the first accept, until `shutdown`
/// completes (main: SIGTERM / SIGINT). Then: `/ready` answers 503 and
/// connections are still accepted for `timeouts.drain_delay`; the listener
/// closes (new connections are refused); each thread lets its connections
/// finish (HTTP/1.1: after the response in flight, idle ones at once; h2:
/// GOAWAY, open streams finish) for up to `timeouts.shutdown_grace`, then
/// closes what is left. Returns Ok then, an error only if a thread fails.
///
/// `writes` (bound to `views.write_addr`): the write address, served on a
/// thread of its own; at `shutdown` it closes at once (no `drain_delay`)
/// and its open calls get `timeouts.shutdown_grace` too.
pub fn serve(
    listener: TcpListener,
    writes: Option<TcpListener>,
    app: Arc<App>,
    router: Router,
    shutdown: impl Future<Output = ()>,
) -> io::Result<()> {
    let n = app.cfg.server.threads;
    let t = &app.cfg.timeouts;
    let (header_read, grace) = (secs(t.header_read), secs(t.shutdown_grace));
    let (ready_tx, ready) = mpsc::channel();
    let mut threads = Vec::with_capacity(n);
    let mut handles = Vec::with_capacity(n);
    for i in 0..n {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Conn>();
        let (app, router, ready_tx) = (app.clone(), router.clone(), ready_tx.clone());
        let handle = std::thread::Builder::new()
            .name(format!("server-{i}"))
            .spawn(move || {
                set_qos(true);
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                let start = || -> Result<_, String> {
                    let rt = rt.map_err(|e| e.to_string())?;
                    // The version first, then the state (as `run`)
                    let version = app.version.load(Acquire);
                    let state = app.state();
                    let mut worker = Worker::new(&state.model, app.cfg.server.block_size, n);
                    app.warm(&state.model, &mut worker)
                        .map_err(|e| format!("warm-up: {e}"))?;
                    THREAD.set(i);
                    LOCAL.set(Some(Local {
                        base: worker.stats(),
                        worker,
                        state,
                        version,
                        ids: Vec::with_capacity(app.cfg.limits.max_k),
                        scores: Vec::with_capacity(
                            app.cfg.limits.max_k.max(app.cfg.limits.max_score_ids),
                        ),
                    }));
                    Ok(rt)
                };
                let rt = match start() {
                    Ok(rt) => rt,
                    Err(e) => return ready_tx.send(Err(e)).unwrap_or(()),
                };
                let _ = ready_tx.send(Ok(()));
                // HTTP/1.1 or h2c by the preface; h2 spawns its streams on
                // this thread's runtime (current-thread)
                let mut http = auto::Builder::new(TokioExecutor::new());
                // The timer also restarts while an HTTP/1.1 connection waits
                // for its next request: idle keep-alive closes after it.
                // Headers: hyper 1.12's defaults, set (as h2's below)
                http.http1()
                    .timer(TokioTimer::new())
                    .header_read_timeout(header_read)
                    .max_headers(100)
                    .max_buf_size(8192 + 4096 * 100);
                // Pings: a dead peer's h2 connection (no ack) is closed.
                // ponytail: fixed, a key if a network needs other values
                // The limits set, not left to hyper's defaults (a bump can't
                // move them): streams (`H2_MAX_STREAMS`), 16 KB of headers,
                // and hyper 1.12's reset-flood caps (CVE-2023-44487).
                http.http2()
                    .timer(TokioTimer::new())
                    .keep_alive_interval(Duration::from_secs(60))
                    .keep_alive_timeout(Duration::from_secs(20))
                    .max_concurrent_streams(H2_MAX_STREAMS)
                    .max_header_list_size(16 << 10)
                    // A client cancels each call at its deadline: under
                    // overload all 64 streams can be opened and reset before
                    // the thread reads them, and hyper's 20 closed the whole
                    // connection (GOAWAY), live calls included. Still bounded.
                    .max_pending_accept_reset_streams(H2_MAX_STREAMS as usize)
                    .max_local_error_reset_streams(1024);
                let graceful = GracefulShutdown::new();
                rt.block_on(async {
                    // Until the acceptor closes the channel (shutdown)
                    while let Some((s, permit)) = rx.recv().await {
                        let Ok(s) = s
                            .set_nonblocking(true)
                            .and_then(|()| tokio::net::TcpStream::from_std(s))
                        else {
                            continue;
                        };
                        let svc = Stamp(TowerToHyperService::new(router.clone()));
                        let decided = Arc::new(AtomicBool::new(false));
                        let io = Preface {
                            s,
                            seen: 0,
                            decided: decided.clone(),
                        };
                        let conn = http.serve_connection(TokioIo::new(io), svc).into_owned();
                        let conn = graceful.watch(conn);
                        tokio::spawn(async move {
                            // Released when the connection ends
                            let _permit = permit;
                            let mut conn = std::pin::pin!(conn);
                            // The protocol not decided within header_read of
                            // the accept (silent, a dribbled preface): closed.
                            // After it, HTTP/1.1 has hyper's header timer; an
                            // h2 connection may idle like any gRPC channel
                            // (pings find dead peers; shutdown sends GOAWAY).
                            // ponytail: so h2 headers dribbled after the
                            // preface have no deadline (private network
                            // only); a per-stream header timer if exposed.
                            let first = tokio::time::timeout(header_read, conn.as_mut()).await;
                            if first.is_err() && decided.load(Relaxed) {
                                let _ = conn.await;
                            }
                        });
                    }
                    let open = graceful.count();
                    if tokio::time::timeout(grace, graceful.shutdown())
                        .await
                        .is_err()
                    {
                        log::warning(format_args!(
                            "thread {i}: shutdown_grace over, closing the connections still \
                             open (of {open})"
                        ));
                    }
                });
                // The runtime's drop closes what is left.
            })?;
        threads.push(tx);
        handles.push(handle);
    }
    drop(ready_tx);
    for _ in 0..n {
        ready
            .recv()
            .map_err(|_| io::Error::other("a server thread died at start"))?
            .map_err(io::Error::other)?;
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let every = app.cfg.views.reload_interval;
    if every > 0.0 && app.store.is_some() {
        let app = app.clone();
        std::thread::Builder::new()
            .name("similaripy-views".into())
            .spawn(move || views_thread(app, secs(every)))?;
    }
    if let Some(l) = writes {
        let app = app.clone();
        // Joined with the server threads: a write in flight ends first.
        let handle = std::thread::Builder::new()
            .name("similaripy-writes".into())
            .spawn(move || {
                if let Err(e) = writes::serve_writes(l, app) {
                    log::error(format_args!("writes: {e}: view writes stopped"));
                }
            })?;
        handles.push(handle);
    }
    let result = rt.block_on(async {
        listener.set_nonblocking(true)?;
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let mut next = 0;
        let open = Arc::new(Semaphore::new(app.cfg.limits.max_connections));
        let accepted = accept(
            &listener,
            &threads,
            &open,
            (&app.connections, &app.accepted),
            &mut next,
            shutdown,
        )
        .await;
        app.stop.send_replace(true);
        accepted?;
        app.draining.store(true, Relaxed);
        let drain = secs(app.cfg.timeouts.drain_delay);
        log::info(format_args!(
            "draining: /ready 503, accepting for {drain:?} more, then up to {grace:?} for \
             open connections"
        ));
        accept(
            &listener,
            &threads,
            &open,
            (&app.connections, &app.accepted),
            &mut next,
            tokio::time::sleep(drain),
        )
        .await?;
        drop(listener);
        // Each thread sees its channel closed: graceful shutdown
        drop(threads);
        // Joined off this runtime: its other tasks (main's second-signal
        // watch) keep running meanwhile.
        let joined =
            tokio::task::spawn_blocking(move || handles.into_iter().all(|h| h.join().is_ok()));
        match joined.await {
            Ok(true) => {
                log::info("stopped");
                Ok(())
            }
            _ => Err(io::Error::other("a server thread panicked at shutdown")),
        }
    });
    rt.shutdown_background();
    result
}

/// The views thread (LB8): checks the store every `every` on its own
/// runtime, never on the acceptor or a serving thread, until `serve` shuts
/// down; not joined (a check stuck on a slow store doesn't hold the exit).
fn views_thread(app: Arc<App>, every: Duration) {
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        log::error("views thread: no runtime: views not checked");
        return;
    };
    let mut stop = app.stop.subscribe();
    rt.block_on(async {
        let mut tick = tokio::time::interval(every);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await; // the first tick is now: read at start already
        loop {
            tokio::select! {
                _ = tick.tick() => {}
                _ = stop.wait_for(|s| *s) => return,
            }
            // A task: a panicking check is logged, the next one still runs.
            let app = app.clone();
            if tokio::spawn(async move { app.reload_views().await })
                .await
                .is_err()
            {
                log::error("views thread: a check panicked");
            }
        }
    });
}

/// A connection for a server thread, with its slot of `limits.max_connections`.
type Conn = (std::net::TcpStream, Slot);

/// A connection's slot of `limits.max_connections`, counted in
/// `open_connections` while it is open (the acceptor's waiting permit is not).
struct Slot {
    _permit: OwnedSemaphorePermit,
    open: Arc<AtomicUsize>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.open.fetch_sub(1, Relaxed);
    }
}

/// Hands `listener`'s connections round-robin to `threads` until `until`
/// completes; at `limits.max_connections` open (`open`'s permits) it stops
/// accepting until one closes: new ones wait in the OS backlog, the open
/// ones keep their fd headroom (no EMFILE loop).
// ponytail: round-robin per connection; SO_REUSEPORT per thread (Linux)
// if connections pile up unevenly.
async fn accept(
    listener: &tokio::net::TcpListener,
    threads: &[tokio::sync::mpsc::UnboundedSender<Conn>],
    open: &Arc<Semaphore>,
    (connections, accepted): (&Arc<AtomicUsize>, &AtomicU64),
    next: &mut usize,
    until: impl Future<Output = ()>,
) -> io::Result<()> {
    let mut until = std::pin::pin!(until);
    loop {
        let slot = async {
            let p = open.clone().acquire_owned().await.expect("never closed");
            (p, listener.accept().await)
        };
        let (permit, s) = tokio::select! {
            s = slot => s,
            () = &mut until => return Ok(()),
        };
        let s = match s.and_then(|(s, _)| s.into_std()) {
            Ok(s) => s,
            Err(_) => {
                // E.g. out of file descriptors: fails at once until one
                // closes; retrying at once would spin a core.
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            }
        };
        let _ = s.set_nodelay(true);
        let i = *next % threads.len();
        connections.fetch_add(1, Relaxed);
        accepted.fetch_add(1, Relaxed);
        let slot = Slot {
            _permit: permit,
            open: connections.clone(),
        };
        if threads[i].send((s, slot)).is_err() {
            return Err(io::Error::other(format!("server thread {i} died")));
        }
        *next += 1;
    }
}

/// h2c's connection preface: the auto builder picks h2 when a connection
/// starts with all of it, HTTP/1.1 at the first byte that differs.
const H2_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

/// A connection's socket that sets `decided` once its bytes so far settle
/// the protocol as the auto builder does (`serve`'s first deadline). After
/// that, a read costs one compare.
struct Preface {
    s: tokio::net::TcpStream,
    /// Leading bytes equal to `H2_PREFACE`; its length once decided.
    seen: usize,
    decided: Arc<AtomicBool>,
}

impl tokio::io::AsyncRead for Preface {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        let before = buf.filled().len();
        let r = std::pin::Pin::new(&mut self.s).poll_read(cx, buf);
        let seen = self.seen;
        if seen < H2_PREFACE.len() {
            let new = &buf.filled()[before..];
            let n = new.len().min(H2_PREFACE.len() - seen);
            self.seen = match new[..n] == H2_PREFACE[seen..seen + n] {
                true => seen + n,
                false => H2_PREFACE.len(),
            };
            if self.seen == H2_PREFACE.len() {
                self.decided.store(true, Relaxed);
            }
        }
        r
    }
}

impl tokio::io::AsyncWrite for Preface {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<io::Result<usize>> {
        std::pin::Pin::new(&mut self.s).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> std::task::Poll<io::Result<usize>> {
        std::pin::Pin::new(&mut self.s).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.s.is_write_vectored()
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        std::pin::Pin::new(&mut self.s).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<io::Result<()>> {
        std::pin::Pin::new(&mut self.s).poll_shutdown(cx)
    }
}

/// macOS: the calling thread's QoS class, a scheduling hint (not pinning):
/// `interactive` = the P-cores (the server), else utility = mostly the
/// E-cores (loadgen on the same laptop). Elsewhere a no-op (Linux: pin with
/// taskset or cpusets).
pub fn set_qos(interactive: bool) {
    #[cfg(target_os = "macos")]
    {
        use libc::qos_class_t::{QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_UTILITY};
        let class = if interactive {
            QOS_CLASS_USER_INTERACTIVE
        } else {
            QOS_CLASS_UTILITY
        };
        // SAFETY: changes only the calling thread's own QoS; no pointers.
        unsafe { libc::pthread_set_qos_class_self_np(class, 0) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = interactive;
}

#[cfg(test)]
mod body_tests {
    use super::*;

    #[test]
    fn error_codes_indexed_in_order() {
        // `errors_total{code}` indexes by `Code as usize`
        for (i, c) in Code::ALL.iter().enumerate() {
            assert_eq!(*c as usize, i, "{c:?}");
        }
        let names: std::collections::BTreeSet<_> = Code::ALL.iter().map(|c| c.as_str()).collect();
        assert_eq!(names.len(), Code::ALL.len());
        // The last variant is the last of ALL: a code added after it but
        // not to ALL fails here, not as an index panic on a request.
        assert_eq!(Code::DeadlineExceeded as usize + 1, metrics::CODES);
    }

    #[test]
    fn grpc_timeouts() {
        let d = |s: &str| grpc_timeout(s.as_bytes());
        assert_eq!(d("1n"), Some(Duration::from_nanos(1)));
        assert_eq!(d("250m"), Some(Duration::from_millis(250)));
        assert_eq!(d("99999999H"), Some(Duration::from_secs(99_999_999 * 3600)));
        assert_eq!(d("3S"), Some(Duration::from_secs(3)));
        assert_eq!(d("2M"), Some(Duration::from_secs(120)));
        assert_eq!(d("7u"), Some(Duration::from_micros(7)));
        // 0 = already run out (as tonic's and grpc-go's parsers)
        assert_eq!(d("0m"), Some(Duration::ZERO));
        // tonic's parser takes a sign; the spec doesn't
        for bad in ["", "m", "5", "5x", "-5m", "+5m", "123456789m", " 5m", "5 m"] {
            assert_eq!(d(bad), None, "{bad:?}");
        }
    }

    // The direct writer == serde_json, byte for byte, on edge values and random bit patterns.
    #[test]
    fn reply_body_is_serde_json_bytes() {
        let mut ids = vec![i64::MIN, i64::MAX, -1, 0, 7];
        let mut scores = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            1e-45,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            -1e12,
            -1.234_567_8e-6,
            9.999_999e-7,
            1e13,
            0.1,
            1.0,
            123_456.79,
        ];
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ids.push(x as i64 >> (x % 64));
            scores.push(f32::from_bits((x >> 17) as u32));
        }
        while ids.len() < scores.len() {
            ids.push(ids.len() as i64);
        }
        let names = ["even".to_string(), "in \"stock\"".to_string()];
        for (n, views, name) in [
            (0, &[][..], "m"),
            (1, &names[..], "a\"b\n"),
            (ids.len(), &names[..1], "model"),
        ] {
            let r = Reply {
                ids: &ids[..n],
                scores: &scores[..n.min(scores.len())],
                model: ModelInfo { name },
                request_id: "id-1",
                k: n,
                sorted: true,
                views,
                history: History {
                    given: 3,
                    truncated: 1,
                    unknown: 2,
                },
            };
            assert_eq!(r.body(), serde_json::to_vec(&r).unwrap(), "n = {n}");
        }
        // lists of other lengths: each as given
        let r = Reply {
            ids: &[1],
            scores: &[],
            model: ModelInfo { name: "m" },
            request_id: "x",
            k: 1,
            sorted: false,
            views: &[],
            history: History {
                given: 0,
                truncated: 0,
                unknown: 0,
            },
        };
        assert_eq!(r.body(), serde_json::to_vec(&r).unwrap());
    }
}
