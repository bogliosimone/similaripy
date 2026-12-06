//! The writer's own address, `views.write_addr` (LB13): the view writes and
//! reads, JSON over HTTP/1.1, on a thread and runtime of their own (never a
//! serving thread's). Every call needs `SIMILARIPY_VIEWS_TOKEN` when it is
//! set (`App::views_token`), checked before anything else.

use std::io;
use std::net::TcpListener;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::{Extension, Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use serde::Deserialize;
use similaripy_core::serve::view_file::valid_name;
use similaripy_core::serve::views::{Kind, Record};
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::config::secs;
use crate::log;
use crate::{
    App, Code, Fail, THREAD, X_REQUEST_ID, json, read_limited, request_id, views, with_request_id,
};

/// Open connections on the write address; more wait in the OS backlog.
// ponytail: fixed (one writer, a few clients); a key if a deployment needs more
const MAX_CONNECTIONS: usize = 64;

/// The call's request id, set by `guard` for the handlers.
#[derive(Clone)]
struct Id(String);

/// The write address's routes, over `app`.
pub fn write_router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/views", get(crate::views))
        .route(
            "/v1/views/{name}",
            get(get_view)
                .put(put_view)
                .patch(patch_view)
                .delete(delete_view),
        )
        .method_not_allowed_fallback(wrong_method)
        .fallback(not_found)
        .layer(axum::middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app)
}

/// Serves `router` (`write_router(app)`) on `listener` (main binds
/// `views.write_addr`) on the calling thread until `serve` shuts down: then
/// the listener closes and open calls get `timeouts.shutdown_grace`.
pub fn serve_writes(listener: TcpListener, app: Arc<App>, router: Router) -> io::Result<()> {
    // Generated request ids: one past the serving threads' (none shared).
    THREAD.set(app.cfg.server.threads);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let t = &app.cfg.timeouts;
    let (header_read, grace) = (secs(t.header_read), secs(t.shutdown_grace));
    let mut stop = app.stop.subscribe();
    rt.block_on(async {
        listener.set_nonblocking(true)?;
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let mut http = auto::Builder::new(TokioExecutor::new()).http1_only();
        http.http1()
            .timer(TokioTimer::new())
            .header_read_timeout(header_read)
            .max_headers(100);
        let graceful = GracefulShutdown::new();
        let open = Arc::new(Semaphore::new(MAX_CONNECTIONS));
        loop {
            let slot = async {
                let p = open.clone().acquire_owned().await.expect("never closed");
                (p, listener.accept().await)
            };
            let (permit, s) = tokio::select! {
                s = slot => s,
                _ = stop.wait_for(|s| *s) => break,
            };
            let Ok((s, _)) = s else {
                // As `accept`: out of file descriptors fails at once.
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            };
            let svc = TowerToHyperService::new(router.clone());
            let conn = http.serve_connection(TokioIo::new(s), svc).into_owned();
            let conn = graceful.watch(conn);
            tokio::spawn(async move {
                let _permit = permit;
                let _ = conn.await;
            });
        }
        drop(listener);
        if tokio::time::timeout(grace, graceful.shutdown())
            .await
            .is_err()
        {
            log::warning("writes: shutdown_grace over, closing the calls left");
        }
        Ok(())
    })
}

/// Every call: its request id (in and out), the token first (401 with
/// `Connection: close`, nothing else read).
async fn guard(
    State(app): State<Arc<App>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let id = request_id(req.headers().get(X_REQUEST_ID).map(|v| v.as_bytes()));
    if let Some(token) = &app.token {
        let sent = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| bearer(v.as_bytes()));
        if !sent.is_some_and(|s| same(s, token)) {
            let e = "missing or wrong token (Authorization: Bearer, SIMILARIPY_VIEWS_TOKEN)";
            let r = Fail(Code::Unauthorized, e.into()).json(&app, &id);
            return close(with_request_id(r, &id));
        }
    }
    req.extensions_mut().insert(Id(id.clone()));
    with_request_id(next.run(req).await, &id)
}

/// The token of an `Authorization: Bearer <token>` value (scheme in any case).
fn bearer(v: &[u8]) -> Option<&[u8]> {
    let (scheme, token) = v.split_at_checked(7)?;
    scheme.eq_ignore_ascii_case(b"bearer ").then_some(token)
}

/// `a == b` in a time that depends on the length only (no early exit at
/// the first differing byte); the length itself isn't secret.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// The connection closes after `r` (a refused call: its body isn't read).
fn close(mut r: Response) -> Response {
    let v = HeaderValue::from_static("close");
    r.headers_mut().insert(header::CONNECTION, v);
    r
}

/// An error on the write address: no view by the name is a 404 here (a
/// path, not a request's field); a call refused before or while its body
/// was read closes the connection (the rest isn't read).
fn fail(app: &App, f: Fail, id: &str) -> Response {
    let status = match f.0 {
        Code::UnknownView => StatusCode::NOT_FOUND,
        c => c.http(),
    };
    let refused = matches!(
        f.0,
        Code::WriteBusy | Code::BodyTooLarge | Code::BodyTimeout | Code::BadBody
    );
    let r = f.json_as(app, status, id);
    if refused { close(r) } else { r }
}

/// `PUT`'s body (`SetView`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetView {
    ids: Vec<i64>,
    kind: String,
}

/// `PATCH`'s body (`UpdateView`): absent or null = none.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateView {
    #[serde(default)]
    add: Option<Vec<i64>>,
    #[serde(default)]
    remove: Option<Vec<i64>>,
}

/// A write's start: the name, then the write slot (`write_busy` while
/// another write runs, before this one's body is read).
fn start<'a>(app: &'a App, name: &str) -> Result<SemaphorePermit<'a>, Fail> {
    if !valid_name(name) {
        let e = format!("view name {name:?}: 1-64 of a-z 0-9 _ -");
        return Err(Fail(Code::BadViewName, e));
    }
    app.write_slot.try_acquire().map_err(|_| {
        let e = "another view write is running: retry (one at a time)";
        Fail(Code::WriteBusy, e.into())
    })
}

/// A view write's body: `limits.max_view_body_bytes`, `timeouts.view_write`.
async fn body(app: &App, req: axum::extract::Request) -> Result<axum::body::Bytes, Fail> {
    let limit = (
        app.cfg.limits.max_view_body_bytes,
        "limits.max_view_body_bytes",
    );
    let deadline = (secs(app.cfg.timeouts.view_write), "timeouts.view_write");
    read_limited(req, limit, deadline, false).await
}

impl App {
    /// The store (a writer has one: `App::new`'s check).
    fn writable(&self) -> Result<&views::Store, Fail> {
        let e = || Fail(Code::Internal, "a write address without views.path".into());
        self.store.as_ref().ok_or_else(e)
    }

    async fn put_view(&self, name: &str, q: SetView) -> Result<(Record, usize, usize), Fail> {
        let kind = Kind::parse(&q.kind)?;
        let store = self.writable()?;
        let mut reader = self.reader.lock().await;
        let s = self.state();
        let mut sides = (*s.sides).clone();
        let threads = self.cfg.server.threads;
        let (cfg, table) = (&self.cfg.views, &s.table);
        let r = views::put_view(
            store,
            cfg,
            table,
            &mut sides,
            &mut reader,
            threads,
            name,
            kind,
            &q.ids,
        )
        .await;
        self.keep_sides(&s, sides);
        r
    }

    async fn patch_view(&self, name: &str, q: UpdateView) -> Result<(Record, usize, usize), Fail> {
        let store = self.writable()?;
        let mut reader = self.reader.lock().await;
        let s = self.state();
        let mut sides = (*s.sides).clone();
        let threads = self.cfg.server.threads;
        let (add, remove) = (q.add.unwrap_or_default(), q.remove.unwrap_or_default());
        let r = views::patch_view(
            store,
            &self.cfg.views,
            &s.table,
            &mut sides,
            &mut reader,
            threads,
            name,
            &add,
            &remove,
        )
        .await;
        self.keep_sides(&s, sides);
        r
    }

    async fn delete_view(&self, name: &str) -> Result<(), Fail> {
        let store = self.writable()?;
        let mut reader = self.reader.lock().await;
        let s = self.state();
        let mut sides = (*s.sides).clone();
        let r = views::delete_view(store, &s.table, &mut sides, &mut reader, name).await;
        self.keep_sides(&s, sides);
        r
    }
}

/// `PUT /v1/views/{name}`: Python's `set_view`, through the store.
async fn put_view(
    State(app): State<Arc<App>>,
    Extension(Id(id)): Extension<Id>,
    Path(name): Path<String>,
    req: axum::extract::Request,
) -> Response {
    let r = async {
        let _slot = start(&app, &name)?;
        let body = body(&app, req).await?;
        let q: SetView =
            serde_json::from_slice(&body).map_err(|e| Fail(Code::BadJson, e.to_string()))?;
        app.put_view(&name, q).await
    };
    changed(&app, "PUT", r.await, &id)
}

/// `PUT` / `PATCH`'s answer (`ViewChange`) and its log line, or the error.
fn changed(app: &App, op: &str, r: Result<(Record, usize, usize), Fail>, id: &str) -> Response {
    match r {
        Ok((rec, given, unknown)) => {
            log::info(format_args!(
                "write: request {id}: {op} view {:?}: {given} ids given, {unknown} unknown; now \
                 {} version {} ({}), {} ids known, allows {}",
                rec.name,
                rec.kind.as_str(),
                rec.version,
                rec.modified,
                rec.known,
                rec.allowed,
            ));
            json(
                StatusCode::OK,
                &serde_json::json!({
                    "name": rec.name,
                    "kind": rec.kind.as_str(),
                    "version": rec.version,
                    "modified": rec.modified.to_string(),
                    "known": rec.known,
                    "allowed": rec.allowed,
                    "given": given,
                    "unknown": unknown,
                }),
            )
        }
        Err(f) => fail(app, f, id),
    }
}

/// `PATCH /v1/views/{name}`: Python's `update_view`, through the store.
async fn patch_view(
    State(app): State<Arc<App>>,
    Extension(Id(id)): Extension<Id>,
    Path(name): Path<String>,
    req: axum::extract::Request,
) -> Response {
    let r = async {
        let _slot = start(&app, &name)?;
        let body = body(&app, req).await?;
        let q: UpdateView =
            serde_json::from_slice(&body).map_err(|e| Fail(Code::BadJson, e.to_string()))?;
        app.patch_view(&name, q).await
    };
    changed(&app, "PATCH", r.await, &id)
}

/// `DELETE /v1/views/{name}`: Python's `delete_view`, through the store.
async fn delete_view(
    State(app): State<Arc<App>>,
    Extension(Id(id)): Extension<Id>,
    Path(name): Path<String>,
) -> Response {
    let r = async {
        let _slot = start(&app, &name)?;
        app.delete_view(&name).await
    };
    match r.await {
        Ok(()) => {
            log::info(format_args!("write: request {id}: DELETE view {name:?}"));
            StatusCode::NO_CONTENT.into_response()
        }
        Err(f) => fail(&app, f, &id),
    }
}

/// `GET /v1/views/{name}`: Python's `get_view` (the ids the model knows,
/// ascending, and the kind), what `PUT` takes.
async fn get_view(
    State(app): State<Arc<App>>,
    Extension(Id(id)): Extension<Id>,
    Path(name): Path<String>,
) -> Response {
    match app.state().table.get(&name) {
        Ok((kind, ids)) => json(
            StatusCode::OK,
            &serde_json::json!({ "ids": ids, "kind": kind.as_str() }),
        ),
        Err(e) => fail(&app, e.into(), &id),
    }
}

async fn not_found(
    State(app): State<Arc<App>>,
    Extension(Id(id)): Extension<Id>,
    req: axum::extract::Request,
) -> Response {
    let e = format!(
        "{} {}: not a route of the write address (views.write_addr); requests go to \
         server.addr",
        req.method(),
        req.uri().path()
    );
    fail(&app, Fail(Code::NotFound, e), &id)
}

/// A write route asked with a method it doesn't take: 404 `not_found` too.
async fn wrong_method(
    State(app): State<Arc<App>>,
    Extension(Id(id)): Extension<Id>,
    req: axum::extract::Request,
) -> Response {
    let e = format!(
        "{} {}: not a method of the write address (views.write_addr)",
        req.method(),
        req.uri().path()
    );
    fail(&app, Fail(Code::NotFound, e), &id)
}

/// The request address's `/v1/views/{name}` (any method): 404 `not_found`,
/// naming the writer's address.
pub(crate) async fn elsewhere(
    State(app): State<Arc<App>>,
    req: axum::extract::Request,
) -> Response {
    let id = request_id(req.headers().get(X_REQUEST_ID).map(|v| v.as_bytes()));
    let e = format!(
        "{} {}: served on the writer's own address (views.write_addr), not on \
         server.addr",
        req.method(),
        req.uri().path()
    );
    with_request_id(Fail(Code::NotFound, e).json(&app, &id), &id)
}

#[cfg(test)]
mod tests {
    use super::{bearer, same};

    #[test]
    fn token_checks() {
        assert_eq!(bearer(b"Bearer abc"), Some(&b"abc"[..]));
        assert_eq!(bearer(b"bEaReR abc"), Some(&b"abc"[..]));
        assert_eq!(bearer(b"Basic abc"), None);
        assert_eq!(bearer(b"Bearer"), None);
        assert!(same(b"abc", b"abc"));
        assert!(!same(b"abc", b"abd"));
        assert!(!same(b"abc", b"ab"));
        assert!(!same(b"", b"a"));
    }
}
