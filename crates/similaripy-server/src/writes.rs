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
use axum::response::Response;
use axum::routing::get;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use tokio::sync::Semaphore;

use crate::config::secs;
use crate::{App, Code, Fail, THREAD, X_REQUEST_ID, json, request_id, with_request_id};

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
        .route("/v1/views/{name}", get(get_view))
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
            eprintln!("similaripy-server: writes: shutdown_grace over, closing the calls left");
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
            let r = Fail(Code::Unauthorized, e.into()).json(&id);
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
/// path, not a request's field).
fn fail(f: Fail, id: &str) -> Response {
    let status = match f.0 {
        Code::UnknownView => StatusCode::NOT_FOUND,
        c => c.http(),
    };
    f.json_as(status, id)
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
        Err(e) => fail(e.into(), &id),
    }
}

async fn not_found(Extension(Id(id)): Extension<Id>, req: axum::extract::Request) -> Response {
    let e = format!(
        "{} {}: not a route of the write address (views.write_addr); requests go to \
         server.addr",
        req.method(),
        req.uri().path()
    );
    fail(Fail(Code::NotFound, e), &id)
}

/// The request address's `/v1/views/{name}` (any method): 404 `not_found`,
/// naming the writer's address.
pub(crate) async fn elsewhere(req: axum::extract::Request) -> Response {
    let id = request_id(req.headers().get(X_REQUEST_ID).map(|v| v.as_bytes()));
    let e = format!(
        "{} {}: served on the writer's own address (views.write_addr), not on \
         server.addr",
        req.method(),
        req.uri().path()
    );
    with_request_id(Fail(Code::NotFound, e).json(&id), &id)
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
