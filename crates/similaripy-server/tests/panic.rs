//! A panic is counted: a file (process) of its own, the count is the process's.

use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;

use axum::routing::get;
use similaripy_core::serving::Model;
use similaripy_server::client::{connect, metric, send};
use similaripy_server::config::LogFormat;
use similaripy_server::{App, Config, log, router, serve};

async fn panics() -> &'static str {
    panic!("a test panic")
}

#[test]
fn a_panic_counts_as_an_internal_error() {
    log::init(LogFormat::Text);
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/sparseknn-format1");
    let mut cfg = Config::default();
    cfg.server.threads = 1;
    let app = Arc::new(App::new(Model::load(&model).unwrap(), cfg).unwrap());
    let r = router(app.clone()).route("/panic", get(panics));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || serve(listener, None, app, r, std::future::pending()));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        // The client sees its connection drop; the alert's metric sees it.
        let mut c = connect(addr).await.unwrap();
        assert!(send(&mut c, "/panic", None).await.is_err());
        let mut c = connect(addr).await.unwrap();
        let (_, m) = send(&mut c, "/metrics", None).await.unwrap();
        let m = String::from_utf8_lossy(&m);
        let line = "similaripy_server_errors_total{code=\"internal\"}";
        assert_eq!(metric(&m, line), Some(1.0), "{m}");
    });
}
