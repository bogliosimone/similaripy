//! The views store end to end on one backend: S3 when `SIMILARIPY_TEST_S3`
//! is set (`s3://BUCKET[/PREFIX]`, credentials and endpoint from `AWS_*`:
//! CI's local S3-compatible server), else a temp folder. Views written to
//! the store (as the writer will) load at start, a changed file is
//! installed at the next check, an unchanged store installs nothing, a bad
//! file is listed with its error, a file gone two checks in a row is
//! removed, a swap reads every view again. A writer and two readers on one
//! store: every write reaches both readers within two check intervals, a
//! delete within three (gone two checks in a row).

use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::{Method, StatusCode};
use bytes::Bytes;

use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::prefix::PrefixStore;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use serde_json::Value;
use similaripy_core::preprocessing::Sparse;
use similaripy_core::serving::{Build, Model};
use similaripy_core::serving::{Modified, ViewKind};
use similaripy_server::log::Level;
use similaripy_server::view_file::ViewFile;
use similaripy_server::{App, Config, client, router, serve, serve_writes, write_router};

const N: usize = 40;

/// N items, ids 1000 + 7i, a few similarities each.
fn model() -> Model {
    let (mut indptr, mut indices, mut data) = (vec![0i64], vec![], vec![]);
    for i in 0..N {
        let mut cols = [(i + 1) % N, (i + 3) % N, (i + 7) % N];
        cols.sort_unstable();
        for c in cols {
            indices.push(c as i32);
            data.push(1.0 + c as f32 / 8.0);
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

fn file(kind: ViewKind, version: u64, ids: &[i64]) -> PutPayload {
    let f = ViewFile {
        kind,
        version,
        modified: Modified::from_micros(1_764_000_000_000_000 + version).unwrap(),
        ids: ids.to_vec(),
    };
    PutPayload::from(f.encode())
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// The view `name`'s start-up / describe line.
fn line<'a>(lines: &'a [(Level, String)], name: &str) -> Option<&'a String> {
    lines
        .iter()
        .map(|(_, l)| l)
        .find(|l| l.starts_with(&format!("view {name:?}:")))
}

/// A name no other run or test uses (a shared bucket keeps every run's
/// prefix apart; the tests of one run go in parallel).
fn unique(test: &str) -> String {
    format!(
        "run-{}-{}-{test}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_micros()
    )
}

/// The store as the test writes it, the server's `views.path`, and the temp
/// folder kept alive (when not on S3).
fn backend(unique: &str) -> (Arc<dyn ObjectStore>, String, Option<tempdir::Dir>) {
    match std::env::var("SIMILARIPY_TEST_S3") {
        Ok(url) => {
            let url = format!("{}/{unique}", url.trim_end_matches('/'));
            let rest = url.strip_prefix("s3://").expect("s3://BUCKET[/PREFIX]");
            let (bucket, prefix) = rest.split_once('/').unwrap();
            let s3 = AmazonS3Builder::from_env()
                .with_bucket_name(bucket)
                .build()
                .unwrap();
            (Arc::new(PrefixStore::new(s3, prefix)), url, None)
        }
        Err(_) => {
            let d = tempdir::Dir::new(unique);
            let fs = LocalFileSystem::new_with_prefix(&d.0).unwrap();
            let p = d.0.display().to_string();
            (Arc::new(fs), p, Some(d))
        }
    }
}

#[test]
fn views_follow_the_store() {
    let (store, path, _dir) = backend(&unique("follow"));
    let at = |name: &str| Path::from(format!("{name}.view"));
    let even: Vec<i64> = (0..N as i64).step_by(2).map(|i| 1000 + 7 * i).collect();
    let odd: Vec<i64> = (1..N as i64).step_by(2).map(|i| 1000 + 7 * i).collect();
    let head: Vec<i64> = (0..10).map(|i| 1000 + 7 * i).collect();
    rt().block_on(async {
        store
            .put(&at("even"), file(ViewKind::Include, 1, &even))
            .await
            .unwrap();
        store
            .put(&at("head"), file(ViewKind::Exclude, 2, &head))
            .await
            .unwrap();
        store
            .put(&at("bad"), PutPayload::from_static(b"x\n"))
            .await
            .unwrap();
        store
            .put(&Path::from("notes.md"), PutPayload::from_static(b"#"))
            .await
            .unwrap();
    });

    let mut cfg = Config::default();
    cfg.server.threads = 1;
    cfg.views.path = PathBuf::from(&path);
    cfg.views.reload_interval = 0.0;
    let app = App::new(model(), cfg).unwrap();
    let lines = app.describe_views();
    let even_line = line(&lines, "even").expect("even loaded");
    assert!(
        even_line.contains("include version 1") && even_line.contains(&format!("allows {}", N / 2)),
        "{lines:?}"
    );
    assert!(
        line(&lines, "head")
            .unwrap()
            .contains(&format!("allows {}", N - 10))
    );
    let bad = line(&lines, "bad").unwrap();
    assert!(
        bad.contains("line 1") && bad.contains("not served"),
        "{bad}"
    );
    // A view not served is an error line, the served ones info.
    let errors: Vec<_> = lines.iter().filter(|(l, _)| *l == Level::Error).collect();
    assert!(errors.len() == 1 && errors[0].1 == *bad, "{lines:?}");
    assert_eq!(
        lines.iter().filter(|(_, l)| l.starts_with("view ")).count(),
        3,
        "{lines:?}"
    );

    rt().block_on(async {
        assert!(!app.reload_views().await, "nothing changed");
        // A new state of `even` and a fixed `bad`: installed at the next check.
        store
            .put(&at("even"), file(ViewKind::Include, 3, &odd))
            .await
            .unwrap();
        store
            .put(&at("bad"), file(ViewKind::Exclude, 4, &[1000]))
            .await
            .unwrap();
        assert!(app.reload_views().await);
        assert!(!app.reload_views().await, "already read");
        let lines = app.describe_views();
        assert!(
            line(&lines, "even").unwrap().contains("version 3"),
            "{lines:?}"
        );
        assert!(
            line(&lines, "bad")
                .unwrap()
                .contains(&format!("allows {}", N - 1))
        );
        // Gone: removed after two checks.
        store.delete(&at("head")).await.unwrap();
        assert!(!app.reload_views().await, "one check absent");
        assert!(line(&app.describe_views(), "head").is_some());
        assert!(app.reload_views().await);
        assert!(line(&app.describe_views(), "head").is_none());
        // A swap reads every view again over the new model.
        app.swap(model()).await.unwrap();
        let lines = app.describe_views();
        assert!(
            line(&lines, "even").unwrap().contains("version 3"),
            "{lines:?}"
        );
        assert!(
            line(&lines, "bad").unwrap().contains("version 4"),
            "{lines:?}"
        );
        // Clean up the run's prefix.
        for name in ["even", "bad"] {
            store.delete(&at(name)).await.unwrap();
        }
        store.delete(&Path::from("notes.md")).await.unwrap();
    });
}

/// `cfg` served on a free port: (request address, the app).
fn start(cfg: Config) -> (SocketAddr, Arc<App>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Arc::new(App::new(model(), cfg).unwrap());
    let (r, a) = (router(app.clone()), app.clone());
    std::thread::spawn(move || serve(listener, a, r, std::future::pending()));
    (addr, app)
}

/// One call on a new connection: (status, JSON body or null).
async fn call(
    at: SocketAddr,
    method: Method,
    path: &str,
    body: Option<String>,
) -> (StatusCode, Value) {
    let mut c = client::connect(at).await.unwrap();
    let (s, _, b) = client::call(&mut c, method, path, body.map(Bytes::from), &[])
        .await
        .unwrap();
    (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

/// A write on the write address `w`: its answer's (`version`, `modified`).
async fn write(w: SocketAddr, method: Method, name: &str, body: String) -> (Value, Value) {
    let (s, b) = call(w, method, &format!("/v1/views/{name}"), Some(body)).await;
    assert_eq!(s, StatusCode::OK, "{b}");
    (b["version"].clone(), b["modified"].clone())
}

/// View `name`'s (`version`, `modified`) as `at` lists it; None: not listed.
async fn listed(at: SocketAddr, name: &str) -> Option<(Value, Value)> {
    let (s, b) = call(at, Method::GET, "/v1/views", None).await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let views = b["views"].as_array().unwrap();
    let e = views.iter().find(|e| e["name"] == name)?;
    Some((e["version"].clone(), e["modified"].clone()))
}

/// Each reader lists `want` for `name` within `within` of the call.
async fn both_see(
    readers: [SocketAddr; 2],
    name: &str,
    want: Option<(Value, Value)>,
    within: Duration,
) {
    let end = Instant::now() + within;
    for r in readers {
        loop {
            let got = listed(r, name).await;
            if got == want {
                break;
            }
            assert!(
                Instant::now() < end,
                "{r}: {name:?} listed as {got:?}, want {want:?} within {within:?}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

#[test]
fn a_writer_and_two_readers() {
    let (_, path, _dir) = backend(&unique("writer"));
    let every = 0.5;
    let cfg = || {
        let mut c = Config::default();
        c.server.threads = 1;
        c.views.path = PathBuf::from(&path);
        c.views.reload_interval = every;
        c
    };
    let readers = [start(cfg()).0, start(cfg()).0];
    let mut wcfg = cfg();
    wcfg.views.write_addr = "127.0.0.1:0".into();
    let (_, writer) = start(wcfg);
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let w = l.local_addr().unwrap();
    let (r, a) = (write_router(writer.clone()), writer.clone());
    std::thread::spawn(move || serve_writes(l, a, r));

    // A write: at the next check of each reader (one interval, plus the
    // check); a delete: two checks absent.
    let interval = Duration::from_secs_f64(every);
    let (written, deleted) = (2 * interval, 3 * interval);
    let item = |i: usize| 1000 + 7 * i as i64;
    let json = |ids: &[i64]| serde_json::to_string(ids).unwrap();
    let even: Vec<i64> = (0..N).step_by(2).map(item).collect();
    let head: Vec<i64> = (0..10).map(item).collect();
    rt().block_on(async {
        let body = format!(r#"{{"ids": {}, "kind": "include"}}"#, json(&even));
        let a1 = write(w, Method::PUT, "a", body).await;
        both_see(readers, "a", Some(a1.clone()), written).await;
        // Served, not only listed: every id each reader answers is even.
        let req = r#"{"history": [1000, 1007, 1014], "k": 50, "views": ["a"]}"#;
        for r in readers {
            let (s, b) = call(r, Method::POST, "/v1/recommend", Some(req.into())).await;
            assert_eq!(s, StatusCode::OK, "{b}");
            let ids = b["ids"].as_array().unwrap();
            let even_id = |i: &Value| (i.as_i64().unwrap() - 1000) / 7 % 2 == 0;
            assert!(!ids.is_empty() && ids.iter().all(even_id), "{b}");
        }

        let body = format!(r#"{{"ids": {}, "kind": "exclude"}}"#, json(&head));
        let b1 = write(w, Method::PUT, "b", body).await;
        both_see(readers, "b", Some(b1), written).await;

        // PATCH: a new version on both readers.
        let body = format!(r#"{{"add": [{}], "remove": [{}]}}"#, item(1), item(0));
        let a2 = write(w, Method::PATCH, "a", body).await;
        assert_eq!(a2.0, 2);
        both_see(readers, "a", Some(a2.clone()), written).await;
        // The same set again: no write, the version and `modified` kept.
        let mut set = even[1..].to_vec();
        set.push(item(1));
        let body = format!(r#"{{"ids": {}, "kind": "include"}}"#, json(&set));
        assert_eq!(write(w, Method::PUT, "a", body).await, a2);

        let (s, b) = call(w, Method::DELETE, "/v1/views/b", None).await;
        assert_eq!(s, StatusCode::NO_CONTENT, "{b}");
        both_see(readers, "b", None, deleted).await;
        assert_eq!(listed(readers[0], "a").await, Some(a2));

        // Clean up the run's prefix.
        let (s, _) = call(w, Method::DELETE, "/v1/views/a", None).await;
        assert_eq!(s, StatusCode::NO_CONTENT);
    });
}

mod tempdir {
    /// A folder in the temp dir, removed on drop.
    pub struct Dir(pub std::path::PathBuf);

    impl Dir {
        pub fn new(name: &str) -> Self {
            let d = std::env::temp_dir().join(format!("similaripy-store-{name}"));
            std::fs::create_dir_all(&d).unwrap();
            Self(d)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
