//! The views store end to end on one backend: S3 when `SIMILARIPY_TEST_S3`
//! is set (`s3://BUCKET[/PREFIX]`, credentials and endpoint from `AWS_*`:
//! CI's local S3-compatible server), else a temp folder. Views written to
//! the store (as the writer will) load at start, a changed file is
//! installed at the next check, an unchanged store installs nothing, a bad
//! file is listed with its error, a file gone two checks in a row is
//! removed, a swap reads every view again.

use std::path::PathBuf;
use std::sync::Arc;

use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::prefix::PrefixStore;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use similaripy_core::CsrView;
use similaripy_core::serve::view_file::ViewFile;
use similaripy_core::serve::views::{Kind, Modified};
use similaripy_core::serve::{ItemOrder, Model};
use similaripy_server::{App, Config};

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
    let s = CsrView::new("S", &indptr, &indices, &data, N).unwrap();
    let ext = (0..N as i64).map(|i| 1000 + 7 * i).collect();
    Model::new(s, Some(ext), None, ItemOrder::Auto).unwrap()
}

fn file(kind: Kind, version: u64, ids: &[i64]) -> PutPayload {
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
fn line<'a>(lines: &'a [String], name: &str) -> Option<&'a String> {
    lines
        .iter()
        .find(|l| l.starts_with(&format!("view {name:?}:")))
}

#[test]
fn views_follow_the_store() {
    let unique = format!(
        "run-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_micros()
    );
    // The store as the test writes it, and the server's views.path.
    let (store, path, _dir): (Arc<dyn ObjectStore>, String, Option<tempdir::Dir>) =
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
                let d = tempdir::Dir::new(&unique);
                let fs = LocalFileSystem::new_with_prefix(&d.0).unwrap();
                let p = d.0.display().to_string();
                (Arc::new(fs), p, Some(d))
            }
        };
    let at = |name: &str| Path::from(format!("{name}.view"));
    let even: Vec<i64> = (0..N as i64).step_by(2).map(|i| 1000 + 7 * i).collect();
    let odd: Vec<i64> = (1..N as i64).step_by(2).map(|i| 1000 + 7 * i).collect();
    let head: Vec<i64> = (0..10).map(|i| 1000 + 7 * i).collect();
    rt().block_on(async {
        store
            .put(&at("even"), file(Kind::Include, 1, &even))
            .await
            .unwrap();
        store
            .put(&at("head"), file(Kind::Exclude, 2, &head))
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
    assert_eq!(
        lines.iter().filter(|l| l.starts_with("view ")).count(),
        3,
        "{lines:?}"
    );

    rt().block_on(async {
        assert!(!app.reload_views().await, "nothing changed");
        // A new state of `even` and a fixed `bad`: installed at the next check.
        store
            .put(&at("even"), file(Kind::Include, 3, &odd))
            .await
            .unwrap();
        store
            .put(&at("bad"), file(Kind::Exclude, 4, &[1000]))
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
