//! `SparseKnn`, the public serving API: the README's workflow with the numbers
//! `tests/test_serve.py::test_same_numbers_as_the_rust_crate` asserts in
//! Python, and each method against the engine under it.

use similaripy_core::normalization::{Axis, Bm25, bm25};
use similaripy_core::preprocessing::{
    Csr, Duplicates, Histories, Interactions, interactions_to_histories, interactions_to_urm,
};
use similaripy_core::serving::{
    BatchRequest, Build, History, Lists, Model, RecommendOptions, Request, ScoreBatchRequest,
    ScoreRequest, SparseKnn, ViewKind, ViewTable, ViewUpdate, Worker, recommend_batch, score_batch,
};
use similaripy_core::similarity::{Options, similarity};
use similaripy_core::{BlockSize, Error, Reason};

const HISTORY: [i64; 2] = [101, 104];

/// The README's S and item ids.
fn readme() -> (Csr, Vec<i64>) {
    let users = [10, 10, 20, 20, 30, 30, 40, 40, 40, 50, 50, 60, 60, 70, 70];
    let items = [
        101, 102, 103, 105, 101, 103, 101, 102, 104, 102, 105, 104, 105, 103, 104,
    ];
    let log = Interactions::new(&users, &items);
    let (urm, _, item_ids) = interactions_to_urm(&log, Duplicates::Sum).unwrap();
    let urm = bm25(&urm, Axis::Rows, &Bm25::default()).unwrap();
    let s = similarity(urm.t(), &urm, &Options::cosine().k(50)).unwrap();
    (s, item_ids)
}

fn close(a: &[f32], b: &[f32]) {
    let near = |(x, y): (&f32, &f32)| (x - y).abs() < 1e-5;
    assert!(
        a.len() == b.len() && a.iter().zip(b).all(near),
        "{a:?} {b:?}"
    );
}

fn reason<T: std::fmt::Debug>(r: Result<T, Error>) -> (Reason, String) {
    match r {
        Err(Error::Request(why, m)) => (why, m),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn same_numbers_as_python() {
    let (s, item_ids) = readme();
    let model = SparseKnn::new(s.t(), &Build::default().ids(&item_ids)).unwrap();
    let top3 = RecommendOptions::default().k(3);
    let (ids, scores) = model.recommend(&HISTORY, &top3).unwrap();
    assert_eq!(ids, [102, 103, 105]);
    close(&scores, &[0.888391, 0.702886, 0.351443]);

    let weighted = History::from(&HISTORY).weights(&[2.0, 0.5]);
    let (ids, scores) = model.recommend(weighted, &top3).unwrap();
    assert_eq!(ids, [102, 103, 105]);
    close(&scores, &[1.388391, 0.878607, 0.175721]);

    model
        .set_view("in-stock", &[102, 103], ViewKind::Include)
        .unwrap();
    let in_stock = top3.views(&["in-stock"]);
    assert_eq!(model.recommend(&HISTORY, &in_stock).unwrap().0, [102, 103]);

    let scores = model.score(&HISTORY, &[102, 103, 999], &[]).unwrap();
    close(&scores, &[0.888391, 0.702886, 0.0]);
}

/// The server's defaults (`Request`) and Python's (`RecommendOptions`, checked
/// in `tests/test_serve.py`).
#[test]
fn same_defaults_as_the_engine() {
    let (o, r) = (RecommendOptions::default(), Request::default());
    assert_eq!(
        (o.k, o.exclude_history, o.sorted),
        (r.k, r.exclude_history, r.sorted)
    );
}

/// Every option and method = the engine's call with the same values, bit for
/// bit, on two block sizes.
#[test]
fn same_as_the_engine() {
    let (s, item_ids) = readme();
    let build = Build::default().ids(&item_ids);
    let engine = Model::new(s.t(), &build).unwrap();
    let table = ViewTable::new(&engine);
    table.set("few", ViewKind::Include, &[102, 105]).unwrap();
    table.set("no-105", ViewKind::Exclude, &[105]).unwrap();
    let now = table.load_full();

    let lists = Lists {
        offsets: &[0, 2, 2, 3],
        ids: &[101, 104, 105],
    };
    let w = [0.5f32, 2.0, 1.0];
    let histories: Histories = [
        (&lists.ids[..2], &w[..2]),
        (&[], &[]),
        (&lists.ids[2..], &w[2..]),
    ]
    .into_iter()
    .collect();
    let to_score = [vec![102], vec![101, 103], vec![104]];
    let to_score_flat = Lists {
        offsets: &[0, 1, 3, 4],
        ids: &[102, 101, 103, 104],
    };
    for block in [BlockSize::Auto, BlockSize::Size(2.try_into().unwrap())] {
        let model = SparseKnn::new(s.t(), &build).unwrap().block_size(block);
        model
            .set_view("few", &[102, 105], ViewKind::Include)
            .unwrap();
        model.set_view("no-105", &[105], ViewKind::Exclude).unwrap();
        let d = RecommendOptions::default();
        let (keep, drop) = ([102i64, 103], [103i64]);
        for o in [
            d,
            d.k(1),
            d.exclude_history(false),
            d.include_ids(&keep),
            d.exclude_ids(&drop),
            d.views(&["few"]),
            d.views(&["few", "no-105"]),
            d.sorted(false),
        ] {
            let views = now.models(o.views).unwrap();
            let batch = BatchRequest {
                histories: lists,
                weights: Some(&w),
                k: o.k,
                exclude_history: o.exclude_history,
                include_ids: o.include_ids,
                exclude_ids: o.exclude_ids,
                sorted: o.sorted,
                views: &views,
            };
            let out = model.recommend_batch(&histories, &o).unwrap();
            assert_eq!(
                out,
                recommend_batch(&engine, block, &batch).unwrap(),
                "{o:?}"
            );
            assert!(out.get(3).is_none());
            for u in 0..3 {
                let r = lists.offsets[u] as usize..lists.offsets[u + 1] as usize;
                let h = History::from(&lists.ids[r.clone()]).weights(&w[r]);
                let req = Request {
                    history: h.ids,
                    weights: h.weights,
                    k: o.k,
                    exclude_history: o.exclude_history,
                    include_ids: o.include_ids,
                    exclude_ids: o.exclude_ids,
                    sorted: o.sorted,
                    views: &views,
                };
                let mut want = (vec![], vec![]);
                Worker::new(&engine, block, usize::MAX)
                    .recommend(&engine, &req, &mut want.0, &mut want.1)
                    .unwrap();
                assert_eq!(model.recommend(h, &o).unwrap(), want, "{o:?}");
                if o.sorted {
                    assert_eq!(out.get(u).unwrap(), (&want.0[..], &want.1[..]));
                }

                let req = ScoreRequest {
                    history: h.ids,
                    weights: h.weights,
                    ids: &item_ids,
                    views: &views,
                };
                let mut want = vec![];
                Worker::new(&engine, block, usize::MAX)
                    .score(&engine, &req, &mut want)
                    .unwrap();
                assert_eq!(model.score(h, &item_ids, o.views).unwrap(), want);
            }
            let batch = ScoreBatchRequest {
                histories: lists,
                weights: Some(&w),
                ids: to_score_flat,
                views: &views,
            };
            let out = model.score_batch(&histories, &to_score, o.views).unwrap();
            assert_eq!(out.scores(), score_batch(&engine, block, &batch).unwrap());
            assert_eq!(out.offsets(), to_score_flat.offsets);
        }
    }
}

/// A log's histories go into the batch calls as they are, weights included.
#[test]
fn histories_of_a_log() {
    let (s, ids) = readme();
    let model = SparseKnn::new(&s, &Build::default().ids(&ids)).unwrap();
    let (users, items) = ([9, 4, 9], [101, 105, 104]);
    let (user_ids, h) = interactions_to_histories(&users, &items, Some(&[1.0, 2.0, 0.5])).unwrap();
    assert_eq!(user_ids, [4, 9]);
    let users: [(&[i64], &[f32]); 2] = [(&[105], &[2.0]), (&[101, 104], &[1.0, 0.5])];
    let o = RecommendOptions::default();
    let out = model.recommend_batch(&h, &o).unwrap();
    let by_hand = users.into_iter().collect();
    assert_eq!(out, model.recommend_batch(&by_hand, &o).unwrap());
    assert!(!out.ids().is_empty());
}

#[test]
fn views_by_name() {
    let (s, item_ids) = readme();
    let model = SparseKnn::new(s.t(), &Build::default().ids(&item_ids)).unwrap();
    let nope = RecommendOptions::default().views(&["nope"]);
    let missing = (Reason::UnknownView, "no view named \"nope\"".to_string());
    let no_ids: [Vec<i64>; 0] = [];
    let none: Histories = no_ids.iter().collect();
    assert_eq!(reason(model.recommend(&HISTORY, &nope)), missing);
    assert_eq!(reason(model.recommend_batch(&none, &nope)), missing);
    assert_eq!(reason(model.score(&HISTORY, &[102], &["nope"])), missing);
    assert_eq!(
        reason(model.score_batch(&none, &no_ids, &["nope"])),
        missing
    );
    assert_eq!(reason(model.get_view("nope")), missing);
    assert_eq!(reason(model.delete_view("nope")), missing);
    let update = ViewUpdate::default().add(&[102]);
    assert_eq!(reason(model.update_view("nope", &update)), missing);

    let c = model
        .set_view("v", &[103, 102, 999], ViewKind::Include)
        .unwrap();
    assert_eq!((c.given, c.unknown, c.record.version), (3, 1, 1));
    let swap = ViewUpdate::default().add(&[105]).remove(&[103]);
    model.update_view("v", &swap).unwrap();
    assert_eq!(
        model.get_view("v").unwrap(),
        (vec![102, 105], ViewKind::Include)
    );
    let records = model.list_views();
    assert_eq!(records.len(), 1);
    assert_eq!((&records[0].name[..], records[0].version), ("v", 2));
    model.delete_view("v").unwrap();
    assert!(model.list_views().is_empty());
}

#[test]
fn save_and_load() {
    let (s, item_ids) = readme();
    let model = SparseKnn::new(s.t(), &Build::default().ids(&item_ids)).unwrap();
    model.set_view("v", &[102], ViewKind::Include).unwrap();
    let dir = std::env::temp_dir().join(format!("similaripy-knn-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    model.save_model(&dir).unwrap();
    assert!(model.save_model(&dir).is_err(), "never replaced");
    let o = RecommendOptions::default();
    // SAFETY: nothing changes the files while the mapped model is alive.
    // Miri can't map files.
    let mapped = (!cfg!(miri)).then(|| unsafe { SparseKnn::load_model_mapped(&dir) }.unwrap());
    for loaded in std::iter::once(SparseKnn::load_model(&dir).unwrap()).chain(mapped) {
        assert_eq!(
            loaded.recommend(&HISTORY, &o).unwrap(),
            model.recommend(&HISTORY, &o).unwrap()
        );
        assert!(loaded.list_views().is_empty());
        assert_eq!(loaded.ids(), Some(&item_ids[..]));
        assert_eq!((loaded.n_ids(), loaded.n_recommendable()), (5, 5));
    }
    // A broken array, then a broken meta.json: the model's fault, not the
    // caller's input; a missing file is `Io`.
    for (file, bytes) in [
        ("pairs.npy", &b"{"[..]),
        ("meta.json", b"{"),
        ("meta.json", b"{\"a\": \"\xff\"}"), // not UTF-8
    ] {
        std::fs::write(dir.join(file), bytes).unwrap();
        let e = SparseKnn::load_model(&dir).unwrap_err();
        assert!(matches!(e, Error::InvalidModel(_)), "{file}: {e:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
    let e = SparseKnn::load_model(&dir).unwrap_err();
    assert!(
        matches!(e, Error::Io(std::io::ErrorKind::NotFound, _)),
        "{e:?}"
    );
}

#[test]
fn bad_lists_say_what_is_wrong() {
    let (s, item_ids) = readme();
    let build = Build::default().ids(&item_ids);
    let ids = [101, 104, 105];
    // The engine's flat lists (Python's arrays).
    let engine = Model::new(s.t(), &build).unwrap();
    for offsets in [&[][..], &[1, 3], &[0, 2, 1, 3], &[0, 2]] {
        let b = BatchRequest {
            histories: Lists { offsets, ids: &ids },
            ..BatchRequest::default()
        };
        let e = recommend_batch(&engine, BlockSize::Auto, &b).unwrap_err();
        let e = e.to_string();
        assert!(e.contains("histories: offsets must start at 0"), "{e}");
    }
    let model = SparseKnn::new(s.t(), &build).unwrap();
    let two: Histories = [&ids[..1], &ids[1..]].into_iter().collect();
    let e = model
        .score_batch(&two, &[ids], &[])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("ids: one list per user expected (2), got 1"),
        "{e}"
    );
}

#[test]
fn list_results_iterate_by_user() {
    let (s, item_ids) = readme();
    let model = SparseKnn::new(s.t(), &Build::default().ids(&item_ids)).unwrap();
    // The second user has no history: an empty list, not a missing one.
    let lists: Histories = [vec![101, 104], vec![], vec![105]].iter().collect();
    let out = model
        .recommend_batch(&lists, &RecommendOptions::default())
        .unwrap();
    assert_eq!((out.len(), out.is_empty()), (3, false));
    let all: Vec<_> = out.iter().collect();
    assert_eq!(all.len(), 3);
    assert!((0..3).all(|u| Some(all[u]) == out.get(u)));
    assert!(all[1].0.is_empty());

    let (_, h) = interactions_to_histories(&[20, 10, 20], &[7, 5, 7], None).unwrap();
    assert_eq!((h.len(), h.is_empty()), (2, false));
    let ids: Vec<_> = h.iter().map(|(ids, _)| ids).collect();
    assert_eq!(ids, [&[5][..], &[7, 7]]);
    let parts = (vec![0, 1, 3], vec![5, 7, 7], vec![1.0; 3]);
    assert_eq!((h.offsets(), h.ids()), (&parts.0[..], &parts.1[..]));
    assert_eq!(h.into_parts(), parts);
}

/// Users chosen, reordered or cut from a batch, and lists of one's own: each
/// user's answer is the single call's.
#[test]
fn collected_histories() {
    let (s, item_ids) = readme();
    let model = SparseKnn::new(s.t(), &Build::default().ids(&item_ids)).unwrap();
    let (users, items) = ([9, 4, 9, 7], [101, 105, 104, 102]);
    let w = [1.0, 2.0, 0.5, 3.0];
    let (_, h) = interactions_to_histories(&users, &items, Some(&w)).unwrap();
    assert_eq!(h.iter().collect::<Histories>(), h);

    let o = RecommendOptions::default();
    let order = [2, 9, 0]; // 9: no such user, an empty history
    let some: Histories = order
        .iter()
        .map(|&u| h.get(u).unwrap_or_default())
        .collect();
    let candidates = [vec![102, 103], vec![], vec![105, 101, 999]];
    let own: Histories = candidates.iter().collect();
    assert_eq!(own.weights(), [1.0; 5]);
    let recs = model.recommend_batch(&some, &o).unwrap();
    let scores = model.score_batch(&some, &candidates, &[]).unwrap();
    assert_eq!((recs.len(), scores.len(), scores.is_empty()), (3, 3, false));
    assert_eq!(scores.iter().count(), 3);
    for (u, &from) in order.iter().enumerate() {
        let one = h.get(from).unwrap_or_default();
        let (ids, s) = model.recommend(one, &o).unwrap();
        assert_eq!(recs.get(u).unwrap(), (&ids[..], &s[..]));
        let s = model.score(one, &candidates[u], &[]).unwrap();
        assert_eq!(scores.get(u).unwrap(), s);
    }
    assert!(scores.get(3).is_none());

    // Slices are lists too; nothing collected = no users.
    let halves: Histories = [1, 2, 3, 4].chunks(2).collect();
    assert_eq!(halves, [vec![1, 2], vec![3, 4]].iter().collect());
    let none: Histories = h.iter().take(0).collect();
    assert_eq!((none.len(), none.offsets()), (0, &[0][..]));
    assert!(model.recommend_batch(&none, &o).unwrap().is_empty());
}

#[test]
#[should_panic(expected = "one weight per history id")]
fn collected_weights_must_match() {
    // The totals agree: only the per-user check sees it.
    let users = [(&[1i64, 2][..], &[1.0f32][..]), (&[3], &[1.0, 1.0])];
    let _ = users.into_iter().collect::<Histories>();
}
