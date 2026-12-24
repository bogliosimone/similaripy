//! From an interaction log to a saved recommender: a time split, decay weights,
//! a parameter search, live recommendations with views, save and load.
//!
//! `cargo run --release --example end_to_end`

use std::collections::HashSet;
use std::error::Error;

use similaripy_core::normalization::{Axis, Bm25, bm25};
use similaripy_core::preprocessing::{
    Decay, Duplicates, Events, Histories, Interactions, ReferenceTime, Sparse,
    interactions_to_histories, interactions_to_urm, rank_decay, time_decay, urm_to_histories,
};
use similaripy_core::serving::{
    Build, History, RecommendOptions, ScoredLists, SparseKnn, ViewKind, ViewUpdate,
};
use similaripy_core::similarity::{Options, Shrink, similarity};

const DAY: i64 = 86_400; // seconds

/// An interaction log: one user, item and time (epoch seconds) per event.
#[derive(Default)]
struct Log {
    users: Vec<i64>,
    items: Vec<i64>,
    times: Vec<i64>,
}

impl Log {
    fn push(&mut self, user: i64, item: i64, time: i64) {
        self.users.push(user);
        self.items.push(item);
        self.times.push(time);
    }
}

/// 9000 events in time order: 300 users, 200 items in 8 groups; each user likes one group, then
/// moves to the next.
fn make_log() -> Log {
    let mut state = 42;
    let mut rand = |n: i64| {
        state = (state * 1_103_515_245 + 12_345) % (1 << 31);
        (state >> 16) % n
    };
    let mut log = Log::default();
    for event in 0..9_000 {
        let user = rand(300);
        let group = (user + event / 4_500) % 8;
        let item = if rand(100) < 70 {
            group + 8 * rand(25).min(rand(25))
        } else {
            rand(200)
        };
        log.push(
            100_003 + 17 * user,
            5_000_011 + 37 * item,
            1_750_000_000 + 1_700 * event,
        );
    }
    log
}

/// Mean NDCG@10, one list of ids per user on both sides.
fn ndcg_at_10(recommended: &ScoredLists, held_out: &Histories) -> f64 {
    let gain = |rank: usize| 1.0 / (rank as f64 + 2.0).log2();
    let mut total = 0.0;
    for ((ids, _), (relevant, _)) in recommended.iter().zip(held_out.iter()) {
        let relevant: HashSet<_> = relevant.iter().collect();
        let dcg: f64 = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| relevant.contains(id))
            .map(|(rank, _)| gain(rank))
            .sum();
        let ideal: f64 = (0..relevant.len().min(10)).map(gain).sum();
        total += dcg / ideal;
    }
    total / held_out.len() as f64
}

fn show(title: &str, ids: &[i64], scores: &[f32]) {
    print!("{title}");
    for (id, score) in ids.iter().zip(scores) {
        print!(" {id}:{score:.5}");
    }
    println!();
}

fn main() -> Result<(), Box<dyn Error>> {
    // 1. The interaction log: one user, item and time per event
    let log = make_log();

    // 2. Hold out each user's 5 latest events
    let events = Events::default().users(&log.users).timestamps(&log.times);
    let latest = rank_decay(&events, &Decay::step(5.0)?)?;
    let (mut train, mut test) = (Log::default(), Log::default());
    for (event, &is_latest) in latest.iter().enumerate() {
        let part = if is_latest > 0.0 {
            &mut test
        } else {
            &mut train
        };
        part.push(log.users[event], log.items[event], log.times[event]);
    }
    println!(
        "events: {} train, {} test",
        train.users.len(),
        test.users.len()
    );

    // 3. Weight the training events by age (half-life: 30 days), and build the user-item matrix
    let decay = Decay::exponential(30.0 * DAY as f64)?;
    let cutoff = *train.times.iter().max().expect("a log has events");
    let weights = time_decay(&train.times, ReferenceTime::at(cutoff as f64), &decay)?;
    let weighted = Interactions::new(&train.users, &train.items).values(&weights);
    let (urm, user_ids, item_ids) = interactions_to_urm(&weighted, Duplicates::Sum)?;
    println!(
        "matrix: {} users x {} items, {} entries",
        urm.n_rows(),
        urm.n_cols(),
        urm.nnz()
    );

    // 4. Search: recommend to every test user from their training history, keep the best NDCG@10
    let histories = urm_to_histories(&urm, Some(&item_ids))?;
    let (test_users, held_out) = interactions_to_histories(&test.users, &test.items, None)?;
    assert_eq!(test_users, user_ids); // row u is the same user on both sides

    let bm25_urm = bm25(&urm, Axis::Rows, &Bm25::default())?;
    let build = Build::default().ids(&item_ids);
    let top10 = RecommendOptions::default().k(10);
    // The graph similarity is served as S, the others as S.T ("Orientation of S" in the docs)
    let similarities = [
        ("cosine", Options::cosine(), true),
        ("tversky", Options::tversky(0.5, 1.0), true),
        ("rp3beta", Options::rp3beta(0.8, 0.4), false),
    ];
    let (mut best_ndcg, mut best_name, mut best_model) = (0.0, String::new(), None);
    for (input_name, matrix) in [("raw", &urm), ("bm25", &bm25_urm)] {
        for (name, preset, transpose) in similarities {
            for k in [10, 50] {
                for shrink in [0.0, 2.0] {
                    let options = preset.k(k).shrink(Shrink::Stabilized(shrink));
                    let s = similarity(matrix.t(), matrix, &options)?;
                    let candidate =
                        SparseKnn::new(if transpose { s.t() } else { Sparse::from(&s) }, &build)?;
                    let ndcg =
                        ndcg_at_10(&candidate.recommend_batch(&histories, &top10)?, &held_out);
                    let setting = format!("{input_name} {name} k={k} shrink={shrink:.1}");
                    println!("{ndcg:.5} {setting}");
                    if ndcg > best_ndcg {
                        (best_ndcg, best_name, best_model) = (ndcg, setting, Some(candidate));
                    }
                }
            }
        }
    }
    println!("best: {best_name}");
    let model = best_model.expect("some setting recommends a held-out item");

    // 5. One user, live: the same decay, counted from their latest event
    let history = [5_000_048, 5_000_344, 5_000_085, 5_000_381];
    let times = [0, 2, 40, 41].map(|day| 1_770_000_000 + day * DAY);
    let weights = time_decay(&times, ReferenceTime::at(times[3] as f64), &decay)?;
    let history = History::from(&history).weights(&weights);
    let top5 = RecommendOptions::default().k(5);
    let (ids, scores) = model.recommend(history, &top5)?;
    show("top 5:", &ids, &scores);

    // 6. Only items in stock, then the best one sells out and another comes in
    let stock: Vec<i64> = item_ids.iter().copied().step_by(3).collect();
    model.set_view("in-stock", &stock, ViewKind::Include)?;
    let top5_in_stock = top5.views(&["in-stock"]);
    let (in_stock, scores) = model.recommend(history, &top5_in_stock)?;
    show("in stock:", &in_stock, &scores);
    model.update_view(
        "in-stock",
        &ViewUpdate::default().add(&[ids[0]]).remove(&[in_stock[0]]),
    )?;
    let (in_stock, scores) = model.recommend(history, &top5_in_stock)?;
    show("stock changed:", &in_stock, &scores);

    // 7. Score a fixed list of candidates (0.0: no evidence, or an unknown item)
    let candidates = [5_000_048, 5_001_861, 5_000_677, 5_000_011, 999];
    show(
        "candidates:",
        &candidates,
        &model.score(history, &candidates, &[])?,
    );

    // 8. Save, load, same answers (views are not saved)
    let dir = std::env::temp_dir().join(format!("similaripy-example-{}", std::process::id()));
    model.save_model(&dir)?;
    let loaded = SparseKnn::load_model(&dir)?;
    std::fs::remove_dir_all(&dir)?;
    assert_eq!(
        model.recommend(history, &top5)?,
        loaded.recommend(history, &top5)?
    );
    println!("same answers after load");
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore)] // slow, and nothing unsafe of its own
fn runs() {
    main().unwrap();
}
