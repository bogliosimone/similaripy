//! The view table (`serving::ViewTable`) against a plain reference: random
//! sequences of set / update / delete / get over a random model (some items
//! dropped, some without a column, ids unknown to the model), every record,
//! error kind and listing checked; requests naming views == the same request
//! with the views' lists as include / exclude, bit for bit; concurrent
//! writers lose no change; `install` keeps the states it is given.

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;
use similaripy_core::preprocessing::Sparse;
use similaripy_core::serving::{Build, Layout, MAX_VIEWS, Model, Request, recommend};
use similaripy_core::serving::{Modified, Record, View, ViewKind, ViewTable, Views};
use similaripy_core::{Error, Reason};

/// An id no item has.
const UNKNOWN: i64 = 1_000_000;

#[derive(Debug, Clone)]
struct Case {
    /// S over the original ids, small integers.
    s: Vec<Vec<f32>>,
    /// Kept columns (`candidate_ids`); None = all.
    keep: Option<Vec<bool>>,
    ops: Vec<Op>,
}

#[derive(Debug, Clone)]
enum Op {
    Set(usize, ViewKind, Vec<i64>),
    Update(usize, Vec<i64>, Vec<i64>),
    Delete(usize),
    Get(usize),
    /// Names (indices) and a history, recommended both ways.
    Request(Vec<usize>, Vec<i64>, usize),
}

const NAMES: [&str; 4] = ["in_stock", "blocked", "market-it", "x"];

/// The caller's id of original item j.
fn ext(j: usize) -> i64 {
    7 * j as i64 - 50
}

fn arb_ids(n: usize) -> impl Strategy<Value = Vec<i64>> {
    // Known ids, duplicates and ids no item has.
    prop::collection::vec(
        prop_oneof![4 => (0..n).prop_map(ext), 1 => (0..3i64).prop_map(|u| UNKNOWN + u)],
        0..2 * n,
    )
}

fn arb_kind() -> impl Strategy<Value = ViewKind> {
    prop_oneof![Just(ViewKind::Include), Just(ViewKind::Exclude)]
}

fn arb_op(n: usize) -> impl Strategy<Value = Op> {
    let name = 0..NAMES.len();
    prop_oneof![
        3 => (name.clone(), arb_kind(), arb_ids(n)).prop_map(|(i, k, ids)| Op::Set(i, k, ids)),
        3 => (name.clone(), arb_ids(n / 2), arb_ids(n / 2)).prop_map(|(i, a, r)| Op::Update(i, a, r)),
        1 => name.clone().prop_map(Op::Delete),
        1 => name.prop_map(Op::Get),
        2 => (prop::collection::vec(0..NAMES.len(), 0..4), arb_ids(n), 1..6usize)
            .prop_map(|(v, h, k)| Op::Request(v, h, k)),
    ]
}

fn arb_case() -> impl Strategy<Value = Case> {
    (2usize..24).prop_flat_map(|n| {
        let cell = prop_oneof![3 => Just(0.0f32), 1 => (1..4i32).prop_map(|v| v as f32)];
        (
            prop::collection::vec(prop::collection::vec(cell, n), n),
            prop::option::of(prop::collection::vec(any::<bool>(), n)),
            prop::collection::vec(arb_op(n), 1..25),
        )
            .prop_map(|(s, keep, ops)| Case { s, keep, ops })
    })
}

fn model(c: &Case) -> Model {
    let n = c.s.len();
    let (mut indptr, mut indices, mut data) = (vec![0i64], vec![], vec![]);
    for row in &c.s {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                indices.push(j as i32);
                data.push(v);
            }
        }
        indptr.push(indices.len() as i64);
    }
    let s = Sparse::csr((n, n), &indptr, &indices, &data);
    let ext: Vec<i64> = (0..n).map(ext).collect();
    let cand: Option<Vec<i64>> = c
        .keep
        .as_ref()
        .map(|k| (0..n).filter(|&j| k[j]).map(|j| ext[j]).collect());
    let build = Build {
        ids: Some(&ext),
        candidate_ids: cand.as_deref(),
        layout: Layout::Popularity,
    };
    Model::new(s, &build).unwrap()
}

/// Which items the model has (a row or a kept column) and which can be
/// recommended (a kept column), as the caller's ids.
fn reference_items(c: &Case) -> (BTreeSet<i64>, BTreeSet<i64>) {
    let n = c.s.len();
    let kept = |j: usize| c.keep.as_ref().is_none_or(|k| k[j]);
    let has_col: Vec<bool> = (0..n)
        .map(|j| kept(j) && c.s.iter().any(|row| row[j] != 0.0))
        .collect();
    let has_row = |i: usize| (0..n).any(|j| has_col[j] && c.s[i][j] != 0.0);
    let known = (0..n)
        .filter(|&j| has_col[j] || has_row(j))
        .map(ext)
        .collect();
    let served = (0..n).filter(|&j| has_col[j]).map(ext).collect();
    (known, served)
}

#[derive(Debug, Clone)]
struct RefView {
    kind: ViewKind,
    /// The known ids of the list.
    list: BTreeSet<i64>,
    version: u64,
    modified: Modified,
}

fn reason<T: std::fmt::Debug>(r: Result<T, Error>) -> Reason {
    match r {
        Err(Error::Request(why, _)) => why,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn fields(r: &Record) -> (String, ViewKind, u64, Modified, usize, usize) {
    (
        r.name.clone(),
        r.kind,
        r.version,
        r.modified,
        r.known,
        r.allowed,
    )
}

fn run(c: &Case) -> Result<(), TestCaseError> {
    let m = model(c);
    let table = ViewTable::new(&m);
    let (known, served) = reference_items(c);
    let mut r: BTreeMap<&str, RefView> = BTreeMap::new();
    let mut last: Option<Modified> = None;
    // A record's fields (Record is non_exhaustive: compared as a tuple).
    let record = |name: &str, v: &RefView| {
        let allowed = match v.kind {
            ViewKind::Include => v.list.intersection(&served).count(),
            ViewKind::Exclude => served.difference(&v.list).count(),
        };
        (
            name.to_string(),
            v.kind,
            v.version,
            v.modified,
            v.list.len(),
            allowed,
        )
    };
    for op in &c.ops {
        match op {
            Op::Set(i, kind, ids) => {
                let name = NAMES[*i];
                let ch = table.set(name, *kind, ids).unwrap();
                let list: BTreeSet<i64> = ids
                    .iter()
                    .copied()
                    .filter(|id| known.contains(id))
                    .collect();
                let unknown = ids.iter().filter(|id| !known.contains(id)).count();
                prop_assert_eq!((ch.given, ch.unknown), (ids.len(), unknown));
                let same = r
                    .get(name)
                    .is_some_and(|v| v.kind == *kind && v.list == list);
                if !same {
                    let version = r.get(name).map_or(1, |v| v.version + 1);
                    prop_assert!(last.is_none_or(|l| ch.record.modified > l));
                    last = Some(ch.record.modified);
                    r.insert(
                        name,
                        RefView {
                            kind: *kind,
                            list,
                            version,
                            modified: ch.record.modified,
                        },
                    );
                }
                prop_assert_eq!(fields(&ch.record), record(name, &r[name]));
            }
            Op::Update(i, add, remove) => {
                let name = NAMES[*i];
                let got = table.update(name, add, remove);
                if add.iter().any(|id| remove.contains(id)) {
                    prop_assert_eq!(reason(got), Reason::ViewUpdate);
                    continue;
                }
                let Some(v) = r.get_mut(name) else {
                    prop_assert_eq!(reason(got), Reason::UnknownView);
                    continue;
                };
                let ch = got.unwrap();
                let mut list = v.list.clone();
                list.extend(add.iter().filter(|id| known.contains(id)));
                list.retain(|id| !remove.contains(id));
                let given = add.len() + remove.len();
                let unknown = add
                    .iter()
                    .chain(remove)
                    .filter(|id| !known.contains(id))
                    .count();
                prop_assert_eq!((ch.given, ch.unknown), (given, unknown));
                if list != v.list {
                    prop_assert!(last.is_none_or(|l| ch.record.modified > l));
                    last = Some(ch.record.modified);
                    (v.list, v.version, v.modified) = (list, v.version + 1, ch.record.modified);
                }
                prop_assert_eq!(fields(&ch.record), record(name, &r[name]));
            }
            Op::Delete(i) => {
                let name = NAMES[*i];
                match r.remove(name) {
                    Some(_) => table.delete(name).unwrap(),
                    None => prop_assert_eq!(reason(table.delete(name)), Reason::UnknownView),
                }
            }
            Op::Get(i) => {
                let name = NAMES[*i];
                match r.get(name) {
                    Some(v) => {
                        let (kind, ids) = table.ids(name).unwrap();
                        prop_assert_eq!(kind, v.kind);
                        prop_assert_eq!(ids, v.list.iter().copied().collect::<Vec<_>>());
                    }
                    None => prop_assert_eq!(reason(table.ids(name)), Reason::UnknownView),
                }
            }
            Op::Request(idx, hist, k) => {
                let names: Vec<&str> = idx.iter().map(|&i| NAMES[i]).collect();
                let views = table.load();
                let mut models = vec![];
                let resolved = views.resolve(&names, &mut models);
                if let Some(missing) = names.iter().find(|n| !r.contains_key(*n)) {
                    prop_assert_eq!(reason(resolved), Reason::UnknownView, "{}", missing);
                    continue;
                }
                resolved.unwrap();
                // The same AND as include / exclude lists.
                let (mut include, mut exclude): (Option<BTreeSet<i64>>, BTreeSet<i64>) =
                    (None, BTreeSet::new());
                for n in &names {
                    let v = &r[n];
                    match v.kind {
                        ViewKind::Include => {
                            include = Some(match include {
                                None => v.list.clone(),
                                Some(s) => s.intersection(&v.list).copied().collect(),
                            })
                        }
                        ViewKind::Exclude => exclude.extend(&v.list),
                    }
                }
                let include: Option<Vec<i64>> = include.map(|s| s.into_iter().collect());
                let exclude: Vec<i64> = exclude.into_iter().collect();
                let base = Request {
                    ids: hist,
                    k: *k,
                    ..Default::default()
                };
                let (mut a, mut b) = ((vec![], vec![]), (vec![], vec![]));
                recommend(
                    &m,
                    0,
                    &Request {
                        views: &models,
                        ..base
                    },
                    &mut a.0,
                    &mut a.1,
                )
                .unwrap();
                let by_lists = Request {
                    ids: hist,
                    k: *k,
                    include_ids: include.as_deref(),
                    exclude_ids: Some(&exclude),
                    ..Default::default()
                };
                recommend(&m, 0, &by_lists, &mut b.0, &mut b.1).unwrap();
                prop_assert_eq!(a.0, b.0);
                prop_assert_eq!(
                    a.1.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
                    b.1.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        let want: Vec<_> = r.iter().map(|(n, v)| record(n, v)).collect();
        prop_assert_eq!(table.list().iter().map(fields).collect::<Vec<_>>(), want);
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 1000 }))]

    #[test]
    fn table_matches_reference(c in arb_case()) {
        run(&c)?;
    }
}

fn small_model(n: usize) -> Model {
    // A chain: item i -> i + 1, every item kept.
    let indptr: Vec<i64> = (0..=n as i64).map(|i| i.min(n as i64 - 1)).collect();
    let indices: Vec<i32> = (1..n as i32).collect();
    let data = vec![1.0f32; n - 1];
    let s = Sparse::csr((n, n), &indptr, &indices, &data);
    Model::new(
        s,
        &Build {
            layout: Layout::Original,
            ..Build::default()
        },
    )
    .unwrap()
}

#[test]
fn names_limits_and_errors() {
    let m = small_model(10);
    let t = ViewTable::new(&m);
    for bad in ["", "In_stock", "a:b", "a/b", &"x".repeat(65)] {
        assert_eq!(
            reason(t.set(bad, ViewKind::Include, &[1])),
            Reason::ViewName,
            "{bad}"
        );
    }
    for bad in ["", "V", &"x".repeat(65)] {
        assert_eq!(reason(t.update(bad, &[1], &[])), Reason::ViewName);
        assert_eq!(reason(t.delete(bad)), Reason::ViewName);
        assert_eq!(reason(t.ids(bad)), Reason::ViewName);
    }
    assert!(t.list().is_empty());
    t.set("v", ViewKind::Include, &[1, 2]).unwrap();
    let names = vec!["v"; MAX_VIEWS + 1];
    let views = t.load();
    let mut out = vec![];
    assert_eq!(
        reason(views.resolve(&names, &mut out)),
        Reason::TooManyViews
    );
    out.clear();
    views.resolve(&names[..MAX_VIEWS], &mut out).unwrap();
    assert_eq!(out.len(), MAX_VIEWS);
    assert_eq!(reason(t.update("w", &[1], &[])), Reason::UnknownView);
    assert_eq!(reason(t.update("v", &[3, 1], &[2, 3])), Reason::ViewUpdate);
    // No change: empty lists, ids already in or out; version and modified kept.
    let before = t.set("v", ViewKind::Include, &[2, 1, 1]).unwrap().record;
    assert_eq!(before.version, 1);
    for (add, remove) in [(&[][..], &[][..]), (&[1, 2], &[5, 99]), (&[], &[UNKNOWN])] {
        assert_eq!(t.update("v", add, remove).unwrap().record, before);
    }
    // The same known ids with other unknown ones: no change in process.
    assert_eq!(
        t.set("v", ViewKind::Include, &[1, 2, UNKNOWN])
            .unwrap()
            .record,
        before
    );
    // The same list as the other kind: a change.
    assert_eq!(
        t.set("v", ViewKind::Exclude, &[1, 2])
            .unwrap()
            .record
            .version,
        2
    );
    // A view deleted and created again starts at 1, with a later modified.
    t.delete("v").unwrap();
    assert_eq!(reason(t.delete("v")), Reason::UnknownView);
    let again = t.set("v", ViewKind::Exclude, &[1, 2]).unwrap().record;
    assert_eq!(again.version, 1);
    assert!(again.modified > before.modified);
}

#[test]
fn a_picture_outlives_changes() {
    let m = small_model(10);
    let t = ViewTable::new(&m);
    t.set("v", ViewKind::Include, &[1]).unwrap();
    let old: std::sync::Arc<Views> = t.load_full();
    t.set("v", ViewKind::Include, &[2]).unwrap();
    t.delete("v").unwrap();
    assert_eq!(old.get("v").unwrap().model().n_allowed(), 1);
    assert!(t.load().is_empty());
}

#[test]
fn install_keeps_states_and_later_changes_stamp_after() {
    let m = small_model(10);
    let t = ViewTable::new(&m);
    t.set("a", ViewKind::Include, &[1, 2, 3]).unwrap();
    t.set("b", ViewKind::Exclude, &[4]).unwrap();
    t.update("b", &[5], &[]).unwrap();
    let before = t.list();
    // A pickle's round trip: each view's mask words and state.
    let views = t.load_full();
    let copy = ViewTable::new(&m);
    let parts: Vec<(String, View)> = views
        .iter()
        .map(|(n, v)| {
            let r = &before.iter().find(|r| r.name == n).unwrap();
            let mask = copy.mask_of_bits(r.kind, v.bits().to_vec()).unwrap();
            (n.to_string(), View::new(mask, r.version, r.modified))
        })
        .collect();
    copy.install(parts).unwrap();
    assert_eq!(copy.list(), before);
    for n in ["a", "b"] {
        assert_eq!(copy.ids(n).unwrap(), t.ids(n).unwrap());
    }
    // A far-future modified installed: the next change is after it.
    let future = "9000-01-01T00:00:00.000000Z".parse::<Modified>().unwrap();
    let (mask, ..) = copy.mask_of_ids(ViewKind::Include, &[1]);
    copy.install(vec![("a".into(), View::new(mask, 41, future))])
        .unwrap();
    assert_eq!(copy.list().len(), 1);
    let r = copy.set("a", ViewKind::Include, &[2]).unwrap().record;
    assert_eq!(r.version, 42);
    assert!(r.modified > future);
    // Refused: version 0, a name twice, a bad name, a mask of another model or size.
    let ok = |t: &ViewTable| t.mask_of_ids(ViewKind::Include, &[1]).0;
    let m0 = Modified::from_micros(0).unwrap();
    assert!(
        copy.install(vec![("a".into(), View::new(ok(&copy), 0, m0))])
            .is_err()
    );
    assert!(
        copy.install(vec![
            ("a".into(), View::new(ok(&copy), 1, m0)),
            ("a".into(), View::new(ok(&copy), 1, m0))
        ])
        .is_err()
    );
    assert_eq!(
        reason(copy.install(vec![("A".into(), View::new(ok(&copy), 1, m0))])),
        Reason::ViewName
    );
    let other = ViewTable::new(&small_model(10));
    assert!(
        copy.install(vec![("a".into(), View::new(ok(&other), 1, m0))])
            .is_err()
    );
    assert!(copy.mask_of_bits(ViewKind::Include, vec![0; 2]).is_err());
    // A refused install changes nothing.
    assert_eq!(copy.list()[0].version, 42);
}

/// Writers at once, each adding its own ids to one view in many small
/// updates, while another replaces a second view: nothing is lost.
#[test]
fn concurrent_writers_lose_no_change() {
    let (threads, per) = if cfg!(miri) { (2, 3) } else { (6, 200) };
    let n = threads * per + 1;
    let m = small_model(n);
    let t = ViewTable::new(&m);
    t.set("stock", ViewKind::Exclude, &[]).unwrap();
    std::thread::scope(|s| {
        for w in 0..threads {
            let t = &t;
            s.spawn(move || {
                for i in 0..per {
                    t.update("stock", &[(w * per + i) as i64], &[]).unwrap();
                }
            });
        }
        s.spawn(|| {
            for i in 0..per {
                t.set("other", ViewKind::Include, &[i as i64]).unwrap();
            }
        });
    });
    let (kind, ids) = t.ids("stock").unwrap();
    assert_eq!(kind, ViewKind::Exclude);
    assert_eq!(ids, (0..(threads * per) as i64).collect::<Vec<_>>());
    let list = t.list();
    assert_eq!(list[1].name, "stock");
    assert_eq!(list[1].version, 1 + (threads * per) as u64);
    assert_eq!(list[0].version, per as u64);
}

#[test]
fn install_and_put_keep_later_stamps_after() {
    let m = small_model(10);
    let t = ViewTable::new(&m);
    // A far-future stamp (a clock set back since), then an older picture
    // installed (a pickle of before): later stamps stay after `first`.
    let future = "9000-01-01T00:00:00.000000Z".parse::<Modified>().unwrap();
    let (mask, ..) = t.mask_of_ids(ViewKind::Include, &[1]);
    let first = t.put("a", View::new(mask, 1, future)).unwrap();
    let (mask, ..) = t.mask_of_ids(ViewKind::Include, &[2]);
    let m0 = Modified::from_micros(0).unwrap();
    t.install(vec![("b".into(), View::new(mask, 3, m0))])
        .unwrap();
    assert_eq!(t.list()[0].modified, m0);
    let r = t.set("a", ViewKind::Include, &[1]).unwrap().record;
    assert_eq!(r.version, 1);
    assert!(r.modified > first.modified);
    // `put`: the state given, kept as given; the next change is after it.
    let next = t.next_modified().unwrap();
    assert!(next > r.modified);
    let (mask, ..) = t.mask_of_ids(ViewKind::Exclude, &[3]);
    let put = t.put("b", View::new(mask, 4, next)).unwrap();
    assert_eq!(
        (put.version, put.modified, put.kind),
        (4, next, ViewKind::Exclude)
    );
    assert_eq!(t.list()[1], put);
    // An older state put after it (a writer's replay) doesn't move stamps back.
    let (mask, ..) = t.mask_of_ids(ViewKind::Include, &[5]);
    t.put("c", View::new(mask, 1, m0)).unwrap();
    assert!(t.update("b", &[4], &[]).unwrap().record.modified > next);
    let (mask, ..) = t.mask_of_ids(ViewKind::Include, &[1]);
    assert_eq!(reason(t.put("B", View::new(mask, 1, m0))), Reason::ViewName);
    // No time left after the last stamp: a change is refused, not stamped twice.
    let end = "9999-12-31T23:59:59.999999Z".parse::<Modified>().unwrap();
    let (mask, ..) = t.mask_of_ids(ViewKind::Include, &[1]);
    t.install(vec![("a".into(), View::new(mask, 1, end))])
        .unwrap();
    assert!(t.next_modified().is_err());
    assert!(t.set("c", ViewKind::Include, &[1]).is_err());
    assert_eq!(t.list().len(), 1);
    // The last version (a view file's): its next change is refused, not wrapped.
    let t = ViewTable::new(&m);
    let (mask, ..) = t.mask_of_ids(ViewKind::Include, &[1]);
    t.put("a", View::new(mask, u64::MAX, m0)).unwrap();
    let e = t.update("a", &[2], &[]).unwrap_err();
    assert!(e.to_string().contains("is the last"), "{e}");
    assert_eq!(reason(Err::<(), _>(e)), Reason::ViewUpdate);
    assert_eq!(t.list()[0].version, u64::MAX);
}

#[test]
fn masks_at_word_edges_and_garbage_tail_bits() {
    for n in [10, 63, 64, 65, 128] {
        let m = small_model(n);
        let t = ViewTable::new(&m);
        let last = n as i64 - 1;
        let ex = t.set("ex", ViewKind::Exclude, &[0, last]).unwrap().record;
        assert_eq!((ex.known, ex.allowed), (2, n - 2), "n={n}");
        assert_eq!(t.ids("ex").unwrap(), (ViewKind::Exclude, vec![0, last]));
        let all: Vec<i64> = (0..n as i64).collect();
        let inc = t.set("in", ViewKind::Include, &all).unwrap().record;
        // Item 0 has no column in the chain: never allowed.
        assert_eq!((inc.known, inc.allowed), (n, n - 1), "n={n}");
        assert_eq!(t.ids("in").unwrap().1, all);
        // A mask whose words have bits past n (a hand-made pickle): the same
        // view as the clean one, so setting the clean list is no change.
        t.set("v", ViewKind::Include, &all[1..]).unwrap();
        let mut bits = t.load().get("v").unwrap().bits().to_vec();
        if n % 64 != 0 {
            *bits.last_mut().unwrap() |= !0u64 << (n % 64);
        }
        let mask = t.mask_of_bits(ViewKind::Include, bits).unwrap();
        t.install(vec![("v".into(), View::new(mask, 7, ex.modified))])
            .unwrap();
        let r = t.set("v", ViewKind::Include, &all[1..]).unwrap().record;
        assert_eq!((r.version, r.known, r.allowed), (7, n - 1, n - 1), "n={n}");
    }
}

#[test]
fn delete_racing_updates_never_repeats_a_stamp() {
    let per = if cfg!(miri) { 3 } else { 300 };
    let m = small_model(per + 1);
    let t = ViewTable::new(&m);
    let stamps = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..per {
                let r = t.set("v", ViewKind::Include, &[]).unwrap().record;
                stamps.lock().unwrap().push(r.modified);
                t.delete("v").unwrap();
            }
        });
        s.spawn(|| {
            for i in 0..per {
                match t.update("v", &[i as i64], &[]) {
                    Ok(c) => stamps.lock().unwrap().push(c.record.modified),
                    Err(e) => assert!(matches!(e, Error::Request(Reason::UnknownView, _))),
                }
            }
        });
    });
    let mut stamps = stamps.into_inner().unwrap();
    let n = stamps.len();
    stamps.sort_unstable();
    stamps.dedup();
    assert_eq!(stamps.len(), n);
    assert!(t.list().is_empty());
}
