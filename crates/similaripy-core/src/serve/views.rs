//! Named views (design-1.0 rules 3, 4, 5, 18): a table name → view over one
//! model, shared by the Python binding and the server.
//!
//! A view is a list of the caller's item ids with a kind: include (only
//! these can be recommended) or exclude (never these). It is held as one
//! mask, a `Model` view of the served model (its allowed bits: the list for
//! include, the complement for exclude), so a request names views and runs
//! the unchanged request path over `&[&Model]` (`Views::models`). Ids the
//! model doesn't know are ignored (counted as `unknown`).
//!
//! Reads take no lock: `ViewTable::load` is one pointer load (`arc-swap`), and
//! a request or a batch keeps the picture it loaded. Writes build the next
//! table off the current one and install it by compare-and-swap, redoing the
//! step when another write won: no change is lost (lane A, LA2 / LA3). A
//! `fork` is safe only while no other thread is in a call, a view change
//! included (docs/serving.md): else the child can miss a view, or crash.
//! Each change of a view bumps its `version` and stamps `modified` (strictly
//! increasing per table); the pair names a view's state.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;

use super::model::{Model, count};
use super::request::{MAX_VIEWS, caller_id};
use super::{invalid, refused, words};
use crate::{Error, Reason};

/// What a view's list means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    /// Only these items can be recommended.
    Include,
    /// These items are never recommended.
    Exclude,
}

impl ViewKind {
    /// `"include"` or `"exclude"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ViewKind::Include => "include",
            ViewKind::Exclude => "exclude",
        }
    }
}

/// `"include"` or `"exclude"`; anything else is `Reason::ViewKind`.
impl FromStr for ViewKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "include" => Ok(ViewKind::Include),
            "exclude" => Ok(ViewKind::Exclude),
            _ => refused(
                Reason::ViewKind,
                format!("kind must be \"include\" or \"exclude\", got {s:?}"),
            ),
        }
    }
}

/// When a view last changed: microseconds since the Unix epoch, shown as
/// `2026-12-02T10:07:03.123456Z` (UTC, always 27 characters, so the text
/// compares as the time does). Years 1970-9999.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Modified(u64);

const MICROS_PER_DAY: u64 = 86_400_000_000;
/// 9999-12-31T23:59:59.999999Z.
const MAX_MICROS: u64 = 253_402_300_800_000_000 - 1;

impl Modified {
    /// A time in microseconds since the Unix epoch; past the year 9999 is an error.
    #[doc(hidden)] // the server's store and the binding's pickles
    pub fn from_micros(micros: u64) -> Result<Self, Error> {
        if micros > MAX_MICROS {
            return invalid(format!("modified: {micros} us is past the year 9999"));
        }
        Ok(Self(micros))
    }

    /// Microseconds since the Unix epoch.
    pub fn micros(self) -> u64 {
        self.0
    }

    /// The clock now, or 1 us after `last` if the clock is not past it
    /// (two changes in one microsecond, a clock set back). Refused past the
    /// year 9999: a repeated stamp would repeat a view state.
    fn next(last: u64) -> Result<Self, Error> {
        if last >= MAX_MICROS {
            return invalid("modified: no time left after the year 9999");
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_micros() as u64);
        Ok(Self(now.max(last + 1).min(MAX_MICROS)))
    }
}

/// The text form, strictly: what `Display` writes, nothing else.
impl FromStr for Modified {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        let bad = || {
            invalid(format!(
                "modified: {s:?} is not YYYY-MM-DDTHH:MM:SS.ffffffZ"
            ))
        };
        let b = s.as_bytes();
        if b.len() != 27 {
            return bad();
        }
        let num = |r: std::ops::Range<usize>| -> Option<u64> {
            let d = &b[r];
            d.iter()
                .all(u8::is_ascii_digit)
                .then(|| d.iter().fold(0u64, |n, &c| n * 10 + u64::from(c - b'0')))
        };
        let seps = [
            (4, b'-'),
            (7, b'-'),
            (10, b'T'),
            (13, b':'),
            (16, b':'),
            (19, b'.'),
            (26, b'Z'),
        ];
        let fields = (
            num(0..4),
            num(5..7),
            num(8..10),
            num(11..13),
            num(14..16),
            num(17..19),
            num(20..26),
        );
        let (Some(y), Some(mo), Some(d), Some(h), Some(mi), Some(sec), Some(us)) = fields else {
            return bad();
        };
        if !seps.iter().all(|&(i, c)| b[i] == c)
            || !(1970..=9999).contains(&y)
            || !(1..=12).contains(&mo)
            || !(1..=31).contains(&d)
            || h > 23
            || mi > 59
            || sec > 59
        {
            return bad();
        }
        let days = days_from_civil(y as i64, mo as u32, d as u32) as u64;
        let m = Self(days * MICROS_PER_DAY + ((h * 60 + mi) * 60 + sec) * 1_000_000 + us);
        // A day past the month's end (Feb 30) moves the date: refused.
        if m.to_string() != s {
            return bad();
        }
        Ok(m)
    }
}

impl fmt::Display for Modified {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (days, us) = (self.0 / MICROS_PER_DAY, self.0 % MICROS_PER_DAY);
        let (y, mo, d) = civil_from_days(days as i64);
        let s = us / 1_000_000;
        write!(
            f,
            "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}.{:06}Z",
            s / 3600,
            s / 60 % 60,
            s % 60,
            us % 1_000_000
        )
    }
}

/// Days since 1970-01-01 → (year, month, day), proleptic Gregorian (Howard
/// Hinnant's `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// The inverse of `civil_from_days`.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = i64::from((m + 9) % 12);
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// A view's content, before it has a name and a state: its kind and mask
/// (a `Model` view of the served model) and the counts read from them.
#[derive(Debug)]
pub struct Mask {
    model: Model,
    kind: ViewKind,
    known: usize,
    allowed: usize,
}

impl Mask {
    /// Bits past `n_items` cleared first, so two masks of the same items
    /// compare equal (`set`'s and `update`'s no-change check).
    fn new(base: &Model, kind: ViewKind, mut allowed: Vec<u64>) -> Self {
        clear_tail(&mut allowed, base.core.n_items());
        let (n, set) = (base.core.n_items(), count(&allowed, base.core.n_items()));
        let known = if kind == ViewKind::Include {
            set
        } else {
            n - set
        };
        Self {
            known,
            allowed: count(&allowed, base.core.n_active()),
            model: Model::masked(Arc::clone(&base.core), Some(allowed)),
            kind,
        }
    }

    fn bits(&self) -> &[u64] {
        self.model
            .allowed
            .as_deref()
            .expect("a view always has a mask")
    }

    /// The view's list as bits over internal ids (tail bits past `n` clear).
    fn list(&self, n: usize) -> Vec<u64> {
        let mut l = self.bits().to_vec();
        if self.kind == ViewKind::Exclude {
            for w in &mut l {
                *w = !*w;
            }
            clear_tail(&mut l, n);
        }
        l
    }

    /// Include or exclude.
    pub fn kind(&self) -> ViewKind {
        self.kind
    }
}

/// Bits past item `n` cleared.
fn clear_tail(bits: &mut [u64], n: usize) {
    if !n.is_multiple_of(64)
        && let Some(last) = bits.last_mut()
    {
        *last &= (1 << (n % 64)) - 1;
    }
}

/// A named view's state: its content, `version` (1 at creation, +1 per
/// change) and `modified`. A clone shares the content.
#[derive(Clone, Debug)]
pub struct View {
    mask: Arc<Mask>,
    version: u64,
    modified: Modified,
}

impl View {
    /// A view in a given state (a pickle, a server's view file): `install`.
    #[doc(hidden)] // the binding's pickles, the server's views store
    pub fn new(mask: Mask, version: u64, modified: Modified) -> Self {
        Self {
            mask: Arc::new(mask),
            version,
            modified,
        }
    }

    /// The served model with this view's mask (what a request takes).
    pub fn model(&self) -> &Model {
        &self.mask.model
    }

    /// The mask's words over internal ids (allowed bits): a pickle's copy,
    /// read back by `ViewTable::mask_of_bits`.
    #[doc(hidden)] // the binding's pickles, the server's views store
    pub fn bits(&self) -> &[u64] {
        self.mask.bits()
    }

    /// What `list` shows of this view under `name`.
    pub fn record(&self, name: &str) -> ViewRecord {
        ViewRecord {
            name: name.to_string(),
            kind: self.mask.kind,
            version: self.version,
            modified: self.modified,
            known: self.mask.known,
            allowed: self.mask.allowed,
        }
    }
}

/// What `SparseKnn::list_views` shows of a view: numbers, not the ids.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ViewRecord {
    /// The view's name.
    pub name: String,
    /// Include or exclude.
    pub kind: ViewKind,
    /// 1 at creation, +1 per change.
    pub version: u64,
    /// When it last changed.
    pub modified: Modified,
    /// Distinct ids of the view's list the model has.
    pub known: usize,
    /// Items the view lets through among those that can be recommended
    /// (with a column: `candidate_ids` kept them).
    pub allowed: usize,
}

/// The answer of `set_view` / `update_view`: the view's record and the counts of the
/// ids of that call, as passed (duplicates counted).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ViewChange {
    /// The view after the call.
    pub record: ViewRecord,
    /// Ids passed.
    pub given: usize,
    /// Ids passed that the model doesn't have, or that have no entries in S.
    pub unknown: usize,
}

/// One picture of a table: what a request or a batch reads.
#[derive(Clone, Debug, Default)]
pub struct Views {
    views: BTreeMap<String, Arc<View>>,
    /// The latest `modified` ever stamped or installed (µs): the next one
    /// is later, also after a delete.
    last: u64,
}

impl Views {
    /// The models of `names` (at most `MAX_VIEWS`, each in the table), for
    /// `Request::views`.
    ///
    /// ```
    /// use similaripy_core::preprocessing::Sparse;
    /// use similaripy_core::serving::{Build, Model, Request, ViewKind, ViewTable};
    /// let s = Sparse::coo((3, 3), &[0i32, 0], &[1i32, 2], &[0.5f32, 0.9]);
    /// let model = Model::new(s, &Build::default())?;
    /// let table = ViewTable::new(&model);
    /// table.set("in-stock", ViewKind::Include, &[1])?;
    /// let views = table.load(); // the views as they are now
    /// let in_stock = views.models(&["in-stock"])?;
    /// let request = Request { history: &[0], views: &in_stock, ..Request::default() };
    /// assert_eq!(model.recommend(&request)?.0, [1]);
    /// # Ok::<(), similaripy_core::Error>(())
    /// ```
    pub fn models<S: AsRef<str>>(&self, names: &[S]) -> Result<Vec<&Model>, Error> {
        if names.len() > MAX_VIEWS {
            return refused(
                Reason::TooManyViews,
                format!("views: at most {MAX_VIEWS} per request"),
            );
        }
        let model = |name: &S| match self.views.get(name.as_ref()) {
            Some(v) => Ok(v.model()),
            None => no_view(name.as_ref()),
        };
        names.iter().map(model).collect()
    }

    /// The view named `name`.
    pub fn get(&self, name: &str) -> Option<&View> {
        self.views.get(name).map(|v| &**v)
    }

    /// Each view by name, in name order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &View)> {
        self.views.iter().map(|(n, v)| (n.as_str(), &**v))
    }

    /// The number of views.
    pub fn len(&self) -> usize {
        self.views.len()
    }

    /// No views.
    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }
}

fn no_view<T>(name: &str) -> Result<T, Error> {
    refused(Reason::UnknownView, format!("no view named {name:?}"))
}

/// A view name: 1-64 of `a-z 0-9 _ -` (Prometheus labels and URLs without
/// escaping, settable as a flag value, no path separator).
pub fn valid_name(name: &str) -> bool {
    let ok = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_-".contains(&b);
    (1..=64).contains(&name.len()) && name.bytes().all(ok)
}

fn check_name(name: &str) -> Result<(), Error> {
    if valid_name(name) {
        return Ok(());
    }
    refused(
        Reason::ViewName,
        format!("view name {name:?}: 1-64 of a-z 0-9 _ -"),
    )
}

/// The named views of one model. Every method takes `&self`: share it across
/// threads as it is.
#[derive(Debug)]
pub struct ViewTable {
    /// The model with no mask: what every view's mask is built over.
    base: Model,
    views: ArcSwap<Views>,
}

impl ViewTable {
    /// An empty table over `model` (its own mask, if it has one, is not
    /// part of the views).
    pub fn new(model: &Model) -> Self {
        Self {
            base: Model::masked(Arc::clone(&model.core), None),
            views: ArcSwap::from_pointee(Views::default()),
        }
    }

    /// The current picture: a pointer load, no lock. Hold it for one request
    /// only (on the thread that loaded it); a batch takes `load_full`.
    /// (`arc-swap`'s guard, kept out of the signature: not a public dependency.)
    pub fn load(&self) -> impl std::ops::Deref<Target = Arc<Views>> + use<> {
        self.views.load()
    }

    /// The current picture, owned: for a long call (a batch).
    pub fn load_full(&self) -> Arc<Views> {
        self.views.load_full()
    }

    /// A view's content from `ids`, with the call's counts (given, unknown).
    #[doc(hidden)] // the server's views store
    pub fn mask_of_ids(&self, kind: ViewKind, ids: &[i64]) -> (Mask, usize, usize) {
        let (list, unknown) = self.base.core.bits_of(ids);
        (self.mask_of_list(kind, list), ids.len(), unknown)
    }

    /// A view's content from a mask's words (`View::bits` of a view over
    /// this model: a pickle). Checked for length only.
    #[doc(hidden)] // the binding's pickles
    pub fn mask_of_bits(&self, kind: ViewKind, allowed: Vec<u64>) -> Result<Mask, Error> {
        if allowed.len() != words(self.base.core.n_items()) {
            return invalid("view mask: one bit per item expected");
        }
        Ok(Mask::new(&self.base, kind, allowed))
    }

    /// The mask of a list (tail bits clear) of `kind`.
    fn mask_of_list(&self, kind: ViewKind, mut list: Vec<u64>) -> Mask {
        if kind == ViewKind::Exclude {
            for w in &mut list {
                *w = !*w;
            }
        }
        Mask::new(&self.base, kind, list)
    }

    /// Creates or replaces view `name`: 1-64 of `a-z 0-9 _ -` (safe in URLs
    /// and metric labels), else `Reason::ViewName`. The same kind and mask as
    /// now: no change (version and modified kept).
    pub fn set(&self, name: &str, kind: ViewKind, ids: &[i64]) -> Result<ViewChange, Error> {
        check_name(name)?;
        let (mask, given, unknown) = self.mask_of_ids(kind, ids);
        let mask = Arc::new(mask);
        let record = self.change(name, |old| match old {
            Some(v) if v.mask.kind == kind && v.bits() == mask.bits() => Ok(None),
            _ => Ok(Some(Arc::clone(&mask))),
        })?;
        Ok(ViewChange {
            record,
            given,
            unknown,
        })
    }

    /// Adds `add` to and removes `remove` from view `name`'s list, in one
    /// change. Errors: no such view; an id in both. Nothing changed (empty
    /// lists, ids already in or out): no change.
    pub fn update(&self, name: &str, add: &[i64], remove: &[i64]) -> Result<ViewChange, Error> {
        check_name(name)?;
        let (mut a, mut r) = (add.to_vec(), remove.to_vec());
        a.sort_unstable();
        r.sort_unstable();
        if let Some(id) = first_common(&a, &r) {
            return refused(
                Reason::ViewUpdate,
                format!("id {id} is in both add and remove"),
            );
        }
        let n = self.base.core.n_items();
        let lookup = |ids: &[i64]| -> Vec<u32> {
            ids.iter()
                .filter_map(|&id| self.base.core.internal(id))
                .collect()
        };
        let (add_i, remove_i) = (lookup(add), lookup(remove));
        let unknown = add.len() + remove.len() - add_i.len() - remove_i.len();
        let record = self.change(name, |old| {
            let Some(v) = old else { return no_view(name) };
            let mut list = v.mask.list(n);
            for &i in &add_i {
                list[i as usize / 64] |= 1 << (i % 64);
            }
            for &i in &remove_i {
                list[i as usize / 64] &= !(1 << (i % 64));
            }
            let next = self.mask_of_list(v.mask.kind, list);
            Ok((next.bits() != v.bits()).then(|| Arc::new(next)))
        })?;
        Ok(ViewChange {
            record,
            given: add.len() + remove.len(),
            unknown,
        })
    }

    /// The step from the current picture to the next for view `name`:
    /// `f(current view)` → None (no change), a new content, or an error;
    /// installed by compare-and-swap, `f` called again when another change
    /// won. Returns the view's record after the step.
    fn change(
        &self,
        name: &str,
        f: impl Fn(Option<&View>) -> Result<Option<Arc<Mask>>, Error>,
    ) -> Result<ViewRecord, Error> {
        self.step(|cur| {
            let old = cur.views.get(name);
            let Some(mask) = f(old.map(|v| &**v))? else {
                let v = old.expect("no change needs an existing view");
                return Ok((None, v.record(name)));
            };
            let Some(version) = old.map_or(Some(1), |v| v.version.checked_add(1)) else {
                return refused(
                    Reason::ViewUpdate,
                    format!("view {name:?}: version {} is the last", u64::MAX),
                );
            };
            let modified = Modified::next(cur.last)?;
            let view = View {
                mask,
                version,
                modified,
            };
            let record = view.record(name);
            let mut next = cur.clone();
            next.views.insert(name.to_string(), Arc::new(view));
            next.last = modified.0;
            Ok((Some(next), record))
        })
    }

    /// Every write's step: `f(current picture)` → the next picture (None:
    /// nothing to install) and the result; installed by compare-and-swap,
    /// `f` called again on the new picture when another write won. No lock:
    /// no change is lost, and `last` only grows.
    fn step<T>(&self, f: impl Fn(&Views) -> Result<(Option<Views>, T), Error>) -> Result<T, Error> {
        loop {
            let cur = self.views.load_full();
            let (next, out) = f(&cur)?;
            let Some(next) = next else {
                return Ok(out);
            };
            let prev = self.views.compare_and_swap(&cur, Arc::new(next));
            if Arc::ptr_eq(&prev, &cur) {
                return Ok(out);
            }
        }
    }

    /// Removes view `name`; no such view is an error.
    pub fn delete(&self, name: &str) -> Result<(), Error> {
        check_name(name)?;
        self.step(|cur| {
            if !cur.views.contains_key(name) {
                return no_view(name);
            }
            let mut next = cur.clone();
            next.views.remove(name);
            Ok((Some(next), ()))
        })
    }

    /// View `name`'s kind and list: the ids the model knows, ascending.
    pub fn ids(&self, name: &str) -> Result<(ViewKind, Vec<i64>), Error> {
        check_name(name)?;
        let views = self.load();
        let Some(v) = views.get(name) else {
            return no_view(name);
        };
        let n = self.base.core.n_items();
        let list = v.mask.list(n);
        let id = caller_id(&self.base);
        let mut ids: Vec<i64> = (0..n)
            .filter(|&i| list[i / 64] >> (i % 64) & 1 != 0)
            .map(|i| id(i as u32))
            .collect();
        ids.sort_unstable();
        Ok((v.mask.kind, ids))
    }

    /// Every view's record, by name.
    pub fn list(&self) -> Vec<ViewRecord> {
        self.load().iter().map(|(n, v)| v.record(n)).collect()
    }

    /// Replaces the whole table with `views` in one step (a pickle, a
    /// server's folder read), each in the state given (`version` >= 1); later
    /// changes stamp a `modified` after every installed one and every one
    /// stamped before.
    #[doc(hidden)] // the binding's pickles
    pub fn install(&self, views: Vec<(String, View)>) -> Result<(), Error> {
        let mut next = Views::default();
        for (name, v) in views {
            self.check_view(&name, &v)?;
            next.last = next.last.max(v.modified.0);
            if next.views.insert(name.clone(), Arc::new(v)).is_some() {
                return invalid(format!("view {name:?} given twice"));
            }
        }
        self.step(|cur| {
            let mut next = next.clone();
            next.last = next.last.max(cur.last);
            Ok((Some(next), ()))
        })
    }

    /// Creates or replaces view `name` in the state given (a server's writer:
    /// the state it wrote to the view file, `next_modified` + version).
    #[doc(hidden)] // the server's views store
    pub fn put(&self, name: &str, view: View) -> Result<ViewRecord, Error> {
        self.check_view(name, &view)?;
        let record = view.record(name);
        let view = Arc::new(view);
        self.step(|cur| {
            let mut next = cur.clone();
            next.views.insert(name.to_string(), Arc::clone(&view));
            next.last = next.last.max(view.modified.0);
            Ok((Some(next), ()))
        })?;
        Ok(record)
    }

    /// The `modified` the next change would stamp now. Unique only while no
    /// other change runs in between (a server's writer holds its own lock).
    #[doc(hidden)] // the server's views store
    pub fn next_modified(&self) -> Result<Modified, Error> {
        Modified::next(self.load().last)
    }

    fn check_view(&self, name: &str, v: &View) -> Result<(), Error> {
        check_name(name)?;
        if v.version == 0 {
            return invalid(format!("view {name:?}: version must be >= 1"));
        }
        if !v.mask.model.same_core(&self.base) {
            return invalid(format!("view {name:?}: built over another model"));
        }
        Ok(())
    }
}

/// The first value in both sorted lists.
fn first_common(a: &[i64], b: &[i64]) -> Option<i64> {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return Some(a[i]),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for ok in ["a", "in_stock", "eu-2026", &"x".repeat(64)] {
            assert!(valid_name(ok), "{ok}");
        }
        for bad in [
            "",
            "InStock",
            "in.stock",
            "a b",
            "../x",
            "a/b",
            &"x".repeat(65),
        ] {
            assert!(!valid_name(bad), "{bad}");
        }
    }

    #[test]
    fn modified_text() {
        for (us, s) in [
            (0, "1970-01-01T00:00:00.000000Z"),
            (951_782_400_000_000, "2000-02-29T00:00:00.000000Z"),
            (1_764_670_023_123_456, "2025-12-02T10:07:03.123456Z"),
            (MAX_MICROS, "9999-12-31T23:59:59.999999Z"),
        ] {
            let m = Modified::from_micros(us).unwrap();
            assert_eq!(m.to_string(), s);
            assert_eq!(s.parse::<Modified>().unwrap(), m);
        }
        assert!(Modified::from_micros(MAX_MICROS + 1).is_err());
        for bad in [
            "",
            "2026-12-02T10:07:03.123456",
            "2026-12-02 10:07:03.123456Z",
            "2026-02-30T00:00:00.000000Z",
            "2026-13-01T00:00:00.000000Z",
            "2026-12-02T24:00:00.000000Z",
            "1969-12-31T23:59:59.999999Z",
            "2026-12-02T10:07:03.12345xZ",
            "+026-12-02T10:07:03.123456Z",
        ] {
            assert!(bad.parse::<Modified>().is_err(), "{bad}");
        }
        // Every day of a few years round-trips through the text.
        if !cfg!(miri) {
            for day in (0..20_000u64).step_by(7) {
                let m = Modified(day * MICROS_PER_DAY + 3_723_000_001);
                assert_eq!(m.to_string().parse::<Modified>().unwrap(), m);
            }
        }
        // After `last` even when the clock isn't; refused past the year 9999.
        assert_eq!(Modified::next(MAX_MICROS - 1).unwrap().0, MAX_MICROS);
        assert!(Modified::next(MAX_MICROS).is_err());
    }

    #[test]
    fn kinds_and_common() {
        assert_eq!("include".parse::<ViewKind>().unwrap(), ViewKind::Include);
        assert_eq!(
            ViewKind::Exclude.as_str().parse::<ViewKind>().unwrap(),
            ViewKind::Exclude
        );
        for bad in ["", "Include", "both"] {
            assert!(matches!(
                bad.parse::<ViewKind>(),
                Err(Error::Request(Reason::ViewKind, _))
            ));
        }
        assert_eq!(first_common(&[1, 3, 5], &[2, 4, 5]), Some(5));
        assert_eq!(first_common(&[1, 3], &[2, 4]), None);
        assert_eq!(first_common(&[], &[1]), None);
    }
}
