//! Input prep: canonical rows (sorted, duplicates summed), the blocked
//! kernel's column renumbering + per-row sort, and interaction logs grouped
//! into a CSR (`interactions_to_urm`).

use std::borrow::Cow;

use rayon::prelude::*;

use crate::Error;
use crate::csr::{CsrView, check_indptr};
use crate::setters::setters;

/// Entries per sequential leaf; rows of ~100 entries sort in L1.
pub(crate) const LEAF_NNZ: usize = 1 << 16;

/// Renumbers columns (`c -> forward[c]`) and sorts every row by column,
/// carrying `data` along (None: the pattern only), in place and in parallel
/// on the current rayon pool. Already-sorted rows are left as they are.
///
/// Replaces numpy's gather + scipy's single-threaded `sort_indices`: 2.1 s of
/// the 3.3 s recommendation call on Yambda 50M (S with 93M entries).
///
/// The driver's own arrays only (already checked): no checks here; an index
/// past `forward` panics on the bounds check.
pub(crate) fn remap_sort_rows(
    indptr: &[i64],
    indices: &mut [i32],
    data: Option<&mut [f32]>,
    forward: &[i32],
) {
    match data {
        Some(data) => remap_sort(indptr, indices, data, forward),
        // zero-sized values: no allocation
        None => remap_sort(indptr, indices, &mut vec![(); indices.len()], forward),
    }
}

fn remap_sort<V: Copy + Send>(
    indptr: &[i64],
    indices: &mut [i32],
    data: &mut [V],
    forward: &[i32],
) {
    par_leaves(indptr, indices, data, LEAF_NNZ, &|_, ip, cols, vals| {
        for c in cols.iter_mut() {
            *c = forward[*c as usize];
        }
        sort_rows(ip, cols, vals);
    });
}

/// Makes every row canonical, as scipy's `sum_duplicates` + `eliminate_zeros`:
/// sorted by column, duplicate columns summed into one entry, zeros (explicit,
/// or sums that cancel) dropped; float32 values. Rows are processed in parallel, then compacted
/// to the front of `indices`/`data` in one sequential pass; returns the new
/// indptr (the first `new_indptr[-1]` entries are the result).
///
/// The canonical pass of `canonical` (parallel; scipy's `sum_duplicates` is
/// single-threaded): duplicate entries would otherwise reach the kernel
/// unsummed (wrong norms and binary counts). `canonical` has already checked
/// indptr, the lengths and the index range; `leaf`: `LEAF_NNZ` (tests: small).
fn canonicalize_rows(
    indptr: &[i64],
    indices: &mut [i32],
    data: &mut [f32],
    leaf: usize,
) -> Vec<i64> {
    // Each row keeps its result at its front; the rest is marked with column -1.
    par_leaves(indptr, indices, data, leaf, &|_, ip, cols, vals| {
        let base = ip[0] as usize;
        let mut pairs = Vec::new();
        for w in ip.windows(2) {
            let (a, z) = (w[0] as usize - base, w[1] as usize - base);
            let kept = canonical_row(&mut cols[a..z], &mut vals[a..z], &mut pairs);
            cols[a + kept..z].fill(-1);
        }
    });
    let mut new_indptr = Vec::with_capacity(indptr.len());
    new_indptr.push(0);
    let mut out = 0;
    for w in indptr.windows(2) {
        let (a, z) = (w[0] as usize, w[1] as usize);
        let kept = indices[a..z].iter().position(|&c| c < 0).unwrap_or(z - a);
        indices.copy_within(a..a + kept, out);
        data.copy_within(a..a + kept, out);
        out += kept;
        new_indptr.push(out as i64);
    }
    new_indptr
}

/// One row made canonical in place, as scipy's `sum_duplicates` +
/// `eliminate_zeros`: sorted by column, duplicates summed (in sorted order),
/// zeros dropped. Returns the kept length; the result is at the front.
/// `pairs`: scratch reused across rows.
fn canonical_row(cols: &mut [i32], vals: &mut [f32], pairs: &mut Vec<(i32, f32)>) -> usize {
    sort_row(cols, vals, pairs);
    let mut n = 0; // entries kept so far, sums still open
    for j in 0..cols.len() {
        if n > 0 && cols[n - 1] == cols[j] {
            vals[n - 1] += vals[j];
        } else {
            (cols[n], vals[n]) = (cols[j], vals[j]);
            n += 1;
        }
    }
    let mut kept = 0;
    for j in 0..n {
        if vals[j] != 0.0 {
            (cols[kept], vals[kept]) = (cols[j], vals[j]);
            kept += 1;
        }
    }
    kept
}

/// Row `r` of (indptr, indices, data) made canonical (`canonical_row`) in
/// `cols`/`vals`; returns its length.
pub(crate) fn canonical_copy(
    (indptr, indices, data): (&[i64], &[i32], &[f32]),
    r: usize,
    cols: &mut Vec<i32>,
    vals: &mut Vec<f32>,
    pairs: &mut Vec<(i32, f32)>,
) -> usize {
    let (a, b) = (indptr[r] as usize, indptr[r + 1] as usize);
    cols.clear();
    cols.extend_from_slice(&indices[a..b]);
    vals.clear();
    vals.extend_from_slice(&data[a..b]);
    canonical_row(cols, vals, pairs)
}

/// Sorts every row of a leaf by column, carrying the values; sorted rows are skipped.
pub(crate) fn sort_rows<V: Copy>(indptr: &[i64], indices: &mut [i32], data: &mut [V]) {
    let base = indptr[0] as usize;
    let mut pairs: Vec<(i32, V)> = Vec::new();
    for w in indptr.windows(2) {
        let (a, z) = (w[0] as usize - base, w[1] as usize - base);
        sort_row(&mut indices[a..z], &mut data[a..z], &mut pairs);
    }
}

fn sort_row<V: Copy>(cols: &mut [i32], vals: &mut [V], pairs: &mut Vec<(i32, V)>) {
    if cols.is_sorted() {
        return;
    }
    pairs.clear();
    pairs.extend(cols.iter().copied().zip(vals.iter().copied()));
    pairs.sort_unstable_by_key(|p| p.0);
    for ((c, v), (pc, pv)) in cols.iter_mut().zip(vals.iter_mut()).zip(pairs.iter()) {
        (*c, *v) = (*pc, *pv);
    }
}

/// Runs `f(first_row, indptr, indices, data)` on leaves of whole rows, in
/// parallel. Splits by entries, so skewed rows
/// balance; a leaf's `indptr` slice is absolute, its `indices`/`data` start at
/// `indptr[0]`.
pub(crate) fn par_leaves<I: Send, V: Send, F>(
    indptr: &[i64],
    indices: &mut [I],
    data: &mut [V],
    leaf: usize,
    f: &F,
) where
    F: Fn(usize, &[i64], &mut [I], &mut [V]) + Sync,
{
    par_leaves_from(0, indptr, indices, data, leaf, f);
}

/// `par_leaves` over one array of row entries (e.g. (column, value) records).
pub(crate) fn par_leaves_one<T: Send, F>(indptr: &[i64], out: &mut [T], leaf: usize, f: &F)
where
    F: Fn(usize, &[i64], &mut [T]) + Sync,
{
    // Zero-sized: split alongside `out`, never allocated.
    let mut none = vec![(); out.len()];
    par_leaves(indptr, out, &mut none, leaf, &|row0, ip, o, _| {
        f(row0, ip, o)
    });
}

fn par_leaves_from<I: Send, V: Send, F>(
    row0: usize,
    indptr: &[i64],
    indices: &mut [I],
    data: &mut [V],
    leaf: usize,
    f: &F,
) where
    F: Fn(usize, &[i64], &mut [I], &mut [V]) + Sync,
{
    let n = indptr.len() - 1;
    let base = indptr[0] as usize;
    if n > 1 && indices.len() > leaf {
        let half = (base + indices.len() / 2) as i64;
        let mid = indptr.partition_point(|&p| p <= half).clamp(1, n - 1);
        let at = indptr[mid] as usize - base;
        let (il, ir) = indices.split_at_mut(at);
        let (dl, dr) = data.split_at_mut(at);
        rayon::join(
            || par_leaves_from(row0, &indptr[..=mid], il, dl, leaf, f),
            || par_leaves_from(row0 + mid, &indptr[mid..], ir, dr, leaf, f),
        );
    } else {
        f(row0, indptr, indices, data);
    }
}

/// What a repeated (user, item) pair keeps in [`interactions_to_urm`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum Duplicates {
    /// The values summed, in input order.
    Sum,
    /// The earliest event's value (by timestamp, then input order).
    First,
    /// The latest event's value (by timestamp, then input order).
    Last,
}

/// An interaction log in your own ids (int32 or int64): one user, one item
/// and (optional) value and timestamp per event. Without values every event
/// counts 1; timestamps only order `Duplicates::First` / `Last`.
/// `Interactions::new(&users, &items).values(&values)`.
#[derive(Clone, Copy, Debug)]
pub struct Interactions<'a> {
    /// Each event's user id.
    pub users: Indices<'a>,
    /// Each event's item id.
    pub items: Indices<'a>,
    /// Each event's value (a rating, [`time_decay`](crate::preprocessing::time_decay)'s weights); None = 1 per event.
    pub values: Option<Values<'a>>,
    /// Each event's timestamp.
    pub timestamps: Option<Timestamps<'a>>,
}

impl<'a> Interactions<'a> {
    /// One event per position of `users` and `items`, no values, no
    /// timestamps.
    pub fn new(users: impl Into<Indices<'a>>, items: impl Into<Indices<'a>>) -> Self {
        Self {
            users: users.into(),
            items: items.into(),
            values: None,
            timestamps: None,
        }
    }
}

setters!(Interactions<'a> {} into { values: Values<'a>, timestamps: Timestamps<'a> });

/// The user-item matrix (URM) of a log in your own ids, with the id maps:
/// `(urm, user_ids, item_ids)`, where row `u` is `user_ids[u]` and column `j`
/// is `item_ids[j]` (both int64, sorted; any ids, gaps are fine). `item_ids`
/// is `serving::Build::ids` for a model built from it.
///
/// ```
/// use similaripy_core::preprocessing::{Duplicates, Interactions, interactions_to_urm};
/// let log = Interactions::new(&[10, 20, 10], &[7, 7, 5]);
/// let (urm, user_ids, item_ids) = interactions_to_urm(&log, Duplicates::Sum)?;
/// assert_eq!((user_ids, item_ids), (vec![10, 20], vec![5, 7]));
/// assert_eq!((urm.indptr(), urm.indices()), (&[0, 2, 3][..], &[0, 1, 1][..]));
/// # Ok::<(), similaripy_core::Error>(())
/// ```
///
/// With [`time_decay`](crate::preprocessing::time_decay) or
/// [`rank_decay`](crate::preprocessing::rank_decay), the weights are the values:
///
/// ```
/// use similaripy_core::preprocessing::{
///     Decay, Duplicates, Interactions, Reference, interactions_to_urm, time_decay,
/// };
/// let (users, items, days) = ([10, 10, 20], [7, 5, 7], [0.0, 30.0, 30.0]);
/// let weights = time_decay(&days, Reference::At(30.0), &Decay::linear(60.0)?)?;
/// let log = Interactions::new(&users, &items).values(&weights);
/// let (urm, _, _) = interactions_to_urm(&log, Duplicates::Sum)?;
/// assert_eq!(urm.data(), [1.0, 0.5, 1.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
///
/// Values are summed in f64, in input order; a pair whose value is 0 in f32
/// isn't stored.
///
/// # Errors
///
/// Lengths that differ, a value or timestamp not finite, more than 2^31 - 1
/// distinct users or items.
pub fn interactions_to_urm(
    log: &Interactions,
    duplicates: Duplicates,
) -> Result<(Csr, Vec<i64>, Vec<i64>), Error> {
    let timestamps = log.timestamps.map(|t| t.to_f64());
    let timestamps = timestamps.as_deref();
    // Before the ids are numbered (fail fast).
    check_events(log.users.len(), log.items.len(), log.values, timestamps)?;
    let (user_ids, users) = codes("users", log.users)?;
    let (item_ids, items) = codes("items", log.items)?;
    let shape = (user_ids.len(), item_ids.len());
    let urm = group(&users, &items, log.values, timestamps, shape, duplicates);
    Ok((urm, user_ids, item_ids))
}

/// One history per user, owned: the items and weights of user u (`get`) are
/// `ids[offsets[u]..offsets[u + 1]]` with their `weights`. `&histories` goes
/// into [`SparseKnn::recommend_batch`](crate::serving::SparseKnn::recommend_batch) and `score_batch` (there also as the
/// items to score).
///
/// Collect one from any users' lists, in the order you want: a part of
/// another one, or your own `Vec<Vec<i64>>` (weights 1).
///
/// ```
/// use similaripy_core::preprocessing::{HistoryLists, interactions_to_histories};
/// let (user_ids, h) = interactions_to_histories(&[10, 10, 20, 30], &[5, 6, 7, 5], None)?;
///
/// // Users in chunks
/// let last_two: HistoryLists = h.iter().skip(1).take(2).collect();
/// assert_eq!(last_two.ids(), [7, 5]);
///
/// // Chosen users, in this order; one not in the log has an empty history
/// let of = |user| user_ids.binary_search(user).ok().and_then(|u| h.get(u));
/// let chosen: HistoryLists = [30, 99, 10].iter().map(|user| of(user).unwrap_or_default()).collect();
/// assert_eq!((chosen.len(), chosen.ids()), (3, &[5, 5, 6][..]));
///
/// // Your own lists
/// let candidates: HistoryLists = vec![vec![5, 6], vec![7]].iter().collect();
/// assert_eq!(candidates.offsets(), [0, 2, 3]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryLists {
    pub(crate) offsets: Vec<i64>,
    pub(crate) ids: Vec<i64>,
    pub(crate) weights: Vec<f32>,
}

impl HistoryLists {
    /// The number of users (`ids().len()`: the events).
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// No users.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every user's items and weights, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&[i64], &[f32])> {
        (0..self.len()).map_while(|u| self.get(u))
    }

    /// User u's items and weights; None past the last user.
    pub fn get(&self, u: usize) -> Option<(&[i64], &[f32])> {
        let r = *self.offsets.get(u)? as usize..*self.offsets.get(u.checked_add(1)?)? as usize;
        Some((self.ids.get(r.clone())?, self.weights.get(r)?))
    }

    /// n_users + 1 offsets into `ids` and `weights`, from 0 to `ids().len()`.
    pub fn offsets(&self) -> &[i64] {
        &self.offsets
    }

    /// Every user's items (your ids), one history after another.
    pub fn ids(&self) -> &[i64] {
        &self.ids
    }

    /// Their weights, aligned with `ids`.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// `(offsets, ids, weights)`, no copy.
    pub fn into_parts(self) -> (Vec<i64>, Vec<i64>, Vec<f32>) {
        (self.offsets, self.ids, self.weights)
    }
}

/// Each item: a user's ids and weights, as `iter` and `get` give them.
///
/// # Panics
///
/// Panics if a user hasn't one weight per id.
impl<'a> FromIterator<(&'a [i64], &'a [f32])> for HistoryLists {
    fn from_iter<I: IntoIterator<Item = (&'a [i64], &'a [f32])>>(users: I) -> Self {
        let (mut offsets, mut ids, mut weights) = (vec![0], vec![], vec![]);
        for (i, w) in users {
            assert_eq!(i.len(), w.len(), "weights: one weight per history id");
            ids.extend_from_slice(i);
            weights.extend_from_slice(w);
            offsets.push(ids.len() as i64);
        }
        Self {
            offsets,
            ids,
            weights,
        }
    }
}

/// Each item: a user's ids, with weights 1.
impl<'a> FromIterator<&'a [i64]> for HistoryLists {
    fn from_iter<I: IntoIterator<Item = &'a [i64]>>(users: I) -> Self {
        let (mut offsets, mut ids) = (vec![0], vec![]);
        for i in users {
            ids.extend_from_slice(i);
            offsets.push(ids.len() as i64);
        }
        let weights = vec![1.0; ids.len()];
        Self {
            offsets,
            ids,
            weights,
        }
    }
}

/// Each item: a user's ids, with weights 1.
impl<'a> FromIterator<&'a Vec<i64>> for HistoryLists {
    fn from_iter<I: IntoIterator<Item = &'a Vec<i64>>>(users: I) -> Self {
        users.into_iter().map(Vec::as_slice).collect()
    }
}

/// Each user's events as a history, straight from a log in your own ids
/// (a holdout set, say): `(user_ids, histories)`, user u's id is
/// `user_ids[u]` (sorted). Repeated items stay, in input order; an event of
/// weight 0 is dropped, and a user left without events with it. `weights`:
/// one per event (`time_decay`, `rank_decay`); None = 1 each.
///
/// ```
/// use similaripy_core::preprocessing::interactions_to_histories;
/// let (user_ids, h) = interactions_to_histories(&[20, 10, 20], &[7, 5, 7], None)?;
/// assert_eq!(user_ids, [10, 20]);
/// assert_eq!(h.get(1), Some((&[7, 7][..], &[1.0, 1.0][..])));
/// # Ok::<(), similaripy_core::Error>(())
/// ```
///
/// # Errors
///
/// Lengths that differ, a weight not finite, more than 2^31 - 1 distinct users.
pub fn interactions_to_histories<'a>(
    users: impl Into<Indices<'a>>,
    items: impl Into<Indices<'a>>,
    weights: Option<&[f32]>,
) -> Result<(Vec<i64>, HistoryLists), Error> {
    log_histories(users.into(), items.into(), weights)
}

/// One counting sort by user (stable).
fn log_histories(
    users: Indices,
    items: Indices,
    weights: Option<&[f32]>,
) -> Result<(Vec<i64>, HistoryLists), Error> {
    let bad = |m: String| Err(Error::InvalidInput(m));
    let n = users.len();
    check_events(n, items.len(), None, None)?;
    if let Some(w) = weights {
        if w.len() != n {
            return bad(format!(
                "weights must have one value per event ({n}), got {}",
                w.len()
            ));
        }
        if !w.iter().all(|w| w.is_finite()) {
            return bad("weights must be finite".into());
        }
    }
    let (mut user_ids, mut codes) = codes("users", users)?;
    // Weight 0: code -1, decided once. Both passes below must agree, also when
    // a Python thread changes the weights meanwhile (the binding reads them in place).
    if let Some(w) = weights {
        for (u, _) in codes.iter_mut().zip(w).filter(|(_, w)| **w == 0.0) {
            *u = -1;
        }
    }
    // (event, user code) of every event kept
    let events = || {
        let events = codes.iter().enumerate().filter(|&(_, &u)| u >= 0);
        events.map(|(e, &u)| (e, u as usize))
    };
    let mut next = vec![0i64; user_ids.len()]; // counts, then where each user's next event goes
    events().for_each(|(_, u)| next[u] += 1);
    let mut counts = next.iter();
    user_ids.retain(|_| counts.next() != Some(&0));
    let (mut offsets, mut end) = (vec![0], 0);
    for n in &mut next {
        let count = std::mem::replace(n, end);
        if count > 0 {
            end += count;
            offsets.push(end);
        }
    }
    let (mut ids, mut out) = (vec![0i64; end as usize], vec![0f32; end as usize]);
    for (e, u) in events() {
        let p = next[u] as usize;
        next[u] += 1;
        ids[p] = items.get(e);
        out[p] = weights.map_or(1.0, |w| w[e]);
    }
    Ok((
        user_ids,
        HistoryLists {
            offsets,
            ids,
            weights: out,
        },
    ))
}

/// Each row of a user-item matrix as a history, its values the weights (every
/// training user, or a dataset given as a matrix). `item_ids`: your id of each
/// column (`interactions_to_urm`'s); None = the column indices.
///
/// ```
/// use similaripy_core::preprocessing::{
///     Duplicates, Interactions, interactions_to_urm, urm_to_histories,
/// };
/// let log = Interactions::new(&[10, 20, 10], &[7, 7, 5]);
/// let (urm, _, item_ids) = interactions_to_urm(&log, Duplicates::Sum)?;
/// let h = urm_to_histories(&urm, Some(&item_ids))?;
/// assert_eq!(h.get(0), Some((&[5, 7][..], &[1.0, 1.0][..])));
/// # Ok::<(), similaripy_core::Error>(())
/// ```
///
/// The matrix is copied canonical first ([`canonical`]: duplicates summed, no
/// zeros).
///
/// # Errors
///
/// [`canonical`]'s, `item_ids` without one id per column.
pub fn urm_to_histories<'a>(
    urm: impl Into<Sparse<'a>>,
    item_ids: Option<&[i64]>,
) -> Result<HistoryLists, Error> {
    urm_histories(urm.into(), item_ids)
}

fn urm_histories(urm: Sparse, item_ids: Option<&[i64]>) -> Result<HistoryLists, Error> {
    let n_cols = urm.shape().1;
    if let Some(ids) = item_ids.filter(|ids| ids.len() != n_cols) {
        return Err(Error::InvalidInput(format!(
            "item_ids must have one id per column ({n_cols}), got {}",
            ids.len()
        )));
    }
    let urm = canonical_named("urm", urm)?;
    let id = |&c: &i32| item_ids.map_or(c.into(), |ids| ids[c as usize]);
    Ok(HistoryLists {
        ids: urm.indices.par_iter().map(id).collect(),
        offsets: urm.indptr,
        weights: urm.data,
    })
}

/// One user, one item and (optional) one finite value and timestamp per
/// event. A NaN would be summed into the matrix, a NaN timestamp would order
/// first / last arbitrarily.
fn check_events(
    n: usize,
    n_items: usize,
    values: Option<Values>,
    t: Option<&[f64]>,
) -> Result<(), Error> {
    let bad = |m: String| Err(Error::InvalidInput(m));
    if n_items != n {
        return bad(format!(
            "users and items must have the same length, got {n} and {n_items}"
        ));
    }
    for (name, x) in [("values", values), ("timestamps", t.map(Values::F64))] {
        let Some(x) = x else { continue };
        if x.len() != n {
            return bad(format!(
                "{name} must have one value per interaction ({n}), got {}",
                x.len()
            ));
        }
        if !(0..n).all(|e| x.get(e).is_finite()) {
            return bad(format!("{name} must be finite"));
        }
    }
    Ok(())
}

/// (sorted distinct ids, each id's position among them): a lookup table for
/// dense ids (range <= 2x the events), O(n); else a sort and a binary search
/// per id.
pub(crate) fn codes(name: &str, ids: Indices) -> Result<(Vec<i64>, Vec<i32>), Error> {
    match ids {
        Indices::I32(ids) => codes_of(name, ids),
        Indices::I64(ids) => codes_of(name, ids),
    }
}

fn codes_of<I>(name: &str, ids: &[I]) -> Result<(Vec<i64>, Vec<i32>), Error>
where
    I: Copy + Ord + Send + Sync + Into<i64>,
{
    let (Some(&lo), Some(&hi)) = (ids.iter().min(), ids.iter().max()) else {
        return Ok((Vec::new(), Vec::new()));
    };
    let (lo, hi): (i64, i64) = (lo.into(), hi.into());
    let (mut vocab, codes): (Vec<i64>, Vec<i32>) = match hi.checked_sub(lo) {
        Some(span) if (span as u64) < 2 * ids.len() as u64 + 1024 => {
            let mut table = vec![-1i32; span as usize + 1];
            for &id in ids {
                table[(id.into() - lo) as usize] = 0;
            }
            let mut vocab = Vec::new();
            for (code, id) in table.iter_mut().zip(lo..=hi) {
                if *code == 0 {
                    *code = vocab.len() as i32;
                    vocab.push(id);
                }
            }
            let code = |&id: &I| table[(id.into() - lo) as usize];
            (vocab, ids.par_iter().map(code).collect())
        }
        _ => {
            let mut vocab = ids.to_vec();
            vocab.par_sort_unstable();
            vocab.dedup();
            let code = |id: &I| vocab.partition_point(|v| v < id) as i32;
            let codes = ids.par_iter().map(code).collect();
            (vocab.into_iter().map(Into::into).collect(), codes)
        }
    };
    vocab.shrink_to_fit();
    if vocab.len() > i32::MAX as usize {
        return Err(Error::InvalidInput(format!(
            "at most {} distinct {name} (int32 indices), got {}",
            i32::MAX,
            vocab.len()
        )));
    }
    Ok((vocab, codes))
}

/// `interactions_to_urm` on row and column numbers (`codes`) and checked
/// events: a canonical CSR of `shape`. A counting sort by row (stable: input
/// order), then per row, in parallel, a stable sort by (col, timestamp) and
/// one pass per pair: values summed in that order, or the first / last value
/// (timestamps only order first / last). Pairs whose value is 0 in f32 aren't
/// stored. Peak: the per-row buckets (col + value + timestamp per event) plus
/// the output.
fn group(
    rows: &[i32],
    cols: &[i32],
    values: Option<Values>,
    t: Option<&[f64]>,
    (n_rows, n_cols): (usize, usize),
    duplicates: Duplicates,
) -> Csr {
    let n = rows.len();
    let t = t.filter(|_| duplicates != Duplicates::Sum); // a sum needs no order
    // Counting sort by row: bucket offsets, then a stable scatter.
    let mut start = vec![0usize; n_rows + 1];
    for &r in rows {
        start[r as usize + 1] += 1;
    }
    for r in 0..n_rows {
        start[r + 1] += start[r];
    }
    let mut b_col = vec![0i32; n];
    let mut b_val = values.map(|_| vec![0f64; n]);
    let mut b_t = t.map(|_| vec![0f64; n]);
    let mut next = start.clone();
    for e in 0..n {
        let p = next[rows[e] as usize];
        next[rows[e] as usize] += 1;
        b_col[p] = cols[e];
        if let (Some(b), Some(v)) = (b_val.as_mut(), values) {
            b[p] = v.get(e);
        }
        if let (Some(b), Some(t)) = (b_t.as_mut(), t) {
            b[p] = t[e];
        }
    }
    drop(next);

    // Per row: (cols, values) of its stored pairs.
    let row_out: Vec<(Vec<i32>, Vec<f32>)> = (0..n_rows)
        .into_par_iter()
        .map(|r| {
            let (a, z) = (start[r], start[r + 1]);
            let c = &b_col[a..z];
            let v = b_val.as_deref().map(|b| &b[a..z]);
            let ts = b_t.as_deref().map(|b| &b[a..z]);
            let mut order: Vec<usize> = (0..z - a).collect();
            order.sort_by(|&x, &y| {
                // + 0.0: -0.0 ties with 0.0
                let time = |t: &[f64]| (t[x] + 0.0).total_cmp(&(t[y] + 0.0));
                c[x].cmp(&c[y])
                    .then_with(|| ts.map_or(std::cmp::Ordering::Equal, time))
            });
            let (mut oc, mut ov) = (Vec::new(), Vec::new());
            let mut g = 0;
            while g < order.len() {
                let mut h = g;
                while h < order.len() && c[order[h]] == c[order[g]] {
                    h += 1;
                }
                let group = &order[g..h];
                let val = |e: usize| v.map_or(1.0, |v| v[e]);
                let value = match duplicates {
                    Duplicates::Sum => group.iter().map(|&e| val(e)).sum::<f64>(),
                    Duplicates::First => val(group[0]),
                    Duplicates::Last => val(group[group.len() - 1]),
                };
                if value as f32 != 0.0 {
                    oc.push(c[group[0]]);
                    ov.push(value as f32);
                }
                g = h;
            }
            (oc, ov)
        })
        .collect();
    drop((b_col, b_val, b_t));

    let nnz: usize = row_out.iter().map(|o| o.0.len()).sum();
    let mut out = Csr {
        indptr: Vec::with_capacity(n_rows + 1),
        indices: Vec::with_capacity(nnz),
        data: Vec::with_capacity(nnz),
        n_cols,
    };
    out.indptr.push(0);
    for (oc, ov) in row_out {
        out.indices.extend_from_slice(&oc);
        out.data.extend_from_slice(&ov);
        out.indptr.push(out.indices.len() as i64);
    }
    out
}

/// A caller's indices or ids: int32 or int64 (scipy's two widths).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Indices<'a> {
    /// int32 indices.
    I32(&'a [i32]),
    /// int64 indices.
    I64(&'a [i64]),
}

/// A caller's values: float32 or float64 (cast to float32 on the copy).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Values<'a> {
    /// float32 values.
    F32(&'a [f32]),
    /// float64 values.
    F64(&'a [f64]),
}

/// A caller's timestamps, in any one unit: int64 (epoch seconds, ms, ...) or
/// float64. Read as float64: whole numbers are exact up to 2^53 (epoch
/// microseconds fit, nanoseconds are rounded to 256).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Timestamps<'a> {
    /// int64 timestamps.
    I64(&'a [i64]),
    /// float64 timestamps.
    F64(&'a [f64]),
}

macro_rules! from_slices {
    ($t:ident, $v:ident, $x:ty) => {
        impl<'a> From<&'a [$x]> for $t<'a> {
            fn from(s: &'a [$x]) -> Self {
                Self::$v(s)
            }
        }
        impl<'a> From<&'a Vec<$x>> for $t<'a> {
            fn from(s: &'a Vec<$x>) -> Self {
                Self::$v(s)
            }
        }
        impl<'a, const N: usize> From<&'a [$x; N]> for $t<'a> {
            fn from(s: &'a [$x; N]) -> Self {
                Self::$v(s)
            }
        }
    };
}
from_slices!(Indices, I32, i32);
from_slices!(Indices, I64, i64);
from_slices!(Values, F32, f32);
from_slices!(Values, F64, f64);
from_slices!(Timestamps, I64, i64);
from_slices!(Timestamps, F64, f64);

impl<'a> Timestamps<'a> {
    /// int64: one converted copy.
    pub(crate) fn to_f64(self) -> Cow<'a, [f64]> {
        match self {
            Self::I64(s) => s.iter().map(|&t| t as f64).collect(),
            Self::F64(s) => s.into(),
        }
    }
}

impl Indices<'_> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::I32(s) => s.len(),
            Self::I64(s) => s.len(),
        }
    }

    fn get(&self, i: usize) -> i64 {
        match self {
            Self::I32(s) => s[i].into(),
            Self::I64(s) => s[i],
        }
    }
}

impl Values<'_> {
    fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    fn get(&self, i: usize) -> f64 {
        match self {
            Self::F32(s) => s[i].into(),
            Self::F64(s) => s[i],
        }
    }
}

/// Width and length only (a matrix can be gigabytes).
impl std::fmt::Debug for Indices<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let w = if matches!(self, Self::I32(_)) {
            "i32"
        } else {
            "i64"
        };
        write!(f, "{w}[{}]", self.len())
    }
}

/// Width and length only (a matrix can be gigabytes).
impl std::fmt::Debug for Values<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let w = if matches!(self, Self::F32(_)) {
            "f32"
        } else {
            "f64"
        };
        write!(f, "{w}[{}]", self.len())
    }
}

/// Width and length only (a log can be gigabytes).
impl std::fmt::Debug for Timestamps<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::I64(s) => write!(f, "i64[{}]", s.len()),
            Self::F64(s) => write!(f, "f64[{}]", s.len()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Csr,
    Csc,
    Coo,
}

/// A caller's sparse matrix, borrowed and never trusted: CSR, CSC or COO
/// arrays of int32 or int64 indices and float32 or float64 values, any order,
/// duplicates and zeros allowed. Every function that reads one copies it into
/// canonical form first ([`canonical`]), except `serving::SparseKnn::new`, which
/// reads a CSR in place, converting only the arrays that aren't int64 offsets,
/// int32 indices or float32 values; a result goes back in as `&csr` (or
/// `csr.t()`, its transpose).
///
/// ```
/// use similaripy_core::preprocessing::Sparse;
/// let (indptr, indices, data) = ([0i32, 2, 3], [0i32, 2, 1], [1.0f64, 2.0, 3.0]);
/// let m = Sparse::csr((2, 3), &indptr, &indices, &data);
/// assert_eq!(m.shape(), (2, 3));
/// ```
#[derive(Clone, Copy)]
pub struct Sparse<'a> {
    format: Format,
    shape: (usize, usize),
    major: Indices<'a>,
    minor: Indices<'a>,
    data: Values<'a>,
}

impl<'a> Sparse<'a> {
    /// Compressed rows: row `r`'s entries are `indptr[r]..indptr[r + 1]`,
    /// `indices` their columns.
    pub fn csr(
        shape: (usize, usize),
        indptr: impl Into<Indices<'a>>,
        indices: impl Into<Indices<'a>>,
        data: impl Into<Values<'a>>,
    ) -> Self {
        Self::new(
            Format::Csr,
            shape,
            indptr.into(),
            indices.into(),
            data.into(),
        )
    }

    /// Compressed columns: column `c`'s entries are `indptr[c]..indptr[c + 1]`,
    /// `indices` their rows.
    pub fn csc(
        shape: (usize, usize),
        indptr: impl Into<Indices<'a>>,
        indices: impl Into<Indices<'a>>,
        data: impl Into<Values<'a>>,
    ) -> Self {
        Self::new(
            Format::Csc,
            shape,
            indptr.into(),
            indices.into(),
            data.into(),
        )
    }

    /// Coordinates: one (row, col, value) per entry.
    pub fn coo(
        shape: (usize, usize),
        rows: impl Into<Indices<'a>>,
        cols: impl Into<Indices<'a>>,
        data: impl Into<Values<'a>>,
    ) -> Self {
        Self::new(Format::Coo, shape, rows.into(), cols.into(), data.into())
    }

    fn new(
        format: Format,
        shape: (usize, usize),
        major: Indices<'a>,
        minor: Indices<'a>,
        data: Values<'a>,
    ) -> Self {
        Self {
            format,
            shape,
            major,
            minor,
            data,
        }
    }

    /// `(n_rows, n_cols)`.
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// Any entry stored, in either array (they are not checked yet).
    pub(crate) fn has_entries(&self) -> bool {
        self.minor.len() > 0 || self.data.len() > 0
    }

    /// The transpose, on the same arrays (no copy): a CSR reads as a CSC and
    /// back, a COO swaps rows and columns.
    pub fn t(&self) -> Self {
        let &Self {
            format,
            shape: (n_rows, n_cols),
            major,
            minor,
            data,
        } = self;
        let (format, major, minor) = match format {
            Format::Csr => (Format::Csc, major, minor),
            Format::Csc => (Format::Csr, major, minor),
            Format::Coo => (Format::Coo, minor, major),
        };
        Self::new(format, (n_cols, n_rows), major, minor, data)
    }

    /// `f` on this matrix as a checked `CsrView` (any row order). A CSR is
    /// read in place: only an array of another type than the core's (int64
    /// offsets, int32 indices, float32 values) is converted, freed after `f`.
    /// Other formats: one canonical copy. `name`: this matrix in the errors.
    pub(crate) fn with_csr_view<T>(
        &self,
        name: &str,
        f: impl FnOnce(CsrView) -> Result<T, Error>,
    ) -> Result<T, Error> {
        if self.format != Format::Csr {
            return f(canonical_named(name, *self)?.view()?);
        }
        let (n_rows, n_cols) = self.shape;
        let bad = |m: &str| Err(Error::InvalidInput(format!("{name}: {m}")));
        let indptr: Cow<[i64]> = match self.major {
            Indices::I32(p) => p.iter().map(|&p| p.into()).collect(),
            Indices::I64(p) => p.into(),
        };
        if indptr.len() != n_rows + 1 {
            return bad("len(indptr) != n_rows + 1");
        }
        let indices: Cow<[i32]> = match self.minor {
            Indices::I32(i) => i.into(),
            // Checked before the cast, which would wrap.
            Indices::I64(i) if !in_range(i, n_cols) => return bad("column index out of range"),
            Indices::I64(i) => i.iter().map(|&c| c as i32).collect(),
        };
        let data: Cow<[f32]> = match self.data {
            Values::F32(d) => d.into(),
            Values::F64(d) => d.iter().map(|&v| v as f32).collect(),
        };
        f(CsrView::named(name, &indptr, &indices, &data, n_cols)?)
    }
}

/// Format, shape and sizes only (a matrix can be gigabytes).
impl std::fmt::Debug for Sparse<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sparse")
            .field("format", &self.format)
            .field("shape", &self.shape)
            .field("nnz", &self.data.len())
            .finish()
    }
}

/// A canonical CSR, as the core returns it: rows sorted by column, no
/// duplicate columns, no stored zeros, float32 values. A result only: every
/// function takes `&csr` as an input like any other and checks it again. Your
/// own arrays, or changed ones, go in as a [`Sparse::csr`].
///
/// # Examples
///
/// ```
/// use similaripy_core::preprocessing::{Sparse, canonical};
/// let m = canonical(Sparse::coo((2, 3), &[0, 0, 1], &[2, 0, 1], &[1.0, 2.0, 3.0]))?;
/// assert_eq!(m.shape(), (2, 3));
/// assert_eq!(m.row(0), Some((&[0, 2][..], &[2.0, 1.0][..])));
/// // The arrays, borrowed or taken (no copy)
/// assert_eq!(m.indptr(), [0, 2, 3]);
/// let (indptr, indices, mut data) = m.into_parts();
/// data[0] = 4.0;
/// let changed = canonical(Sparse::csr((2, 3), &indptr, &indices, &data))?;
/// # assert_eq!(changed.data(), [4.0, 1.0, 3.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
#[derive(Clone, PartialEq)]
pub struct Csr {
    pub(crate) indptr: Vec<i64>,
    pub(crate) indices: Vec<i32>,
    pub(crate) data: Vec<f32>,
    pub(crate) n_cols: usize,
}

impl Csr {
    /// The number of rows.
    pub fn n_rows(&self) -> usize {
        self.indptr.len() - 1
    }

    /// The number of columns.
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// The number of entries stored.
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row offsets, length n_rows + 1, from 0 to nnz.
    pub fn indptr(&self) -> &[i64] {
        &self.indptr
    }

    /// The column of each entry, sorted within each row.
    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    /// The value of each entry.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// `(indptr, indices, data)`, no copy.
    pub fn into_parts(self) -> (Vec<i64>, Vec<i32>, Vec<f32>) {
        (self.indptr, self.indices, self.data)
    }

    /// Row r's columns and values; None past the last row.
    pub fn row(&self, r: usize) -> Option<(&[i32], &[f32])> {
        let r = *self.indptr.get(r)? as usize..*self.indptr.get(r.checked_add(1)?)? as usize;
        Some((self.indices.get(r.clone())?, self.data.get(r)?))
    }

    /// `(n_rows, n_cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.n_rows(), self.n_cols)
    }

    /// This matrix as an input, borrowed (no copy).
    pub fn as_sparse(&self) -> Sparse<'_> {
        Sparse::csr(self.shape(), &self.indptr, &self.indices, &self.data)
    }

    /// The transpose as an input, borrowed (no copy): `as_sparse().t()`.
    pub fn t(&self) -> Sparse<'_> {
        self.as_sparse().t()
    }

    /// This matrix as a `CsrView`, checked (`CsrView::new`): the crate edits
    /// the arrays in place.
    pub(crate) fn view(&self) -> Result<CsrView<'_>, Error> {
        CsrView::new(&self.indptr, &self.indices, &self.data, self.n_cols)
    }

    /// Without the zeros an operation made (a canonical CSR stores none):
    /// one serial pass, none when there is no zero.
    pub(crate) fn without_zeros(mut self) -> Self {
        if !self.data.contains(&0.0) {
            return self;
        }
        let (mut w, mut a) = (0, 0); // a: the row's old start (indptr[r] is already rewritten)
        for r in 0..self.n_rows() {
            let z = self.indptr[r + 1] as usize;
            for j in std::mem::replace(&mut a, z)..z {
                if self.data[j] != 0.0 {
                    (self.indices[w], self.data[w]) = (self.indices[j], self.data[j]);
                    w += 1;
                }
            }
            self.indptr[r + 1] = w as i64;
        }
        self.indices.truncate(w);
        self.data.truncate(w);
        self
    }
}

/// `Csr::as_sparse`: a result goes into any function as `&csr`.
// The functions that take it only convert, then call a private one that is
// not generic: compiled here, optimized as this crate is, not in the
// caller's crate (a debug build there ran `similarity` 4x slower).
impl<'a> From<&'a Csr> for Sparse<'a> {
    fn from(m: &'a Csr) -> Self {
        m.as_sparse()
    }
}

/// Sizes only (a matrix can be gigabytes).
impl std::fmt::Debug for Csr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Csr")
            .field("shape", &self.shape())
            .field("nnz", &self.indptr.last().copied().unwrap_or(0))
            .finish()
    }
}

/// The one door in: a caller's matrix copied once into an owned canonical
/// CSR of f32 values. The cast comes before duplicates are summed (a float64
/// value past float32's range becomes inf, a tiny one 0 and is dropped).
///
/// CSR: a cast copy. CSC and COO: one serial, stable counting sort by row (as
/// scipy's `tocsr`): CSC rows come out sorted with duplicates in stored order,
/// COO rows keep their stored order. Then the copy is checked (rows strictly
/// increasing, no zeros: one parallel pass) and made canonical
/// (on the current rayon pool) when it is not. Peak: the output +
/// O(rows + cols).
///
/// # Errors
///
/// Lengths or offsets that don't match the shape, an index out of range, more
/// than 2^31 rows or columns.
///
/// # Examples
///
/// ```
/// use similaripy_core::preprocessing::{Sparse, canonical};
/// // (0, 1) twice: summed. (1, 0) is 0: dropped.
/// let m = canonical(Sparse::coo((2, 2), &[0, 0, 1], &[1, 1, 0], &[1.0, 2.0, 0.0]))?;
/// assert_eq!((m.row(0), m.row(1)), (Some((&[1][..], &[3.0][..])), Some((&[][..], &[][..]))));
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn canonical<'a>(matrix: impl Into<Sparse<'a>>) -> Result<Csr, Error> {
    canonical_named("matrix", matrix.into())
}

/// `canonical` with the matrix's `name` in the errors: the caller's argument.
/// The bindings call it with the GIL released: under free-threading, a
/// concurrent write to the input arrays races the copy.
pub(crate) fn canonical_named(name: &str, m: Sparse) -> Result<Csr, Error> {
    match m.major {
        Indices::I32(p) => with_minor(name, &m, p),
        Indices::I64(p) => with_minor(name, &m, p),
    }
}

fn with_minor<P: Copy + Into<i64>>(name: &str, m: &Sparse, major: &[P]) -> Result<Csr, Error> {
    match m.minor {
        Indices::I32(i) => with_data(name, m, major, i),
        Indices::I64(i) => with_data(name, m, major, i),
    }
}

fn with_data<P, I>(name: &str, m: &Sparse, major: &[P], minor: &[I]) -> Result<Csr, Error>
where
    P: Copy + Into<i64>,
    I: Copy + Into<i64>,
{
    match m.data {
        Values::F32(d) => copy(name, m.format, m.shape, major, minor, d),
        Values::F64(d) => copy(name, m.format, m.shape, major, minor, d),
    }
}

fn in_range<I: Copy + Into<i64>>(ids: &[I], n: usize) -> bool {
    ids.iter().all(|&x| (0..n as i64).contains(&x.into()))
}

fn copy<P, I, V>(
    name: &str,
    format: Format,
    (n_rows, n_cols): (usize, usize),
    major: &[P],
    minor: &[I],
    data: &[V],
) -> Result<Csr, Error>
where
    P: Copy + Into<i64>,
    I: Copy + Into<i64>,
    V: Copy + Into<f64>,
{
    let bad = |m: &str| Error::InvalidInput(format!("{name}: {m}"));
    if n_cols > i32::MAX as usize + 1 {
        return Err(bad("more than 2^31 columns (column ids are int32)"));
    }
    // A COO can claim any number: the copy allocates n_rows + 1 offsets.
    if n_rows > i32::MAX as usize + 1 {
        return Err(bad("more than 2^31 rows (row ids are int32)"));
    }
    let cast = |v: &V| (*v).into() as f32;
    let (mut indptr, mut indices, mut data) = match format {
        Format::Csr | Format::Csc if data.len() != minor.len() => {
            return Err(bad("len(data) != len(indices)"));
        }
        Format::Coo if major.len() != minor.len() || data.len() != major.len() => {
            return Err(bad("rows, cols and data must have the same length"));
        }
        Format::Csr => {
            let indptr = offsets(name, major, n_rows, minor.len())?;
            if !in_range(minor, n_cols) {
                return Err(bad("column index out of range"));
            }
            let indices = minor.iter().map(|&c| c.into() as i32).collect();
            (indptr, indices, data.iter().map(cast).collect())
        }
        Format::Csc => {
            let colptr = offsets(name, major, n_cols, minor.len())?;
            if !in_range(minor, n_rows) {
                return Err(bad("row index out of range"));
            }
            let cols = colptr
                .windows(2)
                .enumerate()
                .flat_map(|(j, w)| std::iter::repeat_n(j as i32, (w[1] - w[0]) as usize));
            scatter(minor, cols, data, n_rows, cast)
        }
        Format::Coo => {
            if !in_range(major, n_rows) || !in_range(minor, n_cols) {
                return Err(bad("row or column index out of range"));
            }
            scatter(
                major,
                minor.iter().map(|&c| c.into() as i32),
                data,
                n_rows,
                cast,
            )
        }
    };
    if !is_canonical(&indptr, &indices, &data) {
        indptr = canonicalize_rows(&indptr, &mut indices, &mut data, LEAF_NNZ);
        let nnz = indptr[n_rows] as usize;
        indices.truncate(nnz);
        data.truncate(nnz);
    }
    Ok(Csr {
        indptr,
        indices,
        data,
        n_cols,
    })
}

/// Rows strictly increasing by column and no stored zero: the canonical
/// form, checked on the copy (a caller's flag is never trusted). In
/// parallel past `LEAF_NNZ` entries only, as `par_leaves`: rayon's split of
/// a small matrix costs more than the check (and made a normalization
/// proptest 12x slower under Miri, which runs every thread switch).
fn is_canonical(indptr: &[i64], indices: &[i32], data: &[f32]) -> bool {
    let sorted = |w: &[i64]| {
        let row = &indices[w[0] as usize..w[1] as usize];
        row.windows(2).all(|p| p[0] < p[1])
    };
    !data.contains(&0.0)
        && if indices.len() > LEAF_NNZ {
            indptr.par_windows(2).all(sorted)
        } else {
            indptr.windows(2).all(sorted)
        }
}

/// A caller's `n_major + 1` offsets widened to i64 and checked (`check_indptr`).
fn offsets<I: Copy + Into<i64>>(
    name: &str,
    ptr: &[I],
    n_major: usize,
    nnz: usize,
) -> Result<Vec<i64>, Error> {
    if ptr.len() != n_major + 1 {
        return Err(Error::InvalidInput(format!(
            "{name}: len(indptr) != {n_major} + 1"
        )));
    }
    let ptr: Vec<i64> = ptr.iter().map(|&p| p.into()).collect();
    check_indptr(name, &ptr, nnz)?;
    Ok(ptr)
}

/// Stable counting sort of entries by row (ids already checked): each row's
/// entries in input order, values cast on the way.
fn scatter<I: Copy + Into<i64>, V>(
    rows: &[I],
    cols: impl Iterator<Item = i32>,
    data: &[V],
    n_rows: usize,
    cast: impl Fn(&V) -> f32,
) -> (Vec<i64>, Vec<i32>, Vec<f32>) {
    let row = |r: I| r.into() as usize;
    let mut indptr = vec![0i64; n_rows + 1];
    for &r in rows {
        indptr[row(r) + 1] += 1;
    }
    for i in 0..n_rows {
        indptr[i + 1] += indptr[i];
    }
    let mut next = indptr.clone();
    let (mut out_cols, mut out_vals) = (vec![0i32; rows.len()], vec![0f32; rows.len()]);
    for ((&r, c), v) in rows.iter().zip(cols).zip(data) {
        let p = &mut next[row(r)];
        out_cols[*p as usize] = c;
        out_vals[*p as usize] = cast(v);
        *p += 1;
    }
    (indptr, out_cols, out_vals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        // Miri runs ~1000x slower: 8 cases (256 made the Miri job 80-105 min).
        #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 8 } else { 256 }))]
        // Same rows as a remap + sort per row, each value still on its column, however it splits.
        #[test]
        fn matches_per_row_sort(
            rows in proptest::collection::vec(proptest::collection::vec(0i32..20, 0..8), 1..30),
            remap in any::<bool>(),
            leaf in 0usize..8,
        ) {
            let forward: Vec<i32> = if remap { (0..20).rev().collect() } else { vec![] };
            let mut indptr = vec![0];
            let mut indices = vec![];
            for r in &rows {
                indices.extend(r);
                indptr.push(indices.len() as i64);
            }
            // value = original column, so pairs can be checked after the move
            let mut data: Vec<f32> = indices.iter().map(|&c| c as f32).collect();
            // the entry, pattern only (zero-sized values), as reference for the columns
            let mut pattern = indices.clone();
            let identity: Vec<i32> = (0..20).collect();
            remap_sort_rows(&indptr, &mut pattern, None, if remap { &forward } else { &identity });
            // small leaves exercise the parallel split
            par_leaves(&indptr, &mut indices, &mut data, leaf, &|_, ip, c, d| {
                if remap {
                    for x in c.iter_mut() {
                        *x = forward[*x as usize];
                    }
                }
                sort_rows(ip, c, d);
            });
            for (i, r) in rows.iter().enumerate() {
                let (a, z) = (indptr[i] as usize, indptr[i + 1] as usize);
                let mut want: Vec<i32> = r.iter().map(|&c| if remap { forward[c as usize] } else { c }).collect();
                want.sort();
                prop_assert_eq!(&indices[a..z], &want[..]);
                prop_assert_eq!(&pattern[a..z], &want[..]);
                for (&c, &v) in indices[a..z].iter().zip(&data[a..z]) {
                    let orig = if remap { forward[c as usize] } else { c }; // forward is its own inverse
                    prop_assert_eq!(v, orig as f32);
                }
            }
        }
    }

    proptest! {
        // Miri runs ~1000x slower: 8 cases (256 made the Miri job 80-105 min).
        #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 8 } else { 256 }))]
        // Same as a dense per-row sum: every column once, sorted, non-zero sums only.
        #[test]
        fn canonicalize_matches_dense_sum(
            rows in proptest::collection::vec(
                proptest::collection::vec((0i32..6, prop_oneof![Just(0.0f32), Just(1.0), Just(-1.0), Just(2.5)]), 0..10),
                1..if cfg!(miri) { 10 } else { 30 }, // Miri: each rayon split is costly
            ),
            leaf in 0usize..8,
        ) {
            let mut indptr = vec![0];
            let (mut indices, mut data) = (vec![], vec![]);
            for r in &rows {
                for &(c, v) in r {
                    indices.push(c);
                    data.push(v);
                }
                indptr.push(indices.len() as i64);
            }
            let new_indptr = canonicalize_rows(&indptr, &mut indices, &mut data, leaf);
            prop_assert_eq!(new_indptr.len(), indptr.len());
            for (i, r) in rows.iter().enumerate() {
                let mut dense = [0.0f32; 6];
                for &(c, v) in r {
                    dense[c as usize] += v;
                }
                let want: Vec<(i32, f32)> = (0..6).filter(|&c| dense[c] != 0.0).map(|c| (c as i32, dense[c])).collect();
                let (a, z) = (new_indptr[i] as usize, new_indptr[i + 1] as usize);
                let got: Vec<(i32, f32)> = indices[a..z].iter().copied().zip(data[a..z].iter().copied()).collect();
                prop_assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn urm_of_any_ids() {
        // Unsorted, negative and extreme ids; values + timestamps reach the grouping.
        let users = [i64::MAX, -5, i64::MAX, -5, i64::MAX];
        let items = [7, i64::MIN, 7, 3, 3];
        let (values, t) = ([1.0, 2.0, 4.0, 8.0, 16.0], [9.0, 0.0, 1.0, 0.0, 0.0]);
        let log = Interactions::new(&users, &items)
            .values(&values)
            .timestamps(&t);
        let (urm, user_ids, item_ids) = interactions_to_urm(&log, Duplicates::Last).unwrap();
        assert_eq!(user_ids, [-5, i64::MAX]);
        assert_eq!(item_ids, [i64::MIN, 3, 7]);
        assert_eq!(urm.shape(), (2, 3));
        assert_eq!((urm.indptr, urm.indices), (vec![0, 2, 4], vec![0, 1, 1, 2]));
        assert_eq!(urm.data, [2.0, 8.0, 16.0, 1.0]);
        // int64 timestamps, float32 values: the same matrix.
        let t64 = t.map(|t| t as i64);
        let log = log.timestamps(&t64);
        let v32 = values.map(|v| v as f32);
        let (urm32, ..) = interactions_to_urm(&log.values(&v32), Duplicates::Last).unwrap();
        assert_eq!(urm32.data, [2.0, 8.0, 16.0, 1.0]);
        // -0.0 and 0.0 are the same time: input order.
        let tie = Interactions::new(&[1, 1], &[7, 7])
            .values(&[10.0, 20.0])
            .timestamps(&[0.0, -0.0]);
        let last = interactions_to_urm(&tie, Duplicates::Last).unwrap().0;
        assert_eq!(last.data, [20.0]);
        // No events: an empty matrix.
        let (urm, u, i) =
            interactions_to_urm(&Interactions::new(&[0i64; 0], &[0i32; 0]), Duplicates::Sum)
                .unwrap();
        assert_eq!((urm.shape(), u.len(), i.len()), ((0, 0), 0, 0));
        let short = Interactions::new(&users, &[1]);
        let e = interactions_to_urm(&short, Duplicates::Sum).unwrap_err();
        assert!(e.to_string().contains("same length, got 5 and 1"), "{e}");
        let log = Interactions::new(&users, &items);
        let e = |log| {
            interactions_to_urm(&log, Duplicates::Sum)
                .unwrap_err()
                .to_string()
        };
        assert!(e(log.values(&[1.0])).contains("values must have one value per interaction (5)"));
        assert!(e(log.values(&[f64::NAN; 5])).contains("values must be finite"));
        assert!(e(log.values(&[f32::NAN; 5])).contains("values must be finite"));
        assert!(e(log.timestamps(&[f64::NAN; 5])).contains("timestamps must be finite"));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 8 } else { 256 }))]
        // One list per user in input order, weight-0 events (and users left
        // without any) dropped: the same as a map of vectors.
        #[test]
        fn histories_of_a_log(
            events in prop::collection::vec(
                (-4i64..4, -9i32..9, 0u8..3),
                0..if cfg!(miri) { 12 } else { 60 },
            ),
            weighted: bool,
        ) {
            let users: Vec<i64> = events.iter().map(|e| e.0).collect();
            let items: Vec<i32> = events.iter().map(|e| e.1).collect();
            let weights: Vec<f32> = events.iter().map(|e| e.2.into()).collect();
            let mut want = std::collections::BTreeMap::<i64, (Vec<i64>, Vec<f32>)>::new();
            for &(u, i, w) in &events {
                let w = if weighted { w.into() } else { 1.0 };
                if w != 0.0 {
                    let of_u = want.entry(u).or_default();
                    of_u.0.push(i.into());
                    of_u.1.push(w);
                }
            }
            let (user_ids, h) =
                interactions_to_histories(&users, &items, weighted.then_some(&weights[..])).unwrap();
            prop_assert_eq!(&user_ids, &want.keys().copied().collect::<Vec<_>>());
            for (u, (ids, weights)) in want.values().enumerate() {
                prop_assert_eq!(h.get(u), Some((&ids[..], &weights[..])));
            }
            prop_assert!(h.get(want.len()).is_none());
            prop_assert_eq!(h.offsets.len(), want.len() + 1);
            prop_assert_eq!(h.offsets.last().copied(), Some(h.ids.len() as i64));
        }
    }

    #[test]
    fn histories_errors_and_urm_rows() {
        let log = |items: &[i64], w: &[f32]| {
            interactions_to_histories(&[1, 2], items, Some(w))
                .unwrap_err()
                .to_string()
        };
        assert!(log(&[1], &[1.0; 2]).contains("same length, got 2 and 1"));
        assert!(log(&[1, 2], &[1.0]).contains("one value per event (2), got 1"));
        assert!(log(&[1, 2], &[1.0, f32::INFINITY]).contains("weights must be finite"));

        // Duplicates summed, a stored zero dropped, a row left empty.
        let (indptr, indices) = ([0i64, 3, 4], [2i32, 0, 2, 1]);
        let urm = Sparse::csr((2, 3), &indptr, &indices, &[1.0f32, 4.0, 2.0, 0.0]);
        let h = urm_to_histories(urm, Some(&[30, 20, 10])).unwrap();
        assert_eq!(h.get(0), Some((&[30, 10][..], &[4.0, 3.0][..])));
        assert_eq!(h.get(1), Some((&[][..], &[][..])));
        assert_eq!(urm_to_histories(urm, None).unwrap().ids, [0, 2]);
        let e = urm_to_histories(urm, Some(&[1])).unwrap_err().to_string();
        assert!(e.contains("one id per column (3), got 1"), "{e}");
    }

    // The table (dense ids) and the sort agree with a plain reference.
    #[test]
    fn codes_of_dense_and_sparse_ids() {
        let check = |ids: &[i64]| {
            let want: Vec<i64> = std::collections::BTreeSet::from_iter(ids.iter().copied())
                .into_iter()
                .collect();
            let (vocab, codes) = super::codes("ids", ids.into()).unwrap();
            assert_eq!(vocab, want);
            // int32 ids: the same answer.
            if let Ok(ids) = ids
                .iter()
                .map(|&x| x.try_into())
                .collect::<Result<Vec<i32>, _>>()
            {
                assert_eq!(
                    super::codes("ids", (&ids).into()).unwrap(),
                    (vocab.clone(), codes.clone())
                );
            }
            let back: Vec<i64> = codes.iter().map(|&c| vocab[c as usize]).collect();
            assert_eq!(back, ids);
        };
        check(&[]);
        check(&[3, -2, 3, 0, 7]); // table
        check(&[i64::MAX, i64::MAX - 5, i64::MAX]); // table, at the end of the range
        check(&[i64::MIN, i64::MIN + 5]);
        check(&[0, 2 * 2 + 1023]); // table: the largest span for 2 ids
        check(&[0, 2 * 2 + 1024]); // sort
        check(&[5_000, 1, 5_000, 900_000]); // sort
        check(&[i64::MAX, i64::MIN, 0]); // sort: the span overflows
        check(&[i32::MAX.into(), i32::MIN.into(), 0]); // sort: a span past int32
        check(&[i32::MAX.into(), i64::from(i32::MAX) - 5]); // table, at the end of int32
    }

    #[test]
    fn transpose_of_each_format() {
        // 2 x 3: (0, 1) = 2, (1, 0) = 3, (1, 2) = 4
        let (indptr, cols, rows) = ([0i64, 1, 3], [1i32, 0, 2], [0i32, 1, 1]);
        let data = [2.0f32, 3.0, 4.0];
        let csr = Sparse::csr((2, 3), &indptr, &cols, &data);
        let coo = Sparse::coo((2, 3), &rows, &cols, &data);
        let parts = |s: Sparse| {
            let c = canonical(s).unwrap();
            (c.shape(), c.indptr, c.indices, c.data)
        };
        let want = ((3, 2), vec![0, 1, 2, 3], vec![1, 0, 1], vec![3.0, 2.0, 4.0]);
        assert_eq!(parts(csr.t()), want);
        assert_eq!(parts(coo.t()), want);
        assert_eq!(parts(canonical(csr).unwrap().t()), want);
        assert_eq!(parts(csr.t().t()), parts(csr)); // a CSC back to a CSR
    }

    #[test]
    fn group_rules() {
        // events: (row, col, value, t); row 1: a +1/-1 pair
        let rows = [0, 0, 0, 1, 1, 0];
        let cols = [2, 0, 2, 1, 1, 2];
        let vals = [1.0, 5.0, 2.0, 1.0, -1.0, 3.0];
        let t = [7.0, 1.0, 9.0, 0.0, 0.0, 7.0];
        let g = |d| group(&rows, &cols, Some((&vals).into()), Some(&t), (2, 3), d);
        let sum = g(Duplicates::Sum);
        assert_eq!(
            (sum.indptr, sum.indices, sum.data),
            (vec![0, 2, 2], vec![0, 2], vec![5.0, 6.0])
        );
        // (0, 2) by time: 1.0 @7, 3.0 @7 (tie: input order), 2.0 @9
        assert_eq!(g(Duplicates::First).data, [5.0, 1.0, 1.0]); // row 1: first = +1 (tie: input order)
        assert_eq!(g(Duplicates::Last).data, [5.0, 2.0, -1.0]);
        let no_t = group(&rows, &cols, None, None, (2, 3), Duplicates::Sum);
        assert_eq!(
            (no_t.data, no_t.indptr),
            (vec![1.0, 3.0, 2.0], vec![0, 2, 3])
        );
        let bad = |v: f64, t: f64| {
            let (v, t) = ([v], [t]);
            check_events(1, 1, Some((&v).into()), Some(&t))
                .unwrap_err()
                .to_string()
        };
        assert!(bad(f64::NAN, 0.0).contains("values must be finite"));
        assert!(bad(1.0, f64::INFINITY).contains("timestamps must be finite"));
    }

    // Each leaf's first row index matches its slices, however the rows split.
    #[test]
    fn par_leaves_first_row() {
        let indptr: Vec<i64> = vec![0, 1, 1, 3, 4, 6, 6, 7];
        let mut indices = vec![0; 7];
        // value = row of the entry
        let mut data: Vec<usize> = vec![0, 2, 2, 3, 4, 4, 6];
        let seen = std::sync::Mutex::new(vec![false; 7]);
        par_leaves(&indptr, &mut indices, &mut data, 0, &|row0, ip, _, d| {
            let base = ip[0] as usize;
            for (i, w) in ip.windows(2).enumerate() {
                seen.lock().unwrap()[row0 + i] = true;
                for &r in &d[w[0] as usize - base..w[1] as usize - base] {
                    assert_eq!(r, row0 + i);
                }
            }
        });
        assert!(seen.into_inner().unwrap().iter().all(|&s| s));
    }

    /// (indptr, indices) of `entries` (row, col, value) grouped by `major`
    /// (rows for CSR, cols for CSC), stable: entries keep their order.
    fn compressed(
        entries: &[(i64, i64, f64)],
        n_major: usize,
        by_col: bool,
    ) -> (Vec<i64>, Vec<i64>, Vec<f64>) {
        let mut order: Vec<usize> = (0..entries.len()).collect();
        let key = |e: &(i64, i64, f64)| if by_col { e.1 } else { e.0 };
        order.sort_by_key(|&i| key(&entries[i]));
        let mut indptr = vec![0i64; n_major + 1];
        for e in entries {
            indptr[key(e) as usize + 1] += 1;
        }
        for i in 0..n_major {
            indptr[i + 1] += indptr[i];
        }
        let minor = order
            .iter()
            .map(|&i| if by_col { entries[i].0 } else { entries[i].1 })
            .collect();
        (indptr, minor, order.iter().map(|&i| entries[i].2).collect())
    }

    /// Every format and index type of `entries`, made canonical.
    fn every_form(entries: &[(i64, i64, f64)], shape: (usize, usize)) -> Vec<Csr> {
        let (rp, rc, rv) = compressed(entries, shape.0, false);
        let (cp, cr, cv) = compressed(entries, shape.1, true);
        let (rows, cols, vals): (Vec<i64>, Vec<i64>, Vec<f64>) = (
            entries.iter().map(|e| e.0).collect(),
            entries.iter().map(|e| e.1).collect(),
            entries.iter().map(|e| e.2).collect(),
        );
        let n32 = |v: &[i64]| v.iter().map(|&x| x as i32).collect::<Vec<i32>>();
        let (rp32, rc32, cp32, cr32, rows32, cols32) = (
            n32(&rp),
            n32(&rc),
            n32(&cp),
            n32(&cr),
            n32(&rows),
            n32(&cols),
        );
        let vals32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        vec![
            canonical(Sparse::csr(shape, &rp, &rc, &rv)).unwrap(),
            canonical(Sparse::csc(shape, &cp, &cr, &cv)).unwrap(),
            canonical(Sparse::coo(shape, &rows, &cols, &vals)).unwrap(),
            canonical(Sparse::csr(shape, &rp32, &rc32, &rv)).unwrap(),
            canonical(Sparse::csc(shape, &cp32, &cr32, &cv)).unwrap(),
            canonical(Sparse::coo(shape, &rows32, &cols32, &vals32)).unwrap(),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(if cfg!(miri) { 4 } else { 256 }))]
        // Every format and index type: the dense per-cell sum (values exact in
        // any order), sorted rows, no zeros, spare capacity cut.
        #[test]
        fn canonical_matches_dense_sum(
            entries in proptest::collection::vec(
                (0i64..7, 0i64..5, prop_oneof![Just(0.0f64), Just(1.0), Just(-1.0), Just(2.5)]),
                0..if cfg!(miri) { 12 } else { 60 },
            ),
            empty_tail in 0usize..3,
        ) {
            let shape = (7 + empty_tail, 5 + empty_tail);
            let mut dense = vec![vec![0.0f64; shape.1]; shape.0];
            for &(r, c, v) in &entries {
                dense[r as usize][c as usize] += v;
            }
            let mut want = (vec![0i64], vec![], vec![]);
            for row in &dense {
                for (c, &v) in row.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                    want.1.push(c as i32);
                    want.2.push(v);
                }
                want.0.push(want.1.len() as i64);
            }
            for out in every_form(&entries, shape) {
                prop_assert_eq!(&out.indptr, &want.0);
                prop_assert_eq!(&out.indices, &want.1);
                prop_assert!(out.data.iter().zip(&want.2).all(|(&a, &b)| a as f64 == b));
            }
        }
    }

    #[test]
    fn canonical_csc_sums_in_stored_order() {
        // f32 sums that depend on the order; each column holds row 2 three times, summed in stored
        // order (as scipy's tocsr): column 0 -1e8 + 1e8 + 1 = 1, column 1 1e8 + 1 - 1e8 = 0 (dropped).
        let (indptr, indices) = ([0i64, 3, 6], [2i64, 2, 2, 2, 2, 2]);
        let data = [-1e8, 1e8, 1.0, 1e8, 1.0, -1e8];
        let out = canonical(Sparse::csc((3, 2), &indptr, &indices, &data)).unwrap();
        assert_eq!(
            (out.indptr, out.indices, out.data, out.n_cols),
            (vec![0, 0, 0, 1], vec![0], vec![1.0], 2)
        );
    }

    #[test]
    fn canonical_casts_before_summing() {
        // f64 past f32's range -> inf (kept, the similarities report it); 1e-50 -> 0 in f32 (dropped);
        // 0.1 + 0.2 summed in f32 after the cast
        let (rows, cols) = ([0i64, 0, 1, 1], [0i64, 1, 0, 0]);
        let data = [1e300, 1e-50, 0.1, 0.2];
        let out = canonical(Sparse::coo((2, 2), &rows, &cols, &data)).unwrap();
        assert_eq!((out.indptr, out.indices), (vec![0, 1, 2], vec![0, 0]));
        assert_eq!(out.data, [f32::INFINITY, 0.1f32 + 0.2f32]);
    }

    #[test]
    fn canonical_checks_every_copy() {
        // No caller hint: unsorted rows, duplicates and zeros are found on the copy.
        let csr = |indices: &[i32], data: &[f32]| {
            let out = canonical(Sparse::csr((1, 3), &[0i32, 2], indices, data)).unwrap();
            (out.indices, out.data)
        };
        assert_eq!(csr(&[1, 0], &[1.0, 2.0]), (vec![0, 1], vec![2.0, 1.0]));
        assert_eq!(csr(&[1, 1], &[1.0, 2.0]), (vec![1], vec![3.0]));
        assert_eq!(csr(&[0, 1], &[1.0, 0.0]), (vec![0], vec![1.0]));
        assert_eq!(csr(&[0, 2], &[1.0, 2.0]), (vec![0, 2], vec![1.0, 2.0]));
        // A result goes back in as is.
        let out = canonical(Sparse::csr((1, 3), &[0i64, 2], &[2i64, 0], &[1.0f64, 2.0])).unwrap();
        let again = canonical(&out).unwrap();
        assert_eq!(again.shape(), (1, 3));
        assert_eq!((again.indices, again.data), (vec![0, 2], vec![2.0, 1.0]));
    }

    #[test]
    fn without_zeros_keeps_rows_apart() {
        // zeros in the first, a middle and the last row; an empty row; a row of zeros only
        let m = Csr {
            indptr: vec![0, 3, 3, 5, 6, 8],
            indices: vec![0, 1, 2, 0, 2, 1, 0, 2],
            data: vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 0.0],
            n_cols: 3,
        };
        let m = m.without_zeros();
        assert_eq!(m.indptr, [0, 2, 2, 3, 3, 4]);
        assert_eq!(m.indices, [1, 2, 0, 0]);
        assert_eq!(m.data, [1.0, 2.0, 3.0, 4.0]);
        assert!(m.view().is_ok());
    }

    #[test]
    #[cfg_attr(miri, ignore)] // 65k entries: the serial and the parallel branch, release-sized
    fn is_canonical_same_answer_at_the_parallel_cut() {
        // rows of 4 sorted entries; nnz = LEAF_NNZ (serial) and LEAF_NNZ + 4 (parallel)
        for nnz in [LEAF_NNZ, LEAF_NNZ + 4] {
            let indptr: Vec<i64> = (0..=nnz as i64).step_by(4).collect();
            let indices: Vec<i32> = (0..nnz as i32).map(|i| i % 4).collect();
            let data = vec![1.0f32; nnz];
            assert!(is_canonical(&indptr, &indices, &data), "nnz {nnz}");
            // one unsorted (or repeated) row: first, middle, last
            for at in [0, nnz / 2, nnz - 4] {
                let mut bad = indices.clone();
                bad.swap(at, at + 1);
                assert!(
                    !is_canonical(&indptr, &bad, &data),
                    "nnz {nnz}, swap at {at}"
                );
                let mut dup = indices.clone();
                dup[at + 1] = dup[at];
                assert!(
                    !is_canonical(&indptr, &dup, &data),
                    "nnz {nnz}, repeat at {at}"
                );
            }
            let mut zero = data.clone();
            zero[nnz - 1] = 0.0;
            assert!(!is_canonical(&indptr, &indices, &zero), "nnz {nnz}, zero");
        }
    }

    #[test]
    fn canonical_empty() {
        let none = [0i64; 0];
        for shape in [(0, 0), (0, 3), (3, 0), (4, 4)] {
            let ptr = vec![0i64; shape.0 + 1];
            let out = canonical(Sparse::csr(shape, &ptr, &none, &[0f32; 0])).unwrap();
            assert_eq!((&out.indptr, out.shape()), (&ptr, shape));
            let ptr = vec![0i64; shape.1 + 1];
            let out = canonical(Sparse::csc(shape, &ptr, &none, &[0f32; 0])).unwrap();
            assert_eq!((out.indptr.len(), out.indices.len()), (shape.0 + 1, 0));
            let out = canonical(Sparse::coo(shape, &none, &none, &[0f32; 0])).unwrap();
            assert_eq!((out.indptr.len(), out.data.len()), (shape.0 + 1, 0));
        }
    }

    #[test]
    fn canonical_rejects_bad_inputs() {
        let d = [1.0f32, 2.0];
        let csr = |shape, p: &[i64], i: &[i64], d: &[f32]| canonical(Sparse::csr(shape, p, i, d));
        let csc = |shape, p: &[i64], i: &[i64], d: &[f32]| canonical(Sparse::csc(shape, p, i, d));
        let coo = |shape, r: &[i64], c: &[i64], d: &[f32]| canonical(Sparse::coo(shape, r, c, d));
        assert!(csr((1, 2), &[0, 2], &[0, 2], &d).is_err()); // col 2 >= 2
        assert!(csr((1, 2), &[0, 2], &[0, -1], &d).is_err());
        assert!(csr((1, 2), &[0, 2], &[0, 1], &d[..1]).is_err());
        assert!(csr((1, 2), &[0, 1], &[0, 1], &d).is_err()); // indptr[-1] != nnz
        assert!(csr((2, 2), &[0, 2], &[0, 1], &d).is_err()); // len(indptr)
        assert!(csr((1, 2), &[1, 2], &[0, 1], &d).is_err());
        assert!(csc((1, 2), &[0, 2, 1], &[0, 0], &d).is_err()); // not monotone
        assert!(csc((1, 2), &[0, 1, 2], &[0, 1], &d).is_err()); // row 1 >= 1
        assert!(coo((1, 2), &[0, 1], &[0, 0], &d).is_err());
        assert!(coo((1, 2), &[0, 0], &[0, 5], &d).is_err());
        assert!(coo((1, 2), &[0], &[0, 0], &d).is_err());
        assert!(coo((1, (1 << 31) + 1), &[], &[], &[]).is_err()); // > 2^31 columns
        assert!(coo((1, 1 << 31), &[], &[], &[]).is_ok());
        // Rows claimed by the shape alone: refused before they are allocated.
        for n_rows in [(1 << 31) + 1, 1 << 45, usize::MAX] {
            for r in [
                coo((n_rows, 3), &[], &[], &[]),
                csr((n_rows, 3), &[0], &[], &[]),
                csc((n_rows, 3), &[0; 4], &[], &[]),
            ] {
                let e = r.unwrap_err().to_string();
                assert!(e.contains("matrix: more than 2^31 rows"), "{e}");
            }
        }
    }

    #[test]
    fn csr_rows() {
        let m = canonical(Sparse::csr((2, 3), &[0i64, 2, 2], &[0i32, 2], &[1f32, 2.0])).unwrap();
        assert_eq!(m.row(0), Some((&[0, 2][..], &[1.0, 2.0][..])));
        assert_eq!(m.row(1), Some((&[][..], &[][..])));
        assert_eq!((m.row(2), m.row(usize::MAX)), (None, None));
        assert!(m.clone() == m);
    }
}
