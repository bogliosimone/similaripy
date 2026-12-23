//! The model: S in the internal layout and the id maps, built from S (one
//! canonical copy, in a `Layout`), from parts or from a saved directory,
//! always through `Core::from_arrays` (the one check); views of it.

use std::path::Path;
use std::sync::Arc;

use super::ids::{ExtIds, dense_in};
use super::{EMPTY, invalid, words};
use crate::csr::{CsrView, check_indptr};
use crate::prep::{LEAF_NNZ, Sparse, canonical_copy, par_leaves_one};
use crate::setters::setters;
use crate::store::{self, Buf};
use crate::{DEFAULT_BLOCK_SIZE, Error};
use rayon::prelude::*;

/// Saved model format (`meta.json`; spec: docs/saved-format.md). A reader
/// loads every format up to its own, refuses a newer one, and ignores keys
/// and files it doesn't know. So a writer may add a key or file without a
/// bump only if a reader that ignores it serves the same results (a label,
/// a timestamp); anything else (a new dtype, layout or file that changes
/// scores) bumps the format.
pub const FORMAT: u64 = 1;
const KIND: &str = "SparseKNN";
/// One entry of S: column and value side by side, so a row start costs one
/// cache miss, not one per array (perf gates L1: Y50M one block at 6 threads
/// −12%). Saved as a numpy record array (`pairs.npy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Entry {
    /// The neighbor's internal id.
    pub col: i32,
    /// The similarity.
    pub val: f32,
}

// SAFETY: two 4-byte numbers, no padding; every bit pattern is valid.
unsafe impl store::Pod for Entry {
    const DESCR: &'static str = "[('col', '<i4'), ('val', '<f4')]";
}

/// One flag per column of S: whether its id (`ids`, else the column index)
/// is in `cand`; unknown ids ignored.
fn candidates(cand: &[i64], ids: Option<&[i64]>, n: usize) -> Vec<bool> {
    match ids {
        Some(ids) => {
            let mut c = cand.to_vec();
            c.sort_unstable();
            ids.iter().map(|e| c.binary_search(e).is_ok()).collect()
        }
        None => {
            let mut keep = vec![false; n];
            for &c in cand {
                if let Some(k) = usize::try_from(c).ok().and_then(|c| keep.get_mut(c)) {
                    *k = true;
                }
            }
            keep
        }
    }
}

/// `f` on S as a checked view (`Sparse::with_csr_view`). Square and size
/// checked first, on the shape.
fn with_view<T>(s: Sparse, f: impl FnOnce(CsrView) -> Result<T, Error>) -> Result<T, Error> {
    let (n_rows, n_cols) = s.shape();
    if n_rows != n_cols {
        return invalid(format!(
            "S must be square (item x item), got shape ({n_rows}, {n_cols})"
        ));
    }
    if n_cols > i32::MAX as usize {
        return invalid("more than 2^31 - 1 items");
    }
    s.with_csr_view("S", f)
}

/// The immutable part of a model: S in the internal layout and the id maps,
/// validated once, shared by every view of it (no copy of S). Built only by
/// `Core::from_arrays` (the one check): the unchecked reads in `request`
/// rely on it, so the fields are visible inside `serve` only.
pub(crate) struct Core {
    pub(super) indptr: Buf<i64>,
    pub(super) pairs: Buf<Entry>,
    pub(super) n_active: usize,
    /// Internal id → S's original column.
    pub(super) new_to_old: Buf<i32>,
    /// Original column → internal id (`EMPTY`: dropped).
    pub(super) dense_in: Vec<u32>,
    /// None: ids are S's column indices.
    pub(super) ext: Option<ExtIds>,
}

/// A prepared model: a shared `Core` plus an optional default availability
/// mask (a view's: `ViewTable`), ANDed with a request's include / exclude.
/// Immutable: a view changes by a new one swapped in (in-flight requests
/// keep theirs). A clone shares S.
#[derive(Clone)]
pub struct Model {
    pub(super) core: Arc<Core>,
    /// Bitset over internal ids; None = all allowed.
    pub(super) allowed: Option<Vec<u64>>,
    /// Items `allowed` allows (n_items without a mask): counted once, when
    /// the view is made (a request orders its masks by it, D-A2-1).
    pub(super) n_allowed: usize,
}

/// Sizes only: S and the id maps can be gigabytes.
impl std::fmt::Debug for Core {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Core")
            .field("n_ids", &self.n_cols())
            .field("n_recommendable", &self.n_active)
            .field("n_kept", &self.n_items())
            .field("nnz", &self.pairs.len())
            .field("ids", &self.ext.is_some())
            .finish_non_exhaustive()
    }
}

/// The core's sizes + the mask's count.
impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("core", &*self.core)
            .field("masked", &self.allowed.is_some())
            .field("n_allowed", &self.n_allowed)
            .finish()
    }
}

impl Model {
    /// The caller's ids: S's columns, the model's catalog (items dropped at
    /// the build included: they are known, and score nothing).
    pub fn n_ids(&self) -> usize {
        self.core.n_cols()
    }

    /// The ids a request can return (an entry in their column of S, after
    /// the `candidate_ids` trim), views aside.
    pub fn n_recommendable(&self) -> usize {
        self.core.n_active
    }

    /// The external id per column of S; None: the ids are S's column
    /// indices.
    pub fn ids(&self) -> Option<&[i64]> {
        self.core.ids()
    }

    /// Items with an internal id (the catalog minus those dropped at build):
    /// the server's warm-up walks them.
    #[doc(hidden)]
    pub fn n_kept(&self) -> usize {
        self.core.n_items()
    }
}

/// The internal item order of a build: speed only, plus which of two
/// exactly tied items comes first (the lower internal id) and float noise in
/// the last bits (the history sums in internal order). A pure function of S
/// and the kept columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Layout {
    /// The library's pick for typical recommender catalogs: `Clustered`
    /// today; may change between versions, never with the machine.
    #[default]
    Auto,
    /// The most popular items (16,384 today) in popularity order, then the
    /// rest by (popularity rank of the item's most popular neighbour, own
    /// rank): items that share a popular neighbour sit side by side, so a
    /// request touches fewer accumulator cache lines.
    Clustered,
    /// Descending column count of the canonical S (how many items have the
    /// item as a neighbour), ties to the lower column.
    Popularity,
    /// S's own column order.
    Original,
}

/// Items kept in popularity order at the front of `Clustered`: the hottest
/// accumulator slots stay dense (no head: ML-32M +3..7%). Provisional: 4k to
/// 64k timed equal on the M2; the x86 day sweeps it (D115). Must stay below
/// the smallest block `auto_block_size` picks (`DEFAULT_BLOCK_SIZE`), so the
/// head never straddles two blocks.
pub(crate) const CLUSTER_HEAD: usize = 16_384;
const _: () = assert!(CLUSTER_HEAD <= DEFAULT_BLOCK_SIZE);

/// S's arrays and the columns a build keeps (None: all; `candidate_ids`).
type Src<'a> = ((&'a [i64], &'a [i32], &'a [f32]), Option<&'a [bool]>);

/// Row `r` of S made canonical (`canonical_copy`), minus the columns `keep`
/// drops (after the duplicate sums: a column's entries go together).
fn row_copy(
    (arrays, keep): Src<'_>,
    r: usize,
    cols: &mut Vec<i32>,
    vals: &mut Vec<f32>,
    tmp: &mut Vec<(i32, f32)>,
) -> usize {
    let k = canonical_copy(arrays, r, cols, vals, tmp);
    let Some(keep) = keep else { return k };
    let mut n = 0;
    for j in 0..k {
        if keep[cols[j] as usize] {
            (cols[n], vals[n]) = (cols[j], vals[j]);
            n += 1;
        }
    }
    n
}

/// Per row its `row_copy` length, per column its entry count: one
/// sequential O(nnz) pass, no copy of S.
fn row_col_counts(src: Src<'_>, n: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut lens, mut counts) = (vec![0u32; n], vec![0u32; n]);
    let (mut cols, mut vals, mut tmp) = (Vec::new(), Vec::new(), Vec::new());
    for (r, len) in lens.iter_mut().enumerate() {
        let k = row_copy(src, r, &mut cols, &mut vals, &mut tmp);
        *len = k as u32;
        for &c in &cols[..k] {
            counts[c as usize] += 1;
        }
    }
    (lens, counts)
}

/// Internal id → original id over the kept items (a row or a column once S
/// is canonical), in `order`; `head` as `CLUSTER_HEAD`.
fn serving_order(
    src: Src<'_>,
    lens: &[u32],
    counts: &[u32],
    order: Layout,
    head: usize,
) -> Vec<i32> {
    let n = lens.len();
    let kept = |c: i32| lens[c as usize] > 0 || counts[c as usize] > 0;
    let all = 0..n as i32;
    if order == Layout::Original {
        // Items with no column last (dead accumulator slots, n_active).
        let (mut cols, rest): (Vec<i32>, Vec<i32>) = all
            .filter(|&c| kept(c))
            .partition(|&c| counts[c as usize] > 0);
        cols.extend(rest);
        return cols;
    }
    let mut pop: Vec<i32> = all.collect();
    pop.sort_by_key(|&c| std::cmp::Reverse(counts[c as usize])); // stable: ties to the lower column
    pop.retain(|&c| kept(c));
    if order == Layout::Popularity || pop.len() <= head {
        return pop;
    }
    let mut rank = vec![0u32; n];
    for (r, &c) in pop.iter().enumerate() {
        rank[c as usize] = r as u32;
    }
    // Over the canonical row (as the build copies it): a zero or a cancelling
    // pair is no neighbour. Empty row: own rank.
    let mut tail: Vec<(bool, u32, u32, i32)> = pop[head..]
        .par_iter()
        .map_init(
            || (Vec::new(), Vec::new(), Vec::new()),
            |(cols, vals, tmp), &c| {
                let k = row_copy(src, c as usize, cols, vals, tmp);
                let own = rank[c as usize];
                let anchor = cols[..k].iter().map(|&j| rank[j as usize]).min();
                // Items with no column last: dead accumulator slots (n_active).
                (counts[c as usize] == 0, anchor.unwrap_or(own), own, c)
            },
        )
        .collect();
    tail.par_sort_unstable(); // `own` is unique: one order
    pop.truncate(head);
    pop.extend(tail.into_iter().map(|t| t.3));
    pop
}

/// What a model is made of (pickling, saving): S in internal ids, the
/// layout, S's original item count and the external ids, not a mask (a view
/// is a mask over these: `ViewTable`); `Model::from_parts` takes the same
/// back.
#[derive(Debug)]
pub struct Parts<'a> {
    /// S's row offsets, in internal ids.
    pub indptr: &'a [i64],
    /// S's entries.
    pub pairs: &'a [Entry],
    /// The layout: internal id -> S's original column.
    pub new_to_old: &'a [i32],
    /// S's original item count.
    pub n_cols: usize,
    /// The external ids, by original column; None = the column indices.
    pub ext: Option<&'a [i64]>,
}

/// How `SparseKnn::new` builds a model: `Build::default()` = S's column
/// indices as ids, every item a candidate, `Layout::Auto`;
/// `Build::default().ids(&item_ids)`: your own ids.
#[derive(Clone, Copy, Debug, Default)]
pub struct Build<'a> {
    /// The caller's id per column of S (unique, copied into the model);
    /// None: the ids are S's column indices.
    pub ids: Option<&'a [i64]>,
    /// Only these items can ever be recommended (ids as `ids`; unknown ones
    /// ignored); None: every item. S loses the other columns first
    /// (S · diag(candidates)): their rows stay, as history signal. For
    /// catalog rules that change, use views.
    pub candidate_ids: Option<&'a [i64]>,
    /// The internal item order (speed only).
    pub layout: Layout,
}

setters!(Build<'a> { layout: Layout } opt { ids: &'a [i64], candidate_ids: &'a [i64] });

impl Model {
    /// From S (n × n over the original ids; read, never changed), as `build`
    /// says. The order is computed after the `candidate_ids` trim, so the
    /// candidates get the first internal ids (rows of the others that still
    /// have a candidate stay: their history signal; the rest score nothing
    /// and are dropped). No default mask.
    ///
    /// Peak memory: the model's own arrays plus O(n) when S is a CSR with
    /// int32 indices and float32 values (e.g. a result `&Csr`; unsorted rows,
    /// duplicates and zeros are fine): read in place. Indices or values of
    /// another type are converted, those arrays only; a CSC or COO is first
    /// copied canonical (`preprocessing::canonical`). Freed before `new`
    /// returns.
    pub fn new<'a>(s: impl Into<Sparse<'a>>, build: &Build) -> Result<Self, Error> {
        Self::new_with_head(s.into(), build, CLUSTER_HEAD)
    }

    /// As `new`, with `head` in place of `CLUSTER_HEAD` (tests: catalogs
    /// smaller than the head would never reach the clustered tail).
    #[doc(hidden)]
    pub fn new_with_head(s: Sparse, build: &Build, head: usize) -> Result<Self, Error> {
        with_view(s, |s| Self::from_view(s, build, head))
    }

    fn from_view(s: CsrView, build: &Build, head: usize) -> Result<Self, Error> {
        let n = s.n_cols();
        if let Some(ids) = build.ids
            && ids.len() != n
        {
            return invalid(format!(
                "ids must have one id per item ({n}), got {}",
                ids.len()
            ));
        }
        let keep = build.candidate_ids.map(|c| candidates(c, build.ids, n));
        // `from_arrays` checks only the values the trim keeps
        if keep.is_some() && !s.arrays().2.iter().all(|v| v.is_finite()) {
            return invalid("S must be finite (in float32)");
        }
        let (ext, order) = (build.ids.map(<[i64]>::to_vec), build.layout);
        let src = (s.arrays(), keep.as_deref());
        let (lens, counts) = row_col_counts(src, s.n_cols());
        let order = match order {
            Layout::Auto => Layout::Clustered,
            o => o,
        };
        let order = serving_order(src, &lens, &counts, order, head);
        Self::build(src, &lens, &counts, order, ext)
    }

    /// As `new`, in a given serving order: `new_to_old` = internal id →
    /// original id for every kept item; items left out must have no entries
    /// (once S is canonical). Tests: a model in a layout of their own.
    #[doc(hidden)]
    pub fn with_order(
        s: Sparse,
        new_to_old: Vec<i32>,
        ext: Option<Vec<i64>>,
    ) -> Result<Self, Error> {
        with_view(s, |s| {
            let src = (s.arrays(), None);
            let (lens, counts) = row_col_counts(src, s.n_cols());
            Self::build(src, &lens, &counts, new_to_old, ext)
        })
    }

    /// The one copy of S: each row made canonical in a small per-thread
    /// buffer (as in `row_col_counts`), columns renumbered, sorted.
    fn build(
        src: Src<'_>,
        lens: &[u32],
        counts: &[u32],
        new_to_old: Vec<i32>,
        ext: Option<Vec<i64>>,
    ) -> Result<Self, Error> {
        let n = lens.len();
        let dense_in = dense_in(&new_to_old, n)?;
        if (0..n).any(|i| dense_in[i] == EMPTY && (lens[i] > 0 || counts[i] > 0)) {
            return invalid("new_to_old leaves out an item with entries");
        }
        let mut indptr = Vec::with_capacity(new_to_old.len() + 1);
        indptr.push(0i64);
        let mut total = 0usize;
        for &old in &new_to_old {
            total += lens[old as usize] as usize;
            indptr.push(total as i64);
        }
        let mut pairs = vec![Entry::default(); total];
        par_leaves_one(&indptr, &mut pairs, LEAF_NNZ, &|row0, ip, out| {
            let base = ip[0] as usize;
            let (mut cols, mut vals, mut tmp) = (Vec::new(), Vec::new(), Vec::new());
            for (i, w) in ip.windows(2).enumerate() {
                let old = new_to_old[row0 + i] as usize;
                let k = row_copy(src, old, &mut cols, &mut vals, &mut tmp);
                let (a, z) = (w[0] as usize - base, w[1] as usize - base);
                // Same row, same steps as in `row_col_counts`.
                assert_eq!(k, z - a, "S changed during the build");
                let row = &mut out[a..z];
                for (e, (&c, &v)) in row.iter_mut().zip(cols[..k].iter().zip(&vals)) {
                    *e = Entry {
                        col: dense_in[c as usize] as i32,
                        val: v,
                    };
                }
                // Renumbered: sorted again (columns are unique within a row).
                if !row.is_sorted_by_key(|e| e.col) {
                    row.sort_unstable_by_key(|e| e.col);
                }
            }
        });
        drop(dense_in);
        let core = Core::from_arrays(
            indptr.into(),
            pairs.into(),
            new_to_old.into(),
            n,
            ext.map(Buf::from),
        )?;
        Ok(Self::masked(Arc::new(core), None))
    }

    /// A model of `core` with the mask `allowed` (words(n_items) words).
    pub(super) fn masked(core: Arc<Core>, allowed: Option<Vec<u64>>) -> Self {
        let n_allowed = allowed
            .as_deref()
            .map_or(core.n_items(), |a| count(a, core.n_items()));
        Self {
            core,
            allowed,
            n_allowed,
        }
    }

    /// A model (no mask) from `parts` (pickling, loading), checked as a
    /// build's output.
    #[doc(hidden)] // the binding's pickles
    pub fn from_parts(
        indptr: Vec<i64>,
        pairs: Vec<Entry>,
        new_to_old: Vec<i32>,
        n_cols: usize,
        ext: Option<Vec<i64>>,
    ) -> Result<Self, Error> {
        let core = Core::from_arrays(
            indptr.into(),
            pairs.into(),
            new_to_old.into(),
            n_cols,
            ext.map(Buf::from),
        )?;
        Ok(Self::masked(Arc::new(core), None))
    }

    /// Saves the model in `dir`: one `.npy` per array (S in internal ids,
    /// `item_columns` = `new_to_old`, `item_ids` = the external id per
    /// original column) plus `meta.json`, written last. A view is an error:
    /// availability changes faster than a model version, so views are built
    /// after `load`. `dir` must be missing or empty: a saved model is never
    /// replaced (a new version goes to a new directory). `written_by` goes
    /// into `meta.json`.
    pub fn save(&self, dir: &Path, written_by: &str) -> Result<(), Error> {
        if self.allowed.is_some() {
            return invalid("a view can't be saved: save the base model, build views after load");
        }
        let p = self.parts();
        store::save_dir(dir, |d| {
            d.npy("indptr", p.indptr)?;
            d.npy("pairs", p.pairs)?;
            d.npy("item_columns", p.new_to_old)?;
            if let Some(e) = p.ext {
                d.npy("item_ids", e)?;
            }
            let meta = serde_json::json!({
                "format": FORMAT,
                "kind": KIND,
                "written_by": written_by,
                "n_items": p.new_to_old.len(),
                "n_cols": p.n_cols,
                "nnz": p.pairs.len(),
                "item_ids": p.ext.is_some(),
            });
            let text = serde_json::to_string_pretty(&meta).expect("plain JSON values") + "\n";
            d.text("meta.json", &text)
        })
    }

    /// A model saved by `save` (this format version or an older one), read
    /// into memory and checked as a build's output (O(nnz)). A corrupted
    /// file is an error, never an out-of-bounds read. Resource exhaustion (a
    /// `meta.json` asking for billions of items) is not guarded: load files
    /// you trust.
    pub fn load(dir: &Path) -> Result<Self, Error> {
        Self::load_from(dir, false)
    }

    /// As `load`, with the arrays mapped (`mmap`): they stay in the page
    /// cache, shared by every process that maps them, and the check pages S
    /// in.
    ///
    /// # Safety
    /// The saved files must not change while the model (or any view of it)
    /// is alive: a mapped file changed after the load is undefined
    /// behaviour (the check ran on the old bytes). Save a new version to a
    /// new directory instead (`save` never replaces one).
    pub unsafe fn load_mapped(dir: &Path) -> Result<Self, Error> {
        Self::load_from(dir, true)
    }

    fn load_from(dir: &Path, mmap: bool) -> Result<Self, Error> {
        // The caller's only argument is the path: what is invalid is the model.
        Self::read_dir(dir, mmap).map_err(|e| match e {
            Error::InvalidInput(m) => Error::InvalidModel(m),
            e => e,
        })
    }

    fn read_dir(dir: &Path, mmap: bool) -> Result<Self, Error> {
        let path = dir.join("meta.json");
        let text = std::fs::read(&path).map_err(store::io(&path))?; // not UTF-8: serde_json's error
        let bad = |m: String| Error::InvalidInput(format!("{}: {m}", path.display()));
        let meta: serde_json::Value =
            serde_json::from_slice(&text).map_err(|e| bad(e.to_string()))?;
        let field = |k: &str| meta.get(k).ok_or_else(|| bad(format!("no {k:?}")));
        let uint = |k: &str| {
            field(k)?
                .as_u64()
                .ok_or_else(|| bad(format!("{k:?} must be an integer >= 0")))
        };
        let flag = |k: &str| {
            field(k)?
                .as_bool()
                .ok_or_else(|| bad(format!("{k:?} must be true or false")))
        };
        if meta.get("kind").is_none_or(|k| k != KIND) {
            return Err(bad(format!("not a saved {KIND} model")));
        }
        let format = uint("format")?;
        if format > FORMAT {
            return Err(bad(format!(
                "saved by a newer similaripy (model format {format}); this version reads formats up to {FORMAT}: upgrade similaripy"
            )));
        }
        if format == 0 {
            return Err(bad(format!("not a saved {KIND} model")));
        }
        let n_cols =
            usize::try_from(uint("n_cols")?).map_err(|_| bad("n_cols too large".into()))?;
        let ext = flag("item_ids")?
            .then(|| store::read::<i64>(dir, "item_ids", mmap))
            .transpose()?;
        let core = Core::from_arrays(
            store::read(dir, "indptr", mmap)?,
            store::read(dir, "pairs", mmap)?,
            store::read(dir, "item_columns", mmap)?,
            n_cols,
            ext,
        )?;
        if (core.n_items() as u64, core.pairs.len() as u64) != (uint("n_items")?, uint("nnz")?) {
            return Err(bad("n_items / nnz don't match the arrays".into()));
        }
        Ok(Self::masked(Arc::new(core), None))
    }

    /// The same model (S shared, no copy) whose default mask allows the
    /// `include_ids` (None: all) minus the `exclude_ids` (None: none). A view
    /// of a view narrows: its mask is the parent's AND the new rules (to
    /// widen, start from the base model). Unknown ids are ignored. Hidden:
    /// two same-typed options swap silently (a view's rules go through
    /// `ViewTable`, a request's through its `include_ids` / `exclude_ids`);
    /// the batch's shared rules and the tests.
    #[doc(hidden)]
    pub fn view(&self, include_ids: Option<&[i64]>, exclude_ids: Option<&[i64]>) -> Self {
        let allowed = if include_ids.is_none() && exclude_ids.is_none() {
            self.allowed.clone()
        } else {
            let mut bits = match include_ids {
                Some(ids) => self.core.bits_of(ids).0,
                None => vec![u64::MAX; words(self.core.n_items())],
            };
            for (b, x) in bits
                .iter_mut()
                .zip(self.core.bits_of(exclude_ids.unwrap_or(&[])).0)
            {
                *b &= !x;
            }
            if let Some(parent) = &self.allowed {
                for (b, p) in bits.iter_mut().zip(parent) {
                    *b &= p;
                }
            }
            Some(bits)
        };
        Self::masked(Arc::clone(&self.core), allowed)
    }

    /// Items the view's mask allows (n_items without a mask).
    #[doc(hidden)] // tests
    pub fn n_allowed(&self) -> usize {
        self.n_allowed
    }

    /// Whether `other` is a view of the same model (S shared, no copy).
    pub(super) fn same_core(&self, other: &Model) -> bool {
        Arc::ptr_eq(&self.core, &other.core)
    }

    #[doc(hidden)] // the binding's pickles
    pub fn parts(&self) -> Parts<'_> {
        Parts {
            indptr: &self.core.indptr,
            pairs: &self.core.pairs,
            new_to_old: &self.core.new_to_old,
            n_cols: self.core.n_cols(),
            ext: self.ids(),
        }
    }
}

/// Set bits of a mask over `n` items. The last word's bits past `n` can be
/// set (an exclude-only view starts from all ones): not items, not counted.
pub(super) fn count(bits: &[u64], n: usize) -> usize {
    let full: usize = bits[..n / 64].iter().map(|w| w.count_ones() as usize).sum();
    let tail = bits
        .get(n / 64)
        .map_or(0, |w| (w & ((1 << (n % 64)) - 1)).count_ones());
    full + tail as usize
}

impl Core {
    /// The internal layout, checked once whatever made it (a build, a pickle,
    /// a saved model): every invariant the unchecked reads rely on, plus
    /// finite values. O(nnz).
    fn from_arrays(
        indptr: Buf<i64>,
        pairs: Buf<Entry>,
        new_to_old: Buf<i32>,
        n_cols: usize,
        ext: Option<Buf<i64>>,
    ) -> Result<Self, Error> {
        // Before `dense_in` allocates n_cols slots (n_cols may come from a file).
        if ext.as_ref().is_some_and(|e| e.len() != n_cols) {
            return invalid(format!("item_ids must have one id per item ({n_cols})"));
        }
        let dense_in = dense_in(&new_to_old, n_cols)?;
        let n = new_to_old.len();
        let (ip, p): (&[i64], &[Entry]) = (&indptr, &pairs);
        check_indptr("S", ip, p.len())?;
        if ip.len() - 1 != n {
            return invalid("S must have one row per item");
        }
        if p.iter().any(|e| e.col < 0 || e.col as usize >= n) {
            return invalid("S: column index out of range");
        }
        if ip.windows(2).any(|w| {
            !p[w[0] as usize..w[1] as usize]
                .windows(2)
                .all(|e| e[0].col < e[1].col)
        }) {
            return invalid("S rows must be sorted, without duplicate columns");
        }
        if !p.iter().all(|e| e.val.is_finite()) {
            return invalid("S must be finite (in float32)");
        }
        let n_active = p.iter().map(|e| e.col).max().map_or(0, |c| c as usize + 1);
        let ext = ext.map(|e| ExtIds::new(e, &new_to_old)).transpose()?;
        Ok(Self {
            indptr,
            pairs,
            n_active,
            new_to_old,
            dense_in,
            ext,
        })
    }

    /// Items with an internal id (S's items minus those dropped at build).
    pub fn n_items(&self) -> usize {
        self.new_to_old.len()
    }

    /// S's original item count (the caller's items).
    pub fn n_cols(&self) -> usize {
        self.dense_in.len()
    }

    /// The external id per original item; None: the ids are S's column
    /// indices.
    pub fn ids(&self) -> Option<&[i64]> {
        self.ext.as_ref().map(|e| &e.by_col[..])
    }

    /// Columns with entries: the accumulator length.
    pub fn n_active(&self) -> usize {
        self.n_active
    }

    /// Row `r` of S: its entries' span in `pairs`.
    ///
    /// # Safety
    /// `r < n_items`.
    #[inline(always)]
    pub(super) unsafe fn row_span_unchecked(&self, r: usize) -> (usize, usize) {
        // SAFETY: indptr has n_items + 1 entries (`from_arrays`).
        unsafe {
            (
                *self.indptr.get_unchecked(r) as usize,
                *self.indptr.get_unchecked(r + 1) as usize,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::candidates;

    #[test]
    fn candidate_ids_by_id_or_column_unknown_ignored() {
        // By the caller's ids: duplicates, unknown ids and order don't matter
        let ids = [30, -5, 10, i64::MIN];
        let flags = candidates(&[10, 99, i64::MIN, 10, 0], Some(&ids), 4);
        assert_eq!(flags, [false, false, true, true]);
        // By column index: negative and past-the-end ids ignored
        let flags = candidates(&[2, -1, 4, i64::MAX, 0, 2], None, 4);
        assert_eq!(flags, [true, false, true, false]);
        assert_eq!(candidates(&[], None, 2), [false, false]);
    }

    #[test]
    fn non_finite_s_rejected_outside_the_candidates_too() {
        use super::{Build, Model, Sparse};
        let s = Sparse::coo((2, 2), &[0, 1], &[1, 0], &[f32::NAN, 1.0]);
        for candidate_ids in [None, Some(&[0i64][..]), Some(&[1])] {
            let build = Build {
                candidate_ids,
                ..Build::default()
            };
            let e = Model::new(s, &build).unwrap_err().to_string();
            assert!(e.contains("S must be finite"), "{e}");
        }
    }

    #[test]
    fn ids_one_per_item() {
        use super::{Build, Model, Sparse};
        let s = Sparse::csr((2, 2), &[0i64, 0, 0], &[] as &[i32], &[] as &[f32]);
        let e = Model::new(
            s,
            &Build {
                ids: Some(&[7]),
                ..Build::default()
            },
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "invalid input: ids must have one id per item (2), got 1"
        );
        assert!(
            Model::new(
                s,
                &Build {
                    ids: Some(&[7, 8]),
                    ..Build::default()
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn any_sparse_s_same_model_as_the_csr_read_in_place() {
        use super::{Build, Model, Sparse};
        // 3 x 3: row 0 unsorted with a duplicate (2 + 0.5) and a zero, row 2 empty;
        // values exact in float32, so the borrowed and the copied sums agree.
        let (indptr, cols, vals) = (
            [0i64, 4, 6, 6],
            [2i32, 0, 2, 1, 1, 0],
            [2.0f32, 1.0, 0.5, 0.0, 3.0, 4.0],
        );
        let rows = [0i64, 0, 0, 0, 1, 1];
        let vals64: Vec<f64> = vals.iter().map(|&v| v.into()).collect();
        let b = Build::default();
        let inplace = Model::new(Sparse::csr((3, 3), &indptr, &cols, &vals), &b).unwrap();
        let p = inplace.parts();
        for s in [
            Sparse::csr((3, 3), &indptr, &cols, &vals64),
            Sparse::csr((3, 3), &indptr, &cols.map(i64::from), &vals),
            Sparse::coo((3, 3), &rows, &cols, &vals),
            Sparse::csr((3, 3), &indptr.map(|x| x as i32), &cols, &vals),
        ] {
            let copied = Model::new(s, &b).unwrap();
            let q = copied.parts();
            assert_eq!(
                (p.indptr, p.pairs, p.new_to_old, p.n_cols),
                (q.indptr, q.pairs, q.new_to_old, q.n_cols)
            );
        }
        let not_square = Sparse::csr((3, 2), &indptr, &[0i32, 0, 0, 0, 1, 1], &vals);
        let e = Model::new(not_square, &b).unwrap_err();
        assert_eq!(
            e.to_string(),
            "invalid input: S must be square (item x item), got shape (3, 2)"
        );
        // int64 columns that would wrap into range as int32.
        let wraps = cols.map(|c| i64::from(c) + (1 << 32));
        let e = Model::new(Sparse::csr((3, 3), &indptr, &wraps, &vals), &b).unwrap_err();
        assert_eq!(e.to_string(), "invalid input: S: column index out of range");
        let short = Sparse::csr((2, 2), &indptr, &cols, &vals);
        let e = Model::new(short, &b).unwrap_err();
        assert_eq!(e.to_string(), "invalid input: S: len(indptr) != n_rows + 1");
    }
}
