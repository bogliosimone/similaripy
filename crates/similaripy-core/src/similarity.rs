//! Top-K similarities from any two sparse inputs: every Python similarity is
//! an `Options` preset, plus `similarity` for the one call.
//!
//! ```
//! use similaripy_core::preprocessing::{Sparse, canonical};
//! use similaripy_core::similarity::{Options, Shrink, similarity};
//! // 3 users x 3 items: the items' cosine, each item's 2 best neighbors.
//! let (users, items) = ([0i32, 0, 1, 1, 2], [0i32, 1, 0, 1, 2]);
//! let urm = canonical(Sparse::coo((3, 3), &users, &items, &[1f32; 5]))?;
//! let s = similarity(urm.t(), &urm, &Options::cosine().k(2))?;
//! assert_eq!(s.shape(), (3, 3));
//! assert_eq!(s.row(2), Some((&[2][..], &[1.0][..]))); // item 2: only itself
//!
//! // Other options go on top of a preset, by their Python names.
//! let options = Options::cosine().k(2).shrink(Shrink::Stabilized(10.0));
//! assert!(similarity(urm.t(), &urm, &options)?.data()[0] < s.data()[0]);
//! # Ok::<(), similaripy_core::Error>(())
//! ```
//!
//! From a log of interactions to recommendations:
//! [the crate's front page](crate).

// The driver only fixes the step order; each step is a file in `similarity/`:
//
// checks (shapes, options, ids, selectors) -> canonical copies
// (`preprocessing::canonical`, inside) -> finite values -> binary
// -> popularity (raw values) -> input step (l1, exponent) -> score rules
// -> norms -> popularity-only as cosine -> product form + prescale
// -> list selectors dropped from m2 -> popularity layout -> block size
// -> the kernel -> CSR indptr from the counts.
//
// Sums (norms, popularity) accumulate in f64 in data order, cast once to f32.
// Results: same version + machine = same bits, whatever the threads.

mod checks;
mod layout;
mod norms;
mod scale;
mod select;

use std::time::Instant;

use crate::Error;
use crate::block::{BlockSize, auto_block_size};
use crate::csr::{CsrPattern, CsrView};
use crate::kernel::{Inputs, compute};
use crate::prep::{Csr, Sparse, canonical_named};
use crate::setters::setters;

use crate::kernel::Params;

/// Popularity of one side: none (ones), 'sum' (sums of |x|,
/// row sums for matrix1, column sums for matrix2), or one weight per row / column
/// (finite, >= 0; > 0 where the row / column has entries). Raised to popularity_row_exponent / popularity_neighbor_exponent.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Popularity<'a> {
    /// 1 for every row / column.
    None,
    /// The sum of |x| over the row (matrix1) or the column (matrix2), from the values
    /// passed in (after `binary`, before the input step).
    Sum,
    /// One weight per row (matrix1) or column (matrix2).
    Weights(&'a [f32]),
}

/// The norm of one side's input step (`Options::input_row_norm`,
/// `Options::input_neighbor_norm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InputNorm {
    /// The values as they are (the default).
    #[default]
    None,
    /// Each row scaled to sum 1 in |x|: transition probabilities.
    L1,
}

/// Columns to exclude (`exclude_neighbors`) or keep (`include_neighbors`): one id list
/// for every row (in [0, n_cols)), or a matrix (one row of columns per matrix1
/// row; copied canonical, values ignored: an entry is selected iff stored).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Selector<'a> {
    /// The same column ids for every row.
    Ids(&'a [i64]),
    /// The stored columns of each row (shape n_rows x n_cols; without
    /// entries any shape: an exclude of nothing, an include error); a result:
    /// `Selector::Matrix(Sparse::from(&csr))`.
    Matrix(Sparse<'a>),
}

/// The order the kernel numbers matrix2's columns in: speed only. The scores are the
/// same; of exactly tied ones, the first in this order is kept at the k-th place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColumnOrder {
    /// The library's choice: `Popularity` today; may change between versions.
    #[default]
    Auto,
    /// Descending entry count: popular columns share the cache-hot blocks.
    /// Ties go to the more popular column, then the lower id.
    Popularity,
    /// matrix2's own order, no renumbering (usually slower on large inputs; can
    /// help when popularity is flat or the ids already group similar
    /// columns). Ties go to the lower id.
    Original,
}

/// What the driver is doing, for a progress display.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Phase {
    /// Checks and the steps before the kernel.
    Prep,
    /// Scoring `rows` target rows (`Progress::row` runs once per row).
    Compute {
        /// The number of target rows.
        rows: usize,
    },
}

/// A progress display for [`similarity_with_progress`]: both methods default
/// to doing nothing (`()` is the no-op display). `row` runs on the worker
/// threads after each finished row.
pub trait Progress: Sync {
    /// One target row done.
    fn row(&self) {}
    /// The driver entered `phase`.
    fn phase(&self, _phase: Phase) {}
}

impl Progress for () {}

/// The shrink (`s_plus`'s `shrink_type` + `shrink`), value finite and >= 0.
/// A shrink that can do nothing is ignored (a hyperparameter search samples
/// it independently of the weights): `Additive` without `cosine_weight`,
/// `Stabilized` without any denominator weight.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Shrink {
    /// No shrink (the default).
    #[default]
    None,
    /// Added to the denominator.
    Stabilized(f32),
    /// The score times `xy / (xy + shrink)`, xy = the dot product (not on
    /// signed input).
    Bayesian(f32),
    /// Added to both cosine sums of squares before the power.
    Additive(f32),
}

/// What [`similarity`] computes: a preset (`Options::cosine()`, ...: no
/// default similarity, as in Python), then what differs, chained or by
/// struct update. Every preset starts at k = 100, every row, no shrink.
/// A new version may add fields: start from a preset, never list them all.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// Neighbors per row: the top-k scores kept in each output row. Reserves
    /// rows x min(k, columns) x 8 bytes up front (an error when refused);
    /// the part no result reaches is never touched.
    pub k: usize,
    /// Strength (>= 0) of the Tversky term in the denominator.
    pub tversky_weight: f32,
    /// Strength (>= 0) of the cosine term in the denominator.
    pub cosine_weight: f32,
    /// Strength (>= 0) of the popularity term in the denominator.
    pub popularity_weight: f32,
    /// Tversky weight (>= 0) of the row side (a row of matrix1).
    pub tversky_alpha: f32,
    /// Tversky weight (>= 0) of the neighbor side (a column of matrix2).
    pub tversky_beta: f32,
    /// Exponent (>= 0) of the row's sum of squares in the cosine term (a matrix1 row).
    pub cosine_row_exponent: f32,
    /// Exponent (>= 0) of the neighbor's sum of squares in the cosine term (a matrix2 column).
    pub cosine_neighbor_exponent: f32,
    /// Exponent (>= 0) of the row's popularity.
    pub popularity_row_exponent: f32,
    /// Exponent (>= 0) of the neighbor's popularity (rp3beta's `beta`).
    pub popularity_neighbor_exponent: f32,
    /// The shrink.
    pub shrink: Shrink,
    /// Minimum score kept (>= 0).
    pub threshold: f32,
    /// Where the rows' popularity comes from.
    pub popularity_row: Popularity<'a>,
    /// Where the neighbors' popularity comes from.
    pub popularity_neighbor: Popularity<'a>,
    /// Every stored value becomes 1 (after the finite check, before the input step).
    pub binary: bool,
    /// The norm of matrix1's rows. Popularity sums are taken before it, from the
    /// values after `binary`.
    pub input_row_norm: InputNorm,
    /// The same on matrix2's rows (the random walk's step back).
    pub input_neighbor_norm: InputNorm,
    /// Every value of matrix1 becomes `sign(x) |x|^e` (> 0; 1 = unchanged), after
    /// `input_row_norm`: p3alpha's `alpha`, with the norm `L1`.
    pub input_row_exponent: f32,
    /// The same on matrix2, after `input_neighbor_norm`.
    pub input_neighbor_exponent: f32,
    /// matrix1 rows to compute (any order, duplicates ignored); None = all.
    pub rows: Option<&'a [i64]>,
    /// Columns never kept (e.g. the items a user has seen).
    pub exclude_neighbors: Option<Selector<'a>>,
    /// The only columns kept.
    pub include_neighbors: Option<Selector<'a>>,
    /// The kernel's accumulator block.
    pub block_size: BlockSize,
    /// Order of matrix2's columns in the kernel: speed only, scores are the same
    /// (exact ties: see `ColumnOrder`).
    pub column_order: ColumnOrder,
}

impl Options<'_> {
    /// The kernel's weights and the additive shrink, the shrink that can do
    /// nothing dropped (`Shrink`).
    fn kernel_params(&self) -> (Params, f32) {
        let cosine = self.cosine_weight != 0.0;
        let denominator = cosine || self.tversky_weight != 0.0 || self.popularity_weight != 0.0;
        let (mut stabilized, mut bayesian, mut additive) = (0.0, 0.0, 0.0);
        match self.shrink {
            Shrink::Stabilized(s) if denominator => stabilized = s,
            Shrink::Bayesian(s) => bayesian = s,
            Shrink::Additive(s) if cosine => additive = s,
            _ => {}
        }
        let p = Params {
            tversky_weight: self.tversky_weight,
            cosine_weight: self.cosine_weight,
            popularity_weight: self.popularity_weight,
            tversky_alpha: self.tversky_alpha,
            tversky_beta: self.tversky_beta,
            stabilized_shrink: stabilized,
            bayesian_shrink: bayesian,
            threshold: self.threshold,
        };
        (p, additive)
    }
}

/// The classic similarities as `Options` presets: the same weights as the
/// Python functions of the same name (which take theirs from here; `s_plus`
/// keeps its own equal defaults, tested). The other options go on top:
///
/// ```
/// use similaripy_core::similarity::{Options, Shrink};
/// let o = Options::rp3beta(0.8, 0.6).k(50).threshold(0.01).shrink(Shrink::Stabilized(10.0));
/// assert_eq!((o.k, o.popularity_weight, o.popularity_neighbor_exponent), (50, 1.0, 0.6));
/// // The same by struct update, for a value you hold as an `Option`
/// let rows: Option<&[i64]> = None;
/// let o = Options { rows, ..o };
/// assert!(o.rows.is_none());
/// ```
impl Options<'_> {
    /// The plain dot product `x · y`.
    pub fn dot_product() -> Self {
        Self {
            k: 100,
            tversky_weight: 0.0,
            cosine_weight: 0.0,
            popularity_weight: 0.0,
            tversky_alpha: 1.0,
            tversky_beta: 1.0,
            cosine_row_exponent: 0.5,
            cosine_neighbor_exponent: 0.5,
            popularity_row_exponent: 0.0,
            popularity_neighbor_exponent: 0.0,
            shrink: Shrink::None,
            threshold: 0.0,
            popularity_row: Popularity::None,
            popularity_neighbor: Popularity::None,
            binary: false,
            input_row_norm: InputNorm::None,
            input_neighbor_norm: InputNorm::None,
            input_row_exponent: 1.0,
            input_neighbor_exponent: 1.0,
            rows: None,
            exclude_neighbors: None,
            include_neighbors: None,
            block_size: BlockSize::Auto,
            column_order: ColumnOrder::Auto,
        }
    }

    /// `x · y / (|x| |y|)`.
    pub fn cosine() -> Self {
        Self::asymmetric_cosine(0.5)
    }

    /// `x · y / (|x|^(2 alpha) |y|^(2 (1 - alpha)))`, alpha in [0, 1]: 1
    /// normalizes by the row only, 0.5 is `cosine`.
    pub fn asymmetric_cosine(alpha: f32) -> Self {
        Self {
            cosine_weight: 1.0,
            cosine_row_exponent: alpha,
            cosine_neighbor_exponent: 1.0 - alpha,
            ..Self::dot_product()
        }
    }

    /// `x · y / (x · y + alpha |x \ y| + beta |y \ x|)`, alpha and beta >= 0:
    /// the row side and the neighbor side.
    ///
    /// These are sets on 0/1 values, which `.binary(true)` makes of any input.
    /// On other values `|x \ y|` is `Σ x² - x · y`, so the values count: a
    /// user's 10 plays of one item and 1 of another give their `jaccard`
    /// `10 / (100 + 1 - 10)`, not 1.
    pub fn tversky(alpha: f32, beta: f32) -> Self {
        Self {
            tversky_weight: 1.0,
            tversky_alpha: alpha,
            tversky_beta: beta,
            ..Self::dot_product()
        }
    }

    /// `|x ∩ y| / |x ∪ y|` on 0/1 values or with `.binary(true)`; otherwise
    /// `x · y / (Σ x² + Σ y² - x · y)`: [`tversky(1, 1)`](Self::tversky).
    pub fn jaccard() -> Self {
        Self::tversky(1.0, 1.0)
    }

    /// `2 |x ∩ y| / (|x| + |y|)` on 0/1 values or with `.binary(true)`; otherwise
    /// `2 x · y / (Σ x² + Σ y²)`: [`tversky(0.5, 0.5)`](Self::tversky).
    pub fn dice() -> Self {
        Self::tversky(0.5, 0.5)
    }

    /// P3alpha: a random walk with both steps l1-normalized and each
    /// probability raised to `alpha` (> 0).
    pub fn p3alpha(alpha: f32) -> Self {
        Self {
            input_row_norm: InputNorm::L1,
            input_neighbor_norm: InputNorm::L1,
            input_row_exponent: alpha,
            input_neighbor_exponent: alpha,
            ..Self::dot_product()
        }
    }

    /// RP3beta: `p3alpha(alpha)` divided by the neighbor's popularity (its
    /// column sum) raised to `beta` (>= 0).
    pub fn rp3beta(alpha: f32, beta: f32) -> Self {
        Self {
            popularity_weight: 1.0,
            popularity_row: Popularity::Sum,
            popularity_neighbor: Popularity::Sum,
            popularity_row_exponent: 0.0,
            popularity_neighbor_exponent: beta,
            ..Self::p3alpha(alpha)
        }
    }

    /// S-Plus as Python's `s_plus` starts: half Tversky (1, 1), half
    /// cosine. Once `popularity_weight` is set, both popularities are sums,
    /// raised to 1 (row) and 0.3 (neighbor).
    pub fn s_plus() -> Self {
        Self {
            tversky_weight: 0.5,
            cosine_weight: 0.5,
            popularity_row: Popularity::Sum,
            popularity_neighbor: Popularity::Sum,
            popularity_row_exponent: 1.0,
            popularity_neighbor_exponent: 0.3,
            ..Self::dot_product()
        }
    }
}

setters!(Options<'a> {
    k: usize,
    tversky_weight: f32,
    cosine_weight: f32,
    popularity_weight: f32,
    tversky_alpha: f32,
    tversky_beta: f32,
    cosine_row_exponent: f32,
    cosine_neighbor_exponent: f32,
    popularity_row_exponent: f32,
    popularity_neighbor_exponent: f32,
    shrink: Shrink,
    threshold: f32,
    popularity_row: Popularity<'a>,
    popularity_neighbor: Popularity<'a>,
    binary: bool,
    input_row_norm: InputNorm,
    input_neighbor_norm: InputNorm,
    input_row_exponent: f32,
    input_neighbor_exponent: f32,
    block_size: BlockSize,
    column_order: ColumnOrder,
} opt {
    rows: &'a [i64],
    exclude_neighbors: Selector<'a>,
    include_neighbors: Selector<'a>,
});

/// Top-`k` scores of `matrix1 · matrix2` rows (matrix1's columns index
/// matrix2's rows; the output has matrix2's columns), normalized as `options`
/// says, on the current rayon pool. Both inputs are copied into canonical form first
/// (`preprocessing::canonical`): any order, duplicates and zeros are fine.
/// Returns a matrix1 rows x matrix2 columns canonical CSR: at most k entries per row,
/// rows not in `Options::rows` empty.
///
/// # Errors
///
/// Shapes that don't match, an input
/// [`canonical`](crate::preprocessing::canonical) rejects, invalid options,
/// values not finite, the score rules on signed / weighted input, values out of
/// float32 range for a pre-scaled score.
///
/// # Examples
///
/// ```
/// use similaripy_core::preprocessing::{Sparse, canonical};
/// use similaripy_core::similarity::{Options, similarity};
/// // 2 users x 3 items: both users have item 0.
/// let urm = canonical(Sparse::coo((2, 3), &[0, 0, 1, 1], &[0, 1, 0, 2], &[1.0; 4]))?;
/// let s = similarity(urm.t(), &urm, &Options::jaccard().k(2))?; // item x item
/// assert_eq!(s.row(1), Some((&[0, 1][..], &[0.5, 1.0][..])));
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn similarity<'a, 'b>(
    matrix1: impl Into<Sparse<'a>>,
    matrix2: impl Into<Sparse<'b>>,
    options: &Options,
) -> Result<Csr, Error> {
    similarity_sparse(matrix1.into(), matrix2.into(), options)
}

fn similarity_sparse(m1: Sparse, m2: Sparse, o: &Options) -> Result<Csr, Error> {
    similarity_timed(m1, m2, o, None).map(|r| r.0)
}

/// [`similarity`] reporting to `progress`: each phase, then each finished row.
///
/// # Errors
///
/// [`similarity`]'s.
///
/// # Examples
///
/// ```
/// use std::sync::atomic::{AtomicUsize, Ordering};
/// use similaripy_core::preprocessing::Sparse;
/// use similaripy_core::similarity::{Options, Progress, similarity_with_progress};
/// #[derive(Default)]
/// struct Done(AtomicUsize);
/// impl Progress for Done {
///     fn row(&self) {
///         self.0.fetch_add(1, Ordering::Relaxed); // from the worker threads
///     }
/// }
/// let done = Done::default();
/// let urm = Sparse::coo((2, 3), &[0, 0, 1, 1], &[0, 1, 0, 2], &[1.0; 4]);
/// similarity_with_progress(urm.t(), urm, &Options::cosine().k(2), &done)?;
/// assert_eq!(done.0.into_inner(), 3); // one per item
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn similarity_with_progress<'a, 'b>(
    matrix1: impl Into<Sparse<'a>>,
    matrix2: impl Into<Sparse<'b>>,
    options: &Options,
    progress: &dyn Progress,
) -> Result<Csr, Error> {
    similarity_timed(matrix1.into(), matrix2.into(), options, Some(progress)).map(|r| r.0)
}

/// Either of the two, with the kernel's wall time in seconds: the binding's
/// call (the benchmarks' kernel phase). `dyn`, not generic: the kernel is
/// compiled here, as optimized as this crate is, not in the caller's.
#[doc(hidden)]
pub fn similarity_timed(
    m1: Sparse,
    m2: Sparse,
    o: &Options,
    progress: Option<&dyn Progress>,
) -> Result<(Csr, f64), Error> {
    // Separate instantiations: without a display the kernel has no per-row branch.
    match progress {
        Some(p) => run(m1, m2, o, &|| p.row(), |phase| p.phase(phase)),
        None => run(m1, m2, o, &|| {}, |_| {}),
    }
}

/// The driver. Without a display it gets zero-sized no-op closures: the kernel's
/// instantiation without a display captures nothing (a `&()` would shift its
/// registers and block layout; checked in the release disassembly).
fn run<F: Fn() + Sync>(
    m1: Sparse,
    m2: Sparse,
    o: &Options,
    on_row: &F,
    on_phase: impl Fn(Phase),
) -> Result<(Csr, f64), Error> {
    on_phase(Phase::Prep);
    let ((n_rows, inner), (inner2, n_cols)) = (m1.shape(), m2.shape());
    if inner != inner2 {
        return Err(Error::InvalidInput(format!(
            "Incompatible matrix shapes: matrix1.shape[1]={inner} must equal \
             matrix2.shape[0]={inner2}"
        )));
    }
    // Everything that doesn't need the values: before the copies (fail fast).
    checks::options(o, n_rows, n_cols)?;
    select::ids_in_range("rows", o.rows.unwrap_or(&[]), n_rows)?;
    let (filter, target) = (
        select::Sel::new("exclude_neighbors", o.exclude_neighbors, n_rows, n_cols)?,
        select::Sel::new("include_neighbors", o.include_neighbors, n_rows, n_cols)?,
    );
    let (mut m1, mut m2) = (
        canonical_named("matrix1", m1)?,
        canonical_named("matrix2", m2)?,
    );
    // After the copy: n_rows is then checked against m1's arrays.
    let targets = select::targets(o.rows, n_rows);
    checks::finite("matrix1", &m1.data)?;
    checks::finite("matrix2", &m2.data)?;
    if o.binary {
        m1.data.fill(1.0);
        m2.data.fill(1.0);
    }
    let (mut params, additive_shrink) = o.kernel_params();
    let o_norms = norms::Terms {
        cosine_row_exponent: o.cosine_row_exponent,
        cosine_neighbor_exponent: o.cosine_neighbor_exponent,
        popularity_row_exponent: o.popularity_row_exponent,
        popularity_neighbor_exponent: o.popularity_neighbor_exponent,
        additive_shrink,
        popularity_row: o.popularity_row,
        popularity_neighbor: o.popularity_neighbor,
    };
    // Popularity counts interactions: the raw values, before the input step
    // (rp3beta's degree); cosine and tversky see the transformed vectors.
    let popularity = norms::popularity_terms(&m1, &m2, n_cols, &params, &o_norms);
    norms::input(&mut m1, o.input_row_norm, o.input_row_exponent);
    norms::input(&mut m2, o.input_neighbor_norm, o.input_neighbor_exponent);
    // after an l1 step the values are probabilities, no longer ones (1^a = 1)
    let binary =
        o.binary && o.input_row_norm == InputNorm::None && o.input_neighbor_norm == InputNorm::None;
    checks::rules(
        &m1,
        &m2,
        n_cols,
        &params,
        binary,
        o.popularity_row,
        o.popularity_neighbor,
    )?;
    let mut nm = norms::norms(&m1, &m2, n_cols, &params, &o_norms, popularity);
    norms::popularity_as_cosine(&mut params, &mut nm);
    if scale::product_form(&params) {
        scale::prescale(&mut m1, &mut m2, params.cosine_weight, &nm)?;
        params.cosine_weight = 0.0; // plain dot of the scaled inputs: DOT mode
        nm = norms::Owned::default();
    }
    if let Some(keep) = select::keep(&filter, &target, n_cols) {
        select::drop_columns(&mut m2, &keep);
    }
    let (filter, target) = (filter.into_pattern(), target.into_pattern());
    let mut patterns = [filter, target];
    let col_map = layout::layout(&mut m2, &mut nm, &mut patterns, n_cols, o.column_order);
    let [filter, target] = patterns;

    let block = match o.block_size {
        // hot bytes per column: the f32 accumulator + each y-norm array the drain reads
        BlockSize::Auto => auto_block_size(
            n_cols,
            rayon::current_num_threads(),
            4 * (1 + nm.y_arrays()),
        ),
        b => b.resolve(n_cols, rayon::current_num_threads()),
    };
    let inp = Inputs {
        m1: CsrView::named("m1", &m1.indptr, &m1.indices, &m1.data, m2.indptr.len() - 1)?,
        m2: CsrView::named("m2", &m2.indptr, &m2.indices, &m2.data, n_cols)?,
        targets: &targets,
        norms: nm.view(),
        params,
        exclude_neighbors: pattern("exclude_neighbors", &filter, n_cols)?,
        include_neighbors: pattern("include_neighbors", &target, n_cols)?,
        col_map: col_map.as_deref(),
    };
    on_phase(Phase::Compute {
        rows: targets.len(),
    });
    let start = Instant::now();
    let out = compute(&inp, o.k, block, on_row)?;
    let kernel_seconds = start.elapsed().as_secs_f64();

    // Targets are sorted and unique: the rows come out in row order.
    let mut indptr = vec![0i64; n_rows + 1];
    for (&t, &c) in targets.iter().zip(&out.counts) {
        indptr[t as usize + 1] = i64::from(c);
    }
    for i in 0..n_rows {
        indptr[i + 1] += indptr[i];
    }
    let csr = Csr {
        indptr,
        indices: out.cols,
        data: out.values,
        n_cols,
    };
    Ok((csr, kernel_seconds))
}

fn pattern<'a>(
    name: &'static str,
    p: &'a Option<select::Pattern>,
    n_cols: usize,
) -> Result<Option<CsrPattern<'a>>, Error> {
    p.as_ref()
        .map(|p| CsrPattern::new(name, &p.indptr, &p.indices, n_cols))
        .transpose()
}
