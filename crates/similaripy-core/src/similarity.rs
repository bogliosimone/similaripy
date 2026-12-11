//! Top-K similarities from any two sparse inputs: the S-Plus pipeline every
//! Python similarity calls (example: [the crate's front page](crate)). The driver only
//! fixes the step order; each step is a file in `similarity/`:
//!
//! shapes -> canonical copies (`preprocessing::canonical`, inside) -> checks (options, finite)
//! -> binary -> popularity (raw values) -> input step (l1, exponent) -> score
//! rules -> norms -> popularity-only as cosine
//! -> product form + prescale -> list selectors dropped from m2 -> popularity
//! layout -> block size -> the kernel -> CSR indptr from the counts.
//!
//! Sums (norms, popularity) accumulate in f64 in data order, cast once to f32.
//! Results: same version + machine = same bits, whatever the threads.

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
use crate::prep::{Csr, Sparse, canonical};

pub use crate::kernel::Params;

/// Popularity of one side: none (ones), 'sum' (sums of |x|,
/// row sums for m1, column sums for m2), or one weight per row / column
/// (finite, >= 0; > 0 where the row / column has entries). Raised to popularity_row_exponent / popularity_neighbor_exponent.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Popularity<'a> {
    /// 1 for every row / column.
    None,
    /// The sum of |x| over the row (m1) or the column (m2), from the values
    /// passed in (after `binary`, before the input step).
    Sum,
    /// One weight per row (m1) or column (m2).
    Weights(&'a [f32]),
}

/// One side's input step, after `binary`: `l1` scales that side's rows to sum
/// 1 in |x| (m1's rows on the row side; m2's rows on the neighbor side, the
/// random walk's step back), then every value becomes `sign(x) |x|^exponent`
/// (1 = unchanged). p3alpha = l1 on both sides with exponent alpha. Popularity
/// 'sum' is taken before this step, from the raw values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Input {
    /// Scale each row to sum 1 in |x| (`input_*_norm='l1'`).
    pub l1: bool,
    /// Every value becomes `sign(x) |x|^exponent` (> 0; 1 = unchanged).
    pub exponent: f32,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            l1: false,
            exponent: 1.0,
        }
    }
}

/// Columns to exclude (`exclude_neighbors`) or keep (`include_neighbors`): one id list
/// for every row (in [0, n_cols)), or a matrix (one row of columns per m1
/// row; copied canonical, values ignored: an entry is selected iff stored).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Selector<'a> {
    /// The same column ids for every row.
    Ids(&'a [i64]),
    /// The stored columns of each row (shape n_rows x n_cols).
    Matrix(Sparse<'a>),
}

/// Kernel column order: `Popularity` (default) renumbers m2's columns by
/// descending count (popular columns share the cache-hot blocks; ties go to
/// the more popular column, then the lower id); `Original` keeps the ids
/// (ties to the lower id). Results are the same up to tie order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColumnOrder {
    /// Columns by descending count (the default).
    Popularity,
    /// Columns in id order.
    Original,
}

/// What the driver is doing, for a progress display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Phase {
    /// Checks and the steps before the kernel.
    Prep,
    /// Scoring `rows` target rows (`on_row` runs once per row).
    Compute {
        /// The number of target rows.
        rows: usize,
    },
}

/// The `s_plus` arguments. Defaults: dot product, k = 100, every row.
#[derive(Debug)]
pub struct Options<'a> {
    /// Neighbors per row: the top-k scores kept in each output row.
    pub k: usize,
    /// Scoring weights (tversky_weight cosine_weight popularity_weight tversky_alpha tversky_beta shrinks threshold).
    pub params: Params,
    /// Exponent (>= 0) of the row's sum of squares in the cosine term (an m1 row).
    pub cosine_row_exponent: f32,
    /// Exponent (>= 0) of the neighbor's sum of squares in the cosine term (an m2 column).
    pub cosine_neighbor_exponent: f32,
    /// Exponent (>= 0) of the row's popularity.
    pub popularity_row_exponent: f32,
    /// Exponent (>= 0) of the neighbor's popularity (rp3beta's `beta`).
    pub popularity_neighbor_exponent: f32,
    /// Added to both cosine sums of squares before the power.
    pub additive_shrink: f32,
    /// Where the rows' popularity comes from.
    pub popularity_row: Popularity<'a>,
    /// Where the neighbors' popularity comes from.
    pub popularity_neighbor: Popularity<'a>,
    /// Every stored value becomes 1 (after the finite check, before the input step).
    pub binary: bool,
    /// The input step on m1 (p3alpha's first step).
    pub input_row: Input,
    /// The input step on m2's rows (the random walk's step back).
    pub input_neighbor: Input,
    /// m1 rows to compute (any order, duplicates ignored); None = all.
    pub rows: Option<&'a [i64]>,
    /// Columns never kept (e.g. the items a user has seen).
    pub exclude_neighbors: Option<Selector<'a>>,
    /// The only columns kept.
    pub include_neighbors: Option<Selector<'a>>,
    /// The kernel's accumulator block.
    pub block_size: BlockSize,
    /// The kernel's column order (results equal up to ties: which tied score
    /// is kept at the k-th place, and their order).
    pub column_order: ColumnOrder,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            k: 100,
            params: Params::default(),
            cosine_row_exponent: 0.5,
            cosine_neighbor_exponent: 0.5,
            popularity_row_exponent: 0.0,
            popularity_neighbor_exponent: 0.0,
            additive_shrink: 0.0,
            popularity_row: Popularity::None,
            popularity_neighbor: Popularity::None,
            binary: false,
            input_row: Input::default(),
            input_neighbor: Input::default(),
            rows: None,
            exclude_neighbors: None,
            include_neighbors: None,
            block_size: BlockSize::Auto,
            column_order: ColumnOrder::Popularity,
        }
    }
}

/// The classic similarities as `Options` presets: the same weights as the
/// Python functions of the same name (which take theirs from here). The
/// other options go on top: k, binary, rows, selectors, `additive_shrink`
/// by struct update; threshold and the stabilized / bayesian shrinks on the
/// preset's own `params` (a `params: Params { .. }` update would reset its
/// weights):
///
/// ```
/// use similaripy_core::similarity::Options;
/// let mut o = Options { k: 50, ..Options::rp3beta(0.8, 0.6) };
/// o.params.threshold = 0.01;
/// assert_eq!((o.params.popularity_weight, o.popularity_neighbor_exponent), (1.0, 0.6));
/// ```
impl Options<'_> {
    /// The plain dot product `x · y` (the default).
    pub fn dot_product() -> Self {
        Self::default()
    }

    /// `x · y / (|x| |y|)`.
    pub fn cosine() -> Self {
        Self::asymmetric_cosine(0.5)
    }

    /// `x · y / (|x|^(2 alpha) |y|^(2 (1 - alpha)))`, alpha in [0, 1]: 1
    /// normalizes by the row only, 0.5 is `cosine`.
    pub fn asymmetric_cosine(alpha: f32) -> Self {
        let mut o = Self::default();
        o.params.cosine_weight = 1.0;
        o.cosine_row_exponent = alpha;
        o.cosine_neighbor_exponent = 1.0 - alpha;
        o
    }

    /// `x · y / (x · y + alpha |x \ y| + beta |y \ x|)` (set terms on binary
    /// input), alpha and beta >= 0: the row side and the neighbor side.
    pub fn tversky(alpha: f32, beta: f32) -> Self {
        let mut o = Self::default();
        o.params.tversky_weight = 1.0;
        o.params.tversky_alpha = alpha;
        o.params.tversky_beta = beta;
        o
    }

    /// `|x ∩ y| / |x ∪ y|`: `tversky(1, 1)`.
    pub fn jaccard() -> Self {
        Self::tversky(1.0, 1.0)
    }

    /// `2 |x ∩ y| / (|x| + |y|)`: `tversky(0.5, 0.5)`.
    pub fn dice() -> Self {
        Self::tversky(0.5, 0.5)
    }

    /// P3alpha: a random walk with both steps l1-normalized and each
    /// probability raised to `alpha` (> 0).
    pub fn p3alpha(alpha: f32) -> Self {
        let step = Input {
            l1: true,
            exponent: alpha,
        };
        Self {
            input_row: step,
            input_neighbor: step,
            ..Self::default()
        }
    }

    /// RP3beta: `p3alpha(alpha)` divided by the neighbor's popularity (its
    /// column sum) raised to `beta` (>= 0).
    pub fn rp3beta(alpha: f32, beta: f32) -> Self {
        let mut o = Self::p3alpha(alpha);
        o.params.popularity_weight = 1.0;
        o.popularity_row = Popularity::Sum;
        o.popularity_neighbor = Popularity::Sum;
        o.popularity_row_exponent = 0.0;
        o.popularity_neighbor_exponent = beta;
        o
    }
}

/// The result: an `n_rows x n_cols` canonical CSR (at most k entries per
/// row, rows sorted by column, no zeros; rows not targeted are empty) and
/// the kernel's wall time.
#[derive(Debug)]
#[non_exhaustive]
pub struct Similarity {
    /// The top-K scores.
    pub csr: Csr,
    /// The kernel's wall time, in seconds.
    pub kernel_seconds: f64,
}

/// Top-`k` scores of `m1 · m2` rows (m1's columns index m2's rows; the
/// output has m2's columns), normalized as `o` says, on the current rayon
/// pool. Both inputs are copied into canonical form first
/// (`preprocessing::canonical`): any order, duplicates and zeros are fine.
/// `on_row` runs after each finished row, `on_phase` at each phase.
///
/// Errors: shapes that don't match, an input `canonical` rejects, invalid
/// options, values not finite, the score rules on signed / weighted input,
/// values out of float32 range for a pre-scaled score.
pub fn similarity<F: Fn() + Sync>(
    m1: Sparse,
    m2: Sparse,
    o: Options,
    on_row: &F,
    on_phase: impl Fn(Phase),
) -> Result<Similarity, Error> {
    on_phase(Phase::Prep);
    let ((n_rows, inner), (inner2, n_cols)) = (m1.shape(), m2.shape());
    if inner != inner2 {
        return Err(Error::InvalidInput(format!(
            "matrix1 has {inner} columns and matrix2 {inner2} rows: they must be equal"
        )));
    }
    let (mut m1, mut m2) = (canonical(m1)?, canonical(m2)?);
    checks::options(&o, n_rows, n_cols)?;
    let targets = select::targets(o.rows, n_rows)?;
    let (filter, target) = (
        select::Sel::new("exclude_neighbors", o.exclude_neighbors, n_rows, n_cols)?,
        select::Sel::new("include_neighbors", o.include_neighbors, n_rows, n_cols)?,
    );
    checks::finite("matrix1", &m1.data)?;
    checks::finite("matrix2", &m2.data)?;
    if o.binary {
        m1.data.fill(1.0);
        m2.data.fill(1.0);
    }
    let mut params = o.params;
    let o_norms = norms::Terms {
        cosine_row_exponent: o.cosine_row_exponent,
        cosine_neighbor_exponent: o.cosine_neighbor_exponent,
        popularity_row_exponent: o.popularity_row_exponent,
        popularity_neighbor_exponent: o.popularity_neighbor_exponent,
        additive_shrink: o.additive_shrink,
        popularity_row: o.popularity_row,
        popularity_neighbor: o.popularity_neighbor,
    };
    // Popularity counts interactions: the raw values, before the input step
    // (rp3beta's degree); cosine and tversky see the transformed vectors.
    let popularity = norms::popularity_terms(&m1, &m2, n_cols, &params, &o_norms);
    norms::input(&mut m1, o.input_row);
    norms::input(&mut m2, o.input_neighbor);
    // after an l1 step the values are probabilities, no longer ones (1^a = 1)
    let binary = o.binary && !o.input_row.l1 && !o.input_neighbor.l1;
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
        b => b.resolve(n_cols, rayon::current_num_threads())?,
    };
    let inp = Inputs {
        m1: CsrView::new("m1", &m1.indptr, &m1.indices, &m1.data, m2.indptr.len() - 1)?,
        m2: CsrView::new("m2", &m2.indptr, &m2.indices, &m2.data, n_cols)?,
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
    Ok(Similarity {
        csr: Csr {
            indptr,
            indices: out.cols,
            data: out.values,
            n_cols,
        },
        kernel_seconds,
    })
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
