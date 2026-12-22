//! `_core.canonical` and `_core.similarity`: a caller's scipy arrays copied
//! once (`prep::canonical`), and the S-Plus driver on those copies
//! (`similaripy_core::similarity`), each in one GIL-free call.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use similaripy_core::preprocessing::{self as prep, Csr, Indices, Sparse, Values};
use similaripy_core::similarity::{
    self as core, ColumnOrder, InputNorm, Options, Phase, Popularity, Progress, Selector, Shrink,
};

use crate::progress::ProgressBar;
use crate::serve;
use crate::{to_py, with_pool};

type Ro<'py, T> = PyReadonlyArray1<'py, T>;

/// int32 or int64 index arrays (scipy's two widths).
enum IndexArr<'py> {
    I32(Ro<'py, i32>),
    I64(Ro<'py, i64>),
}

impl<'py> IndexArr<'py> {
    fn new(a: &Bound<'py, PyAny>) -> PyResult<Self> {
        match a.extract::<Ro<i32>>() {
            Ok(a) => Ok(Self::I32(a)),
            Err(_) => Ok(Self::I64(a.extract()?)),
        }
    }

    fn slice(&self) -> PyResult<Indices<'_>> {
        Ok(match self {
            Self::I32(a) => Indices::I32(a.as_slice()?),
            Self::I64(a) => Indices::I64(a.as_slice()?),
        })
    }
}

/// float32 or float64 values.
enum ValueArr<'py> {
    F32(Ro<'py, f32>),
    F64(Ro<'py, f64>),
}

impl<'py> ValueArr<'py> {
    fn new(a: &Bound<'py, PyAny>) -> PyResult<Self> {
        match a.extract::<Ro<f32>>() {
            Ok(a) => Ok(Self::F32(a)),
            Err(_) => Ok(Self::F64(a.extract()?)),
        }
    }

    fn slice(&self) -> PyResult<Values<'_>> {
        Ok(match self {
            Self::F32(a) => Values::F32(a.as_slice()?),
            Self::F64(a) => Values::F64(a.as_slice()?),
        })
    }
}

/// A caller's matrix as scipy stores it: `format` 'csr' | 'csc' | 'coo';
/// `major` = indptr (COO: rows), `minor` = indices (COO: cols), int32 or
/// int64; data float32 | float64. Read as a core `Sparse` (never trusted:
/// the core checks and makes its copy canonical).
pub(crate) struct Input<'py> {
    format: String,
    shape: (usize, usize),
    major: IndexArr<'py>,
    minor: IndexArr<'py>,
    data: ValueArr<'py>,
}

/// `Input`'s fields read by attribute from `similaripy._s_plus.Sparse`.
#[derive(FromPyObject)]
pub(crate) struct SparseArg<'py> {
    format: String,
    shape: (usize, usize),
    major: Bound<'py, PyAny>,
    minor: Bound<'py, PyAny>,
    data: Bound<'py, PyAny>,
}

impl<'py> Input<'py> {
    pub(crate) fn from_arg(m: &SparseArg<'py>) -> PyResult<Self> {
        if !matches!(m.format.as_str(), "csr" | "csc" | "coo") {
            return Err(PyValueError::new_err(format!(
                "canonical: format {:?} is not 'csr', 'csc' or 'coo'",
                m.format
            )));
        }
        Ok(Self {
            format: m.format.clone(),
            shape: m.shape,
            major: IndexArr::new(&m.major)?,
            minor: IndexArr::new(&m.minor)?,
            data: ValueArr::new(&m.data)?,
        })
    }

    /// The arrays, borrowed for the GIL-free copy.
    pub(crate) fn sparse(&self) -> PyResult<Sparse<'_>> {
        let (a, b, d) = (self.major.slice()?, self.minor.slice()?, self.data.slice()?);
        Ok(match self.format.as_str() {
            "csr" => Sparse::csr(self.shape, a, b, d),
            "csc" => Sparse::csc(self.shape, a, b, d),
            _ => Sparse::coo(self.shape, a, b, d),
        })
    }
}

/// `prep::canonical`: a caller's matrix (`m`, see `SparseArg`) copied once
/// into an owned canonical CSR. Returns (indptr int64, indices int32, data
/// float32).
#[pyfunction]
#[pyo3(signature = (*, m, num_threads))]
#[allow(clippy::type_complexity)]
pub(crate) fn canonical<'py>(
    py: Python<'py>,
    m: SparseArg<'py>,
    num_threads: usize,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let input = Input::from_arg(&m)?;
    let s = input.sparse()?;
    let m = py
        .detach(|| with_pool(num_threads, || prep::canonical(s)))
        .map_err(to_py)?;
    Ok(arrays(py, m))
}

/// A core `Csr` as (indptr int64, indices int32, data float32), no copy.
#[allow(clippy::type_complexity)]
pub(crate) fn arrays(
    py: Python<'_>,
    m: Csr,
) -> (
    Bound<'_, PyArray1<i64>>,
    Bound<'_, PyArray1<i32>>,
    Bound<'_, PyArray1<f32>>,
) {
    (
        m.indptr.into_pyarray(py),
        m.indices.into_pyarray(py),
        m.data.into_pyarray(py),
    )
}

/// The bar shows the core's phases and ticks per row.
impl Progress for ProgressBar {
    fn row(&self) {
        self.tick();
    }

    fn phase(&self, p: Phase) {
        match p {
            Phase::Prep => self.phase("Preprocessing", "prep"),
            Phase::Compute { rows } => self.rows_phase("Computing", "compute", rows),
            _ => {} // a phase this binding doesn't name: the bar stays put
        }
    }
}

/// 'none', 'sum' or one float32 weight per row / column (`n`).
enum PopularityArg<'py> {
    None,
    Sum,
    Weights(Ro<'py, f32>),
}

impl<'py> PopularityArg<'py> {
    fn new(name: &str, v: &Bound<'py, PyAny>, n: usize) -> PyResult<Self> {
        match v.extract::<&str>() {
            Ok("none") => Ok(Self::None),
            Ok("sum") => Ok(Self::Sum),
            Ok(s) => Err(PyValueError::new_err(format!(
                "{name} must be \"none\", \"sum\" or an array of length {n}, got '{s}'"
            ))),
            Err(_) => Ok(Self::Weights(v.extract()?)),
        }
    }

    fn pop(&self) -> PyResult<Popularity<'_>> {
        Ok(match self {
            Self::None => Popularity::None,
            Self::Sum => Popularity::Sum,
            Self::Weights(w) => Popularity::Weights(w.as_slice()?),
        })
    }
}

/// A column selector: one int64 id list for every row, or a matrix (see
/// `Input`; copied canonical by the core, its values then ignored).
enum SelArg<'py> {
    Ids(Ro<'py, i64>),
    Matrix(Input<'py>),
}

impl<'py> SelArg<'py> {
    fn new(v: Option<Bound<'py, PyAny>>) -> PyResult<Option<Self>> {
        let Some(v) = v else { return Ok(None) };
        if let Ok(ids) = v.extract::<Ro<i64>>() {
            return Ok(Some(Self::Ids(ids)));
        }
        Ok(Some(Self::Matrix(Input::from_arg(&v.extract()?)?)))
    }

    fn selector(&self) -> PyResult<Selector<'_>> {
        Ok(match self {
            Self::Ids(ids) => Selector::Ids(ids.as_slice()?),
            Self::Matrix(m) => Selector::Matrix(m.sparse()?),
        })
    }
}

/// `similaripy_core::similarity` on the canonical copies of `m1` and `m2`
/// (each a `Sparse`, see `Input`; output columns = m2's): every copy and the
/// driver run with the GIL released, on the global rayon pool
/// (`num_threads = 0`) or the calling thread's pool. `popularity_row` / `popularity_neighbor`: 'none',
/// 'sum' or float32 weights; `input_*_norm`: 'none' or 'l1'; selectors:
/// int64 ids, a `Sparse` or None; `block_size`: 'auto', None or an int > 0;
/// `column_order`: 'popularity' | 'original'. `progress` ticks per row and
/// shows the core's phases. Returns (indptr int64, indices int32, data
/// float32, kernel seconds).
#[pyfunction]
#[pyo3(signature = (
    *, m1, m2, k, tversky_weight, cosine_weight, popularity_weight, tversky_alpha, tversky_beta, shrink_type, shrink, threshold,
    cosine_row_exponent, cosine_neighbor_exponent, popularity_row_exponent, popularity_neighbor_exponent, popularity_row, popularity_neighbor, binary,
    input_row_norm, input_neighbor_norm, input_row_exponent, input_neighbor_exponent,
    rows, exclude_neighbors, include_neighbors, block_size, column_order, num_threads, progress
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn similarity<'py>(
    py: Python<'py>,
    m1: SparseArg<'py>,
    m2: SparseArg<'py>,
    k: usize,
    tversky_weight: f32,
    cosine_weight: f32,
    popularity_weight: f32,
    tversky_alpha: f32,
    tversky_beta: f32,
    shrink_type: &str,
    shrink: f32,
    threshold: f32,
    cosine_row_exponent: f32,
    cosine_neighbor_exponent: f32,
    popularity_row_exponent: f32,
    popularity_neighbor_exponent: f32,
    popularity_row: Bound<'py, PyAny>,
    popularity_neighbor: Bound<'py, PyAny>,
    binary: bool,
    input_row_norm: &str,
    input_neighbor_norm: &str,
    input_row_exponent: f32,
    input_neighbor_exponent: f32,
    rows: Option<Ro<'py, i64>>,
    exclude_neighbors: Option<Bound<'py, PyAny>>,
    include_neighbors: Option<Bound<'py, PyAny>>,
    block_size: Bound<'py, PyAny>,
    column_order: &str,
    num_threads: usize,
    progress: Option<Bound<'py, ProgressBar>>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    f64,
)> {
    let input_norm = |name: &str, norm: &str| match norm {
        "none" => Ok(InputNorm::None),
        "l1" => Ok(InputNorm::L1),
        _ => Err(PyValueError::new_err(format!(
            "{name} must be 'none' or 'l1', got '{norm}'"
        ))),
    };
    let column_order = match column_order {
        "popularity" => ColumnOrder::Popularity,
        "original" => ColumnOrder::Original,
        o => {
            return Err(PyValueError::new_err(format!(
                "column_order must be 'popularity' or 'original', got {o:?}"
            )));
        }
    };
    let shrink = match shrink_type {
        "stabilized" => Shrink::Stabilized(shrink),
        "bayesian" => Shrink::Bayesian(shrink),
        "additive" => Shrink::Additive(shrink),
        t => {
            return Err(PyValueError::new_err(format!(
                "shrink_type must be one of 'stabilized', 'bayesian', or 'additive', got '{t}'"
            )));
        }
    };
    let (m1, m2) = (Input::from_arg(&m1)?, Input::from_arg(&m2)?);
    let (s1, s2) = (m1.sparse()?, m2.sparse()?);
    let (popularity_row, popularity_neighbor) = (
        PopularityArg::new("popularity_row", &popularity_row, s1.shape().0)?,
        PopularityArg::new("popularity_neighbor", &popularity_neighbor, s2.shape().1)?,
    );
    let (filter, target) = (
        SelArg::new(exclude_neighbors)?,
        SelArg::new(include_neighbors)?,
    );
    let (filter, target) = (
        filter.as_ref().map(SelArg::selector).transpose()?,
        target.as_ref().map(SelArg::selector).transpose()?,
    );
    let rows = rows.as_ref().map(|t| t.as_slice()).transpose()?;
    let o = Options {
        k,
        tversky_weight,
        cosine_weight,
        popularity_weight,
        tversky_alpha,
        tversky_beta,
        shrink,
        threshold,
        cosine_row_exponent,
        cosine_neighbor_exponent,
        popularity_row_exponent,
        popularity_neighbor_exponent,
        popularity_row: popularity_row.pop()?,
        popularity_neighbor: popularity_neighbor.pop()?,
        binary,
        input_row_norm: input_norm("input_row_norm", input_row_norm)?,
        input_neighbor_norm: input_norm("input_neighbor_norm", input_neighbor_norm)?,
        input_row_exponent,
        input_neighbor_exponent,
        rows,
        exclude_neighbors: filter,
        include_neighbors: target,
        block_size: serve::block_size(&block_size)?,
        column_order,
    };
    let bar = progress.as_ref().map(|b| b.get() as &dyn Progress);
    let (s, kernel_seconds) = py
        .detach(|| with_pool(num_threads, || core::similarity_timed(s1, s2, o, bar)))
        .map_err(to_py)?;
    Ok((
        s.indptr.into_pyarray(py),
        s.indices.into_pyarray(py),
        s.data.into_pyarray(py),
        kernel_seconds,
    ))
}

/// The `s_plus` weights of the Rust preset `name` (`Options::cosine()`, ...):
/// the one source of the Python similarity functions' weights. `alpha` /
/// `beta`: the preset's arguments (None for those without). Returns the
/// `s_plus` keyword arguments a preset sets, every one of them. A value the
/// preset takes from `alpha` / `beta` (it moves when they move, and has their
/// f32 bits) is returned as the caller's own object, so `s_plus` checks and
/// reports it as before (rounded, -0.1 would read `got -0.10000000149011612`).
#[pyfunction]
#[pyo3(signature = (name, alpha = None, beta = None))]
pub(crate) fn preset<'py>(
    py: Python<'py>,
    name: &str,
    alpha: Option<Bound<'py, PyAny>>,
    beta: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let f32_of = |x: &Option<Bound<'py, PyAny>>| -> PyResult<f32> {
        Ok(x.as_ref()
            .map(|x| x.extract::<f32>())
            .transpose()?
            .unwrap_or(0.0))
    };
    let (a, b) = (f32_of(&alpha)?, f32_of(&beta)?);
    let build = |a: f32, b: f32| -> PyResult<Options<'static>> {
        Ok(match name {
            "dot_product" => Options::dot_product(),
            "cosine" => Options::cosine(),
            "asymmetric_cosine" => Options::asymmetric_cosine(a),
            "tversky" => Options::tversky(a, b),
            "jaccard" => Options::jaccard(),
            "dice" => Options::dice(),
            "p3alpha" => Options::p3alpha(a),
            "rp3beta" => Options::rp3beta(a, b),
            "s_plus" => Options::s_plus(),
            _ => return Err(PyValueError::new_err(format!("unknown preset {name:?}"))),
        })
    };
    let numbers = |o: &Options| {
        [
            ("tversky_weight", o.tversky_weight),
            ("cosine_weight", o.cosine_weight),
            ("popularity_weight", o.popularity_weight),
            ("tversky_alpha", o.tversky_alpha),
            ("tversky_beta", o.tversky_beta),
            ("cosine_row_exponent", o.cosine_row_exponent),
            ("cosine_neighbor_exponent", o.cosine_neighbor_exponent),
            ("popularity_row_exponent", o.popularity_row_exponent),
            (
                "popularity_neighbor_exponent",
                o.popularity_neighbor_exponent,
            ),
            ("input_row_exponent", o.input_row_exponent),
            ("input_neighbor_exponent", o.input_neighbor_exponent),
        ]
    };
    let probe = |x: f32| if x == 0.5 { 0.25 } else { 0.5 }; // any other value
    let o = build(a, b)?;
    let (base, moved_a, moved_b) = (
        numbers(&o),
        numbers(&build(probe(a), b)?),
        numbers(&build(a, probe(b))?),
    );
    let d = PyDict::new(py);
    for (i, (key, v)) in base.into_iter().enumerate() {
        let from = |obj: &Option<Bound<'py, PyAny>>, x: f32, moved: f32| {
            obj.as_ref()
                .filter(|_| moved.to_bits() != v.to_bits() && x.to_bits() == v.to_bits())
                .cloned()
        };
        let value = match from(&alpha, a, moved_a[i].1).or_else(|| from(&beta, b, moved_b[i].1)) {
            Some(obj) => obj,
            None => v.into_pyobject(py)?.into_any(),
        };
        d.set_item(key, value)?;
    }
    let pop = |p: &Popularity| match p {
        Popularity::None => Ok("none"),
        Popularity::Sum => Ok("sum"),
        _ => Err(PyValueError::new_err("a preset has no popularity weights")),
    };
    let norm = |n: InputNorm| if n == InputNorm::L1 { "l1" } else { "none" };
    d.set_item("popularity_row", pop(&o.popularity_row)?)?;
    d.set_item("popularity_neighbor", pop(&o.popularity_neighbor)?)?;
    d.set_item("input_row_norm", norm(o.input_row_norm))?;
    d.set_item("input_neighbor_norm", norm(o.input_neighbor_norm))?;
    Ok(d)
}
