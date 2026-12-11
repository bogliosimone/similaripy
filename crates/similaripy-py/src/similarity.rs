//! `_core.canonical` and `_core.similarity`: a caller's scipy arrays copied
//! once (`prep::canonical`), and the S-Plus driver on those copies
//! (`similaripy_core::similarity`), each in one GIL-free call.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use similaripy_core::Error;
use similaripy_core::preprocessing::{self as prep, Csr, Sparse};
use similaripy_core::similarity::{
    self as core, ColumnOrder, Options, Phase, Popularity, Selector, Similarity,
};

use crate::progress::ProgressBar;
use crate::serve;
use crate::{ParamsArg, to_py, with_pool};

type Ro<'py, T> = PyReadonlyArray1<'py, T>;

#[derive(Clone, Copy)]
enum Format {
    Csr,
    Csc,
    Coo,
}

/// The (index, data) dtypes `prep::canonical` reads: (major, minor, data).
enum Arrays<'py> {
    I32F32(Ro<'py, i32>, Ro<'py, i32>, Ro<'py, f32>),
    I32F64(Ro<'py, i32>, Ro<'py, i32>, Ro<'py, f64>),
    I64F32(Ro<'py, i64>, Ro<'py, i64>, Ro<'py, f32>),
    I64F64(Ro<'py, i64>, Ro<'py, i64>, Ro<'py, f64>),
}

/// The same arrays as slices, for the GIL-free copy.
enum Data<'a> {
    I32F32(&'a [i32], &'a [i32], &'a [f32]),
    I32F64(&'a [i32], &'a [i32], &'a [f64]),
    I64F32(&'a [i64], &'a [i64], &'a [f32]),
    I64F64(&'a [i64], &'a [i64], &'a [f64]),
}

/// A caller's matrix as scipy stores it: `format` 'csr' | 'csc' | 'coo';
/// `major` = indptr (COO: rows), `minor` = indices (COO: cols), both int32 or
/// both int64; data float32 | float64; `canonical` = scipy's
/// `has_canonical_format` (a hint).
struct Input<'py> {
    format: Format,
    shape: (usize, usize),
    canonical: bool,
    arrays: Arrays<'py>,
}

/// `Input`'s fields read by attribute from `similaripy._s_plus.Sparse`.
#[derive(FromPyObject)]
pub(crate) struct SparseArg<'py> {
    format: String,
    shape: (usize, usize),
    major: Bound<'py, PyAny>,
    minor: Bound<'py, PyAny>,
    data: Bound<'py, PyAny>,
    canonical: bool,
}

impl<'py> Input<'py> {
    fn from_arg(m: &SparseArg<'py>) -> PyResult<Self> {
        let format = match m.format.as_str() {
            "csr" => Format::Csr,
            "csc" => Format::Csc,
            "coo" => Format::Coo,
            f => {
                return Err(PyValueError::new_err(format!(
                    "canonical: format {f:?} is not 'csr', 'csc' or 'coo'"
                )));
            }
        };
        let i32_index = m.major.extract::<Ro<i32>>().is_ok();
        let f32_data = m.data.extract::<Ro<f32>>().is_ok();
        let (a, b, c) = (&m.major, &m.minor, &m.data);
        let arrays = match (i32_index, f32_data) {
            (true, true) => Arrays::I32F32(a.extract()?, b.extract()?, c.extract()?),
            (true, false) => Arrays::I32F64(a.extract()?, b.extract()?, c.extract()?),
            (false, true) => Arrays::I64F32(a.extract()?, b.extract()?, c.extract()?),
            (false, false) => Arrays::I64F64(a.extract()?, b.extract()?, c.extract()?),
        };
        Ok(Self {
            format,
            shape: m.shape,
            canonical: m.canonical,
            arrays,
        })
    }

    fn slices(&self) -> PyResult<Slices<'_>> {
        let data = match &self.arrays {
            Arrays::I32F32(a, b, c) => Data::I32F32(a.as_slice()?, b.as_slice()?, c.as_slice()?),
            Arrays::I32F64(a, b, c) => Data::I32F64(a.as_slice()?, b.as_slice()?, c.as_slice()?),
            Arrays::I64F32(a, b, c) => Data::I64F32(a.as_slice()?, b.as_slice()?, c.as_slice()?),
            Arrays::I64F64(a, b, c) => Data::I64F64(a.as_slice()?, b.as_slice()?, c.as_slice()?),
        };
        Ok(Slices {
            format: self.format,
            shape: self.shape,
            canonical: self.canonical,
            data,
        })
    }
}

struct Slices<'a> {
    format: Format,
    shape: (usize, usize),
    canonical: bool,
    data: Data<'a>,
}

impl Slices<'_> {
    /// `prep::canonical`: the owned canonical CSR (f32 values).
    fn copy(&self) -> Result<Csr<f32>, Error> {
        match self.data {
            Data::I32F32(a, b, c) => self.copy_as(a, b, c),
            Data::I32F64(a, b, c) => self.copy_as(a, b, c),
            Data::I64F32(a, b, c) => self.copy_as(a, b, c),
            Data::I64F64(a, b, c) => self.copy_as(a, b, c),
        }
    }

    fn copy_as<I: Copy + Into<i64>, V: Copy + Into<f64>>(
        &self,
        major: &[I],
        minor: &[I],
        data: &[V],
    ) -> Result<Csr<f32>, Error> {
        let m = match self.format {
            Format::Csr => Sparse::Csr {
                indptr: major,
                indices: minor,
                data,
            },
            Format::Csc => Sparse::Csc {
                indptr: major,
                indices: minor,
                data,
            },
            Format::Coo => Sparse::Coo {
                rows: major,
                cols: minor,
                data,
            },
        };
        prep::canonical(m, self.shape, self.canonical)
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
    let s = input.slices()?;
    let m = py
        .detach(|| with_pool(num_threads, || s.copy()))
        .map_err(to_py)?;
    Ok((
        m.indptr.into_pyarray(py),
        m.indices.into_pyarray(py),
        m.data.into_pyarray(py),
    ))
}

/// 'none', 'sum' or one float32 weight per row / column.
enum PopularityArg<'py> {
    None,
    Sum,
    Weights(Ro<'py, f32>),
}

impl<'py> PopularityArg<'py> {
    fn new(v: &Bound<'py, PyAny>) -> PyResult<Self> {
        match v.extract::<&str>() {
            Ok("none") => Ok(Self::None),
            Ok("sum") => Ok(Self::Sum),
            Ok(s) => Err(PyValueError::new_err(format!(
                "popularity must be \"none\", \"sum\" or an array, got {s:?}"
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
/// `Input`; copied canonical in the GIL-free block, its values then ignored).
enum SelArg<'py> {
    Ids(Ro<'py, i64>),
    Matrix(Input<'py>),
}

enum SelSlices<'a> {
    Ids(&'a [i64]),
    Matrix(Slices<'a>),
}

impl<'py> SelArg<'py> {
    fn new(v: Option<Bound<'py, PyAny>>) -> PyResult<Option<Self>> {
        let Some(v) = v else { return Ok(None) };
        if let Ok(ids) = v.extract::<Ro<i64>>() {
            return Ok(Some(Self::Ids(ids)));
        }
        Ok(Some(Self::Matrix(Input::from_arg(&v.extract()?)?)))
    }

    fn slices(&self) -> PyResult<SelSlices<'_>> {
        Ok(match self {
            Self::Ids(ids) => SelSlices::Ids(ids.as_slice()?),
            Self::Matrix(m) => SelSlices::Matrix(m.slices()?),
        })
    }
}

impl<'a> SelSlices<'a> {
    fn selector(&self) -> Result<Selector<'a>, Error> {
        Ok(match self {
            Self::Ids(ids) => Selector::Ids(ids),
            Self::Matrix(m) => Selector::Matrix(m.copy()?),
        })
    }
}

/// `similaripy_core::similarity` on the canonical copies of `m1` and `m2`
/// (each a `Sparse`, see `Input`; output columns = m2's): every copy and the
/// driver run with the GIL released, on the global rayon pool
/// (`num_threads = 0`) or the calling thread's pool. `popularity_row` / `popularity_neighbor`: 'none',
/// 'sum' or float32 weights; `input_row` / `input_neighbor`: (l1, exponent); selectors:
/// int64 ids, a `Sparse` or None; `block_size`: 'auto', None or an int > 0;
/// `column_order`: 'popularity' | 'original'. `progress` ticks per row and
/// shows the core's phases. Returns (indptr int64, indices int32, data
/// float32, kernel seconds).
#[pyfunction]
#[pyo3(signature = (
    *, m1, m2, k, params, cosine_row_exponent, cosine_neighbor_exponent, popularity_row_exponent, popularity_neighbor_exponent, additive_shrink, popularity_row, popularity_neighbor, binary, input_row, input_neighbor,
    rows, exclude_neighbors, include_neighbors, block_size, column_order, num_threads, progress
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn similarity<'py>(
    py: Python<'py>,
    m1: SparseArg<'py>,
    m2: SparseArg<'py>,
    k: usize,
    params: ParamsArg,
    cosine_row_exponent: f32,
    cosine_neighbor_exponent: f32,
    popularity_row_exponent: f32,
    popularity_neighbor_exponent: f32,
    additive_shrink: f32,
    popularity_row: Bound<'py, PyAny>,
    popularity_neighbor: Bound<'py, PyAny>,
    binary: bool,
    input_row: (bool, f32),
    input_neighbor: (bool, f32),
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
    let column_order = match column_order {
        "popularity" => ColumnOrder::Popularity,
        "original" => ColumnOrder::Original,
        o => {
            return Err(PyValueError::new_err(format!(
                "column_order must be 'popularity' or 'original', got {o:?}"
            )));
        }
    };
    let (m1, m2) = (Input::from_arg(&m1)?, Input::from_arg(&m2)?);
    let (s1, s2) = (m1.slices()?, m2.slices()?);
    let n_cols = s2.shape.1;
    let (popularity_row, popularity_neighbor) = (
        PopularityArg::new(&popularity_row)?,
        PopularityArg::new(&popularity_neighbor)?,
    );
    let (filter, target) = (
        SelArg::new(exclude_neighbors)?,
        SelArg::new(include_neighbors)?,
    );
    let (filter, target) = (
        filter.as_ref().map(SelArg::slices).transpose()?,
        target.as_ref().map(SelArg::slices).transpose()?,
    );
    let rows = rows.as_ref().map(|t| t.as_slice()).transpose()?;
    let o = Options {
        k,
        params: params.into(),
        cosine_row_exponent,
        cosine_neighbor_exponent,
        popularity_row_exponent,
        popularity_neighbor_exponent,
        additive_shrink,
        popularity_row: popularity_row.pop()?,
        popularity_neighbor: popularity_neighbor.pop()?,
        binary,
        input_row: core::Input {
            l1: input_row.0,
            exponent: input_row.1,
        },
        input_neighbor: core::Input {
            l1: input_neighbor.0,
            exponent: input_neighbor.1,
        },
        rows,
        exclude_neighbors: None,
        include_neighbors: None,
        block_size: serve::block_size(&block_size)?,
        column_order,
    };
    let bar = progress.as_ref().map(|b| b.get());
    let out: Similarity = py
        .detach(|| {
            with_pool(num_threads, || {
                let (a, b) = (s1.copy()?, s2.copy()?);
                let o = Options {
                    exclude_neighbors: filter.as_ref().map(SelSlices::selector).transpose()?,
                    include_neighbors: target.as_ref().map(SelSlices::selector).transpose()?,
                    ..o
                };
                // Separate instantiations: without a bar the kernel has no per-row branch.
                match bar {
                    Some(bar) => core::similarity(a, b, n_cols, o, &|| bar.tick(), |p| match p {
                        Phase::Prep => bar.phase("Preprocessing", "prep"),
                        Phase::Compute { rows } => bar.rows_phase("Computing", "compute", rows),
                        _ => {} // a phase this binding doesn't name: the bar stays put
                    }),
                    None => core::similarity(a, b, n_cols, o, &|| {}, |_| {}),
                }
            })
        })
        .map_err(to_py)?;
    Ok((
        out.csr.indptr.into_pyarray(py),
        out.csr.indices.into_pyarray(py),
        out.csr.data.into_pyarray(py),
        out.kernel_seconds,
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
            _ => return Err(PyValueError::new_err(format!("unknown preset {name:?}"))),
        })
    };
    let numbers = |o: &Options| {
        let p = &o.params;
        [
            ("tversky_weight", p.tversky_weight),
            ("cosine_weight", p.cosine_weight),
            ("popularity_weight", p.popularity_weight),
            ("tversky_alpha", p.tversky_alpha),
            ("tversky_beta", p.tversky_beta),
            ("cosine_row_exponent", o.cosine_row_exponent),
            ("cosine_neighbor_exponent", o.cosine_neighbor_exponent),
            ("popularity_row_exponent", o.popularity_row_exponent),
            (
                "popularity_neighbor_exponent",
                o.popularity_neighbor_exponent,
            ),
            ("input_row_exponent", o.input_row.exponent),
            ("input_neighbor_exponent", o.input_neighbor.exponent),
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
    let norm = |i: &core::Input| if i.l1 { "l1" } else { "none" };
    d.set_item("popularity_row", pop(&o.popularity_row)?)?;
    d.set_item("popularity_neighbor", pop(&o.popularity_neighbor)?)?;
    d.set_item("input_row_norm", norm(&o.input_row))?;
    d.set_item("input_neighbor_norm", norm(&o.input_neighbor))?;
    Ok(d)
}
