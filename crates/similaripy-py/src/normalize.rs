//! Bindings of the in-place normalizations on the canonical copy
//! (`_canonical_csr`): data float32, indices int32, indptr int64.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use similaripy_core::Error;
use similaripy_core::normalization::{self as core, Axis, IdfMode, Norm, TfMode};
use similaripy_core::preprocessing as prep;

use crate::{to_py, with_pool};

/// The canonical arrays, borrowed; `axis` 1 = rows, 0 = columns (numpy's).
struct Args<'py> {
    data: PyReadwriteArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    n_cols: usize,
    axis: Axis,
}

impl<'py> Args<'py> {
    fn new(
        data: PyReadwriteArray1<'py, f32>,
        indices: PyReadonlyArray1<'py, i32>,
        indptr: PyReadonlyArray1<'py, i64>,
        n_cols: usize,
        axis: usize,
    ) -> PyResult<Self> {
        let axis = match axis {
            1 => Axis::Rows,
            0 => Axis::Cols,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "axis must be 0 or 1, got {axis}"
                )));
            }
        };
        Ok(Args {
            data,
            indices,
            indptr,
            n_cols,
            axis,
        })
    }

    /// `op(axis, data, indices, indptr, n_cols)` with the GIL released.
    fn run(
        mut self,
        py: Python<'_>,
        op: impl FnOnce(Axis, &mut [f32], &[i32], &[i64], usize) -> Result<(), Error> + Send,
    ) -> PyResult<()> {
        let (axis, n_cols) = (self.axis, self.n_cols);
        let (data, indices, indptr) = (
            self.data.as_slice_mut()?,
            self.indices.as_slice()?,
            self.indptr.as_slice()?,
        );
        py.detach(move || with_pool(0, || op(axis, data, indices, indptr, n_cols)))
            .map_err(to_py)
    }
}

/// In-place l1 / l2 / max normalization of each row (axis 1) or column (axis 0).
#[pyfunction]
#[pyo3(signature = (*, data, indices, indptr, n_cols, axis, norm))]
pub fn normalize<'py>(
    py: Python<'py>,
    data: PyReadwriteArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    n_cols: usize,
    axis: usize,
    norm: &str,
) -> PyResult<()> {
    let norm = match norm {
        "l1" => Norm::L1,
        "l2" => Norm::L2,
        "max" => Norm::Max,
        _ => return Err(PyValueError::new_err(format!("unknown norm '{norm}'"))),
    };
    Args::new(data, indices, indptr, n_cols, axis)?
        .run(py, |a, d, i, p, n| core::normalize(norm, a, d, i, p, n))
}

/// In-place TF-IDF (documents = rows for axis 1, columns for axis 0).
#[pyfunction]
#[pyo3(signature = (*, data, indices, indptr, n_cols, axis, tf_mode, idf_mode, logbase))]
#[allow(clippy::too_many_arguments)]
pub fn tfidf<'py>(
    py: Python<'py>,
    data: PyReadwriteArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    n_cols: usize,
    axis: usize,
    tf_mode: &str,
    idf_mode: &str,
    logbase: f64,
) -> PyResult<()> {
    let (tf, idf) = (self::tf_mode(tf_mode)?, self::idf_mode(idf_mode)?);
    Args::new(data, indices, indptr, n_cols, axis)?.run(py, |a, d, i, p, n| {
        core::tfidf(a, d, i, p, n, tf, idf, logbase)
    })
}

/// In-place BM25+ (documents = rows for axis 1, columns for axis 0); `delta = 0` is BM25.
#[pyfunction]
#[pyo3(signature = (*, data, indices, indptr, n_cols, axis, k1, b, delta, tf_mode, idf_mode, logbase))]
#[allow(clippy::too_many_arguments)]
pub fn bm25plus<'py>(
    py: Python<'py>,
    data: PyReadwriteArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    n_cols: usize,
    axis: usize,
    k1: f64,
    b: f64,
    delta: f64,
    tf_mode: &str,
    idf_mode: &str,
    logbase: f64,
) -> PyResult<()> {
    let (tf, idf) = (self::tf_mode(tf_mode)?, self::idf_mode(idf_mode)?);
    Args::new(data, indices, indptr, n_cols, axis)?.run(py, |a, d, i, p, n| {
        core::bm25plus(a, d, i, p, n, k1, b, delta, tf, idf, logbase)
    })
}

fn tf_mode(s: &str) -> PyResult<TfMode> {
    Ok(match s {
        "binary" => TfMode::Binary,
        "raw" => TfMode::Raw,
        "sqrt" => TfMode::Sqrt,
        "freq" => TfMode::Freq,
        "log" => TfMode::Log,
        _ => return Err(PyValueError::new_err(format!("unknown tf_mode '{s}'"))),
    })
}

fn idf_mode(s: &str) -> PyResult<IdfMode> {
    Ok(match s {
        "unary" => IdfMode::Unary,
        "base" => IdfMode::Base,
        "smooth" => IdfMode::Smooth,
        "prob" => IdfMode::Prob,
        "bm25" => IdfMode::Bm25,
        "bm25_robertson" => IdfMode::Bm25Robertson,
        _ => return Err(PyValueError::new_err(format!("unknown idf_mode '{s}'"))),
    })
}

fn curve(shape: &str, scale: f64, exponent: Option<f64>) -> PyResult<prep::Decay> {
    let shape = match shape {
        "exponential" => prep::Shape::Exponential,
        "power" => prep::Shape::Power(exponent.unwrap_or(1.0)),
        "linear" => prep::Shape::Linear,
        "step" => prep::Shape::Step,
        _ => return Err(PyValueError::new_err(format!("unknown shape '{shape}'"))),
    };
    prep::Decay::new(shape, scale).map_err(to_py)
}

/// The f32 decay weight of each age (`Decay::weights`).
#[pyfunction]
#[pyo3(signature = (*, age, shape, scale, exponent))]
pub fn decay_weights<'py>(
    py: Python<'py>,
    age: PyReadonlyArray1<'py, f64>,
    shape: &str,
    scale: f64,
    exponent: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let curve = curve(shape, scale, exponent)?;
    let age = age.as_slice()?;
    let w = py.detach(|| curve.weights(age)).map_err(to_py)?;
    Ok(w.into_pyarray(py))
}

/// The age of each event within its user's events (`preprocessing::user_ages`):
/// `kind` "latest" (needs t) | "rank".
#[pyfunction]
#[pyo3(signature = (*, users, n_users, t, kind))]
pub fn user_ages<'py>(
    py: Python<'py>,
    users: PyReadonlyArray1<'py, i32>,
    n_users: usize,
    t: Option<PyReadonlyArray1<'py, f64>>,
    kind: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kind = match kind {
        "latest" => prep::UserAge::SinceLatest,
        "rank" => prep::UserAge::Rank,
        _ => return Err(PyValueError::new_err(format!("unknown kind '{kind}'"))),
    };
    let users = users.as_slice()?;
    let t = t.as_ref().map(|t| t.as_slice()).transpose()?;
    let ages = py
        .detach(|| with_pool(0, || prep::user_ages(users, n_users, t, kind)))
        .map_err(to_py)?;
    Ok(ages.into_pyarray(py))
}

/// Every stored value of the canonical copy becomes 1.0, in place.
#[pyfunction]
#[pyo3(signature = (*, data))]
pub fn binarize(py: Python<'_>, mut data: PyReadwriteArray1<'_, f32>) -> PyResult<()> {
    let data = data.as_slice_mut()?;
    py.detach(|| core::binarize(data)).map_err(to_py)
}
