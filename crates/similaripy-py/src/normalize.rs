//! Bindings of the normalizations: a caller's matrix (`_s_plus.Sparse`) copied
//! canonical and normalized in one GIL-free call (`similaripy_core::normalization`);
//! each returns (indptr int64, indices int32, data float32).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use similaripy_core::Error;
use similaripy_core::normalization::{self as core, Axis, Bm25, IdfMode, Norm, TfMode, Tfidf};
use similaripy_core::preprocessing::{self as prep, Csr};

use crate::similarity::{IndexArr, Input, SparseArg, arrays};
use crate::{to_py, with_pool};

type Arrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
);

/// numpy's axis: 1 = rows, 0 = columns.
fn axis(axis: &Bound<PyAny>) -> PyResult<Axis> {
    match axis.extract::<i64>() {
        Ok(1) => Ok(Axis::Rows),
        Ok(0) => Ok(Axis::Cols),
        _ => Err(PyValueError::new_err(format!(
            "axis must be 0 or 1, got {}",
            axis.repr()?
        ))),
    }
}

/// `op(m)` on the caller's matrix with the GIL released.
fn run<'py>(
    py: Python<'py>,
    m: &SparseArg<'py>,
    op: impl FnOnce(prep::Sparse) -> Result<Csr, Error> + Send,
) -> PyResult<Arrays<'py>> {
    let input = Input::from_arg(m)?;
    let s = input.sparse()?;
    let out = py.detach(|| with_pool(0, || op(s))).map_err(to_py)?;
    Ok(arrays(py, out))
}

/// l1 / l2 / max normalization of each row (axis 1) or column (axis 0).
#[pyfunction]
#[pyo3(signature = (*, m, axis, norm))]
pub fn normalize<'py>(
    py: Python<'py>,
    m: SparseArg<'py>,
    axis: Bound<'py, PyAny>,
    norm: Bound<'py, PyAny>,
) -> PyResult<Arrays<'py>> {
    let norm = match norm.extract::<&str>() {
        Ok("l1") => Norm::L1,
        Ok("l2") => Norm::L2,
        Ok("max") => Norm::Max,
        _ => {
            return Err(PyValueError::new_err(format!(
                "norm must be one of ('l1', 'l2', 'max'), got {}",
                norm.repr()?
            )));
        }
    };
    let axis = self::axis(&axis)?;
    run(py, &m, |s| core::normalize(s, axis, norm))
}

/// TF-IDF (documents = rows for axis 1, columns for axis 0).
#[pyfunction]
#[pyo3(signature = (*, m, axis, tf_mode, idf_mode, logbase))]
pub fn tfidf<'py>(
    py: Python<'py>,
    m: SparseArg<'py>,
    axis: Bound<'py, PyAny>,
    tf_mode: Bound<'py, PyAny>,
    idf_mode: Bound<'py, PyAny>,
    logbase: f64,
) -> PyResult<Arrays<'py>> {
    let w = Tfidf {
        tf_mode: self::tf_mode(&tf_mode)?,
        idf_mode: self::idf_mode(&idf_mode)?,
        logbase,
    };
    let axis = self::axis(&axis)?;
    run(py, &m, |s| core::tfidf(s, axis, &w))
}

/// BM25+ (documents = rows for axis 1, columns for axis 0); `delta = 0` is BM25.
/// `name`: the Python function (`bm25` / `bm25plus`), named in the value errors.
#[pyfunction]
#[pyo3(signature = (*, m, axis, k1, b, delta, tf_mode, idf_mode, logbase, name))]
#[allow(clippy::too_many_arguments)]
pub fn bm25plus<'py>(
    py: Python<'py>,
    m: SparseArg<'py>,
    axis: Bound<'py, PyAny>,
    k1: f64,
    b: f64,
    delta: f64,
    tf_mode: Bound<'py, PyAny>,
    idf_mode: Bound<'py, PyAny>,
    logbase: f64,
    name: &str,
) -> PyResult<Arrays<'py>> {
    let w = Bm25 {
        k1,
        b,
        delta,
        tf_mode: self::tf_mode(&tf_mode)?,
        idf_mode: self::idf_mode(&idf_mode)?,
        logbase,
    };
    let axis = self::axis(&axis)?;
    // The core has one function, Python two
    let named = |e| match e {
        Error::InvalidInput(msg) => Error::InvalidInput(match msg.split_once(" needs ") {
            Some(("bm25", rest)) => format!("{name} needs {rest}"),
            _ => msg,
        }),
        e => e,
    };
    run(py, &m, |s| core::bm25(s, axis, &w).map_err(named))
}

/// Every stored value of a canonical copy becomes 1.0.
#[pyfunction]
#[pyo3(signature = (*, m))]
pub fn binarize<'py>(py: Python<'py>, m: SparseArg<'py>) -> PyResult<Arrays<'py>> {
    run(py, &m, |s| core::binarize(s))
}

fn tf_mode(s: &Bound<PyAny>) -> PyResult<TfMode> {
    Ok(match s.extract::<&str>() {
        Ok("binary") => TfMode::Binary,
        Ok("raw") => TfMode::Raw,
        Ok("sqrt") => TfMode::Sqrt,
        Ok("freq") => TfMode::Freq,
        Ok("log") => TfMode::Log,
        _ => {
            return Err(PyValueError::new_err(format!(
                "tf_mode must be one of ('binary', 'raw', 'sqrt', 'freq', 'log'), got {}",
                s.repr()?
            )));
        }
    })
}

fn idf_mode(s: &Bound<PyAny>) -> PyResult<IdfMode> {
    Ok(match s.extract::<&str>() {
        Ok("unary") => IdfMode::Unary,
        Ok("base") => IdfMode::Base,
        Ok("smooth") => IdfMode::Smooth,
        Ok("prob") => IdfMode::Prob,
        Ok("bm25") => IdfMode::Bm25,
        Ok("bm25_robertson") => IdfMode::Bm25Robertson,
        _ => {
            return Err(PyValueError::new_err(format!(
                "idf_mode must be one of ('unary', 'base', 'smooth', 'prob', 'bm25', \
                 'bm25_robertson'), got {}",
                s.repr()?
            )));
        }
    })
}

fn curve(shape: &Bound<PyAny>, scale: f64, exponent: Option<f64>) -> PyResult<prep::Decay> {
    let decay = match shape.extract::<&str>() {
        Ok("power") => return prep::Decay::power(scale, exponent.unwrap_or(1.0)).map_err(to_py),
        Ok("exponential") => prep::Decay::exponential,
        Ok("linear") => prep::Decay::linear,
        Ok("step") => prep::Decay::step,
        _ => {
            return Err(PyValueError::new_err(format!(
                "shape must be one of ('exponential', 'power', 'linear', 'step'), got {}",
                shape.repr()?
            )));
        }
    };
    if exponent.is_some() {
        return Err(PyValueError::new_err(format!(
            "exponent applies to shape='power' only, got shape={}",
            shape.repr()?
        )));
    }
    decay(scale).map_err(to_py)
}

/// `preprocessing::time_decay`: ages from each user's latest event with
/// `users` (ids), else from `reference`.
#[pyfunction]
#[pyo3(signature = (*, timestamps, reference, users, shape, scale, exponent))]
pub fn time_decay<'py>(
    py: Python<'py>,
    timestamps: PyReadonlyArray1<'py, f64>,
    reference: f64,
    users: Option<Bound<'py, PyAny>>,
    shape: Bound<'py, PyAny>,
    scale: f64,
    exponent: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let curve = curve(&shape, scale, exponent)?;
    let t = timestamps.as_slice()?;
    let users = users.as_ref().map(IndexArr::new).transpose()?;
    let reference = match &users {
        Some(users) => prep::ReferenceTime::user_latest(users.slice()?),
        None => prep::ReferenceTime::at(reference),
    };
    let w = py
        .detach(|| with_pool(0, || prep::time_decay(t, reference, &curve)))
        .map_err(to_py)?;
    Ok(w.into_pyarray(py))
}

/// `preprocessing::rank_decay`.
#[pyfunction]
#[pyo3(signature = (*, users, timestamps, shape, scale, exponent))]
pub fn rank_decay<'py>(
    py: Python<'py>,
    users: Option<Bound<'py, PyAny>>,
    timestamps: Option<PyReadonlyArray1<'py, f64>>,
    shape: Bound<'py, PyAny>,
    scale: f64,
    exponent: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let curve = curve(&shape, scale, exponent)?;
    let users = users.as_ref().map(IndexArr::new).transpose()?;
    let users = users.as_ref().map(|u| u.slice()).transpose()?;
    let timestamps = timestamps.as_ref().map(|t| t.as_slice()).transpose()?;
    let events = prep::Events {
        users,
        timestamps: timestamps.map(Into::into),
    };
    let w = py
        .detach(|| with_pool(0, || prep::rank_decay(&events, &curve)))
        .map_err(to_py)?;
    Ok(w.into_pyarray(py))
}
