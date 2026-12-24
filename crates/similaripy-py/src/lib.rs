//! Python bindings of the Rust core (`similaripy._core`). `similaripy/_s_plus.py`
//! checks the arguments' types and calls `similarity` (`similarity.rs`: value
//! checks, canonical copies, the S-Plus driver); `similaripy/serving.py` builds the serving
//! model (`serve.rs`).

mod normalize;
mod progress;
mod serve;
mod similarity;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use progress::ProgressBar;
use similaripy_core::Error;
use similaripy_core::preprocessing::{self as prep, Duplicates, HistoryLists, Interactions};
use similarity::{IndexArr, Input, SparseArg};

/// A core error as Python raises it: the message alone, without `Display`'s
/// prefix (ValueError says that).
pub(crate) fn to_py(e: Error) -> PyErr {
    match e {
        Error::InvalidInput(m) | Error::InvalidModel(m) => PyValueError::new_err(m),
        // FileNotFoundError, FileExistsError, ... as Python's own
        Error::Io(kind, msg) => std::io::Error::new(kind, msg).into(),
        e => PyValueError::new_err(e.to_string()),
    }
}

thread_local! {
    /// `num_threads = n > 0`: one pool per calling thread, rebuilt when n changes.
    /// Concurrent callers each get their own team, as with OpenMP. Tagged with
    /// the process that built it (see `with_pool`).
    static POOL: RefCell<Option<(u32, usize, Arc<ThreadPool>)>> = const { RefCell::new(None) };
}

/// The process that imported the module: any other pid is a forked child.
static MODULE_PID: AtomicU32 = AtomicU32::new(0);

/// A forked child's stand-in for the global pool: one per process, shared
/// by its threads as the global pool is. Never touched by the importing
/// process, so it's unlocked at the fork that makes a child.
static FORK_POOL: Mutex<Option<(u32, Arc<ThreadPool>)>> = Mutex::new(None);

/// Built outside the lock, which is only held for a lookup or an insert.
fn fork_pool(pid: u32) -> Result<Arc<ThreadPool>, Error> {
    let lock = || FORK_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((p, pool)) = lock().as_ref()
        && *p == pid
    {
        return Ok(pool.clone());
    }
    // num_threads(0): rayon's rule for the global pool (RAYON_NUM_THREADS, else the cores)
    let pool = ThreadPoolBuilder::new()
        .num_threads(0)
        .build()
        .map_err(|e| Error::InvalidInput(e.to_string()))?;
    let mut cached = lock();
    match cached.as_ref() {
        Some((p, other)) if *p == pid => return Ok(other.clone()), // another thread won
        Some(_) => std::mem::forget(cached.take()), // a fork of a fork: as in `cached_pool`
        None => {}
    }
    Ok(cached.insert((pid, Arc::new(pool))).1.clone())
}

fn cached_pool(n: usize, pid: u32) -> Result<Arc<ThreadPool>, Error> {
    POOL.with_borrow_mut(|cached| {
        match cached.as_ref() {
            Some((p, m, pool)) if *p == pid && *m == n => return Ok(pool.clone()),
            // Built by the parent before a fork: its workers stayed there. Leaked,
            // not dropped: dropping wakes the (missing) workers through locks
            // that may have been held at the fork.
            Some((p, ..)) if *p != pid => std::mem::forget(cached.take()),
            _ => {}
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        Ok(cached.insert((pid, n, Arc::new(pool))).2.clone())
    })
}

/// Runs `f` on the global rayon pool (`num_threads = 0`) or on the calling
/// thread's cached pool of `num_threads` workers. Every binding that may run
/// rayon work goes through here.
///
/// Fork safety: `fork()` copies a pool's bookkeeping but not its worker
/// threads, so work sent to a pool started before the fork waits forever.
/// In a forked child (a pid other than the importing process's) the global
/// pool, possibly started by the parent (any rayon call starts it), is
/// replaced by one pool of the same size per process (`FORK_POOL`), and a
/// cached pool built by the parent is rebuilt. One `getpid` per call.
pub(crate) fn with_pool<R>(
    num_threads: usize,
    f: impl FnOnce() -> Result<R, Error> + Send,
) -> Result<R, Error>
where
    R: Send,
{
    let pid = std::process::id();
    match num_threads {
        0 if pid == MODULE_PID.load(Ordering::Relaxed) => f(),
        0 => fork_pool(pid)?.install(f),
        n => cached_pool(n, pid)?.install(f),
    }
}

/// `preprocessing::interactions_to_urm`: (indptr, indices, data float32,
/// user_ids, item_ids).
#[pyfunction]
#[pyo3(signature = (*, users, items, values, timestamps, duplicates))]
#[allow(clippy::type_complexity)]
fn interactions_to_urm<'py>(
    py: Python<'py>,
    users: Bound<'py, PyAny>,
    items: Bound<'py, PyAny>,
    values: Option<PyReadonlyArray1<'py, f64>>,
    timestamps: Option<PyReadonlyArray1<'py, f64>>,
    duplicates: Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let duplicates = match duplicates.extract::<&str>() {
        Ok("sum") => Duplicates::Sum,
        Ok("first") => Duplicates::First,
        Ok("last") => Duplicates::Last,
        _ => {
            return Err(PyValueError::new_err(format!(
                "duplicates must be 'sum', 'first' or 'last', got {}",
                duplicates.repr()?
            )));
        }
    };
    let (users, items) = (IndexArr::new(&users)?, IndexArr::new(&items)?);
    let mut log = Interactions::new(users.slice()?, items.slice()?);
    if let Some(v) = &values {
        log = log.values(v.as_slice()?);
    }
    if let Some(t) = &timestamps {
        log = log.timestamps(t.as_slice()?);
    }
    let (urm, user_ids, item_ids) = py
        .detach(|| with_pool(0, || prep::interactions_to_urm(&log, duplicates)))
        .map_err(to_py)?;
    let (indptr, indices, data) = similarity::arrays(py, urm);
    Ok((
        indptr,
        indices,
        data,
        user_ids.into_pyarray(py),
        item_ids.into_pyarray(py),
    ))
}

/// A `HistoryLists` as (offsets int64, ids int64, weights float32), no copy.
type HistoryArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
);

fn history_arrays(py: Python<'_>, h: HistoryLists) -> HistoryArrays<'_> {
    let (offsets, ids, weights) = h.into_parts();
    (
        offsets.into_pyarray(py),
        ids.into_pyarray(py),
        weights.into_pyarray(py),
    )
}

/// `preprocessing::interactions_to_histories`: (user_ids, histories).
#[pyfunction]
#[pyo3(signature = (*, users, items, weights))]
fn interactions_to_histories<'py>(
    py: Python<'py>,
    users: Bound<'py, PyAny>,
    items: Bound<'py, PyAny>,
    weights: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, HistoryArrays<'py>)> {
    let (users, items) = (IndexArr::new(&users)?, IndexArr::new(&items)?);
    let (users, items) = (users.slice()?, items.slice()?);
    let weights = weights.as_ref().map(|w| w.as_slice()).transpose()?;
    let (user_ids, h) = py
        .detach(|| with_pool(0, || prep::interactions_to_histories(users, items, weights)))
        .map_err(to_py)?;
    Ok((user_ids.into_pyarray(py), history_arrays(py, h)))
}

/// `preprocessing::urm_to_histories`.
#[pyfunction]
#[pyo3(signature = (*, urm, item_ids))]
fn urm_to_histories<'py>(
    py: Python<'py>,
    urm: SparseArg<'py>,
    item_ids: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<HistoryArrays<'py>> {
    let urm = Input::from_arg(&urm)?;
    let urm = urm.sparse()?;
    let item_ids = item_ids.as_ref().map(|i| i.as_slice()).transpose()?;
    let h = py
        .detach(|| with_pool(0, || prep::urm_to_histories(urm, item_ids)))
        .map_err(to_py)?;
    Ok(history_arrays(py, h))
}

/// `block_size='auto'` of the similarity functions over `n_cols` output
/// columns on `num_threads` threads (0 = the rayon global pool), `col_bytes`
/// hot bytes per column; 0 = no blocking. See `similaripy_core::BlockSize::Auto`.
#[pyfunction]
#[pyo3(signature = (n_cols, num_threads, col_bytes = 4))]
fn auto_block_size(n_cols: usize, num_threads: usize, col_bytes: usize) -> usize {
    let threads = if num_threads == 0 {
        rayon::current_num_threads()
    } else {
        num_threads
    };
    similaripy_core::auto_block_size(n_cols, threads, col_bytes)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    MODULE_PID.store(std::process::id(), Ordering::Relaxed);
    m.add("DEFAULT_BLOCK_SIZE", similaripy_core::DEFAULT_BLOCK_SIZE)?;
    // The serving defaults (k, exclude_history, sorted): the Python signatures'
    // literals are checked against them (tests/test_serve.py).
    let d = similaripy_core::serving::RecommendOptions::default();
    m.add("REQUEST_DEFAULTS", (d.k, d.exclude_history, d.sorted))?;
    m.add_function(wrap_pyfunction!(similarity::similarity, m)?)?;
    m.add_function(wrap_pyfunction!(similarity::preset, m)?)?;
    m.add_function(wrap_pyfunction!(normalize::binarize, m)?)?;
    m.add_function(wrap_pyfunction!(auto_block_size, m)?)?;
    m.add_class::<serve::PyModel>()?;
    m.add_function(wrap_pyfunction!(similarity::canonical, m)?)?;
    m.add_class::<ProgressBar>()?;
    m.add_function(wrap_pyfunction!(interactions_to_urm, m)?)?;
    m.add_function(wrap_pyfunction!(interactions_to_histories, m)?)?;
    m.add_function(wrap_pyfunction!(urm_to_histories, m)?)?;
    m.add_function(wrap_pyfunction!(normalize::normalize, m)?)?;
    m.add_function(wrap_pyfunction!(normalize::tfidf, m)?)?;
    m.add_function(wrap_pyfunction!(normalize::time_decay, m)?)?;
    m.add_function(wrap_pyfunction!(normalize::rank_decay, m)?)?;
    m.add_function(wrap_pyfunction!(normalize::bm25plus, m)?)
}
