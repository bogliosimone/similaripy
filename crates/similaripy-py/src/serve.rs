//! Serving bindings: `ServeModel` is the core's `SparseKnn` (model, named
//! views, block size), its numpy conversions and its pickles. The build reads
//! the caller's S arrays in place (the core makes them canonical during its
//! one copy). Each call copies the ids in, runs pure Rust without the GIL and
//! moves the results out. `similaripy/serving.py` wraps it as `SparseKNN`.

use std::path::PathBuf;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use similaripy_core::BlockSize;
use similaripy_core::preprocessing::Sparse;
use similaripy_core::serving::{
    BatchRequest, Build, Change, Entry, History, Layout, Lists, Model, Modified, RecommendOptions,
    Record, ScoreBatchRequest, SparseKnn, View, ViewKind, ViewUpdate, recommend_batch, score_batch,
};

use crate::{to_py, with_pool};

type Arr<'py, T> = Bound<'py, PyArray1<T>>;

/// 'auto', None (no blocking) or an int > 0, as the similarity functions'.
pub(crate) fn block_size(v: &Bound<'_, PyAny>) -> PyResult<BlockSize> {
    if v.is_none() {
        return Ok(BlockSize::Off);
    }
    if v.extract::<&str>().is_ok_and(|s| s == "auto") {
        return Ok(BlockSize::Auto);
    }
    match v.extract::<usize>() {
        Ok(n) if n > 0 && !v.is_instance_of::<pyo3::types::PyBool>() => {
            Ok(BlockSize::Size(n.try_into().expect("n > 0")))
        }
        _ => Err(PyValueError::new_err(format!(
            "block_size must be 'auto', None (no blocking) or an integer > 0, got {}",
            v.repr()?
        ))),
    }
}

/// 'auto', 'clustered', 'popularity' or 'original'.
fn layout(v: &str) -> PyResult<Layout> {
    Ok(match v {
        "auto" => Layout::Auto,
        "clustered" => Layout::Clustered,
        "popularity" => Layout::Popularity,
        "original" => Layout::Original,
        _ => {
            return Err(PyValueError::new_err(format!(
                "layout must be 'auto', 'clustered', 'popularity' or 'original', got {v:?}"
            )));
        }
    })
}

fn block_size_py(py: Python<'_>, b: BlockSize) -> PyResult<Py<PyAny>> {
    Ok(match b {
        BlockSize::Auto => "auto".into_pyobject(py)?.into_any().unbind(),
        BlockSize::Off => py.None(),
        BlockSize::Size(n) => n.get().into_pyobject(py)?.into_any().unbind(),
    })
}

type Ids<'py> = Option<PyReadonlyArray1<'py, i64>>;

/// View names of a request.
type Names = Option<Vec<String>>;

/// The names as the core takes them; None = no views.
fn names(views: &Names) -> Vec<&str> {
    views.iter().flatten().map(String::as_str).collect()
}

/// A view record as a dict: name, kind, version, modified (text), known,
/// allowed.
fn record<'py>(py: Python<'py>, r: &Record) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &r.name)?;
    d.set_item("kind", r.kind.as_str())?;
    d.set_item("version", r.version)?;
    d.set_item("modified", r.modified.to_string())?;
    d.set_item("known", r.known)?;
    d.set_item("allowed", r.allowed)?;
    Ok(d)
}

/// A change's answer: the record plus the call's `given` and `unknown`.
fn change<'py>(py: Python<'py>, c: &Change) -> PyResult<Bound<'py, PyDict>> {
    let d = record(py, &c.record)?;
    d.set_item("given", c.given)?;
    d.set_item("unknown", c.unknown)?;
    Ok(d)
}

/// A pickled view: (name, kind, version, modified in µs, mask words).
type PickledView<'py> = (String, String, u64, u64, PyReadonlyArray1<'py, u64>);

fn slice<'a, T: numpy::Element>(
    a: &'a Option<PyReadonlyArray1<'_, T>>,
) -> PyResult<Option<&'a [T]>> {
    Ok(a.as_ref().map(|a| a.as_slice()).transpose()?)
}

#[pyclass(frozen, name = "ServeModel", module = "similaripy._core")]
pub struct PyModel(SparseKnn);

#[pymethods]
impl PyModel {
    /// S (n × n CSR over the original ids, any rows: read in place, never
    /// changed), `ids` (external id per original id, None = column
    /// indices) and `candidate_ids` (None = all: S trimmed to them first,
    /// then ordered; unknown ids ignored), in `layout`: `SparseKnn::new`.
    #[new]
    #[pyo3(signature = (*, indptr, indices, data, n, ids, candidate_ids, layout, block_size, num_threads))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i32>,
        data: PyReadonlyArray1<'_, f32>,
        n: usize,
        ids: Option<PyReadonlyArray1<'_, i64>>,
        candidate_ids: Option<PyReadonlyArray1<'_, i64>>,
        layout: &str,
        block_size: &Bound<'_, PyAny>,
        num_threads: usize,
    ) -> PyResult<Self> {
        let layout = self::layout(layout)?; // first: Python's error order
        let block = self::block_size(block_size)?;
        let (indptr, indices, data) = (indptr.as_slice()?, indices.as_slice()?, data.as_slice()?);
        let build = Build {
            ids: slice(&ids)?,
            candidate_ids: slice(&candidate_ids)?,
            layout,
        };
        py.detach(|| {
            let s = Sparse::csr((n, n), indptr, indices, data);
            with_pool(num_threads, || SparseKnn::new(s, &build)).map(|m| Self(m.block_size(block)))
        })
        .map_err(to_py)
    }

    /// The inverse of `parts` (unpickling), checked as a build's output, the
    /// views each in the state given.
    #[staticmethod]
    #[pyo3(signature = (indptr, indices, data, new_to_old, n_cols, ext, block_size, views))]
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        py: Python<'_>,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i32>,
        data: PyReadonlyArray1<'_, f32>,
        new_to_old: PyReadonlyArray1<'_, i32>,
        n_cols: usize,
        ext: Option<PyReadonlyArray1<'_, i64>>,
        block_size: &Bound<'_, PyAny>,
        views: Vec<PickledView<'_>>,
    ) -> PyResult<Self> {
        let block = self::block_size(block_size)?;
        let (indices, data) = (indices.as_slice()?, data.as_slice()?);
        if indices.len() != data.len() {
            return Err(PyValueError::new_err("indices and data differ in length"));
        }
        // Python keeps S as two arrays (pickles stay plain numpy); the model
        // holds them interleaved.
        let pairs = indices
            .iter()
            .zip(data)
            .map(|(&col, &val)| Entry { col, val })
            .collect();
        let (indptr, new_to_old) = (indptr.as_slice()?.to_vec(), new_to_old.as_slice()?.to_vec());
        let ext = ext.map(|e| e.as_slice().map(<[i64]>::to_vec)).transpose()?;
        let views = views
            .into_iter()
            .map(|(name, kind, version, modified, bits)| {
                Ok((name, kind, version, modified, bits.as_slice()?.to_vec()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            let m = with_pool(0, || {
                Model::from_parts(indptr, pairs, new_to_old, n_cols, ext)
            })
            .map(|m| SparseKnn::from_model(m).block_size(block))?;
            let table = m.engine().1;
            let views = views
                .into_iter()
                .map(|(name, kind, version, modified, bits)| {
                    let mask = table.mask_of_bits(kind.parse::<ViewKind>()?, bits)?;
                    Ok((
                        name,
                        View::new(mask, version, Modified::from_micros(modified)?),
                    ))
                })
                .collect::<Result<Vec<_>, similaripy_core::Error>>()?;
            table.install(views)?;
            Ok(Self(m))
        })
        .map_err(|e: similaripy_core::Error| to_py(e))
    }

    /// `SparseKnn::save_model`, `written_by` this package.
    fn save(&self, py: Python<'_>, path: PathBuf, written_by: &str) -> PyResult<()> {
        py.detach(|| self.0.engine().0.save(&path, written_by))
            .map_err(to_py)
    }

    /// `SparseKnn::load_model` / `load_model_mapped`; `block_size` as `new`'s.
    #[staticmethod]
    fn load(
        py: Python<'_>,
        path: PathBuf,
        mmap: bool,
        block_size: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let block = self::block_size(block_size)?;
        let load = || match mmap {
            // SAFETY: `load_model(mmap=True)`'s documented contract: the
            // files must not change while the model is alive.
            true => unsafe { SparseKnn::load_model_mapped(&path) },
            false => SparseKnn::load_model(&path),
        };
        py.detach(|| with_pool(0, load).map(|m| Self(m.block_size(block))))
            .map_err(to_py)
    }

    /// The model's ids (`SparseKnn::n_ids`).
    #[getter]
    fn n_cols(&self) -> usize {
        self.0.n_ids()
    }

    /// Items with similarities: those that can be recommended (the
    /// benchmark harness and the repr report it).
    #[getter]
    fn n_active(&self) -> usize {
        self.0.n_recommendable()
    }

    /// Entries of S kept in the model.
    #[getter]
    fn nnz(&self) -> usize {
        self.0.engine().0.parts().pairs.len()
    }

    /// As given: 'auto', None or an int.
    #[getter]
    fn block_size(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        block_size_py(py, self.0.engine().2)
    }

    /// A copy of the external id per item; None: the ids are column indices.
    fn item_ids<'py>(&self, py: Python<'py>) -> Option<Arr<'py, i64>> {
        self.0.ids().map(|e| PyArray1::from_slice(py, e))
    }

    /// Creates or replaces view `name` (`SparseKnn::set_view`): the record plus
    /// `given` / `unknown`.
    #[pyo3(signature = (name, ids, *, kind))]
    fn set_view<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        ids: PyReadonlyArray1<'_, i64>,
        kind: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ids = ids.as_slice()?;
        let c = py
            .detach(|| self.0.set_view(name, ids, kind.parse::<ViewKind>()?))
            .map_err(to_py)?;
        change(py, &c)
    }

    /// Adds and removes ids of view `name` in one change (`SparseKnn::update_view`).
    #[pyo3(signature = (name, *, add, remove))]
    fn update_view<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        add: Ids<'_>,
        remove: Ids<'_>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let update = ViewUpdate {
            add: slice(&add)?.unwrap_or(&[]),
            remove: slice(&remove)?.unwrap_or(&[]),
        };
        let c = py
            .detach(|| self.0.update_view(name, &update))
            .map_err(to_py)?;
        change(py, &c)
    }

    fn delete_view(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        py.detach(|| self.0.delete_view(name)).map_err(to_py)
    }

    /// View `name`'s (kind, ids the model knows, ascending).
    fn get_view<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<(&'static str, Arr<'py, i64>)> {
        let (ids, kind) = py.detach(|| self.0.get_view(name)).map_err(to_py)?;
        Ok((kind.as_str(), ids.into_pyarray(py)))
    }

    /// Every view's record, by name.
    fn list_views<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.0.list_views().iter().map(|r| record(py, r)).collect()
    }

    #[pyo3(signature = (ids, weights, *, k, exclude_history, include_ids, exclude_ids, views=None, sorted))]
    #[allow(clippy::too_many_arguments)]
    fn recommend<'py>(
        &self,
        py: Python<'py>,
        ids: PyReadonlyArray1<'_, i64>,
        weights: Option<PyReadonlyArray1<'_, f32>>,
        k: usize,
        exclude_history: bool,
        include_ids: Ids<'_>,
        exclude_ids: Ids<'_>,
        views: Names,
        sorted: bool,
    ) -> PyResult<(Arr<'py, i64>, Arr<'py, f32>)> {
        let history = History {
            ids: ids.as_slice()?,
            weights: slice(&weights)?,
        };
        let o = RecommendOptions {
            k,
            exclude_history,
            include_ids: slice(&include_ids)?,
            exclude_ids: slice(&exclude_ids)?,
            views: &names(&views),
            sorted,
        };
        let (out_ids, out_scores) = py.detach(|| self.0.recommend(history, &o)).map_err(to_py)?;
        Ok((out_ids.into_pyarray(py), out_scores.into_pyarray(py)))
    }

    /// One history per user, flat (`offsets` into `ids` / `weights`);
    /// `include_ids` / `exclude_ids` for every user. Returns (offsets, ids, scores),
    /// one list per user.
    #[pyo3(signature = (
        offsets, ids, weights, include_ids, exclude_ids, *, k, exclude_history, views=None, sorted, num_threads
    ))]
    #[allow(clippy::too_many_arguments)]
    fn batch<'py>(
        &self,
        py: Python<'py>,
        offsets: PyReadonlyArray1<'_, i64>,
        ids: PyReadonlyArray1<'_, i64>,
        weights: Option<PyReadonlyArray1<'_, f32>>,
        include_ids: Ids<'_>,
        exclude_ids: Ids<'_>,
        k: usize,
        exclude_history: bool,
        views: Names,
        sorted: bool,
        num_threads: usize,
    ) -> PyResult<(Arr<'py, i64>, Arr<'py, i64>, Arr<'py, f32>)> {
        // Read before the wait for a pool: the views as they are when the
        // call starts (`SparseKnn`'s own batches would read them inside it).
        let (model, table, block_size) = self.0.engine();
        let now = table.load_full();
        let b = BatchRequest {
            views: &now.models(&names(&views)).map_err(to_py)?,
            histories: Lists {
                offsets: offsets.as_slice()?,
                ids: ids.as_slice()?,
            },
            weights: slice(&weights)?,
            k,
            exclude_history,
            include_ids: slice(&include_ids)?,
            exclude_ids: slice(&exclude_ids)?,
            sorted,
        };
        let r = py
            .detach(|| with_pool(num_threads, || recommend_batch(model, block_size, &b)))
            .map_err(to_py)?;
        Ok((
            r.offsets.into_pyarray(py),
            r.ids.into_pyarray(py),
            r.scores.into_pyarray(py),
        ))
    }

    /// The scores of `items` for one history, aligned with `items`.
    #[pyo3(signature = (ids, weights, items, *, views=None))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        ids: PyReadonlyArray1<'_, i64>,
        weights: Option<PyReadonlyArray1<'_, f32>>,
        items: PyReadonlyArray1<'_, i64>,
        views: Names,
    ) -> PyResult<Arr<'py, f32>> {
        let history = History {
            ids: ids.as_slice()?,
            weights: slice(&weights)?,
        };
        let (items, views) = (items.as_slice()?, names(&views));
        let out = py
            .detach(|| self.0.score(history, items, &views))
            .map_err(to_py)?;
        Ok(out.into_pyarray(py))
    }

    /// One history and one item list per user, flat as `batch`'s; the scores
    /// flat, aligned with `item_ids`.
    #[pyo3(signature = (offsets, ids, weights, item_offsets, item_ids, *, views=None, num_threads))]
    #[allow(clippy::too_many_arguments)]
    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        offsets: PyReadonlyArray1<'_, i64>,
        ids: PyReadonlyArray1<'_, i64>,
        weights: Option<PyReadonlyArray1<'_, f32>>,
        item_offsets: PyReadonlyArray1<'_, i64>,
        item_ids: PyReadonlyArray1<'_, i64>,
        views: Names,
        num_threads: usize,
    ) -> PyResult<Arr<'py, f32>> {
        let (model, table, block_size) = self.0.engine();
        let now = table.load_full(); // before the pool, as `batch`
        let b = ScoreBatchRequest {
            views: &now.models(&names(&views)).map_err(to_py)?,
            histories: Lists {
                offsets: offsets.as_slice()?,
                ids: ids.as_slice()?,
            },
            weights: slice(&weights)?,
            ids: Lists {
                offsets: item_offsets.as_slice()?,
                ids: item_ids.as_slice()?,
            },
        };
        let out = py
            .detach(|| with_pool(num_threads, || score_batch(model, block_size, &b)))
            .map_err(to_py)?;
        Ok(out.into_pyarray(py))
    }

    /// Copies of what the model is made of (pickling), the arguments of
    /// `from_parts`: (indptr, indices, data, new_to_old, n_cols, ext or None,
    /// block_size as given, views), S in internal ids; the views from one
    /// picture, each (name, kind, version, modified in µs, mask words).
    #[allow(clippy::type_complexity)]
    fn parts<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Arr<'py, i64>,
        Arr<'py, i32>,
        Arr<'py, f32>,
        Arr<'py, i32>,
        usize,
        Option<Arr<'py, i64>>,
        Py<PyAny>,
        Vec<(String, &'static str, u64, u64, Arr<'py, u64>)>,
    )> {
        let (model, table, block_size) = self.0.engine();
        let p = model.parts();
        let views = table
            .load_full()
            .iter()
            .map(|(name, v)| {
                let r = v.record(name);
                let bits = PyArray1::from_slice(py, v.bits());
                (
                    r.name,
                    r.kind.as_str(),
                    r.version,
                    r.modified.micros(),
                    bits,
                )
            })
            .collect();
        Ok((
            PyArray1::from_slice(py, p.indptr),
            PyArray1::from_iter(py, p.pairs.iter().map(|e| e.col)),
            PyArray1::from_iter(py, p.pairs.iter().map(|e| e.val)),
            PyArray1::from_slice(py, p.new_to_old),
            p.n_cols,
            p.ext.map(|e| PyArray1::from_slice(py, e)),
            block_size_py(py, block_size)?,
            views,
        ))
    }
}
