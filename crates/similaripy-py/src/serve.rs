//! Serving bindings: `ServeModel` owns the core `Model` (Rust buffers, one
//! copy at build, no numpy inside, D63), its named views (`ViewTable`: reads
//! take no lock, changes are compare-and-swap) and its block size, a runtime
//! setting (never saved, W1): resolved once for single calls, once per batch
//! call. The build reads the caller's S arrays in place (the core makes them
//! canonical during its one copy). Each call copies the ids in, runs pure
//! Rust without the GIL and moves the results out. `similaripy/serving.py`
//! wraps it as `SparseKNN`.

use std::path::PathBuf;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use similaripy_core::BlockSize;
use similaripy_core::preprocessing::Sparse;
use similaripy_core::serving::{
    BatchRequest, Build, Entry, Layout, Lists, Model, Request, ScoreBatchRequest, ScoreRequest,
    recommend, recommend_batch, score, score_batch,
};
use similaripy_core::serving::{Change, Modified, Record, View, ViewKind, ViewTable, Views};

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

/// The models of `names` in the picture `views` (both given: a request with
/// views), borrowed for one call; else none (no allocation).
fn models<'a>(views: Option<&'a Views>, names: &Names) -> PyResult<Vec<&'a Model>> {
    let mut out = Vec::new();
    if let (Some(views), Some(names)) = (views, names) {
        views.resolve(names, &mut out).map_err(to_py)?;
    }
    Ok(out)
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
pub struct PyModel {
    /// No mask: the views are masks over it.
    model: Model,
    views: ViewTable,
    /// As given (pickled).
    block_size: BlockSize,
    /// For single calls: they can't see the server's other callers, so
    /// 'auto' assumes every core on the L2 busy (usize::MAX clamps to its
    /// cores; D65).
    block: usize,
}

impl PyModel {
    fn wrap(model: Model, block_size: BlockSize) -> Self {
        let block = block_size.resolve(model.n_recommendable(), usize::MAX);
        Self {
            views: ViewTable::new(&model),
            model,
            block_size,
            block,
        }
    }
}

#[pymethods]
impl PyModel {
    /// S (n × n CSR over the original ids, any rows: read in place, never
    /// changed), `ids` (external id per original id, None = column
    /// indices) and `candidate_ids` (None = all: S trimmed to them first,
    /// then ordered; unknown ids ignored), in `layout`: `Model::new`.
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
            with_pool(num_threads, || Model::new(s, &build)).map(|m| Self::wrap(m, block))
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
            .map(|m| Self::wrap(m, block))?;
            let views = views
                .into_iter()
                .map(|(name, kind, version, modified, bits)| {
                    let mask = m.views.mask_of_bits(kind.parse::<ViewKind>()?, bits)?;
                    Ok((
                        name,
                        View::new(mask, version, Modified::from_micros(modified)?),
                    ))
                })
                .collect::<Result<Vec<_>, similaripy_core::Error>>()?;
            m.views.install(views).map(|()| m)
        })
        .map_err(to_py)
    }

    /// See `Model::save`.
    fn save(&self, py: Python<'_>, path: PathBuf, written_by: &str) -> PyResult<()> {
        py.detach(|| self.model.save(&path, written_by))
            .map_err(to_py)
    }

    /// See `Model::load` / `Model::load_mapped`; `block_size` as `new`'s.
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
            true => unsafe { Model::load_mapped(&path) },
            false => Model::load(&path),
        };
        py.detach(|| with_pool(0, load).map(|m| Self::wrap(m, block)))
            .map_err(to_py)
    }

    /// The model's ids (`Model::n_ids`).
    #[getter]
    fn n_cols(&self) -> usize {
        self.model.n_ids()
    }

    /// Items with similarities: those that can be recommended (the
    /// benchmark harness and the repr report it).
    #[getter]
    fn n_active(&self) -> usize {
        self.model.n_recommendable()
    }

    /// Entries of S kept in the model.
    #[getter]
    fn nnz(&self) -> usize {
        self.model.parts().pairs.len()
    }

    /// As given: 'auto', None or an int.
    #[getter]
    fn block_size(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        block_size_py(py, self.block_size)
    }

    /// A copy of the external id per item; None: the ids are column indices.
    fn item_ids<'py>(&self, py: Python<'py>) -> Option<Arr<'py, i64>> {
        self.model.ids().map(|e| PyArray1::from_slice(py, e))
    }

    /// Creates or replaces view `name` (`ViewTable::set`): the record plus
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
            .detach(|| self.views.set(name, kind.parse::<ViewKind>()?, ids))
            .map_err(to_py)?;
        change(py, &c)
    }

    /// Adds and removes ids of view `name` in one change (`ViewTable::update`).
    #[pyo3(signature = (name, *, add, remove))]
    fn update_view<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        add: Ids<'_>,
        remove: Ids<'_>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (add, remove) = (slice(&add)?.unwrap_or(&[]), slice(&remove)?.unwrap_or(&[]));
        let c = py
            .detach(|| self.views.update(name, add, remove))
            .map_err(to_py)?;
        change(py, &c)
    }

    fn delete_view(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        py.detach(|| self.views.delete(name)).map_err(to_py)
    }

    /// View `name`'s (kind, ids the model knows, ascending).
    fn get_view<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<(&'static str, Arr<'py, i64>)> {
        let (kind, ids) = py.detach(|| self.views.ids(name)).map_err(to_py)?;
        Ok((kind.as_str(), ids.into_pyarray(py)))
    }

    /// Every view's record, by name.
    fn list_views<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.views.list().iter().map(|r| record(py, r)).collect()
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
        // One picture for this request (a pointer load, no lock; none
        // without views), held while the core runs.
        let pic = views.is_some().then(|| self.views.load());
        let views = models(pic.as_deref().map(|p| &**p), &views)?;
        let req = Request {
            ids: ids.as_slice()?,
            weights: slice(&weights)?,
            k,
            exclude_history,
            include_ids: slice(&include_ids)?,
            exclude_ids: slice(&exclude_ids)?,
            sorted,
            views: &views,
        };
        let (model, block) = (&self.model, self.block);
        let (out_ids, out_scores) = py
            .detach(|| {
                let mut out = (Vec::new(), Vec::new());
                recommend(model, block, &req, &mut out.0, &mut out.1).map(|()| out)
            })
            .map_err(to_py)?;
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
        // The views as they are when the batch starts, for every user.
        let pic = views.is_some().then(|| self.views.load_full());
        let views = models(pic.as_deref(), &views)?;
        let b = BatchRequest {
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
            views: &views,
        };
        let (model, block_size) = (&self.model, self.block_size);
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
        let pic = views.is_some().then(|| self.views.load());
        let views = models(pic.as_deref().map(|p| &**p), &views)?;
        let req = ScoreRequest {
            ids: ids.as_slice()?,
            weights: slice(&weights)?,
            items: items.as_slice()?,
            views: &views,
        };
        let (model, block) = (&self.model, self.block);
        let out = py.detach(|| score(model, block, &req)).map_err(to_py)?;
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
        let pic = views.is_some().then(|| self.views.load_full());
        let views = models(pic.as_deref(), &views)?;
        let histories = Lists {
            offsets: offsets.as_slice()?,
            ids: ids.as_slice()?,
        };
        let items = Lists {
            offsets: item_offsets.as_slice()?,
            ids: item_ids.as_slice()?,
        };
        let weights = slice(&weights)?;
        let (model, block_size) = (&self.model, self.block_size);
        let out = py
            .detach(|| {
                with_pool(num_threads, || {
                    score_batch(
                        model,
                        block_size,
                        &ScoreBatchRequest {
                            histories,
                            weights,
                            items,
                            views: &views,
                        },
                    )
                })
            })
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
        let p = self.model.parts();
        let views = self
            .views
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
            block_size_py(py, self.block_size)?,
            views,
        ))
    }
}
