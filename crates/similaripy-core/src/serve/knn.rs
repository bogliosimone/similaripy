//! `SparseKnn`, Python's `SparseKNN`: a model, its named views and its block
//! size, over the engine of this folder (`Model`, `ViewTable`, `recommend`,
//! `score` and the batches), which the server drives itself.
//!
//! The methods taking `impl Into<..>` only convert, then call a private one
//! that is not generic: compiled here, not in the caller's crate (see
//! `From<&Csr> for Sparse`).

use std::path::Path;

use super::batch::{
    BatchRequest, Lists, ScoreBatchRequest, ScoredLists, Scores, recommend_batch, score_batch,
};
use super::model::{Build, Model};
use super::request::{Request, ScoreRequest, recommend, score};
use super::views::{ViewChange, ViewKind, ViewRecord, ViewTable};
use crate::prep::{HistoryLists, Sparse};
use crate::setters::setters;
use crate::{BlockSize, Error};

/// The items one user interacted with, your ids: `&ids` where a history is
/// asked for, `History::from(&ids).weights(&weights)` with weights. Ids the
/// model doesn't have are ignored; a duplicate adds its weight. One of a
/// `HistoryLists` (`get`, `iter`) goes in as it is.
#[derive(Clone, Copy, Debug, Default)]
pub struct History<'a> {
    /// The items.
    pub ids: &'a [i64],
    /// One finite weight per id; None = all 1.0.
    pub weights: Option<&'a [f32]>,
}

setters!(History<'a> {} opt { weights: &'a [f32] });

impl<'a> From<&'a [i64]> for History<'a> {
    fn from(ids: &'a [i64]) -> Self {
        Self { ids, weights: None }
    }
}

impl<'a> From<&'a Vec<i64>> for History<'a> {
    fn from(ids: &'a Vec<i64>) -> Self {
        Self::from(&ids[..])
    }
}

impl<'a, const N: usize> From<&'a [i64; N]> for History<'a> {
    fn from(ids: &'a [i64; N]) -> Self {
        Self::from(&ids[..])
    }
}

/// The ids and their weights: a user's of a `HistoryLists`.
impl<'a> From<(&'a [i64], &'a [f32])> for History<'a> {
    fn from((ids, weights): (&'a [i64], &'a [f32])) -> Self {
        Self::from(ids).weights(weights)
    }
}

/// One history per user, flat: a `Lists` where histories are asked for,
/// `Histories::from(lists).weights(&weights)` with weights, or a
/// `&HistoryLists` (`preprocessing::interactions_to_histories`, or collected
/// from your own lists).
#[derive(Clone, Copy, Debug, Default)]
pub struct Histories<'a> {
    /// Each user's items.
    pub lists: Lists<'a>,
    /// One finite weight per `lists.ids` entry; None = all 1.0.
    pub weights: Option<&'a [f32]>,
}

setters!(Histories<'a> {} opt { weights: &'a [f32] });

impl<'a> From<Lists<'a>> for Histories<'a> {
    fn from(lists: Lists<'a>) -> Self {
        Self {
            lists,
            weights: None,
        }
    }
}

impl<'a> From<&'a HistoryLists> for Histories<'a> {
    fn from(h: &'a HistoryLists) -> Self {
        Self {
            lists: h.into(),
            weights: Some(&h.weights),
        }
    }
}

/// The ids, without their weights: `SparseKnn::score_batch`'s items to score.
impl<'a> From<&'a HistoryLists> for Lists<'a> {
    fn from(h: &'a HistoryLists) -> Self {
        Self {
            offsets: &h.offsets,
            ids: &h.ids,
        }
    }
}

/// The options of [`SparseKnn::recommend`] and [`SparseKnn::recommend_batch`] (there, for
/// every user); the defaults are Python's.
#[derive(Clone, Copy, Debug)]
pub struct RecommendOptions<'a> {
    /// Items returned at most, per user (10).
    pub k: usize,
    /// Never recommend a history item (true).
    pub exclude_history: bool,
    /// Only these items can be recommended; None = all.
    pub include_ids: Option<&'a [i64]>,
    /// Never recommend these items.
    pub exclude_ids: Option<&'a [i64]>,
    /// Names of views (`SparseKnn::set_view`), at most `MAX_VIEWS`: an item
    /// must be allowed by every one. Up to two masks in all (the views and
    /// `include_ids`) cost what one costs; three or more +15..+50% per
    /// request: for a combination served often, set it as one view.
    pub views: &'a [&'a str],
    /// Best first (true); false = the same items in any order (no sort).
    pub sorted: bool,
}

impl Default for RecommendOptions<'_> {
    fn default() -> Self {
        let r = Request::default();
        Self {
            k: r.k,
            exclude_history: r.exclude_history,
            include_ids: None,
            exclude_ids: None,
            views: &[],
            sorted: r.sorted,
        }
    }
}

setters!(RecommendOptions<'a> {
    k: usize,
    exclude_history: bool,
    views: &'a [&'a str],
    sorted: bool,
} opt {
    include_ids: &'a [i64],
    exclude_ids: &'a [i64],
});

/// What `SparseKnn::update_view` changes in a view's list:
/// `ViewUpdate::default().add(&[9]).remove(&[7])`, either one alone too.
#[derive(Clone, Copy, Debug, Default)]
pub struct ViewUpdate<'a> {
    /// Ids to add to the list (for an `Exclude` view: more blocked items).
    pub add: &'a [i64],
    /// Ids to remove from the list.
    pub remove: &'a [i64],
}

setters!(ViewUpdate<'a> { add: &'a [i64], remove: &'a [i64] });

/// Item-KNN recommendations from an item-item similarity matrix S: Python's
/// `SparseKNN`. `score[j] = sum_i w_i * S[i, j]` over the history items `i`;
/// the best `k` items with a positive score, best first. Ids are yours
/// (`Build::ids`) everywhere; ids the model doesn't have are ignored.
///
/// S never changes after the build; the views do, through `&self`: share one
/// `SparseKnn` across threads (an `Arc`). Each call reads the views once, as
/// they are when it starts.
///
/// ```
/// use similaripy_core::preprocessing::Sparse;
/// use similaripy_core::serving::{Build, History, RecommendOptions, SparseKnn, ViewKind};
/// // Item 10's neighbors: item 20 (0.5) and item 30 (0.9).
/// let s = Sparse::coo((3, 3), &[0i32, 0], &[1i32, 2], &[0.5f32, 0.9]);
/// let model = SparseKnn::new(s, &Build::default().ids(&[10, 20, 30]))?;
/// let top5 = RecommendOptions::default().k(5);
/// assert_eq!(model.recommend(&[10], &top5)?, (vec![30, 20], vec![0.9, 0.5]));
/// // One weight per history item
/// let history = History::from(&[10]).weights(&[2.0]);
/// assert_eq!(model.recommend(history, &top5)?.1, [1.8, 1.0]);
///
/// model.set_view("in-stock", &[20], ViewKind::Include)?;
/// assert_eq!(model.recommend(&[10], &top5.views(&["in-stock"]))?.0, [20]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub struct SparseKnn {
    /// No mask: the views are masks over it.
    model: Model,
    views: ViewTable,
    block_size: BlockSize,
    /// `block_size` for single calls. They can't see the other callers, so
    /// `Auto` assumes every core on the L2 busy (usize::MAX clamps to its
    /// cores; D65).
    block: usize,
}

/// Counts, not the arrays.
impl std::fmt::Debug for SparseKnn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseKnn")
            .field("ids", &self.n_ids())
            .field("recommendable", &self.n_recommendable())
            .field("views", &self.views.load().len())
            .field("block_size", &self.block_size)
            .finish()
    }
}

impl SparseKnn {
    /// A model from S (square; `S[i, j]`: what history item `i` adds to item
    /// `j`), as `build` says, with no views.
    ///
    /// Memory: the model's own arrays plus O(items) when S is a `&Csr` or
    /// another CSR of int32 indices and float32 values, read in place. Indices
    /// or values of another type are converted, those arrays only; a CSC or
    /// COO is first copied canonical. Freed before `new` returns.
    ///
    /// # Errors
    ///
    /// S not square, an S `preprocessing::canonical` rejects, a value not
    /// finite, `Build::ids` without one unique id per item.
    pub fn new<'a>(s: impl Into<Sparse<'a>>, build: &Build) -> Result<Self, Error> {
        Model::new(s.into(), build).map(Self::from_model)
    }

    /// `model` (no mask) with no views, block size `Auto`.
    #[doc(hidden)] // the binding's pickles
    pub fn from_model(model: Model) -> Self {
        Self {
            views: ViewTable::new(&model),
            block: 0,
            block_size: BlockSize::Off,
            model,
        }
        .block_size(BlockSize::Auto)
    }

    /// The column block of every request (`Auto` unless set here): speed
    /// only, never the results. Not saved with the model.
    #[must_use]
    pub fn block_size(mut self, block_size: BlockSize) -> Self {
        self.block = block_size.resolve(self.n_recommendable(), usize::MAX);
        self.block_size = block_size;
        self
    }

    /// The top `o.k` items of one history and their scores, best first; fewer
    /// when fewer items score > 0. Each calling thread keeps its score buffer
    /// (up to one f32 per item) for its next call.
    ///
    /// # Errors
    ///
    /// Weights not finite or not one per history id, more than `MAX_VIEWS`
    /// views, no view by that name.
    pub fn recommend<'a>(
        &self,
        history: impl Into<History<'a>>,
        o: &RecommendOptions,
    ) -> Result<(Vec<i64>, Vec<f32>), Error> {
        self.recommend_history(history.into(), o)
    }

    fn recommend_history(
        &self,
        h: History,
        o: &RecommendOptions,
    ) -> Result<(Vec<i64>, Vec<f32>), Error> {
        let now = self.views.load();
        let views = now.models(o.views)?;
        let req = Request {
            history: h.ids,
            weights: h.weights,
            k: o.k,
            exclude_history: o.exclude_history,
            include_ids: o.include_ids,
            exclude_ids: o.exclude_ids,
            sorted: o.sorted,
            views: &views,
        };
        let (mut ids, mut scores) = (Vec::new(), Vec::new());
        recommend(&self.model, self.block, &req, &mut ids, &mut scores)?;
        Ok((ids, scores))
    }

    /// [`recommend`](Self::recommend) for many users, in parallel on the current rayon pool:
    /// user u's answer (`ScoredLists::get`) is the single call's, bit for bit
    /// (unsorted: maybe in another order). One bad history fails the call.
    ///
    /// # Errors
    ///
    /// As [`recommend`](Self::recommend), and `Lists` offsets that don't fit its ids.
    pub fn recommend_batch<'a>(
        &self,
        histories: impl Into<Histories<'a>>,
        o: &RecommendOptions,
    ) -> Result<ScoredLists, Error> {
        self.recommend_histories(histories.into(), o)
    }

    fn recommend_histories(
        &self,
        h: Histories,
        o: &RecommendOptions,
    ) -> Result<ScoredLists, Error> {
        let now = self.views.load_full();
        let views = now.models(o.views)?;
        let b = BatchRequest {
            histories: h.lists,
            weights: h.weights,
            k: o.k,
            exclude_history: o.exclude_history,
            include_ids: o.include_ids,
            exclude_ids: o.exclude_ids,
            sorted: o.sorted,
            views: &views,
        };
        recommend_batch(&self.model, self.block_size, &b)
    }

    /// The scores of `ids` for one history, in their order: `recommend`'s
    /// score of each, bit for bit, with no top-k and no threshold (history
    /// items, zero and negative scores included). 0.0 for an item the model
    /// doesn't have, one outside `Build::candidate_ids`, and one a view in
    /// `views` excludes.
    ///
    /// # Errors
    ///
    /// As [`recommend`](Self::recommend).
    pub fn score<'a>(
        &self,
        history: impl Into<History<'a>>,
        ids: &[i64],
        views: &[&str],
    ) -> Result<Vec<f32>, Error> {
        self.score_history(history.into(), ids, views)
    }

    fn score_history(&self, h: History, ids: &[i64], views: &[&str]) -> Result<Vec<f32>, Error> {
        let now = self.views.load();
        let views = now.models(views)?;
        let req = ScoreRequest {
            history: h.ids,
            weights: h.weights,
            ids,
            views: &views,
        };
        score(&self.model, self.block, &req)
    }

    /// [`score`](Self::score) for many users, in parallel on the current rayon pool: `ids`
    /// has one list per user (a `Lists`, or a `&HistoryLists`: its weights are
    /// not read), and user u's scores (`Scores::get`) are aligned with it.
    ///
    /// # Errors
    ///
    /// As [`recommend_batch`](Self::recommend_batch).
    pub fn score_batch<'a>(
        &self,
        histories: impl Into<Histories<'a>>,
        ids: impl Into<Lists<'a>>,
        views: &[&str],
    ) -> Result<Scores, Error> {
        self.score_histories(histories.into(), ids.into(), views)
    }

    fn score_histories(&self, h: Histories, ids: Lists, views: &[&str]) -> Result<Scores, Error> {
        let now = self.views.load_full();
        let views = now.models(views)?;
        let b = ScoreBatchRequest {
            histories: h.lists,
            weights: h.weights,
            ids,
            views: &views,
        };
        let scores = score_batch(&self.model, self.block_size, &b)?;
        Ok(Scores {
            offsets: ids.offsets.to_vec(),
            scores,
        })
    }

    /// Creates view `name` (1-64 of `a-z 0-9 _ -`), or replaces it whole: a
    /// named list of item ids for later calls. The same kind and ids as now:
    /// no change, the same `version`. Ids the model doesn't have are counted
    /// (`ViewChange::unknown`), not an error.
    ///
    /// # Errors
    ///
    /// A name outside that rule.
    pub fn set_view(&self, name: &str, ids: &[i64], kind: ViewKind) -> Result<ViewChange, Error> {
        self.views.set(name, kind, ids)
    }

    /// Adds ids to and removes ids from view `name`'s list, in one change.
    ///
    /// # Errors
    ///
    /// No such view, an id in both `add` and `remove`.
    pub fn update_view(&self, name: &str, update: &ViewUpdate) -> Result<ViewChange, Error> {
        self.views.update(name, update.add, update.remove)
    }

    /// Removes view `name`. Calls that already started keep it.
    ///
    /// # Errors
    ///
    /// No such view.
    pub fn delete_view(&self, name: &str) -> Result<(), Error> {
        self.views.delete(name)
    }

    /// View `name`'s list, the ids the model has, ascending, and its kind:
    /// what [`set_view`](Self::set_view) takes. For another model, set a view from your own list
    /// instead: an id only the other model has is missing here, so an excluded
    /// item new to it could be recommended.
    ///
    /// # Errors
    ///
    /// No such view.
    pub fn get_view(&self, name: &str) -> Result<(Vec<i64>, ViewKind), Error> {
        self.views.ids(name).map(|(kind, ids)| (ids, kind))
    }

    /// Every view's record, by name.
    pub fn list_views(&self) -> Vec<ViewRecord> {
        self.views.list()
    }

    /// Saves the model in `dir`, missing or empty (a saved model is never
    /// replaced), for [`load_model`](Self::load_model) here or `SparseKNN.load_model` in Python.
    /// The views are not saved: set them after the load, from your own lists
    /// (`get_view` says why).
    ///
    /// # Errors
    ///
    /// `dir` not empty, a file system error (`Error::Io`).
    pub fn save_model(&self, dir: impl AsRef<Path>) -> Result<(), Error> {
        let written_by = concat!("similaripy-core ", env!("CARGO_PKG_VERSION"));
        self.model.save(dir.as_ref(), written_by)
    }

    /// A model saved by [`save_model`](Self::save_model) or by Python, read into memory and
    /// checked. Resource exhaustion is not guarded (a file asking for billions
    /// of items): load files you trust.
    ///
    /// # Errors
    ///
    /// `Error::InvalidModel` on a corrupted file or a newer format; `Error::Io`
    /// on a missing file (a directory that holds no model: its `meta.json`).
    pub fn load_model(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Model::load(dir.as_ref()).map(Self::from_model)
    }

    /// As [`load_model`](Self::load_model), with the files mapped (Python's `mmap=True`): one copy
    /// in the page cache, shared by every process that maps them.
    ///
    /// # Errors
    ///
    /// As [`load_model`](Self::load_model).
    ///
    /// # Safety
    ///
    /// The saved files must not change during this call or while the model is
    /// alive: that is undefined behaviour, the check ran on the old bytes. Save
    /// a new version to a new directory instead.
    pub unsafe fn load_model_mapped(dir: impl AsRef<Path>) -> Result<Self, Error> {
        // SAFETY: the caller's promise, the same.
        unsafe { Model::load_mapped(dir.as_ref()) }.map(Self::from_model)
    }

    /// What it is made of.
    #[doc(hidden)] // the binding's batches, pickles, repr and saved label
    pub fn engine(&self) -> (&Model, &ViewTable, BlockSize) {
        (&self.model, &self.views, self.block_size)
    }

    /// Your id per column of S (`Build::ids`); None: the ids are S's column
    /// indices.
    pub fn ids(&self) -> Option<&[i64]> {
        self.model.ids()
    }

    /// The number of ids: S's columns.
    pub fn n_ids(&self) -> usize {
        self.model.n_ids()
    }

    /// The ids a call can return: those with an entry in their column of S,
    /// after the `Build::candidate_ids` trim; views aside.
    pub fn n_recommendable(&self) -> usize {
        self.model.n_recommendable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speed only, so no result shows it: the block of single calls.
    #[test]
    fn block_size_is_auto_then_as_set() {
        let s = Sparse::coo((3, 3), &[0i32, 0], &[1i32, 2], &[0.5f32, 0.9]);
        let mut m = SparseKnn::new(s, &Build::default()).unwrap();
        assert_eq!(m.block_size, BlockSize::Auto);
        for b in [
            BlockSize::Auto,
            BlockSize::Off,
            BlockSize::Size(2.try_into().unwrap()),
        ] {
            m = m.block_size(b);
            assert_eq!((m.block_size, m.block), (b, b.resolve(2, usize::MAX)));
        }
    }
}
