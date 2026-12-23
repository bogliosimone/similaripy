#![doc = include_str!("../README.md")]
#![warn(missing_docs, missing_debug_implementations)]

mod block;
mod csr;
mod kernel;
mod normalize;
mod prep;
mod serve;
mod setters;
pub mod similarity;
mod store;
mod topk;

// The public API: the modules below plus these root items, each as a list
// (internal files keep their own names; the public ones follow the Python
// package's modules). `#[doc(hidden)]`: the bindings', the server's or the
// tests' own, no promise.

pub use block::BlockSize;
/// The binding's `_core.auto_block_size`.
#[doc(hidden)]
pub use block::auto_block_size;
/// The server's `server.threads` default.
#[doc(hidden)]
pub use block::perf_cores;

/// Matrices in: a caller's CSR / CSC / COO arrays (`Sparse`, never trusted)
/// copied once into a canonical float32 CSR (`Csr`, a result); interaction
/// logs into a user-item matrix or one history per user; event decay weights.
///
/// ```
/// use similaripy_core::preprocessing::{Sparse, canonical};
/// // A 2 x 3 COO with the pair (0, 1) twice: summed, rows sorted by column.
/// let (rows, cols, data) = ([0i32, 0, 1, 0], [2i32, 1, 0, 1], [1.0f64, 2.0, 3.0, 4.0]);
/// let m = canonical(Sparse::coo((2, 3), &rows, &cols, &data))?;
/// assert_eq!(m.indptr(), [0, 2, 3]);
/// assert_eq!(m.indices(), [1, 2, 0]);
/// assert_eq!(m.data(), [6.0, 1.0, 3.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub mod preprocessing {
    pub use crate::normalize::{Decay, Events, Reference, rank_decay, time_decay};
    pub use crate::prep::{
        Csr, Duplicates, HistoryLists, Indices, Interactions, Sparse, Timestamps, Values,
        canonical, interactions_to_histories, interactions_to_urm, urm_to_histories,
    };
}

/// Normalizations: norms and term weightings on rows or columns, and
/// `binarize`. Each copies its input canonical (`preprocessing::canonical`)
/// and returns the result.
///
/// ```
/// use similaripy_core::normalization::{Axis, Norm, normalize};
/// use similaripy_core::preprocessing::Sparse;
/// // The rows of a 2 x 2 CSR scaled to sum 1.
/// let (indptr, indices, data) = ([0i64, 2, 3], [0i32, 1, 1], [1.0f32, 3.0, 5.0]);
/// let m = normalize(Sparse::csr((2, 2), &indptr, &indices, &data), Axis::Rows, Norm::L1)?;
/// assert_eq!(m.data(), [0.25, 0.75, 1.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub mod normalization {
    pub use crate::normalize::{
        Axis, Bm25, IdfMode, Norm, TfMode, Tfidf, binarize, bm25, normalize, tfidf,
    };
}

/// Serving: `SparseKnn`, top-K items for a history from an item-item model,
/// with named views, batches and saved models. Example:
/// [the crate's front page](crate).
pub mod serving {
    /// Views restored in a given state (pickles, the server's views store).
    #[doc(hidden)]
    pub use crate::serve::views::Mask;
    /// The server's check of a view name before it reaches a `ViewTable`.
    #[doc(hidden)]
    pub use crate::serve::views::valid_name;
    pub use crate::serve::views::{Modified, ViewChange, ViewKind, ViewRecord};
    #[doc(hidden)]
    pub use crate::serve::views::{View, ViewTable, Views};
    /// The engine under `SparseKnn`, for the server (a `Worker` per thread,
    /// reused buffers, counters, its own view changes) and the binding's
    /// batches and pickles.
    #[doc(hidden)]
    pub use crate::serve::{
        BatchRequest, FORMAT, Model, Request, ScoreBatchRequest, ScoreRequest, Stats, Worker,
        recommend_batch, score_batch,
    };
    pub use crate::serve::{
        Build, Histories, History, Layout, Lists, MAX_VIEWS, RecommendOptions, ScoredLists, Scores,
        SparseKnn, ViewUpdate,
    };
    /// The binding's pickles (`Model::parts` / `from_parts`).
    #[doc(hidden)]
    pub use crate::serve::{Entry, Parts};
    /// `Worker`'s calls on a thread-local worker, a resolved block:
    /// `SparseKnn`'s single calls, for the server's tests.
    #[doc(hidden)]
    pub use crate::serve::{recommend, score};
}

/// Accumulator block in float32 entries (~1 MB): the smallest block
/// `block_size='auto'` picks, and its size when the L2 cache is unknown
/// (`block::estimate`). The binding's `_core.DEFAULT_BLOCK_SIZE`.
#[doc(hidden)]
pub const DEFAULT_BLOCK_SIZE: usize = 262_144;

/// Every error of the crate: a kind + a message for people. In a service,
/// `Request` is the client's fault, and so is `InvalidInput` where the arrays
/// are the client's (a decay's timestamps, a batch's lists).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// Arguments or arrays that break a documented rule (shapes, ranges,
    /// finite values, the score rules).
    InvalidInput(String),
    /// A saved model that can't be served: corrupted files, not a model, or a
    /// newer format. The message has the path where one file is at fault.
    InvalidModel(String),
    /// A file system error (saved models): kind + message with the path.
    Io(std::io::ErrorKind, String),
    /// A serving request or a view change refused: why (for a server to map
    /// to its own error codes) + a message.
    Request(Reason, String),
}

/// Why a serving request or a view change was refused (`Error::Request`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reason {
    /// Weights without one per history id, or not finite.
    Weights,
    /// More than `serving::MAX_VIEWS` views in one request.
    TooManyViews,
    /// No view by that name (a request, an update, a delete, a get).
    UnknownView,
    /// A view name outside the one rule (`serving::SparseKnn::set_view`).
    ViewName,
    /// A view kind other than include / exclude.
    ViewKind,
    /// A change the view can't take: an update with the same id in `add`
    /// and `remove`, or a view already at the last `version`.
    ViewUpdate,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Error::InvalidModel(m) => write!(f, "invalid model: {m}"),
            Error::Io(_, m) | Error::Request(_, m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}
