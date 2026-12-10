//! SimilariPy core: top-K sparse similarity kernels in pure Rust.

mod block;
mod csr;
mod kernel;
mod normalize;
mod prep;
mod serve;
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
pub use csr::CsrView;

/// Matrices in: a caller's CSR / CSC / COO arrays copied once into a
/// canonical float32 CSR; interaction logs grouped into one; event decay
/// weights.
pub mod preprocessing {
    pub use crate::normalize::{Decay, Shape, UserAge, user_ages};
    pub use crate::prep::{Csr, Duplicates, Sparse, canonical, group_interactions};
}

/// Normalizations of a CSR's values, in place (rows or columns).
pub mod normalization {
    pub use crate::normalize::{Axis, IdfMode, Norm, TfMode, bm25plus, normalize, tfidf};
}

/// Serving: top-K items for a history from an item-item model, named views,
/// batches, saved models.
pub mod serving {
    /// The server's views store format (moves to the server crate).
    #[doc(hidden)]
    pub use crate::serve::view_file::ViewFile;
    pub use crate::serve::view_file::valid_name;
    /// Views restored in a given state (pickles, the server's views store).
    #[doc(hidden)]
    pub use crate::serve::views::Mask;
    pub use crate::serve::views::{Change, Kind, Modified, Record, View, ViewTable, Views};
    pub use crate::serve::{
        BatchRequest, FORMAT, Layout, Lists, MAX_VIEWS, Model, Request, ScoreRequest, Stats,
        Worker, recommend, recommend_batch, score, score_batch,
    };
    /// The binding's pickles (`Model::parts` / `from_parts`).
    #[doc(hidden)]
    pub use crate::serve::{Entry, Parts};
}

/// Accumulator block in float32 entries (~1 MB): the smallest block
/// `block_size='auto'` picks, and its size when the L2 cache is unknown
/// (`block::estimate`). The binding's `_core.DEFAULT_BLOCK_SIZE`.
#[doc(hidden)]
pub const DEFAULT_BLOCK_SIZE: usize = 262_144;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    InvalidInput(String),
    /// A file system error (saved models): kind + message with the path.
    Io(std::io::ErrorKind, String),
    /// A serving request or a view change refused: why (a server maps it to
    /// its error code; Python raises `ValueError`) + a message.
    Request(Reason, String),
}

/// Why a serving request or a view change was refused (`Error::Request`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reason {
    /// Weights without one per history id, or not finite.
    Weights,
    /// More than `serving::MAX_VIEWS` views in one request.
    TooManyViews,
    /// No view by that name (a request, an update, a delete, a get).
    UnknownView,
    /// A view name outside the one rule (`serve::view_file::valid_name`).
    ViewName,
    /// A view kind other than include / exclude.
    ViewKind,
    /// A change the view can't take: an update with the same id in `add`
    /// and `remove`, or a view already at the last `version`.
    ViewUpdate,
    /// A view file (`serve::view_file::ViewFile`) that is not one: another
    /// format, a bad header, cut.
    ViewFile,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Error::Io(_, m) | Error::Request(_, m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}
