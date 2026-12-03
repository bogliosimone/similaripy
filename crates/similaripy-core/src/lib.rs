//! SimilariPy core: top-K sparse similarity kernels in pure Rust.

pub mod block;
pub mod csr;
mod kernel;
pub mod normalize;
pub mod prep;
pub mod serve;
pub mod similarity;
mod store;
mod topk;

pub use csr::{CsrPattern, CsrView};
pub use kernel::{Inputs, Norms, Output, Params, compute};

/// Accumulator block in float32 entries (~1 MB): the smallest block
/// `block_size='auto'` picks, and its size when the L2 cache is unknown
/// (`block::estimate`).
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
    /// More than `serve::MAX_VIEWS` views in one request.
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
