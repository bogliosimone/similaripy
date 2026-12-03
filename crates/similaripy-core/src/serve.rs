//! Serving: the top-K items for one history from a prepared item-item model S.
//!
//! The model is S made canonical and renumbered in one copy: items with
//! neither a row nor a column are dropped, the rest get internal ids in an
//! `ItemOrder` (default: the most popular first, the rest clustered by their
//! most popular neighbour; D115), rows and columns alike, so a history item's
//! internal id is both its row and its column. Columns with entries come
//! first in every order, so the accumulator covers `0..n_active`. A trimmed
//! build (`candidate_items`) drops the other columns first and orders what is
//! left (D116): `n_active` = the candidates with a column.
//!
//! A request: the caller's ids → internal ids (dense gather or hash; unknown
//! ids ignored), history sorted with duplicates merged, the slots of seen and
//! excluded items pre-set to `-inf` (never touched, never drained),
//! `scores = h · S` accumulated, then drained through the masks (the served
//! view's, the request's include bits and its `views`', tested only after the
//! floor reject) into a top-K, best first, internal → caller's ids. A `Worker`
//! (one per serving thread) owns the per-request state and the block size,
//! resolved once; the free functions use the calling thread's implicit one.
//! A batch = the same function per user (rayon, or one worker in turn for a
//! server), its shared include / exclude built once into one masked model,
//! so a user gets the same bits from both. Choices measured in step 4.1
//! (`reports/step4-explore.md` in the planning notes, D64); API D69, A0.
//!
//! Files: `model` (build, the one check, save/load, views), `ids` (id maps),
//! `request` (the worker, one history), `batch` (many histories, shared
//! options), `view_file` (view files: the views store's format, the server's
//! id folder), `views` (named views: the
//! table, lock-free reads, compare-and-swap writes).

mod batch;
mod ids;
mod model;
mod request;
pub mod view_file;
pub mod views;

pub use batch::{
    Batch, BatchRequest, Lists, recommend_batch, recommend_batch_seq, score_batch, score_batch_seq,
};
pub use model::{BlockSize, CLUSTER_HEAD, Core, Entry, FORMAT, ItemOrder, Model, Parts};
pub use request::{MAX_VIEWS, Request, ScoreRequest, Stats, Worker, recommend, score};

use crate::{Error, Reason};

/// No internal id (a dropped item) / an empty hash slot.
const EMPTY: u32 = u32::MAX;

fn invalid<T>(msg: impl std::fmt::Display) -> Result<T, Error> {
    Err(Error::InvalidInput(msg.to_string()))
}

fn refused<T>(why: Reason, msg: impl std::fmt::Display) -> Result<T, Error> {
    Err(Error::Request(why, msg.to_string()))
}

fn words(n: usize) -> usize {
    n.div_ceil(64)
}

/// # Safety
/// `i / 64 < bits.len()`.
#[inline(always)]
unsafe fn bit(bits: &[u64], i: usize) -> bool {
    // SAFETY: caller contract.
    unsafe { (bits.get_unchecked(i / 64) >> (i % 64)) & 1 != 0 }
}
