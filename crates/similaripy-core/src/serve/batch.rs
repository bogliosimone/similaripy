//! Many histories with the same options (design-1.0 rule 10): per history
//! its ids and weights (and the items to score); for all of them `k`,
//! `exclude_history`, `include_ids`, `exclude_ids`, `sorted`, `views`. The shared
//! `include_ids` / `exclude_ids` become one masked model of the served one, built
//! once per batch; each history then runs the single-request path on it, so
//! user u's answer equals the single call with the same options, bit for bit
//! (sorted). In parallel (`recommend_batch`, `score_batch`: rayon over users;
//! a server loops the single path on its own thread instead, rule 11).
//! One bad history fails the whole call.

use rayon::prelude::*;

use super::model::Model;
use super::request::{Request, ScoreRequest, Worker, caller_id, check_views, with_worker};
use super::{invalid, refused};
use crate::block::BlockSize;
use crate::{Error, Reason};

/// One list per user, flat: user u's ids are `ids[offsets[u]..offsets[u + 1]]`.
#[derive(Clone, Copy, Debug)]
pub struct Lists<'a> {
    /// n_users + 1 offsets into `ids`, from 0 to `ids.len()`.
    pub offsets: &'a [i64],
    /// Every user's ids, one after another.
    pub ids: &'a [i64],
}

/// No users: `offsets` `[0]`.
impl Default for Lists<'_> {
    fn default() -> Self {
        Self {
            offsets: &[0],
            ids: &[],
        }
    }
}

impl<'a> Lists<'a> {
    fn check(&self, name: &str, users: usize) -> Result<(), Error> {
        if !self.offsets.is_empty() && self.offsets.len() != users + 1 {
            let n = self.offsets.len() - 1;
            return invalid(format!(
                "{name}: one list per user expected ({users}), got {n}"
            ));
        }
        if self.offsets.first() != Some(&0)
            || self.offsets.windows(2).any(|w| w[0] > w[1])
            || self.offsets.last() != Some(&(self.ids.len() as i64))
        {
            return invalid(format!(
                "{name}: offsets must start at 0, never decrease and end at the number of ids"
            ));
        }
        Ok(())
    }

    /// User u's range in `ids` (and in weights aligned with them).
    fn span(&self, u: usize) -> std::ops::Range<usize> {
        self.offsets[u] as usize..self.offsets[u + 1] as usize
    }

    fn get(&self, u: usize) -> &'a [i64] {
        &self.ids[self.span(u)]
    }
}

/// A batch's user count, its histories and their weights checked.
fn users(histories: Lists, weights: Option<&[f32]>) -> Result<usize, Error> {
    let users = histories.offsets.len().saturating_sub(1);
    histories.check("histories", users)?;
    if weights.is_some_and(|w| w.len() != histories.ids.len()) {
        return refused(
            Reason::Weights,
            "weights: one weight per history id expected",
        );
    }
    Ok(users)
}

/// Many histories, each answered as a `Request` with the same options:
/// `weights` aligned with `histories.ids`; `include_ids`, `exclude_ids` and `views`
/// for every user. `Default`: no users, `Request::default()`'s options.
#[derive(Debug)]
pub struct BatchRequest<'a> {
    /// The users' histories.
    pub histories: Lists<'a>,
    /// One finite weight per `histories.ids` entry; None = all 1.0.
    pub weights: Option<&'a [f32]>,
    /// Items per user at most.
    pub k: usize,
    /// Never recommend a user's history items.
    pub exclude_history: bool,
    /// Only these items, for every user (None = all).
    pub include_ids: Option<&'a [i64]>,
    /// Never these items, for every user.
    pub exclude_ids: Option<&'a [i64]>,
    /// Best first; false = any order.
    pub sorted: bool,
    /// More views, for every user (`Request::views`).
    pub views: &'a [&'a Model],
}

impl Default for BatchRequest<'_> {
    fn default() -> Self {
        let r = Request::default();
        Self {
            histories: Lists::default(),
            weights: None,
            k: r.k,
            exclude_history: r.exclude_history,
            include_ids: None,
            exclude_ids: None,
            sorted: r.sorted,
            views: &[],
        }
    }
}

/// Many histories, each scored as a `ScoreRequest`: `weights` aligned with
/// `histories.ids`, user u's items `ids`' list u, `views` for every user.
/// `Default`: no users.
#[derive(Debug, Default)]
pub struct ScoreBatchRequest<'a> {
    /// The users' histories.
    pub histories: Lists<'a>,
    /// One finite weight per `histories.ids` entry; None = all 1.0.
    pub weights: Option<&'a [f32]>,
    /// The items to score, one list per user.
    pub ids: Lists<'a>,
    /// More views, for every user (`Request::views`).
    pub views: &'a [&'a Model],
}

/// `recommend_batch`'s results, one list per user, flat as `Histories`: user
/// u's (`get`) are `ids[offsets[u]..offsets[u + 1]]`, with their `scores`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoredLists {
    offsets: Vec<i64>,
    ids: Vec<i64>,
    scores: Vec<f32>,
}

impl ScoredLists {
    /// The number of users (`ids().len()`: the recommendations).
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// No users.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every user's ids and scores, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&[i64], &[f32])> {
        (0..self.len()).map_while(|u| self.get(u))
    }

    /// User u's ids and scores; None past the last user.
    pub fn get(&self, u: usize) -> Option<(&[i64], &[f32])> {
        let r = *self.offsets.get(u)? as usize..*self.offsets.get(u.checked_add(1)?)? as usize;
        Some((self.ids.get(r.clone())?, self.scores.get(r)?))
    }

    /// n_users + 1 offsets into `ids` and `scores`, from 0 to `ids().len()`.
    pub fn offsets(&self) -> &[i64] {
        &self.offsets
    }

    /// Every user's recommended ids (the caller's), one list after another.
    pub fn ids(&self) -> &[i64] {
        &self.ids
    }

    /// Their scores, aligned with `ids`.
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// `(offsets, ids, scores)`, no copy.
    pub fn into_parts(self) -> (Vec<i64>, Vec<i64>, Vec<f32>) {
        (self.offsets, self.ids, self.scores)
    }
}

/// `score_batch`'s results, one list per user, flat: user u's scores (`get`)
/// are `scores[offsets[u]..offsets[u + 1]]`, aligned with the ids passed.
#[derive(Clone, Debug, PartialEq)]
pub struct Scores {
    pub(super) offsets: Vec<i64>,
    pub(super) scores: Vec<f32>,
}

impl Scores {
    /// The number of users (`scores().len()`: the scores).
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// No users.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every user's scores, in order.
    pub fn iter(&self) -> impl Iterator<Item = &[f32]> {
        (0..self.len()).map_while(|u| self.get(u))
    }

    /// User u's scores; None past the last user.
    pub fn get(&self, u: usize) -> Option<&[f32]> {
        let r = *self.offsets.get(u)? as usize..*self.offsets.get(u.checked_add(1)?)? as usize;
        self.scores.get(r)
    }

    /// n_users + 1 offsets into `scores`, from 0 to `scores().len()`: those of
    /// the ids passed.
    pub fn offsets(&self) -> &[i64] {
        &self.offsets
    }

    /// Every user's scores, one list after another (one flat column).
    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// `(offsets, scores)`, no copy.
    pub fn into_parts(self) -> (Vec<i64>, Vec<f32>) {
        (self.offsets, self.scores)
    }
}

/// Each history through the single-request path on the current rayon pool,
/// the block resolved once for the pool's threads, so user u's results
/// equal `Worker::recommend` of that history with the batch's options bit for bit
/// when sorted (unsorted: the same items and scores, maybe in another order
/// when the blocks differ).
pub fn recommend_batch(
    model: &Model,
    block_size: BlockSize,
    b: &BatchRequest,
) -> Result<ScoredLists, Error> {
    let (users, masked) = prepare(model, b)?;
    let model = masked.as_ref().unwrap_or(model);
    let block = block_size.resolve(model.core.n_active, rayon::current_num_threads());
    let rows: Vec<Vec<(u32, f32)>> = (0..users)
        .into_par_iter()
        // Small tasks: request cost varies 100x across users.
        .with_max_len(4)
        .map(|u| with_worker(block, |w| row(w, model, b, u)))
        .collect::<Result<_, _>>()?;
    Ok(assemble(model, rows))
}

/// The batch checked, and its shared include / exclude as one masked model
/// of `model` (None without them: the unmasked drain stays).
fn prepare(model: &Model, b: &BatchRequest) -> Result<(usize, Option<Model>), Error> {
    let users = users(b.histories, b.weights)?;
    check_views(model, b.views)?;
    let shared = b.include_ids.is_some() || b.exclude_ids.is_some();
    Ok((
        users,
        shared.then(|| model.view(b.include_ids, b.exclude_ids)),
    ))
}

/// User u's results in internal ids. Sized by the row's one exact-size
/// `extend`, not k: every row stays alive until the batch ends (k ~ n_items
/// x many users).
fn row(
    w: &mut Worker,
    model: &Model,
    b: &BatchRequest,
    u: usize,
) -> Result<Vec<(u32, f32)>, Error> {
    let r = b.histories.span(u);
    let req = Request {
        history: &b.histories.ids[r.clone()],
        weights: b.weights.map(|w| &w[r]),
        k: b.k,
        exclude_history: b.exclude_history,
        include_ids: None,
        exclude_ids: None,
        sorted: b.sorted,
        views: b.views,
    };
    let mut out = Vec::new();
    w.recommend_internal(model, &req, &mut out).map(|()| out)
}

/// The rows flat, in the caller's ids.
fn assemble(model: &Model, rows: Vec<Vec<(u32, f32)>>) -> ScoredLists {
    let total: usize = rows.iter().map(Vec::len).sum();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    offsets.push(0i64);
    let (mut ids, mut scores) = (Vec::with_capacity(total), Vec::with_capacity(total));
    let id = caller_id(model);
    for row in rows {
        for (c, v) in row {
            ids.push(id(c));
            scores.push(v);
        }
        offsets.push(ids.len() as i64);
    }
    ScoredLists {
        offsets,
        ids,
        scores,
    }
}

/// `Worker::score` per user on the current rayon pool (user u's scores
/// equal its scores of that history and items bit for bit), flat: aligned with
/// `b.ids.ids` (user u's at `b.ids.offsets[u]..b.ids.offsets[u + 1]`).
/// The block is resolved once, for the pool's threads.
pub fn score_batch(
    model: &Model,
    block_size: BlockSize,
    b: &ScoreBatchRequest,
) -> Result<Vec<f32>, Error> {
    let &ScoreBatchRequest {
        histories,
        weights,
        ids,
        views,
    } = b;
    let users = users(histories, weights)?;
    ids.check("ids", users)?;
    check_views(model, views)?;
    let block = block_size.resolve(model.core.n_active, rayon::current_num_threads());
    // user u's request
    let request = |u: usize| {
        let r = histories.span(u);
        ScoreRequest {
            history: &histories.ids[r.clone()],
            weights: weights.map(|w| &w[r]),
            ids: ids.get(u),
            views,
        }
    };
    let rows: Vec<Vec<f32>> = (0..users)
        .into_par_iter()
        .with_max_len(4)
        .map(|u| {
            let mut out = Vec::new();
            with_worker(block, |w| w.score(model, &request(u), &mut out)).map(|()| out)
        })
        .collect::<Result<_, _>>()?;
    Ok(rows.concat())
}
