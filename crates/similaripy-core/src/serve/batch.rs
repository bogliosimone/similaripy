//! Many histories with the same options (design-1.0 rule 10): per history
//! its ids and weights (and the items to score); for all of them `k`,
//! `exclude_history`, `include`, `exclude`, `sorted`, `views`. The shared
//! `include` / `exclude` become one masked model of the served one, built
//! once per batch; each history then runs the single-request path on it, so
//! user u's answer equals the single call with the same options, bit for bit
//! (sorted). In parallel (`recommend_batch`, `score_batch`: rayon over users)
//! or one after another on one worker (`*_seq`: a server's thread, rule 11).
//! One bad history fails the whole call.

use rayon::prelude::*;

use super::model::{BlockSize, Model};
use super::request::{Request, ScoreRequest, Worker, caller_id, check_views, with_worker};
use super::{invalid, refused};
use crate::{Error, Reason};

/// One list per user, flat: user u's ids are `ids[offsets[u]..offsets[u + 1]]`.
#[derive(Clone, Copy)]
pub struct Lists<'a> {
    pub offsets: &'a [i64],
    pub ids: &'a [i64],
}

impl<'a> Lists<'a> {
    fn check(&self, name: &str, users: usize) -> Result<(), Error> {
        if self.offsets.len() != users + 1
            || self.offsets.first() != Some(&0)
            || self.offsets.windows(2).any(|w| w[0] > w[1])
            || self.offsets.last().map(|&e| e as usize) != Some(self.ids.len())
        {
            return invalid(format!("{name}: one list per user expected"));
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
/// `weights` aligned with `histories.ids`; `include`, `exclude` and `views`
/// for every user. `Default`: no users, `Request::default()`'s options.
pub struct BatchRequest<'a> {
    pub histories: Lists<'a>,
    pub weights: Option<&'a [f32]>,
    pub k: usize,
    pub exclude_history: bool,
    /// Only these items, for every user (None = all).
    pub include: Option<&'a [i64]>,
    /// Never these items, for every user.
    pub exclude: Option<&'a [i64]>,
    pub sorted: bool,
    pub views: &'a [&'a Model],
}

impl Default for BatchRequest<'_> {
    fn default() -> Self {
        let r = Request::default();
        Self {
            histories: Lists {
                offsets: &[0],
                ids: &[],
            },
            weights: None,
            k: r.k,
            exclude_history: r.exclude_history,
            include: None,
            exclude: None,
            sorted: r.sorted,
            views: &[],
        }
    }
}

/// Batch results, one list per user: (offsets, the caller's ids, scores).
pub type Batch = (Vec<i64>, Vec<i64>, Vec<f32>);

/// Each history through the single-request path on the current rayon pool,
/// the block resolved once for the pool's threads, so user u's results
/// equal `recommend` of that history with the batch's options bit for bit
/// when sorted (unsorted: the same items and scores, maybe in another order
/// when the blocks differ).
pub fn recommend_batch(
    model: &Model,
    block_size: BlockSize,
    b: &BatchRequest,
) -> Result<Batch, Error> {
    let (users, masked) = prepare(model, b)?;
    let model = masked.as_ref().unwrap_or(model);
    let block = block_size.resolve(model.n_active, rayon::current_num_threads())?;
    let rows: Vec<Vec<(u32, f32)>> = (0..users)
        .into_par_iter()
        // Small tasks: request cost varies 100x across users.
        .with_max_len(4)
        .map(|u| with_worker(block, |w| row(w, model, b, u)))
        .collect::<Result<_, _>>()?;
    Ok(assemble(model, rows))
}

/// `recommend_batch` one history after another on `worker` (its block): the
/// same answers, for a server's thread.
pub fn recommend_batch_seq(
    worker: &mut Worker,
    model: &Model,
    b: &BatchRequest,
) -> Result<Batch, Error> {
    let (users, masked) = prepare(model, b)?;
    let model = masked.as_ref().unwrap_or(model);
    let rows = (0..users)
        .map(|u| row(worker, model, b, u))
        .collect::<Result<_, _>>()?;
    Ok(assemble(model, rows))
}

/// The batch checked, and its shared include / exclude as one masked model
/// of `model` (None without them: the unmasked drain stays).
fn prepare(model: &Model, b: &BatchRequest) -> Result<(usize, Option<Model>), Error> {
    let users = users(b.histories, b.weights)?;
    check_views(model, b.views)?;
    let shared = b.include.is_some() || b.exclude.is_some();
    Ok((users, shared.then(|| model.view(b.include, b.exclude))))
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
        ids: &b.histories.ids[r.clone()],
        weights: b.weights.map(|w| &w[r]),
        k: b.k,
        exclude_history: b.exclude_history,
        include: None,
        exclude: None,
        sorted: b.sorted,
        views: b.views,
    };
    let mut out = Vec::new();
    w.recommend_internal(model, &req, &mut out).map(|()| out)
}

/// The rows flat, in the caller's ids.
fn assemble(model: &Model, rows: Vec<Vec<(u32, f32)>>) -> Batch {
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
    (offsets, ids, scores)
}

/// `score` per user on the current rayon pool (user u's scores equal
/// `score` of that history and items bit for bit), flat: aligned with
/// `items.ids` (user u's at `items.offsets[u]..items.offsets[u + 1]`);
/// `views` (`ScoreRequest::views`) for every user. The block is resolved
/// once, for the pool's threads.
pub fn score_batch(
    model: &Model,
    block_size: BlockSize,
    histories: Lists,
    weights: Option<&[f32]>,
    items: Lists,
    views: &[&Model],
) -> Result<Vec<f32>, Error> {
    let users = score_check(model, histories, weights, items, views)?;
    let block = block_size.resolve(model.n_active, rayon::current_num_threads())?;
    let s = Scores {
        histories,
        weights,
        items,
        views,
    };
    let rows: Vec<Vec<f32>> = (0..users)
        .into_par_iter()
        .with_max_len(4)
        .map(|u| {
            let mut out = Vec::new();
            with_worker(block, |w| w.score(model, &s.get(u), &mut out)).map(|()| out)
        })
        .collect::<Result<_, _>>()?;
    Ok(rows.concat())
}

/// `score_batch` one history after another on `worker` (its block): the
/// same scores, for a server's thread.
pub fn score_batch_seq(
    worker: &mut Worker,
    model: &Model,
    histories: Lists,
    weights: Option<&[f32]>,
    items: Lists,
    views: &[&Model],
) -> Result<Vec<f32>, Error> {
    let users = score_check(model, histories, weights, items, views)?;
    let s = Scores {
        histories,
        weights,
        items,
        views,
    };
    let (mut all, mut out) = (Vec::with_capacity(items.ids.len()), Vec::new());
    for u in 0..users {
        worker.score(model, &s.get(u), &mut out)?;
        all.extend_from_slice(&out);
    }
    Ok(all)
}

fn score_check(
    model: &Model,
    histories: Lists,
    weights: Option<&[f32]>,
    items: Lists,
    views: &[&Model],
) -> Result<usize, Error> {
    let users = users(histories, weights)?;
    items.check("items", users)?;
    check_views(model, views)?;
    Ok(users)
}

/// A score batch's inputs, for user u's request.
struct Scores<'a> {
    histories: Lists<'a>,
    weights: Option<&'a [f32]>,
    items: Lists<'a>,
    views: &'a [&'a Model],
}

impl<'a> Scores<'a> {
    fn get(&self, u: usize) -> ScoreRequest<'a> {
        let r = self.histories.span(u);
        ScoreRequest {
            ids: &self.histories.ids[r.clone()],
            weights: self.weights.map(|w| &w[r]),
            items: self.items.get(u),
            views: self.views,
        }
    }
}
