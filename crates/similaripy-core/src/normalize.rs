//! CSR normalizations (l1, l2, max, TF-IDF, BM25+) of each row or each
//! column, on a canonical copy, and the per-event decay of `time_decay` / `rank_decay`
//! (with a `Decay` curve). Values are f32 (the similarities' type; indices
//! i32, indptr i64).
//!
//! Float math: sums (norms, document lengths, their average) in f64, in an
//! order fixed by the data (row order, so a column's sum adds in the same
//! order as the transpose's row would); `log`, IDF and the BM25 terms in f64;
//! one rounding to f32 per stored value. Matches similaripy 0.7.0 within rtol
//! 1e-5 (`benchmarks/parity_normalization.py`), not bitwise; BM25 changed on
//! purpose (always-positive IDF, TF without `(k1 + 1)`: see `bm25`).

use rayon::prelude::*;

use crate::Error;
use crate::prep::{
    Csr, Indices, LEAF_NNZ, Sparse, Timestamps, canonical_named, codes, par_leaves_one,
};
use crate::setters::setters;

/// What a normalization treats as one vector (a document, for the term
/// weightings): each row (Python's `axis=1`) or each column (`axis=0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// Each row (`axis=1`).
    Rows,
    /// Each column (`axis=0`).
    Cols,
}

/// The norm [`normalize`] divides by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Norm {
    /// The sum of |x|.
    L1,
    /// The square root of the sum of x^2.
    L2,
    /// The largest |x|.
    Max,
}

/// The term frequency of a value `x` in a document (`tf_mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TfMode {
    /// 1 for a stored value.
    Binary,
    /// `x`.
    Raw,
    /// `sqrt(x)`.
    Sqrt,
    /// `x / document length` (the sum of its values).
    Freq,
    /// `log(1 + x)` in `logbase`.
    Log,
}

/// The inverse document frequency of a term in `N` documents, `df` of
/// which hold it (`idf_mode`); logs in `logbase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IdfMode {
    /// 1 (no IDF).
    Unary,
    /// `log(N / df)`.
    Base,
    /// `log(N / (1 + df))`: negative for a term in every document, 0 for
    /// one in all but one (its entries are dropped).
    Smooth,
    /// `log((N - df) / df)`: negative for df > N/2, but 0 for a term in
    /// every document.
    Prob,
    /// `log(1 + (N - df + 0.5) / (df + 0.5))`, always > 0 (Lucene, bm25s).
    Bm25,
    /// Robertson's `log((N - df + 0.5) / (df + 0.5))`: negative for df > N/2.
    Bm25Robertson,
}

/// Divides each row or column of a canonical copy of `x` by its l1 / l2 /
/// max norm (sum of |x|, sqrt of the sum of x^2, largest |x|: signed values
/// keep their signs). Empty vectors and zero norms are left unchanged; a
/// value that underflows to 0 is dropped.
///
/// # Errors
///
/// An input [`canonical`](crate::preprocessing::canonical) rejects,
/// a value not finite.
///
/// # Examples
///
/// ```
/// use similaripy_core::normalization::{Axis, Norm, normalize};
/// use similaripy_core::preprocessing::Sparse;
/// let x = Sparse::coo((1, 2), &[0, 0], &[0, 1], &[1.0, 3.0]);
/// assert_eq!(normalize(x, Axis::Rows, Norm::L1)?.data(), [0.25, 0.75]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn normalize<'a>(x: impl Into<Sparse<'a>>, axis: Axis, norm: Norm) -> Result<Csr, Error> {
    normalize_sparse(x.into(), axis, norm)
}

fn normalize_sparse(m: Sparse, axis: Axis, norm: Norm) -> Result<Csr, Error> {
    let mut m = canonical_named("X", m)?;
    check_values("normalize", &m.data, false)?;
    normalize_checked(norm, axis, &mut m.data, &m.indices, &m.indptr, m.n_cols);
    Ok(m.without_zeros())
}

/// A canonical copy of `x` with every stored value 1.0 (set semantics; a
/// negative value is an interaction too), as `Options::binary` in the
/// similarities.
///
/// # Errors
///
/// An input [`canonical`](crate::preprocessing::canonical) rejects,
/// a value not finite (checked before the values become 1).
///
/// # Examples
///
/// ```
/// use similaripy_core::normalization::binarize;
/// use similaripy_core::preprocessing::Sparse;
/// let x = Sparse::coo((1, 2), &[0, 0], &[0, 1], &[5.0, 3.0]);
/// assert_eq!(binarize(x)?.data(), [1.0, 1.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn binarize<'a>(x: impl Into<Sparse<'a>>) -> Result<Csr, Error> {
    binarize_sparse(x.into())
}

fn binarize_sparse(m: Sparse) -> Result<Csr, Error> {
    let mut m = canonical_named("X", m)?;
    check_values("binarize", &m.data, false)?;
    m.data.fill(1.0);
    Ok(m)
}

/// `normalize` on a structure the caller has checked (the similarity driver's
/// walk: `CsrView::new` ran first), without a second O(nnz) scan.
pub(crate) fn normalize_checked(
    norm: Norm,
    axis: Axis,
    data: &mut [f32],
    indices: &[i32],
    indptr: &[i64],
    n_cols: usize,
) {
    let add = |s: f64, x: f32| {
        let x = x.abs() as f64;
        match norm {
            Norm::L1 => s + x,
            Norm::L2 => s + x * x,
            Norm::Max => s.max(x),
        }
    };
    let finish = |s: f64| if norm == Norm::L2 { s.sqrt() } else { s };
    let scale = |x: &mut f32, d: f64| {
        if d != 0.0 {
            *x = (*x as f64 / d) as f32;
        }
    };
    match axis {
        Axis::Rows => par_rows(data, indptr, &|_, _, row| {
            let d = finish(row.iter().fold(0.0, |s, &x| add(s, x)));
            row.iter_mut().for_each(|x| scale(x, d));
        }),
        Axis::Cols => {
            // Serial, in row order: O(nnz) adds into O(cols) sums
            let mut d = vec![0f64; n_cols];
            for (&x, &c) in data.iter().zip(indices) {
                d[c as usize] = add(d[c as usize], x);
            }
            d.iter_mut().for_each(|s| *s = finish(*s));
            par_entries(data, indices, indptr, &|_, c, x| scale(x, d[c]));
        }
    }
}

/// TF-IDF's settings; the defaults are Python's `tfidf`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tfidf {
    /// The term frequency.
    pub tf_mode: TfMode,
    /// The inverse document frequency.
    pub idf_mode: IdfMode,
    /// The logs' base (finite, > 1).
    pub logbase: f64,
}

impl Default for Tfidf {
    fn default() -> Self {
        Self {
            tf_mode: TfMode::Sqrt,
            idf_mode: IdfMode::Smooth,
            logbase: std::f64::consts::E,
        }
    }
}

/// BM25+'s settings; the defaults are Python's `bm25` (`delta = 0`: plain
/// BM25; Python's `bm25plus` uses `delta = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bm25 {
    /// TF saturation (finite, >= 0).
    pub k1: f64,
    /// Document length normalization, in [0, 1].
    pub b: f64,
    /// Added to every TF part (finite, >= 0).
    pub delta: f64,
    /// The term frequency.
    pub tf_mode: TfMode,
    /// The inverse document frequency.
    pub idf_mode: IdfMode,
    /// The logs' base (finite, > 1).
    pub logbase: f64,
}

impl Default for Bm25 {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            delta: 0.0,
            tf_mode: TfMode::Raw,
            idf_mode: IdfMode::Bm25,
            logbase: std::f64::consts::E,
        }
    }
}

setters!(Tfidf {
    tf_mode: TfMode,
    idf_mode: IdfMode,
    logbase: f64,
});
setters!(Bm25 {
    k1: f64,
    b: f64,
    delta: f64,
    tf_mode: TfMode,
    idf_mode: IdfMode,
    logbase: f64,
});

/// TF-IDF of a canonical copy of `x`; the documents are its rows
/// (`Axis::Rows`) or its columns, the terms the other side. Weight
/// `tf * idf`, logs in base `logbase`; a weight of 0 (an IDF of 0: e.g. a
/// term in every document with `IdfMode::Base`) is dropped.
///
/// # Errors
///
/// `logbase` not finite or <= 1, an input
/// [`canonical`](crate::preprocessing::canonical) rejects, a value not finite
/// or < 0.
///
/// # Examples
///
/// ```
/// use similaripy_core::normalization::{Axis, Tfidf, tfidf};
/// use similaripy_core::preprocessing::Sparse;
/// let x = Sparse::coo((4, 2), &[0, 0, 1], &[0, 1, 0], &[1.0, 1.0, 1.0]);
/// let w = tfidf(x, Axis::Rows, &Tfidf::default())?;
/// assert!(w.data()[1] > w.data()[0]); // column 1 is the rarer one
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn tfidf<'a>(x: impl Into<Sparse<'a>>, axis: Axis, w: &Tfidf) -> Result<Csr, Error> {
    tfidf_sparse(x.into(), axis, w)
}

fn tfidf_sparse(m: Sparse, axis: Axis, w: &Tfidf) -> Result<Csr, Error> {
    check_weighting(w.logbase, 0.0, 0.0, 0.0)?;
    let mut m = canonical_named("X", m)?;
    check_values("tfidf", &m.data, true)?;
    let lb = w.logbase.ln();
    let (data, indices, indptr) = (&mut m.data, &m.indices, &m.indptr);
    let s = Stats::new(axis, data, indices, indptr, m.n_cols, w.idf_mode, lb);
    par_entries(data, indices, indptr, &|r, c, x| {
        let (doc, term) = s.doc_term(r, c);
        *x = (tf(*x as f64, s.doc_len[doc], w.tf_mode, lb) * s.idf[term]) as f32;
    });
    Ok(m.without_zeros())
}

/// BM25 of a canonical copy of `x`, or BM25+ (`w.delta > 0`; Python's
/// `bm25plus` is `Bm25::default().delta(1.0)`). The documents are its rows (`Axis::Rows`) or
/// its columns, the terms the other side. Weight `idf * (tf / (tf + k1 * (1 - b + b * len / avg_len)) + delta)`:
/// the TF part without Robertson's `(k1 + 1)` numerator (Lucene, bm25s), so it
/// is in [0, 1). A weight of 0 is dropped.
///
/// # Errors
///
/// `logbase` not finite or <= 1, `k1` or `delta` not finite or < 0, `b` outside
/// \[0, 1\], an input [`canonical`](crate::preprocessing::canonical)
/// rejects, a value not finite or < 0.
///
/// # Examples
///
/// ```
/// use similaripy_core::normalization::{Axis, Bm25, bm25};
/// use similaripy_core::preprocessing::Sparse;
/// let x = Sparse::coo((2, 2), &[0, 0, 1], &[0, 1, 0], &[1.0, 1.0, 1.0]);
/// let w = bm25(x, Axis::Rows, &Bm25::default().k1(1.5))?;
/// assert!(w.data()[1] > w.data()[0]); // column 1 is the rarer one
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn bm25<'a>(x: impl Into<Sparse<'a>>, axis: Axis, w: &Bm25) -> Result<Csr, Error> {
    bm25_sparse(x.into(), axis, w)
}

fn bm25_sparse(m: Sparse, axis: Axis, w: &Bm25) -> Result<Csr, Error> {
    let Bm25 { k1, b, delta, .. } = *w;
    check_weighting(w.logbase, k1, b, delta)?;
    let mut m = canonical_named("X", m)?;
    check_values("bm25", &m.data, true)?;
    if m.data.is_empty() {
        return Ok(m); // no document has a length: the average would be 0 / 0
    }
    let lb = w.logbase.ln();
    let (data, indices, indptr) = (&mut m.data, &m.indices, &m.indptr);
    let s = Stats::new(axis, data, indices, indptr, m.n_cols, w.idf_mode, lb);
    // Serial sum in document order: one fixed rounding, O(documents).
    let avg = s.doc_len.iter().sum::<f64>() / s.doc_len.len() as f64;
    par_entries(data, indices, indptr, &|r, c, x| {
        let (doc, term) = s.doc_term(r, c);
        let norm_len = (1.0 - b) + b * s.doc_len[doc] / avg;
        let t = tf(*x as f64, s.doc_len[doc], w.tf_mode, lb);
        *x = (s.idf[term] * (t / (t + k1 * norm_len) + delta)) as f32;
    });
    Ok(m.without_zeros())
}

/// The term weightings' statistics: each term's IDF (0 for unused terms) and
/// each document's length (the sum of its values).
struct Stats {
    axis: Axis,
    idf: Vec<f64>,
    doc_len: Vec<f64>,
}

impl Stats {
    /// One serial pass in row order (O(nnz) increments into O(rows + cols)
    /// counters). Document frequencies are integers: an f32 counter would
    /// stop at 2^24.
    fn new(
        axis: Axis,
        data: &[f32],
        indices: &[i32],
        indptr: &[i64],
        n_cols: usize,
        mode: IdfMode,
        lb: f64,
    ) -> Self {
        let n_rows = indptr.len() - 1;
        let (n_docs, n_terms) = match axis {
            Axis::Rows => (n_rows, n_cols),
            Axis::Cols => (n_cols, n_rows),
        };
        let mut s = Stats {
            axis,
            idf: Vec::new(),
            doc_len: vec![0.0; n_docs],
        };
        let mut df = vec![0usize; n_terms];
        for r in 0..n_rows {
            let (a, z) = (indptr[r] as usize, indptr[r + 1] as usize);
            for (&x, &c) in data[a..z].iter().zip(&indices[a..z]) {
                let (doc, term) = s.doc_term(r, c as usize);
                s.doc_len[doc] += x as f64;
                if x > 0.0 {
                    df[term] += 1;
                }
            }
        }
        let n = n_docs as f64;
        s.idf = df
            .iter()
            .map(|&d| {
                if d == 0 {
                    0.0
                } else {
                    idf(d as f64, n, mode, lb)
                }
            })
            .collect();
        s
    }

    /// (document, term) of the entry at (row, col).
    fn doc_term(&self, r: usize, c: usize) -> (usize, usize) {
        match self.axis {
            Axis::Rows => (r, c),
            Axis::Cols => (c, r),
        }
    }
}

fn tf(freq: f64, doc_len: f64, mode: TfMode, lb: f64) -> f64 {
    match mode {
        TfMode::Binary => {
            if freq != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        TfMode::Raw => freq,
        TfMode::Sqrt => freq.sqrt(),
        TfMode::Freq => freq / doc_len,
        TfMode::Log => freq.ln_1p() / lb,
    }
}

fn idf(df: f64, n_docs: f64, mode: IdfMode, lb: f64) -> f64 {
    match mode {
        IdfMode::Unary => 1.0,
        IdfMode::Base => (n_docs / df).ln() / lb,
        IdfMode::Smooth => (n_docs / (1.0 + df)).ln() / lb,
        // A term in every document (df == N) weighs 0, as `Base` does: ln(0) would be -inf.
        IdfMode::Prob if df >= n_docs => 0.0,
        IdfMode::Prob => ((n_docs - df) / df).ln() / lb,
        IdfMode::Bm25 => ((n_docs - df + 0.5) / (df + 0.5)).ln_1p() / lb,
        IdfMode::Bm25Robertson => ((n_docs - df + 0.5) / (df + 0.5)).ln() / lb,
    }
}

/// A decay curve: the weight of an age (1 at age 0). `scale` > 0 (infinite =
/// every weight 1). One formula for the events of a log (offline) and of a
/// live history (a server), so training and serving weights match.
#[derive(Clone, Copy, Debug)]
pub struct Decay {
    shape: Shape,
    scale: f64,
    /// Power law: 2^(1/p) - 1, so the weight is 0.5 at age = scale for every p.
    c: f64,
}

/// The decay curve's shape.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Shape {
    /// 0.5^(age / scale): scale = half-life.
    Exponential,
    /// (1 + (2^(1/p) - 1) age / scale)^-p: half-life scale, longer tail for a smaller p.
    Power(f64),
    /// max(0, 1 - age / scale): 0 from age = scale.
    Linear,
    /// 1 if age < scale, else 0: a window.
    Step,
}

/// The curves, by Python's `shape`, `scale` and `exponent`.
///
/// # Errors
///
/// `scale` NaN or <= 0 (infinite = no decay), an `exponent` not finite, <= 0 or
/// too small for an f64 (below about 0.001).
impl Decay {
    /// 0.5^(age / scale): `scale` is the half-life.
    pub fn exponential(scale: f64) -> Result<Self, Error> {
        Self::new(Shape::Exponential, scale)
    }

    /// (1 + (2^(1/p) - 1) age / scale)^-p, p = `exponent`: `scale` is the
    /// half-life for every p, with a longer tail for a smaller p.
    pub fn power(scale: f64, exponent: f64) -> Result<Self, Error> {
        Self::new(Shape::Power(exponent), scale)
    }

    /// max(0, 1 - age / scale): 0 from age = scale.
    pub fn linear(scale: f64) -> Result<Self, Error> {
        Self::new(Shape::Linear, scale)
    }

    /// 1 if age < scale, else 0: `scale` is a window.
    pub fn step(scale: f64) -> Result<Self, Error> {
        Self::new(Shape::Step, scale)
    }

    fn new(shape: Shape, scale: f64) -> Result<Self, Error> {
        let bad = |m: String| Err(Error::InvalidInput(m));
        if scale.is_nan() || scale <= 0.0 {
            return bad(format!("scale must be > 0 (inf = no decay), got {scale}"));
        }
        let c = match shape {
            Shape::Power(p) if !(p > 0.0 && p.is_finite()) => {
                return bad(format!("exponent must be finite and > 0, got {p}"));
            }
            Shape::Power(p) => {
                let c = (std::f64::consts::LN_2 / p).exp_m1();
                if c.is_infinite() {
                    // inf * 0 would make the weight at age 0 NaN
                    return bad(format!(
                        "exponent is too small (use 0.001 or more), got {p}"
                    ));
                }
                c
            }
            _ => 0.0,
        };
        Ok(Decay { shape, scale, c })
    }

    /// The f32 weight of each age (one live history or every event of a log),
    /// computed in f64. A negative age counts as 0 (clock skew between
    /// services: never an error on the serving path); NaN / inf is an error.
    fn weights(&self, ages: &[f64]) -> Result<Vec<f32>, Error> {
        if ages.iter().any(|a| !a.is_finite()) {
            return Err(Error::InvalidInput("ages must be finite".into()));
        }
        Ok(ages.iter().map(|&a| self.weight(a) as f32).collect())
    }

    /// The weight of one age, a negative one as 0 (as `weights`). Unlike
    /// `weights` it doesn't check: `age` must be finite.
    fn weight(&self, age: f64) -> f64 {
        let x = age.max(0.0) / self.scale;
        match self.shape {
            Shape::Exponential => (-x).exp2(),
            // (1 + c x)^-p, exact also where c x is tiny (a large p)
            Shape::Power(p) => (-p * (self.c * x).ln_1p()).exp(),
            Shape::Linear => (1.0 - x).max(0.0),
            Shape::Step => {
                if x < 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// The time [`time_decay`] counts an event's age from.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceTime<'a>(AgeFrom<'a>);

#[derive(Clone, Copy, Debug)]
enum AgeFrom<'a> {
    Time(f64),
    UserLatest(Indices<'a>),
}

impl<'a> ReferenceTime<'a> {
    /// A time, the same for every event, in the timestamps' units.
    pub fn at(time: f64) -> Self {
        Self(AgeFrom::Time(time))
    }

    /// Each user's latest event, from each event's user id (int32 or int64).
    pub fn user_latest(users: impl Into<Indices<'a>>) -> Self {
        Self(AgeFrom::UserLatest(users.into()))
    }
}

/// The weight of each event of a log (or of one live history) from its age
/// in time, `reference` - timestamp, in input order. An event after the
/// reference (clock skew) has age 0.
///
/// # Errors
///
/// Timestamps, reference or ages not finite, not one user per event, more than
/// 2^31 - 1 distinct users.
///
/// # Examples
///
/// ```
/// use similaripy_core::preprocessing::{Decay, ReferenceTime, time_decay};
/// let (users, days) = ([10, 10, 10, 20], [1.0, 5.0, 9.0, 4.0]);
/// let decay = Decay::exponential(4.0)?; // half-life: 4 days
/// assert_eq!(time_decay(&days, ReferenceTime::at(9.0), &decay)?[..3], [0.25, 0.5, 1.0]);
/// assert_eq!(time_decay(&days, ReferenceTime::user_latest(&users), &decay)?, [0.25, 0.5, 1.0, 1.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn time_decay<'a>(
    timestamps: impl Into<Timestamps<'a>>,
    reference: ReferenceTime,
    decay: &Decay,
) -> Result<Vec<f32>, Error> {
    time_weights(timestamps.into(), reference, decay)
}

fn time_weights(
    timestamps: Timestamps,
    reference: ReferenceTime,
    decay: &Decay,
) -> Result<Vec<f32>, Error> {
    let timestamps = &*timestamps.to_f64();
    check_timestamps(timestamps)?;
    let ages = match reference.0 {
        AgeFrom::Time(t) if !t.is_finite() => {
            return Err(Error::InvalidInput(format!(
                "reference must be finite, got {t}"
            )));
        }
        AgeFrom::Time(t) => timestamps.iter().map(|x| t - x).collect(),
        AgeFrom::UserLatest(users) => {
            check_one_per_event(timestamps, users)?;
            user_ages(users, |events, ages| {
                let times = events.iter().map(|&e| timestamps[e]);
                let latest = times.clone().fold(f64::NEG_INFINITY, f64::max);
                for (age, t) in ages.iter_mut().zip(times) {
                    *age = latest - t;
                }
            })?
        }
    };
    decay.weights(&ages)
}

/// The events [`rank_decay`] ranks: `users`, `timestamps` or both, one per
/// event. A log: `Events::default().users(&users).timestamps(&timestamps)`;
/// one history: `Events::default().timestamps(&timestamps)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Events<'a> {
    /// Each event's user id (any ids); None = all events are one history
    /// (then `timestamps` is needed).
    pub users: Option<Indices<'a>>,
    /// What orders a user's events (equal ones: the later in input order is
    /// the more recent); None = input order, oldest first.
    pub timestamps: Option<Timestamps<'a>>,
}

setters!(Events<'a> {} into { users: Indices<'a>, timestamps: Timestamps<'a> });

/// The weight of each event from its recency rank within its user's events
/// (0 = the latest, 1 = the one before, ...), in input order.
///
/// # Errors
///
/// Neither `users` nor `timestamps`, timestamps not finite or not one per
/// event, more than 2^31 - 1 distinct users.
///
/// # Examples
///
/// ```
/// use similaripy_core::preprocessing::{Decay, Events, rank_decay};
/// // Each user's 2 latest events.
/// let users = [10, 10, 10, 20];
/// let w = rank_decay(&Events::default().users(&users), &Decay::step(2.0)?)?;
/// assert_eq!(w, [0.0, 1.0, 1.0, 1.0]);
/// // One live history, ordered by its timestamps.
/// let w = rank_decay(&Events::default().timestamps(&[3, 1, 2]), &Decay::step(2.0)?)?;
/// assert_eq!(w, [1.0, 0.0, 1.0]);
/// # Ok::<(), similaripy_core::Error>(())
/// ```
pub fn rank_decay(events: &Events, decay: &Decay) -> Result<Vec<f32>, Error> {
    let users = events.users;
    let timestamps = events.timestamps.map(|t| t.to_f64());
    let timestamps = timestamps.as_deref();
    if let Some(t) = timestamps {
        if let Some(users) = users {
            check_one_per_event(t, users)?;
        }
        check_timestamps(t)?;
    }
    // One user's ages, from their event indices in input order.
    let age = |events: &[usize], ages: &mut [f64]| {
        let n = events.len();
        let Some(t) = timestamps else {
            for (k, age) in ages.iter_mut().enumerate() {
                *age = (n - 1 - k) as f64;
            }
            return;
        };
        let mut order: Vec<usize> = (0..n).collect();
        // stable: ties keep input order; + 0.0: -0.0 ties with 0.0
        order.sort_by(|&a, &b| (t[events[a]] + 0.0).total_cmp(&(t[events[b]] + 0.0)));
        for (k, &j) in order.iter().enumerate() {
            ages[j] = (n - 1 - k) as f64;
        }
    };
    let ages = match (users, timestamps) {
        (Some(users), _) => user_ages(users, age)?,
        (None, Some(t)) => {
            let events: Vec<usize> = (0..t.len()).collect();
            let mut ages = vec![0.0; t.len()];
            age(&events, &mut ages);
            ages
        }
        (None, None) => {
            return Err(Error::InvalidInput(
                "rank_decay needs users and/or timestamps".into(),
            ));
        }
    };
    decay.weights(&ages)
}

fn check_timestamps(t: &[f64]) -> Result<(), Error> {
    if t.iter().all(|x| x.is_finite()) {
        return Ok(());
    }
    Err(Error::InvalidInput("timestamps must be finite".into()))
}

fn check_one_per_event(t: &[f64], users: Indices) -> Result<(), Error> {
    if t.len() == users.len() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "users must have one id per event ({}), got {}",
        t.len(),
        users.len()
    )))
}

/// Each event's age within its user's events, in input order: `age` fills
/// one user's ages from that user's event indices (input order). A counting
/// sort by user (stable), then the users in parallel. Peak: ~28 bytes per
/// event + ~40 per user.
fn user_ages(users: Indices, age: impl Fn(&[usize], &mut [f64]) + Sync) -> Result<Vec<f64>, Error> {
    let (n_users, users) = codes("users", users).map(|(ids, codes)| (ids.len(), codes))?;
    let n = users.len();
    let mut start = vec![0usize; n_users + 1];
    for &u in &users {
        start[u as usize + 1] += 1;
    }
    for u in 0..n_users {
        start[u + 1] += start[u];
    }
    let mut next = start.clone();
    let mut events = vec![0usize; n]; // event indices grouped by user, input order
    for (e, &u) in users.iter().enumerate() {
        events[next[u as usize]] = e;
        next[u as usize] += 1;
    }
    drop(next);
    let mut grouped = vec![0f64; n]; // ages in `events` order
    let mut slices = Vec::with_capacity(n_users);
    let mut rest = grouped.as_mut_slice();
    for u in 0..n_users {
        let (head, tail) = rest.split_at_mut(start[u + 1] - start[u]);
        slices.push((u, head));
        rest = tail;
    }
    slices
        .into_par_iter()
        .for_each(|(u, out)| age(&events[start[u]..start[u + 1]], out));
    let mut ages = vec![0f64; n];
    for (&e, &a) in events.iter().zip(&grouped) {
        ages[e] = a;
    }
    Ok(ages)
}

/// Values finite (NaN / inf would spread through a norm or an IDF, silently);
/// for the term weightings (`counts`) also >= 0: a negative value gives a NaN
/// log or a negative document length.
fn check_values(name: &str, data: &[f32], counts: bool) -> Result<(), Error> {
    if !data.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("X values must be finite".into()));
    }
    if counts && data.iter().any(|&x| x < 0.0) {
        return Err(Error::InvalidInput(format!(
            "{name} needs non-negative values (term frequencies); signed input (values < 0) is not supported"
        )));
    }
    Ok(())
}

/// The values that give silently wrong weights: logbase <= 1 flips every
/// log's sign (1 divides by 0), k1 < 0 or b outside [0, 1] can make the BM25
/// denominator <= 0, delta < 0 can make a weight negative. TF-IDF passes 0
/// for the BM25 ones.
fn check_weighting(logbase: f64, k1: f64, b: f64, delta: f64) -> Result<(), Error> {
    let bad = |m: String| Err(Error::InvalidInput(m));
    if !(logbase.is_finite() && logbase > 1.0) {
        return bad(format!("logbase must be finite and > 1, got {logbase}"));
    }
    if !(k1.is_finite() && k1 >= 0.0) {
        return bad(format!("k1 must be finite and >= 0, got {k1}"));
    }
    if !(0.0..=1.0).contains(&b) {
        return bad(format!("b must be in [0, 1], got {b}"));
    }
    if !(delta.is_finite() && delta >= 0.0) {
        return bad(format!("delta must be finite and >= 0, got {delta}"));
    }
    Ok(())
}

/// Runs `f(row, start, row_data)` for every row, in parallel, on
/// `prep::par_leaves_one`'s leaves (split by entries, so popularity-ordered
/// rows still balance); `start` is the row's offset in `data`.
fn par_rows<F: Fn(usize, usize, &mut [f32]) + Sync>(data: &mut [f32], indptr: &[i64], f: &F) {
    par_leaves_one(indptr, data, LEAF_NNZ, &|row0, ip, d| {
        let base = ip[0] as usize;
        for (i, w) in ip.windows(2).enumerate() {
            let (a, z) = (w[0] as usize, w[1] as usize);
            f(row0 + i, a, &mut d[a - base..z - base]);
        }
    });
}

/// Runs `f(row, col, value)` for every entry, rows in parallel (`par_rows`).
fn par_entries<F: Fn(usize, usize, &mut f32) + Sync>(
    data: &mut [f32],
    indices: &[i32],
    indptr: &[i64],
    f: &F,
) {
    par_rows(data, indptr, &|r, start, row| {
        for (x, &c) in row.iter_mut().zip(&indices[start..]) {
            f(r, c as usize, x);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decay_curves() {
        for shape in [
            Shape::Exponential,
            Shape::Power(0.5),
            Shape::Power(3.0),
            Shape::Linear,
            Shape::Step,
        ] {
            let d = Decay::new(shape, 10.0).unwrap();
            assert_eq!(d.weight(0.0), 1.0);
            assert_eq!(d.weight(-30.0), 1.0); // clock skew
            assert_eq!(Decay::new(shape, f64::INFINITY).unwrap().weight(1e9), 1.0);
            if let Shape::Exponential | Shape::Power(_) = shape {
                assert!((d.weight(10.0) - 0.5).abs() < 1e-12);
            } else {
                assert_eq!(d.weight(10.0), 0.0); // exclusive horizon
            }
        }
        assert!(Decay::linear(0.0).is_err());
        assert!(Decay::step(f64::NAN).is_err());
        assert!(Decay::power(1.0, 0.0).is_err());
        assert!(Decay::power(1.0, 9e-4).is_err()); // 2^(1/p) past f64
        assert_eq!(Decay::power(1.0, 1e-3).unwrap().weight(0.0), 1.0);
        // The half-life holds for a huge exponent too: 1 + c rounds to 1.
        assert!((Decay::power(10.0, 1e16).unwrap().weight(10.0) - 0.5).abs() < 1e-12);
        let w = |d: Decay| d.weight(20.0);
        let e = w(Decay::exponential(10.0).unwrap()); // 2^-2 (Miri adds noise to exp)
        assert!((e - 0.25).abs() < 1e-12);
        assert_eq!(w(Decay::linear(40.0).unwrap()), 0.5);
        assert_eq!(w(Decay::step(20.0).unwrap()), 0.0);
        let p = w(Decay::power(10.0, 1.0).unwrap()); // (1 + 2)^-1
        assert!((p - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn time_and_rank_decay_rules() {
        // users 7, -2, 7, 7; t 5, 7, 9, 9 (a tie in user 7); weight = 1 - age / 8
        let (users, t) = ([7, -2, 7, 7], [5.0, 7.0, 9.0, 9.0]);
        let d = Decay::linear(8.0).unwrap();
        let at = |x| time_decay(&t, ReferenceTime::at(x), &d);
        assert_eq!(at(9.0).unwrap(), [0.5, 0.75, 1.0, 1.0]);
        assert_eq!(at(7.0).unwrap(), [0.75, 1.0, 1.0, 1.0]); // after the reference: age 0
        assert_eq!(
            time_decay(&t, ReferenceTime::user_latest(&users), &d).unwrap(),
            [0.5, 1.0, 1.0, 1.0]
        );
        let e = Events::default();
        let rank = |t: &[f64]| rank_decay(&e.users(&users).timestamps(t), &d);
        assert_eq!(
            rank_decay(&e.users(&users), &d).unwrap(),
            [0.75, 1.0, 0.875, 1.0]
        );
        // tie: the later row is the more recent
        assert_eq!(rank(&t).unwrap(), [0.75, 1.0, 0.875, 1.0]);
        assert_eq!(
            rank(&[0.0, 7.0, -0.0, 0.0]).unwrap(),
            [0.75, 1.0, 0.875, 1.0]
        ); // -0.0 == 0.0
        let newest_first = rank(&[9.0, 7.0, 5.0, 1.0]).unwrap();
        assert_eq!(newest_first, [1.0, 1.0, 0.875, 0.75]);
        assert!(
            time_decay(&[0f64; 0], ReferenceTime::at(0.0), &d)
                .unwrap()
                .is_empty()
        );
        // No users: one history, as with one id for every event.
        let one = rank_decay(&e.timestamps(&t), &d).unwrap();
        assert_eq!(one, [0.625, 0.75, 0.875, 1.0]);
        assert_eq!(
            one,
            rank_decay(&e.users(&[3; 4]).timestamps(&t), &d).unwrap()
        );
        assert!(
            rank_decay(&e.timestamps(&[0f64; 0]), &d)
                .unwrap()
                .is_empty()
        );
        assert!(rank_decay(&e.timestamps(&[f64::NAN]), &d).is_err());
        let none = rank_decay(&e, &d).unwrap_err().to_string();
        assert!(none.contains("needs users and/or timestamps"), "{none}");
        // int64 timestamps: the same weights.
        let t64 = t.map(|t| t as i64);
        assert_eq!(time_decay(&t64, ReferenceTime::at(9.0), &d), at(9.0));
        assert_eq!(rank_decay(&e.users(&users).timestamps(&t64), &d), rank(&t));

        let nan = [5.0, f64::NAN, 9.0, 9.0];
        assert!(at(f64::NAN).is_err());
        assert!(time_decay(&nan, ReferenceTime::at(9.0), &d).is_err());
        assert!(time_decay(&nan, ReferenceTime::user_latest(&users), &d).is_err());
        assert!(rank(&nan).is_err());
        assert!(time_decay(&t, ReferenceTime::user_latest(&users[..3]), &d).is_err());
        assert!(rank(&t[..3]).is_err());
    }

    #[test]
    fn decay_weights_clamp_and_reject() {
        let d = Decay::exponential(10.0).unwrap();
        assert_eq!(d.weights(&[0.0, 10.0, -5.0]).unwrap(), [1.0, 0.5, 1.0]);
        assert!(d.weights(&[f64::NAN]).is_err());
        assert!(d.weights(&[f64::INFINITY]).is_err());
    }

    /// A CSR's arrays as an input.
    fn sparse(m: &(Vec<i64>, Vec<i32>, Vec<f32>), n_cols: usize) -> Sparse<'_> {
        Sparse::csr((m.0.len() - 1, n_cols), &m.0, &m.1, &m.2)
    }

    #[test]
    fn max_norm_divides_by_largest_abs() {
        // rows: mixed signs, all negative, all positive, empty
        let data = vec![2.0f32, -4.0, 1.0, -1.0, -0.5, 3.0, 6.0];
        let m = (vec![0i64, 3, 5, 7, 7], vec![0, 1, 2, 0, 1, 0, 1], data);
        let out = normalize(sparse(&m, 3), Axis::Rows, Norm::Max).unwrap();
        assert_eq!(out.data, [0.5, -1.0, 0.25, -1.0, -0.5, 0.5, 1.0]);
        assert_eq!(out.indptr, m.0);
    }

    #[test]
    fn inputs_copied_canonical_and_zeros_made_dropped() {
        // an unsorted row with a duplicate and a stored zero, as tfidf sees it
        let m = (
            vec![0i64, 3, 4],
            vec![1, 0, 1, 0],
            vec![1.0f32, 0.0, 1.0, 2.0],
        );
        let b = binarize(sparse(&m, 2)).unwrap();
        assert_eq!(
            (b.indptr, b.indices, b.data),
            (vec![0, 1, 2], vec![1, 0], vec![1.0, 1.0])
        );
        // Base IDF: a term in every document (column 1 of [[0, 1], [1, 1]]) weighs 0
        let m = (vec![0i64, 1, 3], vec![1, 0, 1], vec![1.0f32, 1.0, 1.0]);
        let w = Tfidf {
            idf_mode: IdfMode::Base,
            ..Tfidf::default()
        };
        let out = tfidf(sparse(&m, 2), Axis::Rows, &w).unwrap();
        assert_eq!((out.indptr, out.indices), (vec![0, 0, 1], vec![0]));
        assert!(out.data[0] > 0.0);
        let out = bm25(
            sparse(&m, 2),
            Axis::Rows,
            &Bm25 {
                idf_mode: IdfMode::Base,
                ..Bm25::default()
            },
        )
        .unwrap();
        assert_eq!(out.indices, [0], "BM25 (delta 0) zeros dropped too");
        assert_eq!(out.shape(), (2, 2));
    }

    #[test]
    fn binarize_and_value_rules() {
        let ok = (vec![0i64, 2], vec![0i32, 1], vec![2.5f32, -1.0]);
        assert_eq!(binarize(sparse(&ok, 2)).unwrap().data, [1.0; 2]);
        let msg = |r: Result<Csr, Error>| r.unwrap_err().to_string();
        let nan = (vec![0i64, 2], vec![0i32, 1], vec![f32::NAN, 1.0]);
        assert!(msg(binarize(sparse(&nan, 2))).contains("X values must be finite"));
        let e = msg(normalize(sparse(&nan, 2), Axis::Rows, Norm::L2));
        assert!(e.contains("X values must be finite"), "{e}");
        let neg = (vec![0i64, 2], vec![0i32, 1], vec![1.0f32, -1.0]);
        let e = msg(tfidf(sparse(&neg, 2), Axis::Rows, &Tfidf::default()));
        assert!(e.contains("tfidf needs non-negative values"), "{e}");
        let e = msg(bm25(sparse(&neg, 2), Axis::Rows, &Bm25::default()));
        assert!(
            e.starts_with("invalid input: bm25 needs non-negative"),
            "{e}"
        );
        let plus = Bm25 {
            delta: 1.0,
            ..Bm25::default()
        };
        let e = msg(bm25(sparse(&neg, 2), Axis::Rows, &plus));
        assert!(e.contains("bm25 needs non-negative values"), "{e}");
        let pos = (vec![0i64, 2], vec![0i32, 1], vec![1.0f32, 2.0]);
        let bm = |k1, b, delta, logbase| {
            let w = Bm25 {
                k1,
                b,
                delta,
                logbase,
                ..Bm25::default()
            };
            bm25(sparse(&pos, 2), Axis::Rows, &w)
        };
        assert!(bm(1.2, 0.75, 1.0, std::f64::consts::E).is_ok());
        for (args, want) in [
            ((1.2, 0.75, 1.0, 1.0), "logbase must be finite and > 1"),
            (
                (1.2, 0.75, 1.0, f64::INFINITY),
                "logbase must be finite and > 1",
            ),
            ((-0.1, 0.75, 1.0, 2.0), "k1 must be finite and >= 0"),
            ((1.2, 1.5, 1.0, 2.0), "b must be in [0, 1]"),
            ((1.2, f64::NAN, 1.0, 2.0), "b must be in [0, 1]"),
            ((1.2, 0.75, -1.0, 2.0), "delta must be finite and >= 0"),
        ] {
            let (k1, b, delta, lb) = args;
            let e = msg(bm(k1, b, delta, lb));
            assert!(e.contains(want), "{args:?}: {e}");
        }
    }

    /// The transpose of a canonical CSR (rows ascending within each column).
    fn transpose(
        m: &(Vec<i64>, Vec<i32>, Vec<f32>),
        n_cols: usize,
    ) -> (Vec<i64>, Vec<i32>, Vec<f32>) {
        let (indptr, indices, data) = m;
        let mut out = vec![Vec::new(); n_cols];
        for r in 0..indptr.len() - 1 {
            for j in indptr[r] as usize..indptr[r + 1] as usize {
                out[indices[j] as usize].push((r as i32, data[j]));
            }
        }
        let mut t = (vec![0i64], vec![], vec![]);
        for col in out {
            for (r, x) in col {
                t.1.push(r);
                t.2.push(x);
            }
            t.0.push(t.1.len() as i64);
        }
        t
    }

    type Op = Box<dyn Fn(Sparse, Axis) -> Csr>;

    fn ops() -> Vec<Op> {
        let mut ops: Vec<Op> = Vec::new();
        for norm in [Norm::L1, Norm::L2, Norm::Max] {
            ops.push(Box::new(move |m, a| normalize(m, a, norm).unwrap()));
        }
        let tfs = [
            TfMode::Binary,
            TfMode::Raw,
            TfMode::Sqrt,
            TfMode::Freq,
            TfMode::Log,
        ];
        let idfs = [
            IdfMode::Unary,
            IdfMode::Base,
            IdfMode::Smooth,
            IdfMode::Prob,
            IdfMode::Bm25,
            IdfMode::Bm25Robertson,
        ];
        for tf in tfs {
            for idf in idfs {
                let t = Tfidf {
                    tf_mode: tf,
                    idf_mode: idf,
                    logbase: 2.0,
                };
                ops.push(Box::new(move |m, a| tfidf(m, a, &t).unwrap()));
                let b = Bm25 {
                    delta: 0.5,
                    tf_mode: tf,
                    idf_mode: idf,
                    ..Bm25::default()
                };
                ops.push(Box::new(move |m, a| bm25(m, a, &b).unwrap()));
            }
        }
        ops
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(if cfg!(miri) { 2 } else { 64 }))]
        // Axis::Cols on a matrix == Axis::Rows on its transpose, transposed back, bit for bit: the
        // column sums add in row order, as the transpose's rows do.
        #[test]
        fn cols_is_rows_of_the_transpose(
            dense in proptest::collection::vec(
                proptest::collection::vec(proptest::prop_oneof![3 => proptest::strategy::Just(0.0f32), 1 => 0.1f32..9.0], 0..6),
                0..7,
            ),
        ) {
            let n_cols = dense.iter().map(Vec::len).max().unwrap_or(0);
            let mut m = (vec![0i64], vec![], vec![]);
            for row in &dense {
                for (c, &x) in row.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                    m.1.push(c as i32);
                    m.2.push(x);
                }
                m.0.push(m.1.len() as i64);
            }
            for op in ops() {
                let cols = op(sparse(&m, n_cols), Axis::Cols);
                let cols = (cols.indptr, cols.indices, cols.data);
                let t = transpose(&m, n_cols);
                let rows = op(sparse(&t, dense.len()), Axis::Rows);
                let back = transpose(&(rows.indptr, rows.indices, rows.data), dense.len());
                proptest::prop_assert_eq!(&cols.0, &back.0);
                proptest::prop_assert_eq!(cols.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    back.2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
        }
    }
}
