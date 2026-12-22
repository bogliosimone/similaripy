//! The kernel's normalization terms (x per m1 row, y per m2 column) and the
//! input step (l1, exponent; p3alpha / rp3beta's random walk). Sums accumulate
//! in f64 in data order and each term is finished in f64, cast once to f32
//! (RC-3).

use rayon::prelude::*;

use super::{InputNorm, Popularity};
use crate::kernel::{Norms, Params};
use crate::normalize::{Axis, Norm, normalize_checked};
use crate::prep::Csr;

/// The terms the weights use; the others stay None.
#[derive(Default)]
pub(crate) struct Owned {
    pub x_tversky: Option<Vec<f32>>,
    pub y_tversky: Option<Vec<f32>>,
    pub x_cosine: Option<Vec<f32>>,
    pub y_cosine: Option<Vec<f32>>,
    pub x_popularity: Option<Vec<f32>>,
    pub y_popularity: Option<Vec<f32>>,
}

impl Owned {
    pub fn view(&self) -> Norms<'_> {
        Norms {
            x_tversky: self.x_tversky.as_deref(),
            y_tversky: self.y_tversky.as_deref(),
            x_cosine: self.x_cosine.as_deref(),
            y_cosine: self.y_cosine.as_deref(),
            x_popularity: self.x_popularity.as_deref(),
            y_popularity: self.y_popularity.as_deref(),
        }
    }

    /// The per-column arrays the kernel's drain reads (hot bytes, `block_size='auto'`).
    pub fn y_arrays(&self) -> usize {
        [&self.y_tversky, &self.y_cosine, &self.y_popularity]
            .iter()
            .filter(|y| y.is_some())
            .count()
    }

    /// Per-column terms in a new column order (`new_to_old`).
    pub fn permute_y(&mut self, new_to_old: &[i32]) {
        for y in [
            &mut self.y_tversky,
            &mut self.y_cosine,
            &mut self.y_popularity,
        ]
        .into_iter()
        .flatten()
        {
            *y = new_to_old.iter().map(|&c| y[c as usize]).collect();
        }
    }
}

/// The options the terms need besides `Params`.
pub(crate) struct Terms<'a> {
    pub cosine_row_exponent: f32,
    pub cosine_neighbor_exponent: f32,
    pub popularity_row_exponent: f32,
    pub popularity_neighbor_exponent: f32,
    pub additive_shrink: f32,
    pub popularity_row: Popularity<'a>,
    pub popularity_neighbor: Popularity<'a>,
}

/// Row sums of `f(x)` in f64, rows in parallel (each row sequential).
fn row_sums(m: &Csr, f: impl Fn(f32) -> f64 + Sync) -> Vec<f64> {
    m.indptr
        .par_windows(2)
        .map(|w| {
            let row = &m.data[w[0] as usize..w[1] as usize];
            row.iter().map(|&x| f(x)).sum()
        })
        .collect()
}

/// Column sums of `f(x)` in f64, in data order.
// ponytail: serial O(nnz) (~0.3 s est. on Y500M, U3); per-chunk partials
// combined in a fixed order if a profile shows it
fn col_sums(m: &Csr, n_cols: usize, f: impl Fn(f32) -> f64) -> Vec<f64> {
    let mut s = vec![0.0f64; n_cols];
    for (&c, &x) in m.indices.iter().zip(&m.data) {
        s[c as usize] += f(x);
    }
    s
}

fn cast(v: impl IntoIterator<Item = f64>) -> Vec<f32> {
    v.into_iter().map(|x| x as f32).collect()
}

/// The terms `p` uses: tversky = sums of squares; cosine = (sums of squares +
/// additive)^c; popularity = `popularity_terms`' (taken before the input step).
pub(crate) fn norms(
    m1: &Csr,
    m2: &Csr,
    n_cols: usize,
    p: &Params,
    t: &Terms,
    (x_popularity, y_popularity): (Option<Vec<f32>>, Option<Vec<f32>>),
) -> Owned {
    let mut out = Owned {
        x_popularity,
        y_popularity,
        ..Owned::default()
    };
    if p.tversky_weight != 0.0 || p.cosine_weight != 0.0 {
        let sq = |x: f32| f64::from(x) * f64::from(x);
        let (x_sq, y_sq) = (row_sums(m1, sq), col_sums(m2, n_cols, sq));
        if p.cosine_weight != 0.0 {
            let a = f64::from(t.additive_shrink);
            let pow = |s: &[f64], c: f32| cast(s.iter().map(|&s| (s + a).powf(f64::from(c))));
            out.x_cosine = Some(pow(&x_sq, t.cosine_row_exponent));
            out.y_cosine = Some(pow(&y_sq, t.cosine_neighbor_exponent));
        }
        if p.tversky_weight != 0.0 {
            out.x_tversky = Some(cast(x_sq));
            out.y_tversky = Some(cast(y_sq));
        }
    }
    out
}

/// The popularity terms `pop^exponent` (x per m1 row, y per m2 column) when
/// `popularity_weight != 0`, else None: 'none' = ones, 'sum' = sums of |x| of
/// the values given (the driver calls this before the input step), or the
/// custom weights.
pub(crate) fn popularity_terms(
    m1: &Csr,
    m2: &Csr,
    n_cols: usize,
    p: &Params,
    t: &Terms,
) -> (Option<Vec<f32>>, Option<Vec<f32>>) {
    if p.popularity_weight == 0.0 {
        return (None, None);
    }
    let abs = |x: f32| f64::from(x.abs());
    let n_rows = m1.indptr.len() - 1;
    (
        Some(popularity(
            t.popularity_row,
            t.popularity_row_exponent,
            n_rows,
            || row_sums(m1, abs),
        )),
        Some(popularity(
            t.popularity_neighbor,
            t.popularity_neighbor_exponent,
            n_cols,
            || col_sums(m2, n_cols, abs),
        )),
    )
}

/// Popularity weights `pop^power`: ones, `sums()` or the custom weights.
/// Power 0 is ones without the sums (x^0 = 1, 0^0 = 1: the same bits), e.g.
/// rp3beta's row side.
fn popularity(pop: Popularity, power: f32, n: usize, sums: impl FnOnce() -> Vec<f64>) -> Vec<f32> {
    if power == 0.0 {
        return vec![1.0; n];
    }
    let power = f64::from(power);
    match pop {
        Popularity::None => vec![1.0; n],
        Popularity::Sum => cast(sums().into_iter().map(|s| s.powf(power))),
        Popularity::Weights(w) => cast(w.iter().map(|&w| f64::from(w).powf(power))),
    }
}

/// Popularity-only weights (rp3beta) through the cosine slots: the kernel's COSINE
/// mode instead of FULL, same bits (both compute `l * (x * y)`; FULL's den
/// adds only zeros to it). A bayesian shrink stays FULL (kernel's choice).
pub(crate) fn popularity_as_cosine(p: &mut Params, n: &mut Owned) {
    if p.tversky_weight == 0.0 && p.cosine_weight == 0.0 && p.popularity_weight != 0.0 {
        (p.cosine_weight, p.popularity_weight) = (p.popularity_weight, 0.0);
        n.x_cosine = n.x_popularity.take();
        n.y_cosine = n.y_popularity.take();
    }
}

/// One side's input step on the call's copy, in place: rows l1-normalized
/// (transition probabilities) with `InputNorm::L1`, then every value raised to the
/// exponent keeping its sign (`sign(x) |x|^exponent`; skipped at 1).
pub(crate) fn input(m: &mut Csr, norm: InputNorm, exponent: f32) {
    if norm == InputNorm::L1 {
        // Rows only: the column count is unused (the driver checked the structure)
        normalize_checked(Norm::L1, Axis::Rows, &mut m.data, &m.indices, &m.indptr, 0);
    }
    if exponent != 1.0 {
        m.data
            .par_iter_mut()
            .for_each(|x| *x = x.abs().powf(exponent).copysign(*x));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // [[1, -2], [0, 3]] (m1 rows; also m2 = 2 x 2, columns 0 and 1)
    fn m() -> Csr {
        Csr {
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            data: vec![1.0, -2.0, 3.0],
            n_cols: 2,
        }
    }

    fn terms() -> Terms<'static> {
        Terms {
            cosine_row_exponent: 0.5,
            cosine_neighbor_exponent: 1.0,
            popularity_row_exponent: 1.0,
            popularity_neighbor_exponent: 2.0,
            additive_shrink: 1.0,
            popularity_row: Popularity::Sum,
            popularity_neighbor: Popularity::Sum,
        }
    }

    #[test]
    fn terms_from_f64_sums() {
        let p = Params {
            tversky_weight: 1.0,
            cosine_weight: 1.0,
            popularity_weight: 1.0,
            ..Params::default()
        };
        let pop = popularity_terms(&m(), &m(), 2, &p, &terms());
        let n = norms(&m(), &m(), 2, &p, &terms(), pop);
        assert_eq!(n.x_tversky.unwrap(), [5.0, 9.0]);
        assert_eq!(n.y_tversky.unwrap(), [1.0, 13.0]);
        // (5 + 1)^0.5, (9 + 1)^0.5; columns (1 + 1)^1, (13 + 1)^1
        assert_eq!(
            n.x_cosine.unwrap(),
            [6f64.sqrt() as f32, 10f64.sqrt() as f32]
        );
        assert_eq!(n.y_cosine.unwrap(), [2.0, 14.0]);
        assert_eq!(n.x_popularity.unwrap(), [3.0, 3.0]); // sums of |x|, ^1
        assert_eq!(n.y_popularity.unwrap(), [1.0, 25.0]); // (1, 5)^2
        // unused terms stay None
        let n = norms(&m(), &m(), 2, &Params::default(), &terms(), (None, None));
        assert!(n.x_tversky.is_none() && n.x_cosine.is_none() && n.y_popularity.is_none());
        let none = popularity_terms(&m(), &m(), 2, &Params::default(), &terms());
        assert!(
            none.0.is_none() && none.1.is_none(),
            "popularity_weight = 0: no sums"
        );
    }

    #[test]
    fn popularity_none_custom_and_power_zero() {
        let p = Params {
            popularity_weight: 1.0,
            ..Params::default()
        };
        let w = [2.0f32, 3.0];
        let t = Terms {
            popularity_row: Popularity::None,
            popularity_neighbor: Popularity::Weights(&w),
            ..terms()
        };
        let (x, y) = popularity_terms(&m(), &m(), 2, &p, &t);
        assert_eq!(x.unwrap(), [1.0, 1.0]);
        assert_eq!(y.unwrap(), [4.0, 9.0]);
        let t = Terms {
            popularity_row_exponent: 0.0,
            ..terms()
        };
        let (x, _) = popularity_terms(&m(), &m(), 2, &p, &t);
        assert_eq!(x.unwrap(), [1.0, 1.0], "'sum'^0: ones");
    }

    #[test]
    fn popularity_only_moves_to_cosine_slots() {
        let mut p = Params {
            popularity_weight: 2.0,
            ..Params::default()
        };
        let mut n = Owned {
            x_popularity: Some(vec![1.0]),
            y_popularity: Some(vec![2.0]),
            ..Owned::default()
        };
        popularity_as_cosine(&mut p, &mut n);
        assert_eq!((p.cosine_weight, p.popularity_weight), (2.0, 0.0));
        assert_eq!((n.x_cosine, n.y_cosine), (Some(vec![1.0]), Some(vec![2.0])));
        assert!(n.x_popularity.is_none() && n.y_popularity.is_none());
    }

    #[test]
    fn input_l1_then_power_keeping_signs() {
        let run = |norm, exponent| {
            let mut a = m();
            input(&mut a, norm, exponent);
            a.data
        };
        // close, not equal: Miri adds random error to powf (a few ulps:
        // -3.9999986 for -4 seen on CI), so relative to the value
        let close = |d: Vec<f32>, want: [f32; 3]| {
            assert!(
                d.iter()
                    .zip(&want)
                    .all(|(x, w)| (x - w).abs() <= 1e-5 * w.abs().max(1.0)),
                "{d:?}"
            );
        };
        close(
            run(InputNorm::L1, 0.5),
            [(1.0f32 / 3.0).sqrt(), -(2.0f32 / 3.0).sqrt(), 1.0],
        );
        close(run(InputNorm::None, 2.0), [1.0, -4.0, 9.0]);
        assert_eq!(run(InputNorm::L1, 1.0), [1.0 / 3.0, -2.0 / 3.0, 1.0]);
        assert_eq!(run(InputNorm::None, 1.0), m().data, "default: unchanged");
    }

    #[test]
    fn permute_y_and_count() {
        let mut n = Owned {
            y_cosine: Some(vec![1.0, 2.0, 3.0]),
            y_popularity: Some(vec![4.0, 5.0, 6.0]),
            ..Owned::default()
        };
        n.permute_y(&[2, 0, 1]);
        assert_eq!(n.y_cosine.as_deref(), Some(&[3.0, 1.0, 2.0][..]));
        assert_eq!(n.y_popularity.as_deref(), Some(&[6.0, 4.0, 5.0][..]));
        assert_eq!(n.y_arrays(), 2);
    }
}
