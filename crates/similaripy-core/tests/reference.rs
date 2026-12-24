//! Property test: the S-Plus driver (`similarity`) against a dense f64
//! reference, through the public API. The kernel's own test is a unit test
//! (`src/kernel/reference.rs`).

use proptest::prelude::*;

struct Csr {
    indptr: Vec<i64>,
    indices: Vec<i32>,
    data: Vec<f32>,
    n_cols: usize,
}

impl Csr {
    fn sparse(&self) -> similaripy_core::preprocessing::Sparse<'_> {
        let shape = (self.indptr.len() - 1, self.n_cols);
        similaripy_core::preprocessing::Sparse::csr(shape, &self.indptr, &self.indices, &self.data)
    }
}

fn to_csr(dense: &[Vec<f32>]) -> Csr {
    let mut m = Csr {
        indptr: vec![0],
        indices: vec![],
        data: vec![],
        n_cols: dense.first().map_or(0, Vec::len),
    };
    for row in dense {
        for (c, &v) in row.iter().enumerate() {
            if v != 0.0 {
                m.indices.push(c as i32);
                m.data.push(v);
            }
        }
        m.indptr.push(m.indices.len() as i64);
    }
    m
}

fn dense(rows: usize, cols: usize) -> impl Strategy<Value = Vec<Vec<f32>>> {
    // Small integers keep every dot product exact in f32; negative ones (signed
    // input) make sums cancel to exactly 0.0 (re-pushed columns, dropped
    // zero scores) and give negative scores, never results.
    let cell = prop_oneof![
        3 => Just(0.0f32),
        2 => (1u8..4).prop_map(f32::from),
        1 => (-3i8..0).prop_map(f32::from),
    ];
    prop::collection::vec(prop::collection::vec(cell, cols), rows)
}

/// Miri: 4 cases and no persisted seeds. Replaying the regression file cost
/// ~7 s per proptest test under Miri (each test replays every seed in the
/// file); the normal run still replays them.
fn proptest_cases(cases: u32) -> ProptestConfig {
    if cfg!(miri) {
        ProptestConfig {
            cases: 4,
            failure_persistence: None,
            ..ProptestConfig::default()
        }
    } else {
        ProptestConfig::with_cases(cases)
    }
}

mod driver {
    use super::{Csr, dense, proptest_cases, to_csr};
    use proptest::prelude::*;
    use similaripy_core::BlockSize;
    use similaripy_core::similarity::{
        ColumnOrder, InputNorm, Options, Popularity, Selector, Shrink, similarity,
    };

    const RTOL: f64 = 1e-4;
    const EPS: f64 = f32::EPSILON as f64;

    #[derive(Debug, Clone)]
    enum Sel {
        Ids(Vec<i64>),
        Matrix(Vec<Vec<f32>>),
    }

    #[derive(Debug, Clone)]
    enum PopSpec {
        None,
        Sum,
        Weights(Vec<f32>),
    }

    /// One similarity's options, as the Python wrappers set them.
    #[derive(Debug, Clone)]
    struct Config {
        name: &'static str,
        w: W,
        c: (f32, f32),
        p: (f32, f32),
        pop: (PopSpec, PopSpec),
        /// (norm, exponent) of the input step, per side.
        inputs: [(InputNorm, f32); 2],
    }

    /// The scoring weights.
    #[derive(Debug, Clone, Copy)]
    struct W {
        tversky_weight: f32,
        cosine_weight: f32,
        popularity_weight: f32,
        tversky_alpha: f32,
        tversky_beta: f32,
        threshold: f32,
        shrink: Shrink,
    }

    impl W {
        fn new() -> Self {
            W {
                tversky_weight: 0.0,
                cosine_weight: 0.0,
                popularity_weight: 0.0,
                tversky_alpha: 1.0,
                tversky_beta: 1.0,
                threshold: 0.0,
                shrink: Shrink::None,
            }
        }

        /// (stabilized, bayesian, additive), the rule of `Shrink`: a shrink
        /// that can do nothing is ignored.
        fn shrinks(&self) -> (f64, f64, f64) {
            let cosine = self.cosine_weight != 0.0;
            let den = cosine || self.tversky_weight != 0.0 || self.popularity_weight != 0.0;
            match self.shrink {
                Shrink::Stabilized(x) if den => (f64::from(x), 0.0, 0.0),
                Shrink::Bayesian(x) => (0.0, f64::from(x), 0.0),
                Shrink::Additive(x) if cosine => (0.0, 0.0, f64::from(x)),
                _ => (0.0, 0.0, 0.0),
            }
        }
    }

    #[derive(Debug)]
    struct Case {
        m1: Vec<Vec<f32>>,
        m2: Vec<Vec<f32>>,
        cfg: Config,
        binary: bool,
        k: usize,
        targets: Option<Vec<i64>>,
        filter: Option<Sel>,
        target: Option<Sel>,
        block: BlockSize,
        order: ColumnOrder,
    }

    fn pop(n: usize) -> impl Strategy<Value = PopSpec> {
        prop_oneof![
            Just(PopSpec::None),
            Just(PopSpec::Sum),
            prop::collection::vec(0.5f32..2.0, n).prop_map(PopSpec::Weights),
        ]
    }

    fn config(r: usize, n: usize, signed: bool) -> impl Strategy<Value = Config> {
        let w = || prop_oneof![Just(0.0f32), 0.125f32..2.0];
        let frac = 0.125f32..0.875;
        (
            0usize..9,
            (w(), w(), w(), w(), w(), w()),
            (frac.clone(), 0.125f32..1.5, 0.125f32..1.5),
            (
                prop_oneof![Just(1.0f32), Just(0.5)],
                0.0f32..1.0,
                any::<(bool, bool)>(),
            ),
            (pop(r), pop(n)),
            0usize..4,
        )
            .prop_map(
                move |(
                    kind,
                    (tversky_weight, cosine_weight, popularity_weight, ss, bs, add),
                    (a, e1, e2), // an exponent pair (cosine or popularity)
                    (pw, thr, (l1_row, l1_neighbor)),
                    pops,
                    shrink,
                )| {
                    let mut p = W::new();
                    let mut cfg = Config {
                        name: "",
                        w: p,
                        c: (0.5, 0.5),
                        p: (0.0, 0.0),
                        pop: (PopSpec::None, PopSpec::None),
                        inputs: [(InputNorm::None, 1.0); 2],
                    };
                    let walk = (InputNorm::L1, pw);
                    let norm = |l1| if l1 { InputNorm::L1 } else { InputNorm::None };
                    p.threshold = if thr < 0.3 { 0.0 } else { thr };
                    match kind {
                        0 => cfg.name = "dot_product",
                        1 => {
                            cfg.name = "cosine";
                            (p.cosine_weight, p.shrink) = (1.0, Shrink::Additive(add));
                        }
                        2 => {
                            cfg.name = "asymmetric_cosine";
                            p.cosine_weight = 1.0;
                            cfg.c = (a, 1.0 - a);
                        }
                        3 => {
                            cfg.name = "tversky";
                            (p.tversky_weight, p.tversky_alpha, p.tversky_beta) = (1.0, a, 1.0 - a);
                        }
                        4 => {
                            cfg.name = "jaccard";
                            p.tversky_weight = 1.0;
                        }
                        5 => {
                            cfg.name = "dice";
                            (p.tversky_weight, p.tversky_alpha, p.tversky_beta) = (1.0, 0.5, 0.5);
                        }
                        6 => {
                            cfg.name = "p3alpha";
                            cfg.inputs = [walk, walk];
                        }
                        7 => {
                            cfg.name = "rp3beta";
                            p.popularity_weight = 1.0;
                            cfg.p = (0.0, e2);
                            cfg.pop = (PopSpec::Sum, PopSpec::Sum);
                            cfg.inputs = [walk, walk];
                        }
                        _ => {
                            cfg.name = "s_plus";
                            (p.tversky_weight, p.cosine_weight, p.popularity_weight) =
                                (tversky_weight, cosine_weight, popularity_weight);
                            // any shrink with any weights: the ones that can do nothing are ignored
                            p.shrink = match shrink {
                                0 => Shrink::None,
                                1 => Shrink::Stabilized(ss),
                                2 => Shrink::Bayesian(bs),
                                _ => Shrink::Additive(add),
                            };
                            cfg.inputs = [(norm(l1_row), pw), (norm(l1_neighbor), e1)];
                            cfg.c = (e1, e2);
                            cfg.p = (e1, e2);
                            cfg.pop = pops;
                        }
                    }
                    if signed && matches!(p.shrink, Shrink::Bayesian(_)) {
                        p.shrink = Shrink::None;
                    }
                    cfg.w = p;
                    cfg
                },
            )
    }

    fn sel(r: usize, n: usize, any_empty: bool) -> impl Strategy<Value = Option<Sel>> {
        let ids = prop::collection::vec(0..n as i64, if any_empty { 0 } else { 1 }..=n);
        let mask = prop::collection::vec(
            prop::collection::vec(prop_oneof![Just(0.0f32), Just(1.0f32), Just(-1.0f32)], n),
            r,
        );
        prop::option::of(prop_oneof![
            ids.prop_map(Sel::Ids),
            mask.prop_map(Sel::Matrix)
        ])
    }

    fn case() -> impl Strategy<Value = Case> {
        (1usize..6, 1usize..6, 1usize..9, any::<bool>()).prop_flat_map(|(r, m, n, signed)| {
            let abs = move |d: Vec<Vec<f32>>| {
                d.into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|v| if signed { v } else { v.abs() })
                            .collect()
                    })
                    .collect::<Vec<Vec<f32>>>()
            };
            (
                dense(r, m).prop_map(abs),
                dense(m, n).prop_map(abs),
                config(r, n, signed),
                any::<bool>(),
                1..=n,
                prop::option::of(prop::collection::vec(0..r as i64, 0..=2 * r)),
                (sel(r, n, true), sel(r, n, false)),
                prop_oneof![
                    Just(BlockSize::Off),
                    Just(BlockSize::Auto),
                    (1..=n).prop_map(|b| BlockSize::Size(b.try_into().unwrap()))
                ],
                prop_oneof![
                    Just(ColumnOrder::Auto),
                    Just(ColumnOrder::Popularity),
                    Just(ColumnOrder::Original)
                ],
            )
                .prop_map(
                    |(m1, m2, cfg, binary, k, targets, (filter, target), block, order)| Case {
                        m1,
                        m2,
                        cfg,
                        binary,
                        k,
                        targets,
                        filter,
                        target,
                        block,
                        order,
                    },
                )
        })
    }

    fn pop_of(p: &PopSpec) -> Popularity<'_> {
        match p {
            PopSpec::None => Popularity::None,
            PopSpec::Sum => Popularity::Sum,
            PopSpec::Weights(w) => Popularity::Weights(w),
        }
    }

    /// A selector matrix's CSR, made before the options borrow it.
    fn matrix(s: &Option<Sel>) -> Option<Csr> {
        match s {
            Some(Sel::Matrix(m)) => Some(to_csr(m)),
            _ => None,
        }
    }

    fn selector<'a>(s: &'a Option<Sel>, m: &'a Option<Csr>) -> Option<Selector<'a>> {
        s.as_ref().map(|s| match (s, m) {
            (Sel::Matrix(_), Some(m)) => Selector::Matrix(m.sparse()),
            (Sel::Ids(ids), _) => Selector::Ids(ids),
            (Sel::Matrix(_), None) => unreachable!(),
        })
    }

    /// Column `c` of row `t` selected by a selector (None = no constraint).
    fn selected(s: &Option<Sel>, t: usize, c: usize) -> Option<bool> {
        s.as_ref().map(|s| match s {
            Sel::Ids(ids) => ids.contains(&(c as i64)),
            Sel::Matrix(m) => m[t][c] != 0.0,
        })
    }

    /// The pipeline in f64 on dense matrices: values after binary + the input step, and
    /// the x / y terms [tversky, cosine, popularity].
    type Dense = Vec<Vec<f64>>;

    fn prepare(c: &Case) -> (Dense, Dense, [Vec<f64>; 3], [Vec<f64>; 3]) {
        let f64s = |d: &[Vec<f32>]| -> Vec<Vec<f64>> {
            d.iter()
                .map(|r| {
                    r.iter()
                        .map(|&v| {
                            if c.binary && v != 0.0 {
                                1.0
                            } else {
                                f64::from(v)
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let (mut a, mut b) = (f64s(&c.m1), f64s(&c.m2));
        let (m, n) = (b.len(), b[0].len());
        let col_abs = |b: &[Vec<f64>]| -> Vec<f64> {
            (0..n)
                .map(|j| (0..m).map(|u| b[u][j].abs()).sum())
                .collect()
        };
        // popularity: the raw values, before the input step
        let x_sums: Vec<f64> = a
            .iter()
            .map(|row| row.iter().map(|x| x.abs()).sum())
            .collect();
        let y_sums = col_abs(&b);
        let input = |d: &mut Dense, (norm, exponent): (InputNorm, f32)| {
            for row in d.iter_mut() {
                let s: f64 = row.iter().map(|x| x.abs()).sum();
                for x in row.iter_mut() {
                    if norm == InputNorm::L1 && s != 0.0 {
                        *x /= s;
                    }
                    *x = x.abs().powf(f64::from(exponent)).copysign(*x);
                }
            }
        };
        input(&mut a, c.cfg.inputs[0]);
        input(&mut b, c.cfg.inputs[1]);
        let (cosine_row_exponent, cosine_neighbor_exponent) =
            (f64::from(c.cfg.c.0), f64::from(c.cfg.c.1));
        let (popularity_row_exponent, popularity_neighbor_exponent) =
            (f64::from(c.cfg.p.0), f64::from(c.cfg.p.1));
        let add = c.cfg.w.shrinks().2;
        let xsq: Vec<f64> = a
            .iter()
            .map(|row| row.iter().map(|x| x * x).sum())
            .collect();
        let ysq: Vec<f64> = (0..n)
            .map(|j| (0..m).map(|u| b[u][j] * b[u][j]).sum())
            .collect();
        let popularity = |p: &PopSpec, sums: Vec<f64>, e: f64| -> Vec<f64> {
            match p {
                PopSpec::None => vec![1.0; sums.len()],
                PopSpec::Sum => sums.iter().map(|s| s.powf(e)).collect(),
                PopSpec::Weights(w) => w.iter().map(|&w| f64::from(w).powf(e)).collect(),
            }
        };
        let xd = popularity(&c.cfg.pop.0, x_sums, popularity_row_exponent);
        let yd = popularity(&c.cfg.pop.1, y_sums, popularity_neighbor_exponent);
        let x = [
            xsq.clone(),
            xsq.iter()
                .map(|s| (s + add).powf(cosine_row_exponent))
                .collect(),
            xd,
        ];
        let y = [
            ysq.clone(),
            ysq.iter()
                .map(|s| (s + add).powf(cosine_neighbor_exponent))
                .collect(),
            yd,
        ];
        (a, b, x, y)
    }

    /// A reference score and its tolerance; None: too close to 0 to judge
    /// (the f32 sum may land on either side).
    fn score(
        p: &W,
        x: [f64; 3],
        y: [f64; 3],
        xy: f64,
        xy_abs: f64,
        m: usize,
    ) -> Option<(f64, f64)> {
        let tol_xy = 64.0 * EPS * (m as f64 + 4.0) * xy_abs;
        if xy.abs() <= tol_xy {
            return None;
        }
        let [
            tversky_weight,
            cosine_weight,
            popularity_weight,
            tversky_alpha,
            tversky_beta,
        ] = [
            p.tversky_weight,
            p.cosine_weight,
            p.popularity_weight,
            p.tversky_alpha,
            p.tversky_beta,
        ]
        .map(f64::from);
        let (ss, bs, _) = p.shrinks();
        let pw = xy;
        let tv = tversky_weight * (tversky_alpha * (x[0] - xy) + tversky_beta * (y[0] - xy) + xy);
        let (cs, dp) = (cosine_weight * x[1] * y[1], popularity_weight * x[2] * y[2]);
        let den = tv + cs + dp + ss;
        let has_den =
            tversky_weight != 0.0 || cosine_weight != 0.0 || popularity_weight != 0.0 || ss != 0.0;
        let mut v = if !has_den {
            pw
        } else if den != 0.0 {
            pw / den
        } else {
            0.0
        };
        if bs != 0.0 {
            v *= pw / (pw + bs);
        }
        let terms = tversky_weight
            * (tversky_alpha * (x[0] + xy.abs()) + tversky_beta * (y[0] + xy.abs()) + xy.abs())
            + cs.abs()
            + dp.abs()
            + ss;
        let cond = if has_den && den != 0.0 {
            terms / den.abs()
        } else {
            1.0
        };
        let rel = RTOL + 64.0 * EPS * cond + (3.0 + cond) * tol_xy / xy.abs();
        Some((v, 1e-6 + v.abs() * rel))
    }

    fn check(c: &Case) -> Result<(), TestCaseError> {
        let (r, n) = (c.m1.len(), c.m2[0].len());
        let p = c.cfg.w;
        let (filter, target) = (matrix(&c.filter), matrix(&c.target));
        let opts = Options {
            k: c.k,
            tversky_weight: p.tversky_weight,
            cosine_weight: p.cosine_weight,
            popularity_weight: p.popularity_weight,
            tversky_alpha: p.tversky_alpha,
            tversky_beta: p.tversky_beta,
            shrink: p.shrink,
            threshold: p.threshold,
            cosine_row_exponent: c.cfg.c.0,
            cosine_neighbor_exponent: c.cfg.c.1,
            popularity_row_exponent: c.cfg.p.0,
            popularity_neighbor_exponent: c.cfg.p.1,
            popularity_row: pop_of(&c.cfg.pop.0),
            popularity_neighbor: pop_of(&c.cfg.pop.1),
            binary: c.binary,
            input_row_norm: c.cfg.inputs[0].0,
            input_neighbor_norm: c.cfg.inputs[1].0,
            input_row_exponent: c.cfg.inputs[0].1,
            input_neighbor_exponent: c.cfg.inputs[1].1,
            rows: c.targets.as_deref(),
            exclude_neighbors: selector(&c.filter, &filter),
            include_neighbors: selector(&c.target, &target),
            block_size: c.block,
            column_order: c.order,
        };
        let (m1, m2) = (to_csr(&c.m1), to_csr(&c.m2));
        let res = similarity(m1.sparse(), m2.sparse(), &opts);
        let selects_nothing = match &c.target {
            Some(Sel::Matrix(m)) => m.iter().flatten().all(|&v| v == 0.0),
            _ => false,
        };
        if selects_nothing {
            let e = res.err().map(|e| e.to_string()).unwrap_or_default();
            prop_assert!(e.contains("include_neighbors is empty"), "{e:?}");
            return Ok(());
        }
        let out = res.map_err(|e| TestCaseError::fail(format!("{}: {e}", c.cfg.name)))?;
        let csr = &out;
        prop_assert_eq!(csr.indptr().len(), r + 1);
        let (a, b, x, y) = prepare(c);
        let m = b.len();
        let thr = f64::from(p.threshold);
        for t in 0..r {
            let got: Vec<(usize, f64)> = (csr.indptr()[t] as usize..csr.indptr()[t + 1] as usize)
                .map(|j| (csr.indices()[j] as usize, f64::from(csr.data()[j])))
                .collect();
            let targeted = c.targets.as_ref().is_none_or(|ts| ts.contains(&(t as i64)));
            if !targeted {
                prop_assert!(got.is_empty(), "{}: row {t} not targeted", c.cfg.name);
                continue;
            }
            prop_assert!(
                got.windows(2).all(|w| w[0].0 < w[1].0),
                "row {t}: not sorted"
            );
            // per eligible column: Some((score, tol)) or None (score ~ 0)
            let mut ref_of = vec![None; n];
            let (mut sure, mut maybe) = (vec![], vec![]);
            for col in 0..n {
                let touched = (0..m).any(|u| a[t][u] != 0.0 && b[u][col] != 0.0);
                let ok = selected(&c.filter, t, col) != Some(true)
                    && selected(&c.target, t, col) != Some(false);
                if !touched || !ok {
                    continue;
                }
                let xy: f64 = (0..m).map(|u| a[t][u] * b[u][col]).sum();
                let xy_abs: f64 = (0..m).map(|u| (a[t][u] * b[u][col]).abs()).sum();
                let s = score(
                    &p,
                    [x[0][t], x[1][t], x[2][t]],
                    [y[0][col], y[1][col], y[2][col]],
                    xy,
                    xy_abs,
                    m,
                );
                ref_of[col] = Some(s);
                match s {
                    None => maybe.push(col),
                    Some((v, tol)) if v > thr.max(0.0) + tol => sure.push(col),
                    Some((v, tol)) if (v - thr).abs() <= tol || v.abs() <= tol => maybe.push(col),
                    Some(_) => {}
                }
            }
            let name = c.cfg.name;
            let (lo, hi) = (c.k.min(sure.len()), c.k.min(sure.len() + maybe.len()));
            prop_assert!(
                (lo..=hi).contains(&got.len()),
                "{name} row {t}: {} results, want {lo}..={hi}",
                got.len()
            );
            let value = |col: usize| ref_of[col].flatten().unwrap_or((0.0, 0.0));
            for &(col, v) in &got {
                prop_assert!(
                    sure.contains(&col) || maybe.contains(&col),
                    "{name} row {t}: col {col} not eligible ({v})"
                );
                prop_assert!(
                    v > 0.0 && v >= thr - 1e-9,
                    "{name} row {t}: col {col} = {v} below threshold"
                );
                if let Some(Some((want, tol))) = ref_of[col] {
                    prop_assert!(
                        (v - want).abs() <= tol,
                        "{name} row {t} col {col}: {v} vs {want} (tol {tol})"
                    );
                }
            }
            for &s in sure.iter().filter(|s| !got.iter().any(|g| g.0 == **s)) {
                prop_assert!(
                    got.len() == c.k,
                    "{name} row {t}: sure col {s} missing with room left"
                );
                let (vs, ts) = value(s);
                for &(o, _) in &got {
                    let (vo, to) = value(o);
                    prop_assert!(
                        vs <= vo + ts + to,
                        "{name} row {t}: col {s} ({vs}) lost to col {o} ({vo})"
                    );
                }
            }
        }
        Ok(())
    }

    proptest! {
        // Miri runs ~1000x slower: a few cases still go through every step.
        #![proptest_config(proptest_cases(2000))]
        #[test]
        fn similarity_matches_dense_reference(c in case()) {
            check(&c)?;
        }
    }

    fn csr(rows: &[&[f32]]) -> Csr {
        to_csr(&rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
    }

    fn err(m1: Csr, m2: Csr, o: Options) -> String {
        match similarity(m1.sparse(), m2.sparse(), &o) {
            Ok(_) => panic!("expected an error"),
            Err(e) => e.to_string(),
        }
    }

    // Finite is checked before binary and the input step: p3alpha(binary=True)
    // no longer turns NaN into 1.0.
    #[test]
    fn non_finite_rejected_before_binary_and_input() {
        for input_row_norm in [InputNorm::None, InputNorm::L1] {
            let o = Options {
                binary: true,
                input_row_norm,
                ..Options::dot_product()
            };
            let e = err(csr(&[&[f32::NAN, 1.0]]), csr(&[&[1.0], &[1.0]]), o);
            assert!(e.contains("matrix1 values must be finite"), "{e}");
        }
    }

    #[test]
    fn phases_and_rows() {
        use similaripy_core::similarity::{Phase, Progress, similarity_with_progress};
        #[derive(Default)]
        struct Seen {
            phases: std::sync::Mutex<Vec<Phase>>,
            rows: std::sync::atomic::AtomicUsize,
        }
        impl Progress for Seen {
            fn row(&self) {
                assert!(rayon::current_thread_index().is_some(), "on a worker");
                self.rows.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            fn phase(&self, p: Phase) {
                self.phases.lock().unwrap().push(p);
            }
        }
        let seen = Seen::default();
        let o = Options {
            rows: Some(&[1, 1]),
            ..Options::dot_product()
        };
        let out = similarity_with_progress(
            csr(&[&[1.0, 0.0], &[0.0, 2.0]]).sparse(),
            csr(&[&[1.0, 1.0], &[3.0, 0.0]]).sparse(),
            &o,
            &seen,
        )
        .unwrap();
        assert_eq!(
            *seen.phases.lock().unwrap(),
            [Phase::Prep, Phase::Compute { rows: 1 }]
        );
        assert_eq!(
            seen.rows.into_inner(),
            1,
            "duplicate target rows computed once"
        );
        assert_eq!(out.indptr(), [0, 0, 1]);
        assert_eq!((out.indices(), out.data()), (&[0][..], &[6.0][..]));

        // No columns: every row is still reported.
        let seen = Seen::default();
        let no_ids: [i32; 0] = [];
        let no_values: [f32; 0] = [];
        let none =
            similaripy_core::preprocessing::Sparse::csr((2, 0), &[0, 0, 0], &no_ids, &no_values);
        let out = similarity_with_progress(
            csr(&[&[1.0, 0.0], &[0.0, 2.0]]).sparse(),
            none,
            &Options::dot_product(),
            &seen,
        )
        .unwrap();
        assert_eq!((out.shape(), out.nnz()), ((2, 0), 0));
        assert_eq!(seen.rows.into_inner(), 2);
    }

    // binary + an l1 step (here the neighbor side only): the values after it
    // are probabilities, so the tversky rule still applies (x = 1, y = 0.25:
    // den = 2 * 0.0625 - 0.25 < 0).
    #[test]
    fn tversky_rule_applies_after_a_binary_l1_step() {
        let o = Options {
            binary: true,
            input_neighbor_norm: InputNorm::L1,
            tversky_weight: 1.0,
            tversky_alpha: 0.0,
            tversky_beta: 2.0,
            ..Options::dot_product()
        };
        let m2 = csr(&[&[2.0, 3.0, 4.0, 5.0]]);
        let e = err(csr(&[&[7.0]]), m2, o);
        assert!(e.contains("denominator <= 0 on some pairs"), "{e}");
    }

    #[test]
    fn signed_and_shape_rules_reach_the_caller() {
        let signed = || csr(&[&[1.0, -1.0]]);
        let o = Options {
            shrink: Shrink::Bayesian(1.0),
            ..Options::dot_product()
        };
        assert!(err(signed(), csr(&[&[1.0], &[1.0]]), o).contains("not supported on signed input"));
        let o = Options {
            rows: Some(&[1]),
            ..Options::dot_product()
        };
        assert!(
            err(signed(), csr(&[&[1.0], &[1.0]]), o).contains("rows must be positions in [0, 1)")
        );
        let o = Options {
            include_neighbors: Some(Selector::Ids(&[])),
            ..Options::dot_product()
        };
        assert!(err(signed(), csr(&[&[1.0], &[1.0]]), o).contains("include_neighbors is empty"));
        // m1 column 1 has no m2 row
        let e = err(signed(), csr(&[&[1.0]]), Options::dot_product());
        assert!(
            e.contains("matrix1.shape[1]=2 must equal matrix2.shape[0]=1"),
            "{e}"
        );
    }

    // Any input is copied canonical inside: an unsorted row with a duplicate
    // and a stored zero scores as its canonical form (cosine: the norms see
    // the summed value, the zero is no entry).
    #[test]
    fn non_canonical_input_scores_as_canonical() {
        use similaripy_core::preprocessing::Sparse;
        // m1 = [[0, 3, 1], [2, 0, 0]] stored as row 0: (2, 1), (1, 1), (1, 2), (0, 0)
        let messy = Sparse::csr(
            (2, 3),
            &[0i64, 4, 5],
            &[2i64, 1, 1, 0, 0],
            &[1.0f32, 1.0, 2.0, 0.0, 2.0],
        );
        let clean = csr(&[&[0.0, 3.0, 1.0], &[2.0, 0.0, 0.0]]);
        let m2 = csr(&[&[1.0, 0.0], &[1.0, 1.0], &[0.0, 1.0]]);
        let run = |m1| similarity(m1, m2.sparse(), &Options::cosine()).unwrap();
        let (a, b) = (run(messy), run(clean.sparse()));
        assert_eq!((a.indptr(), a.indices()), (b.indptr(), b.indices()));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a.data()), bits(b.data()));
        assert_eq!(a.shape(), (2, 2));
    }

    // A shrink that can do nothing is ignored (D135), bit for bit: stabilized
    // without a denominator term, additive without a cosine term. One that can
    // act does.
    #[test]
    fn shrink_that_can_do_nothing_is_ignored() {
        let (x, y) = (
            csr(&[&[1.0, 2.0, 0.0], &[0.0, 1.0, 3.0]]),
            csr(&[&[1.0, 0.0], &[2.0, 1.0], &[0.0, 4.0]]),
        );
        let bits = |o: Options| {
            let out = similarity(x.sparse(), y.sparse(), &o).unwrap();
            (
                out.indices().to_vec(),
                out.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            )
        };
        let with = |shrink, base: fn() -> Options<'static>| Options { shrink, ..base() };
        let dot = bits(Options::dot_product());
        assert_eq!(
            bits(with(Shrink::Stabilized(5.0), Options::dot_product)),
            dot
        );
        assert_eq!(bits(with(Shrink::Additive(5.0), Options::dot_product)), dot);
        let jaccard = bits(Options::jaccard());
        assert_eq!(bits(with(Shrink::Additive(5.0), Options::jaccard)), jaccard);
        assert_ne!(
            bits(with(Shrink::Stabilized(5.0), Options::jaccard)),
            jaccard
        );
        let cosine = bits(Options::cosine());
        assert_ne!(bits(with(Shrink::Additive(5.0), Options::cosine)), cosine);
    }

    // Each preset's textbook score on one pair of binary sets: x = {0, 1, 2},
    // y = {0, 3} (|x| = 3, |y| = 2, one shared item; y's popularity = 2).
    #[test]
    fn presets_give_the_textbook_scores() {
        let cases: [(&str, Options, f64); 10] = [
            ("dot_product", Options::dot_product(), 1.0),
            ("cosine", Options::cosine(), 1.0 / 6f64.sqrt()),
            (
                "asymmetric_cosine(1)",
                Options::asymmetric_cosine(1.0),
                1.0 / 3.0,
            ),
            (
                "asymmetric_cosine(0)",
                Options::asymmetric_cosine(0.0),
                1.0 / 2.0,
            ),
            ("jaccard", Options::jaccard(), 1.0 / 4.0),
            ("dice", Options::dice(), 2.0 / 5.0),
            ("tversky(1, 0)", Options::tversky(1.0, 0.0), 1.0 / 3.0),
            // x's step 1/3 each, y's rows hold one item each: 1
            ("p3alpha(1)", Options::p3alpha(1.0), 1.0 / 3.0),
            ("p3alpha(2)", Options::p3alpha(2.0), 1.0 / 9.0),
            ("rp3beta(1, 1)", Options::rp3beta(1.0, 1.0), 1.0 / 6.0),
        ];
        for (name, o, want) in cases {
            let x = csr(&[&[1.0, 1.0, 1.0, 0.0]]);
            let y = csr(&[&[1.0], &[0.0], &[0.0], &[1.0]]);
            let out = similarity(x.sparse(), y.sparse(), &o).unwrap();
            let got = out.data()[0] as f64;
            assert!((got - want).abs() <= 1e-6, "{name}: {got} != {want}");
        }
    }
}

#[test]
fn options_are_checked_before_the_inputs_are_copied() {
    use similaripy_core::similarity::{Options, Selector, similarity};
    // m has a NaN and a bad column: every other mistake is reported first.
    let (indptr, indices, data) = ([0i64, 1], [7i32], [f32::NAN]);
    let m = similaripy_core::preprocessing::Sparse::csr((1, 1), &indptr, &indices, &data);
    let e = |o: Options| similarity(m, m, &o).unwrap_err().to_string();
    let o = Options::cosine;
    assert!(e(o().k(0)).contains("k must be an integer >= 1, got 0"));
    assert!(e(o().threshold(-1.0)).contains("threshold must be"));
    assert!(e(o().rows(&[1])).contains("rows must be positions"));
    assert!(e(o().include_neighbors(Selector::Ids(&[]))).contains("include_neighbors is empty"));
    assert!(e(o()).contains("matrix1: column index out of range"));
}

#[test]
fn claimed_rows_are_checked_before_they_are_allocated() {
    use similaripy_core::preprocessing::Sparse;
    use similaripy_core::similarity::{Options, similarity};
    // Rows claimed, one row of offsets: the row list (4 bytes per row) must
    // come after the arrays' check, and past 2^31 rows nothing is looked at.
    let (indptr, indices, data) = ([0i64, 1], [0i32], [1f32]);
    for (n_rows, want) in [
        (1 << 31, "matrix1: len(indptr) != 2147483648 + 1"),
        (1 << 40, "matrix1: more than 2^31 rows"),
    ] {
        let m1 = Sparse::csr((n_rows, 1), &indptr, &indices, &data);
        let m2 = Sparse::csr((1, 1), &indptr, &indices, &data);
        let e = similarity(m1, m2, &Options::cosine())
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{e}");
    }
}

/// An error names the argument its matrix came in.
#[test]
fn errors_name_the_matrix() {
    use similaripy_core::normalization::{Axis, Norm, normalize};
    use similaripy_core::preprocessing::{Sparse, canonical, urm_to_histories};
    use similaripy_core::serving::{Build, SparseKnn};
    use similaripy_core::similarity::{Options, Selector, similarity};
    let (indptr, data) = ([0i64, 1], [1f32]);
    let good = Sparse::csr((1, 1), &indptr, &[0i32], &data);
    let bad = Sparse::csr((1, 1), &indptr, &[7i32], &data);
    let o = Options::cosine;
    let (exclude, include) = (
        o().exclude_neighbors(Selector::Matrix(bad)),
        o().include_neighbors(Selector::Matrix(bad)),
    );
    for (name, e) in [
        ("matrix", canonical(bad).err()),
        ("matrix1", similarity(bad, good, &o()).err()),
        ("matrix2", similarity(good, bad, &o()).err()),
        ("exclude_neighbors", similarity(good, good, &exclude).err()),
        ("include_neighbors", similarity(good, good, &include).err()),
        ("X", normalize(bad, Axis::Rows, Norm::L2).err()),
        ("urm", urm_to_histories(bad, None).err()),
        ("S", SparseKnn::new(bad, &Build::default()).err()),
        ("S", SparseKnn::new(bad.t(), &Build::default()).err()),
    ] {
        let e = e.unwrap().to_string();
        assert!(e.starts_with(&format!("invalid input: {name}: ")), "{e}");
        assert!(e.ends_with("index out of range"), "{e}");
    }
}
