# similaripy-core changelog

0.x on SimilariPy's release train: core `0.N.x` ships with SimilariPy
`1.(N-1).x`. A new core minor may break the Rust API; a core patch fixes the
core only.

## 0.1.0 (unreleased)

First release, beside SimilariPy 1.0.0.

- `preprocessing`: `Sparse` (a caller's CSR / CSC / COO, f32 or f64 values,
  i32 or i64 indices, never trusted), `canonical` (one checked copy into a
  canonical float32 `Csr`, the result type; `Csr::as_sparse` feeds it back),
  `group_interactions`
  (interaction logs into a CSR, duplicates summed or the first / last kept;
  values and timestamps must be finite),
  `Decay` and `user_ages` (event decay weights, offline and online).
- `similarity`: `similarity(m1, m2, options, on_row, on_phase)` on two `Sparse` inputs (copied
  canonical, shapes checked) with `Options` (S-Plus: every SimilariPy
  similarity, from dot product to RP3beta), top-K per row, row selection,
  include / exclude neighbors; the Python similarities as `Options` presets
  (`Options::cosine()`, `Options::rp3beta(alpha, beta)`, ...).
- `normalization`: `normalize` (l1, l2, max), `tfidf`, `bm25plus`, on rows or
  columns, in place; `binarize`. Every one checks its values are finite;
  `tfidf` and `bm25plus` also need non-negative values and check `logbase`,
  `k1`, `b`, `delta`.
- `serving`: `Model` (build, trim to candidate columns, `Layout`, save,
  `load` / `unsafe load_mapped`, views, counts `n_ids` / `n_recommendable`),
  `Worker` (outputs replaced per call, `Stats::since`) and the free
  `recommend` / `score` / `recommend_batch` /
  `score_batch`, named views (`ViewTable`). Saved format 1.
- MSRV 1.88.
