# similaripy-core changelog

0.x on SimilariPy's release train: core `0.N.x` ships with SimilariPy
`1.(N-1).x`. A new core minor may break the Rust API; a core patch fixes the
core only.

## 0.1.0 (unreleased)

First release, beside SimilariPy 1.0.0.

- `preprocessing`: `Sparse` (a caller's CSR / CSC / COO, f32 or f64 values, i32
  or i64 indices, never trusted), `canonical` (one checked copy into a
  canonical float32 `Csr`, the result type; `&csr` goes back into any
  function, `Model::new` included; `t()`: the transpose, no copy),
  `interactions_to_urm` on an `Interactions` log (the URM and its id maps;
  duplicates summed or the first / last kept; values and timestamps must be
  finite), `time_decay` and `rank_decay` (one weight per event, offline and
  online; users by your own i64 ids) with a `Decay` curve (`exponential`,
  `power`, `linear`, `step`).
- `similarity`: `similarity(m1, m2, options)` on two `Sparse` inputs (copied
  canonical, shapes checked) with `Options` (S-Plus: every SimilariPy
  similarity, from dot product to RP3beta; one `Shrink`, ignored where it can
  do nothing), a `Csr` out: top-K per row, row selection, include / exclude
  neighbors; the Python similarities as `Options` presets (`Options::cosine()`,
  `Options::rp3beta(alpha, beta)`, ...); `similarity_with_progress` reports
  phases and rows to a `Progress`.
- `normalization`: `normalize` (l1, l2, max), `tfidf` (`Tfidf`), `bm25`
  (`Bm25`; BM25+ with `delta > 0`), on rows or columns, and `binarize`: each
  copies a `Sparse` input canonical and returns a `Csr` (a weight of 0 is not
  stored). Every one checks its values are finite; `tfidf` and `bm25` also need
  non-negative values and check `logbase`, `k1`, `b`, `delta`.
- `serving`: `Model` (`Model::new(s, &Build { ids, candidate_ids, layout })` on
  a `Sparse` S: read in place when it is a CSR in the core's types
  (`Csr::as_sparse()`), else copied canonical once; the `candidate_ids` trim in
  the core, unknown ids ignored; save, `load` / `unsafe load_mapped`, `Clone`,
  counts `n_ids` / `n_recommendable`), `Model::recommend` (one history),
  `Worker` (a server thread's: outputs replaced per call, `Stats::since`),
  `recommend_batch` (a `ScoredLists`) / `score_batch`, named views
  (`ViewTable`, `Views::models` for a request, `ViewKind`, `Modified`:
  `FromStr`). Saved format 1.
- Options (`Options`, `Bm25`, `Tfidf`, `Interactions`, `Build`): chained,
  under the Python names (`Options::cosine().k(50)`), or as struct fields.
  No default similarity: `Options` starts from a preset.
- `BlockSize` (`Auto`, `Off`, `Size(NonZeroUsize)`): the column block of the
  similarity and serving computations (speed only, never the results).
- MSRV 1.88.
