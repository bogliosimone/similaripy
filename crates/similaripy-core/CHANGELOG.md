# similaripy-core changelog

0.x on SimilariPy's release train: core `0.N.x` ships with SimilariPy
`1.(N-1).x`. A new core minor may break the Rust API; a core patch fixes the
core only.

## 0.1.0 (unreleased)

First release, beside SimilariPy 1.0.0.

- `preprocessing`: `Sparse` (a caller's CSR / CSC / COO, f32 or f64 values, i32
  or i64 indices, never trusted), `canonical` (one checked copy into a
  canonical float32 `Csr`, the result type; `&csr` goes back into any
  function, `SparseKnn::new` included; `row(r)` reads a row, `indptr()` /
  `indices()` / `data()` the arrays, `into_parts()` takes them, `nnz()`
  counts the entries, `t()` is the transpose, no copy),
  `interactions_to_urm` on an `Interactions` log (int32 or int64 ids, f32 or
  f64 values, int64 or f64 timestamps; the URM and its id maps; duplicates
  summed or the first / last kept; values and timestamps must be finite), `interactions_to_histories` and
  `urm_to_histories` (each user's events, or each row of a URM, as a history:
  a `Histories`, which goes into `SparseKnn::recommend_batch` and
  `score_batch`; `.collect()` one from chosen users or your own lists),
  `time_decay` and `rank_decay` (one weight per event, offline and online;
  `rank_decay` ranks `Events`: users, timestamps or both) with a `Decay` curve
  (`exponential`, `power`, `linear`, `step`) and, for `time_decay`, a
  `ReferenceTime` (`at`, `user_latest`).
- `similarity`: `similarity(matrix1, matrix2, &options)` on two `Sparse`
  inputs (copied canonical, shapes checked) with `Options` (S-Plus: every SimilariPy
  similarity, from dot product to RP3beta; one `Shrink`, ignored where it can
  do nothing), a `Csr` out: top-K per row, row selection, include / exclude
  neighbors, block size and `ColumnOrder` (speed only); the Python similarities as `Options` presets (`Options::cosine()`,
  `Options::rp3beta(alpha, beta)`, ...); `similarity_with_progress` reports
  phases and rows to a `Progress`.
- `normalization`: `normalize` (l1, l2, max), `tfidf` (`Tfidf`), `bm25`
  (`Bm25`; BM25+ with `delta > 0`), on rows or columns, and `binarize`: each
  copies a `Sparse` input canonical and returns a `Csr` (a weight of 0 is not
  stored). Every one checks its values are finite; `tfidf` and `bm25` also need
  non-negative values and check `logbase`, `k1`, `b`, `delta`.
- `serving`: `SparseKnn`, Python's `SparseKNN` with the same methods:
  `SparseKnn::new(s, &build)` (`Build`: ids, candidate ids, layout; a `&Csr` is
  read in place, another CSR converts only the arrays of another type),
  `recommend`, `recommend_batch` (a `ScoredLists`), `score`, `score_batch` (one
  list of ids per user in, a `Scores` out: each user's scores; both, as `Histories`, read by user with
  `get` / `iter` or flat: `offsets()`, `ids()`, ..., `into_parts()`), named
  views (`set_view`, `update_view`, `delete_view`, `get_view`, `list_views`),
  `save_model`, `load_model` / `unsafe
  load_model_mapped`. `RecommendOptions` for a call, `ViewUpdate` for
  `update_view`, `History` / `Histories` for a call's input (weights optional).
  Saved format 1.
- Options (`Options`, `Bm25`, `Tfidf`, `Interactions`, `Build`,
  `RecommendOptions`, `ViewUpdate`): chained, under the Python names
  (`Options::cosine().k(50)`), or as struct fields. No default similarity:
  `Options` starts from a preset.
- `Error`: `InvalidInput` (arguments; a matrix error names its argument),
  `InvalidModel` (a saved model that can't be served), `Io`, `Request` with its `Reason`.
- `BlockSize` (`Auto`, `Off`, `Size(NonZeroUsize)`): the column block of the
  similarity and serving computations (speed only, never the results).
- MSRV 1.88.
