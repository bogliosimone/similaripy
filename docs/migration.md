# 🔁 Migration from 0.7.0

SimilariPy 1.0 replaces the Cython + OpenMP core with a Rust one. Most code
runs unchanged and gets the same top-k, up to float rounding. The changes that
can break your code come first; the full lists are at the end.

## What breaks

- Every parameter after `matrix2` (similarities) or `X` (normalizations) is
  keyword-only: `sim.cosine(m, None, 50)` and `sim.normalization.normalize(X, 'l1')` raise
  `TypeError`; write `sim.cosine(m, k=50)` and `sim.normalization.normalize(X, norm='l1')`.
- `s_plus` names its parameters by term and side (row = a row of `matrix1`,
  neighbor = a column of `matrix2`). An old keyword raises `TypeError` naming
  the new one:

    | 0.7.0 | 1.0 |
    |---|---|
    | `l1`, `l2`, `l3` | `tversky_weight`, `cosine_weight`, `popularity_weight` |
    | `t1`, `t2` | `tversky_alpha`, `tversky_beta` |
    | `c1`, `c2` | `cosine_row_exponent`, `cosine_neighbor_exponent` |
    | `pop1`, `pop2` | `popularity_row`, `popularity_neighbor` |
    | `beta1`, `beta2` | `popularity_row_exponent`, `popularity_neighbor_exponent` |
- `s_plus(alpha=...)`, the power of the raw overlap `(x · y)^alpha`, is
  removed (`TypeError`): our tests found no consistent gain. With one cosine or
  one popularity term and no shrink, the same ranking comes from that term's
  two exponents divided by `alpha` (and `threshold ** (1 / alpha)`); for the
  same scores too, also pass the weight as `weight ** (1 / alpha)` and raise
  the output, `S.data **= alpha`. With no term, `S.data **= alpha` alone. For
  other settings, open an issue.
  The new `input_row_exponent` / `input_neighbor_exponent` are a different
  power: of each input value, as in `p3alpha`.
- Five keywords shared by every similarity are renamed, with the same
  `TypeError` naming the new one:

    | 0.7.0 | 1.0 |
    |---|---|
    | `target_rows` | `rows` |
    | `target_cols` | `include_neighbors` |
    | `filter_cols` | `exclude_neighbors` |
    | `verbose` | `show_progress` |
    | `format_output` | `format` |
- The normalizations are only in `similaripy.normalization` (0.7.0 also had
  them at the top level): `sim.bm25(X)` raises `AttributeError`; write
  `sim.normalization.bm25(X)`, as the 0.7.0 README did.
- `format` (0.7.0 `format_output`) defaults to `'csr'` (0.7.0: `'coo'`): pass
  `format='coo'` for the old format.
- `show_progress` (0.7.0 `verbose`) defaults to `False`: pass `show_progress=True` for the progress bar. It
  writes to `sys.stderr` (0.7.0: the process's stderr) in a new format, and
  prints plain lines when stderr is neither a terminal nor Jupyter.
- The normalizations no longer take `inplace` (`TypeError`): use the return
  value, `X = bm25(X)`. They always return a new `csr_array`.
- The normalizations return float32 values for any input (0.7.0 kept the
  input's float type), as the similarities. If a later step needs float64,
  `.astype(np.float64)`.
- `block_size=0` (0.7.0's auto) raises `ValueError`; the default is `'auto'`.
- Invalid parameters raise `ValueError` instead of a silent result: negative
  weights or `threshold`, out-of-range ids, an empty `include_neighbors` (see
  [Validation](#details)). A shrink that would do nothing is ignored, no error:
  `additive` without a cosine term, `stabilized` on `dot_product` / `p3alpha`
  (0.7.0 rescaled the scores by it, same ranking; see
  [Shrinkage Types](similarity.md#shrinkage-types)).
- Install: numpy `>= 1.23.5`, scipy `>= 1.15`; building from source needs
  Rust instead of a C compiler with OpenMP ([Build from source](installation.md#build-from-source));
  the `dev`, `bench` and `notebook` extras are gone.
- Threads: `RAYON_NUM_THREADS` replaces `OMP_NUM_THREADS`. A process forked
  after SimilariPy calls works (`multiprocessing` with `fork` too), if no call
  was running in another thread at the fork
  ([Serving in production](serving.md#in-production)).

## What may change in results

- **`s_plus` popularity** defaults to `'sum'` on both sides with exponents
  `1.0` (row) and `0.3` (neighbor) (0.7.0's `pop1` / `pop2`: `'none'`,
  `beta1` / `beta2`: `0`). No default result changes (`popularity_weight`
  defaults to 0). A call with `popularity_weight != 0` that leaves the
  popularity or its exponents at their defaults now gets different scores:
  pass `popularity_row_exponent=0, popularity_neighbor_exponent=0` for the
  0.7.0 defaults (`'sum'` or `'none'`, `x^0 = 1`), or the 0.7.0 values you set.
- **`rp3beta` defaults** are `alpha=0.75, beta=0.3` (0.7.0: `1.0, 1.0`, a
  popularity penalty strong enough to collapse accuracy on real data): pass
  `alpha=1.0, beta=1.0` for the old scores.
- **Float rounding:** scores may differ in the last digits; up to about `1e-4`
  relative on the longest rows for `cosine`, `asymmetric_cosine` and `rp3beta`.
- **Ties** are deterministic: on equal scores the more popular column wins,
  whatever `block_size` or `num_threads`, so which of two tied items makes the
  top-k can differ from 0.7.0 (`column_order='original'`: the lower column wins).
- **Output layout:** rows are sorted by column; COO output has no padding, and
  exact `0` scores are dropped in both formats.
- **BM25** (`bm25`, `bm25plus`): `idf_mode='bm25'` is now
  `log(1 + (N - df + 0.5) / (df + 0.5))`, always positive (0.7.0's Robertson
  IDF was negative for terms in more than half the documents, so two common
  terms multiplied to a large positive similarity), and the TF part drops the
  constant `(k1 + 1)`: the formula of Lucene, Elasticsearch and bm25s (same
  numbers as bm25s; Lucene rounds document lengths).
  For 0.7.0's values, use `idf_mode='bm25_robertson'` and multiply by
  `k1 + 1`; for `bm25plus`, also pass `delta=delta / (k1 + 1)`. The TF part is
  now below 1, so `bm25plus`'s default `delta=1.0` weighs about `k1 + 1` times
  more against it than in 0.7.0: its rankings move more than `bm25`'s.
- **0.7.0 bugs fixed:** CSR inputs with duplicate entries, unsorted rows with
  blocking, bayesian shrink on `dot_product` / `p3alpha`, `binary=True` in
  `p3alpha` / `rp3beta`, idf counts
  past 2^24 documents (see [Bug fixes](#details)).

## Signed input

0.7.0 did not support negative values (it did not check them either). 1.0
accepts them with a few rules per function: see [Signed Input](signed-input.md).

## Details

??? info "Validation: what now raises `ValueError`"
    - Negative weights (e.g. `tversky_weight`, `cosine_row_exponent`, `beta`), shrinks or `threshold`;
      `alpha <= 0`; custom popularity arrays that are not finite and `>= 0`
      (`> 0` on rows/columns with entries).
    - Out-of-range ids in `rows`, and in `include_neighbors` / `exclude_neighbors`
      lists (0.7.0 ignored them), and a dense 2-d array there (it was read as
      one flat list of ids): one list per row is a sparse matrix.
    - An empty `include_neighbors` (list, array or sparse matrix with no entries,
      or whose entries all sum to 0), which used to score every column: pass
      `None` for all columns. An empty `exclude_neighbors` is still accepted (it
      excludes nothing).
    - `tversky` `alpha`/`beta` or `s_plus` `tversky_alpha`/`tversky_beta` (with `tversky_weight != 0`) pairs, not binary, whose
      denominator can be `<= 0`: when `alpha + beta > 1` on weighted input (e.g.
      `(3, 0.05)`, for which 0.7.0 silently dropped pairs), and when
      `alpha + beta < 1` on signed input. No default is affected, nor binary or
      0/1 data.
    - NaN or inf values in the similarities' inputs (in float32; also with
      `binary=True`, which would have turned them into 1) and in the
      normalizations (they used to spread NaN through the row's or column's
      norm).
    - `tfidf` / `bm25` / `bm25plus` parameters that gave negative or inf
      weights: `logbase <= 1`, `k1 < 0`, `b` outside `[0, 1]`, `delta < 0`.
    - Norms out of float32 range in `cosine` and `asymmetric_cosine` without a
      shrink (e.g. data scaled by `1e-40` or `3e38`; the sums of squares are
      float64, so `1e-25` or `1e19` work), in `rp3beta` when its `pop^beta`
      leaves float32 range, and in `s_plus` with a single cosine or popularity
      term: rescale the input. With a shrink, such inputs still return empty
      rows.

??? info "Bug fixes that change results"
    - CSR inputs with duplicate entries are summed (scipy's canonical form) in
      every function: 0.7.0 computed wrong norms and binary counts for them.
    - Unsorted CSR rows with column blocking gave wrong results; inputs are
      always sorted now.
    - `shrink_type='bayesian'` on `dot_product` and `p3alpha` returned no
      results; it now applies the bayesian factor.
    - `binary=True` in `p3alpha` / `rp3beta` returned plain binary
      `dot_product` scores (the walk's normalization was erased); the input is
      now binarized first, then normalized. RP3β's popularity is then the item
      degree.
    - `tfidf` / `bm25` / `bm25plus` document counts no longer stop growing at
      2^24 documents (a float32 counter).

??? info "Other changes"
    - Exact ties on binary or integer data in `cosine`, `asymmetric_cosine` and
      `rp3beta` can differ in the last bit (they run as a dot product of
      pre-scaled inputs); float64 input is cast to float32 first, so it may
      move by float rounding.
    - Norms, popularities and document lengths (sums of squares, of `|x|`,
      of `x`; `p3alpha` / `rp3beta`'s row sums) are summed in float64 and
      rounded once to float32 (0.7.0: float32 sums), so scores can move by
      float rounding. The same in the normalizations: their norms, document
      lengths, IDF, logs and BM25 terms are computed in float64 and rounded
      once per stored value.
    - The order within a COO row differs from 0.7.0.
    - Inputs and outputs past 2^31 - 1 entries are allowed: the CSR then has
      int64 `indptr` and `indices` (scipy keeps one index dtype); int32 up to
      that, as before.
    - Duplicate `rows` are computed once.
    - The normalizations return a `csr_array` also for `spmatrix` input (use
      `@` for products), with float32 values and int32 indices up to
      2^31 - 1 entries, int64 past it, as the similarities. `axis=0` works on
      the columns of the one copy, with no transposed copies.
    - `idf_mode="prob"` weighs a term in every document 0 (the log would be
      -inf).
    - A weight that comes out 0 is not stored (e.g. an IDF of 0: a term in
      every document with `idf_mode="base"` or `"prob"`), as the similarities
      store no zero: `nnz` can be lower than 0.7.0's, the dense matrix is the
      same.
    - New: `similaripy.normalization.binarize(X)`, the `binary=True` of the similarities as a
      separate step.
    - New: `similaripy.serving.SparseKNN`, an online engine over a similarity
      matrix: `recommend` / `score` and their batch forms, named views changed
      while it serves (`set_view`, `views=[...]`), `save_model` /
      `load_model` with mmap, a cache-friendly `layout`: see
      [Serving](serving.md).
    - `num_threads=0` (the default) runs on one shared pool: concurrent calls
      queue on it instead of oversubscribing the cores as OpenMP did.
      `num_threads=n` uses a pool cached per calling thread, so concurrent
      callers don't wait for each other.
    - Free-threaded Python (3.14t, 3.15t) is supported.
    - Wheels reach older macOS than 0.7.0 (Apple Silicon 12+, Intel 10.15+;
      0.7.0 needed macOS 15).
