# 🔍 Similarity Functions

Similarity functions compute `matrix1 × matrix2` on sparse matrices and keep the top-k values of each row, from vector-based or graph-based scores. All of them are multi-threaded and GIL-free.

```python
import similaripy as sim   # sim.cosine, sim.rp3beta, ...
```

## Similarities

| Function           | Description |
|--------------------|-------------|
| `dot_product()`    | Simple raw inner product between vectors. |
| `cosine()`         | Cosine similarity with optional shrinkage. |
| `asymmetric_cosine(alpha=0.5)` | Asymmetric variant of cosine similarity, where `alpha` controls the weighting between vectors. |
| `jaccard()`        | Set-based similarity defined as the intersection over union. |
| `dice()`           | Overlap over the mean of the two vectors' lengths (Tversky with `alpha = beta = 0.5`). |
| `tversky(alpha=1.0, beta=1.0)` | Tversky similarity, a generalization of Jaccard and Dice. |
| `p3alpha(alpha=1.0)` | Graph-based similarity computed as normalized matrix multiplication with `alpha` exponentiation. |
| `rp3beta(alpha=0.75, beta=0.3, popularity_neighbor='sum')` | P3alpha variant that penalizes popular items with a `beta` exponent; `popularity_neighbor` is `'sum'` or a custom array, as in `s_plus`. |
| `s_plus(tversky_weight=0.5, cosine_weight=0.5, popularity_weight=0.0, tversky_alpha=1.0, tversky_beta=1.0, cosine_row_exponent=0.5, cosine_neighbor_exponent=0.5, popularity_row='sum', popularity_neighbor='sum', popularity_row_exponent=1.0, popularity_neighbor_exponent=0.3, input_row_norm='none', input_neighbor_norm='none', input_row_exponent=1.0, input_neighbor_exponent=1.0)` | Hybrid similarity model that combines Tversky and Cosine normalizations with RP3Beta-style depopularization, controlled by tunable weights, on inputs that can go through P3α's walk first (`input_*`): every similarity here is an `s_plus` setting ([S-Plus](#s-plus)). The `popularity_row` and `popularity_neighbor` parameters define item popularity weights and may be provided as custom arrays of arbitrary values, or initialized with built-in options: `'sum'`: use the sum of `|x|` per item (the interaction count on binary input); `'none'`: 1 for every item (that side's factor is off)  *(default: `'sum'`)* |

## Common Parameters

All similarity functions in Similaripy share the following parameters (everything after `matrix2` is keyword-only):

| Parameter        | Description |
|------------------|-------------|
| `matrix1`        | Input sparse matrix for which to calculate the similarity. |
| `matrix2`        | Optional second matrix. If `None`, uses `matrix1.T`. *(default: `None`)* |
| `k`              | Neighbors per row: the top-k scores kept in each output row. Reserves `rows × min(k, columns) × 8` bytes up front: with a very large `k`, a `ValueError` if the system refuses them. *(default: `100`)* |
| `shrink`         | Shrinkage strength `h` (`>= 0`), see [Shrinkage Types](#shrinkage-types). *(default: `0`)* |
| `threshold`      | Minimum similarity value to retain (`>= 0`): scores `>= threshold` are kept, lower ones are dropped; a score of exactly `0` is always dropped. *(default: `0`)* |
| `shrink_type`    | Shrinkage type: `stabilized`, `bayesian`, or `additive`.  *(default: `stabilized`)* |
| `binary`         | If `True`, binarizes the input matrix. *(default: `False`)* |
| `rows`    | Row numbers of `matrix1` to compute; the output keeps its shape and the other rows are empty. If `None`, computes all rows. *(default: `None`)* |
| `include_neighbors`    | The only columns that may be neighbors, applied **before** top-k (positions, not ids). Can be an array (applied to all rows) or a sparse matrix (row-specific). Both given: the columns in `include_neighbors` and not in `exclude_neighbors`. `None` = all columns; an empty selector raises `ValueError`. *(default: `None`)* |
| `exclude_neighbors`    | Columns that are never neighbors, applied **before** top-k (positions, not ids), so each row still gets up to `k` from the rest. Can be an array (applied to all rows) or a sparse matrix (row-specific, e.g. the URM to drop seen items). The diagonal is a neighbor like any other: exclude it here to drop it. *(default: `None`)* |
| `show_progress`        | If `True`, shows a progress bar on `sys.stderr`: one redrawn line in a terminal or Jupyter, one line per phase and per 10% of the rows elsewhere (files, CI logs); the last line splits the time into prep, compute and build. *(default: `False`)* |
| `format`  | Output format: `'csr'` or `'coo'`. *(default: `'csr'`)* |
| `num_threads`    | Number of threads to use. `0` = all cores, on one shared thread pool (concurrent calls queue on it; `RAYON_NUM_THREADS` caps it). *(default: `0`)* |
| `block_size`     | Block size for column-blocked accumulation. `'auto'` (recommended: the library's choice, from the output width, the L2 cache and the threads; may change in future versions), `None` = disabled, or an int > 0. Results are the same at any size. Set an int where the estimate misses: flat column work such as `dot_product(URM, S)` for recommendations (`262144`), or a container that reports the host's L2 or core count. *(default: `'auto'`)* |
| `column_order`   | Order the output columns are processed in: speed only, the scores are the same. `'auto'` (recommended: the library's choice, today `'popularity'`; may change in future versions), `'popularity'` = the columns with the most entries first (faster on large catalogs with a popular head), `'original'` = your own column order (worth a try when popularity is flat or your ids already group similar items). Exactly tied scores go to the first column in this order. *(default: `'auto'`)* |

## Shrinkage Types

The shrinkage equations are displayed with the cosine normalization for simplicity; `h` is the `shrink` parameter. Not every type applies to every similarity: a shrink that would do nothing is ignored (the result without shrink), so a hyperparameter search can sample `shrink_type` freely.

| Shrink type | Applies to |
|-------------|------------|
| `stabilized` | Every similarity with a denominator: all but `dot_product`, `p3alpha` and `s_plus` with `tversky_weight = cosine_weight = popularity_weight = 0` (there it would divide every score by the same constant). |
| `bayesian` | Every similarity (non-negative input only: see [Signed Input](signed-input.md)). |
| `additive` | The cosine norms: `cosine`, `asymmetric_cosine`, `s_plus` with `cosine_weight != 0`. |

### Stabilized Shrinkage
$s_{xy} = \frac{x \cdot y}{\sqrt{\sum_i x_i^2} \cdot \sqrt{\sum_i y_i^2} + h}$

- Prevents instability when norms are small.
- **`h`** acts as the shrinkage strength.
- `shrink_type = 'stabilized'`

### Bayesian Shrinkage
$s_{xy} = \frac{x \cdot y}{\sqrt{\sum_i x_i^2} \cdot \sqrt{\sum_i y_i^2}} \cdot \frac{x \cdot y}{x \cdot y + h}$

- Penalizes similarities between items with low overlap.  
- **`h`** acts as the shrinkage strength.
- `shrink_type = 'bayesian'`

### Additive Shrinkage
$s_{xy} = \frac{x \cdot y}{\sqrt{\sum_i x_i^2 + h} \cdot \sqrt{\sum_i y_i^2 + h}}$

- Penalizes similarities with items with low support.
- Adds shrinkage directly into the cosine denominator norms.
- **`h`** acts as the shrinkage strength.
- `shrink_type = 'additive'`

## Notes

- **Output**: a new CSR matrix (`format='coo'` for COO), at most `k` entries per row; the inputs never change.
- **Precision**: inputs and scores are float32, so inputs must be finite (NaN or inf raises a `ValueError`) and scores stay within about `1e-4` relative of float64.
- **Negative values**: accepted, with a few rules per function: see [Signed Input](signed-input.md#similarities).

## Math Equations

### Dot Product
$s_{xy} = x \cdot y$

### Cosine
$s_{xy} = \frac{x \cdot y}{\|x\| \cdot \|y\|}$

### Asymmetric Cosine
$s_{xy} = \frac{x \cdot y}{\left(\sum x_i^2\right)^\alpha \left(\sum y_i^2\right)^{1 - \alpha}}$

- **`α`**: Asymmetry coefficient ∈ [0, 1]

### Jaccard

In Jaccard, Dice, Tversky and S-Plus, $|x| = \sum_i x_i^2$ (the number of non-zeros on binary data).

$s_{xy} = \frac{x \cdot y}{|x| + |y| - x \cdot y}$

### Dice

$s_{xy} = \frac{x \cdot y}{\frac{1}{2}|x| + \frac{1}{2}|y|}$

### Tversky
$s_{xy} = \frac{x \cdot y}{\alpha(|x| - x \cdot y) + \beta(|y| - x \cdot y) + x \cdot y}$

- **`α`**, **`β`**: Tversky coefficients `>= 0`
- **Pair rule:** the denominator must stay `> 0` on every pair, so `α + β = 1` or `4αβ > (1 - α - β)²` is needed when `α + β > 1` on weighted (non-binary) input, and also when `α + β < 1` on [signed input](signed-input.md); otherwise `ValueError`. Binary and 0/1 data are exempt; in `s_plus` the rule applies to `tversky_alpha`/`tversky_beta` when `tversky_weight != 0`.

### P3α
$s_{xy} = \sum_i x_i^\alpha\, y_i^\alpha$

- **`α`**: P3α coefficient `> 0`
- `x` is the row of `matrix1` and `y_i` row `i` of `matrix2` read at column `y`, each row L1-normalized (sum of `|x|` = 1, the walk's transition probabilities), then each value raised to `α` (keeping its sign): this is not $(x \cdot y)^\alpha$

### RP3β
$s_{xy} = \frac{\sum_i x_i^\alpha\, y_i^\alpha}{{pop}(y)^\beta}$

- **`α`**: P3α coefficient `> 0`
- **`β`**: Popularity penalization coefficient `>= 0`
- **`pop(y)`**: popularity of item y, `popularity_neighbor`: `'sum'` = the column sum of `|x|` in `matrix2` before the row normalization (the number of interactions with `binary=True`), or a custom array (finite, `>= 0`, `> 0` on columns with entries)
- `x`, `y_i` as in P3α: L1-normalized rows, each value raised to `α`
- Penalization is applied before the top k selection
- Defaults `α = 0.75`, `β = 0.3`: a starting point that held up on movies, music and fashion data (temporal split, recall and NDCG at 10 and 100). The best `β` depends on the data (higher `α` wants lower `β`) and `β` near 1 can collapse accuracy: tune both

### S-Plus

First an input step, per side, after `binary`: `input_row_norm='l1'` scales each row of `matrix1` to sum 1 in `|x|`, and `input_neighbor_norm='l1'` each row of `matrix2` (the walk's step back); then every value becomes $\operatorname{sign}(x)|x|^{e}$ (`input_row_exponent`, `input_neighbor_exponent`; 1 = unchanged). The defaults (`'none'`, 1) leave the input as it is. `x'`, `y'` are the vectors after this step:

$s_{xy} = \frac{x' \cdot y'}{w_t \left(\alpha_t(|x'| - x' \cdot y') + \beta_t(|y'| - x' \cdot y') + x' \cdot y'\right) + w_c |x'|^{c_r} |y'|^{c_n} + w_p\, pop(x)^{p_r}\, pop(y)^{p_n}}$

- **`w_t`**, **`w_c`**, **`w_p`** (`tversky_weight`, `cosine_weight`, `popularity_weight`): strength of each term `>= 0`
- **`α_t`**, **`β_t`** (`tversky_alpha`, `tversky_beta`): Tversky coefficients `>= 0` (the [Tversky](#tversky) pair rule applies when `tversky_weight != 0`)
- **`c_r`**, **`c_n`** (`cosine_row_exponent`, `cosine_neighbor_exponent`): Cosine weighting exponents `>= 0`
- **`p_r`**, **`p_n`** (`popularity_row_exponent`, `popularity_neighbor_exponent`): popularity exponents `>= 0`, default 1.0 and 0.3
- **`pop(x)`**, **`pop(y)`** (`popularity_row`, `popularity_neighbor`): popularity of the row / neighbor: `'sum'` (default; the sum of `|x|` over the row of `matrix1` / the column of `matrix2`, taken **before** the input step, so the L1 norm does not erase it), `'none'` (1), or a custom array

Every similarity above is an `s_plus` setting, with the same results (the tests pin each line). Only the knobs that differ from the `s_plus` defaults are listed; the shared options (`k`, `shrink`, `binary`, `rows`, ...) pass through:

| similarity | `s_plus(...)` |
|---|---|
| `dot_product` | `tversky_weight=0, cosine_weight=0` |
| `cosine` | `tversky_weight=0, cosine_weight=1` |
| `asymmetric_cosine(alpha=a)` | `tversky_weight=0, cosine_weight=1, cosine_row_exponent=a, cosine_neighbor_exponent=1-a` |
| `tversky(alpha=a, beta=b)` | `tversky_weight=1, cosine_weight=0, tversky_alpha=a, tversky_beta=b` |
| `jaccard` | `tversky_weight=1, cosine_weight=0` |
| `dice` | `tversky_weight=1, cosine_weight=0, tversky_alpha=0.5, tversky_beta=0.5` |
| `p3alpha(alpha=a)` | `tversky_weight=0, cosine_weight=0, input_row_norm='l1', input_neighbor_norm='l1', input_row_exponent=a, input_neighbor_exponent=a` |
| `rp3beta(alpha=a, beta=b, popularity_neighbor=p)` | `p3alpha`'s + `popularity_weight=1, popularity_neighbor=p, popularity_row_exponent=0, popularity_neighbor_exponent=b` |
