# similaripy-core

The Rust core of [SimilariPy](https://github.com/bogliosimone/similaripy):
top-K similarity matrices from sparse data (cosine, Jaccard, Tversky,
P3alpha, RP3beta, S-Plus, ...), the normalizations that go with them (BM25,
TF-IDF, ...), and a serving engine for exact top-K recommendations from an
item-item model. Multi-threaded with rayon, float32.

The Python package is a thin layer over this crate, and the modules take its
names:

| Rust module | Python module | What |
|---|---|---|
| `preprocessing` | `similaripy.preprocessing` | a caller's CSR / CSC / COO arrays into one canonical float32 CSR; interaction logs grouped; event decay weights |
| `similarity` | `similaripy` (`cosine`, `rp3beta`, `s_plus`, ...) | top-K rows of `m1 · m2`, normalized: every Python similarity is one `Options` here |
| `normalization` | `similaripy.normalization` | row or column norms, TF-IDF, BM25+, in place |
| `serving` | `similaripy.serving` (`SparseKNN`) | a model built from S, named views, single and batch requests, saved models |

The [SimilariPy guide](https://bogliosimone.github.io/similaripy/) explains each
similarity and parameter; the Rust names follow the Python ones.

## Presets

Each Python similarity is an `Options` preset with the same weights (the
Python functions take theirs from these). The other options go on top: k,
binary, rows, neighbors and the additive shrink by struct update
(`Options { k: 50, ..Options::rp3beta(0.8, 0.6) }`); threshold and the
stabilized / bayesian shrinks on the preset's own `params`
(`o.params.threshold = 0.01`), since replacing `params` would reset the
preset's weights.

| Python | Rust |
|---|---|
| `dot_product` | `Options::dot_product()` (= `Options::default()`) |
| `cosine` | `Options::cosine()` |
| `asymmetric_cosine(alpha)` | `Options::asymmetric_cosine(alpha)` |
| `jaccard` | `Options::jaccard()` |
| `dice` | `Options::dice()` |
| `tversky(alpha, beta)` | `Options::tversky(alpha, beta)` |
| `p3alpha(alpha)` | `Options::p3alpha(alpha)` |
| `rp3beta(alpha, beta)` | `Options::rp3beta(alpha, beta)` |
| `s_plus(...)` | `Options { .. }`, every field |

## Example

Item-item cosine on a 3 users x 3 items matrix, then the top items for a user
who saw item 0:

```rust
use similaripy_core::preprocessing::{Sparse, canonical};
use similaripy_core::serving::{Layout, Model, Request, Worker};
use similaripy_core::similarity::{Options, similarity};
use similaripy_core::{BlockSize, CsrView, Error};

fn main() -> Result<(), Error> {
    // The user-item matrix (URM) as CSR arrays: user 0 saw items 0 and 1, ...
    let (indptr, indices, data) = ([0i64, 2, 5, 7], [0i64, 1, 0, 1, 2, 1, 2], [1.0f32; 7]);
    let (n_users, n_items) = (3, 3);
    let urm = Sparse::Csr { indptr: &indptr, indices: &indices, data: &data };
    // The same arrays read as CSC are URM.T: items x users.
    let urm_t = Sparse::Csc { indptr: &indptr, indices: &indices, data: &data };

    // Similarity: S = top-k of URM.T · URM, cosine-normalized. `true`: the
    // arrays are already sorted with no duplicates (scipy's canonical format).
    let m1 = canonical(urm_t, (n_items, n_users), true)?;
    let m2 = canonical(urm, (n_users, n_items), true)?;
    let options = Options { k: 3, ..Options::cosine() };
    let s = similarity(m1, m2, n_items, options, &|| {}, |_| {})?.csr;

    // Serving: build the model once, then answer requests with a worker.
    let s = CsrView::new("S", &s.indptr, &s.indices, &s.data, n_items)?;
    let model = Model::new(s, None, None, Layout::Auto)?;
    let mut worker = Worker::new(&model, BlockSize::Auto, 1)?;
    let (mut ids, mut scores) = (Vec::new(), Vec::new());
    let request = Request { ids: &[0], k: 2, ..Request::default() };
    worker.recommend(&model, &request, &mut ids, &mut scores)?;
    // Item 0's neighbors, best first, without the seen item 0.
    assert_eq!(ids, [1, 2]);
    Ok(())
}
```

## Versions

- **0.x, on SimilariPy's release train:** core `0.N.x` ships with SimilariPy
  `1.(N-1).x` (core 0.1 = SimilariPy 1.0). A SimilariPy minor release may
  break this crate's API (a new core minor); a core patch fixes the core only.
  See the [CHANGELOG](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-core/CHANGELOG.md).
- **MSRV:** Rust 1.88.
- **Reproducibility:** the same version on the same machine gives the same
  results, bit for bit, whatever the number of threads or the block size
  (an unsorted top-K, `sorted: false`, may come in another order). Other
  versions or platforms may differ by float rounding.
- **Speed:** SimilariPy's own builds use `lto = "fat"` and `codegen-units = 1`
  in the release profile; set them in your workspace for the same speed.

## License

MIT
