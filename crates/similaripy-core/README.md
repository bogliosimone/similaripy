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
| `preprocessing` | `similaripy.preprocessing` | a caller's CSR / CSC / COO arrays into one canonical float32 CSR; interaction logs into a user-item matrix or one history per user; time and rank decay weights per event |
| `similarity` | `similaripy` (`cosine`, `rp3beta`, `s_plus`, ...) | top-K rows of `matrix1 · matrix2`, normalized: every Python similarity is one `Options` here |
| `normalization` | `similaripy.normalization` | row or column norms, TF-IDF, BM25+, on a canonical copy |
| `serving` | `similaripy.serving` (`SparseKNN`) | `SparseKnn`: a model built from S, named views, single and batch requests, saved models |

The [SimilariPy guide](https://bogliosimone.github.io/similaripy/) explains each
similarity and parameter; the Rust names follow the Python ones.

## Presets

Each Python similarity is an `Options` preset with the same weights (the
Python functions take theirs from these; `s_plus` keeps its own defaults, equal
to `Options::s_plus()`). The other options go on top, by their Python names:
`Options::rp3beta(0.8, 0.6).k(50).threshold(0.01).shrink(Shrink::Stabilized(10.0))`.
There is no default similarity.

| Python | Rust |
|---|---|
| `dot_product` | `Options::dot_product()` |
| `cosine` | `Options::cosine()` |
| `asymmetric_cosine(alpha)` | `Options::asymmetric_cosine(alpha)` |
| `jaccard` | `Options::jaccard()` |
| `dice` | `Options::dice()` |
| `tversky(alpha, beta)` | `Options::tversky(alpha, beta)` |
| `p3alpha(alpha)` | `Options::p3alpha(alpha)` |
| `rp3beta(alpha, beta)` | `Options::rp3beta(alpha, beta)` |
| `s_plus(...)` | `Options::s_plus()`, any option on top |

## Example: from Python to Rust

Recommend items from a log of (user, item) events. In Python:

```python
import similaripy as sim
from similaripy.preprocessing import interactions_to_urm
from similaripy.serving import SparseKNN

users = [10, 10, 20, 20, 30, 30, 40, 40, 40, 50, 50, 60, 60, 70, 70]
items = [101, 102, 103, 105, 101, 103, 101, 102, 104, 102, 105, 104, 105, 103, 104]

urm, user_ids, item_ids = interactions_to_urm(users, items)
urm = sim.normalization.bm25(urm)
S = sim.cosine(urm.T, k=50)

model = SparseKNN(S.T, ids=item_ids)
ids, scores = model.recommend([101, 104], k=3)

model.set_view("in-stock", [102, 103], kind="include")
ids, scores = model.recommend([101, 104], k=3, views=["in-stock"])
```

The same in Rust:

```rust
use similaripy_core::Error;
use similaripy_core::normalization::{Axis, Bm25, bm25};
use similaripy_core::preprocessing::{Duplicates, Interactions, interactions_to_urm};
use similaripy_core::serving::{Build, RecommendOptions, SparseKnn, ViewKind};
use similaripy_core::similarity::{Options, similarity};

fn main() -> Result<(), Error> {
    let users = [10, 10, 20, 20, 30, 30, 40, 40, 40, 50, 50, 60, 60, 70, 70];
    let items = [101, 102, 103, 105, 101, 103, 101, 102, 104, 102, 105, 104, 105, 103, 104];

    let log = Interactions::new(&users, &items);
    let (urm, _user_ids, item_ids) = interactions_to_urm(&log, Duplicates::Sum)?;
    let urm = bm25(&urm, Axis::Rows, &Bm25::default())?;
    // matrix2 is always explicit: Python's default is matrix1.T
    let s = similarity(urm.t(), &urm, &Options::cosine().k(50))?;

    let model = SparseKnn::new(s.t(), &Build::default().ids(&item_ids))?;
    let top3 = RecommendOptions::default().k(3);
    let (ids, _scores) = model.recommend(&[101, 104], &top3)?;
    assert_eq!(ids, [102, 103, 105]);

    model.set_view("in-stock", &[102, 103], ViewKind::Include)?;
    let (ids, _scores) = model.recommend(&[101, 104], &top3.views(&["in-stock"]))?;
    assert_eq!(ids, [102, 103]);
    Ok(())
}
```

A longer one, from a log to a saved model (a time split, decay weights, a
parameter search, views):
[examples/end_to_end.rs](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-core/examples/end_to_end.rs).

Row `i` of `s` holds item `i`'s most similar items. `SparseKnn::new(&s, ..)`
scores a candidate from the neighbors of each history item, `s.t()` from the
candidate's own neighbors: both are valid models, evaluate both
([Orientation of S](https://bogliosimone.github.io/similaripy/serving/#orientation-of-s)).

What differs from Python:

- **Matrices:** a function takes a borrowed `Sparse` (your CSR / CSC / COO
  arrays) and returns an owned `Csr`; a result goes back in as `&m`, or `m.t()`
  for its transpose. The function it goes to makes its own canonical copy
  (`SparseKnn::new` reads a `&Csr` in place).
- **Indices** are `i32` or `i64`. From `usize` or `u32`, convert them once:
  `let indices: Vec<i64> = indices.iter().map(|&i| i as i64).collect();`
- **Your ids are `i64`** wherever a model or an option takes them (histories,
  `Build`, views, `rows`); a log may have `i32` ones. Text ids: [below](#recipes).
- **A log** has `i64` or `i32` ids and `i64` or `f64` timestamps (dates: as
  epoch seconds). `rank_decay` takes its `users` and `timestamps` as
  `&Events::default().users(&users).timestamps(&timestamps)`;
  `reference="user_latest"` is `Reference::user_latest(&users)`.
- **Optional arguments** are chained on an options value, under their Python
  names: `Options::cosine().k(50)`, `Bm25::default().k1(1.5)`. They are plain
  struct fields too, for a value you hold as an `Option`:
  `Options { rows, ..Options::cosine() }`. A new version may add fields: end
  with a preset or `..Default::default()`. A function with a single one takes
  the `Option` itself: `urm_to_histories(&urm, Some(&item_ids))`.
- **`shrink` and `shrink_type`** are one value: `Shrink::Stabilized(10.0)`.
- **No `num_threads`:** the work runs on the current
  [rayon](https://docs.rs/rayon) pool: all the cores, `RAYON_NUM_THREADS` to
  limit them, or a pool of your own ([below](#recipes)).
- **`bm25plus`** is `bm25` with `Bm25::default().delta(1.0)`.
- **`weights`** go with the history they weigh:
  `History::from(&ids).weights(&weights)`.
- **Batches** take one `&HistoryLists` for all the users:
  `interactions_to_histories` and `urm_to_histories` return it, and `.collect()`
  makes one from chosen users or your own lists ([below](#recipes)). Flat
  arrays you already hold go in as a `Lists`, no copy. `out.get(u)` is user
  `u`'s answer, `out.iter()` goes through all of them.
- **`load_model` reads the files.** Python maps them by default; here that is
  `unsafe load_model_mapped`, since a mapped file must not change.
- **`ids()`** is None when the ids are S's column indices (`arange` in Python).
- **`block_size`** is set on the model: `SparseKnn::new(..)?.block_size(..)`.

## Recipes

**Text ids:** number them once, on the whole log, and keep the names.

```rust
use std::collections::HashMap;

let log = [("ann", "tea"), ("ann", "milk"), ("bob", "tea")];
let (mut codes, mut names) = (HashMap::new(), vec![]);
let mut code = |name| {
    *codes.entry(name).or_insert_with(|| {
        names.push(name);
        names.len() as i64 - 1
    })
};
let items: Vec<i64> = log.iter().map(|&(_, item)| code(item)).collect();
assert_eq!(items, [0, 1, 0]);
assert_eq!(names[items[1] as usize], "milk"); // a recommended id's name
// A live history: names the model has never seen are skipped
let history: Vec<i64> = ["milk", "rum"].iter().filter_map(|&i| codes.get(i).copied()).collect();
assert_eq!(history, [1]);
```

**A batch in chunks, or for chosen users:** collect their histories.

```rust
use similaripy_core::preprocessing::{HistoryLists, interactions_to_histories};

let (users, items) = ([10, 10, 20, 30], [101, 102, 103, 101]);
let (user_ids, histories) = interactions_to_histories(&users, &items, None).unwrap();
let chunk: HistoryLists = histories.iter().skip(1).take(2).collect(); // for users 20 and 30

let of = |user| user_ids.binary_search(user).ok().and_then(|u| histories.get(u));
let chosen: HistoryLists = [30, 99].iter().map(|user| of(user).unwrap_or_default()).collect();

let candidates = vec![vec![101, 103], vec![102]]; // your own lists: items to score, say
let to_score: HistoryLists = candidates.iter().collect();
assert_eq!((chunk.len(), chosen.len(), to_score.len()), (2, 2, 2));
```

**Fewer threads:** run the calls in a pool of your own (`rayon` 1.x in your
`Cargo.toml`).

```rust
let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
let threads = pool.install(|| rayon::current_num_threads()); // `similarity(..)`, `recommend_batch(..)`, ...
assert_eq!(threads, 2);
```

**Mix two similarities** (Python: `0.7 * S1 + 0.3 * S2`): `canonical` sums the
entries at the same place.

```rust
use similaripy_core::Error;
use similaripy_core::preprocessing::{Csr, Sparse, canonical};

fn mix(parts: [(&Csr, f32); 2]) -> Result<Csr, Error> {
    let (mut rows, mut cols, mut values) = (vec![], vec![], vec![]);
    for (s, weight) in parts {
        for r in 0..s.n_rows() {
            let (c, v) = s.row(r).unwrap();
            rows.resize(rows.len() + c.len(), r as i64);
            cols.extend_from_slice(c);
            values.extend(v.iter().map(|v| v * weight));
        }
    }
    canonical(Sparse::coo(parts[0].0.shape(), &rows, &cols, &values))
}

let s1 = canonical(Sparse::coo((2, 2), &[0], &[1], &[1.0])).unwrap();
let s2 = canonical(Sparse::coo((2, 2), &[0, 0], &[0, 1], &[4.0, 2.0])).unwrap();
assert_eq!(mix([(&s1, 0.5), (&s2, 0.25)]).unwrap().row(0), Some((&[0, 1][..], &[1.0, 1.0][..])));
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
- **Precision:** values and scores are float32 (about 7 digits), for speed and
  memory. Rounding can swap nearly tied neighbors, and positive and negative
  terms that cancel lose digits. Keep the input reasonably scaled: values whose
  squares leave float32's range (beyond about 1e19, or below 1e-19) are best
  effort, an error or an inaccurate score.
- **Speed:** SimilariPy's own builds use `lto = "fat"` and `codegen-units = 1`
  in the release profile; set them in your workspace for the same speed.

## License

MIT
