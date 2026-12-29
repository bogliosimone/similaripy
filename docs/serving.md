# 🛎️ Serving

`SparseKNN` is the item-KNN serving engine: it serves a similarity matrix S
computed by any similarity function.

```python
from similaripy.serving import SparseKNN
```

## Offline → Save → Online

```python
import similaripy as sim
from similaripy.serving import SparseKNN

# offline: compute S, build the model, save it
S = sim.cosine(URM.T, k=100)
SparseKNN(S.T, ids=item_ids).save_model("models/v3")

# online, in each worker: load (mmap: one copy of S shared by every process)
model = SparseKNN.load_model("models/v3")
ids, scores = model.recommend(history, k=20)       # history: your item ids
```

`score[j] = sum_i w_i * S[i, j]` over the history items `i` (weights 1.0 by
default): the best `k` items with a positive score, best first. The model
never changes; views can; the object is safe to share across threads. Each call
reads the views once, when it starts.

## Methods

Everything is on the `SparseKNN` class: build a `model`, then call its methods.

| Method | Description |
|--------|-------------|
| `model = SparseKNN(S)` | Constructor: builds the model from a square item-item matrix S. |
| `model.recommend(history)` | The top-k items for one history: `(ids, scores)`. |
| `model.recommend_batch(histories)` | `recommend` for a list of histories, in parallel: two lists, one array per user. |
| `model.score(history, ids)` | The scores of the given ids for one history, in your order: e.g. ranking features. |
| `model.score_batch(histories, ids)` | `score` for a list of histories, in parallel: one array per user. |
| `model.set_view(name, ids, kind=)` | Creates or replaces a named view: a list of items, `"include"` (only these) or `"exclude"` (all but these), named per call in `views=`. |
| `model.update_view(name, add=, remove=)` | Adds and removes items of a view in one change. |
| `model.delete_view(name)`, `model.get_view(name)`, `model.list_views()` | Removes a view; its ids and kind; every view's record (version, last change, counts). |
| `model.save_model(path)` | Writes the model to a directory. |
| `model = SparseKNN.load_model(path)` | Class method: a saved model, memory-mapped by default. |
| `model.ids` | Property: the id of each item (column of S). |
| `model.n_ids` | Property: the number of items, `len(model.ids)`. |
| `model.n_recommendable` | Property: the number of items a request can return: those with an entry in their column of S, after `candidate_ids`; views aside. |

## Parameters

**`SparseKNN(S, ...)`**

| Parameter | Description |
|-----------|-------------|
| `S` | Square sparse item-item matrix, e.g. `sim.cosine(URM.T, k=100)` or its transpose (see [Orientation of S](#orientation-of-s)). |
| `ids` | One unique int64 id per item (column of S); histories, results and rules use them. `None` = S's column indices. String ids: [Ids](preprocessing.md#ids). *(default: `None`)* |
| `candidate_ids` | Only these items can ever be recommended; the others are dropped from the model (histories still use them). The model is laid out for the candidates only: its score array covers just them. Changing it means a rebuild. *(default: `None` = all)* |
| `layout` | How items are laid out in memory: speed only, the results are the same up to the order of exactly tied scores and float rounding in the last digits. `'auto'` = the library's choice for recommender catalogues (today `'clustered'`; it may change between versions). `'clustered'`: the most popular items first, the rest grouped by their most popular neighbour (fewer cache misses on large catalogues: −8..−17% latency on a 3M-item catalogue, neutral at 85k). `'popularity'`: the items with the most entries in their column of S first. `'original'`: S's own column order (usually slower; can help when S's ids already group similar items). Exactly tied scores follow the layout: under `'clustered'` the more popular item wins among the most popular ones, otherwise the order is unspecified. Fixed at build, saved with the model. *(default: `'auto'`)* |
| `block_size` | As in the similarity functions: `'auto'`, `None` (no blocking) or an int > 0. Same results at any value. `'auto'` sizes a single request for a busy server (every core sharing its L2 cache at work): blocking is faster under concurrent requests, `None` for a lone request on an idle machine (e.g. one request at a time per process). A setting of this process, not of the model: pickled, not saved (`load_model` takes its own). *(default: `'auto'`)* |
| `num_threads` | Threads for the build. `0` = all cores. *(default: `0`)* |

**`recommend(history, ...)`, `recommend_batch(histories, ...)`**

| Parameter | Description |
|-----------|-------------|
| `history` | Item ids. Order doesn't change the scores; with a server cap (`limits.max_history_ids`), `history_policy` says which end is kept. A duplicate adds its weight; ids the model doesn't have are ignored. In batch: a list with one array per user. |
| `weights` | One finite weight per history id. In batch: one entry per user (an entry may be `None`). *(default: `None` = all 1.0)* |
| `k` | Number of items wanted; fewer when fewer items score > 0. *(default: `10`)* |
| `exclude_history` | Never recommend a history item. *(default: `True`)* |
| `include_ids` | Only these items can be recommended. In batch: one list for every user. *(default: `None` = all)* |
| `exclude_ids` | Never recommend these items. In batch: one list for every user (to exclude items for one user, add them to that user's history with weight 0, with `exclude_history=True`). *(default: `None`)* |
| `views` | Names of views (`model.set_view(...)`), at most 8: an item must be allowed by every one too (AND). In batch: for every user, as the views are when the call starts. See [Availability](#availability). *(default: `None`)* |
| `sorted` | Best first. `False` skips the final sort: the order is then unspecified and can differ between calls. Pass `False` in a retrieval step whose items another stage re-ranks: up to ~2x faster at `k` ≥ 1000 for short histories (the sort is most of the work there), a few % at `k` 100. *(default: `True`)* |
| `num_threads` | Batch only. `0` = all cores (one shared pool), `n` = `n` threads. *(default: `0`)* |

**`score(history, ids, ...)`, `score_batch(histories, ids, ...)`**

| Parameter | Description |
|-----------|-------------|
| `history`, `weights`, `views`, `num_threads` | As in `recommend` / `recommend_batch`; an item a view excludes scores 0.0. |
| `ids` | The item ids to score; duplicates are scored again. In batch: a list with one array per user. |

## Single and batch recommendation

`recommend` serves one user; `recommend_batch` serves a list of users in parallel.

```python
ids, scores = model.recommend(history, weights=w, k=20)              # one user (online)
ids, scores = model.recommend_batch(histories, weights=ws, k=20)     # many users (offline)
```

In a batch call the data is per history and the options are shared: element
`u` of the result equals the single call for history `u`.

| Per history (one entry per user) | Shared (one value for the whole call) |
|---|---|
| `histories`, `weights`, the `ids` to score | `k`, `exclude_history`, `include_ids`, `exclude_ids`, `views`, `sorted` |

The shared `include_ids` / `exclude_ids` are built into one mask once per call. One bad
history fails the whole call. Users who need different options are separate
calls; to exclude items for one user only, see [Recipes](#recipes).

A negative weight is a dislike: each item's score is the weighted sum of its
similarities to the history, so a dislike pushes away what is similar to that
item, and items whose score ends at 0 or below are not returned. The disliked
item stays in the history (`exclude_history` keeps it out).

```python
ids, scores = model.recommend([10, 20], weights=[1, -1], k=3)   # likes 10, dislikes 20
```

Example: batch recommendations from an interaction log, in chunks for millions of users:

<!-- no-test: needs pandas / FastAPI -->
```python
from similaripy.preprocessing import interactions_to_urm, urm_to_histories

URM, user_ids, item_ids = interactions_to_urm(log.user, log.item)   # repeats summed
model = SparseKNN(sim.cosine(URM.T, k=100).T, ids=item_ids)

histories, weights = urm_to_histories(URM, item_ids=item_ids)   # your ids per user
chunk = 100_000
for a in range(0, len(histories), chunk):
    ids, scores = model.recommend_batch(histories[a:a + chunk], weights=weights[a:a + chunk], k=20)
    pd.DataFrame({
        "user": np.repeat(user_ids[a:a + chunk], [len(i) for i in ids]),
        "item": np.concatenate(ids),
        "score": np.concatenate(scores),
    }).to_parquet(f"recs/part-{a // chunk}.parquet")   # one file per chunk
```

## Scoring given items (ranking features)

`score` returns `sum_i w_i * S[i, j]` for each given item `j`, aligned with
`ids`: no top-k, no threshold, history items included, zero and negative
scores as they are. The values are the same bits as `recommend`'s scores. Use
it when another stage picks the candidates, e.g. as a feature for a ranker or to
re-score the candidates of other retrievers.

```python
feat = model.score(history, candidates, weights=w)                      # one user (online)
feats = model.score_batch(histories, candidates_per_user, weights=ws)   # many users (offline)

# 0.0 means no evidence, an unknown item or one outside the model's availability;
# to tell unknown items apart (e.g. a missing value for a tree ranker):
feat = np.where(np.isin(candidates, model.ids), feat, np.nan)
```

Availability at the model level holds: items outside `candidate_ids` or
outside a view in `views` score 0.0. There is no per-call `include_ids` / `exclude_ids`.
Compute the training features with the same views you serve. Cost: about a
`recommend` call without the top-k (the accumulation over the history
dominates).

## Availability

Three ways to restrict the items, by how long they last, combined with **AND**:

| Lifetime | How | Cost | Use for |
|-------|-----|------|---------|
| Permanent: the model | `SparseKNN(S, candidate_ids=ids)`, right in either orientation of S | rebuild to change | items that are never recommended in this model version (e.g. inactive items in a huge catalogue) |
| Named and changeable: a view | `model.set_view(name, ids, kind="include")`, then `views=[name]` per call | one bit per item, kept in the model | rules shared by many requests that change during the day (region, stock, package) |
| One request | `model.recommend(h, include_ids=ids, exclude_ids=ids)` | proportional to the ids; in `recommend_batch`, one bit per item, built once per call | per user or per request rules (e.g. items shown to the user many times) |

`include_ids` = only these items can be recommended, `exclude_ids` = never these.

Example:

```python
# Build, per model version: only these items can be recommended
model = SparseKNN(S.T, ids=item_ids, candidate_ids=recommendable_ids)

# Views, set once and changed while the model serves: one per country, one per package, the stock
# (names: 1-64 of a-z 0-9 _ -, e.g. country codes in lower case)
for c in countries:
    model.set_view(f"country-{c}", catalogue[c], kind="include")
for p in packages:
    model.set_view(f"package-{p}", packages[p], kind="include")
model.set_view("out-of-stock", out_of_stock, kind="exclude")

# Call, per user: the user's views (AND), plus e.g. items shown many times and never clicked (impressions)
views = [f"country-{country}", f"package-{package}", "out-of-stock"]
ids, scores = model.recommend(history, k=20, views=views, exclude_ids=ignored_impressions)

# Availability changes: one step, seen by the next call
model.update_view("out-of-stock", add=[item_7], remove=[item_9])
```

- `views=` combines views per call (at most 8), by name.
  Two masks in all (two views, or one view and `include_ids`) cost what one view
  costs; three or more cost +15..+50% per request. For a combination served
  often, set it as one view.
- `set_view` replaces a view whole, `update_view` adds and removes a few items.
  Calls in flight finish with the views they started with; a batch uses the
  views as they were when it started.
- Each view holds one bit per item (e.g. 117 KB for 934k items).
- A trimmed model and a view with the same items give the same results up to
  the order of exactly tied scores and float rounding: the trimmed model has
  its own layout.

### Views

A view is a named list of item ids with a kind: `"include"` (only these can be
recommended) or `"exclude"` (everything except these). `kind` is required: a
default would turn a forgotten block list into "only the blocked items". A
view is one or the other: two sources (the stock and a block list) are two
views, named together in `views=`, and each source updates its own. Ids the
model doesn't know are ignored; a request naming a view that doesn't exist is
an error. View names: 1-64 characters of `a-z 0-9 _ -`.

`set_view`, `update_view` and `list_views()` return records, numbers and not
the ids (`get_view(name)` returns the ids and the kind):

| Field | Meaning |
|---|---|
| `name`, `kind` | As set. |
| `version` | 1 when the view is created, +1 at each `set_view` / `update_view` that changes it. A view deleted and created again starts at 1. |
| `modified` | The time of that change, UTC text with microseconds. `(version, modified)` together name a state of the view. |
| `known` | The ids of the view's list that the model knows. |
| `allowed` | The items the view lets through. |
| `given`, `unknown` | `set_view` / `update_view` only: the ids passed in this call, and how many of them the model doesn't know. |

`update_view` with nothing to change, and `set_view` with the kind and ids the
view already has, change nothing and keep the `version`. A change only to ids
the model doesn't know is no change either. On the server it is one: its
views store keeps the ids as given, for a later model, so the
[`Client`](client.md)'s same call gets `version` + 1: one of the [two
differences](client.md#same-as-in-process-with-two-exceptions) between them.
`model.set_view(name, **model.get_view(name))` copies a view within the same
model (not to a new model: see [Saving and loading](#saving-and-loading)).

### Recomputing S anyway: fewer neighbours lost

`candidate_ids` and views remove items *after* each item's top-k was cut. When
S is recomputed anyway, the similarity step can restrict it earlier; the
argument depends on the orientation served:

| Served | Pass to the similarity | Effect |
|---|---|---|
| `SparseKNN(S.T, ...)` (candidates = rows of S) | `rows=live_rows` | The same recommendations as `candidate_ids`, less compute. |
| `SparseKNN(S, ...)` (candidates = columns of S) | `include_neighbors=live_cols` | Each item keeps `k` neighbours that can all be recommended; `candidate_ids` would leave fewer. |

`live_rows` / `live_cols` are column numbers of the URM, e.g.
`np.flatnonzero(np.isin(item_ids, live_ids))`. The wrong one of the two raises
nothing and still recommends the other items: keep `candidate_ids` too if in
doubt, it is right in either orientation.

## Saving and loading

`save_model(path)` writes a directory; `SparseKNN.load_model(path)` reads it back
and checks it before use. The views are not saved: set them after `load_model`.

**A new model: set its views from your source**, not from the old model's
views. `get_view` returns only the ids the old model knows, so the ids it
lacked would be lost, e.g. an item blocked before it entered the model:

```python
new = SparseKNN.load_model("models/v4")
new.set_view("blocked", read_blocked_ids(), kind="exclude")   # yours: the block list as your source has it
# not: new.set_view("blocked", **old.get_view("blocked"))     # drops the ids the old model didn't know
```

| Option | Description |
|--------|-------------|
| `load_model(path, mmap=True)` | Maps the files read-only: one copy shared by every worker process. *(default)* |
| `load_model(path, mmap=False)` | Reads the files into memory, e.g. on a network file system (NFS). |
| `load_model(path, block_size=...)` | As `SparseKNN`'s `block_size`: how this process runs requests, so not saved. *(default: `'auto'`)* |
| `save_model(path)` | Writes into a new (or empty) directory; refuses a non-empty one. |

- **A saved model is never changed**: save each version to its own directory
  (e.g. `models/v4`) and switch what the workers load (a config value, or a
  `current` symlink repointed by your deploy). With `mmap=True`, changing or
  truncating a file that a process has loaded is undefined behaviour (a crash
  or wrong results), not an error; `mmap=False` reads the files once.
- **Load files you trust**: a corrupted file is an error, but sizes aren't capped.
- **Pickle vs `save_model` / `load_model`**: a `SparseKNN` pickles with its views (multiprocessing,
  joblib, Ray), but only to the same similaripy version, and every pickle is a
  full copy of S. Each copy then changes its own views.
  For storage, deploys and big models, pass the path and `SparseKNN.load_model` it in
  each worker: one memory-mapped copy shared by all of them.

A saved model is a plain directory of `.npy` files plus `meta.json`, readable
with `np.load` ([format spec](saved-format.md)). The model is saved as built: its `layout` and
`candidate_ids` come with it (`load_model` has no such options). A model saved by a newer format is a clear "upgrade
similaripy" error.

## Orientation of S

A similarity matrix such as `sim.cosine(URM.T, k=100)` keeps the top 100 items per row: row `i` holds item `i`'s most similar items. It can be served in two ways:

- `SparseKNN(S)` scores a candidate from the neighbours of each history item.
  Steady latency: each history item adds at most `k` entries.
- `SparseKNN(S.T)` scores a candidate from its own neighbours in the history.
  A row of `S.T` can be long: a popular item is in many top-k lists.

Which one scores better depends on the dataset and the similarity: evaluate
both.

A few tips based on the similarity family:

| Family | Orientation |
|--------|-------------|
| Symmetric (`cosine`, `jaccard`, `dice`, `dot_product`) | Both are valid models. In our tests `S.T` scored better, more so at larger `k`. |
| Asymmetric (`asymmetric_cosine`, `tversky`, `s_plus`) | Transposing swaps the weights: `asymmetric_cosine(alpha).T` scores as `asymmetric_cosine(1 - alpha)`, `tversky(alpha, beta).T` as `tversky(beta, alpha)`, `s_plus` swaps `tversky_alpha, tversky_beta`, `cosine_row_exponent, cosine_neighbor_exponent`, the popularity and the input exponents (with an `input_*_norm='l1'`, `S.T` is no `s_plus` setting, as in the Graph row): both valid, tune the weights in the one you pick. |
| Graph (`p3alpha`, `rp3beta`) | Prefer `S`: with `alpha = 1`, `S.T` scores candidates like `rp3beta` with `beta = 1` whatever `beta` you pass (only the history weights change). Tune `beta` with `S`. |

## Recipes

Common needs that take no new option:

```python
# Exclude items for one user (also in a batch, where options are shared): add them to the
# history with weight 0. They add nothing to the scores and are still excluded (exclude_history=True).
ids, scores = model.recommend(np.r_[history, also_seen],
                              weights=np.r_[w, np.zeros(len(also_seen))], k=20)

# Items similar to this one: a history of one item
ids, scores = model.recommend([item_id], k=20)

# A user with no history gets an empty answer (no error): keep a popular list on your side
ids, scores = model.recommend([], k=20)
if len(ids) == 0:
    ids, scores = popular_ids[:20], None    # no similarity scores for the fallback

# Mix two similarities: a weighted sum of the matrices (same items, same order), before the build.
# Their values can have very different scales (cosine <= 1, rp3beta much smaller): tune the weights
# on a validation set, or bring both to one scale first.
mixed = SparseKNN((0.7 * S_cosine + 0.3 * S_rp3beta).T, ids=item_ids)

# Filters on a field: one view per value, named in each request
for value, value_ids in categories.items():
    model.set_view(f"category-{value}", value_ids, kind="include")
ids, scores = model.recommend(history, k=20, views=["category-shoes"])

# A retrieval step that another stage re-ranks: skip the final sort
ids, scores = model.recommend(history, k=500, sorted=False)

# Cap a long history (as the server's limits.max_history_ids): keep the newest `cap` ids
# (newest last, as interactions_to_histories gives them). exclude_ids keeps the cut ones out
# of the answer without reading their rows. Unweighted: leave out weights=. In a batch, where
# exclude_ids is shared by every user, set the cut ids' weights to 0 instead: the same items.
cap = 500
ids, scores = model.recommend(history[-cap:], weights=w[-cap:], exclude_ids=history[:-cap], k=20)

# Shorter rows, faster requests: a request reads one row of the model per history id, and a
# similarity built with k=50 holds at most half the entries of k=100. Check what it costs in
# accuracy on a validation set before serving it.
small = SparseKNN(sim.cosine(URM.T, k=50).T, ids=item_ids)
```

An async caller (`asyncio`) runs the call in a thread, so the event loop keeps
serving while the GIL-free call runs:
`ids, scores = await asyncio.to_thread(model.recommend, history, k=20)`.

## Errors

The same failure raises the same Python exception type in process and from
the [`Client`](client.md), which checks what it can before sending; the
code is the server's JSON answer ([its codes](server-api.md#errors); gRPC: [its statuses](server-api.md#grpc)):

| Failure | In process (`SparseKNN`) | On the wire (JSON `code`) | From the `Client` |
|---|---|---|---|
| A view name in `views=` that doesn't exist | `ValueError` | 400 `unknown_view` | `ValueError` (a `ServerError` too) |
| `views=` a bare string instead of a list | `TypeError` | 400 `bad_json` | `TypeError` |
| More than 8 views in one request | `ValueError` | 400 `too_many_views` | `ValueError` (a `ServerError` too) |
| A bad view name (`set_view`), a bad `kind` | `ValueError` | 400 `bad_view_name`, `bad_view_kind` | `ValueError` |
| `set_view` without `kind`; `update_view` with `ids=` (it takes `add` / `remove`) | `TypeError` | 400 `bad_json` | `TypeError` |
| `update_view` / `delete_view` / `get_view` of a view that doesn't exist | `ValueError` | 404 `unknown_view` | `ValueError` (a `ServerError` too) |
| The same id in `add` and `remove` | `ValueError` | 400 `bad_view_update` | `ValueError` (a `ServerError` too) |
| `k` not an integer ≥ 0 | `ValueError` | 400 `bad_json` | `ValueError` |
| `weights` of another length than the history, or not finite | `ValueError` | 400 `bad_weights` | `ValueError` |
| In batch: lists with another number of entries than `histories` | `ValueError` | (one object per query) | `ValueError` |
| History ids the model doesn't know; an empty history | no error: ignored; an empty answer | no error: counted in the answer's `history` | no error |
| A server limit: `k`, score `ids`, batch size, history length, body size | (no limits) | 400 `k_over_max`, `score_ids_over_max`, `batch_over_max`, `history_ids_over_max` (with `history_policy = reject`); 413 `body_too_large` | `ServerError` |
| A refused write: the request address, no or a wrong token, another write running | (none) | 404 `not_found`, 401 `unauthorized`, 409 `write_busy` | `ServerError` |
| No answer | (none) | | `ConnectionError`, `TimeoutError` |

## Beyond items

Nothing in `SparseKNN` is specific to items: it serves any square sparse KNN
graph over one set of ids. The "items" are the graph's nodes, a history is a
set of nodes, and `recommend` returns the nodes closest to it.

- **Lookalike users**: `SparseKNN(sim.cosine(URM, k=100), ids=user_ids)`
  (user-user); the history is a seed audience, the answer its lookalikes.
- **More like this**: `SparseKNN(sim.cosine(sim.normalization.bm25(DTM), k=50), ids=doc_ids)`
  over a document-term matrix (one row per document); the history is one
  document, or the ones a user read.

`ids` and `candidate_ids` then name the nodes (users, documents).

## Use cases

### In production

A server that answers many users, one `recommend` per request:

- **Share one model across threads.** `recommend` releases the GIL, so threads
  run requests in parallel (free-threaded Python too). Across worker
  processes, `load_model` with `mmap=True` shares one copy of S.
- **Forked workers are fine** (gunicorn `--preload`, Celery prefork,
  `multiprocessing` with `fork`): load or compute in the parent, then fork.
  A forked child gets new threads for parallel calls (thread pools don't
  survive `fork()`). Fork while no similaripy call is running in another
  thread, view changes (`set_view`, ...) included: a call in flight at the
  fork can't finish in the child, and after a view change in flight the child
  can miss a view, or crash.
- **Keep `block_size='auto'`** for a server with concurrent requests: a single
  request sizes its work for every core being busy. A process that runs one
  request at a time on an idle machine can use `block_size=None`.
- **Short histories are cheap.** A request costs a few µs of fixed work plus a
  little per history item (table below): cap long histories if your p99
  matters (e.g. the 1000 most recent items), and give weight 0 to the events a
  decay has faded to almost nothing ([Preprocessing](preprocessing.md#shapes)).
- **Memory per thread.** Each thread that serves requests keeps a score buffer
  of up to 4 bytes per item (with `block_size=None`; a block's worth with
  `'auto'`), reused by its later requests: count it per thread of your
  server's pool on a large catalogue.
- **Batch when requests can wait.** `recommend_batch(histories, num_threads=n)`
  scores many users in one call (offline scoring, or requests collected for a
  millisecond or two): the per-call work is paid once.
- **Deploy a new model version** by saving it to a new directory and switching
  what the workers load ([Saving and loading](#saving-and-loading)).
- **No Python service to write?** [`similaripy-server`](server.md) serves a
  saved model over HTTP/JSON and gRPC (experimental); [`Client`](client.md)
  makes the same calls on it.

A minimal FastAPI service (`fetch_history` is your store):

<!-- no-test: needs pandas / FastAPI -->
```python
from fastapi import FastAPI
from similaripy.preprocessing import rank_decay
from similaripy.serving import SparseKNN

app = FastAPI()
model = SparseKNN.load_model("models/v3")    # mmap: one copy of S for every worker process


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 20):   # `def`: FastAPI runs it in its thread pool, in parallel
    history, ts = fetch_history(user_id)    # item ids + their timestamps
    w = rank_decay(timestamps=ts, scale=50) # half-life 50 events: the latest weighs 1
    ids, scores = model.recommend(history, weights=w, k=k)
    return {"items": ids.tolist(), "scores": scores.tolist()}
```

An `async def` endpoint would run every request on the event loop thread, one
at a time.

Example of `recommend` latency by history cap:

| History cap | MovieLens 32M (84k items) | Yambda 500M (3.0M items) |
|-------------|---------------------------|--------------------------|
| 10 | 5 µs / 7 µs | 9 µs / 13 µs |
| 50 | 8 µs / 11 µs | 18 µs / 24 µs |
| 200 | 10 µs / 24 µs | 49 µs / 60 µs |
| 1000 | 10 µs / 80 µs | 185 µs / 250 µs |

p50 / p99 of the Python call, warm; S = `cosine(k=100)`, `k=100`, history
excluded; indicative, one Apple M2 Pro. MovieLens histories are mostly
shorter than 200 items, hence the flat p50.

### Evaluation framework

A framework that wants `fit` / `recommend` needs a few lines:

```python
class ItemKNNRecommender:
    def __init__(self, similarity=sim.cosine, transpose=True, **params):
        # transpose: serve S.T; (see Orientation of S)
        self.similarity, self.transpose, self.params = similarity, transpose, params

    def fit(self, URM):
        S = self.similarity(URM.T, **self.params)
        self.model = SparseKNN(S.T if self.transpose else S)
        return self

    def recommend(self, URM, k=10):
        histories = np.split(URM.indices, URM.indptr[1:-1])
        weights = np.split(URM.data, URM.indptr[1:-1])
        return self.model.recommend_batch(histories, weights=weights, k=k)   # (ids, scores) per user


rec = ItemKNNRecommender(sim.cosine, k=100, shrink=10).fit(URM_train)
ids, scores = rec.recommend(URM_train, k=20)
```
