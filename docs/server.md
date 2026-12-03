# 🖥️ Running the server

`similaripy-server` serves a model saved with
[`SparseKNN.save_model`](serving.md#saving-and-loading) ([format](saved-format.md)) over HTTP/JSON and gRPC, on
one port. It is a single binary (or a Docker image): no Python at serving
time.

!!! warning "Experimental"
    - **What is promised:** server 1.x reads models saved by similaripy 1.x.
      The `/v1` contract (JSON fields, the gRPC proto, config keys) only grows
      within 1.x: new optional request fields, new answer fields, new keys.
    - **While the label is on**, a change that is not additive can still
      come in a minor version (1.y), always with a migration note in the
      [changelog](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-server/CHANGELOG.md).
    - **Upgrade servers before clients:** the JSON endpoint rejects unknown
      fields, so a request with a field from a newer version gets a 400 from
      an older server.
    - **No auth, no TLS:** run it on a private network only
      ([In production](#in-production)).

## Quick start

Save a model in Python:

```python
from similaripy.serving import SparseKNN

SparseKNN(S.T, ids=item_ids).save_model("models/v3")
```

Run the server on it (it listens on `127.0.0.1:8080` by default):

```bash
similaripy-server --model models/v3
```

Ask for recommendations:

```bash
curl -s 127.0.0.1:8080/v1/recommend -d '{"history": [10, 20], "k": 3}'
```

```json
{"ids":[30,40],"scores":[1.0,0.25],"model":{"name":"v3"},
 "request_id":"8480bc835112df61-0-0","k":3,"sorted":true,"views":[],
 "history":{"given":2,"truncated":0,"unknown":0}}
```

Same answer as `SparseKNN.load_model("models/v3").recommend([10, 20], k=3)`: same
ids, same `float32` scores, at most `k` items (only those with a positive
score: here 2).

## Install

**Release archive.** Linux x86_64 and arm64 (glibc ≥ 2.28: Debian 10+,
Ubuntu 18.10+, RHEL 8+) and macOS arm64. Each archive holds the binary, the
license, `recommender.proto` (gRPC), `openapi.json` (JSON) and
`server.example.toml` (every config key with its default and meaning).

```bash
V=1.0.0
T=x86_64-unknown-linux-gnu   # or aarch64-unknown-linux-gnu, aarch64-apple-darwin
URL=https://github.com/bogliosimone/similaripy/releases/download/server-v$V
curl -LO "$URL/similaripy-server-$V-$T.tar.gz" -LO "$URL/SHA256SUMS"
shasum -a 256 --check --ignore-missing SHA256SUMS   # or: sha256sum --check --ignore-missing SHA256SUMS
tar -xzf "similaripy-server-$V-$T.tar.gz"
"./similaripy-server-$V-$T/similaripy-server" --version
```

On macOS the binary is not signed: after downloading it with a browser, run
`xattr -d com.apple.quarantine similaripy-server` once.

**Docker image** (linux/amd64 and linux/arm64), tags `:1.0.0` and `:1.0`
(no `latest`):

```bash
docker run --rm -p 8080:8080 -v "$PWD/models/v3:/model:ro" \
  -e SIMILARIPY_MODEL__NAME=v3 \
  ghcr.io/bogliosimone/similaripy-server:1.0.0 --model /model
```

- The image listens on `0.0.0.0:8080` (outside a container the default is
  `127.0.0.1`), set by the env var `SIMILARIPY_SERVER__ADDR`. An env var
  beats a config file ([Configuration](#configuration)), so change the
  address with `-e SIMILARIPY_SERVER__ADDR=…` or `--server.addr`, not with
  `[server] addr` in a mounted file.
- It runs as a non-root user (uid 65532): the model's files must be readable
  by it.
- Set `model.name`: the default is the directory's name, here `model`.

**From source** (a clone of the repository, Rust from
[rustup](https://rustup.rs)):

```bash
cargo build --release -p similaripy-server
target/release/similaripy-server --version
```

## Configuration

Every setting is a key, `section.key`, settable in three ways. From weakest
to strongest: built-in default < config file < env var < command-line flag.

| Where | Form | Example |
|-------|------|---------|
| File (TOML, `--config FILE`) | `[section]` then `key = value` | `[limits]` then `max_k = 500` |
| Env var | `SIMILARIPY_<SECTION>__<KEY>` (two underscores) | `SIMILARIPY_LIMITS__MAX_K=500` |
| Flag | `--section.key value` (or `--section.key=value`) | `--limits.max_k 500` |

A config file:

```toml
# server.toml
[model]
path = "models/v3"
name = "itemknn-v3"

[limits]
max_history = 500

[views]
path = "views"    # views/in_stock.include.txt, ...
```

```bash
similaripy-server --config server.toml --server.threads 4
```

The release archive's `server.example.toml` lists every key with its default
and meaning: copy it and edit.

- An unknown key (a typo) stops the server at start, naming the key.
- `--print-config` prints the resolved config (TOML) and exits: a dry run
  for CI or a new deployment.
- The server logs the resolved config at start and serves it at
  `GET /config` (so no key ever holds a secret).
- Only env vars starting with `SIMILARIPY_` and containing `__` are config.

| Key | Default | Meaning |
|-----|---------|---------|
| `model.path` | (required) | A `SparseKNN.save_model` directory. A symlink is resolved once at start (set `model.name`, else it is the link's name). |
| `model.mmap` | `true` | Map the model's files instead of reading them into memory (one copy shared by every process on the machine). |
| `model.name` | the directory's name | Returned in every answer: tells model versions apart (e.g. `itemknn-2026-11-16`). |
| `server.addr` | `127.0.0.1:8080` | `host:port` to listen on. |
| `server.threads` | P-cores (macOS), available CPUs (Linux, container CPU limit included) | Server threads, one request at a time each. |
| `server.block_size` | `auto` | `auto`, `off` or entries per block, as in [Serving](serving.md#parameters). |
| `limits.max_k` | `2000` | A larger `k` is rejected. |
| `limits.max_history` | `0` | History ids a request uses; 0 = no cap (as Python). |
| `limits.history_policy` | `truncate` | A longer history: `truncate` (keep the last `max_history` ids) or `reject` ([History](#history)). |
| `limits.max_body_bytes` | `1048576` (1 MiB) | A larger request body is rejected (JSON 413, gRPC `OUT_OF_RANGE`). Raise it for a large `include` (about 100k ids per MiB in JSON). |
| `limits.max_ids` | `10000` | A score request with more `ids` is rejected, never cut ([`POST /v1/score`](#post-v1score-json)). |
| `limits.max_batch` | `64` | A batch request with more queries is rejected (400 `batch_over_max`); a batch's body is still under `limits.max_body_bytes`. |
| `limits.max_connections` | `1024` | Open connections (1 to 1000000). At the cap, new ones wait in the OS backlog until one closes (the open ones keep their file descriptors). An idle gRPC channel keeps its slot: size it for your clients' channels plus probes. |
| `limits.max_view_body_bytes` | `67108864` (64 MiB) | A larger view write body is rejected (413), on `views.write_addr` (about 8M ids as JSON). |
| `timeouts.header_read` | `30` | Seconds a connection has to send a request's headers, and a request its body (JSON: 408; gRPC: `CANCELLED`, `x-error-code` `body_timeout`). Also the idle time after which an HTTP/1.1 keep-alive connection is closed. |
| `timeouts.drain_delay` | `0` | After SIGTERM: seconds still accepting connections with `/ready` answering 503 ([Shutdown](#shutdown)). |
| `timeouts.shutdown_grace` | `10` | Then seconds for open requests to finish. |
| `timeouts.view_write` | `60` | Seconds a view write's body has to arrive (408), on `views.write_addr`. |
| `views.path` | `""` (no views) | The views store: a folder of `NAME.view` files, or `s3://BUCKET/PREFIX` ([Views on S3](#views-on-s3)); the server's own ([Views](#views)); must list at start. |
| `views.reload_interval` | `10` | Seconds between checks of the store (`0` or at least `0.1`): new and changed views are served from the next request on, views gone two checks in a row are removed; `0` = read at start only ([Updating views](#updating-views)). |
| `views.max_views` | `1024` | Views served at most (each holds one bit per item). More views in the store at start is a start error: delete views on the writer before lowering it. |
| `views.write_addr` | `""` (not a writer) | The writer's own address: the view writes (JSON; the `SIMILARIPY_VIEWS_TOKEN` bearer token when set). One writer per store; every instance reads it. |

Relative file paths are relative to the server's working directory.

Short flags kept for scripts: `--model DIR` (= `--model.path`), `--addr`,
`--threads`, `--block-size`, `--max-history`, `--no-mmap`.

## API

The JSON endpoints are also an OpenAPI 3.1 spec,
[`openapi.json`](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-server/openapi.json)
(also in the release archive): import it into a client generator or Postman,
or open it in [Swagger Editor](https://editor.swagger.io) to browse it.

The view writes are on their own address, `views.write_addr`:
[Writing views](#writing-views).

### `POST /v1/recommend` (JSON)

Fields and defaults as Python's
[`recommend`](api/serving.md) (the defaults belong to the request, never to
a deployment):

| Field | Default | Meaning |
|-------|---------|---------|
| `history` | (required) | The user's history, oldest first; ids the model doesn't have are ignored. |
| `weights` | all 1.0 | One per id; a negative weight is a dislike ([Dislikes](#dislikes)). |
| `k` | `10` | Items to return (at most `limits.max_k`); `null` = the default. |
| `exclude_history` | `true` | Never return the history's items. |
| `include` | every item | Only these items can be returned. |
| `exclude` | none | Never these items. |
| `sorted` | `true` | Best first (`true`) or in no particular order ([Sorted or not](#sorted-or-not)); `null` = the default. |
| `views` | none (the whole model) | Named views, ANDed ([Views](#views)); at most 8. |

The answer: `ids` and `scores`, Python's two arrays (best first when sorted),
then the request's context: which `model` answered, the `request_id`, the `k`
and `sorted` used (defaults applied), the `views` as sent, and `history`
counts ([History](#history)).

Headers:

- `x-request-id`: sent by the client (kept if 1-128 printable ASCII characters without
  spaces, e.g. set by an ingress; else replaced) or generated, echoed in the header and the body:
  the key to join a client's log with the server's.
- `Server-Timing: compute;dur=0.031`: the model's compute time in ms.

### `POST /v1/score` (JSON)

The scores of given ids for one history, as Python's
[`score`](api/serving.md): the item-KNN score of each candidate other
retrievers found, as a feature for a ranker. The same bits as
`/v1/recommend`'s score of that item; no top-k, no threshold, history items
included.

| Field | Default | Meaning |
|-------|---------|---------|
| `history` | (required) | As `/v1/recommend`'s (cut past `limits.max_history` the same way). |
| `weights` | all 1.0 | One per id; a negative weight is a dislike ([Dislikes](#dislikes)). |
| `ids` | (required) | The ids to score, at most `limits.max_ids`; duplicates are scored again. |
| `views` | none | Named views, as `/v1/recommend`'s: an id any of them excludes scores 0. |

```bash
curl -s 127.0.0.1:8080/v1/score -d '{"history": [10, 20], "ids": [30, 40, 99]}'
```

The answer: `scores`, one per id in the request's order (0 for an id the
model doesn't have, has no column for, e.g. outside a trimmed build's
candidates, or a view excludes), then the request's context:
`model`, `request_id`, `views` and `history` counts, as `/v1/recommend`'s. The
same headers and errors as `/v1/recommend`, plus `ids_over_max`.

### `POST /v1/recommend_batch` and `/v1/score_batch` (JSON)

Several histories in one call, as Python's `recommend_batch` /
`score_batch`: answer `u` is the single call's answer for query `u`, the
same ids and score bits. At most `limits.max_batch` queries (default 64,
more = 400 `batch_over_max`); the body stays under
`limits.max_body_bytes`.

`/v1/recommend_batch`: `queries`, a list of `{"history", "weights"}`, and
`/v1/recommend`'s other fields (`k`, `exclude_history`, `include`,
`exclude`, `sorted`, `views`) once, shared by every query (one picture of
the views for the whole call). `/v1/score_batch`: `queries`, a
list of `{"history", "weights", "ids"}`, and `views` once.

```bash
curl -s 127.0.0.1:8080/v1/recommend_batch \
  -d '{"queries": [{"history": [10, 20]}, {"history": [30], "weights": [2.0]}], "k": 3}'
```

The answer: `queries`, one answer per query in order (`ids` and `scores`,
or `scores`, and its `history` counts), then the context once. An error in
any query fails the whole call, and its message names the query
(`queries[1]: len(weights) = 2 != len(history) = 1`). A batch runs on one
server thread, query after query: to spread one big batch over the cores,
split it into several calls.

### Errors

Errors of the JSON endpoints are JSON, with the request id in the body and
the header:

```json
{"error": {"code": "k_over_max", "message": "k = 5000 > max_k = 2000", "request_id": "abc-1"}}
```

Branch on `code` (fixed strings: new ones may be added, none change), show
`message` to people (its wording may change).

| Status | `code` | When |
|--------|--------|------|
| 400 | `bad_json` | Not valid JSON, an unknown or missing field, a wrong type |
| 400 | `k_over_max` | `k` > `limits.max_k` |
| 400 | `ids_over_max` | More score `ids` than `limits.max_ids` |
| 400 | `batch_over_max` | More batch `queries` than `limits.max_batch` |
| 400 | `history_over_max` | A history over `max_history` with `history_policy = reject` |
| 400 | `unknown_view` | A name in `views` with no such view, or a view that failed to load (the message has its error) |
| 400 | `too_many_views` | More than 8 names in `views` |
| 400 | `bad_weights` | Weights of the wrong length, or not finite |
| 400 | `weight_over_max` | A weight over 1e30 in magnitude (the server's limit: sums would overflow) |
| 400 | `bad_body` | The body couldn't be read (e.g. malformed chunked encoding) |
| 408 | `body_timeout` | The body didn't arrive within `timeouts.header_read` |
| 413 | `body_too_large` | Body over `limits.max_body_bytes` (a declared `Content-Length` over it: at once) |
| 500 | `internal` | A server error (also logged to stderr with the request id) |

The write address (`views.write_addr`, [Writing views](#writing-views)) adds:

| Status | `code` | When |
|--------|--------|------|
| 400 | `bad_view_name` | A name outside 1-64 of `a-z 0-9 _ -` |
| 400 | `bad_view_kind` | `kind` other than `include` / `exclude` |
| 400 | `bad_view_update` | An id in both `add` and `remove`; a view at the last `version` |
| 401 | `unauthorized` | No token or a wrong one, when `SIMILARIPY_VIEWS_TOKEN` is set (the connection closes) |
| 404 | `unknown_view` | No view by the name in the path |
| 404 | `not_found` | No such route on this address (the message names the other address) |
| 408 | `body_timeout` | The body didn't arrive within `timeouts.view_write` |
| 409 | `write_busy` | Another write is running (refused before its body is read; the connection closes) |
| 409 | `views_over_max` | A new name past `views.max_views`, or a name past it at the last check (served by the next check if a `DELETE` freed a slot) |
| 413 | `body_too_large` | Body over `limits.max_view_body_bytes` (the connection closes) |
| 503 | `store_error` | The views store failed; nothing changed |

### gRPC

`similaripy.v1.Recommender/Recommend`, `/Score`, `/RecommendBatch` and
`/ScoreBatch` on the same port (HTTP/2
without TLS), defined in
[`recommender.proto`](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-server/proto/similaripy/v1/recommender.proto)
(also in the release archive). Same fields, defaults, limits and answers as
JSON; ids and scores come back as two packed arrays, the fast path for large
`k`. With [grpcurl](https://github.com/fullstorydev/grpcurl) (the server has
no reflection: pass the proto):

```bash
grpcurl -plaintext -proto recommender.proto -H 'x-request-id: abc-1' \
  -d '{"history": [10, 20], "k": 3}' 127.0.0.1:8080 similaripy.v1.Recommender/Recommend
```

Differences from JSON (protobuf's rules):

- Empty `weights` = unweighted (proto3 can't tell an empty list from none).
- `include` is a message (`IdList`), so an empty list can be sent: absent =
  every item, an empty list = no item (as JSON's absent vs `[]`).
- Unknown fields are ignored, not rejected.
- Errors are status codes: `INVALID_ARGUMENT` (JSON's 400), `OUT_OF_RANGE`
  (a message over `limits.max_body_bytes`), `CANCELLED` (JSON's 408: the
  message didn't arrive within `timeouts.header_read`), `INTERNAL` (a server
  error or a malformed message). Messages are cut to 256 bytes (JSON too). The metadata carries `x-request-id` and, for the
  server's own errors, `x-error-code` with JSON's `code` (e.g.
  `k_over_max`). An oversized or malformed message is rejected by the gRPC
  library before the server sees it: no `x-error-code`, no
  `x-request-id`.

### Other endpoints

| Path | Answer |
|------|--------|
| `GET /health` | `ok` while the process runs (liveness) |
| `GET /ready` | `ok`, or 503 `draining` after SIGTERM (readiness) |
| `GET /metrics` | Prometheus text ([Metrics](#metrics)) |
| `GET /config` | The resolved config (JSON) |
| `GET /v1/views` | The views, their sizes, their files' known ids and modification times, a failed read's error ([Views](#views)) |

## Answers

**Ids are JSON numbers** (64-bit integers). JavaScript reads numbers as
doubles: ids above 2^53 (9 007 199 254 740 992) lose precision there; use a
parser with big-integer support, or gRPC.

**Ties are fixed for a given model.** Items with exactly the same score are
ordered by the model's internal order, not by id: the same request to the
same saved model always gets the same items and scores in the same order
(and the same bytes with the same `x-request-id`: cache keys, A/B debugging
and tests rely on it), but two models with the same scores may order their ties
differently.

### Sorted or not

A request is sorted by default, as Python's `recommend`. For candidate
generation, where a ranker re-scores the candidates anyway, send
`"sorted": false`: the same items and scores in no particular order, without
the final sort: 19-50% of the compute at `k` ≥ 1000 (JSON +8..+13%
requests/s at `k` 1000-2000). The order is fixed for a given model and server
config, but can change with `server.block_size` or `server.threads`. The
answer's `sorted` says which order it has.

### Dislikes

A negative weight pushes away what is similar to that item: each item's
score is the weighted sum of its similarities to the history, so a dislike
subtracts. Items whose score ends up at 0 or below are not returned.

```bash
# likes 10, dislikes 20: items close to 20 rank lower or drop out
curl -s 127.0.0.1:8080/v1/recommend -d '{"history": [10, 20], "weights": [1, -1], "k": 3}'
```

A disliked item is still in the history, so `exclude_history` keeps it out of
the answer. Same in Python's `recommend` (`weights=[1, -1]`) and in
`/v1/score` (scores can then be negative).

### History

The history is used oldest → newest, whole by default (as Python). With
`limits.max_history` set (e.g. 500), at most that many ids:

- `truncate` (default): the oldest ids are cut, the last `max_history` kept;
  cut ids are still excluded from the answer when `exclude_history` is on.
- `reject`: a longer history is a 400 / `INVALID_ARGUMENT`.

An empty history (a new user) is not an error: the answer has no items
(`"ids": []`; `/v1/score`: all scores 0). Fall back to something else, e.g. popular items.

Each answer counts its history: `given` (ids sent), `truncated` (cut) and
`unknown` (ids the model doesn't have, among the rest: ignored). A high
`unknown` rate usually means a client sends ids from another catalogue or
model version.

## Views

A view is a named set of items that can be recommended (e.g. "in stock in
Italy"): the server-side form of [`set_view`](serving.md#availability),
one bit per item, S shared. Views come from one folder, `views.path`: each
view is one or two files named after it, one integer id per line
(`np.savetxt(path, ids, fmt="%d")`).

```text
views/
  in_stock.include.txt      # view in_stock: only these items
  no_adult.exclude.txt      # view no_adult: every item but these
  eu.include.txt            # view eu: these items...
  eu.exclude.txt            #   ...minus these
```

- **Names:** 1-64 of `a-z 0-9 _ -`. A file with a view suffix and another
  name is skipped (logged once).
- **Ignored:** dot-files and dot-directories (temporary files, a
  ConfigMap's `..data`), other names, sub-directories. Symlinks are followed.
- **`NAME.meta.json` is reserved** for view settings of a later server: a
  view that has one is listed with an error and not served, so an older
  server never ignores its settings.
- **At most `views.max_views`** (default 1024). More views in the store at
  start is a start error (to lower it, delete views on the writer first).
  A file that arrives later past the limit (only from outside the writer)
  never replaces a served view: it is listed with an error and logged, and
  served once a place frees up.
- A file is read by one view only: for "in stock, no adult", send
  `"views": ["in_stock", "no_adult"]` (below), or write the combination as
  its own view.

Ids the model doesn't have are ignored: the start-up log and `GET /v1/views`
show how many ids of each file the model knows (a file in the wrong id
space reads "0 known").

A request names views with `"views": ["in_stock"]`. Without any it gets the
whole model, as `SparseKNN.recommend` does: there is no default view. An unknown name is a 400 `unknown_view`; so is a view
whose files failed to load at start (the message has the error; `GET
/v1/views` lists it with `allowed: null`). The request's own `include` /
`exclude` apply on top (AND): a request can narrow a view, never widen it.
Example: view `in_stock` = items 1-1000, request `"include": [5, 7, 2000]` →
candidates 5 and 7 (2000 is not in stock).

`"views": ["no_adult", "eu"]` names more views: an item must be allowed by
every one of them, so several rules combine per
request without a view for each combination. At most 8 names (more: 400
`too_many_views`), by design: every view past the second adds a test per
candidate, so a combination that needs more is cheaper precomputed as one
view (its own files), or sent as the request's `include`. Each name must be
a view in the folder (else `unknown_view`). The answer echoes them, and
`view_requests_total{view}` counts each name a request used.

### Views on S3

`views.path = "s3://BUCKET/PREFIX"` keeps the views store under an S3
prefix, shared by every instance: no shared disk needed. Credentials,
region and endpoint come from the standard `AWS_*` environment variables:
access keys, a web identity token (EKS), the ECS container credentials or
the instance role; `AWS_REGION` = the bucket's region (default
`us-east-1`); `~/.aws` profiles are not read. An S3-compatible server: `AWS_ENDPOINT` (plus `AWS_ALLOW_HTTP=true`
for plain HTTP). TLS uses the system's CA certificates.

Each check is one `LIST` per 1000 views and no `GET` when nothing changed:
a file's size and ETag in the listing say whether it changed; only a
changed file is read. With the default `views.reload_interval` (10 s),
one instance makes about 8,600 `LIST` requests a day per 1000 views.

### Writing views

One instance, the writer, sets `views.write_addr` (e.g. `0.0.0.0:8081`): a
second address for the view writes, Python's view calls over HTTP. It
writes the views store (`views.path`, a folder or S3) and serves each
change at once; every other instance reads the store and has it within
`views.reload_interval`. One writer per store: two would overwrite each
other's changes (on Kubernetes, deploy the writer with `strategy: Recreate`,
so a rollout never runs two).

| Call | Python | Body | Answer |
|------|--------|------|--------|
| `PUT /v1/views/{name}` | `set_view` | `{"ids": [...], "kind": "include"}` | the view's record and the call's counts |
| `PATCH /v1/views/{name}` | `update_view` | `{"add": [...], "remove": [...]}` | the same |
| `DELETE /v1/views/{name}` | `delete_view` | none | 204 |
| `GET /v1/views/{name}` | `get_view` | none | `{"ids": [...], "kind": ...}` (what `PUT` takes) |
| `GET /v1/views` | `list_views` | none | every view's record |

```bash
curl -X PUT localhost:8081/v1/views/in_stock -H "Authorization: Bearer $SIMILARIPY_VIEWS_TOKEN" \
  -d '{"ids": [1000, 1007, 1014], "kind": "include"}'
```

- **A change** gets `version` + 1 and a new `modified`; the same kind and
  set as stored is no change (no write, `version` kept). The store keeps
  ids the model doesn't know (a later model may have them), so a change
  only to those is still a change here (in process it is none).
- **One write at a time:** another write meanwhile is 409 `write_busy`,
  refused before its body is read (the connection closes): retry. Send large
  bodies with `Expect: 100-continue` (curl does past 1 MiB), so a refusal
  (409, 401, 413) arrives before the body is sent. A write's body has
  `limits.max_view_body_bytes` (default 64 MiB, about 8M ids) and
  `timeouts.view_write` (default 60 s).
- **The token:** with `SIMILARIPY_VIEWS_TOKEN` set (read at start, never
  printed), every call on the write address needs `Authorization: Bearer
  <token>`, else 401. It guards against mistakes, not attackers: plain HTTP
  carries it in clear. Without it the writer logs a warning at start. One
  trailing newline is dropped (a secret file written with `echo`); an empty
  token, or one with a space, a control character or a non-ASCII byte, is a
  start error (a header can't carry it).
- **Start:** the writer puts and removes a probe file (a read-only mount
  or credentials that can't write fail the start, not the first write) and
  clears a folder's leftover staging files (`NAME.view#N`, from a write cut
  short, older than `timeouts.view_write`). A folder's writes are synced to disk before the call answers.
- **A failed store call** is read back: done after all, or 503
  `store_error` with nothing changed. A view file that is bad or unreadable
  can be replaced with `PUT` (`PATCH` needs to read it: 503).

### Updating views

The server scans the folder every `views.reload_interval` seconds (default
10): the next request uses the result, requests in flight finish with what
they started with. Only the changed views are rebuilt (one bit per item,
milliseconds); the others and the model are not touched. So a stock list
refreshed every few minutes needs no restart and no new model.

- **Add a view:** write its file(s). **Change one:** write a new file, then
  rename it over the old one (`mv` is atomic on one file system; name the
  temporary file with a leading dot so the scan ignores it), or swap a
  symlink: the reader never sees half a file. Don't edit a file in place: a
  scan during the write can read part of it, and on file systems with
  coarse modification times the rest of the write may never be noticed.
- **Remove a view:** delete its file(s). It is removed once they are gone
  two scans in a row (a sync that deletes then copies a file never drops a
  view); deleting one of a view's two files leaves the other rule, the same
  way.
- **A file that fails to read** (a bad line, unreadable) keeps its view as
  it was: logged once per change of the file, counted in
  `view_reload_errors_total{view}`, and shown as the view's `error` in
  `GET /v1/views`. The other views still reload. A view in error is read
  again at every scan, so a passing failure heals by itself. At start
  there is nothing to keep: the view is listed with its error and not
  served until a scan reads it (never a start error: a bad file must not
  crash-loop every pod).
- **An unreadable folder** at start is a start error; later, every view is
  kept as it is (logged once).
- **Is my edit live?** `GET /v1/views` shows each file's `modified` time as
  read and its `ids`; `view_last_reload_timestamp_seconds` the last scan
  that changed a view.
- **Two files of one view** are two writes: for one scan a reader can see
  one new and one old. Change one rule per write, or accept one scan of
  mixed state.
- **A new model** (1.1's hot swap, or a restart) rebuilds every view over
  it, from the folder at that moment. If the new model changes item ids
  (a new catalog), write the new view files first, then publish the model.

Each pod reads its own folder: the source of truth for the views lives
outside the pods (object storage, a ConfigMap, a volume), and every pod
pulls it. A new pod gets the views at start; every pod converges within
`reload_interval` of its copy changing.

**Small lists: a ConfigMap.** A ConfigMap holds at most 1 MiB, about 100k
ids over all its files. Mount it as the folder: its keys are the file names.
Kubernetes updates a mounted ConfigMap by writing a new directory and
swapping a symlink, which the server follows; the change reaches the pods
within about a minute, plus `reload_interval`. Don't mount it with
`subPath`: those files never update.

```yaml
# kubectl create configmap views --from-file=views/ \
#   --dry-run=client -o yaml | kubectl apply -f -      (to create or update it)
spec:
  containers:
    - name: server
      env:
        - {name: SIMILARIPY_VIEWS__PATH, value: /views}
      volumeMounts:
        - {name: views, mountPath: /views, readOnly: true}
  volumes:
    - name: views
      configMap: {name: views}
```

**Large lists: a sidecar from object storage.** A pipeline writes the view
files to a bucket prefix; in each pod, an init container copies them into a
shared `emptyDir` before the server starts (it reads the folder at start),
and a sidecar keeps the copy in sync: it downloads into a dot-directory the
server ignores, renames each changed file into place, and deletes the files
gone from the bucket:

```yaml
spec:
  initContainers:
    - name: views-init
      image: amazon/aws-cli
      command: [sh, -c, "aws s3 sync s3://my-bucket/views/ /views/"]
      volumeMounts: [{name: views, mountPath: /views}]
  containers:
    - name: server
      env:
        - {name: SIMILARIPY_VIEWS__PATH, value: /views}
      volumeMounts: [{name: views, mountPath: /views, readOnly: true}]
    - name: views-sync
      image: amazon/aws-cli
      command:
        - sh
        - -c
        - |
          while true; do
            sleep 300
            aws s3 sync s3://my-bucket/views/ /views/.next/ --delete || continue
            for f in /views/.next/*; do
              b=$(basename "$f")
              [ "$(md5sum < "$f")" = "$(md5sum < "/views/$b" 2>/dev/null)" ] ||
                { cp "$f" "/views/.$b.tmp" && mv "/views/.$b.tmp" "/views/$b"; }
            done
            for f in /views/*; do
              [ -e "/views/.next/$(basename "$f")" ] || rm -f "$f"
            done
          done
      volumeMounts: [{name: views, mountPath: /views}]
  volumes:
    - {name: views, emptyDir: {}}
```

Unchanged files keep their inode (the checksum skips them), so only the
changed views are rebuilt. The bucket is the source of truth: a rescheduled pod
starts from it, never from another pod.

Cost (Yambda 500M, one thread): a request without a view pays nothing; a
broad view (90% of the items) about +3% CPU per request; a narrow one (10%)
+10-14% at `k` 100 and +3% at `k` 2000, as more candidates are checked
against it. Two names in `views` (two masks) cost what one view
costs; three or more masks pay a test per mask for each candidate (+15-50%
per request vs the same rules as one view): for a combination served often,
write it as one view.

### View folder format (stable in 1.0)

The contract between the server and anything that writes views (a pipeline,
a sync sidecar, a later `write_view` helper). Within 1.x a server reads
every folder valid by these rules the same way; new settings come only
through the reserved `NAME.meta.json`.

**Folder.** `views.path`: only its direct entries count. Regular files and
symlinks to them are read (a dangling symlink = absent); sub-directories,
names starting with `.`, names that aren't UTF-8 and names with another
suffix are ignored.

**File names.** `NAME.include.txt`, `NAME.exclude.txt`, `NAME.meta.json`,
with `NAME` 1-64 characters of `a-z 0-9 _ -`. A file with one of these
suffixes and any other `NAME` is skipped (logged once). A view exists while
at least one of its files does.

| File | Meaning |
|------|---------|
| `NAME.include.txt` | The items the view allows; absent = every item. Empty = no item. |
| `NAME.exclude.txt` | Items the view never returns, applied after `include`; absent or empty = none. |
| `NAME.meta.json` | Reserved for view settings of a later server. A 1.0 server lists the view with an error and doesn't serve it (whatever the content), so an older server never ignores settings it can't apply. |

**Id file syntax** (`include` / `exclude`):

- UTF-8 text, one id per line; lines end with `\n` or `\r\n`, the last one
  may have no line end; a byte-order mark before the first id is allowed.
- A line is a decimal integer in the signed 64-bit range (`-` or `+` sign
  allowed), with optional spaces or tabs around it: the item ids of the
  model (`SparseKNN(S, ids=...)`, else column indices).
- Blank lines (empty or only spaces) and comment lines (`#` as the first
  character after optional spaces) are ignored: e.g. a first line
  `# in_stock from job inventory-export, snapshot 2026-11-24T10:00Z` says
  where the file came from. Nothing else is allowed on a line: no comment
  after an id, no second column, no separators.
- Order doesn't matter, duplicates are allowed, ids the model doesn't have
  are ignored (`GET /v1/views` shows how many it knows).
- Any other line makes the whole file fail to read: the error names the
  file and line, and the view keeps its previous ids (at start: not served).
- Written by numpy: `np.savetxt(path, ids, fmt="%d", header="...")` (the
  header becomes `#` comment lines). The Rust core reads and writes this
  format (`similaripy_core::serve::view_file`: `read_ids`, `write_ids`
  with the atomic replace below).

**Writing safely.**

- **Replace a file:** write the new content to a temporary file in the same
  folder whose name starts with `.` (e.g. `.in_stock.include.txt.tmp`: the
  scan ignores it), flush it to disk, then rename it over the target. The
  rename is atomic on one file system, so a scan sees the old file or the
  new one, never part of one. Never edit a file in place. Swapping a symlink
  (as a Kubernetes ConfigMap does) is safe too.
- **Add a view:** write its file(s) the same way. **Remove a view:** delete
  its files; it goes once they are gone two scans in a row. Deleting one of
  two files removes that rule the same way.
- **One view, two files:** two renames; a scan between them sees one new and
  one old file. Change one rule per write, or accept one scan of mixed state.


## Metrics

`GET /metrics`, Prometheus text format, names prefixed with
`similaripy_server_`:

| Metric | Meaning |
|--------|---------|
| `info{version, model}` | Always 1: the server's version and the model it serves (which pod serves which model during a rolling update) |
| `threads`, `block_size`, `items`, `active_items` | Gauges: the setup |
| `requests_total{thread}` | Requests computed, per thread (a batch: each query) |
| `bad_requests_total` | Requests rejected before compute (JSON body: parse, unreadable, 408, 413; `k`, score `ids`, history, views, weights of a cut history) |
| `errors_total` | Requests the model rejected (weights) |
| `truncated_total` | Histories cut to `max_history` |
| `history_ids_total`, `known_ids_total` | History ids used, and those the model has |
| `view_requests_total{view}` | Requests per named view: each name in `views` (one series per view in the folder: a removed view's series disappear, a re-added one restarts at 0) |
| `view_reloads_total` | Store checks that added, rebuilt or removed a view ([Updating views](#updating-views)) |
| `view_reload_errors_total{view}` | Changes to a view's file that failed to read (it kept its previous state, or isn't served if it had none) |
| `view_last_reload_timestamp_seconds` | Unix time of the last check that changed a view, 0 = none since start: alert when it gets older than your update period |
| `view_allowed{view}`, `view_version{view}`, `view_modified_microseconds{view}` | Gauges per served view: the items it lets through, and its state (`version`, `modified` as Unix microseconds: exact, compare it to the writer's) |
| `compute_seconds{endpoint, proto}` | Histogram: the model's compute, per endpoint (`recommend`, `score`, `recommend_batch`, `score_batch`: a batch's queries' sum) and format (`json`, `grpc`) |
| `request_seconds{endpoint, proto}` | Histogram: the handler (JSON: parse + compute + serialize) |

Plus the standard `process_cpu_seconds_total`, `process_start_time_seconds`
and `process_resident_memory_bytes` (Linux and macOS; it includes the pages
of a mapped model read so far).

To see them on a dashboard, the repository has a local stack (server,
Prometheus, Grafana with a ready dashboard, a load generator) that starts
with one command:
[`crates/similaripy-server/observability`](https://github.com/bogliosimone/similaripy/tree/master/crates/similaripy-server/observability).

## In production

- **Private network only.** No auth, no TLS: anyone who reaches the port can
  query it, and `Server-Timing` tells them the compute time. Put an ingress
  or a service mesh with TLS and auth in front of it if it must be reached
  from outside.
- **Resource limits.** A connection holds at most 64 HTTP/2 streams (64
  bodies of up to `limits.max_body_bytes` in memory), 16 KB of headers, and
  `limits.max_connections` connections are open at once: with the defaults,
  about 64 GiB in the worst case (`max_connections` x 64 x
  `max_body_bytes`). Lower `max_connections` (or the body limit) to fit the
  container's memory if untrusted clients can reach it. There is no global
  in-flight request cap (load shedding) yet: a later version may add one.
- **Threads.** Each thread answers one request at a time, start to finish
  (a request takes tens of µs to about a ms). A connection stays on one
  thread: send concurrent requests over several connections.
- **gRPC clients:** a gRPC channel is one HTTP/2 connection, so one channel
  = one server thread. Open several channels, or put an L7 (HTTP/2-aware)
  load balancer in front, which spreads requests, not connections.
- **Proxies too.** A sidecar or ingress in front keeps a pool of upstream
  connections (e.g. nginx `keepalive 8`): at most that many threads get
  work. Keep the pool at least `server.threads`;
  `requests_total{thread}` shows the balance.
- **Logs.** Start-up, shutdown and one stderr line per server error (500 /
  `INTERNAL`, with the request id); client errors (4xx) are only counted.

### Sizing

- **Memory.** With `mmap` (the default) the model's files are read through
  the page cache, which counts in a container's memory: set the memory
  limit to at least the model directory's size plus a little per thread.
  A lower limit isn't an out-of-memory kill but pages dropped and re-read
  from disk (latency spikes). With `model.mmap = false` the model is
  ordinary memory: a limit under the model's size kills the process.
- **Per thread:** at most 4 bytes x active items (the score accumulator;
  less with column blocks). **Per view:** items / 8 bytes (one bit per
  item).
- **Network volumes.** With `mmap`, a page not in memory is a network read
  inside a request. Copy the model to local disk (bake it into the image,
  or an `emptyDir` filled at start), or set `model.mmap = false`.
- **Threads without a CPU limit.** `server.threads` defaults to the CPU
  *limit*. With only a CPU request (no limit) it sees the whole node (e.g.
  64 threads for a 4-CPU request): set `server.threads` to the request.

### Shutdown

On SIGTERM (or Ctrl-C), in order:

1. `/ready` answers 503, connections are still accepted for
   `timeouts.drain_delay` seconds;
2. the listener closes: new connections are refused;
3. open requests get `timeouts.shutdown_grace` seconds to finish (HTTP/1.1
   connections close after their response, HTTP/2 ones get a GOAWAY);
4. the process exits 0. A second signal exits at once with 1.

### Kubernetes

**Getting the model into the pod.** The simplest way: bake it into an
image on top of the server's, one image tag per model version (a rollout or
a rollback is an image change):

```dockerfile
FROM ghcr.io/bogliosimone/similaripy-server:1.0.0
COPY --chown=65532 models/itemknn-2026-11-16 /model
ENV SIMILARIPY_MODEL__PATH=/model SIMILARIPY_MODEL__NAME=itemknn-2026-11-16
```

The example below mounts a shared volume instead (a
`PersistentVolumeClaim`). Another common way: an init container copies the
model from object storage (S3, GCS) into an `emptyDir` before the server
starts.

A pod is stopped with SIGTERM, then killed after
`terminationGracePeriodSeconds` (default 30). The load balancer takes a few
seconds to notice the pod is going: `drain_delay` keeps it answering until
then.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommender
spec:
  replicas: 3
  selector:
    matchLabels: {app: recommender}
  template:
    metadata:
      labels: {app: recommender}
    spec:
      terminationGracePeriodSeconds: 30
      containers:
        - name: server
          image: ghcr.io/bogliosimone/similaripy-server:1.0.0
          args: ["--model", "/models/itemknn-2026-11-16"]
          env:
            - {name: SIMILARIPY_MODEL__NAME, value: itemknn-2026-11-16}
            - {name: SIMILARIPY_TIMEOUTS__DRAIN_DELAY, value: "5"}
            - {name: SIMILARIPY_TIMEOUTS__SHUTDOWN_GRACE, value: "10"}
          ports:
            - containerPort: 8080
          startupProbe:          # the model loads before the port opens
            httpGet: {path: /health, port: 8080}
            periodSeconds: 2
            failureThreshold: 60   # up to 2 minutes
          livenessProbe:
            httpGet: {path: /health, port: 8080}
          readinessProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 2
          resources:
            limits: {cpu: "4"}
          volumeMounts:
            - {name: models, mountPath: /models, readOnly: true}
      volumes:
        - name: models
          persistentVolumeClaim: {claimName: models}   # where your saved models live
```

- **Startup** probe: the server loads the model before it opens the port
  (seconds for a multi-GB model on a slow volume). Without it the liveness
  probe can kill the pod before it listens, in a loop.
- **Liveness** `/health` stays ok while draining, so the pod isn't killed
  mid-drain; **readiness** `/ready` turns 503 at SIGTERM, so it stops
  getting traffic.
- `drain_delay` (5 s) + `shutdown_grace` (10 s) must stay under
  `terminationGracePeriodSeconds` (30 s).
- `server.threads` defaults to the CPU limit (here 4). No CPU limit? Set
  `SIMILARIPY_SERVER__THREADS` to the CPU request ([Sizing](#sizing)).
- HTTP/1.1 clients that keep connections open longer than
  `timeouts.header_read` (30 s) without a request see them closed. A pooled
  client usually reconnects, but a POST sent just as the server closes can
  fail (Python `requests` doesn't retry POST): set the client's idle timeout
  under 30 s, or retry.
- A new model = a new directory and a new `--model` path: a rolling update
  replaces the pods one by one.

### Changing the model

- **Never write into a directory a server is serving**, not even to
  overwrite a file with the same contents: with `mmap` (the default) the
  files are mapped, and changing one under the server crashes it (SIGBUS)
  or serves mixed data. Save each model to a new directory
  (`models/itemknn-2026-11-17`); deleting the old one once no server uses it
  is safe.
- **A `current` symlink** to the latest directory works: the server resolves
  it once at start and reads every file from that directory, even if the
  link is flipped during the load. Flipping it later changes nothing until a
  restart. Set `model.name` (e.g. from your deploy script), or every answer
  names the model `current`.
- **Save with item ids** (`SparseKNN(S, ids=...)`): the ids in requests
  are then your catalogue's ids, and a client that sends ids from another
  catalogue or model version shows up in `history.unknown` and
  `known_ids_total`. A model saved without ids accepts any id below its
  item count, so such a mismatch goes unnoticed.
