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
      ([In production](deployment.md#in-production)).

Running it in production (the writer, the views job, Kubernetes, new
models): [Deploying the server](deployment.md).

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
score: here 2). From Python, [`similaripy.client.Client`](client.md) makes the same calls
with the same arguments and results as `SparseKNN`.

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

To check that an archive was built by this repository's release workflow
(build provenance, with the [GitHub CLI](https://cli.github.com)):

```bash
gh attestation verify "similaripy-server-$V-$T.tar.gz" --repo bogliosimone/similaripy \
  --signer-workflow bogliosimone/similaripy/.github/workflows/server-release.yml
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

Its provenance (`gh` reads the image from the registry: run `docker login
ghcr.io` first if it reports an authentication error):

```bash
gh attestation verify oci://ghcr.io/bogliosimone/similaripy-server:1.0.0 --repo bogliosimone/similaripy \
  --signer-workflow bogliosimone/similaripy/.github/workflows/server-release.yml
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
max_history_ids = 500

[views]
path = "views"    # the views store (written through the writer)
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
| `limits.max_history_ids` | `0` | History ids a request uses; 0 = no cap (as Python). |
| `limits.history_policy` | `keep_first` | A longer history: `keep_first` or `keep_last` (the `max_history_ids` kept) or `reject` ([History](#history)). |
| `limits.max_body_bytes` | `1048576` (1 MiB) | A larger request body is rejected (JSON 413, gRPC `OUT_OF_RANGE`). Raise it for a large `include_ids` (about 100k ids per MiB in JSON). |
| `limits.max_score_ids` | `10000` | A score request with more `ids` is rejected, never cut ([`POST /v1/score`](#post-v1score-json)). |
| `limits.max_batch` | `64` | A batch request with more queries is rejected (400 `batch_over_max`); a batch's body is still under `limits.max_body_bytes`. |
| `limits.max_connections` | `1024` | Open connections (1 to 1000000). At the cap, new ones wait in the OS backlog until one closes (the open ones keep their file descriptors). An idle gRPC channel keeps its slot: size it for your clients' channels plus probes. |
| `limits.max_view_body_bytes` | `67108864` (64 MiB) | A larger view write body is rejected (413), on `views.write_addr` (about 8M ids as JSON). |
| `timeouts.header_read` | `30` | Seconds a connection has to send a request's headers, and a request its body (JSON: 408; gRPC: `CANCELLED`, `x-error-code` `body_timeout`). Also the idle time after which an HTTP/1.1 keep-alive connection is closed. |
| `timeouts.drain_delay` | `0` | After SIGTERM: seconds still accepting connections with `/ready` answering 503 ([Shutdown](deployment.md#shutdown)). |
| `timeouts.shutdown_grace` | `10` | Then seconds for open requests to finish. |
| `timeouts.view_write` | `60` | Seconds a view write's body has to arrive (408), on `views.write_addr`. |
| `views.path` | `""` (no views) | The views store: a folder of `NAME.view` files, or `s3://BUCKET/PREFIX` ([Views on S3](#views-on-s3)); the server's own ([Views](#views)); must list at start. |
| `views.reload_interval` | `10` | Seconds between checks of the store (`0` or at least `0.1`): new and changed views are served from the next request on, views gone two checks in a row are removed; `0` = read at start only ([How changes reach the instances](#how-changes-reach-the-instances)). |
| `views.max_views` | `1024` | Views served at most (each holds one bit per item). More views in the store at start is a start error: delete views on the writer before lowering it. |
| `views.write_addr` | `""` (not a writer) | The writer's own address: the view writes (JSON; the `SIMILARIPY_VIEWS_TOKEN` bearer token when set). One writer per store; every instance reads it. |
| `log.format` | `text` | `text` (`similaripy-server: message`, problems prefixed `warning:` or `error:`) or `json` (one object per line: `ts`, `level`, `msg`), for a log pipeline ([Deploying: Logs](deployment.md#in-production)). |
| `log.access` | `false` | One line per call on `server.addr`: request id, endpoint, transport (`http` or `grpc`), outcome (`ok` or the [error code](#errors)), milliseconds. |
| `log.access_min_ms` | `0` | With `log.access`: only calls at least this slow (`0` = every call; e.g. `50` = a slow log). |

Relative file paths are relative to the server's working directory.

Short flags: `--model DIR` (= `--model.path`) and `--addr`.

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
| `history` | (required) | The user's history. Order doesn't change the scores; with a server cap (`limits.max_history_ids`), `history_policy` says which end is kept. Ids the model doesn't have are ignored. |
| `weights` | all 1.0 | One per id; a negative weight is a dislike ([Dislikes](#dislikes)). |
| `k` | `10` | Items to return (at most `limits.max_k`); `null` = the default. |
| `exclude_history` | `true` | Never return the history's items. |
| `include_ids` | every item | Only these items can be returned. |
| `exclude_ids` | none | Never these items. |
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
| `history` | (required) | As `/v1/recommend`'s (cut past `limits.max_history_ids` the same way). |
| `weights` | all 1.0 | One per id; a negative weight is a dislike ([Dislikes](#dislikes)). |
| `ids` | (required) | The ids to score, at most `limits.max_score_ids`; duplicates are scored again. |
| `views` | none | Named views, as `/v1/recommend`'s: an id any of them excludes scores 0. |

```bash
curl -s 127.0.0.1:8080/v1/score -d '{"history": [10, 20], "ids": [30, 40, 99]}'
```

The answer: `scores`, one per id in the request's order (0 for an id the
model doesn't have, has no column for, e.g. outside a trimmed build's
candidates, or a view excludes), then the request's context:
`model`, `request_id`, `views` and `history` counts, as `/v1/recommend`'s. The
same headers and errors as `/v1/recommend`, plus `score_ids_over_max`.

### `POST /v1/recommend_batch` and `/v1/score_batch` (JSON)

Several histories in one call, as Python's `recommend_batch` /
`score_batch`: answer `u` is the single call's answer for query `u`, the
same ids and score bits. At most `limits.max_batch` queries (default 64,
more = 400 `batch_over_max`); the body stays under
`limits.max_body_bytes`.

`/v1/recommend_batch`: `queries`, a list of `{"history", "weights"}`, and
`/v1/recommend`'s other fields (`k`, `exclude_history`, `include_ids`,
`exclude_ids`, `sorted`, `views`) once, shared by every query (one picture of
the views for the whole call). `/v1/score_batch`: `queries`, a
list of `{"history", "weights", "ids"}`, and `views` once.

```bash
curl -s 127.0.0.1:8080/v1/recommend_batch \
  -d '{"queries": [{"history": [10, 20]}, {"history": [30], "weights": [2.0]}], "k": 3}'
```

The answer: `results`, one per query in order (`results[i]` is the result of
`queries[i]`: `ids` and `scores`, or `scores`, and its `history` counts),
then the context once. An error in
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
| 400 | `score_ids_over_max` | More score `ids` than `limits.max_score_ids` |
| 400 | `batch_over_max` | More batch `queries` than `limits.max_batch` |
| 400 | `history_ids_over_max` | A history over `max_history_ids` with `history_policy = reject` |
| 400 | `unknown_view` | A name in `views` with no such view, or a view that failed to load (the message has its error) |
| 400 | `too_many_views` | More than 8 names in `views` |
| 400 | `bad_weights` | Weights of the wrong length, or not finite |
| 400 | `weight_over_max` | A weight over 1e30 in magnitude (the server's limit: sums would overflow) |
| 400 | `bad_body` | The body couldn't be read (e.g. malformed chunked encoding) |
| 408 | `body_timeout` | The body didn't arrive within `timeouts.header_read` |
| 413 | `body_too_large` | Body over `limits.max_body_bytes` (a declared `Content-Length` over it: at once) |
| 500 | `internal` | A server error (also logged to stderr with the request id) |

gRPC adds `deadline_exceeded` (`DEADLINE_EXCEEDED`: the call's deadline ran
out before its turn, [Deadlines](#grpc)).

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
| 503 | `store_error` | The views store failed; nothing changed (logged with the request id) |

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
- `include_ids` is a message (`IdList`), so an empty list can be sent: absent =
  every item, an empty list = no item (as JSON's absent vs `[]`).
- Unknown fields are ignored, not rejected.
- Errors are status codes: `INVALID_ARGUMENT` (JSON's 400), `OUT_OF_RANGE`
  (a message over `limits.max_body_bytes`), `CANCELLED` (JSON's 408: the
  message didn't arrive within `timeouts.header_read`),
  `DEADLINE_EXCEEDED` (below), `INTERNAL` (a server error or a malformed
  message). Messages are cut to 256 bytes (JSON too). The metadata carries `x-request-id` and, for the
  server's own errors, `x-error-code` with JSON's `code` (e.g.
  `k_over_max`). An oversized or malformed message is rejected by the gRPC
  library before the server sees it: no `x-error-code`, no
  `x-request-id`.
- Deadlines: a call's `grpc-timeout` (a client's deadline, e.g. Python
  grpcio's `timeout=`) counts from when the server reads the call. Calls the
  server has read wait in turn on their connection's thread: one whose
  deadline ran out while it waited is answered `DEADLINE_EXCEEDED`
  (`deadline_exceeded`) without being computed, as its client already gave
  up. A call that started computing always finishes. JSON has no deadline.

### Other endpoints

| Path | Answer |
|------|--------|
| `GET /health` | `ok` while the process runs (liveness) |
| `GET /ready` | `ok`, or 503 `draining` after SIGTERM (readiness) |
| `GET /metrics` | Prometheus text ([Metrics](#metrics)) |
| `GET /config` | The resolved config (JSON) |
| `GET /v1/views` | Every view's record (`name`, `kind`, `version`, `modified`, `known`, `allowed`) and a failed read's `error` ([Views](#views)) |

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

Order doesn't change the scores; the history is used whole by default (as
Python). With `limits.max_history_ids` set (e.g. 500), at most that many ids:

- `keep_first` (default): the first `max_history_ids` are kept, the rest cut.
  For clients that send newest first, e.g. an event store read with
  `ORDER BY ts DESC LIMIT n`.
- `keep_last`: the last `max_history_ids` are kept. For clients that append,
  oldest first (`interactions_to_histories` keeps the log's order: oldest
  first for a time-ordered log).
- `reject`: a longer history is a 400 / `INVALID_ARGUMENT`.

Cut ids are still excluded from the answer when `exclude_history` is on.

With no cap, a history (and a batch) is bounded by the request body,
`limits.max_body_bytes` (1 MiB, about 100k ids in JSON).

An empty history (a new user) is not an error: the answer has no items
(`"ids": []`; `/v1/score`: all scores 0). Fall back to something else, e.g. popular items.

Each answer counts its history: `given` (ids sent), `truncated` (cut) and
`unknown` (ids the model doesn't have, among the rest: ignored). A high
`unknown` rate usually means a client sends ids from another catalogue or
model version.

## Views

A view is a named list of item ids with a kind (e.g. `in_stock`: only
these items can be recommended; `no_adult`: never these): the server-side
form of Python's [`set_view`](serving.md#availability), one bit per item, S
shared. The server keeps its views in a store of its own (`views.path`, a
folder or S3) and changes them through the writer's view calls, Python's
`set_view`, `update_view`, `delete_view` over HTTP
([Writing views](#writing-views)).

A request names views with `"views": ["in_stock"]`. Without any it gets the
whole model, as `SparseKNN.recommend` does: there is no default view. An
unknown name is a 400 `unknown_view`; so is a view whose file failed to read
at start (the message has the error; `GET /v1/views` lists it with its
`error`). The request's own `include_ids` / `exclude_ids` apply on top (AND): a
request can narrow a view, never widen it. Example: view `in_stock` = items
1-1000, request `"include_ids": [5, 7, 2000]` → candidates 5 and 7 (2000 is not
in stock).

`"views": ["no_adult", "eu"]` names more views: an item must be allowed by
every one of them, so several rules combine per request without a view for
each combination. At most 8 names (more: 400 `too_many_views`), by design:
every view past the second adds a test per candidate, so a combination that
needs more is cheaper written as one view, or sent as the request's
`include_ids`. The answer echoes them, and `view_queries_total{view}` counts
each name a query used.

Ids the model doesn't have are ignored when a view is served, and kept in the
store (a later model may have them): `GET /v1/views` shows how many ids of
each view the model knows (`known`; a list in the wrong id space reads 0)
and how many items it lets through (`allowed`).

Cost (Yambda 500M, one thread): a request without a view pays nothing; a
broad view (90% of the items) about +3% CPU per request; a narrow one (10%)
+10-14% at `k` 100 and +3% at `k` 2000, as more candidates are checked
against it. Two names in `views` (two masks) cost what one view costs;
three or more masks pay a test per mask for each candidate (+15-50% per
request vs the same rules as one view): for a combination served often,
write it as one view. Memory: one bit per model item per view (views ×
items / 8 bytes).

### The views store

`views.path` is the store: a folder (one instance, tests, or a network
disk: NFS, EFS) or an S3 prefix ([Views on S3](#views-on-s3)), shared by
every instance. It is the server's own:

- **Written only through the writer** ([Writing views](#writing-views)):
  one file per view, `NAME.view`, in an internal format (no public spec: it
  may change between versions, read by the server that wrote it). Don't
  write or edit its files by hand or with another tool.
- **Its only state:** an instance holds nothing the store lacks. A new or
  restarted instance reads every view at start, before it serves.
- **Apart from the models:** keep it outside the model folders (e.g.
  `recs/views/` beside `recs/models/<version>/`): a new model reads the same
  views, with no copy.
- **A reader never sees half a file:** a folder write goes to a temporary
  file, synced, then renamed over the old one; on S3 a write is one upload,
  which replaces the object in one step. A bucket mounted as a folder
  (e.g. mountpoint-s3) is not supported for the writer (no atomic rename):
  use `s3://` instead.
- **Names:** 1-64 of `a-z 0-9 _ -`. Other files and sub-folders are
  ignored; a `.view` file with another name is skipped (logged once).
- **At most `views.max_views`** (default 1024). More views in the store at
  start is a start error (to lower it, delete views on the writer first).
- Without `views.path` the server has no views (a request naming one: 400
  `unknown_view`) and can't be the writer.

### Views on S3

`views.path = "s3://BUCKET/PREFIX"` keeps the views store under an S3
prefix, shared by every instance: no shared disk needed. Credentials,
region and endpoint come from the standard `AWS_*` environment variables:
access keys, a web identity token (EKS), the ECS container credentials or
the instance role; `AWS_REGION` = the bucket's region (default
`us-east-1`); `~/.aws` profiles are not read. An S3-compatible server: `AWS_ENDPOINT` (plus `AWS_ALLOW_HTTP=true`
for plain HTTP). TLS uses the system's CA certificates: the release image
has Debian's; on another base image, install `ca-certificates`.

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

### How changes reach the instances

The writer serves a change as soon as its call returns. Every other
instance checks the store every `views.reload_interval` seconds (default
10, 0 = read at start only) and has the change from its next request on;
requests in flight finish with the views they started with. Only the
changed views are rebuilt (one bit per item, milliseconds); the other views
and the model are not touched, so a stock list changed every few minutes
needs no restart and no new model.

- **A check** lists the store once and reads only the changed files (a
  folder: the first bytes of each file, which hold its `version` and
  `modified`; S3: the listing's size and ETag, no read when nothing
  changed).
- **A deleted view** is removed once its file is gone two checks in a row:
  up to two intervals.
- **A file that fails to read** keeps its view as it was: logged once per
  change of the file, counted in `view_reload_errors_total{view}`, shown as
  the view's `error` in `GET /v1/views`, read again at the next check (a
  passing failure heals by itself; a read error is retried once). At
  start there is nothing to keep: the view is listed with its error and not
  served until a check reads it, never a start error (a bad file must not
  crash-loop every pod). A `PUT` on the writer replaces it.
- **On NFS** the client caches a folder's listing and file attributes for
  30-60 s by default, which delays new and replaced files by as much; the
  mount options `lookupcache=none` or a lower `acdirmax` shorten it. Tested
  on a local disk and an S3-compatible store; a network disk works by the
  same rules (atomic rename, a read error retried once) but is not yet
  tested on a real NFS or EFS share. On S3
  a listing made after a write shows it: with `reload_interval` at 1-2 s a
  change is everywhere within seconds.
- **Is my change live everywhere?** A view's state is the pair `version`
  and `modified` that the writer returned. Compare both, for equality, with
  each instance's `GET /v1/views` or its `view_version{view}` /
  `view_modified_microseconds{view}` gauges; `view_last_reload_timestamp_seconds`
  is the last check that changed a view, `view_last_check_timestamp_seconds`
  the last check at all (a store that stops listing stops it).
- **A new model** (a restart on the new folder) rebuilds every view over it
  from the store; ids it now has (kept in the store) count from then on.

Running the writer, the views job and the instances: [Deploying](deployment.md#running-the-views).

## Metrics

`GET /metrics`, Prometheus text format, names prefixed with
`similaripy_server_`. A **call** is one HTTP or gRPC request; a **query** is
one history answered (one `recommend` or `score`): a batch call of 64
histories is 1 call and 64 queries.

| Metric | Meaning |
|--------|---------|
| `info{version, model}` | Always 1: the server's version and the model it serves (which pod serves which model during a rolling update) |
| `threads`, `block_size`, `items`, `recommendable_items`, `max_connections` | Gauges: the setup |
| `open_connections` | Open connections on `server.addr`; at `max_connections` new ones wait in the OS backlog, with no error anywhere |
| `accepted_connections_total` | Connections accepted on `server.addr`: its rate is the churn (a client opening a connection per request pays its setup each time) |
| `queries_total{thread}` | Queries that reached the worker, per thread: one it rejects (weights of another length) included, a call rejected before it (bad JSON, `k` over `max_k`, see `errors_total`) not. A call is 1 query, a batch its queries (`request_seconds_count` counts calls) |
| `errors_total{code}` | Calls with no answer, per [error code](#errors) (a batch counts once; the write address's too): alert on `internal` and `store_error`. Not counted: answers with no code (an unknown route or method on `server.addr`), gRPC messages tonic rejects before the handler (over `max_body_bytes`, not decodable) |
| `truncated_total` | Queries whose history was cut to `max_history_ids` |
| `empty_results_total` | Recommend queries answered with no items (an empty history, ids the model doesn't have, a view that allows nothing): a 200 with `"ids": []`, the failure no error shows |
| `history_ids_total`, `known_ids_total` | History ids used, and those the model has |
| `view_queries_total{view}` | Queries per named view: each name in `views` (one series per view in the folder: a removed view's series disappear, a re-added one restarts at 0) |
| `view_reloads_total` | Store checks that added, rebuilt or removed a view ([How changes reach the instances](#how-changes-reach-the-instances)) |
| `view_reload_errors_total{view}` | Changes to a view's file that failed to read (it kept its previous state, or isn't served if it had none) |
| `view_last_reload_timestamp_seconds` | Unix time of the last check that changed a view, 0 = none since start |
| `view_last_check_timestamp_seconds` | Unix time of the last check that listed the store, changed or not (the start read included), 0 = no `views.path`: with `reload_interval > 0`, alert when `time() -` it passes a few `reload_interval` (the store doesn't list) |
| `view_allowed{view}`, `view_version{view}`, `view_modified_microseconds{view}` | Gauges per served view: the items it lets through, and its state (`version`, `modified` as Unix microseconds: exact, compare it to the writer's) |
| `compute_seconds{endpoint, transport}` | Histogram (10 µs to 1 s): the model's compute, per endpoint (`recommend`, `score`, `recommend_batch`, `score_batch`: a batch's queries' sum) and transport (`http`, `grpc`) |
| `request_seconds{endpoint, transport}` | Histogram (10 µs to 1 s): the handler (JSON: parse + compute + serialize) |

Plus the standard `process_cpu_seconds_total`, `process_start_time_seconds`
and `process_resident_memory_bytes` (Linux and macOS; it includes the pages
of a mapped model read so far: it grows towards the model's size, not a leak).

To see them on a dashboard, the repository has a local stack (server,
Prometheus, Grafana with a ready dashboard, a load generator) that starts
with one command:
[`crates/similaripy-server/observability`](https://github.com/bogliosimone/similaripy/tree/master/crates/similaripy-server/observability).
