# 🔌 Server API

The JSON endpoints are also an OpenAPI 3.1 spec,
[`openapi.json`](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-server/openapi.json)
(also in the release archive): import it into a client generator or Postman,
or open it in [Swagger Editor](https://editor.swagger.io) to browse it.

The view writes are on their own address, `views.write_addr`:
[Writing views](server-views.md#writing-views).

## `POST /v1/recommend` (JSON)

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
| `views` | none (the whole model) | Named views, ANDed ([Views](server-views.md)); at most 8. |

The answer: `ids` and `scores`, Python's two arrays (best first when sorted),
then the request's context: which `model` answered, the `request_id`, the `k`
and `sorted` used (defaults applied), the `views` as sent, and `history`
counts ([History](#history)).

Headers:

- `x-request-id`: sent by the client (kept if 1-128 printable ASCII characters without
  spaces, e.g. set by an ingress; else replaced) or generated, echoed in the header and the body:
  the key to join a client's log with the server's.
- `Server-Timing: compute;dur=0.031`: the model's compute time in ms.

## `POST /v1/score` (JSON)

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

## `POST /v1/recommend_batch` and `/v1/score_batch` (JSON)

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

## Errors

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
| 404 | `not_found` | No such path on this address. A gRPC call to an unknown method gets `UNIMPLEMENTED` instead |
| 408 | `body_timeout` | The body didn't arrive within `timeouts.header_read` |
| 413 | `body_too_large` | Body over `limits.max_body_bytes` (a declared `Content-Length` over it: at once) |
| 500 | `internal` | A server error (also logged to stderr with the request id) |

gRPC adds `deadline_exceeded` (`DEADLINE_EXCEEDED`: the call's deadline ran
out before its turn, [Deadlines](#grpc)).

The write address (`views.write_addr`, [Writing views](server-views.md#writing-views)) adds:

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

## gRPC

`similaripy.v1.Recommender/Recommend`, `/Score`, `/RecommendBatch` and
`/ScoreBatch` on the same port (HTTP/2
without TLS), defined in
[`recommender.proto`](https://github.com/bogliosimone/similaripy/blob/master/crates/similaripy-server/proto/similaripy/v1/recommender.proto)
(also in the release archive). Same fields, defaults, limits and answers as
JSON; ids and scores come back as two packed arrays, the fast path for large
`k`: at `k` 2000 a gRPC request costs the server 26-32% less CPU than the
same request over JSON (JSON writes every id and score as text, gRPC
as packed binary); at `k` 100 the two cost about the same (indicative). For `k` in the thousands,
e.g. candidate generation, use gRPC. With [grpcurl](https://github.com/fullstorydev/grpcurl) (the server has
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

## Other endpoints

| Path | Answer |
|------|--------|
| `GET /health` | `ok` while the process runs (liveness) |
| `GET /ready` | `ok`, or 503 `draining` after SIGTERM (readiness) |
| `GET /metrics` | Prometheus text ([Metrics](server-metrics.md)) |
| `GET /config` | The resolved config (JSON) |
| `GET /v1/views` | Every view's record (`name`, `kind`, `version`, `modified`, `known`, `allowed`) and a failed read's `error` ([Views](server-views.md)) |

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
the final sort. At `k` 1000-2000 the sort is 25-50% of a Python `recommend`
call (histories of 10-50 ids), and a server thread answers 11-15% more requests
per second over JSON, 17-31% over gRPC (JSON writing dilutes the saving
more); at `k` 100, 1-3%. For a large candidate set, send both: gRPC and
`"sorted": false` (Yambda 500M, one thread, indicative). The order is fixed for a given model and server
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
Python). With `limits.max_history_ids` set (e.g. 500), at most that many ids,
those with weight 0 included:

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
