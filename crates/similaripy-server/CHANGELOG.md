# similaripy-server changelog

Experimental: within 1.x the `/v1` contract (JSON fields, the gRPC proto,
config keys) only grows, but while the label is on a change that is not
additive can come in a minor version, with a migration note here. Server N.x
reads models saved by similaripy N.x. User docs:
[Running the server](https://bogliosimone.github.io/similaripy/server/).

## 1.0.0 (unreleased)

First release, beside similaripy 1.0.0. Reads models saved by similaripy 1.x
(saved format 1).

- `POST /v1/recommend` (JSON) and gRPC `similaripy.v1.Recommender/Recommend`
  on one port: same answers as Python's `SparseKNN.recommend` (two lists,
  `ids` and `float32` `scores`, as Python's two arrays), plus the request's
  context (model name, request id, k, sorted, views, history counts `given`,
  `truncated`, `unknown`). The request's defaults are Python's (`k` 10,
  `sorted` true, `exclude_history` true), never a deployment's.
- `POST /v1/score` (JSON) and gRPC `Score`: the scores of given `ids` for
  one history (a ranker's feature), the same bits as Python's
  `SparseKNN.score`; at most `limits.max_score_ids` ids (default 10000).
- `POST /v1/recommend_batch`, `/v1/score_batch` and gRPC `RecommendBatch` /
  `ScoreBatch`: several histories (`queries`) with shared options,
  `results[u]` = the single call's answer for `queries[u]` (same bits); at
  most `limits.max_batch` queries (default 64, `batch_over_max`); an error
  names its query (`queries[u]: ...`). A batch runs on one server thread.
- The view writes on the writer's own address, `views.write_addr` (HTTP/1.1,
  JSON): `PUT`, `PATCH`, `DELETE`, `GET /v1/views/{name}` (Python's
  `set_view`, `update_view`, `delete_view`, `get_view`) and `GET /v1/views`,
  through the views store, served on the writer at once; one write at a time
  (`write_busy`), `limits.max_view_body_bytes` (64 MiB),
  `timeouts.view_write` (60 s); `SIMILARIPY_VIEWS_TOKEN` (a bearer token,
  `unauthorized`; one trailing newline dropped, a byte a header can't carry
  a start error). A writer's start checks the store takes a write and clears
  a folder's staging files; folder writes are synced. Codes `bad_view_name`,
  `bad_view_kind`, `bad_view_update`, `views_over_max`, `store_error`,
  `not_found` (also the request address's `/v1/views/{name}`, naming the
  write address).
- An OpenAPI 3.1 spec of the JSON endpoints (`openapi.json`, in the release
  archive beside `recommender.proto`) and `server.example.toml` (every config
  key with its default, commented).
- `x-request-id` in and out (generated if not sent); `Server-Timing` with the
  compute time (JSON).
- Config: a TOML file, `SIMILARIPY_<SECTION>__<KEY>` env vars and
  `--section.key` flags; `--print-config`, `GET /config`; an unknown key is a
  start-up error.
- Limits: `max_k`, `max_history_ids` (default 0: no cap, as Python) with
  `history_policy` keep_first (default), keep_last or reject,
  `max_body_bytes` (default 1 MiB, JSON and gRPC), `max_connections`
  (default 1024; more wait in the OS backlog); at most 64 HTTP/2 streams per
  connection and 16 KB of headers; a request body not received within
  `timeouts.header_read` is a 408 (JSON) or `CANCELLED` (gRPC), `body_timeout`;
  weights over 1e30 in magnitude are `weight_over_max`; error messages cut to 256
  bytes.
- Errors as JSON `{"error": {"code", "message", "request_id"}}` (413 and 408
  included), `code` a fixed string (`bad_json`, `k_over_max`,
  `score_ids_over_max`, `batch_over_max`, `history_ids_over_max`, `unknown_view`, `too_many_views`, `bad_weights`, `weight_over_max`,
  `bad_body`, `body_timeout`, `body_too_large`, `internal`); gRPC status codes with the
  same `code` in the `x-error-code` metadata; every one counted in
  `errors_total{code}`.
- gRPC deadlines: a call whose `grpc-timeout` ran out while it waited for
  its turn is answered `DEADLINE_EXCEEDED` (`deadline_exceeded`), not
  computed. Up to 64 calls per connection may be cancelled before the server
  reads them (hyper's 20 closed the connection under overload).
- Logs on stderr, one line per event (start-up, shutdown, view changes,
  view writes, server errors with the request id); problems prefixed
  `warning:` or `error:`. `log.format = json`: one object per line (`ts`,
  `level`, `msg`). `log.access`: one line per call (request id, endpoint,
  transport, outcome, milliseconds), off by default; `log.access_min_ms` keeps
  the slow ones only.
- Named views from the views store, `views.path`: a folder of `NAME.view`
  files or an S3 prefix (`s3://BUCKET/PREFIX`, credentials from the `AWS_*`
  environment: keys, web identity, ECS, instance role; each check one `LIST`
  per 1000 views, a `GET` only for a changed file), the server's own (one file per view: its kind, `version`,
  `modified` and ids; an internal format, written through the view API; at
  most `views.max_views`, default 1024: more at start is a start error, a
  file past it later is listed with an error and never replaces a served
  view). Named per request (up to 8 in `views`, all ANDed),
  ANDed with the request's `include_ids` / `exclude_ids`; a request without `views`
  uses the whole model (no default view). `GET /v1/views`: each view's
  record (`kind`, `version`, `modified`, `known`, `allowed`) and its last
  read `error` on this instance.
- Views follow the store without a restart: it is checked every
  `views.reload_interval` seconds (default 10, 0 = off) on a thread of its
  own: a new name is added, a changed file rebuilds its view (unchanged
  views are shared, not copied), a view whose file is gone two checks in a
  row is removed. A file that fails to read keeps its view (at start:
  listed with its error, not served, never a start error); a read error is
  retried once. Metrics `view_reloads_total`,
  `view_reload_errors_total{view}`, `view_last_reload_timestamp_seconds`,
  and per served view `view_allowed`, `view_version`,
  `view_modified_microseconds`. Tested on a local disk and an S3-compatible
  store, not yet on a real NFS / EFS share (by default the NFS client's
  cache delays a change up to ~60 s more).
- `model.path` is resolved once at start: a symlink flipped during the load
  can't mix two model versions.
- `GET /metrics` (Prometheus: `similaripy_server_info{version, model}`,
  request / compute histograms per endpoint and format (10 µs to 1 s),
  `queries_total{thread}`, `errors_total{code}`, `empty_results_total` (recommend
  queries answered with no items), `open_connections`, `accepted_connections_total` and
  `max_connections`, the model's `ids` (its catalog) and `recommendable`
  (the ids an answer can hold), the views'
  gauges and counters (`view_last_check_timestamp_seconds`: the store still
  lists), other counters,
  `process_start_time_seconds`,
  `process_resident_memory_bytes`), `GET /health` (liveness), `GET /ready`
  (readiness: 503 while draining).
- Graceful shutdown on SIGTERM / SIGINT: `timeouts.drain_delay`, then
  `timeouts.shutdown_grace`; `timeouts.header_read` against slow clients.
- Release binaries for Linux x86_64 / arm64 (glibc ≥ 2.28) and macOS arm64;
  multi-arch image `ghcr.io/bogliosimone/similaripy-server` (`:1.0.0`,
  `:1.0`).
- No TLS, and no auth on the request address: private networks only.
