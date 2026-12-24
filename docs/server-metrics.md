# 📈 Server metrics

`GET /metrics`, Prometheus text format, names prefixed with
`similaripy_server_`. A **call** is one HTTP or gRPC request; a **query** is
one history answered (one `recommend` or `score`): a batch call of 64
histories is 1 call and 64 queries.

| Metric | Meaning |
|--------|---------|
| `info{version, model}` | Always 1: the server's version and the model it serves (which pod serves which model during a rolling update) |
| `threads`, `block_size`, `ids`, `recommendable`, `max_connections` | Gauges: the setup |
| `open_connections` | Open connections on `server.addr`; at `max_connections` new ones wait in the OS backlog, with no error anywhere |
| `accepted_connections_total` | Connections accepted on `server.addr`: its rate is the churn (a client opening a connection per request pays its setup each time) |
| `queries_total{thread}` | Queries that reached the worker, per thread: one it rejects (weights of another length) included, a call rejected before it (bad JSON, `k` over `max_k`, see `errors_total`) not. A call is 1 query, a batch its queries (`request_seconds_count` counts calls) |
| `errors_total{code}` | Calls with no answer, per [error code](server-api.md#errors) (a batch counts once; the write address's too): alert on `internal` and `store_error`. A panic on any thread counts as `internal` (its client sees the connection drop, not a 500). Not counted: answers with no code (a wrong method on `server.addr`), gRPC messages tonic rejects before the handler (over `max_body_bytes`, not decodable) |
| `truncated_total` | Queries whose history was cut to `max_history_ids` |
| `empty_results_total` | Recommend queries answered with no items (an empty history, ids the model doesn't have, a view that allows nothing): a 200 with `"ids": []`, the failure no error shows |
| `history_ids_total`, `known_ids_total` | History ids used, and those the model has |
| `view_queries_total{view}` | Queries per named view: each name in `views` (one series per view in the folder: a removed view's series disappear, a re-added one restarts at 0) |
| `view_reloads_total` | Store checks that added, rebuilt or removed a view ([How changes reach the instances](server-views.md#how-changes-reach-the-instances)) |
| `view_reload_errors_total{view}` | Changes to a view's file that failed to read (it kept its previous state, or isn't served if it had none) |
| `view_last_reload_timestamp_seconds` | Unix time of the last check that changed a view, 0 = none since start |
| `view_last_check_timestamp_seconds` | Unix time of the last check that listed the store, changed or not (the start read included), 0 = no `views.path`: with `reload_interval > 0`, alert when `time() -` it passes a few `reload_interval` (the store doesn't list) |
| `view_allowed{view}`, `view_version{view}`, `view_modified_microseconds{view}` | Gauges per served view: the items it lets through, and its state (`version`, `modified` as Unix microseconds: exact, compare it to the writer's) |
| `compute_seconds{endpoint, transport}` | Histogram (10 µs to 1 s): the model's compute, per endpoint (`recommend`, `score`, `recommend_batch`, `score_batch`: a batch's queries' sum) and transport (`http`, `grpc`) |
| `request_seconds{endpoint, transport}` | Histogram (10 µs to 1 s): the handler (JSON: parse + compute + serialize), not what the client waits: the time queued before it is in no server metric |

Plus the standard `process_cpu_seconds_total`, `process_start_time_seconds`
and `process_resident_memory_bytes` (Linux and macOS; it includes the pages
of a mapped model read so far: it grows towards the model's size, not a leak).

To see them on a dashboard, the repository has a local stack (server,
Prometheus, Grafana with a ready dashboard, a load generator) that starts
with one command:
[`crates/similaripy-server/observability`](https://github.com/bogliosimone/similaripy/tree/master/crates/similaripy-server/observability).
