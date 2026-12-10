# Local observability: server + Prometheus + Grafana

A local stack to watch `similaripy-server` under steady traffic. For trying
the server and its metrics, not for timing: everything runs in the container
VM, next to the load generator (use the bench runner for numbers).

```bash
cd crates/similaripy-server/observability
podman compose up -d --build      # or: docker compose up -d --build
```

Then open <http://localhost:3000> (Grafana, no login): the
`similaripy-server` dashboard is the home page. Stop with
`podman compose down`. After changing `compose.yaml` or rebuilding, run
`down` before `up`: podman can't recreate the server while the loadgen
containers share its network.

| Service | What it does | Local URL |
|---|---|---|
| `server` | built from this checkout (`Dockerfile`, first build a few minutes), 4 threads; the views writer (`views.write_addr`) | <http://localhost:18080>, view writes <http://localhost:18081> |
| `replica` | a second instance, 1 thread, no traffic: a reader of the same views store (read-only mount) | (inside the network) |
| `views-job` | runs once at start: `PUT`s the views `in_stock` and `blocked` through the writer, then exits | `podman compose logs views-job` |
| `loadgen-json`, `loadgen-grpc` | `loadgen --rate 200` each, steps of 300 s, restarted forever | `podman compose logs loadgen-json` |
| `prometheus` | scrapes `server:8080/metrics` and `replica:8080/metrics` every 5 s | <http://localhost:9090> |
| `grafana` | Prometheus data source + the dashboard, provisioned from files | <http://localhost:3000> |

## How the pieces connect

- **Compose** (`compose.yaml`) starts the containers on one private network,
  where each reaches the others by service name (`server:8080`,
  `prometheus:9090`). `ports:` publishes a few of them on your machine,
  127.0.0.1 only.
- **Prometheus** (`prometheus.yml`) polls `/metrics` every 5 s and keeps the
  numbers. Counters only go up; panels show `rate(...)`, the per-second slope.
- **Grafana provisioning** replaces clicking through the UI: at start-up
  Grafana reads `grafana/provisioning/` (the data source: "Prometheus at
  `http://prometheus:9090`"; the dashboards: "load every JSON in
  `/var/lib/grafana/dashboards`"). Edit a panel in the UI, then export it
  (Export -> Export as JSON) over `grafana/dashboards/similaripy-server.json`
  to keep the change.
- **loadgen** takes an IP, not a host name, so its containers share the
  server's network namespace and call `127.0.0.1:8080`.
- **The views store** is a volume, `views`: `server` writes it (the views
  job's `PUT`s, or yours), `replica` reads it read-only and picks up each
  change within `views.reload_interval` (2 s here). It outlives `down`;
  `podman compose down -v` empties it.

## The demo data

The default model is the committed `tests/data/sparseknn-format1` (ids 10..70)
with `demo/server.toml` (max_k 50, max_history_ids 8, the views store at
`/views`) and `demo/requests.jsonl`, whose 21 lines are mostly valid but include one
`k: 100` (a 400), one 10-id history (truncated), unknown ids 99 and 1000, and
requests naming the views `in_stock` and `blocked`, so every panel has data
(the view requests are 400 `unknown_view` for the first seconds, until the
views job has run).

Change a view from your machine and watch both instances follow (the
dashboard's view panels), with Python's client or curl:

```python
from similaripy.client import Client

with Client("http://127.0.0.1:18081") as writer:     # the writer's address
    writer.update_view("in_stock", remove=[50])
```

A real model, ML-32M (from `benchmarks/server_prep.py`, not in the repo;
the model and request files must match the server's version; both
instances map it):

```bash
podman compose --env-file ml-32m.env up -d
```

Knobs (env vars or an env file): `MODEL_DIR`, `REQUESTS`, `SERVER_CONFIG`,
`THREADS` (default 4), `RATE` (per proto, default 200).

## The dashboard

The **Job** and **Instance** dropdowns at the top filter every panel (default
All: the instances of the jobs that export `similaripy_server_info`). Panels
with an instance in the legend show one line per instance; the others
(requests, errors, latency by endpoint, CPU per query, history) sum the
instances selected: pick one, or read "p99 handler latency per instance", to
see whether a single instance is the slow one.

The **health row** at the top answers "is it up, is it failing, do I need to
scale" in seven tiles, each the worst instance, green / yellow / red. The
thresholds are defaults: edit them for your deployment (the latency budget,
`reload_interval`). The same checks as alert rules (PromQL):
[Alerts](https://bogliosimone.github.io/similaripy/deployment/#alerts).

| Tile | Green | Yellow | Red | Means |
|---|---|---|---|---|
| Instances down | 0 | | >= 1 | `up == 0` for the job: the other tiles only see live instances |
| Error ratio (all codes) | < 1% | < 5% | >= 5% | calls with no answer over all calls, client errors included (a client's bad `k` after its deploy) |
| Server errors/s | 0 | | > 0 | `internal` / `store_error`: broken, not overloaded |
| p99 latency (slowest instance) | < 5 ms | < 10 ms | >= 10 ms | over budget with low CPU = each answer got more expensive (k, history, model) |
| CPU use (busiest instance) | < 60% | < 80% | >= 80% | the scale signal: add threads (up to the cores), then instances |
| Connections / cap | < 70% | < 90% | >= 90% | at the cap, new connections wait silently |
| Views: last check | < 30 s | | >= 30 s | the store stopped listing (set it to ~3x `reload_interval`) |

CPU is the signal to scale on, not latency: under overload a request waits
before the handler starts, so the handler's p99 stays flat while clients see
it grow (only a client or load balancer metric shows that wait; for gRPC,
`errors_total{code="deadline_exceeded"}` counts calls that waited past
their clients' deadlines). 60% leaves
room for one instance of three failing. More threads share one mapped model;
each new instance maps it again (memory per instance).

Below the tiles, top to bottom: the instances, traffic and errors, latency,
cost and saturation, balance, views.

| Panel | Query (simplified) |
|---|---|
| Instances | per instance: `similaripy_server_info` (version, model: a rolling update shows both), uptime (`time() - process_start_time_seconds`: a restart or deploy resets it), threads, block size, items, recommendable items, `max_connections` |
| Requests/s per endpoint and transport | `rate(request_seconds_count)` by endpoint, transport |
| Errors/s by code | `errors_total` by code; server errors (`internal`, `store_error`) on their own red line |
| Request / compute latency | `histogram_quantile(0.5 / 0.99, ...)` by endpoint, transport; red line = 10 ms budget |
| p99 handler latency per instance | `histogram_quantile(0.99, ...)` by instance: the slow instance |
| CPU per query | `rate(process_cpu_seconds_total) / rate(queries_total)`: did a deploy make each answer costlier |
| CPU use | `rate(process_cpu_seconds_total) / threads` per instance: 100% = every serving thread busy |
| Resident memory | `process_resident_memory_bytes` per instance (with mmap: the model pages read so far, growing towards the model's size, not a leak) |
| Connections: open, new/s | `open_connections` per instance and `rate(accepted_connections_total)`: new/s near the request rate = a connection per request (the cap is in the Instances table, the share in the health row) |
| Queries/s per thread | `queries_total` by instance and thread (round-robin balance) |
| Queries/s per view | `view_queries_total` by instance and view |
| History: unknown ids, truncated, empty answers | `1 - rate(known_ids_total) / rate(history_ids_total)`; `truncated_total` and `empty_results_total` over `queries_total` |
| Views: items allowed, version | `view_allowed`, `view_version` by instance and view: equal everywhere = a change is live on every instance |
| Views: since last check | `time() - view_last_check_timestamp_seconds` per instance (no line without `views.path`): climbing past a few `reload_interval` = the store doesn't list |
| Views: reload errors | `increase(view_reload_errors_total)` by instance and view (the reason is an `error:` log line) |

Quantiles are interpolated inside the server's buckets (10 us .. 1 s), so
they are approximate between bucket bounds.
