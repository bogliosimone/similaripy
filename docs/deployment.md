# 🚀 Deploying the server

Running [`similaripy-server`](server.md) in production: the views, the
network, sizing, shutdown, Kubernetes and new models.

## Running the views

- **Order at start:** the writer first, then the views job once, then let
  the instances take traffic. Name a new view in requests only once every
  instance has it (a request naming a view an instance doesn't have is a
  400): compare `version` and `modified`, or wait one interval.
- **The writer:** one replica, replaced, never rolled (a rolling update runs
  two writers for a moment, and two writers lose each other's `PATCH`es; on
  Kubernetes `strategy: Recreate`); its own address reached only by the
  views job (a network rule), plus `SIMILARIPY_VIEWS_TOKEN`; on a folder,
  write permission for the image's user. It also serves requests: a test
  setup is one instance with a write address.
- **Fast-changing lists:** every change uploads the whole view and every
  instance downloads it, so keep what changes often short: availability as
  an exclude view of the items out of stock (a few thousand ids), not an
  include view of everything in stock (millions). Large lists change rarely,
  by a whole `PUT`.
- **Events:** send them in small groups, one `PATCH` per group, not one call
  per item, and still run a whole `PUT` now and then: an event lost on the
  way is repaired by the next whole replace.
- **The views job** should refuse to send a list that shrank a lot; the
  per-view gauges (`view_allowed{view}`) are the second net.
- **Memory and disk for views:** each instance holds views × items / 8
  bytes (one bit per model item per view); the store holds each view's list
  as given, ids the model doesn't know included, so it grows with the lists
  (a `PATCH` adds to the stored list: one write's body limit doesn't bound a
  view).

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
  container's memory if untrusted clients can reach it.
- **Overload.** No global in-flight cap and no load shedding: past
  capacity, requests queue on their connections, and each is still
  computed, even when its client already gave up (µs to ms each). A gRPC
  call whose deadline ran out while it waited after the server read it is
  answered `DEADLINE_EXCEEDED`, not computed ([gRPC](server-api.md#grpc)):
  less wasted work when clients retry on timeout, not none (the wait in
  the socket, before the server reads a call, doesn't count). Scale on CPU
  before that point (the dashboard's CPU tile: yellow at 60%, red at 80%).
- **Threads.** Each thread answers one request at a time, start to finish
  (a request takes tens of µs to about a ms). A connection stays on one
  thread: send concurrent requests over several connections.
- **gRPC clients:** a gRPC channel is one HTTP/2 connection, so one channel
  = one server thread. Open several channels, or put an L7 (HTTP/2-aware)
  load balancer in front, which spreads requests, not connections.
- **Proxies too.** A sidecar or ingress in front keeps a pool of upstream
  connections (e.g. nginx `keepalive 8`): at most that many threads get
  work. Keep the pool at least `server.threads`;
  `queries_total{thread}` shows the balance. Keep the proxy's upstream
  idle timeout below `timeouts.header_read` (30 s, also the server's
  keep-alive idle close), or raise `header_read` above it: else the proxy
  reuses a connection the server just closed, and a few calls fail with
  502 (nginx's upstream `keepalive_timeout` and the AWS ALB idle timeout
  are both 60 s by default).
- **Logs.** On stderr, one line per event: start-up and shutdown, each view
  change and each view write (with the request id), one line per server
  error (500 / `INTERNAL` and the writer's 503 `store_error`, with the
  request id). Problems carry a prefix, `similaripy-server: warning: ...`
  (served, but look: a view that allows nothing, a writer with no token) or
  `similaripy-server: error: ...` (something failed: a view not served, a
  store that doesn't list, a server error): grep or alert on them. Client
  errors (4xx) are only counted, in `errors_total{code}`. For a log
  pipeline, `log.format = "json"`: one object per line (`ts`, `level`,
  `msg`), a panic included.
- **Access log.** Off by default: metrics, the `x-request-id` header and
  the client's own logs cover a call. `log.access = true` writes one line
  per call (request id, endpoint, transport, `ok` or the error code,
  milliseconds: JSON from the headers to the answer, body read included, so
  a slow upload shows; gRPC the handler, tonic's decode and encode outside).
  Each line is a blocking write on a server thread: every call
  (`log.access_min_ms = 0`) is for debugging, not steady high load (a slow
  log reader stalls the server); `log.access_min_ms = 50` keeps only the
  calls at least that slow (a slow log, cheap at any rate). There is no
  per-request switch: a client never decides the server's log volume.

### Alerts

Alert on metrics, not logs: the `error:` lines and the access log are for
finding out why, once an alert fired. The thresholds are starting points,
the same as the dashboard's health row; set them from your own budget and
traffic.

| Alert | PromQL | Severity |
|---|---|---|
| Instance down | `up{job="similaripy-server"} == 0` for 1m | page |
| Server errors | <code>sum by (instance) (rate(similaripy_server_errors_total{code=~"internal&#124;store_error"}[5m])) > 0</code> | page |
| p99 over budget | `histogram_quantile(0.99, sum by (le, instance) (rate(similaripy_server_request_seconds_bucket[5m]))) > 0.01` for 10m | page |
| CPU saturated | `rate(process_cpu_seconds_total[5m]) / on (instance) similaripy_server_threads > 0.8` for 10m | page |
| Connections near the cap | `similaripy_server_open_connections / on (instance) similaripy_server_max_connections > 0.9` for 5m | ticket |
| Views check stale | `time() - (similaripy_server_view_last_check_timestamp_seconds > 0) > 30` (3 x `views.reload_interval`; only with a views store and `reload_interval > 0`) | ticket |
| A view not read | `increase(similaripy_server_view_reload_errors_total[10m]) > 0` | ticket |
| A view that shrank | `similaripy_server_view_allowed < 0.5 * (similaripy_server_view_allowed offset 1h)` | ticket |
| Calls past their deadline | `sum by (instance) (rate(similaripy_server_errors_total{code="deadline_exceeded"}[5m])) > 0` (gRPC: calls queued past their clients' deadlines; scale) | ticket |
| Empty answers up | `sum(rate(similaripy_server_empty_results_total[10m])) / sum(rate(similaripy_server_queries_total[10m]))` above your usual share | ticket |

- **p99 over budget** with low CPU: each answer got more expensive (a
  larger `k`, longer histories, a new model); with high CPU: scale.
- **CPU saturated** is the overload alert. The p99 above is the time to
  compute an answer: a request that waits for a busy thread isn't timed
  until its turn, so the p99 stays flat while clients wait. For what users
  see, alert on the latency at the client or the load balancer.
- **A view not read** keeps serving its last good version; **a view that
  shrank** is served as written: a job that wrote half a list is a
  business problem no error shows.
- **Calls past their deadline** answer in about a µs: they pull the
  latency histogram's p99 down while the queue grows. Read them with CPU.
- **Empty answers** are 200s with no items: unknown ids (a model older
  than the clients' catalog), a view that allows nothing.

### Sizing

- **Memory.** With `mmap` (the default) the model's files are read through
  the page cache, which counts in a container's memory: set the memory
  limit to at least the model directory's size plus a little per thread.
  A lower limit isn't an out-of-memory kill but pages dropped and re-read
  from disk (latency spikes). With `model.mmap = false` the model is
  ordinary memory: a limit under the model's size kills the process.
  With `mmap`, `process_resident_memory_bytes` grows towards the model's
  size as items are first read: not a leak.
- **Per thread:** at most 4 bytes x recommendable items (the score accumulator;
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
   `timeouts.drain_delay` seconds (not on the writer's `views.write_addr`:
   it closes at once);
2. the listener closes: new connections are refused;
3. open requests get `timeouts.shutdown_grace` seconds to finish (HTTP/1.1
   connections close after their response, HTTP/2 ones get a GOAWAY), view
   writes too;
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
            timeoutSeconds: 5      # under load a probe waits its turn too
            failureThreshold: 6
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
- Probes are answered by the serving threads, in turn with the requests: the
  default 1 s liveness timeout can restart a pod that is only busy, and move
  its load to the others.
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
  replaces the pods one by one, so for a while some requests get the old
  model and some the new one (the answer's `model` and the `info{model}`
  metric say which). To switch every request at once, run the new model as
  a second Deployment and flip the Service's selector to it (blue/green).

**With views: a writer and the readers.** The views store is shared (here
S3, with the pod's role from a service account). The Deployment above
becomes the readers: add the store's env entries and a service account whose
role can list and read the prefix. One more Deployment is the writer: one
replica, `strategy: Recreate` (a rolling update would run two writers), its
write address reachable only by the views job.

```yaml
# the readers: in the Deployment above, under spec.template.spec
#   serviceAccountName: recommender          # may list and read the prefix
#   and in the container's env, the three views entries of the writer below
apiVersion: apps/v1
kind: Deployment
metadata:
  name: recommender-writer
spec:
  replicas: 1
  strategy: {type: Recreate}
  selector:
    matchLabels: {app: recommender-writer}
  template:
    metadata:
      labels: {app: recommender-writer}
    spec:
      serviceAccountName: recommender-writer   # may also write and delete in the prefix
      containers:
        - name: server
          image: ghcr.io/bogliosimone/similaripy-server:1.0.0
          args: ["--model", "/models/itemknn-2026-11-16"]
          env:
            - {name: SIMILARIPY_MODEL__NAME, value: itemknn-2026-11-16}
            - {name: SIMILARIPY_VIEWS__PATH, value: "s3://my-bucket/recs/views"}
            - {name: SIMILARIPY_VIEWS__RELOAD_INTERVAL, value: "2"}
            - {name: AWS_REGION, value: eu-west-1}
            - {name: SIMILARIPY_VIEWS__WRITE_ADDR, value: "0.0.0.0:8081"}
            - name: SIMILARIPY_VIEWS_TOKEN
              valueFrom: {secretKeyRef: {name: recommender-views, key: token}}
          ports:
            - containerPort: 8080   # requests, as every instance
            - containerPort: 8081   # view writes: a Service of its own, for the views job only
          # probes, resources, volumes: as above
```

- The views job calls the writer's Service with [`similaripy.client.Client`](client.md)
  (`set_view`, `update_view`); the request traffic goes to the readers'.
- A check every 2 s is one S3 `LIST` per 1000 views per instance: about
  43,000 a day each ([Views on S3](server-views.md#views-on-s3)).
- The writer is replaced, not rolled: while it restarts (a new model, a new
  image), view writes fail with `ConnectionError`. The readers keep serving
  the views they have; the job retries.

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
