# ⚙️ Server configuration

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
| `model.mmap` | `true` | Map the model's files instead of reading them into memory (one copy shared by every process on the machine). The files must not change while the server runs: save a new version to a new directory (`save_model` never replaces one). |
| `model.name` | the directory's name | Returned in every answer: tells model versions apart (e.g. `itemknn-2026-11-16`). |
| `server.addr` | `127.0.0.1:8080` | `host:port` to listen on. |
| `server.threads` | P-cores (macOS), available CPUs (Linux, container CPU limit included) | Server threads, one request at a time each. |
| `server.block_size` | `auto` | `auto`, `off` or entries per block, as in [Serving](serving.md#parameters). |
| `limits.max_k` | `2000` | A larger `k` is rejected. |
| `limits.max_history_ids` | `0` | History ids a request uses; 0 = no cap (as Python). |
| `limits.history_policy` | `keep_first` | A longer history: `keep_first` or `keep_last` (the `max_history_ids` kept) or `reject` ([History](server-api.md#history)). |
| `limits.max_body_bytes` | `1048576` (1 MiB) | A larger request body is rejected (JSON 413, gRPC `OUT_OF_RANGE`). Raise it for a large `include_ids` (about 100k ids per MiB in JSON). |
| `limits.max_score_ids` | `10000` | A score request with more `ids` is rejected, never cut ([`POST /v1/score`](server-api.md#post-v1score-json)). |
| `limits.max_batch` | `64` | A batch request with more queries is rejected (400 `batch_over_max`); a batch's body is still under `limits.max_body_bytes`. |
| `limits.max_connections` | `1024` | Open connections (1 to 1000000). At the cap, new ones wait in the OS backlog until one closes (the open ones keep their file descriptors). An idle gRPC channel keeps its slot, and so does a client that stops reading its answers (no write timeout): size it for your clients' channels plus probes. |
| `limits.max_view_body_bytes` | `67108864` (64 MiB) | A larger view write body is rejected (413), on `views.write_addr` (about 8M ids as JSON). |
| `timeouts.header_read` | `30` | Seconds a connection has to send a request's headers, and a request its body (JSON: 408; gRPC: `CANCELLED`, `x-error-code` `body_timeout`). Also the idle time after which an HTTP/1.1 keep-alive connection is closed. |
| `timeouts.drain_delay` | `0` | After SIGTERM: seconds still accepting connections with `/ready` answering 503 ([Shutdown](deployment.md#shutdown)). |
| `timeouts.shutdown_grace` | `10` | Then seconds for open requests to finish. |
| `timeouts.view_write` | `60` | Seconds a view write's body has to arrive (408), on `views.write_addr`. |
| `views.path` | `""` (no views) | The views store: a folder of `NAME.view` files, or `s3://BUCKET/PREFIX` ([Views on S3](server-views.md#views-on-s3)); the server's own ([Views](server-views.md)); must list at start. |
| `views.reload_interval` | `10` | Seconds between checks of the store (`0` or at least `0.1`): new and changed views are served from the next request on, views gone two checks in a row are removed; `0` = read at start only ([How changes reach the instances](server-views.md#how-changes-reach-the-instances)). |
| `views.max_views` | `1024` | Views served at most (each holds one bit per item). More views in the store at start is a start error: delete views on the writer before lowering it. |
| `views.write_addr` | `""` (not a writer) | The writer's own address: the view writes (JSON; the `SIMILARIPY_VIEWS_TOKEN` bearer token when set). One writer per store; every instance reads it. |
| `log.format` | `text` | `text` (`similaripy-server: message`, problems prefixed `warning:` or `error:`) or `json` (one object per line: `ts`, `level`, `msg`), for a log pipeline ([Deploying: Logs](deployment.md#in-production)). |
| `log.access` | `false` | One line per call on `server.addr`: request id, endpoint, transport (`http` or `grpc`), outcome (`ok` or the [error code](server-api.md#errors)), milliseconds. |
| `log.access_min_ms` | `0` | With `log.access`: only calls at least this slow (`0` = every call; e.g. `50` = a slow log). |

Relative file paths are relative to the server's working directory.

Short flags: `--model DIR` (= `--model.path`) and `--addr`.
