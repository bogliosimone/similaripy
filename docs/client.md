# 📡 Calling the server from Python

`similaripy.client.Client` makes the calls of [`SparseKNN`](serving.md) on a
[`similaripy-server`](server.md): the same names, arguments, defaults, results
and exception types. The same request to a `SparseKNN` and to a server holding
the same model and views gives the same ids and scores.

!!! warning "Experimental"
    Like the server, the client may change in a minor version, with a
    migration note.

## Install

HTTP / JSON needs nothing more than `pip install similaripy` (the client uses
the standard library). For gRPC:

```bash
pip install "similaripy[grpc]"
```

`grpcio` has no free-threaded build yet (3.14t, 3.15t): there
`transport="grpc"` raises an `ImportError`, and HTTP / JSON works as usual.

## Quick start

<!-- no-test: needs a running server -->
```python
from similaripy.client import Client

with Client("http://127.0.0.1:8080") as client:
    ids, scores = client.recommend([10, 20], k=3)
```

A `Client` is safe to share across threads: calls take a kept-alive
connection from a pool (`max_connections`, default 10), so one client per
server address is enough. Open it once, at start.

## Two addresses

| Address | Calls | Token |
|---|---|---|
| The request address (every instance, or the load balancer) | `recommend`, `score`, `recommend_batch`, `score_batch`, `list_views`, `health`, `ready` | none |
| The writer's write address (`views.write_addr`, one instance) | `set_view`, `update_view`, `delete_view`, `get_view`, `list_views` | `token=`, when the writer has `SIMILARIPY_VIEWS_TOKEN` |

One client per address. A call on the wrong one raises `ServerError` with
code `not_found` (its message names the other address). See [Writing
views](server-views.md#writing-views) for the writer.

## Views: a job and events

The job sends the whole lists now and then; the writer saves each view to
the store and serves it at once, the other instances within
`views.reload_interval`. The ids are fake:

<!-- no-test: needs a running server -->
```python
import os
from similaripy.client import Client

with Client("http://recs-writer.internal:8081", token=os.environ["RECS_TOKEN"]) as writer:
    writer.set_view("market-it", read_market_ids("it"), kind="include")    # yours: large, changes rarely
    rec = writer.set_view("out-of-stock", read_out_of_stock_ids(), kind="exclude")   # short, changes often
```

Between two runs of the job, send availability events in small groups, one
call per group (an event lost on the way is repaired by the next whole
`set_view`):

<!-- no-test: needs a running server -->
```python
def on_stock_events(events):                    # yours: a small group of events
    gone = [e.item_id for e in events if not e.available]
    back = [e.item_id for e in events if e.available]
    writer.update_view("out-of-stock", add=gone, remove=back)
```

Every view call returns the view's record. Its `version` and `modified`
together name this state of the view, so the job can check that an instance
has it instead of waiting one interval (behind a load balancer, read the same
pair from each instance's `/metrics`):

<!-- no-test: needs a running server -->
```python
with Client("http://recs-3.internal:8080") as one_instance:
    theirs = {v["name"]: v for v in one_instance.list_views()}["out-of-stock"]
    has_it = (theirs["version"], theirs["modified"]) == (rec["version"], rec["modified"])
```

`list_views` on a client adds `error` to each record: why the view's file
failed to read on that instance (it keeps serving the view as it was), or
`None`. Operating the views store: [How changes reach the
instances](server-views.md#how-changes-reach-the-instances).

## Requests

<!-- no-test: needs a running server -->
```python
import uuid

with Client("http://recs.internal:8080") as remote:
    # recall stage: another stage re-ranks, skip the sort
    ids, scores = remote.recommend(history, k=200, views=["market-it", "out-of-stock"], sorted=False)

    # to join later events to this answer, make the id on your side
    rid = str(uuid.uuid4())
    ids, scores, info = remote.recommend(history, k=20, views=["market-it"], request_id=rid, return_info=True)
    # info: request_id, model, k, sorted, views, and history: given / unknown / truncated
```

**Batch:** `recommend_batch` and `score_batch` take the same arguments as in
process (no `num_threads`): the histories are per query, the options shared,
and one call sees one state of the views for every history. One call is one
request, never split: a batch over the server's `limits.max_batch` (default
64) or a body over `limits.max_body_bytes` raises `ServerError`
(`batch_over_max`, `body_too_large`). Split it into several calls, which
also spreads it over the instances; offline jobs over all users run in
process.

**gRPC:** `transport="grpc"` sends `recommend`, `score` and their batches
over gRPC, on the same port (the other calls stay HTTP / JSON). The url
takes no path prefix, and a client must be created after a fork (gRPC's
channels don't survive one).

<!-- no-test: needs a running server and similaripy[grpc] -->
```python
with Client("http://recs.internal:8080", transport="grpc") as remote:
    ids, scores = remote.recommend(history, k=2000, views=["market-it"], sorted=False)
```

## Failures

The client raises what `SparseKNN` raises for the same failure, checked before
anything is sent when it can be ([the table](serving.md#errors)). It adds:

- `ConnectionError` and `TimeoutError` (after `timeout`, default 10 s) when
  there is no answer;
- `ServerError` for any other refusal: a limit (`k_over_max`,
  `batch_over_max`, ...), a refused write (`unauthorized`, `write_busy`,
  `not_found`), anything else the server answers. Branch on `code` (the
  [server's codes](server-api.md#errors)), log `request_id`. A bad value that
  only the server can see, e.g. `unknown_view`, is a `ServerError` that is
  also a `ValueError`.

`max_retries` (default 0) tries a call again on no answer or a 503, after
about 0.1 s, 0.2 s, 0.4 s, ... with jitter. View writes are never sent
twice: retry them yourself.

## Same as in process, with two exceptions

- **Views reach the other instances later.** In process a change is in
  effect at once; on the server, on the writer when the call returns and on
  the other instances within `views.reload_interval` (a deleted view: two
  intervals).
- **Ids the model doesn't know.** In process a view is its mask over the
  model's items, so a `set_view` / `update_view` that changes only ids the
  model doesn't know is no change and keeps `version`. The server's store
  keeps the ids as given (a later model may know them), so there it is a
  change: `version` + 1.

API reference: [`similaripy.client`](api/client.md).
