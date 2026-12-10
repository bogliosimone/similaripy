# 🏷️ Views on the server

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

## The views store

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

## Views on S3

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

## Writing views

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

## How changes reach the instances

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
