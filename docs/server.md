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

This page: a first run and the install. The rest of the server's pages:

- [Configuration](server-config.md): every key, and how to set it.
- [API](server-api.md): the JSON and gRPC endpoints, errors, answers.
- [Views](server-views.md): the views store, the writer, how changes reach
  the instances.
- [Metrics](server-metrics.md): `GET /metrics`.
- [Deploying](deployment.md): running it in production (the writer, the
  views job, Kubernetes, new models).
- [Python client](client.md): the same calls as `SparseKNN`, from Python.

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
  beats a config file ([Configuration](server-config.md)), so change the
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
