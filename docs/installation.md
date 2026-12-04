# 📦 Installation

## Installation

SimilariPy can be installed from PyPI with:

```cmd
pip install similaripy
```

Pre-built wheels are available for Python 3.11 to 3.15 on:

- Linux x86_64 and aarch64 (glibc 2.28+, or musl 1.2+ e.g. Alpine)
- macOS 12+ (Apple Silicon) and 10.15+ (Intel)
- Windows x64

No compiler is needed on these platforms. Elsewhere, pip builds the package from source (see below).

Free-threaded Python (3.14t, 3.15t) is supported: the GIL stays disabled. Calls from several Python threads share one thread pool by default and queue on it; `num_threads=n` gives each calling thread its own pool of `n` threads.

### Optional: the server client over gRPC

The [server client](client.md) speaks HTTP / JSON with no extra package. For
gRPC (`Client(url, transport="grpc")`):

```cmd
pip install "similaripy[grpc]"
```

This adds `grpcio` and `protobuf`. `grpcio` has no free-threaded build yet:
on 3.14t / 3.15t, use HTTP / JSON.

## Build from source

Building from source is needed only when no wheel matches your platform (pip then builds the source distribution), or to build for your exact CPU. It needs a Rust toolchain; no C compiler or OpenMP.

Install Rust with [rustup](https://rustup.rs):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

On Windows, run `rustup-init.exe` from [rustup.rs](https://rustup.rs) instead; it also offers to install the Visual C++ build tools that Rust needs for linking.

Then `pip install similaripy` builds the package. The source distribution pins the Rust version it was tested with (`rust-toolchain.toml`), and rustup installs that version on the first build. Without rustup (e.g. a distribution's `cargo` package), Rust 1.88 or newer is needed.

### Optional: native CPU optimizations

Wheels target a generic CPU baseline. To build for your exact CPU:

```bash
export RUSTFLAGS="-C target-cpu=native"
pip install similaripy --no-binary similaripy --no-cache-dir
```

(PowerShell: `$env:RUSTFLAGS="-C target-cpu=native"`)

The speedup depends on the CPU and the workload: benchmark it on yours.

## Requirements

| Package                         | Version        |
| --------------------------------|:--------------:|
| python                          |   >= 3.11      |
| numpy                           |   >= 1.23.5    |
| scipy                           |   >= 1.15.0    |
