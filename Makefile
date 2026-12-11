.PHONY: install-dev
install-dev:
	uv sync --all-groups --all-extras

.PHONY: test-dev
test-dev:
	uv run pytest

# CI's lint, rust and docs jobs call these targets; check = them + the tests (Miri and wheels stay in CI)
.PHONY: check lint rust docs-build
check: lint rust test-dev docs-build

lint:
	uv run --only-group lint ruff check
	uv run --only-group lint ruff format --check
	uv check --no-install-project --group lint --preview-features check-command

rust:
	cargo fmt --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo test --workspace

# The core crate's public API (crates.io), hidden items included: `rust-api-update`
# rewrites crates/similaripy-core/public-api.txt, `rust-api` fails if it changed
# (CI). The nightly and the tool are pinned together (the tool reads that nightly's
# rustdoc JSON); `rust-api-setup` installs both (once), and the MSRV toolchain.
API_TOOLCHAIN = nightly-2026-10-12
PUBLIC_API_VERSION = 0.53.0
MSRV = $(shell sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml)
API_FILE = crates/similaripy-core/public-api.txt
.PHONY: rust-api rust-api-update rust-api-setup rust-msrv
rust-api-setup:
	rustup toolchain install $(API_TOOLCHAIN) $(MSRV) --profile minimal
	cargo install --locked cargo-public-api --version $(PUBLIC_API_VERSION)
rust-api-update:
	RUSTDOCFLAGS="-Z unstable-options --document-hidden-items" cargo +$(API_TOOLCHAIN) public-api \
		-p similaripy-core --simplified --color never > $(API_FILE).tmp
	mv $(API_FILE).tmp $(API_FILE)
rust-api: rust-api-update
	git diff --exit-code $(API_FILE)
# The workspace's rust-version: the core still builds on it
rust-msrv:
	cargo +$(MSRV) check -p similaripy-core --all-targets

docs-build:
	rm -rf .cache  # as make docs: zensical caches API pages by their .md, not the docstrings
	uv run --only-group docs zensical build --strict

# Undefined-behaviour check of the Rust core unsafe code. One-time setup:
#   rustup toolchain install nightly --component miri rust-src && cargo +nightly miri setup
#   cargo install --locked cargo-nextest
# nextest runs each test in its own Miri process, in parallel (no shared state between tests).
# Tree Borrows: rayon's crossbeam-epoch fails the default Stacked Borrows model
# (int-to-ptr casts, not our code). ignore-leaks: rayon's global pool outlives main.
# CI pins the nightly: make test-miri MIRI_TOOLCHAIN=nightly-YYYY-MM-DD
MIRI_TOOLCHAIN ?= nightly
.PHONY: test-miri
test-miri:
	MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-tree-borrows -Zmiri-ignore-leaks" cargo +$(MIRI_TOOLCHAIN) miri nextest run -p similaripy-core

.PHONY: benchmark-similarity-small
benchmark-similarity-small:
	uv run --group bench python benchmarks/run.py similarity --dataset movielens --version 32m

.PHONY: benchmark-similarity-medium
benchmark-similarity-medium:
	uv run --group bench python benchmarks/run.py similarity --dataset yambda --version 50m

# The crosslib adapters' tests under the pinned libraries of this platform (CI doesn't install them): run at every pin bump
CROSSLIB_LOCK := benchmarks/crosslib-lock-$(shell uname -s | tr A-Z a-z)-$(shell uname -m).txt
.PHONY: bench-crosslib-test
bench-crosslib-test:
	uv run --group bench --group test --with-requirements $(CROSSLIB_LOCK) pytest tests/test_benchmarks.py -k crosslib

.PHONY: clean
clean:
	rm -rf dist/
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} + 2>/dev/null || true
	rm -f similaripy/_core*.so similaripy/_core*.pyd

.PHONY: docs
docs:
	rm -rf .cache  # zensical caches API pages by their .md, not the docstrings
	uv run --only-group docs zensical serve
