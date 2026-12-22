"""
Everything that differs between similaripy builds, in one place.

Checked by feature, never by version string: v1 builds report
`__version__` 0.7.0 until the 1.0 release. What 0.7.0 (the last Cython
release, PyPI wheel) lacks: `similaripy._s_plus` (phase timer, column order
switch), `similaripy.serving`, `similaripy.preprocessing`; v1 builds before D115
lack `SparseKNN(item_order=)`, builds before W1 `SparseKNN.load(block_size=)`
(they saved it with the model), builds before the rename call it `ItemKNN`, builds before D129
spell `exclude_history` as `exclude_seen`, builds before lane A's A3 take per-user include /
exclude lists in the core batch call (5 arguments, shared lists after: 2), builds before A5 spell
`layout`, `candidate_ids`, `save_model` / `load_model` as `item_order`, `candidate_items`,
`save` / `load`, builds before N2 PR 1 spell the s_plus keywords `l1`, `t1`, `pop1`, `beta1`, ... (0.7.0's), builds
before N2 PR 2 the shared ones `target_rows`, `target_cols`, `filter_cols`, `verbose`, `format_output`
(0.7.0's). 0.7.0 defaults to verbose=True and format_output='coo' (the harness always passes both) and spells the library's block size 0
(v1: 'auto'), so 'auto' is left out of the call.
"""

import importlib.util
import inspect
import os
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import similaripy as sim

try:
    from similaripy import _s_plus
except ImportError:  # 0.7.0
    _s_plus = None

HAS_PHASES = hasattr(_s_plus, "_last_timings")
HAS_SERVING = importlib.util.find_spec("similaripy.serving") is not None
DEFAULT_BLOCK_SIZE = getattr(_s_plus, "DEFAULT_BLOCK_SIZE", None)
if HAS_SERVING:
    from similaripy import serving as _serving

    # The serving class: `SparseKNN`, `ItemKNN` before the rename (pre-1.0 bases).
    SparseKNN = getattr(_serving, "SparseKNN", None) or _serving.ItemKNN
    _params = inspect.signature(SparseKNN).parameters
    # A5 (rule 19): `layout` / `candidate_ids`; `item_order` (D115) / `candidate_items` before; no layout before D115.
    LAYOUT = next((n for n in ("layout", "item_order") if n in _params), None)
    CANDIDATES = "candidate_ids" if "candidate_ids" in _params else "candidate_items"
    # A5: `save_model` / `load_model`, `save` / `load` before.
    SAVE = "save_model" if hasattr(SparseKNN, "save_model") else "save"
    LOAD = "load_model" if hasattr(SparseKNN, "load_model") else "load"
    # W1: the block size is a runtime setting that `load` takes; older builds saved it with the model.
    HAS_LOAD_BLOCK_SIZE = "block_size" in inspect.signature(getattr(SparseKNN, LOAD)).parameters
    # D129: `exclude_history`, `exclude_seen` before the rename.
    EXCLUDE_HISTORY = (
        "exclude_history" if "exclude_history" in inspect.signature(SparseKNN.recommend).parameters else "exclude_seen"
    )
    # A3: the core batch call's include / exclude: one shared list each (2 arguments), per-user lists before (5).
    from similaripy import _core

    NO_BATCH_RULES = (None,) * (5 if "no_include" in inspect.signature(_core.ServeModel.batch).parameters else 2)
else:
    SparseKNN = EXCLUDE_HISTORY = NO_BATCH_RULES = LAYOUT = CANDIDATES = SAVE = LOAD = None
    HAS_LOAD_BLOCK_SIZE = False


def phase_times():
    """{kernel, output} seconds of the last similarity call, or None (no phase timer in this build)."""
    return dict(_s_plus._last_timings) if HAS_PHASES else None


def column_order_kwargs(order):
    """The similarities' `column_order` when set; None = the library default, left out of the call. v1 builds
    before the parameter have a module switch instead, set here."""
    if order is None:
        return {}
    if "column_order" in inspect.signature(sim.cosine).parameters:
        return {"column_order": order}
    if not hasattr(_s_plus, "_COLUMN_ORDER"):
        raise ValueError("--column-order: this build has no column order switch")
    _s_plus._COLUMN_ORDER = order
    return {}


def load_block_size_kwargs(block_size):
    """`SparseKNN.load_model`'s block_size (W1) as `block_size_kwargs`; {} for a build that saved it with the model."""
    return block_size_kwargs(block_size) if HAS_LOAD_BLOCK_SIZE else {}


def item_order_kwargs(order):
    """SparseKNN's layout (`item_order` before A5, D115) when set, else SIMILARIPY_BENCH_ITEM_ORDER (one wheel as
    two A/B sides: the x86 kit sets it per side); None = the library default, left out of the call (a base without it)."""
    order = order or os.environ.get("SIMILARIPY_BENCH_ITEM_ORDER") or None
    if order is None:
        return {}
    if LAYOUT is None:
        raise ValueError("--item-order: this build's SparseKNN has no layout")
    return {LAYOUT: order}


# N2 PR 1: s_plus keywords by term and side; 0.7.0 and older v1 builds take the short ones.
_S_PLUS_OLD = {
    "tversky_weight": "l1",
    "cosine_weight": "l2",
    "popularity_weight": "l3",
    "tversky_alpha": "t1",
    "tversky_beta": "t2",
    "cosine_row_exponent": "c1",
    "cosine_neighbor_exponent": "c2",
    "popularity_row": "pop1",
    "popularity_neighbor": "pop2",
    "popularity_row_exponent": "beta1",
    "popularity_neighbor_exponent": "beta2",
}
_SHARED_OLD = {
    "rows": "target_rows",
    "include_neighbors": "target_cols",
    "exclude_neighbors": "filter_cols",
    "show_progress": "verbose",
    "format": "format_output",
}
_OLD = ({} if "tversky_weight" in inspect.signature(sim.s_plus).parameters else _S_PLUS_OLD) | (
    {} if "show_progress" in inspect.signature(sim.cosine).parameters else _SHARED_OLD
)


def similarity_kwargs(kwargs):
    """Similarity keywords in this build's spelling: the 1.0 names in, the 0.x ones for a build before N2 PR 1 / 2."""
    return {_OLD.get(k, k): v for k, v in kwargs.items()}


def block_size_kwargs(block_size):
    """'auto' = the library's default, left out of the call; None (no blocking) or an int passed as is."""
    return {} if block_size == "auto" else {"block_size": block_size}


def build_info():
    """Where the timed similaripy comes from: version, path, editable source tree or not, and its git state."""
    package = Path(sim.__file__).resolve().parent
    root = package.parent
    editable = (root / "Cargo.toml").exists()  # a source checkout, not site-packages
    return {
        "similaripy_version": sim.__version__,
        "path": str(package),
        "editable": editable,
        "git": git_describe(root) if editable else None,
        "has_phase_timer": HAS_PHASES,
    }


def git_describe(path):
    """`git describe --always --dirty` of the tree at path, or None."""
    try:
        r = subprocess.run(
            ["git", "-C", str(path), "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


# Serving internals the serve workload times (private API: a core change edits only these)


def serving_n_active(rec):
    """Items with similarities in a SparseKNN model."""
    return rec._model.n_active


def serving_batch_inputs(URM):
    """URM's rows as the core batch call takes them: (int64 offsets, int64 item ids, float32 weights),
    canonical (ids = column indices: models built without item_ids). By scipy: the same for every build."""
    H = sp.csr_array(URM, dtype=np.float32, copy=True)
    H.sum_duplicates()
    H.eliminate_zeros()
    return H.indptr.astype(np.int64), H.indices.astype(np.int64), H.data


def serving_batch(rec, inputs, k, num_threads):
    """The core batch call of `recommend_batch` (no per-user list handling): (offsets, ids, scores)."""
    offsets, ids, weights = inputs
    return rec._model.batch(
        offsets,
        ids,
        weights,
        *NO_BATCH_RULES,
        k=k,
        **{EXCLUDE_HISTORY: True},
        sorted=True,
        num_threads=num_threads,
    )
