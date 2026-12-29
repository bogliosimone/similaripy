"""The public import paths: the similarities at the top level (the 0.x API) and
in `similaripy.similarity`, the same objects; every other module in its own path only."""

import inspect
import math
import subprocess
import sys

import pytest

import similaripy as sim
from similaripy import client, normalization, preprocessing, serving, similarity, tuning


def test_top_level_similarities_are_the_module_ones():
    for name in similarity.__all__:
        assert getattr(sim, name) is getattr(similarity, name), name
    assert set(sim.__all__) == {"__version__", "normalization", "preprocessing", "serving", "similarity"} | set(
        similarity.__all__
    )


def test_normalization_has_one_path():
    assert normalization.__all__ == ["binarize", "bm25", "bm25plus", "normalize", "tfidf"]
    assert sim.normalization.bm25 is normalization.bm25
    for name in normalization.__all__:
        with pytest.raises(AttributeError, match=f"use similaripy.normalization.{name}"):
            getattr(sim, name)
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = sim.nope


def test_serving_has_one_path():
    assert serving.__all__ == ["SparseKNN"]
    assert not hasattr(sim, "SparseKNN")
    assert sim.serving.SparseKNN is serving.SparseKNN


def test_experimental_modules_have_one_path(tmp_path):
    """Experimental (rule 15): `similaripy.client` and `similaripy.tuning` only, not imported by `import similaripy`."""
    assert client.__all__ == ["Client", "ServerError"]
    assert tuning.__all__ == ["build", "histories", "suggest"]
    assert not any(hasattr(sim, name) for name in client.__all__ + tuning.__all__)
    code = "import sys, similaripy; print(any(f'similaripy.{m}' in sys.modules for m in ('client', 'tuning')))"
    # cwd=tmp_path: the installed package, not the source tree (which has no _core)
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_preprocessing_has_one_path():
    assert preprocessing.__all__ == [
        "interactions_to_histories",
        "interactions_to_urm",
        "rank_decay",
        "time_decay",
        "urm_to_histories",
    ]
    assert not any(hasattr(sim, name) for name in preprocessing.__all__)


# Every public signature, without annotations (their text varies with the Python
# and numpy versions). A change here is an API change: update the dict on purpose.
_SIM = "show_progress=False, format='csr', num_threads=0, block_size='auto', column_order='auto'"
_SIM = f"k=100, shrink=0.0, shrink_type='stabilized', threshold=0.0, binary=False, rows=None, include_neighbors=None, exclude_neighbors=None, {_SIM}"
_E = repr(math.e)
SIGNATURES = {
    "similarity.asymmetric_cosine": f"(matrix1, matrix2=None, *, alpha=0.5, {_SIM})",
    "similarity.cosine": f"(matrix1, matrix2=None, *, {_SIM})",
    "similarity.dice": f"(matrix1, matrix2=None, *, {_SIM})",
    "similarity.dot_product": f"(matrix1, matrix2=None, *, {_SIM})",
    "similarity.jaccard": f"(matrix1, matrix2=None, *, {_SIM})",
    "similarity.p3alpha": f"(matrix1, matrix2=None, *, alpha=1.0, {_SIM})",
    "similarity.rp3beta": f"(matrix1, matrix2=None, *, alpha=0.75, beta=0.3, popularity_neighbor='sum', {_SIM})",
    "similarity.s_plus": "(matrix1, matrix2=None, *, tversky_weight=0.5, cosine_weight=0.5, popularity_weight=0.0, "
    "tversky_alpha=1.0, tversky_beta=1.0, cosine_row_exponent=0.5, cosine_neighbor_exponent=0.5, "
    "popularity_row='sum', popularity_neighbor='sum', popularity_row_exponent=1.0, popularity_neighbor_exponent=0.3, "
    "input_row_norm='none', input_neighbor_norm='none', input_row_exponent=1.0, input_neighbor_exponent=1.0, "
    f"{_SIM})",
    "similarity.tversky": f"(matrix1, matrix2=None, *, alpha=1.0, beta=1.0, {_SIM})",
    "normalization.binarize": "(X)",
    "normalization.bm25": f"(X, *, axis=1, k1=1.2, b=0.75, logbase={_E}, tf_mode='raw', idf_mode='bm25')",
    "normalization.bm25plus": f"(X, *, axis=1, k1=1.2, b=0.75, delta=1.0, logbase={_E}, tf_mode='raw', idf_mode='bm25')",
    "normalization.normalize": "(X, *, norm='l2', axis=1)",
    "normalization.tfidf": f"(X, *, axis=1, logbase={_E}, tf_mode='sqrt', idf_mode='smooth')",
    "preprocessing.interactions_to_histories": "(users, items, weights=None)",
    "preprocessing.interactions_to_urm": "(users, items, values=None, *, timestamps=None, duplicates='sum')",
    "preprocessing.rank_decay": "(*, users=None, scale, timestamps=None, shape='exponential', exponent=None)",
    "preprocessing.time_decay": "(timestamps, *, reference, scale, shape='exponential', exponent=None, users=None)",
    "preprocessing.urm_to_histories": "(URM, *, item_ids=None)",
    "tuning.build": "(params, users, items, *, timestamps=None, reference=None)",
    "tuning.histories": "(params, users, items, *, timestamps=None)",
    "tuning.suggest": "(trial, similarity, *, decay=True, space=None)",
    "SparseKNN.__init__": "(self, S, *, ids=None, candidate_ids=None, layout='auto', block_size='auto', num_threads=0)",
    "SparseKNN.load_model": "(path, *, mmap=True, block_size='auto')",
    "SparseKNN.recommend": "(self, history, *, weights=None, k=10, exclude_history=True, include_ids=None, exclude_ids=None, "
    "views=None, sorted=True)",
    "SparseKNN.recommend_batch": "(self, histories, *, weights=None, k=10, exclude_history=True, include_ids=None, exclude_ids=None, "
    "views=None, "
    "sorted=True, num_threads=0)",
    "SparseKNN.save_model": "(self, path)",
    "SparseKNN.score": "(self, history, ids, *, weights=None, views=None)",
    "SparseKNN.score_batch": "(self, histories, ids, *, weights=None, views=None, num_threads=0)",
    "SparseKNN.delete_view": "(self, name)",
    "SparseKNN.get_view": "(self, name)",
    "SparseKNN.list_views": "(self)",
    "SparseKNN.set_view": "(self, name, ids, *, kind)",
    "SparseKNN.update_view": "(self, name, *, add=None, remove=None)",
    "Client.__init__": "(self, url='http://127.0.0.1:8080', *, token=None, verify=True, transport='http', timeout=10.0, "
    "max_connections=10, "
    "max_retries=0)",
    "Client.close": "(self)",
    "Client.delete_view": "(self, name, *, request_id=None)",
    "Client.get_view": "(self, name, *, request_id=None)",
    "Client.health": "(self)",
    "Client.list_views": "(self, *, request_id=None)",
    "Client.ready": "(self)",
    "Client.recommend": "(self, history, *, weights=None, k=10, exclude_history=True, include_ids=None, exclude_ids=None, "
    "views=None, sorted=True, request_id=None, return_info=False)",
    "Client.recommend_batch": "(self, histories, *, weights=None, k=10, exclude_history=True, include_ids=None, exclude_ids=None, "
    "views=None, sorted=True, request_id=None, return_info=False)",
    "Client.score": "(self, history, ids, *, weights=None, views=None, request_id=None, return_info=False)",
    "Client.score_batch": "(self, histories, ids, *, weights=None, views=None, request_id=None, return_info=False)",
    "Client.set_view": "(self, name, ids, *, kind, request_id=None)",
    "Client.update_view": "(self, name, *, add=None, remove=None, request_id=None)",
    "ServerError.__init__": "(self, status, code, message, request_id)",
}


def _signature(f):
    sig = inspect.signature(f)
    params = [p.replace(annotation=p.empty) for p in sig.parameters.values()]
    return str(sig.replace(parameters=params, return_annotation=sig.empty))


def test_public_signatures():
    found = {
        f"{m.__name__.split('.')[-1]}.{n}": getattr(m, n)
        for m in (similarity, normalization, preprocessing, tuning)
        for n in m.__all__
    }
    K = serving.SparseKNN
    found |= {
        f"SparseKNN.{n}": getattr(K, n)
        for n in vars(K)
        if (n == "__init__" or not n.startswith("_")) and callable(getattr(K, n))
    }
    for C in (client.Client, client.ServerError):
        found |= {
            f"{C.__name__}.{n}": getattr(C, n)
            for n in vars(C)
            if (n == "__init__" or not n.startswith("_")) and callable(getattr(C, n))
        }
    assert {k: _signature(f) for k, f in found.items()} == SIGNATURES
    assert [n for n, v in vars(K).items() if isinstance(v, property)] == ["ids", "n_ids", "n_recommendable"]


# 0.x keywords renamed in 1.0: no alias, a TypeError naming the new keyword (one migration.md line each).
_SHARED = {
    "target_rows": "rows",
    "target_cols": "include_neighbors",
    "filter_cols": "exclude_neighbors",
    "verbose": "show_progress",
    "format_output": "format",
}
_RENAMED = {name: _SHARED for name in similarity.__all__} | {
    "s_plus": _SHARED
    | {
        "l1": "tversky_weight",
        "l2": "cosine_weight",
        "l3": "popularity_weight",
        "t1": "tversky_alpha",
        "t2": "tversky_beta",
        "c1": "cosine_row_exponent",
        "c2": "cosine_neighbor_exponent",
        "pop1": "popularity_row",
        "pop2": "popularity_neighbor",
        "beta1": "popularity_row_exponent",
        "beta2": "popularity_neighbor_exponent",
    },
}


@pytest.mark.parametrize("name, old, new", [(f, o, n) for f, m in _RENAMED.items() for o, n in m.items()])
def test_renamed_0x_keyword_names_the_new_one(name, old, new):
    f = getattr(similarity, name)
    assert new in inspect.signature(f).parameters
    with pytest.raises(TypeError, match=rf"^{name}\(\) got the 0\.x keyword '{old}': renamed '{new}' in 1\.0"):
        f(None, **{old: 1})
