import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["README.md", "docs/guide.md", "docs/signed-input.md", "docs/saved-format.md", "docs/serving.md"]

# The names a page's blocks take from "your" code, as small fake data (a page not listed needs none).
SETUP = {
    "docs/serving.md": """
import numpy as np
import similaripy as sim
from similaripy.preprocessing import interactions_to_urm
from similaripy.serving import SparseKNN

rng = np.random.default_rng(0)
URM, user_ids, item_ids = interactions_to_urm(rng.integers(0, 200, 5000), rng.integers(1, 101, 5000) * 10)
URM_train = URM
history, w = item_ids[:5], np.ones(5)
histories, ws = [item_ids[:5], item_ids[5:8]], [w, None]
candidates = item_ids[10:20]
candidates_per_user = [candidates, item_ids[:3]]
recommendable_ids = item_ids[:80]
countries, catalogue = ["it", "fr"], {"it": item_ids[:60], "fr": item_ids[30:]}
packages, country, package = {"basic": item_ids[::2]}, "it", "basic"
out_of_stock, ignored_impressions = item_ids[50:55], item_ids[60:62]
item_7, item_9, item_id = item_ids[7], item_ids[9], item_ids[0]
also_seen, popular_ids = item_ids[20:25], item_ids
S_cosine, S_rp3beta = sim.cosine(URM.T, k=20, show_progress=False), sim.rp3beta(URM.T, k=20, show_progress=False)
categories = {"shoes": item_ids[:40], "bags": item_ids[40:]}
SparseKNN(sim.cosine(URM.T, k=20, show_progress=False).T, ids=item_ids).save_model("models/v4")
def read_blocked_ids():
    return np.r_[item_ids[:3], 99999]  # an id the model does not know yet
""",
}


@pytest.mark.parametrize("page", PAGES)
def test_python_blocks_run(page, tmp_path, monkeypatch):
    """The page's ```python blocks run in order, sharing one namespace (files written go to tmp_path); a block
    right after a `<!-- no-test ... -->` line (no blank line between) is skipped (it needs a package the tests don't install)."""
    path = ROOT / page
    if not path.exists():  # the sdist ships tests/ without the docs
        pytest.skip(f"{page} not found")
    blocks = re.findall(
        r"^(<!-- no-test[^\n]*\n)?```python\n(.*?)^```", path.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE
    )
    assert blocks, f"no python blocks in {page}"
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(SETUP.get(page, ""), namespace)  # noqa: S102 (fixed text above)
    for skip, block in blocks:
        if not skip:
            exec(compile(block, str(path), "exec"), namespace)  # noqa: S102 (the repo's own docs)
