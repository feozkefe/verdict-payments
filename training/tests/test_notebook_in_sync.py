import json
import sys
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NB_DIR))

import build_tabicl_notebook  # noqa: E402


def test_committed_notebook_matches_repository_code():
    committed = json.loads((NB_DIR / "tabicl_colab.ipynb").read_text())
    assert committed == json.loads(json.dumps(build_tabicl_notebook.build())), (
        "tabicl_colab.ipynb is stale: run python training/notebooks/build_tabicl_notebook.py"
    )
