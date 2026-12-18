"""Build tabicl_colab.ipynb from tabicl_cells.py, inlining repository source files.

Usage (from the repository root): python training/notebooks/build_tabicl_notebook.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELLS = HERE / "tabicl_cells.py"
OUT = HERE / "tabicl_colab.ipynb"
FILE_RE = re.compile(r"^\{\{FILE:(.+)\}\}$")


def inline(src: str) -> str:
    """Replace {{FILE:path}} lines with that file's source, minus its __main__ block."""
    out = []
    for line in src.splitlines():
        m = FILE_RE.match(line.strip())
        if m:
            code = (ROOT / m.group(1)).read_text()
            code = code.split('\nif __name__ == "__main__":')[0].rstrip()
            # Notebook cells are concatenated in some runners; a __future__ import
            # mid-file is a SyntaxError there, and Python 3.10+ does not need it here.
            code = code.replace("from __future__ import annotations\n", "")
            out.append(f"# ---- inlined from {m.group(1)} ----\n{code}")
        else:
            out.append(line)
    return "\n".join(out)


def build() -> dict:
    text = CELLS.read_text()
    chunks = re.split(r"^# %%(.*)$", text, flags=re.M)
    cells = []
    for marker, body in zip(chunks[1::2], chunks[2::2]):
        body = body.strip("\n")
        if "[markdown]" in marker:
            src = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": inline(body)})
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": cells,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
