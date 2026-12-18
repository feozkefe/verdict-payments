"""Download the Sparkov simulated card-transaction dataset from Kaggle.

Dataset: kartik2112/fraud-detection (CC0, simulated; no real people).
The data is never committed. It goes to data/raw/ (gitignored).

Auth, first match wins:
  1. KAGGLE_API_TOKEN (new "KGAT_..." tokens, sent as Bearer)
  2. KAGGLE_USERNAME + KAGGLE_KEY, or ~/.kaggle/kaggle.json (Basic)
  3. none: for environments where a proxy adds the credential

Usage: python training/download_data.py [OUT_DIR]
"""

import base64
import hashlib
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/kartik2112/fraud-detection"
EXPECTED_FILES = {"fraudTrain.csv", "fraudTest.csv"}


def auth_header() -> dict[str, str]:
    if token := os.environ.get("KAGGLE_API_TOKEN"):
        return {"Authorization": f"Bearer {token}"}
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not (user and key) and cfg.exists():
        data = json.loads(cfg.read_text())
        user, key = data.get("username"), data.get("key")
    if user and key:
        raw = base64.b64encode(f"{user}:{key}".encode()).decode()
        return {"Authorization": f"Basic {raw}"}
    return {}


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "fraud-detection.zip"
    if not archive.exists():
        req = urllib.request.Request(URL, headers=auth_header())
        with urllib.request.urlopen(req) as resp, archive.open("wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        missing = EXPECTED_FILES - names
        if missing:
            raise SystemExit(f"archive is missing {sorted(missing)}; has {sorted(names)}")
        z.extractall(out_dir, members=sorted(EXPECTED_FILES))
    print(f"archive sha256 {sha}")
    for name in sorted(EXPECTED_FILES):
        print(f"{name}: {(out_dir / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw"))
