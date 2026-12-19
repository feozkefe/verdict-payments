"""Record the Rust service's decisions for every demo scenario, so the
FastAPI twin can be tested against them.

    python bench/load/record_rust.py http://127.0.0.1:8080
"""

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bench/fastapi/tests/fixtures/rust_decisions.json"


def decide(base: str, request: dict, key: str) -> dict:
    req = urllib.request.Request(
        f"{base}/v1/decisions", data=json.dumps(request).encode(), method="POST",
        headers={"content-type": "application/json", "Idempotency-Key": key},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def main(base: str) -> None:
    scenarios = json.loads((ROOT / "web/scenarios.json").read_text())["scenarios"]
    out = {}
    for s in scenarios:
        body = decide(base, s["request"], f"record-{s['id']}")
        out[s["id"]] = {k: body[k] for k in ("verdict", "score", "reasons")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {len(out)} decisions to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
