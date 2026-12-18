"""Load-test one running decision service with oha and record the results.

    python bench/load/run.py --name rust --url http://127.0.0.1:18080 \
        --pid 1234 --cpus 1 --out bench/results/local.json

Before any load it checks that the service answers the 20 demo scenarios
exactly as the recorded Rust decisions (a fast wrong service proves nothing).
Then, for each rate, oha sends the same typical payment (47 past payments
on the card) for a fixed time, with latency correction so a slow server
cannot hide queueing delay. A last run with no rate limit gives the maximum
throughput. Memory is the resident size of the process and its children,
sampled every 100 ms.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "web/scenarios.json"
RUST_DECISIONS = ROOT / "bench/fastapi/tests/fixtures/rust_decisions.json"
PAYLOAD_SCENARIO = "weekly-groceries"


def post(url: str, body: dict, key: str) -> dict:
    req = urllib.request.Request(
        f"{url}/v1/decisions", data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json", "Idempotency-Key": key},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def check_correctness(url: str) -> None:
    want = json.loads(RUST_DECISIONS.read_text())
    for s in json.loads(SCENARIOS.read_text())["scenarios"]:
        got = post(url, s["request"], f"check-{s['id']}")
        w = want[s["id"]]
        if got["verdict"] != w["verdict"] or got["reasons"] != w["reasons"] or abs(got["score"] - w["score"]) > 1e-6:
            sys.exit(f"{url}: scenario {s['id']} differs from the Rust decision: {got} vs {w}")


def _children(pid: int) -> list[int]:
    out = []
    for task in Path(f"/proc/{pid}/task").glob("*"):
        try:
            out += [int(c) for c in (task / "children").read_text().split()]
        except OSError:
            pass
    return out


def _tree(pid: int) -> list[int]:
    out, stack = [], [pid]
    while stack:
        p = stack.pop()
        out.append(p)
        stack += _children(p)
    return out


def cpu_seconds(pid: int) -> float:
    """User + system CPU time of `pid` and its live descendants."""
    ticks = 0
    for p in _tree(pid):
        try:
            fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])
        except OSError:
            continue
    return ticks / os.sysconf("SC_CLK_TCK")


def rss_kib(pid: int) -> int:
    """Resident memory of `pid` and all its descendants, in KiB."""
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
        except OSError:
            continue
        stack += _children(p)
    return total


class PeakRss(threading.Thread):
    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid, self.peak, self.stop = pid, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, rss_kib(self.pid))
            time.sleep(0.1)


def oha(url: str, body_path: Path, seconds: int, connections: int, rate: int | None, oha_bin: str, oha_cpus: str | None) -> dict:
    cmd = [oha_bin, "--no-tui", "--output-format", "json", "-z", f"{seconds}s", "-c", str(connections),
           "-m", "POST", "-T", "application/json", "-H", "Idempotency-Key: bench", "-D", str(body_path)]
    if rate:
        cmd += ["-q", str(rate), "--latency-correction"]
    cmd.append(f"{url}/v1/decisions")
    if oha_cpus:
        cmd = ["taskset", "-c", oha_cpus, *cmd]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def summarise(raw: dict) -> dict:
    s, p = raw["summary"], raw["latencyPercentiles"]
    codes = raw.get("statusCodeDistribution", {})
    ms = lambda v: None if v is None else round(v * 1000, 3)  # noqa: E731
    return {
        "requests_per_second": round(s["requestsPerSec"], 1),
        "success_rate": s["successRate"],
        "non_200": sum(n for c, n in codes.items() if c != "200"),
        "p50_ms": ms(p["p50"]), "p95_ms": ms(p["p95"]), "p99_ms": ms(p["p99"]),
    }


def machine() -> dict:
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    mem = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemTotal:"))
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "memory_gib": round(mem / 1024 / 1024, 1),
            "kernel": platform.release()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--pid", type=int, required=True, help="server process; children are counted too")
    ap.add_argument("--cpus", type=int, required=True, help="CPUs the server is limited to (recorded only)")
    ap.add_argument("--rates", default="100,400,1600")
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--connections", type=int, default=32)
    ap.add_argument("--oha", default="oha")
    ap.add_argument("--oha-cpus", help="taskset CPU list for oha, so it does not share the server's CPUs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    check_correctness(a.url)
    body = next(s["request"] for s in json.loads(SCENARIOS.read_text())["scenarios"] if s["id"] == PAYLOAD_SCENARIO)
    body_path = a.out.parent / "payload.json"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    body_path.write_text(json.dumps(body))

    oha(a.url, body_path, 5, a.connections, None, a.oha, a.oha_cpus)  # warm-up, discarded
    warm = rss_kib(a.pid)
    runs = []
    for rate in [int(r) for r in a.rates.split(",")] + [None]:
        mon = PeakRss(a.pid)
        mon.start()
        cpu0, t0 = cpu_seconds(a.pid), time.monotonic()
        result = summarise(oha(a.url, body_path, a.seconds, a.connections, rate, a.oha, a.oha_cpus))
        busy = (cpu_seconds(a.pid) - cpu0) / (time.monotonic() - t0)
        mon.stop.set()
        mon.join()
        # CPUs the server kept busy: near --cpus means the server was the
        # bottleneck; well below it at max load means the load generator was.
        runs.append({"target_rps": rate, **result, "server_cpus_busy": round(busy, 2),
                     "peak_rss_mib": round(mon.peak / 1024, 1)})
        print(a.name, a.cpus, rate or "max", result, file=sys.stderr)

    results = json.loads(a.out.read_text()) if a.out.exists() else {"machine": machine(), "services": []}
    results["services"] = [s for s in results["services"] if (s["name"], s["cpus"]) != (a.name, a.cpus)]
    results["services"].append({
        "name": a.name, "cpus": a.cpus, "connections": a.connections, "seconds": a.seconds,
        "payload": PAYLOAD_SCENARIO, "warm_rss_mib": round(warm / 1024, 1), "runs": runs,
    })
    a.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
