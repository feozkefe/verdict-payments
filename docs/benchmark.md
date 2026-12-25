# Rust vs Python: the same decision service, measured

The plan (section 2) says the speed claim must be measured: the same ONNX
model behind a small FastAPI service and behind the Rust service, on the same
machine, with the same CPU limit and the same load test.


## Result: owner's laptop (2026-12-25)

Hardware: Intel Core Ultra 5 225H (14 cores: 4 performance, 8 efficient,
2 low-power efficient; no hyper-threading), 32 GB RAM, ASUS laptop on mains
power, Windows 11, measured inside WSL2 (Linux 6.18, 15.2 GiB visible to
WSL). The server is pinned to CPU 0 (or 0–1) with `taskset`; the load
generator runs on the other 12 CPUs.

![Maximum throughput](../bench/results/laptop-ultra5-225h-throughput.svg)

![p95 latency at fixed rates](../bench/results/laptop-ultra5-225h-latency.svg)

| Server | CPUs | Rate asked | Served/s | p50 ms | p95 ms | p99 ms | Server CPUs busy | Peak memory |
|---|---|---|---|---|---|---|---|---|
| Rust | 1 | 100/s | 100 | 0.70 | 1.11 | 1.25 | 0.04 | 49 MiB |
| Python | 1 | 100/s | 100 | 1.38 | 1.86 | 2.34 | 0.11 | 113 MiB |
| Rust | 1 | 400/s | 400 | 0.28 | **0.53** | 0.83 | 0.08 | 49 MiB |
| Python | 1 | 400/s | 400 | 0.65 | **0.98** | 1.65 | 0.25 | 112 MiB |
| Rust | 1 | 1,600/s | 1,600 | 0.33 | **0.71** | 1.02 | 0.30 | 49 MiB |
| Python | 1 | 1,600/s | 1,600 | 1.25 | **5.43** | 16.2 | 0.86 | 113 MiB |
| Rust | 1 | max | **9,857** | 3.28 | 4.12 | 5.64 | 1.03 | 49 MiB |
| Python | 1 | max | **2,378** | 12.3 | 23.9 | 26.2 | 1.03 | 113 MiB |
| Rust | 2 | 400/s | 400 | 0.28 | 0.50 | 0.86 | 0.09 | 49 MiB |
| Python | 2 | 400/s | 400 | 0.76 | 1.20 | 1.67 | 0.29 | 260 MiB |
| Rust | 2 | 1,600/s | 1,600 | 0.31 | 0.63 | 0.96 | 0.33 | 49 MiB |
| Python | 2 | 1,600/s | 1,600 | 0.99 | 7.03 | 73.2 | 1.06 | 260 MiB |
| Rust | 2 | max | 9,063¹ | 3.41 | 5.50 | 6.80 | 1.48 | 49 MiB |
| Python | 2 | max | **3,656** | 7.74 | 15.1 | 25.4 | 2.06 | 261 MiB |

Every response was 200. All numbers, including the 100/s rows for two CPUs,
are in `bench/results/laptop-ultra5-225h.json`.

¹ Not a clean measurement: the Rust server kept only 1.48 of its 2 CPUs
busy, and served less than on one CPU. On this hybrid CPU the two pinned
CPUs are probably not the same core type, and WSL2 does not say which is
which. The 1-CPU rows are the comparison to quote.

What this says, and only this:

- **One CPU, full load:** Rust serves about 4.1× the requests per second
  (9,857 vs 2,378).
- **Local p95 (the Phase 1 gate):** 0.53 ms at 400 requests/s and 0.71 ms
  at 1,600 requests/s, on one core, client-measured, decision path without
  the decision log.
- **CPU per decision:** at 1,600 requests/s Rust used 0.30 of a CPU and
  Python 0.86, about 2.9× more. Python still kept up, but near its limit
  its tail grew (p99 16 ms against Rust's 1.0 ms).
- **Low load:** both are fast. At 100–400 requests/s Python's p95 is under
  2 ms. For one shop's traffic either would do; the difference is cost per
  decision and headroom, not user-visible speed.
- **Memory:** Rust 49 MiB in total. Python 113 MiB per worker process (one
  worker per CPU: 260 MiB for two).
- **Where Python is not worse:** nowhere in this run. The ONNX call itself is
  the same C++ library in both; the gap is everything around it (JSON,
  validation, features, the web server).

## Second machine: cloud VM (2026-12-18)

The first run, before the laptop run. Same method; a server-class CPU
with slower cores, so every number is lower, but the ratios agree.

Hardware: Intel Xeon @ 2.30 GHz (x86_64), 4 logical CPUs, 15.7 GiB RAM,
Linux 6.18. The server is pinned to CPU 0 (or 0–1) with `taskset`; the load
generator runs on the other CPUs.

| Server | CPUs | Rate asked | Served/s | p50 ms | p95 ms | p99 ms | Server CPUs busy | Peak memory |
|---|---|---|---|---|---|---|---|---|
| Rust | 1 | 100/s | 100 | 0.51 | 0.81 | 1.34 | 0.04 | 50 MiB |
| Python | 1 | 100/s | 100 | 1.48 | 2.07 | 2.68 | 0.14 | 110 MiB |
| Rust | 1 | 400/s | 400 | 0.39 | 0.62 | 1.04 | 0.13 | 50 MiB |
| Python | 1 | 400/s | 400 | 1.19 | 1.97 | 3.32 | 0.45 | 109 MiB |
| Rust | 1 | 1,600/s | 1,600 | 0.52 | 1.21 | 2.29 | 0.44 | 50 MiB |
| Python | 1 | 1,600/s | **1,474** (overloaded) | 651 | 1,421 | 1,548 | 0.99 | 110 MiB |
| Rust | 1 | max | **5,298** | 6.34 | 6.92 | 8.22 | 1.00 | 50 MiB |
| Python | 1 | max | **1,407** | 21.8 | 31.4 | 60.6 | 1.00 | 110 MiB |
| Rust | 2 | 1,600/s | 1,600 | 0.56 | 1.13 | 1.73 | 0.56 | 50 MiB |
| Python | 2 | 1,600/s | 1,600 | 6.86 | 36.4 | 59.7 | 1.64 | 256 MiB |
| Rust | 2 | max | **6,180**¹ | 4.97 | 8.00 | 10.5 | 1.61 | 50 MiB |
| Python | 2 | max | **2,740** | 11.1 | 16.7 | 40.3 | 1.99 | 257 MiB |

Every response was 200. All numbers are in `bench/results/cloud-vm.json`.

¹ The Rust server kept only 1.61 of its 2 CPUs busy: the load generator, on
the 2 remaining CPUs, was the limit. Rust's real 2-CPU maximum is higher than
this; the 1-CPU rows are the clean comparison.

In short: on one CPU Rust served 3.8× the requests per second; at
1,600 requests/s the Python service fell behind (1,474/s served, p95 1.4 s)
while Rust used 0.44 of a CPU. Charts: `bench/results/cloud-vm-*.svg`.

## What is compared

Both services do the same work per request, and a test checks it:

1. parse and validate the JSON request (unknown fields rejected),
2. compute the 27 features from the payment and the card's history,
3. one ONNX call with 11 rows: the payment plus 10 "typical value" variants
   for the reason codes,
4. apply the policy (`thresholds-001`) and return the decision as JSON.

`bench/fastapi/tests` checks that the FastAPI twin gives exactly the Rust
service's verdict, score and reason codes for all 20 demo scenarios, and the
same features as the Rust parity fixture (937 rows). `run.py` checks the 20
scenarios again against the running server before every load test.

Settings that keep it fair:

- Same ONNX model, ONNX Runtime 1.31 in both, one intra-op thread.
- Rust: release build, one Tokio worker thread per CPU.
- Python: FastAPI 0.168.3, Pydantic 2.14.4, uvicorn 0.58.0 with uvloop and
  httptools, one worker process per CPU. Features in plain Python (no pandas
  per request, which would be much slower).
- No decision log for either (Rust runs without `DATABASE_URL`): this
  measures the decision path, not Postgres.
- Payload: the "weekly groceries" demo payment, 47 past payments on the card.
- oha 1.17.0, 32 connections, 20 s per step after a 5 s warm-up.
  Fixed-rate steps use `--latency-correction`, so time a request waited
  behind a slow server counts as latency.

## Not measured here

- The live Railway service (shared CPU, network to the client dominates).
- Long card histories (thousands of past payments), where per-request
  feature work grows.
- Python with more worker processes than CPUs, or other servers (gunicorn,
  granian).

## Run it

```bash
cargo build --release -p verdict-api
cargo install oha --version 1.17.0 --locked
python -m venv .venv && .venv/bin/pip install -r bench/fastapi/requirements.txt
PYTHON=.venv/bin/python OUT=bench/results/<machine>.json bench/load/local.sh
python3 bench/load/chart.py bench/results/<machine>.json
```

`local.sh` needs Linux (`taskset`, `/proc`). On Windows, run the same
commands inside WSL2 (Ubuntu 24.04 needs `build-essential pkg-config git
curl python3-venv`). On macOS, run the two Docker images (`Dockerfile`,
`bench/fastapi/Dockerfile`) with the same `--cpus` limit and point `run.py`
at them.

If the Rust decision logic or reason codes change, re-record the fixture
with `bench/load/record_rust.py` against the new Rust build.
