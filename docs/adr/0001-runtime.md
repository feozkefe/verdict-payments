# ADR 0001: Runtime and model execution

Status: accepted (Phase 0). Date: 2026-12-17.

## Context

The live service must score payments with low latency on a small Railway
instance (plan budget about 0.3 GB for the API). Models are trained in Python
and served from Rust.

## Decision

- Web: `axum 0.8.9` on `tokio 1.54.2`. Toolchain pinned to Rust 1.97.0.
- Model execution: `ort 2.0.0-rc.15` (ONNX Runtime, API level 31 = ORT 1.31).
  `ort` 2.x is still a release candidate, so the version is pinned with `=`.
- ONNX Runtime library: loaded with the `load-dynamic` feature from the
  official `onnxruntime==1.31.1` wheel in Phase 0, because the default
  `download-binaries` feature fetches from `cdn.pyke.io`, which the Phase 0
  build environment could not reach. Phase 1 picks one approach for the
  Docker image (open question below).

## Measurements

Environment: cloud dev container, Intel Xeon @ 2.10 GHz, 4 vCPU, 15 GB RAM,
Linux 6.18. **Not** the WSL 2 machine and not Railway: use these numbers for
order of magnitude only. Phase 1 repeats them on the benchmark machine.

### API skeleton (`verdict-api`, release build, `/health` only)

| Metric | Value |
|---|---|
| Binary size | 3.1 MB |
| RSS idle | 4.4 MB |
| RSS after 2,000 `/health` requests | 4.5 MB |

### ONNX Runtime from Rust (`bench/runtime-probe`)

Model: synthetic stand-in, scikit-learn GradientBoosting, 300 trees, depth 4,
20 float features, exported with skl2onnx (306 KB). Not the fraud model.
Single row per call, 1 intra-op thread, 5 x 1,000 calls.

| Metric | Run 1 | Run 2 |
|---|---|---|
| Library load + session create | 29.7 ms | 26.8 ms |
| RSS before ORT | 2.4 MB | 2.4 MB |
| RSS after session create | 38.6 MB | 38.7 MB |
| RSS after 5,000 calls | 38.8 MB | 38.8 MB |
| Latency p50 | 12.1 us | 12.0 us |
| Latency p95 | 17.1 us | 16.6 us |
| Latency p99 | 41.2 us | 32.3 us |
| Max abs diff vs Python onnxruntime (1,000 rows) | 2.98e-7 | 2.98e-7 |

Reproduce:

```bash
python -m venv .venv && .venv/bin/pip install onnxruntime==1.31.1 scikit-learn skl2onnx numpy
.venv/bin/python -I bench/runtime-probe/make_fixture.py /tmp/fixture
cargo run --release -p runtime-probe -- \
  .venv/lib/python3.*/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.1 \
  /tmp/fixture/gbdt.onnx /tmp/fixture/reference.json
```

## Not yet measured (blocked on network access in Phase 0)

- `fastembed 8.0.0`: model files come from Hugging Face.
- d1-omni-600M 4-bit ONNX: model files come from Hugging Face.

These two rows are filled in once `huggingface.co` is reachable. Until then
the memory budget for the text decision service (0.7 GB in the plan) is an
estimate, not a measurement.

## Consequences

- API + ORT with a small tree model fits well under the 0.3 GB budget
  (about 45 MB measured together, before the real model and Postgres pool).
- Single-row scoring cost is microseconds; end-to-end latency will be
  dominated by feature lookup and Postgres, not by the model.

## Open question for Phase 1

How the Docker image gets `libonnxruntime.so`: `download-binaries` at build
time (needs `cdn.pyke.io` from CI), or copy it from the pinned PyPI wheel
(`load-dynamic`, one more file to version). Decide when the real model lands.
