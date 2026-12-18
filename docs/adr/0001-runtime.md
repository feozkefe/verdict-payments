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
cargo run --release --manifest-path bench/runtime-probe/Cargo.toml -- \
  .venv/lib/python3.*/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.1 \
  /tmp/fixture/gbdt.onnx /tmp/fixture/reference.json
```

### Text decision model: d1-omni-600M (`bench/runtime-probe`, `d1-probe`)

Files from `onnx-community/d1-omni-600M-ONNX` (LFM Open License v1.0).
Six fictional customer messages (EN/DE/TR, 57-84 tokens), one `noul`
question, 5 rounds, first round is warm-up. Same ONNX Runtime 1.31.1.

| Variant | Threads | Start-up | Peak RSS | p50 | p95 |
|---|---|---|---|---|---|
| `model_q4` (4-bit, 0.24 GB) | 1 | 1.7 s | 248 MB | 352 ms | 449 ms |
| `model_q4` | 2 | 0.6 s | 250 MB | 212 ms | 273 ms |
| `model_q4` | 4 | 0.5 s | 251 MB | 118 ms | 141 ms |
| `model_quantized` (8-bit, 0.41 GB) | 1 | 0.3 s | 425 MB | 1,388 ms | 1,977 ms |
| `model_quantized` | 2 | 0.3 s | 425 MB | 674 ms | 963 ms |
| `model_quantized` | 4 | 0.4 s | 425 MB | 375 ms | 465 ms |

Rust and Python onnxruntime give the same logits (max diff 2.2e-16).

Accuracy caveat, from the ONNX repo's own parity table against the PyTorch
model: max probability error 0.036 for 8-bit, **0.091 for 4-bit**. The plan
picked 4-bit for memory; the cost is calibration. Phase 2 measures both on
the 150-message set before choosing.

Smoke-test observation, not a result: with my Python port of the model's
`prompt.py`, the Turkish "Bu ödemeyi ben yapmadım" message scored P(true)
of about 0 on both variants, while the EN and DE equivalents scored 0.68-0.99.
Either the port differs from the official runtime or the model is weaker in
Turkish. Phase 2 must check the port against the official runtime first.

### Embeddings: fastembed 8.0.0 (`bench/runtime-probe`, `embed-probe`)

Model: `Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q` (Apache-2.0,
384 dims), loaded from local files with `UserDefinedEmbeddingModel`, mean
pooling, max length 256. One ~80-word chunk per call.

| Threads | Start-up | RSS after load | Peak RSS | p50 | p95 |
|---|---|---|---|---|---|
| 1 | 1.2 s | 593 MB | 866 MB | 76 ms | 90 ms |
| 4 | 1.2 s | 594 MB | 867 MB | 24 ms | 29 ms |

Sanity check, cosine similarity: "I did not make this payment" vs German
0.94, vs Turkish 0.90, vs an unrelated sentence -0.11.

**Conflict with the plan:** the plan runs embeddings inside the API process
with a 0.3 GB memory budget. This model alone uses about 0.6 GB after load.
Options for Phase 3, to decide there:

1. Embed the corpus offline and store vectors in pgvector; at runtime only
   embed the analyst's query. Still needs the model in some process.
2. Put the embedder in the text decision service, which already wakes on
   demand and has a larger budget.
3. Try a smaller model (e.g. a multilingual-e5-small variant) and measure.
4. Use full-text search only for queries and keep vectors precomputed for
   the fixed demo cases.

## Consequences

- API + ORT with a small tree model fits well under the 0.3 GB budget
  (about 45 MB measured together, before the real model and Postgres pool).
- d1-omni 4-bit fits the text decision service budget (0.7 GB) with room;
  8-bit also fits. CPU latency is 0.1-0.4 s at 4 threads, 0.35-1.4 s at 1.
- The embedding model does not fit the API budget as planned (see above).
- Single-row scoring cost is microseconds; end-to-end latency will be
  dominated by feature lookup and Postgres, not by the model.

## Open question for Phase 1

How the Docker image gets `libonnxruntime.so`: `download-binaries` at build
time (needs `cdn.pyke.io` from CI), or copy it from the pinned PyPI wheel
(`load-dynamic`, one more file to version). Decide when the real model lands.
