# Verdict

Payment decisions (APPROVE / REVIEW / DECLINE) from a Rust service, a typed
decision model for customer messages, and a RAG assistant that explains
cases with checked citations.

Technical demo on simulated data. Not for real payment decisions.

**Status:** Phase 1, decision service. See `docs/VERDICT_PLAN.md`.

**Live demo:** https://api-production-edd8604c.up.railway.app/
(Railway, EU West / Amsterdam. Free plan: the service sleeps when idle, so
the first request after a pause can take a few seconds.)

## Rust vs Python, measured

The same ONNX model and the same work per request behind the Rust service
and behind a FastAPI twin (`bench/`), on one pinned CPU of a cloud VM
(Intel Xeon 2.30 GHz): Rust served 5,298 decisions/s, FastAPI 1,407/s.
At 400 requests/s p95 was 0.62 ms vs 1.97 ms. Method, every number and
the caveats: [`docs/benchmark.md`](docs/benchmark.md).

![Maximum throughput](bench/results/cloud-vm-throughput.svg)

## Run locally

```bash
cargo run -p verdict-api
```

```bash
curl localhost:8080/health
```

## Checks

```bash
cargo fmt --all -- --check && cargo clippy --workspace --all-targets --locked -- -D warnings && cargo test --workspace --locked
```

## Deployment

Railway project `verdict`, service `api`, built from the `Dockerfile`.

- Every merge to `main` deploys automatically. Railway's healthcheck calls
  `/health`; a deploy that fails it never receives traffic.
- Limits: 0.25 GB memory, 1 vCPU, restart on failure (max 3).

### Roll back

1. Railway dashboard → project `verdict` → service `api` → **Deployments**.
2. On the last good deployment, open the menu and choose **Rollback**.
3. Then revert the bad commit on `main` with a pull request, so the next
   merge does not redeploy it.
