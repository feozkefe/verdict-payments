# Verdict

Payment decisions (APPROVE / REVIEW / DECLINE) from a Rust service, a typed
decision model for customer messages, and a RAG assistant that explains
cases with checked citations.

Technical demo on simulated data. Not for real payment decisions.

**Status:** Phase 0, skeleton. See `docs/VERDICT_PLAN.md`.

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
