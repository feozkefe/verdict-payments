#!/usr/bin/env bash
# Run both services as local processes pinned to the same CPUs with taskset,
# and load-test each with oha on other CPUs. Linux only (taskset, /proc).
#
#   PYTHON=.venv/bin/python bench/load/local.sh
#
# Needs: a release build (cargo build --release -p verdict-api), oha
# (cargo install oha --version 1.17.0 --locked), and a Python with
# bench/fastapi/requirements.txt installed. Writes bench/results/local.json.
set -euo pipefail

# A relative path in PYTHON, OHA or OUT means relative to where the script
# was started; the Python server is launched from bench/fastapi, so make
# such paths absolute before changing directory.
absolute() { if [[ $1 == */* && $1 != /* ]]; then echo "$PWD/$1"; else echo "$1"; fi; }
PYTHON=$(absolute "${PYTHON:-python3}")
OHA=$(absolute "${OHA:-oha}")
CPU_SETS=${CPU_SETS:-"0 0-1"}  # server CPUs per round; oha runs on the rest
OUT=$(absolute "${OUT:-bench/results/local.json}")
cd "$(dirname "$0")/../.."
PORT_RUST=18080
PORT_PY=18081
NCPU=$(nproc)

count() { local n=0; IFS=, read -ra parts <<<"$1"; for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then n=$((n + ${p#*-} - ${p%-*} + 1)); else n=$((n + 1)); fi; done; echo $n; }

wait_up() { for _ in $(seq 100); do curl -sf "$1/health" >/dev/null && return 0; sleep 0.1; done
  echo "service at $1 did not start" >&2; return 1; }

rm -f "$OUT"
for set in $CPU_SETS; do
  n=$(count "$set")
  last=${set##*[-,]}
  oha_cpus="$((last + 1))-$((NCPU - 1))"

  # Rust: as deployed, without DATABASE_URL (no decision log), one Tokio
  # worker per CPU.
  PORT=$PORT_RUST TOKIO_WORKER_THREADS=$n RUST_LOG=warn \
    taskset -c "$set" target/release/verdict-api >/dev/null 2>&1 &
  pid=$!
  wait_up "http://127.0.0.1:$PORT_RUST"
  "$PYTHON" bench/load/run.py ${RUN_ARGS:-} --name rust --url "http://127.0.0.1:$PORT_RUST" --pid $pid \
    --cpus "$n" --oha "$OHA" --oha-cpus "$oha_cpus" --out "$OUT"
  kill $pid; wait $pid 2>/dev/null || true

  # Python: uvicorn with uvloop/httptools, one worker process per CPU.
  (cd bench/fastapi && exec env MODEL_DIR=../../models taskset -c "$set" "$PYTHON" -m uvicorn \
    --factory bench_service.app:main --host 127.0.0.1 --port $PORT_PY --workers "$n" \
    --no-access-log --log-level warning) &
  pid=$!
  wait_up "http://127.0.0.1:$PORT_PY"
  "$PYTHON" bench/load/run.py ${RUN_ARGS:-} --name fastapi --url "http://127.0.0.1:$PORT_PY" --pid $pid \
    --cpus "$n" --oha "$OHA" --oha-cpus "$oha_cpus" --out "$OUT"
  kill $pid; wait $pid 2>/dev/null || true
done
echo "wrote $OUT"
