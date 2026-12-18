"""Pick the APPROVE / REVIEW / DECLINE score thresholds by expected cost.

The costs are assumptions (plan section 4) and live in one place, `Costs`.
Thresholds are chosen on the validation period and reported on the test
period. All money is integer cents.

Usage: python -m verdict_train.thresholds RAW_DIR CACHE_PARQUET REPO_ROOT
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from verdict_train.data import TEST_START, VAL_START, load_features
from verdict_train.features import FEATURES, time_split

POLICY_VERSION = "thresholds-001"
MODEL_VERSION = "lgbm-001"
MAX_REVIEW_RATE = 0.005  # analysts look at at most 1 in 200 payments
# Above this, the model is outside what it learned: the largest fraud in the
# training data is $1,371.81, so it has never seen fraud at $1,500 or more.
# Such payments go to a human instead of being approved automatically.
# Test period: 607 payments (0.11%) above it, none of them fraud.
MAX_AUTO_APPROVE_CENTS = 150_000


@dataclass(frozen=True)
class Costs:
    """What each wrong or manual outcome costs the merchant, in cents.

    Assumptions, not measured values. Sources for the orders of magnitude are
    in docs/thresholds.md.
    """
    chargeback_fee_cents: int = 1500       # approved fraud: amount lost + network/processor fee
    review_cents: int = 300                # one manual review, about 5 analyst minutes
    false_decline_fixed_cents: int = 500   # declined good customer: support contact, churn risk
    false_decline_margin_bp: int = 300     # plus lost margin, 3% of the amount (basis points)


def decide(p: np.ndarray, review_at: float, decline_at: float) -> np.ndarray:
    return np.where(p >= decline_at, "DECLINE", np.where(p >= review_at, "REVIEW", "APPROVE"))


def _action_costs(y: np.ndarray, amt_cents: np.ndarray, c: Costs):
    y = y.astype(np.int64)
    amt = amt_cents.astype(np.int64)
    approve = y * (amt + c.chargeback_fee_cents)
    review = np.full(len(y), c.review_cents, dtype=np.int64)  # reviewer is assumed to stop fraud
    decline = (1 - y) * (c.false_decline_fixed_cents + amt * c.false_decline_margin_bp // 10_000)
    return approve, review, decline


def total_cost_cents(y, amt_cents, verdict, c: Costs) -> int:
    approve, review, decline = _action_costs(np.asarray(y), np.asarray(amt_cents), c)
    v = np.asarray(verdict)
    return int(approve[v == "APPROVE"].sum() + review[v == "REVIEW"].sum() + decline[v == "DECLINE"].sum())


def choose_thresholds(y, p, amt_cents, c: Costs, max_review_rate: float = MAX_REVIEW_RATE) -> dict:
    """Exhaustive search over a score grid; O(1) per pair via prefix sums."""
    y, p, amt_cents = map(np.asarray, (y, p, amt_cents))
    order = np.argsort(p, kind="stable")
    ps = p[order]
    approve, review, decline = (a[order] for a in _action_costs(y, amt_cents, c))
    cum = {k: np.concatenate([[0], np.cumsum(a)]) for k, a in
           (("a", approve), ("r", review), ("d", decline))}
    grid = np.unique(np.concatenate([np.linspace(0, 1, 201), np.logspace(-5, 0, 301)]))
    # idx[i] = number of rows with score < grid[i]
    idx = np.searchsorted(ps, grid, side="left")
    n = len(ps)
    best = None
    for i, ri in enumerate(idx):
        for j in range(i, len(grid)):
            di = idx[j]
            if (di - ri) > max_review_rate * n:
                break  # later decline thresholds only widen the review band
            cost = int(cum["a"][ri] + (cum["r"][di] - cum["r"][ri]) + (cum["d"][n] - cum["d"][di]))
            if best is None or cost < best["cost_cents"]:
                best = {"review_at": float(grid[i]), "decline_at": float(grid[j]), "cost_cents": cost}
    return best


def summarize(y, p, amt_cents, t: dict, c: Costs) -> dict:
    v = decide(p, t["review_at"], t["decline_at"])
    y = np.asarray(y)
    out = {"rows": len(y), "cost_cents": total_cost_cents(y, amt_cents, v, c),
           "approve_all_cost_cents": total_cost_cents(y, amt_cents, np.full(len(y), "APPROVE"), c)}
    for name in ("APPROVE", "REVIEW", "DECLINE"):
        m = v == name
        out[name.lower()] = {"rows": int(m.sum()), "rate": float(m.mean()), "fraud_rows": int(y[m].sum()),
                             "good_rows": int((1 - y[m]).sum())}
    fraud_amt = int(amt_cents[y == 1].sum())
    out["fraud_amount_stopped_share"] = float(amt_cents[(y == 1) & (v != "APPROVE")].sum() / fraud_amt)
    out["good_customers_declined_share"] = float(((v == "DECLINE") & (y == 0)).sum() / (y == 0).sum())
    return out


def _scores(model_path: Path, x: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"features": x.astype(np.float32)})
    return next(o for o in outs if o.ndim == 2)[:, 1]


def main(raw_dir: Path, cache: Path, root: Path) -> None:
    c = Costs()
    df = load_features(raw_dir, cache)
    _, va, te = time_split(df, VAL_START, TEST_START)
    model = root / "models" / f"{MODEL_VERSION}.onnx"
    pv, pt = _scores(model, va[FEATURES].to_numpy()), _scores(model, te[FEATURES].to_numpy())
    t = choose_thresholds(va.is_fraud.to_numpy(), pv, va.amt_cents.to_numpy(), c)
    policy = {"policy_version": POLICY_VERSION, "model_version": MODEL_VERSION,
              "review_at": t["review_at"], "decline_at": t["decline_at"],
              "max_review_rate": MAX_REVIEW_RATE, "max_auto_approve_cents": MAX_AUTO_APPROVE_CENTS,
              "costs": asdict(c)}
    report = {**policy,
              "validation": summarize(va.is_fraud.to_numpy(), pv, va.amt_cents.to_numpy(), t, c),
              "test": summarize(te.is_fraud.to_numpy(), pt, te.amt_cents.to_numpy(), t, c)}
    (root / "models" / f"{POLICY_VERSION}.json").write_text(json.dumps(policy, indent=2) + "\n")
    (root / "training" / "results" / "thresholds.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
