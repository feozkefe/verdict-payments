"""Files the Rust service needs besides the model itself.

- models/<version>.typical.json: a "typical" value per feature (training
  medians; most common category). Reason codes replace one feature group
  at a time with these values and see how much the score drops.
- crates/core/tests/fixtures/features.json: full histories of a few cards
  with the features Python computed, so Rust's feature code can be checked
  against this module (parity, plan section 4).

Usage: python -m verdict_train.serving RAW_DIR CACHE_PARQUET REPO_ROOT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from verdict_train.data import TEST_START, VAL_START, load_features
from verdict_train.features import CATEGORIES, FEATURES, NUMERIC_FEATURES, time_split

MODEL_VERSION = "lgbm-001"
CARDS = 6
EVERY_NTH = 5  # features stored for every 5th transaction and every fraud one


def typical_values(train: pd.DataFrame) -> dict:
    top = train["category"].value_counts().idxmax()
    values = [float(np.float32(train[f].median())) for f in NUMERIC_FEATURES]
    values += [1.0 if c == top else 0.0 for c in CATEGORIES]
    return {"features": FEATURES, "values": values, "category": top}


def _iso(ts: pd.Series) -> list[str]:
    return ts.dt.strftime("%Y-%m-%dT%H:%M:%S").tolist()


def parity_cards(df: pd.DataFrame, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    sizes = df.groupby("cc_num").size()
    mid = sizes[(sizes >= 300) & (sizes <= 900)].index
    fraud_cards = df.loc[df.is_fraud == 1, "cc_num"].unique()
    pick = list(rng.choice(np.intersect1d(mid, fraud_cards), CARDS // 2, replace=False))
    pick += list(rng.choice(np.setdiff1d(mid, pick), CARDS - len(pick), replace=False))
    cards = []
    for cc in pick:
        d = df[df.cc_num == cc].sort_values(["ts"], kind="mergesort")
        first = d.iloc[0]
        txns = pd.DataFrame({
            "occurred_at": _iso(d.ts), "amount_cents": d.amt_cents.astype(int).tolist(),
            "category": d.category.tolist(), "merchant_lat": d.merch_lat.tolist(),
            "merchant_lon": d.merch_long.tolist(),
        }).to_dict("records")
        keep = [i for i in range(len(d)) if i % EVERY_NTH == 0 or d.is_fraud.iloc[i] == 1]
        for i, row in enumerate(txns):
            if i in set(keep):
                row["features"] = d[FEATURES].iloc[i].astype(float).tolist()
        cards.append({
            "holder_birth_date": str(pd.Timestamp(first.dob).date()), "home_lat": float(first.lat),
            "home_lon": float(first.long), "city_population": int(first.city_pop), "transactions": txns,
        })
    return cards


def main(raw_dir: Path, cache: Path, root: Path) -> None:
    df = load_features(raw_dir, cache)
    tr, _, _ = time_split(df, VAL_START, TEST_START)
    typical = {"model_version": MODEL_VERSION, **typical_values(tr)}
    (root / "models" / f"{MODEL_VERSION}.typical.json").write_text(json.dumps(typical, indent=2) + "\n")
    fx = {"features": FEATURES, "cards": parity_cards(df)}
    out = root / "crates" / "core" / "tests" / "fixtures"
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.json").write_text(json.dumps(fx) + "\n")
    n = sum(len(c["transactions"]) for c in fx["cards"])
    k = sum("features" in t for c in fx["cards"] for t in c["transactions"])
    print(f"typical category {typical['category']}; {len(fx['cards'])} cards, {n} txns, {k} with features")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
