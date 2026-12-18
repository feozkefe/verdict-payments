"""Shortcut audit for the fraud model (plan section 4, steps 1-3).

1. Does the merchant-name prefix "fraud_" relate to the label?
2. LightGBM with and without the raw merchant name, same split and settings.
3. Permutation importance on the test set: PR-AUC drop when one feature
   (or the one-hot category group) is shuffled.

Usage: python -m verdict_train.audit RAW_DIR CACHE_PARQUET OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from verdict_train.compare import SEED, make_models
from verdict_train.data import TEST_START, VAL_START, load_features
from verdict_train.features import CATEGORIES, FEATURES, NUMERIC_FEATURES, time_split
from verdict_train.metrics import evaluate

N_REPEATS = 3


def fit_lgb(x_tr, y_tr, x_va, y_va, categorical="auto"):
    m = make_models()["lightgbm"]
    m.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="average_precision",
          categorical_feature=categorical, callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def prefix_check(df: pd.DataFrame) -> dict:
    has = df["merchant"].str.startswith("fraud_")
    return {
        "rows_with_prefix_share": float(has.mean()),
        "fraud_rate_with_prefix": float(df.loc[has, "is_fraud"].mean()),
        "fraud_rate_without_prefix": float(df.loc[~has, "is_fraud"].mean()) if (~has).any() else None,
    }


def with_and_without_merchant(tr, va, te) -> dict:
    cats = pd.CategoricalDtype(sorted(pd.concat([tr, va, te])["merchant"].unique()))
    out = {}
    for name, cols in [("without_merchant", FEATURES), ("with_raw_merchant", FEATURES + ["merchant"])]:
        def frame(d):
            x = d[cols].copy()
            if "merchant" in cols:
                x["merchant"] = x["merchant"].astype(cats)
            return x
        m = fit_lgb(frame(tr), tr.is_fraud, frame(va), va.is_fraud)
        out[name] = {**evaluate(te.is_fraud.to_numpy(), m.predict_proba(frame(te))[:, 1]),
                     "trees": int(m.best_iteration_)}
        print(name, out[name])
    return out


def permutation_importance(model, te) -> dict:
    x = te[FEATURES].to_numpy().copy()
    y = te.is_fraud.to_numpy()
    base = average_precision_score(y, model.predict_proba(x)[:, 1])
    groups = {f: [FEATURES.index(f)] for f in NUMERIC_FEATURES}
    groups["category (one-hot group)"] = [FEATURES.index(f"cat_{c}") for c in CATEGORIES]
    rng = np.random.default_rng(SEED)
    out = {}
    for name, idx in groups.items():
        drops = []
        for _ in range(N_REPEATS):
            xp = x.copy()
            perm = rng.permutation(len(xp))
            xp[:, idx] = xp[perm][:, idx]  # shuffle the group's rows together
            drops.append(base - average_precision_score(y, model.predict_proba(xp)[:, 1]))
        out[name] = {"pr_auc_drop_mean": float(np.mean(drops)), "pr_auc_drop_std": float(np.std(drops))}
        print(f"{name:28s} drop {np.mean(drops):.4f} ± {np.std(drops):.4f}")
    return {"baseline_pr_auc": float(base), "n_repeats": N_REPEATS,
            "features": dict(sorted(out.items(), key=lambda kv: -kv[1]["pr_auc_drop_mean"]))}


def main(raw_dir: Path, cache: Path, out: Path) -> None:
    df = load_features(raw_dir, cache)
    tr, va, te = time_split(df, VAL_START, TEST_START)
    result = {"step1_prefix": prefix_check(df)}
    print("step1", result["step1_prefix"])
    result["step2_merchant_name"] = with_and_without_merchant(tr, va, te)
    model = fit_lgb(tr[FEATURES].to_numpy(), tr.is_fraud, va[FEATURES].to_numpy(), va.is_fraud)
    result["step3_permutation"] = permutation_importance(model, te)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
