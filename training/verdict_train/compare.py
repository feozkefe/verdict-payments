"""Train and compare logistic regression, LightGBM and XGBoost on the time split.

Train < 2020-03-21 <= validation < 2020-06-21 12:14 <= test (the Kaggle test file).
Early stopping uses validation only; test is scored once at the end.

Usage: python -m verdict_train.compare RAW_DIR CACHE_PARQUET OUT_DIR
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from verdict_train.data import TEST_START, VAL_START, load_features
from verdict_train.features import FEATURES, time_split
from verdict_train.metrics import evaluate

SEED = 7


def make_models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED)),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=3000, learning_rate=0.05, num_leaves=31, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=3000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", eval_metric="aucpr", early_stopping_rounds=100, random_state=SEED,
        ),
    }


def fit(name, model, x_tr, y_tr, x_va, y_va):
    if name == "lightgbm":
        model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    elif name == "xgboost":
        model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
    else:
        model.fit(x_tr, y_tr)
    return model


def main(raw_dir: Path, cache: Path, out_dir: Path) -> None:
    df = load_features(raw_dir, cache)
    tr, va, te = time_split(df, VAL_START, TEST_START)
    x_tr, y_tr = tr[FEATURES].to_numpy(), tr.is_fraud.to_numpy()
    x_va, y_va = va[FEATURES].to_numpy(), va.is_fraud.to_numpy()
    x_te, y_te = te[FEATURES].to_numpy(), te.is_fraud.to_numpy()

    results = {"split": {"train": len(tr), "val": len(va), "test": len(te),
                         "test_fraud_rate": float(y_te.mean())}, "models": {}}
    for name, model in make_models().items():
        t = time.perf_counter()
        model = fit(name, model, x_tr, y_tr, x_va, y_va)
        train_s = time.perf_counter() - t
        t = time.perf_counter()
        score = model.predict_proba(x_te)[:, 1]
        per_row_us = (time.perf_counter() - t) / len(x_te) * 1e6
        r = {"val": evaluate(y_va, model.predict_proba(x_va)[:, 1]), "test": evaluate(y_te, score),
             "train_seconds": round(train_s, 1), "batch_predict_us_per_row": round(per_row_us, 2)}
        if name == "lightgbm":
            r["trees"] = int(model.best_iteration_ or model.n_estimators)
        if name == "xgboost":
            r["trees"] = int(model.best_iteration + 1)
        results["models"][name] = r
        print(name, json.dumps(r["test"]), f"train {train_s:.0f}s", f"trees {r.get('trees', '-')}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
