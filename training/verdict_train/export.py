"""Train the production LightGBM model, export it to ONNX and write a parity fixture.

Outputs (committed, small):
  models/<version>.onnx                  the model the Rust service loads
  models/<version>.json                  metadata: features in input order, metrics, versions
  crates/api/tests/fixtures/parity.json  1,000 test rows + Python scores for the Rust parity test

Usage: python -m verdict_train.export RAW_DIR CACHE_PARQUET REPO_ROOT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm
import numpy as np
import onnx
import onnxmltools
import onnxruntime as ort
from onnxmltools.convert.common.data_types import FloatTensorType

from verdict_train.audit import fit_lgb
from verdict_train.data import TEST_START, VAL_START, load_features
from verdict_train.features import FEATURES, time_split
from verdict_train.metrics import evaluate

MODEL_VERSION = "lgbm-001"
PARITY_ROWS = 1000
TOLERANCE = 1e-5
INPUT_NAME = "features"


def snap_thresholds_to_float32(booster: lightgbm.Booster) -> lightgbm.Booster:
    """Return a copy whose split thresholds are exactly representable as float32.

    LightGBM keeps thresholds as float64; the ONNX tree operator stores float32.
    When a threshold rounds *up*, an input equal to the rounded value takes the
    other branch in ONNX (measured: max score error 9.9e-4 on the test set).
    Inputs are float32, so `x <= t` is equivalent to `x <= largest float32 <= t`:
    rounding every threshold down keeps LightGBM's own predictions unchanged
    and makes the float32 copy in ONNX exact.
    """
    def snap(line: str) -> str:
        out = []
        for t in line.split("=", 1)[1].split():
            d = float(t)
            f = np.float32(d)
            if float(f) > d:
                f = np.nextafter(f, np.float32(-np.inf))
            out.append(repr(float(f)))
        return "threshold=" + " ".join(out)

    lines = booster.model_to_string().splitlines()
    # tree_sizes holds byte lengths of each tree block; edited text invalidates it
    # and LightGBM parses tree by tree without it.
    text = "\n".join(snap(l) if l.startswith("threshold=") else l
                     for l in lines if not l.startswith("tree_sizes="))
    return lightgbm.Booster(model_str=text)


def to_onnx_booster(booster: lightgbm.Booster, n_features: int = len(FEATURES)) -> onnx.ModelProto:
    # opset 15 is the highest the installed onnxmltools LightGBM converter supports.
    onx = onnxmltools.convert_lightgbm(
        booster, initial_types=[(INPUT_NAME, FloatTensorType([None, n_features]))],
        zipmap=False, target_opset=15,
    )
    onx.doc_string = f"Verdict fraud model {MODEL_VERSION}; inputs in order: {', '.join(FEATURES)}"
    return onx


def to_onnx(model) -> onnx.ModelProto:
    return to_onnx_booster(snap_thresholds_to_float32(model.booster_))


def onnx_scores(onx: onnx.ModelProto, x: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(onx.SerializeToString(), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {INPUT_NAME: x.astype(np.float32)})
    proba = next(o for o in outs if o.ndim == 2)
    return proba[:, 1]


def parity_sample(te, n: int, seed: int = 7):
    """All-fraud-heavy sample: every row type is represented, scores span 0..1."""
    rng = np.random.default_rng(seed)
    fraud = np.flatnonzero(te.is_fraud.to_numpy() == 1)
    legit = np.flatnonzero(te.is_fraud.to_numpy() == 0)
    idx = np.concatenate([rng.choice(fraud, n // 5, replace=False), rng.choice(legit, n - n // 5, replace=False)])
    return te.iloc[np.sort(idx)]


def main(raw_dir: Path, cache: Path, root: Path) -> None:
    df = load_features(raw_dir, cache)
    tr, va, te = time_split(df, VAL_START, TEST_START)
    model = fit_lgb(tr[FEATURES].to_numpy(), tr.is_fraud, va[FEATURES].to_numpy(), va.is_fraud)
    onx = to_onnx(model)

    x_te = te[FEATURES].to_numpy(np.float32)
    py = model.predict_proba(x_te)[:, 1]
    ox = onnx_scores(onx, x_te)
    max_diff = float(np.abs(py - ox).max())
    print(f"LightGBM vs ONNX on {len(te):,} test rows: max abs diff {max_diff:.2e}")
    if max_diff > TOLERANCE:
        raise SystemExit(f"ONNX export differs from LightGBM: {max_diff:.2e} > {TOLERANCE}")

    models = root / "models"
    models.mkdir(exist_ok=True)
    (models / f"{MODEL_VERSION}.onnx").write_bytes(onx.SerializeToString())
    meta = {
        "model_version": MODEL_VERSION, "input_name": INPUT_NAME, "features": FEATURES,
        "trees": int(model.best_iteration_), "train_rows": len(tr), "val_rows": len(va),
        "test": evaluate(te.is_fraud.to_numpy(), ox), "onnx_vs_lightgbm_max_abs_diff": max_diff,
        "lightgbm": lightgbm.__version__, "onnxmltools": onnxmltools.__version__, "onnxruntime": ort.__version__,
        "split": {"val_start": VAL_START, "test_start": TEST_START},
    }
    (models / f"{MODEL_VERSION}.json").write_text(json.dumps(meta, indent=2) + "\n")

    sample = parity_sample(te, PARITY_ROWS)
    xs = sample[FEATURES].to_numpy(np.float32)
    fixture = {"model_version": MODEL_VERSION, "input_name": INPUT_NAME, "features": FEATURES,
               "tolerance": TOLERANCE, "rows": xs.tolist(), "scores": onnx_scores(onx, xs).astype(float).tolist(),
               "lightgbm_scores": model.predict_proba(xs)[:, 1].astype(float).tolist()}
    fx = root / "crates" / "api" / "tests" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    (fx / "parity.json").write_text(json.dumps(fixture) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "features"}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
