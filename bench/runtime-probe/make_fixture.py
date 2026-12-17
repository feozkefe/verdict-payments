"""Build a small tree-ensemble ONNX model plus reference scores for the runtime probe.

Synthetic data only. The model stands in for the Phase 1 fraud model so we can
measure ONNX Runtime from Rust before real training exists.

Usage: python make_fixture.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.ensemble import GradientBoostingClassifier

N_FEATURES = 20
N_TREES = 300


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20_000, N_FEATURES)).astype(np.float32)
    logits = 1.5 * x[:, 0] - 2.0 * x[:, 1] * x[:, 2] + 0.5 * x[:, 3] - 3.0
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-logits))).astype(np.int64)

    clf = GradientBoostingClassifier(n_estimators=N_TREES, max_depth=4, random_state=7)
    clf.fit(x, y)

    onx = to_onnx(
        clf,
        x[:1],
        options={id(clf): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    model_path = out_dir / "gbdt.onnx"
    model_path.write_bytes(onx.SerializeToString())

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    probe = rng.normal(size=(1_000, N_FEATURES)).astype(np.float32)
    proba = sess.run(["probabilities"], {sess.get_inputs()[0].name: probe})[0][:, 1]

    (out_dir / "reference.json").write_text(
        json.dumps(
            {
                "input_name": sess.get_inputs()[0].name,
                "n_features": N_FEATURES,
                "rows": probe.tolist(),
                "scores": proba.astype(float).tolist(),
            }
        )
    )
    print(f"wrote {model_path} ({model_path.stat().st_size} bytes), base rate {y.mean():.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
