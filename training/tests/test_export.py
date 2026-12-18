import lightgbm as lgb
import numpy as np

from verdict_train.export import onnx_scores, snap_thresholds_to_float32, to_onnx_booster


def _model():
    rng = np.random.default_rng(3)
    # Values on a fine grid so many split midpoints are not float32-representable.
    x = (rng.integers(0, 1 << 20, size=(4000, 5)) / 3.0).astype(np.float32)
    y = (x[:, 0] + rng.normal(0, 5e4, len(x)) > x[:, 1]).astype(int)
    m = lgb.LGBMClassifier(n_estimators=60, num_leaves=31, min_child_samples=5, verbose=-1, random_state=1)
    m.fit(x, y)
    return m, x


def _thresholds(booster):
    return [float(t) for line in booster.model_to_string().splitlines()
            if line.startswith("threshold=") for t in line.split("=", 1)[1].split()]


def test_snapped_thresholds_are_float32_exact():
    m, _ = _model()
    snapped = snap_thresholds_to_float32(m.booster_)
    assert all(float(np.float32(t)) == t for t in _thresholds(snapped))


def test_snapping_does_not_change_predictions_on_float32_inputs():
    m, x = _model()
    snapped = snap_thresholds_to_float32(m.booster_)
    np.testing.assert_array_equal(m.predict_proba(x)[:, 1], snapped.predict(x))


def test_onnx_matches_lightgbm_within_1e5():
    m, x = _model()
    onx = to_onnx_booster(snap_thresholds_to_float32(m.booster_), n_features=x.shape[1])
    assert np.abs(m.predict_proba(x)[:, 1] - onnx_scores(onx, x)).max() < 1e-5
