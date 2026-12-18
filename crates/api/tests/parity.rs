//! Parity gate (plan, phase 1): the Rust service must score the exported
//! model like Python does, on at least 1,000 real test rows, within 1e-5.

use std::path::PathBuf;

use serde::Deserialize;
use verdict_api::model::{FraudModel, ModelError};

#[derive(Deserialize)]
struct Fixture {
    model_version: String,
    features: Vec<String>,
    tolerance: f64,
    rows: Vec<Vec<f32>>,
    scores: Vec<f64>,
    lightgbm_scores: Vec<f64>,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture() -> Fixture {
    let text = std::fs::read_to_string(repo_root().join("crates/api/tests/fixtures/parity.json"))
        .expect("parity fixture");
    serde_json::from_str(&text).expect("fixture json")
}

fn model() -> FraudModel {
    FraudModel::load(&repo_root().join("models"), "lgbm-001").expect("model loads")
}

fn max_abs_diff(model: &FraudModel, rows: &[Vec<f32>], expected: &[f64]) -> f64 {
    rows.iter()
        .zip(expected)
        .map(|(row, want)| (f64::from(model.score(row).expect("scores")) - want).abs())
        .fold(0.0, f64::max)
}

#[test]
fn fixture_is_large_enough_and_matches_model_metadata() {
    let f = fixture();
    let m = model();
    assert!(f.rows.len() >= 1000, "plan requires at least 1,000 rows");
    assert_eq!(f.model_version, m.version());
    assert_eq!(
        f.features,
        m.features(),
        "feature order must match the model"
    );
}

#[test]
fn rust_matches_python_onnx_scores_within_tolerance() {
    let f = fixture();
    let diff = max_abs_diff(&model(), &f.rows, &f.scores);
    eprintln!(
        "rust vs python onnx: max abs diff {diff:e} over {} rows",
        f.rows.len()
    );
    assert!(diff <= 1e-5 && diff <= f.tolerance, "max abs diff {diff:e}");
}

#[test]
fn rust_matches_lightgbm_itself_within_tolerance() {
    let f = fixture();
    let diff = max_abs_diff(&model(), &f.rows, &f.lightgbm_scores);
    eprintln!(
        "rust vs lightgbm: max abs diff {diff:e} over {} rows",
        f.rows.len()
    );
    assert!(diff <= 1e-5, "max abs diff {diff:e}");
}

#[test]
fn wrong_feature_count_is_an_error_not_a_panic() {
    let m = model();
    let short = vec![0.0_f32; m.features().len() - 1];
    assert!(matches!(
        m.score(&short),
        Err(ModelError::FeatureCount { .. })
    ));
}

#[test]
fn missing_model_is_an_error_not_a_panic() {
    let err = FraudModel::load(&repo_root().join("models"), "does-not-exist");
    assert!(err.is_err());
}

#[test]
fn two_models_can_be_loaded_in_one_process() {
    // Shadow mode runs a candidate model next to the live one. ONNX Runtime
    // allows a single environment per process, so loads must share it.
    let live = model();
    let shadow = model();
    let row = &fixture().rows[0];
    assert_eq!(live.score(row).unwrap(), shadow.score(row).unwrap());
}
