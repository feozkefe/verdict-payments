//! Score plus reason codes ("which feature groups pushed the score up").

use std::path::PathBuf;

use verdict_api::scorer::Scorer;

fn scorer() -> Scorer {
    Scorer::load(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"),
        "lgbm-001",
    )
    .unwrap()
}

#[test]
fn typical_payment_has_no_reasons() {
    let s = scorer();
    let typical = s.typical();
    let (score, reasons) = s.score_and_explain(&typical).unwrap();
    assert_eq!(score, s.score(&typical).unwrap());
    assert!(reasons.is_empty(), "{reasons:?}");
}

#[test]
fn reasons_are_unique_and_explain_an_increase() {
    let s = scorer();
    let mut f = s.typical();
    f[0] = (950.0_f64).ln_1p() as f32; // log_amt: a large amount
    f[1] = 23.0; // hour
    f[2] = 1.0; // is_night
    let (score, reasons) = s.score_and_explain(&f).unwrap();
    assert!(score > s.score(&s.typical()).unwrap());
    assert!(!reasons.is_empty());
    let mut dedup = reasons.clone();
    dedup.dedup();
    assert_eq!(dedup, reasons);
}

#[test]
fn typical_values_must_match_the_model_features() {
    let dir = std::env::temp_dir().join(format!("verdict-scorer-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    for ext in ["onnx", "json"] {
        std::fs::copy(
            models.join(format!("lgbm-001.{ext}")),
            dir.join(format!("lgbm-001.{ext}")),
        )
        .unwrap();
    }
    std::fs::write(
        dir.join("lgbm-001.typical.json"),
        r#"{"features": ["log_amt"], "values": [1.0]}"#,
    )
    .unwrap();
    assert!(Scorer::load(&dir, "lgbm-001").is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
