use verdict_api::policy::parse_policy;
use verdict_core::money::Cents;

#[test]
fn policy_file_is_parsed_and_validated() {
    let p = parse_policy(
        r#"{"policy_version": "thresholds-9", "review_at": 0.01, "decline_at": 0.9,
            "max_auto_approve_cents": 250000, "costs": {}}"#,
    )
    .unwrap();
    assert_eq!(p.version(), "thresholds-9");
    assert_eq!(p.max_auto_approve(), Cents(250_000));
}

#[test]
fn policy_without_auto_approve_limit_is_rejected() {
    let r = parse_policy(r#"{"policy_version": "t", "review_at": 0.01, "decline_at": 0.9}"#);
    assert!(r.is_err());
}

#[test]
fn unordered_thresholds_are_rejected() {
    let r = parse_policy(
        r#"{"policy_version": "t", "review_at": 0.9, "decline_at": 0.1, "max_auto_approve_cents": 1}"#,
    );
    assert!(r.is_err());
}

#[test]
fn the_shipped_policy_file_loads() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/thresholds-001.json");
    let p = verdict_api::policy::load_policy(&path)
        .expect("models/thresholds-001.json is a valid policy");
    assert_eq!(p.version(), "thresholds-001");
    assert!(p.review_at() < p.decline_at());
}
