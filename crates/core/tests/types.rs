//! Shared types used by the decision engine and the API.

use verdict_core::money::Cents;
use verdict_core::types::{Policy, PolicyError, ReasonCode, Verdict};

fn policy(review_at: f32, decline_at: f32) -> Result<Policy, PolicyError> {
    Policy::new("thresholds-test", review_at, decline_at, Cents(500_000))
}

#[test]
fn cents_from_decimal_string_is_exact() {
    assert_eq!(Cents::parse("12.34"), Ok(Cents(1234)));
    assert_eq!(Cents::parse("0.07"), Ok(Cents(7)));
    assert_eq!(Cents::parse("5"), Ok(Cents(500)));
    assert_eq!(Cents::parse("1376.00"), Ok(Cents(137_600)));
}

#[test]
fn cents_rejects_what_is_not_money() {
    for bad in [
        "",
        "-1.00",
        "1.234",
        "1e3",
        "abc",
        "1.",
        ".5",
        "NaN",
        "18446744073709551616",
    ] {
        assert!(Cents::parse(bad).is_err(), "{bad:?} should be rejected");
    }
}

#[test]
fn cents_display_has_two_decimals() {
    assert_eq!(Cents(1234).to_string(), "12.34");
    assert_eq!(Cents(7).to_string(), "0.07");
}

#[test]
fn policy_accepts_ordered_thresholds_in_unit_interval() {
    let p = policy(0.0093, 0.94).unwrap();
    assert_eq!(p.version(), "thresholds-test");
    assert_eq!(p.review_at(), 0.0093);
    assert_eq!(p.decline_at(), 0.94);
    assert_eq!(p.max_auto_approve(), Cents(500_000));
}

#[test]
fn policy_rejects_bad_thresholds() {
    assert_eq!(policy(0.5, 0.4), Err(PolicyError::Unordered));
    assert_eq!(policy(-0.1, 0.4), Err(PolicyError::OutOfRange));
    assert_eq!(policy(0.1, 1.1), Err(PolicyError::OutOfRange));
    assert_eq!(policy(f32::NAN, 0.4), Err(PolicyError::OutOfRange));
}

#[test]
fn wire_names_are_stable() {
    // The API, the decision log and the demo page all use these strings.
    let json = |v: &dyn erased::Ser| v.to_json();
    assert_eq!(json(&Verdict::Approve), "\"APPROVE\"");
    assert_eq!(json(&Verdict::Review), "\"REVIEW\"");
    assert_eq!(json(&Verdict::Decline), "\"DECLINE\"");
    assert_eq!(json(&ReasonCode::ModelUnavailable), "\"MODEL_UNAVAILABLE\"");
    assert_eq!(
        json(&ReasonCode::AmountAboveCustomerNorm),
        "\"AMOUNT_ABOVE_CUSTOMER_NORM\""
    );
    // Digits get their own segment, as in the plan's example response.
    assert_eq!(json(&ReasonCode::HighVelocity1h), "\"HIGH_VELOCITY_1H\"");
    assert_eq!(json(&ReasonCode::HighVelocity24h), "\"HIGH_VELOCITY_24H\"");
    assert_eq!(json(&ReasonCode::HighSpend24h), "\"HIGH_SPEND_24H\"");
}

mod erased {
    pub trait Ser {
        fn to_json(&self) -> String;
    }
    impl<T: serde::Serialize> Ser for T {
        fn to_json(&self) -> String {
            serde_json::to_string(self).unwrap()
        }
    }
}
