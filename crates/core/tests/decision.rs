//! Specification for `verdict_core::decision::decide`.
//!
//! The function is written by the project owner in `src/decision/`. These
//! tests are the contract; do not change them to make an implementation pass.
//!
//! Expected signature:
//!   pub fn decide(input: &DecisionInput, model: &ModelOutcome, policy: &Policy) -> Decision

use verdict_core::decision::decide;
use verdict_core::money::Cents;
use verdict_core::types::{Decision, DecisionInput, ModelOutcome, Policy, ReasonCode, Verdict};

use ReasonCode::*;

const REVIEW_AT: f32 = 0.01;
const DECLINE_AT: f32 = 0.94;
const LIMIT: Cents = Cents(500_000); // $5,000

fn policy() -> Policy {
    Policy::new("thresholds-test", REVIEW_AT, DECLINE_AT, LIMIT).unwrap()
}

fn input(amount: u64) -> DecisionInput {
    DecisionInput {
        amount: Cents(amount),
        card_blocked: false,
    }
}

fn blocked(amount: u64) -> DecisionInput {
    DecisionInput {
        amount: Cents(amount),
        card_blocked: true,
    }
}

fn scored(score: f32) -> ModelOutcome {
    ModelOutcome::Scored {
        score,
        model_version: "lgbm-test".into(),
        reasons: vec![AmountHigh, NightTime, HighVelocity1h, RiskyCategory],
    }
}

fn run(i: &DecisionInput, m: &ModelOutcome) -> Decision {
    decide(i, m, &policy())
}

// --- score bands ---------------------------------------------------------

#[test]
fn low_score_is_approved() {
    assert_eq!(run(&input(5_000), &scored(0.001)).verdict, Verdict::Approve);
}

#[test]
fn review_threshold_is_inclusive() {
    assert_eq!(
        run(&input(5_000), &scored(REVIEW_AT)).verdict,
        Verdict::Review
    );
}

#[test]
fn just_below_review_threshold_is_approved() {
    let below = f32::from_bits(REVIEW_AT.to_bits() - 1);
    assert_eq!(run(&input(5_000), &scored(below)).verdict, Verdict::Approve);
}

#[test]
fn middle_score_goes_to_review() {
    assert_eq!(run(&input(5_000), &scored(0.5)).verdict, Verdict::Review);
}

#[test]
fn decline_threshold_is_inclusive() {
    assert_eq!(
        run(&input(5_000), &scored(DECLINE_AT)).verdict,
        Verdict::Decline
    );
}

#[test]
fn score_of_one_is_declined() {
    assert_eq!(run(&input(5_000), &scored(1.0)).verdict, Verdict::Decline);
}

// --- model failure: never approve automatically (plan, section 4) --------

#[test]
fn unavailable_model_goes_to_review() {
    let d = run(&input(5_000), &ModelOutcome::Unavailable);
    assert_eq!(d.verdict, Verdict::Review);
    assert_eq!(d.reasons, vec![ModelUnavailable]);
    assert_eq!(d.score, None);
    assert_eq!(d.model_version, None);
}

#[test]
fn invalid_scores_are_treated_as_model_failure() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
        let d = run(&input(5_000), &scored(bad));
        assert_eq!(d.verdict, Verdict::Review, "score {bad}");
        assert_eq!(d.reasons, vec![ModelUnavailable], "score {bad}");
        assert_eq!(d.score, None, "score {bad}");
    }
}

#[test]
fn no_amount_is_approved_without_a_model() {
    for amount in [0, 1, 999, 100_000, LIMIT.0, u64::MAX] {
        let d = run(&input(amount), &ModelOutcome::Unavailable);
        assert_ne!(d.verdict, Verdict::Approve, "amount {amount}");
    }
}

// --- hard rules run before the model -------------------------------------

#[test]
fn blocked_card_is_declined_whatever_the_score() {
    for m in [
        scored(0.0),
        scored(0.5),
        scored(1.0),
        ModelOutcome::Unavailable,
    ] {
        let d = run(&blocked(5_000), &m);
        assert_eq!(d.verdict, Verdict::Decline);
        assert_eq!(d.reasons[0], BlockedCard);
    }
}

#[test]
fn amount_over_limit_is_never_auto_approved() {
    let d = run(&input(LIMIT.0 + 1), &scored(0.001));
    assert_eq!(d.verdict, Verdict::Review);
    assert_eq!(d.reasons[0], AmountOverAutoLimit);
}

#[test]
fn amount_at_limit_can_be_approved() {
    assert_eq!(
        run(&input(LIMIT.0), &scored(0.001)).verdict,
        Verdict::Approve
    );
}

#[test]
fn amount_over_limit_with_high_score_is_still_declined() {
    // The limit only stops automatic approval; it never softens a decline.
    let d = run(&input(LIMIT.0 + 1), &scored(0.99));
    assert_eq!(d.verdict, Verdict::Decline);
}

// --- reasons and versions ------------------------------------------------

#[test]
fn at_most_three_reasons_rule_reasons_first() {
    let d = run(&input(LIMIT.0 + 1), &scored(0.5));
    assert_eq!(d.reasons, vec![AmountOverAutoLimit, AmountHigh, NightTime]);
}

#[test]
fn model_reasons_keep_their_order() {
    let d = run(&input(5_000), &scored(0.5));
    assert_eq!(d.reasons, vec![AmountHigh, NightTime, HighVelocity1h]);
}

#[test]
fn decision_carries_score_and_versions() {
    let d = run(&input(5_000), &scored(0.5));
    assert_eq!(d.score, Some(0.5));
    assert_eq!(d.model_version.as_deref(), Some("lgbm-test"));
    assert_eq!(d.policy_version, "thresholds-test");
}

#[test]
fn same_input_same_decision() {
    let (i, m) = (input(12_345), scored(0.3));
    assert_eq!(run(&i, &m), run(&i, &m));
}
