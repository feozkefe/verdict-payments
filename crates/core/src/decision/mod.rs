//! The payment decision: hard rules, then the model score against the
//! policy thresholds. Pure function, no I/O: same input, same decision.
//!
//! Order of precedence, strongest first:
//! 1. A blocked card is declined, whatever the model says.
//! 2. Without a usable score the payment goes to review, never approval.
//! 3. The score picks the band: approve < review_at <= review < decline_at <= decline.
//! 4. An amount above the auto-approve limit turns an approval into a review.
//!    It never softens a decline.

use crate::types::{Decision, DecisionInput, ModelOutcome, Policy, ReasonCode, Verdict};

/// Reasons shown to the caller, rule reasons first.
const MAX_REASONS: usize = 3;

/// A score the policy can be applied to.
struct UsableScore<'a> {
    score: f32,
    model_version: &'a str,
    reasons: &'a [ReasonCode],
}

/// `None` when the model did not answer or answered something that is not
/// a probability (NaN, infinity, outside 0..=1).
fn usable(model: &ModelOutcome) -> Option<UsableScore<'_>> {
    match model {
        ModelOutcome::Scored {
            score,
            model_version,
            reasons,
        } if score.is_finite() && (0.0..=1.0).contains(score) => Some(UsableScore {
            score: *score,
            model_version,
            reasons,
        }),
        _ => None,
    }
}

pub fn decide(input: &DecisionInput, model: &ModelOutcome, policy: &Policy) -> Decision {
    let scored = usable(model);
    let over_limit = input.amount > policy.max_auto_approve();

    // Rule reasons first, in order of strength.
    let mut reasons = Vec::with_capacity(MAX_REASONS);
    if input.card_blocked {
        reasons.push(ReasonCode::BlockedCard);
    }
    if over_limit {
        reasons.push(ReasonCode::AmountOverAutoLimit);
    }

    let verdict = match &scored {
        _ if input.card_blocked => Verdict::Decline,
        None => Verdict::Review,
        Some(s) if s.score >= policy.decline_at() => Verdict::Decline,
        Some(s) if s.score >= policy.review_at() => Verdict::Review,
        Some(_) if over_limit => Verdict::Review,
        Some(_) => Verdict::Approve,
    };

    // Then what the model saw, or why there is no model view.
    match &scored {
        Some(s) => reasons.extend_from_slice(s.reasons),
        None => reasons.push(ReasonCode::ModelUnavailable),
    }
    reasons.truncate(MAX_REASONS);

    Decision {
        verdict,
        score: scored.as_ref().map(|s| s.score),
        reasons,
        model_version: scored.as_ref().map(|s| s.model_version.to_owned()),
        policy_version: policy.version().to_owned(),
    }
}
