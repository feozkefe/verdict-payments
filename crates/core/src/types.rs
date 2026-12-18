//! Types the decision engine takes and returns. The engine itself lives in
//! `decision/` and is written by the project owner.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::money::Cents;

/// The final action for a payment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Approve,
    Review,
    Decline,
}

/// Why a decision came out the way it did. Rule codes come from hard rules
/// and system state; model codes come from the per-feature explanation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReasonCode {
    // Hard rules and system state
    BlockedCard,
    AmountOverAutoLimit,
    ModelUnavailable,
    // Model explanation (one per feature group)
    AmountHigh,
    AmountAboveCustomerNorm,
    #[serde(rename = "HIGH_SPEND_24H")]
    HighSpend24h,
    #[serde(rename = "HIGH_VELOCITY_1H")]
    HighVelocity1h,
    #[serde(rename = "HIGH_VELOCITY_24H")]
    HighVelocity24h,
    NightTime,
    RiskyCategory,
    RapidRepeat,
    FarFromHome,
    CustomerAge,
}

/// Facts about the payment that hard rules look at. Model features are
/// computed elsewhere; the engine only sees their result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionInput {
    pub amount: Cents,
    pub card_blocked: bool,
}

/// What the fraud model produced for this payment.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelOutcome {
    Scored {
        /// Fraud probability, expected in `0.0..=1.0`. Treat anything else
        /// (including NaN) as a model failure.
        score: f32,
        model_version: String,
        /// Most influential features first.
        reasons: Vec<ReasonCode>,
    },
    /// The model could not be loaded or failed to run.
    Unavailable,
}

/// The engine's answer. `score` and `model_version` are `None` when no
/// usable score existed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Decision {
    pub verdict: Verdict,
    pub score: Option<f32>,
    /// At most three, rule reasons before model reasons.
    pub reasons: Vec<ReasonCode>,
    pub model_version: Option<String>,
    pub policy_version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyError {
    OutOfRange,
    Unordered,
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PolicyError::OutOfRange => "thresholds must be within 0..=1",
            PolicyError::Unordered => "review threshold must not exceed decline threshold",
        })
    }
}

impl std::error::Error for PolicyError {}

/// Score thresholds plus rule limits, versioned together.
/// Fields are private so a `Policy` that exists is always valid.
#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    version: String,
    review_at: f32,
    decline_at: f32,
    max_auto_approve: Cents,
}

impl Policy {
    pub fn new(
        version: impl Into<String>,
        review_at: f32,
        decline_at: f32,
        max_auto_approve: Cents,
    ) -> Result<Self, PolicyError> {
        let in_range = |t: f32| (0.0..=1.0).contains(&t);
        if !in_range(review_at) || !in_range(decline_at) {
            return Err(PolicyError::OutOfRange);
        }
        if review_at > decline_at {
            return Err(PolicyError::Unordered);
        }
        Ok(Self {
            version: version.into(),
            review_at,
            decline_at,
            max_auto_approve,
        })
    }

    pub fn version(&self) -> &str {
        &self.version
    }
    /// Scores at or above this go to review (unless they reach `decline_at`).
    pub fn review_at(&self) -> f32 {
        self.review_at
    }
    /// Scores at or above this are declined.
    pub fn decline_at(&self) -> f32 {
        self.decline_at
    }
    /// Amounts above this are never approved automatically.
    pub fn max_auto_approve(&self) -> Cents {
        self.max_auto_approve
    }
}
