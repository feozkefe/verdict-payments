//! POST /v1/decisions: request validation, features, model, decision.

use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use chrono::{NaiveDate, NaiveDateTime};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use verdict_core::features::{
    CardProfile, Category, FeatureError, GeoPoint, PastTxn, Transaction, compute,
};
use verdict_core::money::Cents;
use verdict_core::types::{Decision, DecisionInput, ModelOutcome};

use crate::AppState;

/// One card can have thousands of past payments (up to ~4,400 in the data);
/// this bounds request size and work per request.
pub const MAX_HISTORY: usize = 5_000;
const MAX_TRANSACTION_ID: usize = 128;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DecisionRequest {
    transaction_id: String,
    amount_cents: u64,
    category: Category,
    /// Merchant local time, as in the training data.
    occurred_at: NaiveDateTime,
    merchant: GeoPoint,
    card: CardRequest,
    #[serde(default)]
    history: Vec<PastTxn>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CardRequest {
    blocked: bool,
    holder_birth_date: NaiveDate,
    home: GeoPoint,
    city_population: u64,
}

#[derive(Serialize)]
pub(crate) struct DecisionResponse {
    decision_id: Uuid,
    transaction_id: String,
    #[serde(flatten)]
    decision: Decision,
    /// Time spent from parsed request to decision, in microseconds.
    latency_us: u64,
}

#[derive(Debug, Serialize)]
pub(crate) struct ApiError {
    #[serde(skip)]
    status: StatusCode,
    error: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, error: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            error,
            message: message.into(),
        }
    }

    fn unprocessable(error: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, error, message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self)).into_response()
    }
}

impl From<JsonRejection> for ApiError {
    fn from(r: JsonRejection) -> Self {
        let code = match &r {
            JsonRejection::JsonDataError(_) => "invalid_request",
            JsonRejection::JsonSyntaxError(_) => "malformed_json",
            JsonRejection::MissingJsonContentType(_) => "unsupported_media_type",
            _ if r.status() == StatusCode::PAYLOAD_TOO_LARGE => "payload_too_large",
            _ => "bad_request",
        };
        // body_text() names the field and the problem, never echoes values.
        Self::new(r.status(), code, r.body_text())
    }
}

fn valid_point(p: GeoPoint) -> bool {
    p.lat.is_finite()
        && p.lon.is_finite()
        && (-90.0..=90.0).contains(&p.lat)
        && (-180.0..=180.0).contains(&p.lon)
}

fn validate(req: &DecisionRequest) -> Result<(), ApiError> {
    if req.transaction_id.is_empty() || req.transaction_id.len() > MAX_TRANSACTION_ID {
        return Err(ApiError::unprocessable(
            "invalid_transaction_id",
            format!("transaction_id must be 1 to {MAX_TRANSACTION_ID} bytes"),
        ));
    }
    if req.amount_cents == 0 {
        return Err(ApiError::unprocessable(
            "invalid_amount",
            "amount_cents must be positive",
        ));
    }
    if !valid_point(req.merchant) || !valid_point(req.card.home) {
        return Err(ApiError::unprocessable(
            "invalid_coordinates",
            "lat must be within -90..90 and lon within -180..180",
        ));
    }
    if req.history.len() > MAX_HISTORY {
        return Err(ApiError::unprocessable(
            "history_too_long",
            format!("at most {MAX_HISTORY} history entries"),
        ));
    }
    Ok(())
}

pub(crate) async fn create_decision(
    State(state): State<AppState>,
    body: Result<Json<DecisionRequest>, JsonRejection>,
) -> Result<Json<DecisionResponse>, ApiError> {
    let Json(req) = body?;
    let started = Instant::now();
    validate(&req)?;

    let txn = Transaction {
        occurred_at: req.occurred_at,
        amount: Cents(req.amount_cents),
        category: req.category,
        merchant: req.merchant,
    };
    let card = CardProfile {
        holder_birth_date: req.card.holder_birth_date,
        home: req.card.home,
        city_population: req.card.city_population,
    };
    let features = compute(&txn, &card, &req.history).map_err(|e| {
        let code = match e {
            FeatureError::HistoryAfterTransaction => "history_after_transaction",
            FeatureError::BirthDateAfterTransaction => "birth_date_after_transaction",
        };
        ApiError::unprocessable(code, e.to_string())
    })?;

    let outcome = match state.scorer.as_deref() {
        None => ModelOutcome::Unavailable,
        Some(scorer) => match scorer.score_and_explain(&features) {
            Ok((score, reasons)) => ModelOutcome::Scored {
                score,
                model_version: scorer.version().to_owned(),
                reasons,
            },
            Err(e) => {
                tracing::error!(event = "model_failed", error = %e);
                ModelOutcome::Unavailable
            }
        },
    };

    let input = DecisionInput {
        amount: txn.amount,
        card_blocked: req.card.blocked,
    };
    let decision = (state.decider)(&input, &outcome, &state.policy);
    let latency_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let decision_id = Uuid::now_v7();
    // No request fields beyond ids: amounts, places and dates stay out of logs.
    tracing::info!(
        event = "decision",
        %decision_id,
        verdict = ?decision.verdict,
        latency_us,
    );
    Ok(Json(DecisionResponse {
        decision_id,
        transaction_id: req.transaction_id,
        decision,
        latency_us,
    }))
}

pub(crate) type SharedScorer = Option<Arc<crate::scorer::Scorer>>;
