//! POST /v1/decisions: request validation, features, model, decision.

use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use chrono::{NaiveDate, NaiveDateTime};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;
use verdict_core::features::{
    CardProfile, Category, FeatureError, GeoPoint, PastTxn, Transaction, compute,
};
use verdict_core::money::Cents;
use verdict_core::types::{Decision, DecisionInput, ModelOutcome};

use crate::AppState;
use crate::store::{NewDecision, Store, Stored};

/// One card can have thousands of past payments (up to ~4,400 in the data);
/// this bounds request size and work per request.
pub const MAX_HISTORY: usize = 5_000;
const MAX_TRANSACTION_ID: usize = 128;
const MAX_IDEMPOTENCY_KEY: usize = 255;
/// $10 billion. Keeps every amount inside Postgres `bigint` and far above
/// any real card payment.
pub const MAX_AMOUNT_CENTS: u64 = 1_000_000_000_000;
const REPLAYED: &str = "idempotent-replayed";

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

    fn bad_request(error: &'static str, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, error, message)
    }

    fn storage(e: crate::store::StoreError) -> Self {
        tracing::error!(event = "storage_failed", error = %e);
        // The decision is not returned: an unlogged decision must not reach
        // the client. Retrying with the same key is safe.
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "storage_unavailable",
            "decision log unavailable; retry with the same Idempotency-Key",
        )
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self)).into_response()
    }
}

impl From<BytesRejection> for ApiError {
    fn from(r: BytesRejection) -> Self {
        let code = if r.status() == StatusCode::PAYLOAD_TOO_LARGE {
            "payload_too_large"
        } else {
            "bad_request"
        };
        Self::new(r.status(), code, r.body_text())
    }
}

fn idempotency_key(headers: &HeaderMap) -> Result<String, ApiError> {
    let value = headers.get("idempotency-key").ok_or_else(|| {
        ApiError::bad_request(
            "missing_idempotency_key",
            "Idempotency-Key header is required",
        )
    })?;
    let key = value
        .to_str()
        .ok()
        .filter(|k| !k.is_empty() && k.len() <= MAX_IDEMPOTENCY_KEY)
        .ok_or_else(|| {
            ApiError::bad_request(
                "invalid_idempotency_key",
                format!(
                    "Idempotency-Key must be 1 to {MAX_IDEMPOTENCY_KEY} visible ASCII characters"
                ),
            )
        })?;
    Ok(key.to_owned())
}

fn is_json(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"))
}

/// Parses the body and returns the request plus the SHA-256 of its
/// canonical form. `serde_json::Value` keeps object keys sorted, so key
/// order and whitespace do not change the hash.
fn parse(body: &[u8]) -> Result<(DecisionRequest, [u8; 32]), ApiError> {
    let value: Value = serde_json::from_slice(body).map_err(|e| {
        ApiError::bad_request("malformed_json", format!("body is not valid JSON: {e}"))
    })?;
    let canonical = serde_json::to_vec(&value).expect("a Value always serialises");
    let hash: [u8; 32] = Sha256::digest(&canonical).into();
    let req = serde_json::from_value(value)
        .map_err(|e| ApiError::unprocessable("invalid_request", e.to_string()))?;
    Ok((req, hash))
}

/// The stored answer for `key`, or an error if the key was used for a
/// different request.
fn replay(stored: Stored, hash: &[u8; 32]) -> Result<Response, ApiError> {
    if stored.request_sha256 != hash {
        return Err(ApiError::unprocessable(
            "idempotency_key_reused",
            "this Idempotency-Key was already used for a different request",
        ));
    }
    let mut res = Json(stored.response).into_response();
    res.headers_mut()
        .insert(REPLAYED, HeaderValue::from_static("true"));
    Ok(res)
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
    if req.amount_cents == 0 || req.amount_cents > MAX_AMOUNT_CENTS {
        return Err(ApiError::unprocessable(
            "invalid_amount",
            format!("amount_cents must be between 1 and {MAX_AMOUNT_CENTS}"),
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
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let body = body?;
    let key = idempotency_key(&headers)?;
    if !is_json(&headers) {
        return Err(ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "Content-Type must be application/json",
        ));
    }
    let (req, hash) = parse(&body)?;
    validate(&req)?;

    // A retry of a request we already answered: no new decision.
    if let Some(store) = &state.store
        && let Some(stored) = store.find(&key).await.map_err(ApiError::storage)?
    {
        return replay(stored, &hash);
    }

    let started = Instant::now();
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
    let response = serde_json::to_value(DecisionResponse {
        decision_id,
        transaction_id: req.transaction_id.clone(),
        decision: decision.clone(),
        latency_us,
    })
    .expect("a decision always serialises");

    if let Some(store) = &state.store {
        let new = NewDecision {
            decision_id,
            idempotency_key: &key,
            request_sha256: &hash,
            transaction_id: &req.transaction_id,
            decision: &decision,
            amount: input.amount,
            latency_us,
            response: &response,
        };
        // A concurrent request with the same key won the insert: answer
        // with its decision so every caller sees the same one.
        if let Some(winner) = store.insert(&new).await.map_err(ApiError::storage)? {
            return replay(winner, &hash);
        }
    }

    // No request fields beyond ids: amounts, places and dates stay out of logs.
    tracing::info!(
        event = "decision",
        %decision_id,
        verdict = ?decision.verdict,
        latency_us,
    );
    Ok(Json(response).into_response())
}

pub(crate) type SharedStore = Option<Store>;
pub(crate) type SharedScorer = Option<Arc<crate::scorer::Scorer>>;
