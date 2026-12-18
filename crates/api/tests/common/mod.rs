//! Helpers shared by the HTTP tests.
#![allow(dead_code)]

use std::path::PathBuf;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use verdict_api::scorer::Scorer;
use verdict_api::{AppState, router};
use verdict_core::money::Cents;
use verdict_core::types::{Decision, DecisionInput, ModelOutcome, Policy, ReasonCode, Verdict};

/// Echoes what it was given, so tests can see the inputs.
pub fn echo(input: &DecisionInput, model: &ModelOutcome, policy: &Policy) -> Decision {
    match model {
        ModelOutcome::Scored {
            score,
            model_version,
            reasons,
        } => Decision {
            verdict: if input.card_blocked {
                Verdict::Decline
            } else {
                Verdict::Approve
            },
            score: Some(*score),
            reasons: reasons.clone(),
            model_version: Some(model_version.clone()),
            policy_version: policy.version().to_owned(),
        },
        ModelOutcome::Unavailable => Decision {
            verdict: Verdict::Review,
            score: None,
            reasons: vec![ReasonCode::ModelUnavailable],
            model_version: None,
            policy_version: policy.version().to_owned(),
        },
    }
}

pub fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

pub fn policy() -> Policy {
    Policy::new("thresholds-test", 0.01, 0.94, Cents(500_000)).unwrap()
}

pub fn app_with_model() -> Router {
    let scorer = Scorer::load(&models_dir(), "lgbm-001").expect("scorer loads");
    router(AppState::new(Some(scorer), policy(), echo))
}

pub fn app_without_model() -> Router {
    router(AppState::new(None, policy(), echo))
}

pub fn request() -> Value {
    json!({
        "transaction_id": "t-1",
        "amount_cents": 4_250,
        "category": "grocery_pos",
        "occurred_at": "2020-07-01T14:05:00",
        "merchant": { "lat": 40.1, "lon": -75.2 },
        "card": {
            "blocked": false,
            "holder_birth_date": "1985-03-02",
            "home": { "lat": 40.0, "lon": -75.0 },
            "city_population": 25_000
        },
        "history": [
            { "occurred_at": "2020-06-30T09:00:00", "amount_cents": 3_100 },
            { "occurred_at": "2020-06-28T18:30:00", "amount_cents": 5_600 }
        ]
    })
}

/// Night, online shopping, far above the card's usual amount, after a burst.
pub fn suspicious_request() -> Value {
    let mut r = request();
    r["amount_cents"] = json!(98_000);
    r["category"] = json!("shopping_net");
    r["occurred_at"] = json!("2020-07-01T23:40:00");
    r["history"] = json!([
        { "occurred_at": "2020-07-01T23:10:00", "amount_cents": 91_000 },
        { "occurred_at": "2020-07-01T22:55:00", "amount_cents": 87_000 },
        { "occurred_at": "2020-06-20T12:00:00", "amount_cents": 2_000 }
    ]);
    r
}

pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Value,
}

/// POSTs to /v1/decisions with JSON content type and, if given, an
/// Idempotency-Key header.
pub async fn send(app: Router, body: String, key: Option<&str>) -> Reply {
    let mut req = Request::post("/v1/decisions").header("content-type", "application/json");
    if let Some(k) = key {
        req = req.header("idempotency-key", k);
    }
    let res = app
        .oneshot(req.body(Body::from(body)).unwrap())
        .await
        .unwrap();
    let status = res.status();
    let headers = res.headers().clone();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    Reply {
        status,
        headers,
        body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    }
}

/// A fresh idempotency key per call.
pub fn new_key() -> String {
    uuid::Uuid::now_v7().to_string()
}

pub async fn post(app: Router, body: String) -> (StatusCode, Value) {
    let r = send(app, body, Some(&new_key())).await;
    (r.status, r.body)
}

pub async fn post_json(app: Router, body: &Value) -> (StatusCode, Value) {
    post(app, body.to_string()).await
}
