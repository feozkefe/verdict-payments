//! POST /v1/decisions plumbing, with a stand-in decision function.
//! The real `verdict_core::decision::decide` is the owner's and has its own
//! tests; here we only check what reaches it and what comes back.

use std::path::PathBuf;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use verdict_api::scorer::Scorer;
use verdict_api::{AppState, router};
use verdict_core::money::Cents;
use verdict_core::types::{Decision, DecisionInput, ModelOutcome, Policy, ReasonCode, Verdict};

/// Echoes what it was given, so tests can see the inputs.
fn echo(input: &DecisionInput, model: &ModelOutcome, policy: &Policy) -> Decision {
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

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

fn policy() -> Policy {
    Policy::new("thresholds-test", 0.01, 0.94, Cents(500_000)).unwrap()
}

fn app_with_model() -> Router {
    let scorer = Scorer::load(&models_dir(), "lgbm-001").expect("scorer loads");
    router(AppState::new(Some(scorer), policy(), echo))
}

fn app_without_model() -> Router {
    router(AppState::new(None, policy(), echo))
}

fn request() -> Value {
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
fn suspicious_request() -> Value {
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

async fn post(app: Router, body: String) -> (StatusCode, Value) {
    let res = app
        .oneshot(
            Request::post("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn post_json(app: Router, body: &Value) -> (StatusCode, Value) {
    post(app, body.to_string()).await
}

// --- happy path ----------------------------------------------------------

#[tokio::test]
async fn returns_the_decision_with_ids_and_versions() {
    let (status, body) = post_json(app_with_model(), &request()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["verdict"], "APPROVE");
    assert_eq!(body["transaction_id"], "t-1");
    assert_eq!(body["model_version"], "lgbm-001");
    assert_eq!(body["policy_version"], "thresholds-test");
    assert!(uuid::Uuid::parse_str(body["decision_id"].as_str().unwrap()).is_ok());
    assert!(body["latency_us"].as_u64().is_some());
    let score = body["score"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&score));
}

#[tokio::test]
async fn score_is_the_model_score_of_the_rust_features() {
    use verdict_core::features::{CardProfile, GeoPoint, PastTxn, Transaction, compute};
    let at = |s: &str| chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S").unwrap();
    let features = compute(
        &Transaction {
            occurred_at: at("2020-07-01T14:05:00"),
            amount: Cents(4_250),
            category: verdict_core::features::Category::GroceryPos,
            merchant: GeoPoint {
                lat: 40.1,
                lon: -75.2,
            },
        },
        &CardProfile {
            holder_birth_date: chrono::NaiveDate::from_ymd_opt(1985, 3, 2).unwrap(),
            home: GeoPoint {
                lat: 40.0,
                lon: -75.0,
            },
            city_population: 25_000,
        },
        &[
            PastTxn {
                occurred_at: at("2020-06-30T09:00:00"),
                amount: Cents(3_100),
            },
            PastTxn {
                occurred_at: at("2020-06-28T18:30:00"),
                amount: Cents(5_600),
            },
        ],
    )
    .unwrap();
    let direct = Scorer::load(&models_dir(), "lgbm-001")
        .unwrap()
        .score(&features)
        .unwrap();

    let (_, body) = post_json(app_with_model(), &request()).await;
    assert!((body["score"].as_f64().unwrap() - f64::from(direct)).abs() < 1e-7);
}

#[tokio::test]
async fn suspicious_payment_scores_high_with_reasons() {
    let (status, body) = post_json(app_with_model(), &suspicious_request()).await;
    eprintln!("suspicious: {body}");
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["score"].as_f64().unwrap() > 0.5, "{body}");
    let reasons = body["reasons"].as_array().unwrap();
    assert!(!reasons.is_empty(), "{body}");
}

#[tokio::test]
async fn blocked_flag_reaches_the_decision_function() {
    let mut r = request();
    r["card"]["blocked"] = json!(true);
    let (_, body) = post_json(app_with_model(), &r).await;
    assert_eq!(body["verdict"], "DECLINE");
}

#[tokio::test]
async fn missing_model_is_reported_as_unavailable() {
    let (status, body) = post_json(app_without_model(), &request()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["verdict"], "REVIEW");
    assert_eq!(body["reasons"], json!(["MODEL_UNAVAILABLE"]));
    assert_eq!(body["score"], Value::Null);
}

// --- bad input -----------------------------------------------------------

async fn expect_error(body: &Value, status: StatusCode, code: &str) {
    let (got, resp) = post_json(app_without_model(), body).await;
    assert_eq!(got, status, "{resp}");
    assert_eq!(resp["error"], code, "{resp}");
    assert!(resp["message"].is_string());
}

#[tokio::test]
async fn unknown_category_is_rejected() {
    let mut r = request();
    r["category"] = json!("crypto");
    expect_error(&r, StatusCode::UNPROCESSABLE_ENTITY, "invalid_request").await;
}

#[tokio::test]
async fn missing_field_is_rejected() {
    let mut r = request();
    r.as_object_mut().unwrap().remove("amount_cents");
    expect_error(&r, StatusCode::UNPROCESSABLE_ENTITY, "invalid_request").await;
}

#[tokio::test]
async fn amount_must_be_positive_integer_cents() {
    for bad in [json!(0), json!(-5), json!(12.5), json!("12.50")] {
        let mut r = request();
        r["amount_cents"] = bad;
        let (status, _) = post_json(app_without_model(), &r).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
}

#[tokio::test]
async fn history_after_the_payment_is_rejected() {
    let mut r = request();
    r["history"][0]["occurred_at"] = json!("2020-07-02T00:00:00");
    expect_error(
        &r,
        StatusCode::UNPROCESSABLE_ENTITY,
        "history_after_transaction",
    )
    .await;
}

#[tokio::test]
async fn too_long_history_is_rejected() {
    let mut r = request();
    let entry = json!({ "occurred_at": "2020-06-01T00:00:00", "amount_cents": 1 });
    r["history"] = Value::Array(vec![entry; 5_001]);
    expect_error(&r, StatusCode::UNPROCESSABLE_ENTITY, "history_too_long").await;
}

#[tokio::test]
async fn coordinates_out_of_range_are_rejected() {
    let mut r = request();
    r["merchant"]["lat"] = json!(91.0);
    expect_error(&r, StatusCode::UNPROCESSABLE_ENTITY, "invalid_coordinates").await;
}

#[tokio::test]
async fn transaction_id_must_be_short_and_non_empty() {
    for bad in [String::new(), "x".repeat(129)] {
        let mut r = request();
        r["transaction_id"] = json!(bad);
        expect_error(
            &r,
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_transaction_id",
        )
        .await;
    }
}

#[tokio::test]
async fn malformed_json_is_a_400() {
    let (status, body) = post(app_without_model(), "{ not json".into()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "malformed_json");
}

#[tokio::test]
async fn oversized_body_is_a_413() {
    let (status, _) = post(app_without_model(), " ".repeat(600 * 1024)).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn get_is_not_allowed() {
    let res = app_without_model()
        .oneshot(Request::get("/v1/decisions").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::METHOD_NOT_ALLOWED);
}
