//! Decision log and idempotency against a real Postgres.
//! Needs DATABASE_URL (any database on the server; sqlx::test creates a
//! fresh one per test and applies ./migrations).

mod common;

use axum::Router;
use axum::http::StatusCode;
use common::*;
use serde_json::json;
use sqlx::{PgPool, Row};
use verdict_api::store::Store;
use verdict_api::{AppState, router};

fn app(pool: &PgPool) -> Router {
    router(AppState::new(None, policy(), echo).with_store(Store::new(pool.clone())))
}

fn app_scored(pool: &PgPool) -> Router {
    let scorer = verdict_api::scorer::Scorer::load(&models_dir(), "lgbm-001").unwrap();
    router(AppState::new(Some(scorer), policy(), echo).with_store(Store::new(pool.clone())))
}

async fn rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT count(*) FROM decisions")
        .fetch_one(pool)
        .await
        .unwrap()
}

// --- the log -------------------------------------------------------------

#[sqlx::test]
async fn decision_is_logged_with_its_fields(pool: PgPool) {
    let r = send(app_scored(&pool), request().to_string(), Some("key-1")).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);

    let row = sqlx::query(
        "SELECT decision_id, idempotency_key, transaction_id, verdict, score, reasons,
                model_version, policy_version, amount_cents, latency_us, response
         FROM decisions",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let id: uuid::Uuid = row.get("decision_id");
    assert_eq!(id.to_string(), r.body["decision_id"]);
    assert_eq!(row.get::<String, _>("idempotency_key"), "key-1");
    assert_eq!(row.get::<String, _>("transaction_id"), "t-1");
    assert_eq!(row.get::<String, _>("verdict"), "APPROVE");
    let score: f32 = row.get("score");
    assert_eq!(f64::from(score), r.body["score"].as_f64().unwrap());
    let reasons: Vec<String> = row.get("reasons");
    assert_eq!(json!(reasons), r.body["reasons"]);
    assert_eq!(row.get::<String, _>("model_version"), "lgbm-001");
    assert_eq!(row.get::<String, _>("policy_version"), "thresholds-test");
    assert_eq!(row.get::<i64, _>("amount_cents"), 4_250);
    assert_eq!(
        row.get::<i64, _>("latency_us"),
        r.body["latency_us"].as_i64().unwrap()
    );
    assert_eq!(row.get::<serde_json::Value, _>("response"), r.body);
}

#[sqlx::test]
async fn model_unavailable_is_logged_with_null_score(pool: PgPool) {
    let r = send(app(&pool), request().to_string(), Some("key-1")).await;
    assert_eq!(r.status, StatusCode::OK);
    let (verdict, score): (String, Option<f32>) =
        sqlx::query_as("SELECT verdict, score FROM decisions")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(verdict, "REVIEW");
    assert_eq!(score, None);
}

#[sqlx::test]
async fn log_is_append_only(pool: PgPool) {
    send(app(&pool), request().to_string(), Some("key-1")).await;
    for sql in [
        "UPDATE decisions SET verdict = 'APPROVE'",
        "DELETE FROM decisions",
        "TRUNCATE decisions",
    ] {
        let err = sqlx::query(sql).execute(&pool).await.unwrap_err();
        assert!(err.to_string().contains("append-only"), "{sql}: {err}");
    }
    assert_eq!(rows(&pool).await, 1);
}

#[sqlx::test]
async fn rejected_requests_are_not_logged(pool: PgPool) {
    let mut bad = request();
    bad["amount_cents"] = json!(0);
    let r = send(app(&pool), bad.to_string(), Some("key-1")).await;
    assert_eq!(r.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(rows(&pool).await, 0);
}

// --- idempotency ---------------------------------------------------------

#[sqlx::test]
async fn same_key_same_body_replays_the_stored_decision(pool: PgPool) {
    let first = send(app_scored(&pool), request().to_string(), Some("key-1")).await;
    let again = send(app_scored(&pool), request().to_string(), Some("key-1")).await;
    assert_eq!(again.status, StatusCode::OK);
    assert_eq!(again.body, first.body, "byte-for-byte the first answer");
    assert_eq!(again.headers["idempotent-replayed"], "true");
    assert!(first.headers.get("idempotent-replayed").is_none());
    assert_eq!(rows(&pool).await, 1);
}

#[sqlx::test]
async fn key_order_and_whitespace_do_not_change_the_request(pool: PgPool) {
    let first = send(app(&pool), request().to_string(), Some("key-1")).await;
    let pretty = serde_json::to_string_pretty(&request()).unwrap();
    // serde_json::Value keeps keys sorted; reverse the top-level order by hand.
    let reordered = format!(
        "{{\"history\": {}, \"card\": {}, \"transaction_id\": \"t-1\", \"amount_cents\": 4250,
          \"category\": \"grocery_pos\", \"occurred_at\": \"2020-07-01T14:05:00\",
          \"merchant\": {}}}",
        request()["history"],
        request()["card"],
        request()["merchant"]
    );
    for body in [pretty, reordered] {
        let r = send(app(&pool), body, Some("key-1")).await;
        assert_eq!(r.status, StatusCode::OK, "{}", r.body);
        assert_eq!(r.body["decision_id"], first.body["decision_id"]);
    }
    assert_eq!(rows(&pool).await, 1);
}

#[sqlx::test]
async fn same_key_different_body_is_refused(pool: PgPool) {
    send(app(&pool), request().to_string(), Some("key-1")).await;
    let mut other = request();
    other["amount_cents"] = json!(9_999);
    let r = send(app(&pool), other.to_string(), Some("key-1")).await;
    assert_eq!(r.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(r.body["error"], "idempotency_key_reused");
    assert_eq!(rows(&pool).await, 1);
}

#[sqlx::test]
async fn different_keys_make_different_decisions(pool: PgPool) {
    let a = send(app(&pool), request().to_string(), Some("key-1")).await;
    let b = send(app(&pool), request().to_string(), Some("key-2")).await;
    assert_ne!(a.body["decision_id"], b.body["decision_id"]);
    assert_eq!(rows(&pool).await, 2);
}

#[sqlx::test]
async fn concurrent_requests_with_one_key_share_one_decision(pool: PgPool) {
    let tasks: Vec<_> = (0..16)
        .map(|_| {
            let app = app(&pool);
            tokio::spawn(async move { send(app, request().to_string(), Some("key-1")).await })
        })
        .collect();
    let mut ids = Vec::new();
    for t in tasks {
        let r = t.await.unwrap();
        assert_eq!(r.status, StatusCode::OK, "{}", r.body);
        ids.push(r.body["decision_id"].clone());
    }
    ids.dedup();
    assert_eq!(ids.len(), 1, "{ids:?}");
    assert_eq!(rows(&pool).await, 1);
}

#[sqlx::test]
async fn unreachable_database_is_a_503_without_a_decision(pool: PgPool) {
    let app = app(&pool);
    pool.close().await;
    let r = send(app, request().to_string(), Some("key-1")).await;
    assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.body["error"], "storage_unavailable");
    assert!(r.body.get("verdict").is_none());
}
