//! The demo page (web/) is served by the API, and its scenarios still tell
//! the story they were written for under the current model and policy.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use common::*;
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

fn repo(path: &str) -> String {
    std::fs::read_to_string(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

async fn get(path: &str) -> (StatusCode, axum::http::HeaderMap, String) {
    let res = app_without_model()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = res.status();
    let headers = res.headers().clone();
    let body = res.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(body.to_vec()).unwrap())
}

#[tokio::test]
async fn page_and_assets_are_served_with_their_types() {
    for (path, file, ctype) in [
        ("/", "web/index.html", "text/html; charset=utf-8"),
        ("/style.css", "web/style.css", "text/css; charset=utf-8"),
        ("/app.js", "web/app.js", "text/javascript; charset=utf-8"),
        ("/scenarios.json", "web/scenarios.json", "application/json"),
        ("/tradeoff.json", "web/tradeoff.json", "application/json"),
    ] {
        let (status, headers, body) = get(path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(headers[header::CONTENT_TYPE], ctype, "{path}");
        assert_eq!(body, repo(file), "{path} serves the file in web/");
        assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff", "{path}");
    }
}

#[tokio::test]
async fn page_has_a_strict_content_security_policy() {
    let (_, headers, _) = get("/").await;
    let csp = headers[header::CONTENT_SECURITY_POLICY].to_str().unwrap();
    for directive in [
        "default-src 'self'",
        "script-src 'self'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
    ] {
        assert!(csp.contains(directive), "{csp} lacks {directive}");
    }
    assert!(
        !csp.contains("unsafe-inline") && !csp.contains("unsafe-eval"),
        "{csp}"
    );
    assert_eq!(headers[header::REFERRER_POLICY], "no-referrer");
}

#[tokio::test]
async fn page_loads_nothing_from_other_origins() {
    let html = repo("web/index.html");
    for needle in [
        "<script src=\"http",
        "href=\"http://",
        "<link rel=\"stylesheet\" href=\"http",
        "<style",
        "onclick=",
    ] {
        assert!(!html.contains(needle), "index.html contains {needle}");
    }
    assert!(
        !repo("web/app.js").contains("innerHTML"),
        "app.js must not use innerHTML"
    );
}

#[tokio::test]
async fn scenarios_match_the_live_policy_file() {
    let s: Value = serde_json::from_str(&repo("web/scenarios.json")).unwrap();
    let p: Value = serde_json::from_str(&repo("models/thresholds-001.json")).unwrap();
    assert_eq!(s["policy_version"], p["policy_version"]);
    assert_eq!(s["review_at"], p["review_at"]);
    assert_eq!(s["decline_at"], p["decline_at"]);
    let t: Value = serde_json::from_str(&repo("web/tradeoff.json")).unwrap();
    assert_eq!(t["decline_at"], p["decline_at"]);
}

#[tokio::test]
async fn every_scenario_lands_in_its_band_in_rust() {
    let s: Value = serde_json::from_str(&repo("web/scenarios.json")).unwrap();
    let (review_at, decline_at) = (
        s["review_at"].as_f64().unwrap(),
        s["decline_at"].as_f64().unwrap(),
    );
    let scenarios = s["scenarios"].as_array().unwrap();
    assert_eq!(scenarios.len(), 20);
    for sc in scenarios {
        let id = sc["id"].as_str().unwrap();
        let (status, body) = post_json(app_with_model(), &sc["request"]).await;
        assert_eq!(status, StatusCode::OK, "{id}: {body}");
        let score = body["score"].as_f64().unwrap();
        let python = sc["python_score"].as_f64().unwrap();
        assert!(
            (score - python).abs() < 1e-5,
            "{id}: rust {score} python {python}"
        );
        if sc["rule"].is_null() {
            let band = if score >= decline_at {
                "DECLINE"
            } else if score >= review_at {
                "REVIEW"
            } else {
                "APPROVE"
            };
            assert_eq!(band, sc["expect"], "{id}: score {score}");
        } else {
            assert_eq!(sc["rule"], "blocked_card");
            assert_eq!(sc["request"]["card"]["blocked"], true, "{id}");
        }
    }
}

fn scenario(id: &str) -> Value {
    let s: Value = serde_json::from_str(&repo("web/scenarios.json")).unwrap();
    s["scenarios"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["id"] == id)
        .unwrap()["request"]
        .clone()
}

#[tokio::test]
async fn reasons_never_contradict_the_payment() {
    // The previous payment was ~30 hours earlier: a long gap, so "very soon
    // after the previous payment" would be false even if the gap moved the score.
    let (_, body) = post_json(app_with_model(), &scenario("late-night-online")).await;
    let reasons = body["reasons"].as_array().unwrap();
    assert!(!reasons.contains(&Value::from("RAPID_REPEAT")), "{body}");
    assert!(reasons.contains(&Value::from("AMOUNT_HIGH")), "{body}");
}

#[tokio::test]
async fn negligible_scores_have_no_reasons() {
    for id in ["weekly-groceries", "gas-morning", "cinema"] {
        let (_, body) = post_json(app_with_model(), &scenario(id)).await;
        assert!(body["score"].as_f64().unwrap() < 0.001, "{id}");
        assert_eq!(body["reasons"], serde_json::json!([]), "{id}: {body}");
    }
}
