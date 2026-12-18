//! HTTP layer: routing, request limits and wiring to the decision engine.

pub mod decisions;
pub mod model;
pub mod policy;
pub mod scorer;
pub mod store;
pub mod web;

use std::sync::Arc;

use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use verdict_core::types::{Decision, DecisionInput, ModelOutcome, Policy};

use crate::scorer::Scorer;

/// Request bodies above this are refused with 413. A full 5,000-entry
/// history is about 300 KiB.
pub const MAX_BODY_BYTES: usize = 512 * 1024;

/// The decision function. In production this is
/// `verdict_core::decision::decide`; tests pass their own.
pub type Decider = fn(&DecisionInput, &ModelOutcome, &Policy) -> Decision;

/// Shared, read-only state. Cloning is cheap: only reference counts change.
#[derive(Clone)]
pub struct AppState {
    scorer: decisions::SharedScorer,
    store: decisions::SharedStore,
    policy: Arc<Policy>,
    decider: Decider,
}

impl AppState {
    /// `scorer` is `None` when the model failed to load; decisions then get
    /// `ModelOutcome::Unavailable`, never an automatic approval.
    pub fn new(scorer: Option<Scorer>, policy: Policy, decider: Decider) -> Self {
        Self {
            scorer: scorer.map(Arc::new),
            store: None,
            policy: Arc::new(policy),
            decider,
        }
    }

    /// Log decisions to Postgres and enforce idempotency across requests.
    /// Without a store, decisions are computed but not kept.
    pub fn with_store(mut self, store: store::Store) -> Self {
        self.store = Some(store);
        self
    }
}

#[derive(Serialize)]
struct Health {
    status: &'static str,
    version: &'static str,
}

async fn health() -> Json<Health> {
    Json(Health {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
    })
}

/// Health only. Used by `main` until the decision function exists.
pub fn app() -> Router {
    Router::new().route("/health", get(health))
}

/// The full API.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/decisions", post(decisions::create_decision))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .merge(web::routes())
        .with_state(state)
}
