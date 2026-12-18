//! HTTP layer: routing, request limits and wiring to the decision engine.

pub mod model;

use axum::{Json, Router, routing::get};
use serde::Serialize;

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

/// Builds the application router. Kept separate from `main` so tests can
/// drive it in-process without opening a socket.
pub fn app() -> Router {
    Router::new().route("/health", get(health))
}
