use std::net::SocketAddr;
use std::path::PathBuf;

use tracing_subscriber::{EnvFilter, fmt};
use verdict_api::policy::load_policy;
use verdict_api::scorer::Scorer;
use verdict_api::store::Store;
use verdict_api::{AppState, router};

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

/// Builds the app from the environment.
/// - Model missing or broken: keep serving; every decision becomes REVIEW.
/// - Policy missing or invalid: refuse to start (no thresholds, no decisions).
/// - DATABASE_URL set but unreachable: refuse to start (the platform restarts us).
/// - DATABASE_URL unset: run without a decision log (local development only).
async fn build_state() -> Result<AppState, Box<dyn std::error::Error>> {
    let model_dir = PathBuf::from(env_or("MODEL_DIR", "models"));
    let model_version = env_or("MODEL_VERSION", "lgbm-001");
    let policy_path = PathBuf::from(env_or("POLICY_PATH", "models/thresholds-001.json"));

    let policy = load_policy(&policy_path)?;
    let scorer = match Scorer::load(&model_dir, &model_version) {
        Ok(s) => {
            tracing::info!(event = "model_loaded", model_version = s.version());
            Some(s)
        }
        Err(e) => {
            tracing::error!(event = "model_load_failed", error = %e, "every decision will be REVIEW");
            None
        }
    };
    tracing::info!(event = "policy_loaded", policy_version = policy.version());

    let mut state = AppState::new(scorer, policy, verdict_core::decision::decide);
    match std::env::var("DATABASE_URL") {
        Ok(url) => {
            let store = Store::connect(&url).await?;
            store.migrate().await?;
            tracing::info!(event = "decision_log_ready");
            state = state.with_store(store);
        }
        Err(_) => tracing::warn!(
            event = "no_decision_log",
            "DATABASE_URL is not set: decisions are not recorded and idempotency is per request only"
        ),
    }
    Ok(state)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    fmt()
        .json()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    // Railway injects PORT; default to 8080 for local runs.
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));

    let state = build_state().await.inspect_err(|e| {
        tracing::error!(event = "startup_failed", error = %e);
    })?;

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(event = "server_started", %addr);

    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = terminate => {} }
    tracing::info!(event = "shutdown");
}
