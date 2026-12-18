//! Reads a policy file (`models/thresholds-*.json`) into a validated `Policy`.

use std::path::Path;

use serde::Deserialize;
use verdict_core::money::Cents;
use verdict_core::types::{Policy, PolicyError};

#[derive(Debug, thiserror::Error)]
pub enum PolicyLoadError {
    #[error("cannot read policy file: {0}")]
    Io(#[from] std::io::Error),
    #[error("policy file is not valid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("policy values are not valid: {0}")]
    Invalid(#[from] PolicyError),
}

/// Fields the service uses; anything else in the file (costs, notes) is
/// documentation and ignored here.
#[derive(Deserialize)]
struct PolicyFile {
    policy_version: String,
    review_at: f32,
    decline_at: f32,
    max_auto_approve_cents: u64,
}

pub fn parse_policy(text: &str) -> Result<Policy, PolicyLoadError> {
    let f: PolicyFile = serde_json::from_str(text)?;
    Ok(Policy::new(
        f.policy_version,
        f.review_at,
        f.decline_at,
        Cents(f.max_auto_approve_cents),
    )?)
}

pub fn load_policy(path: &Path) -> Result<Policy, PolicyLoadError> {
    parse_policy(&std::fs::read_to_string(path)?)
}
