//! Fraud score plus reason codes.
//!
//! Reasons are approximate (plan, section 4): each feature group is replaced
//! by its typical training value, one group at a time, and the drop in score
//! is measured. Groups whose replacement lowers the score are reasons, the
//! largest drop first. All variants run in one model call.

use std::path::Path;

use serde::Deserialize;
use verdict_core::features::{FEATURE_NAMES, N_FEATURES};
use verdict_core::types::ReasonCode;

use crate::model::{FraudModel, ModelError};

/// Feature indices (see `FEATURE_NAMES`) behind each reason code.
/// `day_of_week` and `log_city_pop` have no code: neither is something an
/// analyst could act on.
const GROUPS: [(ReasonCode, &[usize]); 10] = [
    (ReasonCode::AmountHigh, &[0]),
    (ReasonCode::NightTime, &[1, 2]),
    (ReasonCode::CustomerAge, &[4]),
    (ReasonCode::FarFromHome, &[6]),
    (ReasonCode::HighVelocity1h, &[7, 8]),
    (ReasonCode::HighVelocity24h, &[9]),
    (ReasonCode::HighSpend24h, &[10]),
    (ReasonCode::AmountAboveCustomerNorm, &[11]),
    (ReasonCode::RapidRepeat, &[12]),
    (
        ReasonCode::RiskyCategory,
        &[13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    ),
];

#[derive(Deserialize)]
struct TypicalFile {
    features: Vec<String>,
    values: Vec<f32>,
}

pub struct Scorer {
    model: FraudModel,
    typical: [f32; N_FEATURES],
}

impl Scorer {
    /// Loads `<version>.onnx`, `<version>.json` and `<version>.typical.json`.
    pub fn load(dir: &Path, version: &str) -> Result<Self, ModelError> {
        let model = FraudModel::load(dir, version)?;
        if model.features() != FEATURE_NAMES {
            return Err(ModelError::FeatureMismatch("model metadata"));
        }
        let path = dir.join(format!("{version}.typical.json"));
        let file: TypicalFile = std::fs::read_to_string(&path)
            .map_err(Into::into)
            .and_then(|t| serde_json::from_str(&t).map_err(Into::into))
            .map_err(|source| ModelError::Metadata {
                path: path.display().to_string(),
                source,
            })?;
        if file.features != FEATURE_NAMES {
            return Err(ModelError::FeatureMismatch("typical values"));
        }
        let typical = file
            .values
            .try_into()
            .map_err(|_| ModelError::FeatureMismatch("typical values"))?;
        Ok(Self { model, typical })
    }

    pub fn version(&self) -> &str {
        self.model.version()
    }

    /// The training-typical feature vector.
    pub fn typical(&self) -> [f32; N_FEATURES] {
        self.typical
    }

    pub fn score(&self, features: &[f32; N_FEATURES]) -> Result<f32, ModelError> {
        self.model.score(features)
    }

    pub fn score_and_explain(
        &self,
        features: &[f32; N_FEATURES],
    ) -> Result<(f32, Vec<ReasonCode>), ModelError> {
        let mut rows = Vec::with_capacity(GROUPS.len() + 1);
        rows.push(*features);
        for (_, idx) in GROUPS {
            let mut r = *features;
            for &i in idx {
                r[i] = self.typical[i];
            }
            rows.push(r);
        }
        let scores = self.model.score_batch(&rows)?;
        let base = scores[0];
        let mut drops: Vec<(ReasonCode, f32)> = GROUPS
            .iter()
            .zip(&scores[1..])
            .map(|((code, _), s)| (*code, base - s))
            .filter(|(_, d)| *d > 0.0)
            .collect();
        // Stable sort: equal drops keep the GROUPS order, so output is deterministic.
        drops.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok((base, drops.into_iter().map(|(c, _)| c).collect()))
    }
}
