//! Fraud score plus reason codes.
//!
//! Reasons are approximate (plan, section 4): each feature group is replaced
//! by its typical training value, one group at a time, and the drop in score
//! is measured. A group is a reason when its replacement lowers the score by
//! at least `MIN_DROP` and its label is true of the payment (`Direction`);
//! largest drop first. All variants run in one model call.

use std::path::Path;

use serde::Deserialize;
use verdict_core::features::{FEATURE_NAMES, N_FEATURES};
use verdict_core::types::ReasonCode;

use crate::model::{FraudModel, ModelError};

/// Score drops below this are noise, not reasons (0.1 percentage points).
const MIN_DROP: f32 = 0.001;

/// When a reason code may be shown: its label must describe the payment.
/// "Very soon after the previous payment" is wrong for a long gap, even if a
/// long gap is what moved the score.
#[derive(Clone, Copy)]
enum Direction {
    /// The feature at this index is above its typical value.
    Higher(usize),
    /// The feature at this index is below its typical value.
    Lower(usize),
    /// The 0/1 feature at this index is set.
    Set(usize),
    /// Any of the features at these indices is above typical.
    AnyHigher(&'static [usize]),
    /// The label is neutral ("age pattern", "merchant type").
    Any,
}

impl Direction {
    fn holds(self, f: &[f32; N_FEATURES], typical: &[f32; N_FEATURES]) -> bool {
        match self {
            Direction::Higher(i) => f[i] > typical[i],
            Direction::Lower(i) => f[i] < typical[i],
            Direction::Set(i) => f[i] == 1.0,
            Direction::AnyHigher(idx) => idx.iter().any(|&i| f[i] > typical[i]),
            Direction::Any => true,
        }
    }
}

const CATEGORY_INDICES: &[usize] = &[13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26];

/// Feature indices (see `FEATURE_NAMES`) behind each reason code, and when
/// the code's label is true. `day_of_week` and `log_city_pop` have no code:
/// neither is something an analyst could act on.
const GROUPS: [(ReasonCode, &[usize], Direction); 10] = [
    (ReasonCode::AmountHigh, &[0], Direction::Higher(0)),
    (ReasonCode::NightTime, &[1, 2], Direction::Set(2)),
    (ReasonCode::CustomerAge, &[4], Direction::Any),
    (ReasonCode::FarFromHome, &[6], Direction::Higher(6)),
    (
        ReasonCode::HighVelocity1h,
        &[7, 8],
        Direction::AnyHigher(&[7, 8]),
    ),
    (ReasonCode::HighVelocity24h, &[9], Direction::Higher(9)),
    (ReasonCode::HighSpend24h, &[10], Direction::Higher(10)),
    (
        ReasonCode::AmountAboveCustomerNorm,
        &[11],
        Direction::Higher(11),
    ),
    (ReasonCode::RapidRepeat, &[12], Direction::Lower(12)),
    (ReasonCode::RiskyCategory, CATEGORY_INDICES, Direction::Any),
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
        for (_, idx, _) in GROUPS {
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
            .filter(|((_, _, dir), _)| dir.holds(features, &self.typical))
            .map(|((code, _, _), s)| (*code, base - s))
            .filter(|(_, d)| *d >= MIN_DROP)
            .collect();
        // Stable sort: equal drops keep the GROUPS order, so output is deterministic.
        drops.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok((base, drops.into_iter().map(|(c, _)| c).collect()))
    }
}
