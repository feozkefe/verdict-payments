//! The fraud model: an ONNX file exported by `training/verdict_train/export.py`
//! plus its metadata (version, feature order), run through ONNX Runtime.
//!
//! The model only produces a fraud probability. Turning that into
//! APPROVE / REVIEW / DECLINE is the decision engine's job (`verdict-core`).

use std::path::Path;
use std::sync::Mutex;

use ndarray::Array2;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::Deserialize;

const PROBABILITIES: &str = "probabilities";

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("cannot read model metadata {path}: {source}")]
    Metadata {
        path: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("expected {expected} features, got {got}")]
    FeatureCount { expected: usize, got: usize },
    #[error("onnx runtime: {0}")]
    Runtime(#[from] ort::Error),
    #[error("model output has unexpected shape {0:?}")]
    OutputShape(Vec<usize>),
}

#[derive(Deserialize)]
struct Metadata {
    model_version: String,
    input_name: String,
    features: Vec<String>,
}

pub struct FraudModel {
    // Field order matters: fields drop top to bottom, and the session must go
    // before the environment it was created in.
    session: Mutex<Session>,
    _env: Environment,
    meta: Metadata,
}

impl FraudModel {
    /// Loads `<dir>/<version>.onnx` and `<dir>/<version>.json`.
    pub fn load(dir: &Path, version: &str) -> Result<Self, ModelError> {
        let meta_path = dir.join(format!("{version}.json"));
        let meta: Metadata = std::fs::read_to_string(&meta_path)
            .map_err(Into::into)
            .and_then(|text| serde_json::from_str(&text).map_err(Into::into))
            .map_err(|source| ModelError::Metadata {
                path: meta_path.display().to_string(),
                source,
            })?;

        let env = ort::init().with_name("verdict").build()?;
        // One intra-op thread: a single row through ~650 small trees takes
        // microseconds, and threads would only add hand-off cost (ADR-0001).
        let session = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::from)?
            .with_intra_threads(1)
            .map_err(ort::Error::from)?
            .commit_from_file(dir.join(format!("{version}.onnx")))?;
        Ok(Self {
            session: Mutex::new(session),
            _env: env,
            meta,
        })
    }

    pub fn version(&self) -> &str {
        &self.meta.model_version
    }

    /// Feature names in the order `score` expects them.
    pub fn features(&self) -> &[String] {
        &self.meta.features
    }

    /// Fraud probability for one transaction's feature vector.
    pub fn score(&self, features: &[f32]) -> Result<f32, ModelError> {
        let expected = self.meta.features.len();
        if features.len() != expected {
            return Err(ModelError::FeatureCount {
                expected,
                got: features.len(),
            });
        }
        let input =
            Array2::from_shape_vec((1, expected), features.to_vec()).expect("length checked above");
        // A poisoned lock only means another request panicked mid-run; the
        // session itself holds no request state, so keep using it.
        let mut session = self.session.lock().unwrap_or_else(|p| p.into_inner());
        let outputs = session.run(ort::inputs![
            self.meta.input_name.as_str() => TensorRef::from_array_view(&input)?
        ])?;
        let proba = outputs[PROBABILITIES].try_extract_array::<f32>()?;
        if proba.shape() != [1, 2] {
            return Err(ModelError::OutputShape(proba.shape().to_vec()));
        }
        Ok(proba[[0, 1]])
    }
}
