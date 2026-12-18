//! The fraud model: an ONNX file exported by `training/verdict_train/export.py`
//! plus its metadata (version, feature order), run through ONNX Runtime.
//!
//! The model only produces a fraud probability. Turning that into
//! APPROVE / REVIEW / DECLINE is the decision engine's job (`verdict-core`).

use std::path::Path;
use std::sync::{Mutex, OnceLock};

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
    #[error("{0} does not list the features the service computes")]
    FeatureMismatch(&'static str),
    #[error("model output has unexpected shape {0:?}")]
    OutputShape(Vec<usize>),
}

#[derive(Deserialize)]
struct Metadata {
    model_version: String,
    input_name: String,
    features: Vec<String>,
}

/// ONNX Runtime allows one environment per process, and ort refuses to build
/// a second one even after the first is dropped. Every model shares this one;
/// it lives until the process exits.
static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();

fn environment() -> Result<&'static Environment, ModelError> {
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(env) = ENVIRONMENT.get() {
        return Ok(env);
    }
    // Serialise the first build so two threads never both try to create one.
    let _guard = INIT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(env) = ENVIRONMENT.get() {
        return Ok(env);
    }
    let env = ort::init().with_name("verdict").build()?;
    Ok(ENVIRONMENT.get_or_init(|| env))
}

pub struct FraudModel {
    session: Mutex<Session>,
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

        let env = environment()?;
        // One intra-op thread: a single row through ~650 small trees takes
        // microseconds, and threads would only add hand-off cost (ADR-0001).
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::from)?
            .with_intra_threads(1)
            .map_err(ort::Error::from)?
            .commit_from_file(dir.join(format!("{version}.onnx")))?;
        Ok(Self {
            session: Mutex::new(session),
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
        Ok(self.score_rows(features, 1)?[0])
    }

    /// Fraud probabilities for several feature vectors in one model call.
    pub fn score_batch<const N: usize>(&self, rows: &[[f32; N]]) -> Result<Vec<f32>, ModelError> {
        self.score_rows(rows.as_flattened(), rows.len())
    }

    fn score_rows(&self, flat: &[f32], n: usize) -> Result<Vec<f32>, ModelError> {
        let expected = self.meta.features.len();
        if n == 0 || flat.len() != n * expected {
            return Err(ModelError::FeatureCount {
                expected,
                got: flat.len() / n.max(1),
            });
        }
        let input =
            Array2::from_shape_vec((n, expected), flat.to_vec()).expect("length checked above");
        // A poisoned lock only means another request panicked mid-run; the
        // session itself holds no request state, so keep using it.
        let mut session = self.session.lock().unwrap_or_else(|p| p.into_inner());
        let outputs = session.run(ort::inputs![
            self.meta.input_name.as_str() => TensorRef::from_array_view(&input)?
        ])?;
        let proba = outputs[PROBABILITIES].try_extract_array::<f32>()?;
        if proba.shape() != [n, 2] {
            return Err(ModelError::OutputShape(proba.shape().to_vec()));
        }
        Ok((0..n).map(|i| proba[[i, 1]]).collect())
    }
}
