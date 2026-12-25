//! Answers recorded earlier from a real provider, for CI and as a fallback.
//! Looked up by the SHA-256 of the message, so the file holds no message text.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::question::{Answer, QUESTION_SET, Question};
use crate::{DecisionProvider, ProviderError};

#[derive(Deserialize)]
struct File {
    question_set: String,
    /// Which provider produced the answers, e.g. `d1-omni-600m-q8`.
    source: String,
    records: Vec<Record>,
}

#[derive(Deserialize)]
struct Record {
    message_sha256: String,
    answers: Vec<Answer>,
}

#[derive(Debug)]
pub struct RecordedProvider {
    name: String,
    answers: HashMap<String, Vec<Answer>>,
}

impl RecordedProvider {
    pub fn load(path: &Path) -> Result<Self, ProviderError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| ProviderError::Recording(format!("{}: {e}", path.display())))?;
        let file: File = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Recording(format!("{}: {e}", path.display())))?;
        if file.question_set != QUESTION_SET {
            return Err(ProviderError::Recording(format!(
                "recorded for question set {}, current is {QUESTION_SET}",
                file.question_set
            )));
        }
        Ok(Self {
            name: format!("recorded:{}", file.source),
            answers: file
                .records
                .into_iter()
                .map(|r| (r.message_sha256, r.answers))
                .collect(),
        })
    }

    pub fn message_key(message: &str) -> String {
        let digest = Sha256::digest(message.as_bytes());
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }
}

impl DecisionProvider for RecordedProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn decide(&self, message: &str, _questions: &[Question]) -> Result<Vec<Answer>, ProviderError> {
        self.answers
            .get(&Self::message_key(message))
            .cloned()
            .ok_or(ProviderError::NotRecorded)
    }
}
