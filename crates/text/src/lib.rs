//! Typed decisions over a customer's message (plan, section 5).
//!
//! A provider reads a message and answers named questions with
//! probabilities: yes/no, a pick from named options, or a level on a scale.
//! Every provider has the same shape, so the one in use is a setting.
//!
//! This crate never decides a payment. Its answers can only raise a case's
//! priority or send it to a person; that rule lives in the worker.

mod keyword;
mod question;
mod recorded;

pub use keyword::KeywordProvider;
pub use question::{
    Answer, Choice, QUESTION_SET, Question, QuestionError, QuestionKind, verdict_questions,
};
pub use recorded::RecordedProvider;

/// Probabilities from a provider must sum to one within this.
const SUM_TOLERANCE: f32 = 1e-3;

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("invalid question: {0}")]
    Question(#[from] QuestionError),
    #[error("provider returned a malformed answer: {0}")]
    BadAnswer(String),
    #[error("no recorded answer for this message")]
    NotRecorded,
    #[error("recording unusable: {0}")]
    Recording(String),
    #[error("provider does not support this question: {0}")]
    Unsupported(String),
    #[error("provider failed: {0}")]
    Failed(String),
}

/// A text decision provider. Calls may block (a model run, an HTTP call);
/// the worker runs them off the async runtime, with a timeout.
pub trait DecisionProvider: Send + Sync {
    /// Short identifier stored with every answer, e.g. `keyword` or `d1-omni-600m-q8`.
    fn name(&self) -> &str;

    /// One answer per question, in question order. Callers use
    /// [`decide_checked`], which validates both sides.
    fn decide(&self, message: &str, questions: &[Question]) -> Result<Vec<Answer>, ProviderError>;
}

/// A provider's answers to the questions, checked.
#[derive(Debug, Clone, PartialEq)]
pub struct TextDecision {
    pub provider: String,
    pub answers: Vec<Answer>,
}

/// Validates the questions, asks the provider, then validates its answers:
/// one per question, of the matching kind and size, every probability finite
/// and in 0..=1, distributions summing to one. A provider is a model or a
/// remote service; its output is checked like any other input.
pub fn decide_checked(
    provider: &dyn DecisionProvider,
    message: &str,
    questions: &[Question],
) -> Result<TextDecision, ProviderError> {
    for q in questions {
        q.validate()?;
    }
    let answers = provider.decide(message, questions)?;
    if answers.len() != questions.len() {
        return Err(ProviderError::BadAnswer(format!(
            "{} answers for {} questions",
            answers.len(),
            questions.len()
        )));
    }
    for (q, a) in questions.iter().zip(&answers) {
        check_answer(q, a).map_err(|e| ProviderError::BadAnswer(format!("{}: {e}", q.name)))?;
    }
    Ok(TextDecision {
        provider: provider.name().to_owned(),
        answers,
    })
}

fn check_answer(q: &Question, a: &Answer) -> Result<(), &'static str> {
    let in_range = |p: f32| p.is_finite() && (0.0..=1.0).contains(&p);
    match (&q.kind, a) {
        (QuestionKind::YesNo, Answer::YesNo { p_yes }) => {
            if in_range(*p_yes) {
                Ok(())
            } else {
                Err("p_yes outside 0..=1")
            }
        }
        (QuestionKind::Choice { .. }, Answer::Choice { probabilities })
        | (QuestionKind::Score { .. }, Answer::Score { probabilities }) => {
            if probabilities.len() != q.option_count() {
                return Err("wrong number of probabilities");
            }
            if !probabilities.iter().all(|&p| in_range(p)) {
                return Err("probability outside 0..=1");
            }
            let sum: f32 = probabilities.iter().sum();
            if (sum - 1.0).abs() > SUM_TOLERANCE {
                return Err("probabilities do not sum to one");
            }
            Ok(())
        }
        _ => Err("answer kind does not match the question"),
    }
}
