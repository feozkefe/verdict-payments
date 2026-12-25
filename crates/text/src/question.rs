//! Questions and answers, in the Decision Index shape that d1-omni, JevAlt
//! and Jev share: `yes_no` (d1's `noul`), `choice`, `score`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// Version of [`verdict_questions`]. Recorded answers and eval results are
/// tied to it: change the wording, bump the version.
pub const QUESTION_SET: &str = "verdict-q1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    pub name: String,
    pub instructions: String,
    pub kind: QuestionKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum QuestionKind {
    YesNo,
    /// One of named options.
    Choice {
        options: Vec<Choice>,
    },
    /// 2 to 10 ordered levels, lowest first.
    Score {
        levels: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum QuestionError {
    #[error("instructions are empty")]
    EmptyInstructions,
    #[error("a choice needs at least two options")]
    TooFewOptions,
    #[error("option names must be unique")]
    DuplicateOption,
    #[error("a score needs 2 to 10 levels")]
    ScoreLevels,
}

impl Question {
    pub fn validate(&self) -> Result<(), QuestionError> {
        if self.instructions.trim().is_empty() {
            return Err(QuestionError::EmptyInstructions);
        }
        match &self.kind {
            QuestionKind::YesNo => Ok(()),
            QuestionKind::Choice { options } => {
                if options.len() < 2 {
                    return Err(QuestionError::TooFewOptions);
                }
                let mut seen = HashSet::new();
                if !options.iter().all(|o| seen.insert(o.name.as_str())) {
                    return Err(QuestionError::DuplicateOption);
                }
                Ok(())
            }
            QuestionKind::Score { levels } if (2..=10).contains(&levels.len()) => Ok(()),
            QuestionKind::Score { .. } => Err(QuestionError::ScoreLevels),
        }
    }

    pub fn option_count(&self) -> usize {
        match &self.kind {
            QuestionKind::YesNo => 2,
            QuestionKind::Choice { options } => options.len(),
            QuestionKind::Score { levels } => levels.len(),
        }
    }
}

/// A provider's answer: always a distribution, never free text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Answer {
    YesNo {
        p_yes: f32,
    },
    /// In option order.
    Choice {
        probabilities: Vec<f32>,
    },
    /// In level order, lowest first.
    Score {
        probabilities: Vec<f32>,
    },
}

impl Answer {
    pub fn p_yes(&self) -> Option<f32> {
        match self {
            Answer::YesNo { p_yes } => Some(*p_yes),
            _ => None,
        }
    }

    /// Name of the most probable option of a choice.
    pub fn choice<'q>(&self, q: &'q Question) -> Option<&'q str> {
        match (self, &q.kind) {
            (Answer::Choice { probabilities }, QuestionKind::Choice { options }) => {
                argmax(probabilities)
                    .and_then(|i| options.get(i))
                    .map(|o| o.name.as_str())
            }
            _ => None,
        }
    }

    /// Expected level of a score (0 = lowest).
    pub fn expected_level(&self) -> Option<f32> {
        match self {
            Answer::Score { probabilities } => Some(
                probabilities
                    .iter()
                    .enumerate()
                    .map(|(i, p)| i as f32 * p)
                    .sum(),
            ),
            _ => None,
        }
    }

    /// Probability of the most likely outcome.
    pub fn confidence(&self) -> f32 {
        match self {
            Answer::YesNo { p_yes } => p_yes.max(1.0 - p_yes),
            Answer::Choice { probabilities } | Answer::Score { probabilities } => {
                probabilities.iter().copied().fold(0.0, f32::max)
            }
        }
    }
}

fn argmax(p: &[f32]) -> Option<usize> {
    p.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
}

fn choice(name: &str, description: &str) -> Choice {
    Choice {
        name: name.into(),
        description: description.into(),
    }
}

/// The questions asked about every customer message (plan, section 5).
/// English wording for every language: the providers read the message in
/// its own language and the question in English.
pub fn verdict_questions() -> Vec<Question> {
    vec![
        Question {
            name: "unauthorised".into(),
            instructions: "Does the customer say they did not make or authorise the payment?"
                .into(),
            kind: QuestionKind::YesNo,
        },
        Question {
            name: "instructed".into(),
            instructions:
                "Is there a sign that someone else told or pressured the customer to make the payment?"
                    .into(),
            kind: QuestionKind::YesNo,
        },
        Question {
            name: "topic".into(),
            instructions: "What is the message about?".into(),
            kind: QuestionKind::Choice {
                options: vec![
                    choice("unauthorised", "A payment the customer did not make or allow"),
                    choice(
                        "not_delivered",
                        "Goods or a service that were paid for but not received",
                    ),
                    choice("double_charge", "The same payment taken twice"),
                    choice("other", "Anything else"),
                ],
            },
        },
        Question {
            name: "urgency".into(),
            instructions: "How urgent is this for the customer?".into(),
            kind: QuestionKind::Score {
                levels: vec![
                    "Can wait".into(),
                    "Needs action today".into(),
                    "The customer is losing money right now".into(),
                ],
            },
        },
    ]
}
