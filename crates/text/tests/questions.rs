//! The question and answer contract every provider shares.

use verdict_text::{
    Answer, Choice, DecisionProvider, ProviderError, Question, QuestionError, QuestionKind,
    decide_checked, verdict_questions,
};

fn choice(name: &str) -> Choice {
    Choice {
        name: name.into(),
        description: format!("{name} description"),
    }
}

fn q(kind: QuestionKind) -> Question {
    Question {
        name: "q".into(),
        instructions: "Is it?".into(),
        kind,
    }
}

#[test]
fn the_verdict_question_set_is_valid_and_stable() {
    let qs = verdict_questions();
    let names: Vec<&str> = qs.iter().map(|q| q.name.as_str()).collect();
    assert_eq!(names, ["unauthorised", "instructed", "topic", "urgency"]);
    for q in &qs {
        q.validate().unwrap();
    }
    assert_eq!(qs[2].option_count(), 4);
    assert_eq!(qs[3].option_count(), 3);
}

#[test]
fn malformed_questions_are_rejected() {
    let one = q(QuestionKind::Choice {
        options: vec![choice("a")],
    });
    assert_eq!(one.validate(), Err(QuestionError::TooFewOptions));

    let dup = q(QuestionKind::Choice {
        options: vec![choice("a"), choice("a")],
    });
    assert_eq!(dup.validate(), Err(QuestionError::DuplicateOption));

    for n in [1, 11] {
        let s = q(QuestionKind::Score {
            levels: (0..n).map(|i| format!("level {i}")).collect(),
        });
        assert_eq!(s.validate(), Err(QuestionError::ScoreLevels), "{n} levels");
    }

    let mut empty = q(QuestionKind::YesNo);
    empty.instructions = "  ".into();
    assert_eq!(empty.validate(), Err(QuestionError::EmptyInstructions));
}

#[test]
fn answer_helpers_read_the_distribution() {
    let qs = verdict_questions();
    let topic = Answer::Choice {
        probabilities: vec![0.1, 0.2, 0.6, 0.1],
    };
    assert_eq!(topic.choice(&qs[2]), Some("double_charge"));
    assert!((topic.confidence() - 0.6).abs() < 1e-6);

    let urgency = Answer::Score {
        probabilities: vec![0.2, 0.3, 0.5],
    };
    assert!((urgency.expected_level().unwrap() - 1.3).abs() < 1e-6);

    let yes = Answer::YesNo { p_yes: 0.8 };
    assert_eq!(yes.p_yes(), Some(0.8));
    assert_eq!(yes.choice(&qs[0]), None);
}

/// A provider that returns whatever it is given, to test the checks.
struct Fixed(Vec<Answer>);

impl DecisionProvider for Fixed {
    fn name(&self) -> &str {
        "fixed"
    }
    fn decide(&self, _: &str, _: &[Question]) -> Result<Vec<Answer>, ProviderError> {
        Ok(self.0.clone())
    }
}

fn good() -> Vec<Answer> {
    vec![
        Answer::YesNo { p_yes: 0.9 },
        Answer::YesNo { p_yes: 0.1 },
        Answer::Choice {
            probabilities: vec![0.7, 0.1, 0.1, 0.1],
        },
        Answer::Score {
            probabilities: vec![0.2, 0.3, 0.5],
        },
    ]
}

#[test]
fn checked_decisions_accept_a_well_formed_answer() {
    let d = decide_checked(&Fixed(good()), "msg", &verdict_questions()).unwrap();
    assert_eq!(d.provider, "fixed");
    assert_eq!(d.answers, good());
}

#[test]
fn checked_decisions_reject_bad_provider_output() {
    let qs = verdict_questions();
    let mut cases: Vec<(&str, Vec<Answer>)> = Vec::new();

    let mut short = good();
    short.pop();
    cases.push(("wrong number of answers", short));

    let mut kind = good();
    kind[0] = Answer::Score {
        probabilities: vec![0.5, 0.5],
    };
    cases.push(("wrong kind", kind));

    let mut nan = good();
    nan[1] = Answer::YesNo { p_yes: f32::NAN };
    cases.push(("NaN", nan));

    let mut range = good();
    range[0] = Answer::YesNo { p_yes: 1.2 };
    cases.push(("out of range", range));

    let mut sum = good();
    sum[2] = Answer::Choice {
        probabilities: vec![0.7, 0.7, 0.1, 0.1],
    };
    cases.push(("does not sum to one", sum));

    let mut len = good();
    len[3] = Answer::Score {
        probabilities: vec![0.5, 0.5],
    };
    cases.push(("wrong option count", len));

    for (what, answers) in cases {
        let err = decide_checked(&Fixed(answers), "msg", &qs).unwrap_err();
        assert!(
            matches!(err, ProviderError::BadAnswer(_)),
            "{what}: {err:?}"
        );
    }
}

#[test]
fn invalid_questions_never_reach_the_provider() {
    let bad = vec![q(QuestionKind::Choice {
        options: vec![choice("only")],
    })];
    let err = decide_checked(&Fixed(vec![]), "msg", &bad).unwrap_err();
    assert!(matches!(err, ProviderError::Question(_)));
}
