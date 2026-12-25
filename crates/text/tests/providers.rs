//! Recorded answers and the keyword baseline.

use std::path::Path;

use verdict_text::{
    Answer, DecisionProvider, KeywordProvider, ProviderError, RecordedProvider, decide_checked,
    verdict_questions,
};

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn recorded_answers_come_back_for_a_known_message() {
    let p = RecordedProvider::load(&fixture("recorded.json")).unwrap();
    let d = decide_checked(&p, "I did not make this payment.", &verdict_questions()).unwrap();
    assert_eq!(d.provider, "recorded:test");
    assert_eq!(d.answers[0], Answer::YesNo { p_yes: 0.9 });
}

#[test]
fn an_unknown_message_is_an_error_not_a_guess() {
    let p = RecordedProvider::load(&fixture("recorded.json")).unwrap();
    let err = p
        .decide("Something nobody recorded.", &verdict_questions())
        .unwrap_err();
    assert!(matches!(err, ProviderError::NotRecorded));
}

#[test]
fn a_recording_for_another_question_set_is_refused() {
    let err = RecordedProvider::load(&fixture("recorded-old-questions.json")).unwrap_err();
    assert!(matches!(err, ProviderError::Recording(_)), "{err:?}");
}

fn p_yes(provider: &KeywordProvider, message: &str, question: usize) -> f32 {
    let d = decide_checked(provider, message, &verdict_questions()).unwrap();
    d.answers[question].p_yes().unwrap()
}

#[test]
fn keywords_find_an_unauthorised_claim_in_each_language() {
    let k = KeywordProvider::new();
    for msg in [
        "I never authorised this charge.",
        "Diese Abbuchung habe ich nicht autorisiert.",
        "Bu işlemi ben onaylamadım.",
        // Turkish typed in capitals: dotless/dotted i must not break matching.
        "BU İŞLEMİ BEN ONAYLAMADIM",
        // Dotted capital İ lower-cases to "i" plus a combining dot in Rust.
        "HESABIMDA İZİNSİZ BİR ÇEKİM VAR",
    ] {
        assert!(p_yes(&k, msg, 0) > 0.5, "{msg}");
    }
    assert!(p_yes(&k, "How do I update my address?", 0) < 0.5);
}

#[test]
fn keywords_find_someone_instructing_the_payment() {
    let k = KeywordProvider::new();
    assert!(p_yes(&k, "Someone phoned and told me to transfer the money.", 1) > 0.5);
    assert!(p_yes(&k, "Where is my parcel?", 1) < 0.5);
}

#[test]
fn keyword_topic_and_urgency() {
    let k = KeywordProvider::new();
    let qs = verdict_questions();
    let d = decide_checked(&k, "You charged me twice for one order.", &qs).unwrap();
    assert_eq!(d.answers[2].choice(&qs[2]), Some("double_charge"));
    let d = decide_checked(&k, "Hello, a general question about fees.", &qs).unwrap();
    assert_eq!(d.answers[2].choice(&qs[2]), Some("other"));
    assert!(d.answers[3].expected_level().unwrap() < 1.0);
    let d = decide_checked(&k, "Money is leaving my account right now, urgent!", &qs).unwrap();
    assert!(d.answers[3].expected_level().unwrap() > 1.0);
}

#[test]
fn the_keyword_provider_only_knows_the_verdict_questions() {
    let k = KeywordProvider::new();
    let mut qs = verdict_questions();
    qs[0].name = "something_else".into();
    let err = k.decide("msg", &qs).unwrap_err();
    assert!(matches!(err, ProviderError::Unsupported(_)));
}
