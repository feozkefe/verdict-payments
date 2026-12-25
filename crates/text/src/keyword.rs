//! The simple baseline: phrase lists in English, German and Turkish.
//!
//! The lists were written before the 150-message eval set existed, so they
//! are not tuned to it. If this baseline is good enough in a language, the
//! README says so (plan, section 5).

use crate::question::{Answer, Question};
use crate::{DecisionProvider, ProviderError};

const HIT: f32 = 0.85;
const MISS: f32 = 0.10;

// All phrases are written folded (see `fold`): lower case, ASCII letters.
const UNAUTHORISED: &[&str] = &[
    // English
    "did not make",
    "didn't make",
    "never made",
    "did not authori",
    "didn't authori",
    "never authori",
    "not authori",
    "unauthori",
    "did not authoriz",
    "don't recogni",
    "do not recogni",
    "not recogni",
    "wasn't me",
    "was not me",
    "someone used my card",
    "card was stolen",
    "stolen card",
    "card stolen",
    "fraud",
    "i didn't buy",
    "i did not buy",
    "not my purchase",
    "unknown payment",
    "unknown transaction",
    "unknown charge",
    // German
    "nicht getatigt",
    "nicht gemacht",
    "nicht autorisiert",
    "nicht veranlasst",
    "nicht erkenne",
    "kenne ich nicht",
    "unbekannte",
    "nicht von mir",
    "war ich nicht",
    "nie gekauft",
    "nicht gekauft",
    "gestohlen",
    "betrug",
    "missbrauch",
    "nicht genehmigt",
    "nicht beauftragt",
    // Turkish
    "yapmadim",
    "onaylamadim",
    "onay vermedim",
    "tanimiyorum",
    "tanimadigim",
    "bilmedigim",
    "benim degil",
    "ben degilim",
    "calindi",
    "calinmis",
    "dolandiric",
    "izinsiz",
    "haberim olmadan",
    "habersiz",
];

const INSTRUCTED: &[&str] = &[
    // English
    "told me to",
    "asked me to",
    "called me",
    "phoned",
    "on the phone",
    "pressured",
    "pressure",
    "urged",
    "safe account",
    "pretending to be",
    "claimed to be from",
    "said they were from",
    "convinced me",
    "instructed me",
    "guided me",
    "remote access",
    "anydesk",
    "teamviewer",
    // German
    "am telefon",
    "angerufen",
    "rief mich an",
    "hat mich gebeten",
    "sagte mir",
    "gedrangt",
    "unter druck",
    "sicheres konto",
    "gab sich als",
    "angeblich von",
    "uberredet",
    "fernzugriff",
    // Turkish
    "aradi",
    "telefonda",
    "soyledi",
    "istedi",
    "yonlendir",
    "baski",
    "ikna",
    "guvenli hesap",
    "polis",
    "savci",
    "banka gorevlisi",
    "tanitti",
    "uzaktan erisim",
];

const DOUBLE_CHARGE: &[&str] = &[
    "twice",
    "two times",
    "double",
    "charged again",
    "duplicate",
    "same amount",
    "same payment",
    "doppelt",
    "zweimal",
    "zwei mal",
    "zweifach",
    "mehrfach",
    "iki kez",
    "iki kere",
    "iki defa",
    "mukerrer",
    "ayni tutar",
    "ayni odeme",
    "cift",
];

const NOT_DELIVERED: &[&str] = &[
    "never arrived",
    "not arrived",
    "hasn't arrived",
    "has not arrived",
    "didn't arrive",
    "did not arrive",
    "not received",
    "never received",
    "haven't received",
    "have not received",
    "didn't receive",
    "did not receive",
    "not delivered",
    "never delivered",
    "no delivery",
    "where is my order",
    "where is my parcel",
    "where is my package",
    "didn't get",
    "never got",
    "nicht angekommen",
    "nie angekommen",
    "nicht erhalten",
    "nie erhalten",
    "nicht geliefert",
    "keine lieferung",
    "nicht bekommen",
    "wo ist meine",
    "gelmedi",
    "ulasmadi",
    "teslim edilmedi",
    "teslim almadim",
    "elime gecmedi",
    "almadim",
    "kargo",
];

const URGENT: &[&str] = &[
    "right now",
    "urgent",
    "immediately",
    "asap",
    "still happening",
    "keep coming",
    "more and more",
    "emergency",
    "block my card",
    "freeze",
    "sofort",
    "dringend",
    "gerade jetzt",
    "immer noch",
    "notfall",
    "sperren",
    "acil",
    "hemen",
    "su an",
    "simdi",
    "durmadan",
    "arka arkaya",
    "kartimi kapat",
    "bloke",
    "engelle",
];

/// Lower case, Turkish and German letters to ASCII, so `BU İŞLEMİ` and
/// `bu islemi` match the same phrase.
fn fold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'İ' | 'I' | 'ı' => out.push('i'),
            'Ş' | 'ş' => out.push('s'),
            'Ğ' | 'ğ' => out.push('g'),
            'Ç' | 'ç' => out.push('c'),
            'Ö' | 'ö' => out.push('o'),
            'Ü' | 'ü' => out.push('u'),
            'Ä' | 'ä' => out.push('a'),
            'ß' => out.push_str("ss"),
            '\u{2019}' => out.push('\''),
            '\u{0307}' => {}
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

fn any(text: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|p| text.contains(p))
}

/// `chosen` gets 0.85 (0.8 for scores), the rest share what is left.
fn peaked(n: usize, chosen: usize, top: f32) -> Vec<f32> {
    let rest = (1.0 - top) / (n - 1) as f32;
    (0..n)
        .map(|i| if i == chosen { top } else { rest })
        .collect()
}

#[derive(Default)]
pub struct KeywordProvider;

impl KeywordProvider {
    pub fn new() -> Self {
        Self
    }
}

impl DecisionProvider for KeywordProvider {
    fn name(&self) -> &str {
        "keyword"
    }

    fn decide(&self, message: &str, questions: &[Question]) -> Result<Vec<Answer>, ProviderError> {
        let text = fold(message);
        let unauthorised = any(&text, UNAUTHORISED);
        let instructed = any(&text, INSTRUCTED);
        questions
            .iter()
            .map(|q| match q.name.as_str() {
                "unauthorised" => Ok(Answer::YesNo {
                    p_yes: if unauthorised { HIT } else { MISS },
                }),
                "instructed" => Ok(Answer::YesNo {
                    p_yes: if instructed { HIT } else { MISS },
                }),
                "topic" if q.option_count() != 4 => Err(ProviderError::Unsupported(
                    "topic with other options".into(),
                )),
                "urgency" if q.option_count() != 3 => Err(ProviderError::Unsupported(
                    "urgency with other levels".into(),
                )),
                "topic" => {
                    // Option order: unauthorised, not_delivered, double_charge, other.
                    let pick = if unauthorised {
                        0
                    } else if any(&text, DOUBLE_CHARGE) {
                        2
                    } else if any(&text, NOT_DELIVERED) {
                        1
                    } else {
                        3
                    };
                    Ok(Answer::Choice {
                        probabilities: peaked(q.option_count(), pick, HIT),
                    })
                }
                "urgency" => {
                    let level = if any(&text, URGENT) {
                        2
                    } else if unauthorised || instructed {
                        1
                    } else {
                        0
                    };
                    Ok(Answer::Score {
                        probabilities: peaked(q.option_count(), level, 0.8),
                    })
                }
                other => Err(ProviderError::Unsupported(other.to_owned())),
            })
            .collect()
    }
}
