//! Rust features must equal the Python training features
//! (`training/verdict_train/features.py`), or the model sees different
//! inputs in production than in training.

use chrono::{NaiveDate, NaiveDateTime};
use serde::Deserialize;
use verdict_core::features::{
    CardProfile, Category, FEATURE_NAMES, FeatureError, GeoPoint, PastTxn, Transaction, compute,
};
use verdict_core::money::Cents;

#[derive(Deserialize)]
struct Fixture {
    features: Vec<String>,
    cards: Vec<Card>,
}

#[derive(Deserialize)]
struct Card {
    holder_birth_date: NaiveDate,
    home_lat: f64,
    home_lon: f64,
    city_population: u64,
    transactions: Vec<Txn>,
}

#[derive(Deserialize)]
struct Txn {
    occurred_at: NaiveDateTime,
    amount_cents: u64,
    category: Category,
    merchant_lat: f64,
    merchant_lon: f64,
    features: Option<Vec<f64>>,
}

fn fixture() -> Fixture {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/features.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn feature_names_match_training_order() {
    assert_eq!(fixture().features, FEATURE_NAMES);
}

#[test]
fn rust_features_match_python_on_full_card_histories() {
    let f = fixture();
    let mut checked = 0;
    let mut worst = (0.0_f64, String::new());
    for card in &f.cards {
        let profile = CardProfile {
            holder_birth_date: card.holder_birth_date,
            home: GeoPoint {
                lat: card.home_lat,
                lon: card.home_lon,
            },
            city_population: card.city_population,
        };
        let mut history: Vec<PastTxn> = Vec::new();
        for t in &card.transactions {
            if let Some(want) = &t.features {
                let txn = Transaction {
                    occurred_at: t.occurred_at,
                    amount: Cents(t.amount_cents),
                    category: t.category,
                    merchant: GeoPoint {
                        lat: t.merchant_lat,
                        lon: t.merchant_lon,
                    },
                };
                let got = compute(&txn, &profile, &history).unwrap();
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    // Both sides end as float32; allow float32 rounding of the value.
                    let err = (f64::from(*g) - w).abs() / w.abs().max(1.0);
                    if err > worst.0 {
                        worst = (err, format!("{} at {}", FEATURE_NAMES[i], t.occurred_at));
                    }
                }
                checked += 1;
            }
            history.push(PastTxn {
                occurred_at: t.occurred_at,
                amount: Cents(t.amount_cents),
            });
        }
    }
    eprintln!(
        "{checked} rows, worst relative error {:e} ({})",
        worst.0, worst.1
    );
    assert!(checked > 900, "only {checked} rows checked");
    assert!(
        worst.0 <= 1e-6,
        "worst relative error {:e} ({})",
        worst.0,
        worst.1
    );
}

fn at(s: &str) -> NaiveDateTime {
    NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S").unwrap()
}

fn profile() -> CardProfile {
    CardProfile {
        holder_birth_date: NaiveDate::from_ymd_opt(1980, 6, 15).unwrap(),
        home: GeoPoint {
            lat: 40.0,
            lon: -75.0,
        },
        city_population: 10_000,
    }
}

fn txn(when: &str, cents: u64) -> Transaction {
    Transaction {
        occurred_at: at(when),
        amount: Cents(cents),
        category: Category::GroceryPos,
        merchant: GeoPoint {
            lat: 40.0,
            lon: -75.0,
        },
    }
}

fn past(when: &str, cents: u64) -> PastTxn {
    PastTxn {
        occurred_at: at(when),
        amount: Cents(cents),
    }
}

fn get(v: &[f32; 27], name: &str) -> f32 {
    v[FEATURE_NAMES.iter().position(|n| *n == name).unwrap()]
}

#[test]
fn first_transaction_of_a_card() {
    let v = compute(&txn("2020-06-01 12:00:00", 5_000), &profile(), &[]).unwrap();
    assert_eq!(get(&v, "txn_count_1h"), 0.0);
    assert_eq!(get(&v, "txn_count_24h"), 0.0);
    assert_eq!(get(&v, "amt_to_card_mean"), 1.0);
    assert_eq!(
        get(&v, "log_seconds_since_prev"),
        (30.0_f64 * 24.0 * 3600.0).ln_1p() as f32
    );
    assert_eq!(get(&v, "cat_grocery_pos"), 1.0);
    assert_eq!(get(&v, "distance_km"), 0.0);
}

#[test]
fn windows_include_start_and_exclude_same_second() {
    let history = [
        past("2020-06-01 11:00:00", 1_000), // exactly 1h before: inside [t-1h, t)
        past("2020-06-01 10:59:59", 2_000), // just outside 1h, inside 24h
        past("2020-06-01 12:00:00", 4_000), // same second: outside windows (closed left)
    ];
    let v = compute(&txn("2020-06-01 12:00:00", 7_000), &profile(), &history).unwrap();
    assert_eq!(get(&v, "txn_count_1h"), 1.0);
    assert_eq!(get(&v, "amt_sum_1h"), 10.0);
    assert_eq!(get(&v, "txn_count_24h"), 2.0);
    assert_eq!(get(&v, "amt_sum_24h"), 30.0);
    // ...but the same-second row is a previous transaction for mean and gap.
    assert_eq!(
        get(&v, "amt_to_card_mean"),
        (70.0_f64 / (70.0 / 3.0)) as f32
    );
    assert_eq!(get(&v, "log_seconds_since_prev"), 0.0);
}

#[test]
fn night_hour_weekday_and_age() {
    let v = compute(&txn("2020-06-14 23:30:00", 100), &profile(), &[]).unwrap();
    assert_eq!(get(&v, "hour"), 23.0);
    assert_eq!(get(&v, "is_night"), 1.0);
    assert_eq!(get(&v, "day_of_week"), 6.0); // Sunday, Monday = 0
    assert_eq!(get(&v, "age_years"), ((14_610.0_f64 - 1.0) / 365.25) as f32);
}

#[test]
fn history_after_the_transaction_is_rejected() {
    let r = compute(
        &txn("2020-06-01 12:00:00", 100),
        &profile(),
        &[past("2020-06-01 12:00:01", 1)],
    );
    assert_eq!(r, Err(FeatureError::HistoryAfterTransaction));
}

#[test]
fn birth_date_after_the_transaction_is_rejected() {
    let mut p = profile();
    p.holder_birth_date = NaiveDate::from_ymd_opt(2021, 1, 1).unwrap();
    let r = compute(&txn("2020-06-01 12:00:00", 100), &p, &[]);
    assert_eq!(r, Err(FeatureError::BirthDateAfterTransaction));
}

#[test]
fn unknown_category_does_not_deserialize() {
    assert!(serde_json::from_str::<Category>("\"crypto\"").is_err());
    assert_eq!(
        serde_json::from_str::<Category>("\"gas_transport\"").unwrap(),
        Category::GasTransport
    );
}
