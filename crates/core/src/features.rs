//! Model features, computed exactly as `training/verdict_train/features.py`
//! does. Python works in float64 and casts to float32 at the end; so does
//! this module. A parity test checks both against real card histories.
//!
//! Only the transaction, the card's profile and the card's earlier
//! transactions are used. No identity fields, no merchant name.

use chrono::{Datelike, NaiveDate, NaiveDateTime, Timelike};
use serde::{Deserialize, Serialize};

use crate::money::Cents;

pub const N_FEATURES: usize = 27;

/// Input order of the model. Must equal `FEATURES` in the Python code.
pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "log_amt",
    "hour",
    "is_night",
    "day_of_week",
    "age_years",
    "log_city_pop",
    "distance_km",
    "txn_count_1h",
    "amt_sum_1h",
    "txn_count_24h",
    "amt_sum_24h",
    "amt_to_card_mean",
    "log_seconds_since_prev",
    "cat_entertainment",
    "cat_food_dining",
    "cat_gas_transport",
    "cat_grocery_net",
    "cat_grocery_pos",
    "cat_health_fitness",
    "cat_home",
    "cat_kids_pets",
    "cat_misc_net",
    "cat_misc_pos",
    "cat_personal_care",
    "cat_shopping_net",
    "cat_shopping_pos",
    "cat_travel",
];

const NIGHT_HOURS: [u32; 6] = [22, 23, 0, 1, 2, 3];
/// Stand-in gap for a card's first transaction (30 days).
const NO_HISTORY_SECONDS: i64 = 30 * 24 * 3600;
const FIRST_CATEGORY_INDEX: usize = 13;

/// Merchant category. Same order as the one-hot features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    Entertainment,
    FoodDining,
    GasTransport,
    GroceryNet,
    GroceryPos,
    HealthFitness,
    Home,
    KidsPets,
    MiscNet,
    MiscPos,
    PersonalCare,
    ShoppingNet,
    ShoppingPos,
    Travel,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoPoint {
    pub lat: f64,
    pub lon: f64,
}

/// Static facts about the card holder.
#[derive(Debug, Clone, PartialEq)]
pub struct CardProfile {
    pub holder_birth_date: NaiveDate,
    pub home: GeoPoint,
    pub city_population: u64,
}

/// The payment being decided. Times are the merchant's local time, as in the
/// training data.
#[derive(Debug, Clone, PartialEq)]
pub struct Transaction {
    pub occurred_at: NaiveDateTime,
    pub amount: Cents,
    pub category: Category,
    pub merchant: GeoPoint,
}

/// An earlier transaction of the same card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PastTxn {
    pub occurred_at: NaiveDateTime,
    #[serde(rename = "amount_cents")]
    pub amount: Cents,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FeatureError {
    #[error("history contains a transaction after the one being decided")]
    HistoryAfterTransaction,
    #[error("card holder birth date is after the transaction")]
    BirthDateAfterTransaction,
}

fn dollars(c: Cents) -> f64 {
    // Exact for every amount below 2^53 cents; same value Python parses.
    c.0 as f64 / 100.0
}

fn haversine_km(a: GeoPoint, b: GeoPoint) -> f64 {
    let (lat1, lon1, lat2, lon2) = (
        a.lat.to_radians(),
        a.lon.to_radians(),
        b.lat.to_radians(),
        b.lon.to_radians(),
    );
    let h = ((lat2 - lat1) / 2.0).sin().powi(2)
        + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2.0).sin().powi(2);
    6371.0 * 2.0 * h.sqrt().asin()
}

/// Count and sum (dollars) of history in `[t - seconds, t)`.
fn window(t: NaiveDateTime, history: &[PastTxn], seconds: i64) -> (f64, f64) {
    let start = t - chrono::Duration::seconds(seconds);
    let (n, cents) = history
        .iter()
        .filter(|p| p.occurred_at >= start && p.occurred_at < t)
        .fold((0u64, 0u64), |(n, s), p| (n + 1, s + p.amount.0));
    (n as f64, cents as f64 / 100.0)
}

/// Features for one transaction, in `FEATURE_NAMES` order. `history` holds
/// the card's earlier transactions in any order.
pub fn compute(
    txn: &Transaction,
    card: &CardProfile,
    history: &[PastTxn],
) -> Result<[f32; N_FEATURES], FeatureError> {
    let t = txn.occurred_at;
    if history.iter().any(|p| p.occurred_at > t) {
        return Err(FeatureError::HistoryAfterTransaction);
    }
    if card
        .holder_birth_date
        .and_hms_opt(0, 0, 0)
        .expect("midnight")
        > t
    {
        return Err(FeatureError::BirthDateAfterTransaction);
    }

    let amt = dollars(txn.amount);
    let hour = t.hour();
    // pandas `.dt.days` floors the timedelta to whole days.
    let age_days = (t - card
        .holder_birth_date
        .and_hms_opt(0, 0, 0)
        .expect("midnight"))
    .num_days();
    let (count_1h, sum_1h) = window(t, history, 3600);
    let (count_24h, sum_24h) = window(t, history, 24 * 3600);

    let amt_to_card_mean = if history.is_empty() {
        1.0
    } else {
        let prev_sum: u64 = history.iter().map(|p| p.amount.0).sum();
        amt / ((prev_sum as f64 / 100.0) / history.len() as f64)
    };
    let gap = history
        .iter()
        .map(|p| (t - p.occurred_at).num_seconds())
        .min()
        .unwrap_or(NO_HISTORY_SECONDS)
        .clamp(0, NO_HISTORY_SECONDS);

    let numeric: [f64; FIRST_CATEGORY_INDEX] = [
        amt.ln_1p(),
        f64::from(hour),
        if NIGHT_HOURS.contains(&hour) {
            1.0
        } else {
            0.0
        },
        f64::from(t.weekday().num_days_from_monday()),
        age_days as f64 / 365.25,
        (card.city_population as f64).ln_1p(),
        haversine_km(card.home, txn.merchant),
        count_1h,
        sum_1h,
        count_24h,
        sum_24h,
        amt_to_card_mean,
        (gap as f64).ln_1p(),
    ];

    let mut out = [0.0_f32; N_FEATURES];
    for (o, v) in out.iter_mut().zip(numeric) {
        *o = v as f32;
    }
    out[FIRST_CATEGORY_INDEX + txn.category as usize] = 1.0;
    Ok(out)
}
