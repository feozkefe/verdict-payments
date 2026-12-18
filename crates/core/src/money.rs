//! Money as integer minor units. Never `f32`/`f64`: binary floats cannot
//! hold most decimal amounts exactly (0.10 + 0.20 != 0.30).

use std::fmt;

use serde::{Deserialize, Serialize};

/// An amount in cents (minor units). Non-negative by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Cents(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseCentsError;

impl fmt::Display for ParseCentsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("amount must look like 12, 12.3 or 12.34")
    }
}

impl std::error::Error for ParseCentsError {}

impl Cents {
    /// Parses a plain decimal string ("12.34") without going through a float.
    pub fn parse(s: &str) -> Result<Self, ParseCentsError> {
        let (whole, frac) = s.split_once('.').unwrap_or((s, ""));
        let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
        if !digits(whole) || (s.contains('.') && (!digits(frac) || frac.len() > 2)) {
            return Err(ParseCentsError);
        }
        let whole: u64 = whole.parse().map_err(|_| ParseCentsError)?;
        let frac: u64 = match frac.len() {
            0 => 0,
            1 => frac.parse::<u64>().map_err(|_| ParseCentsError)? * 10,
            _ => frac.parse().map_err(|_| ParseCentsError)?,
        };
        whole
            .checked_mul(100)
            .and_then(|c| c.checked_add(frac))
            .map(Cents)
            .ok_or(ParseCentsError)
    }
}

impl fmt::Display for Cents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{:02}", self.0 / 100, self.0 % 100)
    }
}
