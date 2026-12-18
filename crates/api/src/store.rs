//! Postgres decision log. Every decision is one row; the row is also the
//! idempotency record. The table rejects UPDATE, DELETE and TRUNCATE
//! (migrations/0001_decisions.sql).

use serde_json::Value;
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use uuid::Uuid;
use verdict_core::money::Cents;
use verdict_core::types::Decision;

pub static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("database: {0}")]
    Db(#[from] sqlx::Error),
    #[error("migration: {0}")]
    Migrate(#[from] sqlx::migrate::MigrateError),
    #[error("value does not fit the column: {0}")]
    OutOfRange(&'static str),
    #[error("cannot encode decision: {0}")]
    Encode(#[from] serde_json::Error),
}

/// A decision already stored under an idempotency key.
#[derive(Debug, Clone, PartialEq)]
pub struct Stored {
    pub request_sha256: Vec<u8>,
    pub response: Value,
}

pub struct NewDecision<'a> {
    pub decision_id: Uuid,
    pub idempotency_key: &'a str,
    pub request_sha256: &'a [u8; 32],
    pub transaction_id: &'a str,
    pub decision: &'a Decision,
    pub amount: Cents,
    pub latency_us: u64,
    pub response: &'a Value,
}

#[derive(Clone)]
pub struct Store {
    pool: PgPool,
}

impl Store {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    pub async fn connect(url: &str) -> Result<Self, StoreError> {
        let pool = PgPoolOptions::new()
            .max_connections(5)
            .acquire_timeout(std::time::Duration::from_secs(3))
            .connect(url)
            .await?;
        Ok(Self::new(pool))
    }

    pub async fn migrate(&self) -> Result<(), StoreError> {
        Ok(MIGRATOR.run(&self.pool).await?)
    }

    pub async fn find(&self, idempotency_key: &str) -> Result<Option<Stored>, StoreError> {
        let row: Option<(Vec<u8>, Value)> = sqlx::query_as(
            "SELECT request_sha256, response FROM decisions WHERE idempotency_key = $1",
        )
        .bind(idempotency_key)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|(request_sha256, response)| Stored {
            request_sha256,
            response,
        }))
    }

    /// Inserts the decision. If another request already stored one under the
    /// same key (a concurrent retry), returns that one instead.
    pub async fn insert(&self, d: &NewDecision<'_>) -> Result<Option<Stored>, StoreError> {
        let name = |v: &dyn erased::Wire| v.wire();
        let reasons: Vec<String> = d
            .decision
            .reasons
            .iter()
            .map(|r| name(r))
            .collect::<Result<_, _>>()?;
        let inserted = sqlx::query(
            "INSERT INTO decisions (decision_id, idempotency_key, request_sha256, transaction_id,
                 verdict, score, reasons, model_version, policy_version, amount_cents,
                 latency_us, response)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
             ON CONFLICT (idempotency_key) DO NOTHING",
        )
        .bind(d.decision_id)
        .bind(d.idempotency_key)
        .bind(&d.request_sha256[..])
        .bind(d.transaction_id)
        .bind(name(&d.decision.verdict)?)
        .bind(d.decision.score)
        .bind(&reasons)
        .bind(d.decision.model_version.as_deref())
        .bind(&d.decision.policy_version)
        .bind(i64::try_from(d.amount.0).map_err(|_| StoreError::OutOfRange("amount_cents"))?)
        .bind(i64::try_from(d.latency_us).map_err(|_| StoreError::OutOfRange("latency_us"))?)
        .bind(d.response)
        .execute(&self.pool)
        .await?
        .rows_affected();
        if inserted == 1 {
            return Ok(None);
        }
        self.find(d.idempotency_key).await
    }
}

mod erased {
    /// The serde name of an enum value ("APPROVE", "MODEL_UNAVAILABLE").
    pub trait Wire {
        fn wire(&self) -> Result<String, serde_json::Error>;
    }
    impl<T: serde::Serialize> Wire for T {
        fn wire(&self) -> Result<String, serde_json::Error> {
            match serde_json::to_value(self)? {
                serde_json::Value::String(s) => Ok(s),
                other => Ok(other.to_string()),
            }
        }
    }
}
