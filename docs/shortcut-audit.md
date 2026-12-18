# Shortcut audit: fraud model

Plan section 4. Model: LightGBM (`lgbm-001` settings), time split as in
`docs/model-comparison.md`. Source: `training/results/shortcut_audit.json`
(`python -m verdict_train.audit`). Simulated data (Sparkov), so the
findings describe the simulator as much as fraud.

## Step 1: does the merchant-name prefix relate to the label?

No. Every one of the 1,852,394 merchant names starts with `fraud_`, in
legit and fraud rows alike. A prefix that is always present carries no
information about the label. Plan's question answered: **no relation**.

## Step 2: raw merchant name in vs out

Same features, same split, same settings; the only change is adding the
raw merchant name (693 values) as a categorical feature.

| | PR-AUC | Brier | Fraud caught at 0.1% false alarms | Trees |
|---|---|---|---|---|
| Without merchant name (production) | **0.972** | **0.00043** | **96.4%** | 646 |
| With raw merchant name | 0.961 | 0.00051 | 95.1% | 935 |

Adding the merchant name makes the model **worse** on later data and
bigger. It memorises merchant identity from the training period, and that
does not carry over. The production model keeps it out.

## Step 3: does the model lean on one field?

Permutation importance on the 555,719 test rows: each feature (or the
14 category one-hots together) is shuffled, the drop in PR-AUC is
measured, 3 repeats. Baseline PR-AUC 0.972.

| Feature | PR-AUC drop |
|---|---|
| `log_amt` (amount) | **0.898** ± 0.002 |
| category (one-hot group) | **0.601** ± 0.006 |
| `amt_sum_24h` | 0.176 ± 0.004 |
| `hour` | 0.085 ± 0.003 |
| `age_years` | 0.063 ± 0.001 |
| `txn_count_24h` | 0.041 ± 0.003 |
| `is_night` | 0.025 ± 0.001 |
| `amt_to_card_mean` | 0.024 ± 0.001 |
| `log_seconds_since_prev` | 0.019 ± 0.001 |
| `log_city_pop` | 0.008 |
| `amt_sum_1h` | 0.004 |
| `txn_count_1h` | 0.000 |
| `day_of_week` | 0.000 |
| `distance_km` | 0.000 |

**Yes, the model leans heavily on one field: the amount.** Shuffling it
alone takes PR-AUC from 0.97 to about 0.07. Amount together with category
carries most of the signal.

Why: in this simulator, fraud amounts come from per-category ranges with a
hard ceiling (the largest fraud is 1,376.00; legit goes to 28,948.90; see
`docs/data-profile.md`). "Amount for this category is in the fraud range"
is close to a rule of the generator. Real fraudsters do not follow a fixed
amount table, so this is the part of the model least likely to transfer.

The velocity features the plan expected to matter (`txn_count_1h`,
`amt_sum_1h`) add almost nothing once amount and category are known.

## What this means for the project

- The 0.97 PR-AUC is a property of simulated data, not a claim about real
  fraud detection. The README and demo say so.
- Reason codes will often point at amount; that is the honest answer for
  this model.
- Demo scenarios must not rely only on "amount above 1,376 is safe". At
  least one scenario shows a high-amount legit payment and why it passes.
- `distance_km`, `day_of_week` and `txn_count_1h` contribute nothing here.
  They stay in the model for now (removing them changes the feature
  contract with the Rust service); revisit with the next model version.
