# Data profile: Sparkov (kartik2112/fraud-detection)

Checked 2026-12-18 with `training/download_data.py`. Simulated data, CC0.
Archive sha256 `4e32829b9ba5a6b17af707c513c15204011044df0e8971e431cedca3d8c0a8a1`.

## Shape

| | Train file | Test file | Total |
|---|---|---|---|
| Rows | 1,296,675 | 555,719 | 1,852,394 |
| Period | 2019-01-01 → 2020-06-21 | 2020-06-21 → 2020-12-31 | 2 years |
| Fraud rate | 0.579% | 0.386% | 9,651 frauds |

999 cards (`cc_num`), 693 merchants, 14 categories. Amounts have at most
2 decimals, so they convert to integer cents exactly.

The files are already split by time; 99.97% of test-period cards also
appear in the train period.

## The "fraud_" merchant prefix carries no signal

Every merchant name starts with `fraud_` (100% of rows, fraud and legit
alike). The prefix cannot leak the label. Plan step 1 of the shortcut audit
therefore reports "no relation". Stripping the prefix is cosmetic.

## Where shortcut risk actually is

1. **Fraud comes in short episodes per card.** A fraud card has a median of
   10 fraud transactions within about 2 days (90th percentile: 2.0 days).
   A random row split puts parts of the same episode in train and test, so
   the model can learn "this card, these days" instead of fraud. Expect a
   random split to score much higher than a time split. Measuring that gap
   is the main shortcut experiment.
2. **Card identity does not transfer.** Only 4 of the 218 cards with fraud
   in the test period also had fraud in the train period. A model that
   memorises card-level fraud history learns something that fails later.
   `cc_num`, names, street, `job` and `dob` identify the card; they are kept
   out of the model, and the audit measures what happens if they are put in.
3. **Simulator amount ceiling.** The largest fraud amount is 1,376.00; legit
   amounts go up to 28,948.90. Any amount above the ceiling is legit by
   construction. A tree model can learn that rule; real fraud has no such
   ceiling. The audit reports it and the demo must not rely on it.
4. Strong but plausible signals: fraud amounts are higher (median 390 vs
   47), fraud is concentrated at 22:00-03:00, and in online shopping and
   grocery POS categories.
