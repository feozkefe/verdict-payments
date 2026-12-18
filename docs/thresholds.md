# Decision thresholds: `thresholds-001`

Policy file: `models/thresholds-001.json`. Full report:
`training/results/thresholds.json` (`python -m verdict_train.thresholds`).

The model gives a fraud probability `p`. The decision engine applies:

| Score | Action |
|---|---|
| `p < 0.00926` | APPROVE |
| `0.00926 <= p < 0.94` | REVIEW (human) |
| `p >= 0.94` | DECLINE |

Hard rules run before the model and can override it; the thresholds only
apply to what the rules let through.

**Auto-approve limit: $1,500** (`max_auto_approve_cents`). Above it, a
payment the model would approve goes to review instead. The largest fraud
in the training data is $1,371.81, so above $1,500 the model has never seen
fraud and its "looks fine" means little. In the test period 607 payments
(0.11%) are above the limit, none fraud; with them, reviews rise from 0.27%
to about 0.38% of payments, inside the 0.5% analyst capacity. The limit
never softens a decline.

## Cost assumptions

These are assumptions, not measurements. They are the knobs the demo will
let a visitor move.

| Outcome | Cost (cents) | Reasoning |
|---|---|---|
| Fraud approved | amount + 1,500 | The merchant loses the goods/money and pays a chargeback fee; $15 is a typical order of magnitude for card-network/processor fees. |
| Manual review | 300 | About 5 analyst minutes. Assumed to stop the fraud it sees. |
| Good customer declined | 500 + 3% of amount | Lost margin on the sale plus a support contact and churn risk. |
| Good payment approved, fraud declined | 0 | |

Constraint: at most 0.5% of payments go to review (analyst capacity).

## How they were chosen

Exhaustive search over a grid of score pairs (fine on a log scale near 0),
minimising total cost on the **validation** period (2020-03-21 → 06-21).
The test period was not used for the choice, only for the report below.

## Result on the test period (555,719 payments, 2,145 fraud)

| | Payments | Share | Fraud in it | Good in it |
|---|---|---|---|---|
| APPROVE | 552,515 | 99.42% | 57 | 552,458 |
| REVIEW | 1,475 | 0.27% | 375 | 1,100 |
| DECLINE | 1,729 | 0.31% | 1,713 | 16 |

- Fraud amount stopped (review or decline): **98.8%**.
- Good customers declined: 16 of 553,574 (**0.003%**).
- Total cost under the assumptions: **$19,311**, against $1,165,500 if
  everything were approved.

## Caveats

- The low review threshold (about 1%) comes from the cost asymmetry: a
  missed fraud costs on average hundreds of dollars, a review $3. With a
  stricter review cap the band narrows.
- Simulated data: the model leans on amount and category
  (`docs/shortcut-audit.md`), so these numbers are better than real-world
  ones would be.
- A new model version needs new thresholds; the policy file names the
  model it was chosen for.
