# Fraud model comparison

Time split: train 2019-01-01 → 2020-03-20 (1,070,966 rows), validation
2020-03-21 → 2020-06-21 (225,709), test 2020-06-21 → 2020-12-31 (555,719,
0.386% fraud). Early stopping on validation only; test scored once.
Accuracy is not reported: with 0.4% fraud it is meaningless.

## Classic models (cloud container, 4 vCPU)

Source: `training/results/model_comparison.json` (`python -m verdict_train.compare`).

| Model | PR-AUC | Brier | Fraud caught at 0.1% false alarms | at 1% | Train |
|---|---|---|---|---|---|
| Logistic regression | 0.512 | 0.00234 | 53.9% | 76.0% | 2 s |
| **LightGBM** | **0.972** | 0.00043 | **96.4%** | 99.2% | 36 s, 646 trees |
| XGBoost | 0.973 | 0.00040 | 96.4% | 99.1% | 52 s, 1,105 trees |

LightGBM and XGBoost are within noise of each other. **LightGBM is kept**:
same quality with about half the trees. Logistic regression is far behind,
so a tree model is justified.

## TabICLv2 (tabular foundation model)

Source: `training/results/tabicl_colab.json`, notebook
`training/notebooks/tabicl_colab.ipynb`, free Colab Tesla T4.

TabICLv2 gets 20,000 training-period rows as context, with fraud
oversampled to 20%; scores are corrected back to the true fraud rate.
To be fair, LightGBM is measured twice: on all training rows and on the
**same** 20,000 context rows. Same test rows for all three.

| Model | PR-AUC | Brier | Fraud caught at 0.1% | at 1% | Predict per row | Memory |
|---|---|---|---|---|---|---|
| LightGBM, all 1.07M train rows | **0.972** | **0.00043** | **96.4%** | **99.2%** | 13.7 µs (CPU) | 2.8 GB process* |
| LightGBM, same 20k rows | 0.962 | 0.00053 | 95.3% | 98.7% | 8.1 µs (CPU) | 2.8 GB process* |
| TabICLv2, 20k context | 0.968 | 0.00050 | 96.0% | 99.0% | 517 µs (T4 GPU) | 10.6 GB GPU peak |

\* Whole notebook process including the 1.85M-row data frame, not the model.

Reading:

- On equal data (20k rows) TabICLv2 beats LightGBM, with no tuning.
- LightGBM trained on all 1.07M rows still wins, by a small margin.
- TabICLv2 needs a GPU and is about 38x slower per row than LightGBM on a
  CPU. The live service has a 0.3 GB CPU budget and a microsecond-level
  scoring path.

**Decision: not used in production.** Measured, compared fairly, and
rejected for cost and latency, not for accuracy.
The LightGBM full-train result in Colab matches the container run exactly
(PR-AUC 0.97203), which is a reproducibility check of the pipeline.
