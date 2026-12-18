# Cells for the TabICLv2 Colab notebook. `# %%` starts a cell; `# %% [markdown]` a text cell.
# build_tabicl_notebook.py inlines the repository's feature code where `{{FILE:...}}` appears.

# %% [markdown]
# # TabICLv2 vs LightGBM on Sparkov (Verdict, Phase 1)
#
# Runs on a free Colab GPU (Runtime → Change runtime type → T4 GPU).
#
# 1. In Colab, open the key icon (Secrets) and add **one** of:
#    - `KAGGLE_API_TOKEN` = your `KGAT_...` token, or
#    - `KAGGLE_USERNAME` and `KAGGLE_KEY` from `kaggle.json`.
#    Turn on "Notebook access" for them.
# 2. Runtime → Run all.
# 3. At the end, copy the printed JSON block back to Claude.
#
# Generated from the repository by `training/notebooks/build_tabicl_notebook.py`.
# Do not edit the feature code here; edit the repository and regenerate.

# %%
CONTEXT_ROWS = 20_000   # TabICL context size; raise if GPU memory allows
CONTEXT_FRAUD_SHARE = 0.20  # fraud is oversampled in the context, then scores are recalibrated
TEST_SAMPLE = None      # None = full test set (555,719 rows); or e.g. 100_000 if time runs out
TEST_CHUNK = 20_000     # TabICL predicts the test set in chunks of this size
SEED = 7

# %%
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q tabicl==2.2.1 lightgbm==4.6.0 pyarrow

# %%
import json
import os

def _have_kaggle_auth():
    return bool(os.environ.get("KAGGLE_API_TOKEN")
                or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))

try:
    from google.colab import userdata
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        try:
            v = userdata.get(k)
            if v:
                os.environ[k] = v.strip()
                print(f"{k}: found")
        except Exception as e:  # SecretNotFoundError, NotebookAccessError, ...
            print(f"{k}: not read ({type(e).__name__})")
except ImportError:
    pass

if not _have_kaggle_auth():
    print("\nNo Kaggle secret could be read. Fix the secret (name, 'Notebook access' on) and rerun,")
    print("or upload kaggle.json now (Kaggle → Settings → API → Create New Token):")
    from google.colab import files
    up = files.upload()
    if "kaggle.json" in up:
        creds = json.loads(up["kaggle.json"])
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = creds["username"], creds["key"]
        print("kaggle.json loaded")

assert _have_kaggle_auth(), "Still no Kaggle credentials; see the messages above"

# %%
{{FILE:training/download_data.py}}

# %%
{{FILE:training/verdict_train/features.py}}

# %%
{{FILE:training/verdict_train/metrics.py}}

# %%
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
main(RAW)  # download_data.main
raw = pd.concat([pd.read_csv(RAW / f, index_col=0) for f in ("fraudTrain.csv", "fraudTest.csv")], ignore_index=True)
t = time.perf_counter()
df = build_features(raw)
print(f"features for {len(df):,} rows in {time.perf_counter() - t:.0f}s")

VAL_START, TEST_START = "2020-03-21", "2020-06-21 12:14:00"
tr, va, te = time_split(df, VAL_START, TEST_START)
if TEST_SAMPLE:
    te = te.sample(TEST_SAMPLE, random_state=SEED)
x_tr, y_tr = tr[FEATURES].to_numpy(), tr.is_fraud.to_numpy()
x_va, y_va = va[FEATURES].to_numpy(), va.is_fraud.to_numpy()
x_te, y_te = te[FEATURES].to_numpy(), te.is_fraud.to_numpy()
train_rate = float(y_tr.mean())
print(len(tr), len(va), len(te), f"train fraud rate {train_rate:.4%}, test {y_te.mean():.4%}")

# Context: the same rows for TabICL and for "LightGBM on the context rows".
rng = np.random.default_rng(SEED)
n_fraud = int(CONTEXT_ROWS * CONTEXT_FRAUD_SHARE)
fraud_idx = rng.choice(np.flatnonzero(y_tr == 1), size=min(n_fraud, int((y_tr == 1).sum())), replace=False)
legit_idx = rng.choice(np.flatnonzero(y_tr == 0), size=CONTEXT_ROWS - len(fraud_idx), replace=False)
ctx = rng.permutation(np.concatenate([fraud_idx, legit_idx]))
x_ctx, y_ctx = x_tr[ctx], y_tr[ctx]
ctx_rate = float(y_ctx.mean())
print(f"context {len(ctx):,} rows, fraud share {ctx_rate:.1%}")


def recalibrate(p, sample_rate, true_rate):
    """Undo the fraud oversampling in the context (prior shift)."""
    a = p * true_rate / sample_rate
    b = (1 - p) * (1 - true_rate) / (1 - sample_rate)
    return a / (a + b)

# %%
import lightgbm as lgb
import psutil

LGB_PARAMS = dict(n_estimators=3000, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
results = {"config": {"context_rows": len(ctx), "context_fraud_share": ctx_rate, "test_rows": len(te),
                      "test_fraud_rate": float(y_te.mean()), "train_fraud_rate": train_rate}}


def run_lgb(name, x, y, sample_rate):
    m = lgb.LGBMClassifier(**LGB_PARAMS)
    t = time.perf_counter()
    m.fit(x, y, eval_set=[(x_va, y_va)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p = m.predict_proba(x_te)[:, 1]
    pred_s = time.perf_counter() - t
    if sample_rate is not None:
        p = recalibrate(p, sample_rate, train_rate)
    results[name] = {**evaluate(y_te, p), "fit_seconds": round(fit_s, 1),
                     "predict_us_per_row": round(pred_s / len(te) * 1e6, 2),
                     "trees": int(m.best_iteration_ or m.n_estimators),
                     "process_rss_mb": round(psutil.Process().memory_info().rss / 1e6)}
    print(name, results[name])


run_lgb("lightgbm_full_train", x_tr, y_tr, None)
run_lgb("lightgbm_context_rows", x_ctx, y_ctx, ctx_rate)

# %%
import torch
from tabicl import TabICLClassifier

torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
clf = TabICLClassifier(random_state=SEED, kv_cache=True)
t = time.perf_counter()
clf.fit(x_ctx, y_ctx)
fit_s = time.perf_counter() - t
probs, t = [], time.perf_counter()
for i in range(0, len(x_te), TEST_CHUNK):
    probs.append(clf.predict_proba(x_te[i:i + TEST_CHUNK])[:, list(clf.classes_).index(1)])
    print(f"{min(i + TEST_CHUNK, len(x_te)):,}/{len(x_te):,} rows, {time.perf_counter() - t:.0f}s", end="\r")
pred_s = time.perf_counter() - t
p = recalibrate(np.concatenate(probs), ctx_rate, train_rate)
results["tabicl_v2"] = {**evaluate(y_te, p), "fit_seconds": round(fit_s, 1),
                        "predict_us_per_row": round(pred_s / len(te) * 1e6, 2),
                        "checkpoint": clf.checkpoint_version,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                        "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else None,
                        "process_rss_mb": round(psutil.Process().memory_info().rss / 1e6)}
print()
print("tabicl_v2", results["tabicl_v2"])

# %%
import json
print(pd.DataFrame({k: v for k, v in results.items() if k != "config"}).T[
    ["pr_auc", "brier", "recall_at_fpr_0.1%", "recall_at_fpr_1%", "predict_us_per_row"]].round(4))
print("\n----- copy everything below this line back to Claude -----")
print(json.dumps(results, indent=2))
