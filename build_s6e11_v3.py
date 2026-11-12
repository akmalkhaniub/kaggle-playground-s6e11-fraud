"""Builds v3 of the S6E11 notebook: shallow, heavily-regularised GBDTs with low learning
rate and long early-stopping (the regime that public CV/LB evidence favours for this
synthetic dataset), plus frequency-encoding features and OOF rank blending."""
import json

OUT = r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_notebook\s6e11_credit_card_fraud_ensemble.ipynb"

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
code = lambda s: cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip()})

md(r"""
# 💳 S6E11 Credit Card Fraud — Shallow-Tree GBDT Ensemble (v3)

**What changed vs v2 (public LB 0.94713):**
- v2 used fairly deep trees (`max_depth` 4–6) with a high learning rate and short early stopping. On this synthetic
  dataset that underfits the smooth signal and overfits noise.
- v3 switches to **very shallow, heavily regularised trees** (XGBoost `max_depth=3`, CatBoost `depth=5` with strong
  `l2_leaf_reg`), **low learning rates**, up to 8k rounds and **300-round early stopping**.
- Adds **frequency encoding** of every raw column (a common signal in Playground synthetic data) and keeps categoricals native.
- Blends models in **rank space** with weights fitted on out-of-fold predictions.
""")

code(r"""
import gc, os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from catboost import CatBoostClassifier
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| xgboost", xgb.__version__)

DATA_DIR = next(p for p in ["/kaggle/input/playground-series-s6e11/", "/kaggle/input/competitions/playground-series-s6e11/"]
                if os.path.exists(os.path.join(p, "train.csv")))
TARGET, ID = "is_fraud", "id"
N_FOLDS, SEED = 5, 42
train = pd.read_csv(DATA_DIR + "train.csv"); test = pd.read_csv(DATA_DIR + "test.csv")
print(train.shape, test.shape, "fraud rate", round(train[TARGET].mean(), 4))
""")

md("## Features: raw + frequency encoding + a few domain ratios")
code(r"""
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
raw_cols = [c for c in test.columns if c != ID]
full = pd.concat([train[raw_cols], test[raw_cols]], axis=0, ignore_index=True)

for c in raw_cols:                                   # frequency encoding on train+test (no target used)
    full[f"{c}_freq"] = full[c].map(full[c].value_counts()).astype("float32")
full["amt_to_bal"] = full["amount_usd"] / (full["account_balance_usd"].clip(lower=0) + 1)
bools = [c for c in raw_cols if full[c].dtype == bool]
full[bools] = full[bools].astype("int8")
full["risk_flags"] = full[bools].sum(axis=1)
for c in CATS:
    full[c] = full[c].astype("category")

X = full.iloc[:len(train)].reset_index(drop=True)
X_test = full.iloc[len(train):].reset_index(drop=True)
y = train[TARGET].astype(int).values
FEATS = list(X.columns)
print(len(FEATS), "features")
""")

md("## 5-fold training: XGBoost (depth 3) + CatBoost (depth 5)")
code(r"""
skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
oof = {"xgb": np.zeros(len(X)), "cat": np.zeros(len(X))}
pred = {"xgb": np.zeros(len(X_test)), "cat": np.zeros(len(X_test))}
t0 = time.time()
for f, (tr, va) in enumerate(skf.split(X, y), 1):
    m = xgb.XGBClassifier(
        n_estimators=8000, learning_rate=0.015, max_depth=3, min_child_weight=9.16,
        subsample=0.95, colsample_bytree=0.58, gamma=0.65, reg_alpha=6.56, reg_lambda=0.01,
        max_bin=256, tree_method="hist", device=DEVICE, enable_categorical=True,
        eval_metric="auc", early_stopping_rounds=300, random_state=SEED + f)
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
    oof["xgb"][va] = m.predict_proba(X.iloc[va])[:, 1]
    pred["xgb"] += m.predict_proba(X_test)[:, 1] / N_FOLDS
    a_x = roc_auc_score(y[va], oof["xgb"][va]); it_x = m.best_iteration
    del m; gc.collect()

    c = CatBoostClassifier(
        iterations=6000, learning_rate=0.04, depth=5, l2_leaf_reg=14.4, random_strength=3.0,
        bagging_temperature=0.07, border_count=196, eval_metric="AUC", od_type="Iter", od_wait=300,
        cat_features=CATS, random_seed=SEED + f, verbose=False,
        task_type="GPU" if DEVICE == "cuda" else "CPU")
    c.fit(X.iloc[tr], y[tr], eval_set=(X.iloc[va], y[va]), use_best_model=True)
    oof["cat"][va] = c.predict_proba(X.iloc[va])[:, 1]
    pred["cat"] += c.predict_proba(X_test)[:, 1] / N_FOLDS
    a_c = roc_auc_score(y[va], oof["cat"][va]); it_c = c.get_best_iteration()
    del c; gc.collect()
    print(f"fold {f}: XGB {a_x:.5f} (it {it_x}) | CAT {a_c:.5f} (it {it_c}) | {time.time()-t0:.0f}s")

for k in oof:
    print(f"OOF {k}: {roc_auc_score(y, oof[k]):.5f}")
""")

md("## Rank blend with OOF-fitted weights")
code(r"""
rk = lambda a: rankdata(a) / len(a)
R = np.column_stack([rk(oof["xgb"]), rk(oof["cat"])])
T = np.column_stack([rk(pred["xgb"]), rk(pred["cat"])])
obj = lambda w: -roc_auc_score(y, R @ (np.abs(w) / np.abs(w).sum()))
w = np.abs(minimize(obj, [0.5, 0.5], method="Nelder-Mead").x); w /= w.sum()
print("weights xgb/cat:", np.round(w, 3), "| blended OOF AUC:", round(-obj(w), 5))

sub = pd.DataFrame({ID: test[ID], TARGET: T @ w})
assert len(sub) == len(test) and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
sub.to_csv("submission.csv", index=False)
np.save("oof_xgb.npy", oof["xgb"]); np.save("oof_cat.npy", oof["cat"])
print(sub.head())
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT, len(cells), "cells")
