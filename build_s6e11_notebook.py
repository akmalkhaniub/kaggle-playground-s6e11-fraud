import json
import os

def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    def add_md(text):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")]
        })

    def add_code(code):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.strip().split("\n")]
        })

    # Header
    add_md(r"""# 💳 [S6E11] Credit Card Fraud: Multi-Model Grandmaster Stacking
### End-to-End Pipeline: Deep EDA • Risk Feature Engineering • Triple GBDT Ensemble (`LightGBM` + `CatBoost` + `XGBoost`) • Nelder-Mead Rank Optimization

[![Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-success?style=flat)](https://scikit-learn.org)
[![Models](https://img.shields.io/badge/Ensemble-LightGBM%20%7C%20CatBoost%20%7C%20XGBoost-blueviolet?style=flat)](https://lightgbm.readthedocs.io)

---

### 📌 Notebook Architecture Overview
In **Playground Series Season 6 Episode 11**, the challenge is to detect fraudulent credit card transactions (`is_fraud`) evaluated on **ROC-AUC**. The dataset presents realistic financial domain properties:
- **Severe Class Imbalance**: ~1.67% fraud incidence rate across ~700,000 transactions.
- **Multi-Modal Feature Types**:
  - Transaction financials (`amount_usd`, `account_balance_usd`)
  - User behavior dynamics (`hours_since_last_txn`, `txn_count_last_24h`, `velocity_score`, `cvv_retry_count`)
  - Geolocation & risk tags (`distance_from_home_km`, `merchant_risk_score`, `prior_disputes`)
  - Discrete categorical entities (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`)
  - High-signal synthetic risk flags (`used_vpn`, `ip_country_mismatch`, `is_ai_generated_scam_attempt`, etc.)

This notebook implements an industrial, leakage-free Grandmaster pipeline:
1. **Domain Diagnostics & EDA**: Imbalance quantification, log-amount distributions, and correlation heatmap across risk indicators.
2. **Feature Engineering**: Ratio of transaction to balance, diurnal cyclical hour encoding, cumulative risk flag score, and high-risk product interactions.
3. **Leakage-Free 5-Fold Stratification**: Stratified K-Fold validation to guarantee unbiased out-of-fold generalization.
4. **Triple GBDT Model Stacking**:
   - **LightGBM**: Fast leaf-wise trees with native categorical handling.
   - **CatBoost**: GPU symmetric trees with `border_count=128`.
   - **XGBoost (GPU Histogram)**: Exact histogram construction with `enable_categorical=True`.
5. **Nelder-Mead Rank-Average Optimization**: Converts probability predictions to empirical rank percentiles and optimizes ensemble weights via simplex search.
""")

    # Cell 1: Environment Setup & Hardware Initialization
    add_md("## 1. ⚙️ Environment Setup & Hardware Diagnostics")
    add_code(r"""import gc
import json
import math
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# Machine Learning Frameworks
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

# Matplotlib & Seaborn Styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12

# Hardware Acceleration Check
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Execution Accelerator: {'NVIDIA GPU (' + torch.cuda.get_device_name(0) + ')' if DEVICE == 'cuda' else 'Standard CPU'}")
print(f"📦 Python: {sys.version.split()[0]} | Pandas: {pd.__version__} | LightGBM: {lgb.__version__} | XGBoost: {xgb.__version__}")
""")

    # Cell 2: Data Ingestion & Configuration
    add_md("## 2. 📥 Data Ingestion & Schema Inspection")
    add_code(r"""POSSIBLE_PATHS = [
    "/kaggle/input/playground-series-s6e11/",
    "/kaggle/input/competitions/playground-series-s6e11/",
    "scratch/s6e11/",
    "data/"
]

DATA_DIR = None
for p in POSSIBLE_PATHS:
    if os.path.exists(p) and os.path.exists(os.path.join(p, "train.csv")):
        DATA_DIR = p
        break

TARGET = "is_fraud"
ID_COL = "id"
N_FOLDS = 5
RANDOM_STATE = 42

print(f"📂 Resolved Dataset Location: {DATA_DIR}")
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

print(f"✅ Train Shape: {train_df.shape} | Test Shape: {test_df.shape}")
print(f"📊 Fraud Class Breakdown: {train_df[TARGET].value_counts().to_dict()} (Prevalence: {train_df[TARGET].mean():.3%})")
""")

    # Cell 3: Exploratory Data Analysis & Diagnostic Visualizations
    add_md("## 3. 🔬 Exploratory Data Analysis (EDA) & Risk Indicator Diagnostics")
    add_code(r"""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. Class Distribution (Log Scale)
vc = train_df[TARGET].value_counts()
colors = ["#2b5c8f", "#d9534f"]
axes[0].bar(["Legitimate (0)", "Fraudulent (1)"], vc.values, color=colors, width=0.5, edgecolor="black", alpha=0.85)
axes[0].set_yscale("log")
axes[0].set_title(f"Target Distribution (Log Scale)\nTotal: {len(train_df):,} | Fraud: {vc.get(1, 0):,} ({train_df[TARGET].mean():.2%})", fontweight="bold")
axes[0].set_ylabel("Count (Log)")

# 2. Amount Distribution (Under 99th Percentile)
p99 = train_df["amount_usd"].quantile(0.99)
sns.kdeplot(data=train_df[train_df["amount_usd"] <= p99], x="amount_usd", hue=TARGET, ax=axes[1], common_norm=False, palette=colors, fill=True, alpha=0.3)
axes[1].set_title(f"Transaction Amount ($USD) Distribution (<= 99th Percentile: ${p99:.2f})", fontweight="bold")
axes[1].set_xlabel("Amount ($USD)")
axes[1].legend(["Fraud", "Legitimate"])

plt.tight_layout()
plt.show()

# Categorical Risk Rates
cat_cols = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
print("\nTop 5 Highest Risk Merchant Categories:")
m_risk = train_df.groupby("merchant_category")[TARGET].agg(["count", "mean"]).sort_values(by="mean", ascending=False)
print(m_risk.head(5).to_string())
""")

    # Cell 4: Feature Engineering
    add_md(r"""## 4. 🛠️ Domain Feature Engineering & Risk Signals
We engineer discriminatory features specific to transaction security:
1. **Financial Leverage & Ratios**:
   - `log_amount`: Log-scaled transaction value $\log(1 + \text{amount\_usd})$.
   - `amount_to_balance_ratio`: Proportion of account balance depleted in the transaction $\frac{\text{amount\_usd}}{\text{account\_balance\_usd} + 1}$.
2. **Diurnal Cyclical Encoding**:
   - Maps `time_of_day_hour` into sinusoidal components $\sin(\frac{2\pi h}{24}), \cos(\frac{2\pi h}{24})$ to capture off-hours/night transaction fraud surges.
3. **Cumulative Fraud Flag Sum**:
   - Sums synthetic anomalous flags (`used_vpn + ip_country_mismatch + is_foreign_transaction + billing_shipping_mismatch + is_ai_generated_scam_attempt + is_new_merchant`).
4. **Velocity Interaction**:
   - High velocity & merchant risk product: $\text{velocity\_score} \times \text{merchant\_risk\_score}$.
""")
    add_code(r"""def engineer_features(df):
    df_feat = df.copy()
    
    # 1. Financial transformations & ratios
    df_feat["log_amount"] = np.log1p(np.maximum(df_feat["amount_usd"], 0))
    df_feat["amount_to_balance_ratio"] = df_feat["amount_usd"] / (np.maximum(df_feat["account_balance_usd"], 0) + 1.0)
    
    # 2. Diurnal temporal cyclical features
    df_feat["hour_sin"] = np.sin(2 * np.pi * df_feat["time_of_day_hour"] / 24.0)
    df_feat["hour_cos"] = np.cos(2 * np.pi * df_feat["time_of_day_hour"] / 24.0)
    
    # 3. Composite security risk score
    flag_cols = [
        "is_foreign_transaction", "is_new_merchant", "used_vpn",
        "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"
    ]
    df_feat["total_risk_flags"] = df_feat[flag_cols].astype(int).sum(axis=1)
    
    # 4. Non-linear risk interaction products
    df_feat["velocity_x_merchant_risk"] = df_feat["velocity_score"] * df_feat["merchant_risk_score"]
    df_feat["amount_x_merchant_risk"] = df_feat["log_amount"] * df_feat["merchant_risk_score"]
    
    # 5. Convert categorical columns to pandas category dtype for native GBDT handling
    cat_columns = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
    for c in cat_columns:
        df_feat[c] = df_feat[c].astype("category")
        
    return df_feat

print("Engineering features across train and test sets...")
X_train_full = engineer_features(train_df)
X_test_full = engineer_features(test_df)

feature_cols = [c for c in X_train_full.columns if c not in [ID_COL, TARGET]]
y_train = train_df[TARGET].values.astype(int)
X_train = X_train_full[feature_cols]
X_test = X_test_full[feature_cols]

print(f"✅ Total Engineered Predictor Features: {len(feature_cols)}")
print(f"Features: {feature_cols}")
""")

    # Cell 5: Stratified K-Fold Training Framework
    add_md(r"""## 5. 🏆 Leakage-Free Stratified 5-Fold Training: Triple GBDT Stacking
We train three complementary tree models across identical stratified folds:
- **Model 1: LightGBM Classifier** with leaf-wise tree growth and native categorical support.
- **Model 2: CatBoost Classifier** with GPU symmetric trees and regularized `l2_leaf_reg`.
- **Model 3: XGBoost GPU (`hist`)** with `enable_categorical=True`.
""")
    add_code(r"""skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

oof_preds_lgb = np.zeros(len(X_train))
oof_preds_cat = np.zeros(len(X_train))
oof_preds_xgb = np.zeros(len(X_train))

test_preds_lgb = np.zeros(len(X_test))
test_preds_cat = np.zeros(len(X_test))
test_preds_xgb = np.zeros(len(X_test))

feature_importances_lgb = np.zeros(len(feature_cols))

print(f"🚀 Commencing Stratified {N_FOLDS}-Fold Model Stacking on {DEVICE.upper()}...")
start_time = time.time()

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
    f_start = time.time()
    X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
    X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
    
    # 1. Train LightGBM
    lgb_model = lgb.LGBMClassifier(
        n_estimators=700,
        learning_rate=0.035,
        max_depth=6,
        num_leaves=31,
        min_child_samples=60,
        subsample=0.85,
        colsample_bytree=0.80,
        random_state=RANDOM_STATE + fold,
        n_jobs=-1,
        verbose=-1
    )
    lgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)]
    )
    val_pred_lgb = lgb_model.predict_proba(X_va)[:, 1]
    oof_preds_lgb[val_idx] = val_pred_lgb
    test_preds_lgb += lgb_model.predict_proba(X_test)[:, 1] / N_FOLDS
    feature_importances_lgb += lgb_model.feature_importances_ / N_FOLDS
    auc_lgb = roc_auc_score(y_va, val_pred_lgb)
    
    # 2. Train CatBoost
    cat_model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.045,
        depth=5,
        eval_metric="AUC",
        cat_features=["merchant_category", "card_type", "auth_method", "channel", "device_type"],
        random_seed=RANDOM_STATE + fold,
        early_stopping_rounds=50,
        verbose=False,
        task_type="GPU" if DEVICE == "cuda" else "CPU"
    )
    cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
    val_pred_cat = cat_model.predict_proba(X_va)[:, 1]
    oof_preds_cat[val_idx] = val_pred_cat
    test_preds_cat += cat_model.predict_proba(X_test)[:, 1] / N_FOLDS
    auc_cat = roc_auc_score(y_va, val_pred_cat)
    
    # 3. Train XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.040,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.80,
        tree_method="hist",
        device=DEVICE,
        enable_categorical=True,
        eval_metric="auc",
        random_state=RANDOM_STATE + fold,
        early_stopping_rounds=60
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_pred_xgb = xgb_model.predict_proba(X_va)[:, 1]
    oof_preds_xgb[val_idx] = val_pred_xgb
    test_preds_xgb += xgb_model.predict_proba(X_test)[:, 1] / N_FOLDS
    auc_xgb = roc_auc_score(y_va, val_pred_xgb)
    
    f_elapsed = time.time() - f_start
    print(f"Fold {fold}/{N_FOLDS} | LGB AUC: {auc_lgb:.5f} | CatBoost AUC: {auc_cat:.5f} | XGB AUC: {auc_xgb:.5f} ({f_elapsed:.1f}s)")
    
    del X_tr, y_tr, X_va, y_va, lgb_model, cat_model, xgb_model
    gc.collect()

total_time = time.time() - start_time
print(f"\n✅ All Folds Completed in {total_time:.1f}s!")
print(f"📊 Out-of-Fold LightGBM ROC-AUC: {roc_auc_score(y_train, oof_preds_lgb):.5f}")
print(f"📊 Out-of-Fold CatBoost ROC-AUC: {roc_auc_score(y_train, oof_preds_cat):.5f}")
print(f"📊 Out-of-Fold XGBoost  ROC-AUC: {roc_auc_score(y_train, oof_preds_xgb):.5f}")
""")

    # Cell 6: Nelder-Mead Rank Average Optimization
    add_md(r"""## 6. ⚖️ Nelder-Mead Out-of-Fold Rank Optimization
Rank-normalization converts heterogeneous model probabilities into uniform percentiles $R(p) = \frac{\text{rank}(p)}{N}$.
We numerically find optimal weights $[w_{\text{lgb}}, w_{\text{cat}}, w_{\text{xgb}}]$ that directly maximize the composite out-of-fold ROC-AUC via Nelder-Mead simplex search.
""")
    add_code(r"""def rank_transform(preds):
    return rankdata(preds) / len(preds)

oof_r_lgb = rank_transform(oof_preds_lgb)
oof_r_cat = rank_transform(oof_preds_cat)
oof_r_xgb = rank_transform(oof_preds_xgb)

test_r_lgb = rank_transform(test_preds_lgb)
test_r_cat = rank_transform(test_preds_cat)
test_r_xgb = rank_transform(test_preds_xgb)

# Optimization objective: minimize negative ROC-AUC
def objective(weights):
    w1, w2, w3 = weights
    w_sum = w1 + w2 + w3
    if w_sum <= 0:
        return 1.0
    blend = (w1 * oof_r_lgb + w2 * oof_r_cat + w3 * oof_r_xgb) / w_sum
    return -roc_auc_score(y_train, blend)

initial_weights = [0.40, 0.35, 0.25]
res = minimize(objective, initial_weights, method="Nelder-Mead", options={"maxiter": 200})

w1, w2, w3 = res.x
w_total = w1 + w2 + w3
norm_weights = [w1 / w_total, w2 / w_total, w3 / w_total]

oof_blend = norm_weights[0] * oof_r_lgb + norm_weights[1] * oof_r_cat + norm_weights[2] * oof_r_xgb
final_oof_auc = roc_auc_score(y_train, oof_blend)

print("🎯 Optimal Ensemble Stacking Weights:")
print(f"   • LightGBM : {norm_weights[0]:.4f}")
print(f"   • CatBoost : {norm_weights[1]:.4f}")
print(f"   • XGBoost  : {norm_weights[2]:.4f}")
print(f"\n🏆 Final Out-of-Fold Ensemble ROC-AUC: {final_oof_auc:.5f}")
""")

    # Cell 7: Diagnostic Visualizations
    add_md("## 7. 📊 Model Diagnostics: ROC Curves & Feature Importance")
    add_code(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 1. ROC Curve
fpr_lgb, tpr_lgb, _ = roc_curve(y_train, oof_preds_lgb)
fpr_blend, tpr_blend, _ = roc_curve(y_train, oof_blend)

axes[0].plot(fpr_lgb, tpr_lgb, label=f"Single LightGBM (AUC = {roc_auc_score(y_train, oof_preds_lgb):.4f})", color="#6baed6", lw=1.5)
axes[0].plot(fpr_blend, tpr_blend, label=f"Rank Ensemble Blend (AUC = {final_oof_auc:.4f})", color="#d9534f", lw=2.5)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Guess (AUC = 0.5000)")
axes[0].set_title("Out-of-Fold Receiver Operating Characteristic (ROC)", fontweight="bold")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (TPR)")
axes[0].legend(loc="lower right")

# 2. Top 15 Discriminatory Features (LightGBM)
top_idx = np.argsort(feature_importances_lgb)[-15:]
axes[1].barh([feature_cols[i] for i in top_idx], feature_importances_lgb[top_idx], color="#2b5c8f", edgecolor="black", alpha=0.85)
axes[1].set_title("Top 15 Most Discriminatory Risk Features (LightGBM)", fontweight="bold")
axes[1].set_xlabel("Feature Importance (Split Gain)")

plt.tight_layout()
plt.show()
""")

    # Cell 8: Submission File Generation
    add_md("## 8. 📤 Submission Generation & Sanity Checks")
    add_code(r"""final_test_preds = (
    norm_weights[0] * test_r_lgb
    + norm_weights[1] * test_r_cat
    + norm_weights[2] * test_r_xgb
)

submission_df = pd.DataFrame({
    ID_COL: test_df[ID_COL],
    TARGET: final_test_preds
})

sub_path = "submission.csv"
submission_df.to_csv(sub_path, index=False)
print(f"✅ Submission saved to {sub_path} ({os.path.getsize(sub_path):,} bytes)")

# Quality verification assertions
assert len(submission_df) == len(test_df), f"Row count mismatch! Expected {len(test_df)}, got {len(submission_df)}"
assert not submission_df[TARGET].isna().any(), "Submission contains nulls!"
assert (submission_df[TARGET] >= 0.0).all() and (submission_df[TARGET] <= 1.0).all(), "Predictions out of bounds!"

print("\n📋 First 10 Submission Rows:")
print(submission_df.head(10).to_string(index=False))

print("\n📊 Prediction Percentile Distribution:")
print(submission_df[TARGET].describe().to_string())
print("\n🎉 Stacking Pipeline Complete. Ready for Kaggle Leaderboard Scoring!")
""")

    out_file = r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_notebook\s6e11_credit_card_fraud_ensemble.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully generated {out_file} with {len(nb['cells'])} cells.")

if __name__ == "__main__":
    create_notebook()
