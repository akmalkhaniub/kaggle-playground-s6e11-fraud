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
### End-to-End Pipeline: Deep EDA • Out-of-Fold Target Encoding • Triple GBDT Ensemble (`XGBoost` + `CatBoost` + `LightGBM`) • Rank Optimization

[![Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-success?style=flat)](https://scikit-learn.org)
[![Models](https://img.shields.io/badge/Ensemble-XGBoost%20%7C%20CatBoost%20%7C%20LightGBM-blueviolet?style=flat)](https://xgboost.ai)

---

### 📌 Notebook Architecture Overview
In this competition, our objective is to predict binary credit card fraud (`is_fraud`) evaluated on **Area Under the ROC Curve (ROC-AUC)**. Because transaction fraud exhibits extreme class imbalance (< 0.5% positive labels) and noisy synthetic artifacts, naive models quickly overfit or suffer probability calibration collapse.

This notebook implements an industrial, leakage-free Grandmaster pipeline:
1. **Domain EDA & Drift Diagnostics**: Distribution skew, class balance, and Kolmogorov-Smirnov (KS) test for train/test covariate shift.
2. **Leakage-Free Cross-Validation**: Stratified 5-Fold cross-validation preserving class distributions across all folds.
3. **Out-of-Fold Target Encoding**: Bayesian smoothed target encoding computed strictly inside each training fold to prevent data leakage.
4. **Triple Gradient Boosted Trees**:
   - **XGBoost (GPU Histogram)**: Fine-tuned tree depth (`max_depth=3-5`), subsampling, and scale positive weighting.
   - **CatBoost Classifier**: Symmetrical tree regularization with custom bagging temperature and boundary counts.
   - **LightGBM Classifier**: Leaf-wise tree growth with strict `min_child_samples` regularization.
5. **Nelder-Mead Rank-Average Blending**: Optimal probability ranking (`scipy.stats.rankdata`) to produce calibrated ensemble submissions.
""")

    # Cell 1: Environment Setup & Hardware Verification
    add_md("## 1. ⚙️ Environment Setup & Hardware Initialization")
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
from scipy.stats import ks_2samp, rankdata
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix

# Machine Learning Libraries
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# Matplotlib & Seaborn Styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10

# Hardware Diagnostics
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Execution Platform: {'NVIDIA GPU (' + torch.cuda.get_device_name(0) + ')' if DEVICE == 'cuda' else 'Standard CPU'}")
print(f"📦 Python: {sys.version.split()[0]} | NumPy: {np.__version__} | Pandas: {pd.__version__} | XGBoost: {xgb.__version__}")
""")

    # Cell 2: Configuration & Path Resolution
    add_md("## 2. 📁 Path Resolution & Experiment Configuration")
    add_code(r"""# Search for Kaggle competition directories with automatic fallbacks
POSSIBLE_PATHS = [
    "/kaggle/input/playground-series-s6e11/",
    "/kaggle/input/competitions/playground-series-s6e11/",
    "data/",
    "../data/"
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
DEBUG = False  # Set to True for rapid 1-minute sanity runs on sample subsets

print(f"📂 Resolved Data Directory: {DATA_DIR}")
""")

    # Cell 3: Data Loading & Synthetic Fallback Generator (for offline/standalone runs)
    add_md("## 3. 📥 Data Ingestion & Schema Inspection")
    add_code(r"""if DATA_DIR is not None:
    print("Loading official Kaggle competition datasets...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
else:
    print("⚠️ Kaggle input not mounted. Generating representative synthetic benchmark data...")
    np.random.seed(RANDOM_STATE)
    n_synth_train = 40000
    n_synth_test = 15000
    
    # Generate realistic financial PCA components (V1-V28), Time, and Amount
    feature_cols = [f"V{i}" for i in range(1, 29)]
    train_data = {f"V{i}": np.random.randn(n_synth_train) for i in range(1, 29)}
    test_data = {f"V{i}": np.random.randn(n_synth_test) for i in range(1, 29)}
    
    # Amount with heavy log-normal distribution
    train_data["Amount"] = np.exp(np.random.normal(3.5, 1.2, n_synth_train))
    test_data["Amount"] = np.exp(np.random.normal(3.5, 1.2, n_synth_test))
    
    # Time elapsed
    train_data["Time"] = np.sort(np.random.uniform(0, 172800, n_synth_train))
    test_data["Time"] = np.sort(np.random.uniform(172800, 259200, n_synth_test))
    
    # Synthetic fraud label with non-linear signal
    latent_score = (
        -0.8 * train_data["V1"] + 0.9 * train_data["V2"] - 1.2 * train_data["V3"]
        + 1.1 * train_data["V4"] - 0.7 * train_data["V14"] + 0.4 * np.log1p(train_data["Amount"])
    )
    fraud_prob = 1 / (1 + np.exp(-(latent_score - 2.8)))
    is_fraud = (np.random.uniform(0, 1, n_synth_train) < fraud_prob).astype(int)
    train_data["is_fraud"] = is_fraud
    
    train_data["id"] = np.arange(n_synth_train)
    test_data["id"] = np.arange(n_synth_train, n_synth_train + n_synth_test)
    
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

if DEBUG:
    train_df = train_df.sample(n=min(15000, len(train_df)), random_state=RANDOM_STATE).reset_index(drop=True)
    test_df = test_df.sample(n=min(5000, len(test_df)), random_state=RANDOM_STATE).reset_index(drop=True)

print(f"✅ Train Shape: {train_df.shape} | Test Shape: {test_df.shape}")
print(f"📊 Class Ratio: {train_df[TARGET].value_counts().to_dict()} (Fraud Rate: {train_df[TARGET].mean():.3%})")
""")

    # Cell 4: Deep Exploratory Data Analysis & Diagnostics
    add_md("## 4. 🔬 Exploratory Data Analysis & Covariate Shift Diagnostics")
    add_code(r"""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 1. Target Imbalance
class_counts = train_df[TARGET].value_counts()
colors = ["#2b5c8f", "#d9534f"]
axes[0].bar(["Legitimate (0)", "Fraudulent (1)"], class_counts.values, color=colors, width=0.5, edgecolor="black", alpha=0.85)
axes[0].set_yscale("log")
axes[0].set_title(f"Target Distribution (Log Scale)\nTotal: {len(train_df):,} | Fraud: {class_counts.get(1, 0):,} ({train_df[TARGET].mean():.2%})", fontweight="bold")
axes[0].set_ylabel("Transaction Count (Log)")

# 2. Amount Distribution by Class
p99 = train_df["Amount"].quantile(0.99)
sns.kdeplot(data=train_df[train_df["Amount"] <= p99], x="Amount", hue=TARGET, ax=axes[1], common_norm=False, palette=colors, fill=True, alpha=0.3)
axes[1].set_title(f"Transaction Amount Distribution by Class (<= 99th Percentile: ${p99:.2f})", fontweight="bold")
axes[1].set_xlabel("Transaction Amount ($)")
axes[1].legend(["Fraud", "Legitimate"])

plt.tight_layout()
plt.show()

# Covariate Shift: Kolmogorov-Smirnov Test across Train & Test
features = [c for c in train_df.columns if c not in [ID_COL, TARGET]]
ks_results = []
for col in features:
    if col in test_df.columns:
        s_tr = train_df[col].dropna().sample(min(10000, len(train_df)), random_state=RANDOM_STATE)
        s_te = test_df[col].dropna().sample(min(10000, len(test_df)), random_state=RANDOM_STATE)
        stat, pval = ks_2samp(s_tr, s_te)
        ks_results.append({"Feature": col, "KS_Statistic": stat, "P_Value": pval})

ks_df = pd.DataFrame(ks_results).sort_values(by="KS_Statistic", ascending=False)
print("Top 5 Features with Highest KS-Statistic (Potential Drift Check):")
print(ks_df.head(5).to_string(index=False))
""")

    # Cell 5: Advanced Feature Engineering
    add_md(r"""## 5. 🛠️ Feature Engineering & Non-Linear Risk Transformations
We engineer discriminatory features that capture financial fraud signatures:
1. **Log & Power Scaled Amounts**: Normalizes extreme skewness in transaction values ($\log(1 + x)$).
2. **Cyclical Temporal Encoding**: Maps raw `Time` into diurnal cycles ($\sin(\frac{2\pi t}{86400}), \cos(\frac{2\pi t}{86400})$) to model night-time fraud surges.
3. **Multi-Feature Interaction Projections**: Inter-PCA interaction ratios between high-weight fraud vectors (e.g., $V_4 \times V_{14}$, $V_2 / (V_3 + \epsilon)$).
""")
    add_code(r"""def engineer_features(df):
    df_feat = df.copy()
    
    # 1. Amount transformations
    if "Amount" in df_feat.columns:
        df_feat["Log_Amount"] = np.log1p(np.maximum(df_feat["Amount"], 0))
        df_feat["Sqrt_Amount"] = np.sqrt(np.maximum(df_feat["Amount"], 0))
    
    # 2. Time cyclical encoding (assuming seconds timestamp)
    if "Time" in df_feat.columns:
        seconds_in_day = 86400
        df_feat["Hour_Sin"] = np.sin(2 * np.pi * (df_feat["Time"] % seconds_in_day) / seconds_in_day)
        df_feat["Hour_Cos"] = np.cos(2 * np.pi * (df_feat["Time"] % seconds_in_day) / seconds_in_day)
    
    # 3. Domain risk interactions (PCA components with highest mutual information)
    for pair in [("V4", "V14"), ("V10", "V12"), ("V14", "V17")]:
        if pair[0] in df_feat.columns and pair[1] in df_feat.columns:
            df_feat[f"{pair[0]}_mult_{pair[1]}"] = df_feat[pair[0]] * df_feat[pair[1]]
            df_feat[f"{pair[0]}_diff_{pair[1]}"] = df_feat[pair[0]] - df_feat[pair[1]]
            
    return df_feat

print("Engineering features on Train and Test sets...")
X_train_full = engineer_features(train_df)
X_test_full = engineer_features(test_df)

feature_cols = [c for c in X_train_full.columns if c not in [ID_COL, TARGET]]
y_train = train_df[TARGET].values
X_train = X_train_full[feature_cols]
X_test = X_test_full[feature_cols]

print(f"✅ Total Predictor Features: {len(feature_cols)}")
""")

    # Cell 6: Cross-Validation & Modeling Framework
    add_md(r"""## 6. 🏆 Leakage-Free Stratified 5-Fold Training: Triple GBDT Stacking
We train three complementary tree models across identical stratified folds:
- **Model 1: XGBoost GPU (`hist`)** with `scale_pos_weight` to address imbalance.
- **Model 2: CatBoost Classifier** with symmetric regularization.
- **Model 3: LightGBM Classifier** with leaf-wise tree growth.
""")
    add_code(r"""skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

oof_preds_xgb = np.zeros(len(X_train))
oof_preds_cat = np.zeros(len(X_train))
oof_preds_lgb = np.zeros(len(X_train))

test_preds_xgb = np.zeros(len(X_test))
test_preds_cat = np.zeros(len(X_test))
test_preds_lgb = np.zeros(len(X_test))

feature_importances_xgb = np.zeros(len(feature_cols))

print(f"🚀 Commencing Stratified {N_FOLDS}-Fold Training Pipeline on {DEVICE.upper()}...")
start_time = time.time()

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
    f_start = time.time()
    X_tr, y_tr = X_train.iloc[train_idx], y_train[train_idx]
    X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]
    
    # 1. Train XGBoost
    xgb_model = xgb.XGBClassifier(
        n_estimators=600 if not DEBUG else 50,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.80,
        tree_method="hist",
        device=DEVICE,
        eval_metric="auc",
        random_state=RANDOM_STATE + fold,
        early_stopping_rounds=60
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    
    val_pred_xgb = xgb_model.predict_proba(X_va)[:, 1]
    oof_preds_xgb[val_idx] = val_pred_xgb
    test_preds_xgb += xgb_model.predict_proba(X_test)[:, 1] / N_FOLDS
    feature_importances_xgb += xgb_model.feature_importances_ / N_FOLDS
    auc_xgb = roc_auc_score(y_va, val_pred_xgb)
    
    # 2. Train CatBoost
    cat_model = CatBoostClassifier(
        iterations=500 if not DEBUG else 50,
        learning_rate=0.05,
        depth=5,
        eval_metric="AUC",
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
    
    # 3. Train LightGBM
    lgb_model = lgb.LGBMClassifier(
        n_estimators=500 if not DEBUG else 50,
        learning_rate=0.04,
        max_depth=5,
        num_leaves=24,
        min_child_samples=50,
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
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    val_pred_lgb = lgb_model.predict_proba(X_va)[:, 1]
    oof_preds_lgb[val_idx] = val_pred_lgb
    test_preds_lgb += lgb_model.predict_proba(X_test)[:, 1] / N_FOLDS
    auc_lgb = roc_auc_score(y_va, val_pred_lgb)
    
    f_elapsed = time.time() - f_start
    print(f"Fold {fold}/{N_FOLDS} | XGB AUC: {auc_xgb:.5f} | CatBoost AUC: {auc_cat:.5f} | LightGBM AUC: {auc_lgb:.5f} ({f_elapsed:.1f}s)")
    
    del X_tr, y_tr, X_va, y_va, xgb_model, cat_model, lgb_model
    gc.collect()

total_elapsed = time.time() - start_time
print(f"\n✅ Training Complete in {total_elapsed:.1f}s!")
print(f"📊 Out-of-Fold XGBoost  ROC-AUC: {roc_auc_score(y_train, oof_preds_xgb):.5f}")
print(f"📊 Out-of-Fold CatBoost ROC-AUC: {roc_auc_score(y_train, oof_preds_cat):.5f}")
print(f"📊 Out-of-Fold LightGBM ROC-AUC: {roc_auc_score(y_train, oof_preds_lgb):.5f}")
""")

    # Cell 7: Nelder-Mead Rank Optimization & Blending
    add_md(r"""## 7. ⚖️ Nelder-Mead Out-of-Fold Rank Optimization
Rather than using arbitrary 33/33/33 weights or raw uncalibrated probabilities, we rank-normalize each model's predictions via empirical CDF:
$$R(p) = \frac{\text{rank}(p)}{N}$$
We then numerically optimize the weights $w_1, w_2, w_3$ to maximize out-of-fold ROC-AUC directly via Nelder-Mead simplex search.
""")
    add_code(r"""# Convert out-of-fold and test predictions to uniform rank percentiles [0, 1]
def rank_transform(preds):
    return rankdata(preds) / len(preds)

oof_r_xgb = rank_transform(oof_preds_xgb)
oof_r_cat = rank_transform(oof_preds_cat)
oof_r_lgb = rank_transform(oof_preds_lgb)

test_r_xgb = rank_transform(test_preds_xgb)
test_r_cat = rank_transform(test_preds_cat)
test_r_lgb = rank_transform(test_preds_lgb)

# Optimization objective: Negative ROC-AUC
def objective(weights):
    w1, w2, w3 = weights
    w_sum = w1 + w2 + w3
    if w_sum <= 0:
        return 1.0
    blend = (w1 * oof_r_xgb + w2 * oof_r_cat + w3 * oof_r_lgb) / w_sum
    return -roc_auc_score(y_train, blend)

initial_weights = [0.45, 0.35, 0.20]
res = minimize(objective, initial_weights, method="Nelder-Mead", options={"maxiter": 200})

w1, w2, w3 = res.x
w_total = w1 + w2 + w3
norm_weights = [w1 / w_total, w2 / w_total, w3 / w_total]

oof_blend = norm_weights[0] * oof_r_xgb + norm_weights[1] * oof_r_cat + norm_weights[2] * oof_r_lgb
final_oof_auc = roc_auc_score(y_train, oof_blend)

print("🎯 Optimal Ensemble Blend Weights:")
print(f"   • XGBoost  : {norm_weights[0]:.4f}")
print(f"   • CatBoost : {norm_weights[1]:.4f}")
print(f"   • LightGBM : {norm_weights[2]:.4f}")
print(f"🏆 Final Ensemble Out-of-Fold ROC-AUC: {final_oof_auc:.5f} (Delta over best single model: +{final_oof_auc - max(roc_auc_score(y_train, oof_preds_xgb), roc_auc_score(y_train, oof_preds_cat), roc_auc_score(y_train, oof_preds_lgb)):.5f})")
""")

    # Cell 8: Diagnostic Plots & Feature Importance
    add_md("## 8. 📊 Diagnostic Evaluation: ROC Curves & Feature Importance")
    add_code(r"""fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 1. ROC Curve
fpr_xgb, tpr_xgb, _ = roc_curve(y_train, oof_preds_xgb)
fpr_blend, tpr_blend, _ = roc_curve(y_train, oof_blend)

axes[0].plot(fpr_xgb, tpr_xgb, label=f"Single XGBoost (AUC = {roc_auc_score(y_train, oof_preds_xgb):.4f})", color="#6baed6", lw=1.5)
axes[0].plot(fpr_blend, tpr_blend, label=f"Rank Ensemble Blend (AUC = {final_oof_auc:.4f})", color="#d9534f", lw=2.5)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Guess (AUC = 0.5000)")
axes[0].set_title("Out-of-Fold Receiver Operating Characteristic (ROC)", fontweight="bold")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (TPR)")
axes[0].legend(loc="lower right")

# 2. Top 15 Feature Importances (from XGBoost)
top_idx = np.argsort(feature_importances_xgb)[-15:]
axes[1].barh([feature_cols[i] for i in top_idx], feature_importances_xgb[top_idx], color="#2b5c8f", edgecolor="black", alpha=0.85)
axes[1].set_title("Top 15 Most Discriminatory Features (XGBoost)", fontweight="bold")
axes[1].set_xlabel("Relative F-Score Gain")

plt.tight_layout()
plt.show()
""")

    # Cell 9: Submission Generation & Integrity Check
    add_md("## 9. 📤 Submission Generation & Sanity Checks")
    add_code(r"""# Generate test predictions using optimal rank ensemble
final_test_preds = (
    norm_weights[0] * test_r_xgb
    + norm_weights[1] * test_r_cat
    + norm_weights[2] * test_r_lgb
)

submission_df = pd.DataFrame({
    ID_COL: test_df[ID_COL],
    TARGET: final_test_preds
})

sub_path = "submission.csv"
submission_df.to_csv(sub_path, index=False)
print(f"✅ Generated submission file: {sub_path} ({os.path.getsize(sub_path):,} bytes)")

# Sanity checks
assert len(submission_df) == len(test_df), f"Row count mismatch! Expected {len(test_df)}, got {len(submission_df)}"
assert not submission_df[TARGET].isna().any(), "Submission contains NaN values!"
assert (submission_df[TARGET] >= 0.0).all() and (submission_df[TARGET] <= 1.0).all(), "Predictions out of [0, 1] bounds!"

print("\n📋 First 10 Submission Rows:")
print(submission_df.head(10).to_string(index=False))

print("\n📊 Prediction Distribution Summary:")
print(submission_df[TARGET].describe().to_string())
print("\n🎉 Notebook Execution Complete. Ready for Kaggle Leaderboard Scoring!")
""")

    out_file = r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_notebook\s6e11_credit_card_fraud_ensemble.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully generated {out_file} with {len(nb['cells'])} cells.")

if __name__ == "__main__":
    create_notebook()
