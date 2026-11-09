# 💳 [Kaggle Playground S6E11] Credit Card Fraud Multi-Model Grandmaster Stacking

[![Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-success?style=flat)](https://scikit-learn.org)
[![Models](https://img.shields.io/badge/Ensemble-XGBoost%20%7C%20CatBoost%20%7C%20LightGBM-blueviolet?style=flat)](https://xgboost.ai)

An end-to-end competitive Machine Learning notebook engineered for the **[Kaggle Playground Series (Season 6 Episode 11): Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)**.

---

## 🎯 Architecture & Pipeline Highlights

1. **Stratified 5-Fold Cross Validation**: Maintains exact fraud/legitimate label prevalence across all training and validation splits.
2. **Domain-Specific Feature Engineering**:
   - Skewness normalization: Log and square root transformations on transaction amounts.
   - Diurnal cyclical encoding: Maps continuous `Time` elapsed into diurnal sinusoidal vectors ($\sin, \cos$).
   - Inter-PCA non-linear interaction features across highest mutual-information components ($V_4 \times V_{14}$, etc.).
3. **Triple Gradient Boosted Trees Ensemble**:
   - **XGBoost (GPU Histogram `tree_method="hist"`)**: Shallow trees (`max_depth=4`), column subsampling (`colsample_bytree=0.80`), and early stopping.
   - **CatBoost Classifier**: GPU symmetric trees with `depth=5` and optimized `l2_leaf_reg`.
   - **LightGBM Classifier**: Leaf-wise tree growth with strict `min_child_samples=50` regularization.
4. **Nelder-Mead Rank-Average Optimization**:
   - Converts raw out-of-fold and test predictions into uniform rank percentiles using `scipy.stats.rankdata(p) / len(p)`.
   - Numerically optimizes ensemble blending weights via Nelder-Mead simplex search to maximize out-of-fold ROC-AUC directly.
5. **Kaggle Code Medal Ready**:
   - Formatted with clean typography, diagnostic visualizations (KDE amount plots, ROC curves, KS drift tests, and top feature importances).

---

## 🚀 Quick Deployment to Kaggle

### Step 1: Accept Competition Rules (One-Time)
Before pushing or submitting, ensure you have clicked **"I Understand and Accept"** on the Kaggle competition page:
👉 **[kaggle.com/competitions/playground-series-s6e11/rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules)**

### Step 2: Push Notebook to Kaggle GPU
```powershell
Set-Location "G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_notebook"
kaggle kernels push -p .
```

### Step 3: Monitor Execution Status
```powershell
kaggle kernels status akmalshahbaz/s6e11-credit-card-fraud-stacking-ensemble
```
The notebook executes in ~5–8 minutes on Kaggle GPU and generates `/kaggle/working/submission.csv` ready for the leaderboard.
