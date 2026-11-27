# Kaggle Playground S6E11 — Credit Card Fraud Multi-Family Super-Ensemble

[![Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E11-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e11)
[![Metric](https://img.shields.io/badge/Metric-ROC--AUC-success?style=flat)](https://scikit-learn.org)
[![Public LB](https://img.shields.io/badge/Public%20LB-0.95224-brightgreen?style=flat)](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)

An iterative, 100% self-trained multi-family ensemble pipeline built for **[Kaggle Playground Series S6E11: Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)**.

On 24 Nov 2026 the Kaggle submissions API showed `#58262595` at public ROC AUC **0.95224**. The same day `#58827105` scored **0.95217**. Select those two on the Submission page before 30 Nov 2026, 23:59 UTC. `#58249626` at **0.95208** is the third file.

---

## Verified Leaderboard & Cross-Validation Progression

| Run / Kernel | Key Architecture Changes | Held-Out Outer-CV (5-fold, 3 outer splits) | Public LB | Leaderboard Rank |
|---|---|---|---|---|
| **v7 forward stack** (`#58827105`, [kernel script](kaggle_forward_stack/forward_stack.py)) | 7 of the v6 specialists, logreg `C=0.5`. Membership from logistic AUC on seed 7, `C` from seed 8 | seeds 9 and 11 mean `0.951110` (same seeds, full 22-model `C=0.2`: `0.951098`) | **`0.95217`** | scored 24 Nov 2026; below v6 on the public slice |
| **Baseline v1** (`#58175935`) | Default depth GBDTs rank blend | `~0.9471` | `0.94713` | — |
| **v3** (`#58200604`) | Shallow XGB + CatBoost + frequency encoding | `0.94756` | `0.94767` | `745 / 1,336` |
| **v6 super-stack** (`#58262595`) | 22-model stack, outer-CV `0.951100` | — | **`0.95224`** | highest public score on the account |
| **v5 super-stack** (`#58249626`) | 17-model stack, outer-CV `0.951003` | — | **`0.95208`** | third public score |
| **v4-CPU Fast** (`#58204533`, [notebook](kaggle_cpu_notebook/s6e11_cpu_glm_lgb_fast.ipynb)) | `FLOATS6` digit/leading-digit keys, vectorized 5-way inner m-estimate TE, Orig 20K lookups, Sparse Joint GLM (`0.95013`) + GLM-boosted LightGBM (`0.95054`), 2/3/4-leaf LightGBM, depth-2 XGBoost, HistGB (`l4`), `1.25x` full-data refits | **`0.950777`** (`logreg C=0.05`) | **`0.95150`** | earlier file; the README previously quoted rank 387 / 1,348 for this score |
| **v4-GPU Full** ([notebook](kaggle_notebook/s6e11_credit_card_fraud_ensemble.ipynb)) | Adds GPU depth-2 GLM-boost XGBoost (3s), 5-seed depth-2 XGBoost, depth-1 additive XGBoost, GPU CatBoost (d3 & d4), PyTorch `RealMLP` (`PBLDEmbedding` + `EMA`) | included in `#58262595` | see v6 | kernel last ran 10 Nov |
| **CPU v2 Specialist** ([notebook](kaggle_cpu96_notebook/s6e11_cpu_96k_pair_glm_boost.ipynb)) | 113-key digit trie + 16 curated domain pairs, `C=0.02` Joint GLM, 4-leaf GLM-boost LGBM, 5-leaf Orig+Pair LGBM, HistGB (`l6`), Neural `MLPClassifier` | folded into `#58262595` | see v6 | kernel last ran 11 Nov |
| **GPU Digit-CNN Specialist** ([notebook](kaggle_cnn_notebook/s6e11_gpu_digit_cnn_deepsets.ipynb)) | Target-encoding-free Shared Digit-Character 1D-CNN + Transformer DeepSets reading raw decimal strings + log-numerics + categorical embeddings | folded into `#58262595` | see v6 | kernel last ran 10 Nov |

---

## Architecture Highlights (Zero Leakage + Genuine Family Diversity)

1. **Exact Identical Split Contract (`StratifiedKFold(5, shuffle=True, random_state=42)`)**:
   Every notebook persists aligned `oof_<model>.npy` and `test_<model>.npy` arrays plus `oof_manifest.json`, enabling deterministic local outer-CV combining via [blend_oof_stacker.py](blend_oof_stacker.py).
2. **Digit & Leading-Digit Signal (`FLOATS6`)**:
   Extracts truncated integer/tenth/ten/hundred/modulo/cents and leading-digit keys (`l1`, `l2`, `l3`), encoded via zero-leakage vectorized `np.bincount` 5-way inner cross-fitted m-estimate target encoding inside each training fold.
3. **Sparse Joint GLM + Leak-Free Inner-CV Base Margins**:
   Fits L2 `LogisticRegression` over quantile splines, `OneHotEncoder(min_frequency=5)` exact values/digit keys, categoricals, booleans, and standardized TE logits; feeds unbiased inner-CV margins as `base_margin` / `init_score` to shallow XGBoost & LightGBM learners.
4. **Full-Data Test Refits (`1.25x` Mean Best Iterations)**:
   Refits final GBDT & GLM test models on 100% of training rows so high-cardinality keys (`account_balance_usd`, digit keys) use full population support.
5. **Non-Tree Neural Orthogonal Learners**:
   - **`RealMLP` with `PBLDEmbedding`**: Periodic cosine Fourier embeddings + NTPLinear + Exponential Moving Average weights.
   - **`SharedDigitCNNDeepSets`**: Character-level 1D-CNN over raw CSV numeric strings + `L=13` Transformer DeepSets pooling (zero target encoding).

---

## Reproducing & Stacking Runs

```powershell
# 1. Regenerate notebooks locally
python build_s6e11_cpu_fast.py
python build_s6e11_v4.py
python build_s6e11_cpu_96k.py
python build_s6e11_gpu_cnn.py

# 2. Aggregate & outer-CV stack across downloaded output directories
python blend_oof_stacker.py `
  --y data/y.npy `
  --sample-sub ..\scratch\s6e11_cpu_out\submission.csv `
  --dirs ..\scratch\s6e11_cpu_out ..\scratch\s6e11_gpu_out ..\scratch\s6e11_cpu96_out ..\scratch\s6e11_cnn_out `
  --out ..\scratch\s6e11_super_stack.csv
```

## Score-improvement experiments — 24 November

The controlled representation experiment completed on Kaggle (kernel `akmalshahbaz/s6e11-controlled-probability-stack`, version 2). With the same frozen 22-model pool, native-score and rank-plus-native alternatives failed the preset validation gate. Rank-plus-native confirmation AUCs were 0.9510539171 and 0.9510710595; baseline AUCs were 0.9510962671 and 0.9510913239. No candidate was submitted. The existing public best 0.95224 is unchanged. Full measurements and input hashes are in `kaggle_representation_stack/output_v2/experiment_report.json`.

A second exploratory experiment (`kaggle_interaction_stack`) tests a shallow histogram-gradient-boosted combiner and a fixed 90% logistic / 10% nonlinear decision-score blend. It retains the same model pool and screening gate. Repeated meta-validation on existing OOF predictions is not fully nested validation or independent holdout evidence.

The nonlinear experiment also completed (kernel version 1): fixed linear/nonlinear blend confirmation mean 0.9510827675 versus baseline 0.9510937955. It failed both confirmation splits and was not submitted. Both score-improvement experiments are rejected; no leaderboard increase is claimed. See `score_improvement_results_2026-11-24.json`.
