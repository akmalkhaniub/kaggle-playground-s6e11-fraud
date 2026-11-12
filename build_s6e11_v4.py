"""Builds v4 of the S6E11 notebook: 100% self-trained multi-family ensemble.

Key upgrades over v3 (Public LB 0.94767):
1. Truncated digit & leading-digit keys on FLOATS6 + vectorized leak-free 5-way inner m-estimate TE (smooth=20 & 100).
2. Original 20k dataset (uditjain13/credit-card-fraud-detection-2026) lookup rates + OOF teacher probability.
3. Sparse Joint GLM (splines + min_freq=5 exact-value & digit-key one-hots + standardized TE logits) with leak-free inner-CV base margins.
4. Shallow trees boosted on Joint GLM logits (XGBoost depth=2 & LightGBM num_leaves=3) + multi-seed bags + 1.25x full-data test refits.
5. Diverse standalone shallow GBDTs (XGB depth 1/2, LGBM leaves 3/4, CatBoost GPU depth 3/4) + pure-PyTorch RealMLP with PBLD periodic embeddings.
6. Nested outer-CV verified meta-stacker (logit-rank Logistic Regression vs rank hill-climb).
"""

import json

OUT = r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_notebook\s6e11_credit_card_fraud_ensemble.ipynb"

cells = []


def md(s: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip()})


md(r"""
# S6E11 Credit Card Fraud — Multi-Family Additive + Shallow-Tree + RealMLP Ensemble (v4)

**Upgrades over v3 (Public LB `0.94767`):**
1. **Digit & Leading-Digit Keys (`FLOATS6`)**: Truncated integer, tenth, ten, cents, and leading 1/2-digit keys encoded via fast 5-way inner cross-fitted m-estimate target encoding (`smooth=20` and `smooth=100`) strictly inside each fold.
2. **Original 20K Dataset Transfer**: Safe smoothed per-value rates + source-trained LightGBM probability (`uditjain13/credit-card-fraud-detection-2026`), excluding exact feature-hash overlaps.
3. **Joint Sparse GLM + Leak-Free GLM-Boosted Trees**: `LogisticRegression(C=0.01)` combining log-scaled numerics, booleans, one-hot categories, quantile splines, sparse one-hots of exact values/digit keys (`min_frequency=5`), and TE logits; inner-cross-fitted logits seed shallow `XGBoost` (`max_depth=2`) and `LightGBM` (`num_leaves=3`) via `base_margin` / `init_score`.
4. **Full-Data Test Refits (`1.25 * mean_best_iter`)**: Final test predictions refitted on 100% of training data so high-cardinality encodings (`account_balance_usd`, digit keys) use full support.
5. **Genuine Multi-Family Diversity**: 10 distinct self-trained models spanning Linear/Spline GLM, GLM-Boosted XGB & LGBM, Bagged Shallow XGB/LGBM, GPU CatBoost (depth 3 & 4), and Standalone PyTorch `RealMLP` (`PBLDEmbedding` + `NTPLinear` + `EMA`), stacked and verified on 3 outer CV splits.
""")

code(r"""
import gc, json, math, os, random, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.special import logit
from scipy.stats import rankdata

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
N_FOLDS = 5
REFIT_MULT = 1.25
TARGET, ID = "is_fraud", "id"

def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)
GPU = torch.cuda.is_available()
DEVICE = "cuda" if GPU else "cpu"
THREADS = os.cpu_count() or 4
T_START = time.time()

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT.mkdir(parents=True, exist_ok=True)
print(f"Device: {DEVICE} | CPU threads: {THREADS} | XGB {xgb.__version__} | LGB {lgb.__version__}")
""")

md("## 1. Load Competition Data & Original 20K Lookup Source")
code(r"""
train_path = next(Path("/kaggle/input").rglob("train.csv"))
COMP_DIR = train_path.parent
train = pd.read_csv(COMP_DIR / "train.csv")
test = pd.read_csv(COMP_DIR / "test.csv")

FEATS = [c for c in test.columns if c != ID]
CATS = train[FEATS].select_dtypes(include=["object", "string", "category"]).columns.tolist()
BOOLS = train[FEATS].select_dtypes(include=["bool"]).columns.tolist()
NUMS = [c for c in FEATS if c not in CATS and c not in BOOLS]
FLOATS6 = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]

y = train[TARGET].astype(np.int64).to_numpy()
N_TR, N_TE = len(train), len(test)
FOLDS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(train, y))
print(f"Train: {train.shape} (fraud={y.mean():.4%}) | Test: {test.shape}")
print(f"Features: {len(NUMS)} numeric, {len(CATS)} categorical, {len(BOOLS)} bool")

# Base DataFrames for trees (bools -> int8, cats -> ordered category)
full_raw = pd.concat([train[FEATS], test[FEATS]], axis=0, ignore_index=True)
for b in BOOLS:
    full_raw[b] = full_raw[b].astype(np.int8)
for c in CATS:
    full_raw[c] = full_raw[c].astype(str)

X_RAW_TR = full_raw.iloc[:N_TR].reset_index(drop=True)
X_RAW_TE = full_raw.iloc[N_TR:].reset_index(drop=True)
CAT_UNIQ = {c: sorted(full_raw[c].unique()) for c in CATS}
for c in CATS:
    X_RAW_TR[c] = pd.Categorical(X_RAW_TR[c], categories=CAT_UNIQ[c])
    X_RAW_TE[c] = pd.Categorical(X_RAW_TE[c], categories=CAT_UNIQ[c])

# Optional Original 20K Dataset Lookup Features (Zero competition labels leak into orig)
orig_path = next(iter(Path("/kaggle/input").rglob("credit_card_fraud_2026.csv")), None)
G_TR = pd.DataFrame(index=np.arange(N_TR))
G_TE = pd.DataFrame(index=np.arange(N_TE))

if orig_path is not None:
    orig = pd.read_csv(orig_path)
    comp_hash = pd.util.hash_pandas_object(full_raw[FEATS].astype(str), index=False)
    orig_feat_str = orig[FEATS].copy()
    for b in BOOLS:
        orig_feat_str[b] = orig_feat_str[b].astype(np.int8)
    for c in CATS:
        orig_feat_str[c] = orig_feat_str[c].astype(str)
    orig_hash = pd.util.hash_pandas_object(orig_feat_str.astype(str), index=False)
    orig_fit = orig.loc[~orig_hash.isin(comp_hash)].reset_index(drop=True)
    oy = orig_fit[TARGET].astype(np.int64).to_numpy()
    o_prior = float(oy.mean())
    print(f"Original dataset found: {orig.shape} -> {len(orig_fit):,} non-overlapping rows (fraud={o_prior:.4f})")

    for c in ["merchant_risk_score", "velocity_score", "customer_age"] + CATS + BOOLS:
        s_tr = X_RAW_TR[c].astype(str)
        s_te = X_RAW_TE[c].astype(str)
        s_or = orig_fit[c].astype(np.int8).astype(str) if c in BOOLS else orig_fit[c].astype(str)
        agg = pd.DataFrame({"k": s_or, "y": oy}).groupby("k")["y"].agg(["sum", "count"])
        rate = (agg["sum"] + 20.0 * o_prior) / (agg["count"] + 20.0)
        G_TR[f"orig_{c}"] = s_tr.map(rate).fillna(o_prior).astype(np.float32).to_numpy()
        G_TE[f"orig_{c}"] = s_te.map(rate).fillna(o_prior).astype(np.float32).to_numpy()

    def _prep_orig(df_in):
        d = df_in[FEATS].copy()
        for b in BOOLS:
            d[b] = d[b].astype(np.int8)
        for c in CATS:
            d[c] = pd.Categorical(d[c].astype(str), categories=CAT_UNIQ[c])
        return d

    orig_model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, n_jobs=THREADS, random_state=SEED, verbose=-1
    )
    orig_model.fit(_prep_orig(orig_fit), oy)
    G_TR["orig_model"] = orig_model.predict_proba(X_RAW_TR)[:, 1].astype(np.float32)
    G_TE["orig_model"] = orig_model.predict_proba(X_RAW_TE)[:, 1].astype(np.float32)
    del orig, orig_fit, orig_model
    gc.collect()
else:
    print("Original dataset not mounted; continuing without orig lookups.")

# Unsupervised domain & global frequency features for enriched model view
DOM_FULL = pd.DataFrame(index=np.arange(N_TR + N_TE))
DOM_FULL["amt_to_bal"] = (full_raw["amount_usd"] / (full_raw["account_balance_usd"].clip(lower=0) + 1.0)).astype(np.float32)
DOM_FULL["travel_speed"] = (full_raw["distance_from_home_km"] / (full_raw["hours_since_last_txn"].clip(lower=0) + 0.05)).astype(np.float32)
DOM_FULL["amt_x_risk"] = (full_raw["amount_usd"] * full_raw["merchant_risk_score"]).astype(np.float32)
DOM_FULL["vel_x_risk"] = (full_raw["velocity_score"] * full_raw["merchant_risk_score"]).astype(np.float32)
DOM_FULL["risk_flags"] = full_raw[BOOLS].sum(axis=1).astype(np.int8)
for c in ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km", "merchant_risk_score", "velocity_score"]:
    vc = full_raw[c].value_counts()
    DOM_FULL[f"cnt_{c}"] = full_raw[c].map(vc).astype(np.float32)

DOM_TR = DOM_FULL.iloc[:N_TR].reset_index(drop=True)
DOM_TE = DOM_FULL.iloc[N_TR:].reset_index(drop=True)
print(f"Lookup/Domain cols: {G_TR.shape[1]} orig + {DOM_TR.shape[1]} domain")
""")

md("## 2. Digit Keys + Ultra-Fast Zero-Leakage 5-Way Inner m-Estimate Target Encoding")
code(r"""
t_prep = time.time()
V15_KEYS = {}
CENTS_TR_DF = pd.DataFrame(index=np.arange(N_TR))
CENTS_TE_DF = pd.DataFrame(index=np.arange(N_TE))

for c in FLOATS6:
    x = full_raw[c].astype(np.float64).to_numpy()
    i = np.floor(x).astype(np.int64)
    s = pd.Series(np.abs(i).astype(str))
    cents = (np.round(x * 100.0).astype(np.int64) % 100)
    k_ten = np.floor(x / 10.0).astype(np.int64)
    k_dec = np.floor(x * 10.0 + 1e-6).astype(np.int64)
    k_l1 = (s.str.len() * 10 + s.str[0].astype(int)).to_numpy(dtype=np.int64)
    k_l2 = (s.str.len() * 100 + s.str[:2].astype(int)).to_numpy(dtype=np.int64)

    CENTS_TR_DF[f"cents_{c}"] = cents[:N_TR].astype(np.int16)
    CENTS_TE_DF[f"cents_{c}"] = cents[N_TR:].astype(np.int16)

    V15_KEYS[f"cents_{c}"] = cents
    V15_KEYS[f"key_int_{c}"] = i
    V15_KEYS[f"key_ten_{c}"] = k_ten
    V15_KEYS[f"key_dec_{c}"] = k_dec
    V15_KEYS[f"key_l1_{c}"] = k_l1
    V15_KEYS[f"key_l2_{c}"] = k_l2

V15_KEYS_DF = pd.DataFrame(V15_KEYS)
# Build factorized integer key matrix ONCE (strictly unsupervised value-to-id mapping; zero labels)
key_arrays = []
KEY_NAMES = []
KEY_CARD = []

for c in FEATS:
    arr = full_raw[c].to_numpy()
    codes, uniq = pd.factorize(arr, sort=False)
    key_arrays.append(codes.astype(np.int32))
    KEY_NAMES.append(f"te_{c}")
    KEY_CARD.append(len(uniq))

for col_k in V15_KEYS_DF.columns:
    codes, uniq = pd.factorize(V15_KEYS_DF[col_k].to_numpy(), sort=False)
    key_arrays.append(codes.astype(np.int32))
    KEY_NAMES.append(f"te_{col_k}")
    KEY_CARD.append(len(uniq))

KEY_CODES = np.column_stack(key_arrays)  # shape (N_TR + N_TE, 60)
del key_arrays, full_raw
gc.collect()
print(f"Indexed {len(KEY_NAMES)} TE keys in {time.time()-t_prep:.1f}s | shape {KEY_CODES.shape}")

def compute_p3_te(tr_idx: np.ndarray, y_tr: np.ndarray, va_idx: np.ndarray | None = None,
                  smooth: float = 20.0, inner: int = 5, seed: int = 0):
    '''Exact 5-way inner cross-fitted m-estimate TE via integer bincount subtraction (mathematically identical to groupby-agg).'''
    prior = float(y_tr.mean())
    pos_mask = (y_tr == 1)
    inner_splits = [vj for _, vj in StratifiedKFold(inner, shuffle=True, random_state=seed).split(tr_idx, y_tr)]
    n_cols = len(KEY_NAMES)

    te_tr = np.empty((len(tr_idx), n_cols), dtype=np.float32)
    te_va = np.empty((len(va_idx), n_cols), dtype=np.float32) if va_idx is not None else None
    te_ts = np.empty((N_TE, n_cols), dtype=np.float32)

    for j in range(n_cols):
        codes = KEY_CODES[:, j]
        K = KEY_CARD[j]
        c_tr = codes[tr_idx]
        tot_cnt = np.bincount(c_tr, minlength=K)
        tot_pos = np.bincount(c_tr[pos_mask], minlength=K)
        for vj in inner_splits:
            cv = c_tr[vj]
            vc = np.bincount(cv, minlength=K)
            vp = np.bincount(cv[pos_mask[vj]], minlength=K)
            rate = (tot_pos - vp + prior * smooth) / (tot_cnt - vc + smooth)
            te_tr[vj, j] = rate[cv]
        full_rate = (tot_pos + prior * smooth) / (tot_cnt + smooth)
        if va_idx is not None:
            te_va[:, j] = full_rate[codes[va_idx]]
        te_ts[:, j] = full_rate[codes[N_TR:]]
    return te_tr, te_va, te_ts

def build_p3_frames(tr_idx: np.ndarray, y_tr: np.ndarray, va_idx: np.ndarray | None = None,
                    smooth: float = 20.0, seed: int = 0, add_extra: bool = False):
    te_tr, te_va, te_ts = compute_p3_te(tr_idx, y_tr, va_idx, smooth=smooth, seed=seed)

    def _assemble(base_df, cents_df, te_arr, orig_df, dom_df):
        parts = [
            base_df.reset_index(drop=True),
            cents_df.reset_index(drop=True),
            pd.DataFrame(te_arr, columns=KEY_NAMES),
        ]
        if add_extra:
            if orig_df.shape[1] > 0:
                parts.append(orig_df.reset_index(drop=True))
            parts.append(dom_df.reset_index(drop=True))
        return pd.concat(parts, axis=1)

    Xa = _assemble(X_RAW_TR.iloc[tr_idx], CENTS_TR_DF.iloc[tr_idx], te_tr, G_TR.iloc[tr_idx], DOM_TR.iloc[tr_idx])
    Xt = _assemble(X_RAW_TE, CENTS_TE_DF, te_ts, G_TE, DOM_TE)
    Xb = _assemble(X_RAW_TR.iloc[va_idx], CENTS_TR_DF.iloc[va_idx], te_va, G_TR.iloc[va_idx], DOM_TR.iloc[va_idx]) if va_idx is not None else None
    return Xa, Xb, Xt

# Sanity timing check on fold 0
t0 = time.time()
_a, _b, _t = build_p3_frames(FOLDS[0][0], y[FOLDS[0][0]], FOLDS[0][1], smooth=20.0, seed=0)
print(f"Fold 0 p3_frames built in {time.time()-t0:.2f}s | cols={_a.shape[1]}")
del _a, _b, _t
""")

md("## 3. Joint Sparse GLM + Leak-Free Inner-CV Base Margins")
code(r"""
# Precompute static exact values matrix (raw numerics + V15 integer digit keys) for OHE(min_frequency=5)
VALS_ALL = pd.concat([
    pd.concat([X_RAW_TR[NUMS], X_RAW_TE[NUMS]], axis=0, ignore_index=True).astype(np.float64),
    V15_KEYS_DF.astype(np.float64),
], axis=1)

LOG_SCALE_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn"]
DENSE_LOG_ALL = pd.concat([X_RAW_TR[NUMS], X_RAW_TE[NUMS]], axis=0, ignore_index=True).astype(np.float64)
for c in LOG_SCALE_COLS:
    DENSE_LOG_ALL[c] = np.log1p(DENSE_LOG_ALL[c].clip(lower=0.0))

CATS_STR_TR = X_RAW_TR[CATS].astype(str)
CATS_STR_TE = X_RAW_TE[CATS].astype(str)
BOOL_VALS_TR = X_RAW_TR[BOOLS].to_numpy(dtype=np.float32)
BOOL_VALS_TE = X_RAW_TE[BOOLS].to_numpy(dtype=np.float32)

def fit_joint_glm_fold(tr_idx: np.ndarray, y_tr: np.ndarray, va_idx: np.ndarray | None = None,
                       C: float = 0.01, seed: int = 0, inner_cv_margins: bool = True):
    '''Fits Joint Sparse GLM strictly on tr_idx. Returns (za_unbiased, zb, zt) logits.'''
    te_tr, te_va, te_ts = compute_p3_te(tr_idx, y_tr, va_idx, smooth=20.0, seed=seed)

    def _logit(arr):
        q = np.clip(arr, 1e-6, 1.0 - 1e-6)
        return np.log(q / (1.0 - q)).astype(np.float32)

    z_tr_raw = DENSE_LOG_ALL.iloc[tr_idx].to_numpy()
    sc_n = StandardScaler().fit(z_tr_raw)
    zn_tr = sc_n.transform(z_tr_raw)
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile").fit(zn_tr)
    oh_c = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(CATS_STR_TR.iloc[tr_idx])
    oh_v = OneHotEncoder(handle_unknown="ignore", min_frequency=5, dtype=np.float32).fit(VALS_ALL.iloc[tr_idx])
    sc_e = StandardScaler().fit(_logit(te_tr))

    def _design(idx, bools, cats, te_arr, is_test=False):
        zn = sc_n.transform(DENSE_LOG_ALL.iloc[idx].to_numpy()) if not is_test else sc_n.transform(DENSE_LOG_ALL.iloc[N_TR:].to_numpy())
        v_df = VALS_ALL.iloc[idx] if not is_test else VALS_ALL.iloc[N_TR:]
        return sparse.hstack([
            sparse.csr_matrix(zn.astype(np.float32)),
            sparse.csr_matrix(bools),
            oh_c.transform(cats),
            sparse.csr_matrix(spl.transform(zn).astype(np.float32)),
            oh_v.transform(v_df),
            sparse.csr_matrix(sc_e.transform(_logit(te_arr)).astype(np.float32)),
        ]).tocsr()

    Da = _design(tr_idx, BOOL_VALS_TR[tr_idx], CATS_STR_TR.iloc[tr_idx], te_tr, is_test=False)
    Dt = _design(None, BOOL_VALS_TE, CATS_STR_TE, te_ts, is_test=True)
    Db = _design(va_idx, BOOL_VALS_TR[va_idx], CATS_STR_TR.iloc[va_idx], te_va, is_test=False) if va_idx is not None else None

    m_full = LogisticRegression(C=C, max_iter=2000, tol=1e-5).fit(Da, y_tr)
    zt = m_full.decision_function(Dt).astype(np.float32)
    zb = m_full.decision_function(Db).astype(np.float32) if Db is not None else None

    if inner_cv_margins and va_idx is not None:
        za = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr_idx, y_tr):
            m_in = LogisticRegression(C=C, max_iter=800, tol=5e-5).fit(Da[itr], y_tr[itr])
            za[iva] = m_in.decision_function(Da[iva]).astype(np.float32)
    else:
        za = None
    return za, zb, zt, Da.shape[1], int(m_full.n_iter_[0])

oof, pred, secs = {}, {}, {}
GLM_MARGINS = {}  # fold -> (za, zb, zt)

print("=== Model 1: Joint Sparse GLM (5-fold CV + 100% full refit) ===")
t0 = time.time()
oof_glm = np.zeros(N_TR, dtype=np.float32)
for k, (tr_i, va_i) in enumerate(FOLDS):
    za, zb, zt, ncols, nit = fit_joint_glm_fold(tr_i, y[tr_i], va_i, C=0.01, seed=0, inner_cv_margins=True)
    oof_glm[va_i] = zb
    GLM_MARGINS[k] = (za, zb, zt)
    print(f"  Joint GLM fold {k}: AUC {roc_auc_score(y[va_i], zb):.5f} ({ncols:,} cols, {nit} iters)")

_, _, pred_glm_full, ncols_f, nit_f = fit_joint_glm_fold(np.arange(N_TR), y, None, C=0.01, seed=0, inner_cv_margins=False)
GLM_FULL_ZA = oof_glm.copy()
GLM_FULL_ZT = pred_glm_full.copy()
oof["m1_joint_glm"] = oof_glm
pred["m1_joint_glm"] = pred_glm_full
secs["m1_joint_glm"] = time.time() - t0
print(f"=> m1_joint_glm OOF AUC: {roc_auc_score(y, oof['m1_joint_glm']):.5f} ({secs['m1_joint_glm']:.1f}s)\n")
gc.collect()
""")

md("## 4. GLM-Boosted Shallow Trees (XGBoost depth=2 & LightGBM leaves=3, 3-Seed Bagged + 1.25x Full Refit)")
code(r"""
# Helper: evaluate + full-refit runner for p3 + optional GLM margin models
def run_refit_model(name: str, train_fold_fn, train_full_fn):
    t0 = time.time()
    o = np.zeros(N_TR, dtype=np.float32)
    iters = []
    for k, (tr_i, va_i) in enumerate(FOLDS):
        vo, it = train_fold_fn(k, tr_i, va_i)
        o[va_i] = vo
        iters.append(it)
        print(f"  {name} fold {k}: AUC {roc_auc_score(y[va_i], vo):.5f} (iter ~{it:.0f})")
    n_refit = max(50, int(round(np.mean(iters) * REFIT_MULT)))
    p = train_full_fn(n_refit)
    oof[name] = o
    pred[name] = p.astype(np.float32)
    secs[name] = time.time() - t0
    print(f"=> {name} OOF AUC: {roc_auc_score(y, o):.5f} | full-refit n_iter={n_refit} | {secs[name]:.1f}s\n")
    gc.collect()

# Model 2: XGBoost depth=2 boosted from leak-free Joint GLM logit (3 seeds)
def xgb_glm_boost_fold(k, tr_i, va_i):
    za, zb, _ = GLM_MARGINS[k]
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(3):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = xgb.XGBClassifier(
            n_estimators=20000, learning_rate=0.02, max_depth=2, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
            eval_metric="auc", early_stopping_rounds=300, enable_categorical=True, max_cat_to_onehot=1,
            random_state=SEED + s, n_jobs=THREADS,
        )
        m.fit(Xa, y[tr_i], base_margin=za, eval_set=[(Xb, y[va_i])], base_margin_eval_set=[zb], verbose=False)
        it = m.best_iteration + 1
        vo += m.predict(Xb, base_margin=zb, output_margin=True, iteration_range=(0, it)).astype(np.float32) / 3.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def xgb_glm_boost_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(3):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = xgb.XGBClassifier(
            n_estimators=n_refit, learning_rate=0.02, max_depth=2, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
            eval_metric="auc", enable_categorical=True, max_cat_to_onehot=1,
            random_state=SEED + s, n_jobs=THREADS,
        )
        m.fit(Xa, y, base_margin=GLM_FULL_ZA, verbose=False)
        tp += m.predict(Xt, base_margin=GLM_FULL_ZT, output_margin=True).astype(np.float32) / 3.0
        del Xa, Xt, m
    return tp

run_refit_model("m2_xgb_d2_glm_boost_3s", xgb_glm_boost_fold, xgb_glm_boost_full)

# Model 3: LightGBM num_leaves=3 boosted from leak-free Joint GLM logit (3 seeds)
def lgb_glm_boost_fold(k, tr_i, va_i):
    za, zb, _ = GLM_MARGINS[k]
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(3):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=20000, learning_rate=0.02, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y[tr_i], init_score=za, eval_set=[(Xb, y[va_i])], eval_init_score=[zb],
              eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        it = m.best_iteration_ or 1000
        vo += (m.predict(Xb, raw_score=True) + zb).astype(np.float32) / 3.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def lgb_glm_boost_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(3):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=n_refit, learning_rate=0.02, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y, init_score=GLM_FULL_ZA)
        tp += (m.predict(Xt, raw_score=True) + GLM_FULL_ZT).astype(np.float32) / 3.0
        del Xa, Xt, m
    return tp

run_refit_model("m3_lgb_l3_glm_boost_3s", lgb_glm_boost_fold, lgb_glm_boost_full)
""")

md("## 5. Bagged Shallow GBDTs (Part 3 / Part 5 / Orig-Transfer, Full Refits)")
code(r"""
# Model 4: XGBoost depth=2 Part-3 recipe (5 encoder/model seeds, GPU)
def xgb_p3_d2_fold(k, tr_i, va_i):
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(5):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = xgb.XGBClassifier(
            n_estimators=20000, learning_rate=0.03, max_depth=2, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
            eval_metric="auc", early_stopping_rounds=300, enable_categorical=True, max_cat_to_onehot=1,
            random_state=SEED + s, n_jobs=THREADS,
        )
        m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], verbose=False)
        it = m.best_iteration + 1
        vo += m.predict_proba(Xb)[:, 1].astype(np.float32) / 5.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def xgb_p3_d2_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(5):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = xgb.XGBClassifier(
            n_estimators=n_refit, learning_rate=0.03, max_depth=2, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
            eval_metric="auc", enable_categorical=True, max_cat_to_onehot=1,
            random_state=SEED + s, n_jobs=THREADS,
        )
        m.fit(Xa, y, verbose=False)
        tp += m.predict_proba(Xt)[:, 1].astype(np.float32) / 5.0
        del Xa, Xt, m
    return tp

run_refit_model("m4_xgb_d2_p3_5s", xgb_p3_d2_fold, xgb_p3_d2_full)

# Model 5: LightGBM num_leaves=3 Part-5 recipe (3 encoder seeds)
def lgb_p5_l3_fold(k, tr_i, va_i):
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(3):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=20000, learning_rate=0.03, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        it = m.best_iteration_ or 1000
        vo += m.predict_proba(Xb)[:, 1].astype(np.float32) / 3.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def lgb_p5_l3_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(3):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=n_refit, learning_rate=0.03, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y)
        tp += m.predict_proba(Xt)[:, 1].astype(np.float32) / 3.0
        del Xa, Xt, m
    return tp

run_refit_model("m5_lgb_l3_p5_3s", lgb_p5_l3_fold, lgb_p5_l3_full)

# Model 6: LightGBM num_leaves=4 with heavier TE smoothing (s=100) + Original 20K Lookups & Domain Features
def lgb_s100_orig_fold(k, tr_i, va_i):
    Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=100.0, seed=1, add_extra=True)
    m = lgb.LGBMClassifier(
        n_estimators=20000, learning_rate=0.03, num_leaves=4, min_child_samples=120,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=2.0, max_bin=255,
        random_state=SEED + 11, n_jobs=THREADS, verbose=-1,
    )
    m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
    it = m.best_iteration_ or 1000
    vo = m.predict_proba(Xb)[:, 1].astype(np.float32)
    del Xa, Xb, m
    return vo, float(it)

def lgb_s100_orig_full(n_refit):
    Xa, _, Xt = build_p3_frames(np.arange(N_TR), y, None, smooth=100.0, seed=1, add_extra=True)
    m = lgb.LGBMClassifier(
        n_estimators=n_refit, learning_rate=0.03, num_leaves=4, min_child_samples=120,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=2.0, max_bin=255,
        random_state=SEED + 11, n_jobs=THREADS, verbose=-1,
    )
    m.fit(Xa, y)
    tp = m.predict_proba(Xt)[:, 1].astype(np.float32)
    del Xa, Xt, m
    return tp

run_refit_model("m6_lgb_l4_s100_orig", lgb_s100_orig_fold, lgb_s100_orig_full)

# Model 7: Purely Additive XGBoost depth=1 (3 seeds bagged + full refit)
def xgb_d1_fold(k, tr_i, va_i):
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(3):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = xgb.XGBClassifier(
            n_estimators=30000, learning_rate=0.08, max_depth=1, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=20, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
            eval_metric="auc", early_stopping_rounds=400, enable_categorical=True, max_cat_to_onehot=1,
            random_state=SEED + 20 + s, n_jobs=THREADS,
        )
        m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], verbose=False)
        it = m.best_iteration + 1
        vo += m.predict_proba(Xb)[:, 1].astype(np.float32) / 3.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def xgb_d1_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(3):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = xgb.XGBClassifier(
            n_estimators=n_refit, learning_rate=0.08, max_depth=1, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=20, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
            eval_metric="auc", enable_categorical=True, max_cat_to_onehot=1,
            random_state=SEED + 20 + s, n_jobs=THREADS,
        )
        m.fit(Xa, y, verbose=False)
        tp += m.predict_proba(Xt)[:, 1].astype(np.float32) / 3.0
        del Xa, Xt, m
    return tp

run_refit_model("m7_xgb_d1_p3_3s", xgb_d1_fold, xgb_d1_full)
""")

md("## 6. Symmetric GPU CatBoost Models (Depth 3 & Depth 4)")
code(r"""
def _to_cb(df):
    d = df.copy()
    for c in CATS:
        d[c] = d[c].astype(str)
    return d

def run_catboost(name: str, depth: int, lr: float, iters: int, l2: float, add_extra: bool):
    t0 = time.time()
    o = np.zeros(N_TR, dtype=np.float32)
    p = np.zeros(N_TE, dtype=np.float32)
    for k, (tr_i, va_i) in enumerate(FOLDS):
        Xa, Xb, Xt = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=k % 3, add_extra=add_extra)
        m = CatBoostClassifier(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            eval_metric="AUC", od_type="Iter", od_wait=300,
            cat_features=CATS, random_seed=SEED + k, verbose=0,
            allow_writing_files=False, task_type="GPU" if GPU else "CPU",
        )
        m.fit(_to_cb(Xa), y[tr_i], eval_set=(_to_cb(Xb), y[va_i]), use_best_model=True)
        vo = m.predict_proba(_to_cb(Xb))[:, 1].astype(np.float32)
        o[va_i] = vo
        p += m.predict_proba(_to_cb(Xt))[:, 1].astype(np.float32) / N_FOLDS
        print(f"  {name} fold {k}: AUC {roc_auc_score(y[va_i], vo):.5f} (best_iter {m.get_best_iteration()})")
        del Xa, Xb, Xt, m
        gc.collect()
    oof[name], pred[name], secs[name] = o, p, time.time() - t0
    print(f"=> {name} OOF AUC: {roc_auc_score(y, o):.5f} ({secs[name]:.1f}s)\n")

run_catboost("m8_cat_d3_p3", depth=3, lr=0.07, iters=9000, l2=5.0, add_extra=False)
run_catboost("m9_cat_d4_p3_orig", depth=4, lr=0.05, iters=7000, l2=12.0, add_extra=True)
""")

md("## 7. Pure-PyTorch RealMLP with PBLD Periodic Embeddings & EMA (Zero External Deps)")
code(r"""
class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, tfms):
        self._tfms = [t for t in tfms if t in ("median_center", "robust_scale", "smooth_clip", "l2_normalize")]

    def fit(self, X: np.ndarray, y=None):
        if "median_center" in self._tfms or "robust_scale" in self._tfms:
            self._median = np.median(X, axis=0)
            q_diff = np.quantile(X, 0.75, axis=0) - np.quantile(X, 0.25, axis=0)
            zero_idx = q_diff == 0.0
            if zero_idx.any():
                q_diff[zero_idx] = 0.5 * (X.max(axis=0)[zero_idx] - X.min(axis=0)[zero_idx])
            self._iqr_factors = 1.0 / (q_diff + 1e-30)
            self._iqr_factors[q_diff == 0.0] = 0.0
        return self

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        X = np.nan_to_num(X.copy().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        for tfm in self._tfms:
            if tfm == "median_center":
                X -= self._median[None, :]
            elif tfm == "robust_scale":
                X *= self._iqr_factors[None, :]
            elif tfm == "smooth_clip":
                X = X / np.sqrt(1.0 + (X / 3.0) ** 2)
            elif tfm == "l2_normalize":
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                X /= np.where(norms == 0.0, 1.0, norms)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

class CategoricalFeatureLayer(nn.Module):
    def __init__(self, n_ens: int, cat_dims, embed_dim: int = 6, onehot_thresh: int = 22):
        super().__init__()
        self.n_ens = n_ens
        self.cat_dims = cat_dims
        self.onehot_features = []
        self.embed_layers = nn.ModuleList()
        self._embed_feature_indices = []
        for i, dim in enumerate(cat_dims):
            if dim <= onehot_thresh:
                self.onehot_features.append(i)
            else:
                self.embed_layers.append(nn.ModuleList([nn.Embedding(dim, embed_dim) for _ in range(n_ens)]))
                self._embed_feature_indices.append(i)

    def forward(self, x):
        bs, n_ens, _ = x.shape
        features = []
        if self.onehot_features:
            onehot_x = x[:, :, self.onehot_features]
            onehot_dims = [self.cat_dims[i] for i in self.onehot_features]
            encoded = torch.zeros(bs, n_ens, sum(onehot_dims), device=x.device)
            start = 0
            for idx, dim in enumerate(onehot_dims):
                encoded.scatter_(2, onehot_x[:, :, idx:idx + 1].long() + start, 1.0)
                start += dim
            features.append(encoded)
        for emb_list, feat_idx in zip(self.embed_layers, self._embed_feature_indices):
            feat_combined = torch.cat([emb_list[k](x[:, k, feat_idx:feat_idx + 1].long()) for k in range(n_ens)], dim=1)
            features.append(feat_combined)
        return torch.cat(features, dim=2)

class ScalingLayer(nn.Module):
    def __init__(self, n_ens: int, n_features: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_ens, n_features))

    def forward(self, x):
        return x * self.scale[None, :, :]

class NTPLinear(nn.Module):
    def __init__(self, n_ens: int, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.randn(n_ens, in_features, out_features))
        self.bias = nn.Parameter(torch.randn(n_ens, out_features)) if bias else None

    def forward(self, x):
        x = torch.einsum("bki,kio->bko", x, self.weight) / math.sqrt(self.in_features)
        return x + self.bias if self.bias is not None else x

class ResidualBlock(nn.Module):
    def __init__(self, n_ens: int, dim: int, dropout: float, activation=nn.SiLU):
        super().__init__()
        self.linear = NTPLinear(n_ens, dim, dim)
        self.act = activation()
        self.drop = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.ones(n_ens, dim) * 0.1)

    def forward(self, x):
        return x + self.drop(self.act(self.linear(x))) * self.res_scale.unsqueeze(0)

class PBLDEmbedding(nn.Module):
    def __init__(self, n_ens: int, n_features: int, hidden_dim: int = 20, out_dim: int = 5, freq_scale: float = 5.0):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(n_ens, n_features, hidden_dim))
        nn.init.normal_(self.w1, mean=0.0, std=freq_scale / math.sqrt(hidden_dim))
        self.b1 = nn.Parameter(torch.empty(n_ens, n_features, hidden_dim))
        nn.init.uniform_(self.b1, -math.pi, math.pi)
        self.w2 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim, out_dim - 1) / math.sqrt(hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(n_ens, n_features, out_dim - 1))
        self.act = nn.PReLU()

    def forward(self, x):
        periodic = torch.cos(2.0 * math.pi * (x.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0)))
        transformed = self.act(torch.einsum("bkfh,kfhd->bkfd", periodic, self.w2) + self.b2.unsqueeze(0))
        return torch.cat([x.unsqueeze(-1), transformed], dim=-1).flatten(start_dim=2)

class RealMLP(nn.Module):
    def __init__(self, cat_dims, n_numerical: int, cfg: dict):
        super().__init__()
        self.n_ens = cfg["n_ens"]
        self.cate = CategoricalFeatureLayer(self.n_ens, cat_dims, cfg["embed_dim"], cfg["onehot_thresh"])
        self.num_embed = PBLDEmbedding(self.n_ens, n_numerical, cfg["pbld_hidden_dim"], cfg["pbld_out_dim"], cfg["pbld_freq_scale"])
        total_dim = n_numerical * cfg["pbld_out_dim"] + sum(c if c <= cfg["onehot_thresh"] else cfg["embed_dim"] for c in cat_dims)

        self._dropout_modules = []
        layers = [ScalingLayer(self.n_ens, total_dim)]
        hdims = cfg["hidden_dims"]
        self.first_linear = NTPLinear(self.n_ens, total_dim, hdims[0])
        layers.extend([self.first_linear, nn.SiLU()])
        in_dim = hdims[0]
        for hdim in hdims[1:]:
            if in_dim != hdim:
                layers.extend([NTPLinear(self.n_ens, in_dim, hdim), nn.SiLU()])
                in_dim = hdim
            blk = ResidualBlock(self.n_ens, hdim, cfg["dropout"], nn.SiLU)
            self._dropout_modules.append(blk.drop)
            layers.append(blk)
        self.hidden = nn.Sequential(*layers)
        self.output_layer = NTPLinear(self.n_ens, in_dim, 1)
        with torch.no_grad():
            self.output_layer.weight.mul_(0.1)
            if self.output_layer.bias is not None:
                self.output_layer.bias.zero_()

    def forward(self, x_num, x_cat):
        xn = self.num_embed(x_num.unsqueeze(1).expand(-1, self.n_ens, -1))
        xc = self.cate(x_cat.unsqueeze(1).expand(-1, self.n_ens, -1))
        return self.output_layer(self.hidden(torch.cat([xn, xc], dim=2)))

def _sched(init_val: float, prog: float, sched: str, flat_ratio: float = 0.3) -> float:
    if sched == "constant":
        return init_val
    if sched == "cos":
        return init_val * (math.cos(math.pi * prog) + 1.0) * 0.5
    if sched == "flat_anneal":
        return init_val if prog < flat_ratio else init_val * (1.0 - (prog - flat_ratio) / (1.0 - flat_ratio))
    if sched == "expm4t":
        return init_val * math.exp(-4.0 * prog)
    return init_val

def fit_predict_realmlp_fold(Xa_df, ya, Xb_df, yb, Xt_df, cat_cols, glm_za=None, glm_zb=None, glm_zt=None, seed_off=0):
    cfg = dict(
        n_ens=8, embed_dim=6, onehot_thresh=22, hidden_dims=[256, 256, 256],
        dropout=0.06, p_drop_sched="expm4t", pbld_hidden_dim=16, pbld_out_dim=4,
        pbld_freq_scale=3.0, pbld_lr_factor=0.10, lr=0.012, mom=0.9, sq_mom=0.997,
        lr_sched="flat_anneal", flat_ratio=0.3, first_layer_lr_factor=1.2,
        first_layer_wd_factor=0.1, lr_scale_mult=10.0, lr_bias_mult=0.1,
        weight_decay=0.013, wd_scale_mult=0.1, wd_bias_mult=0.5, ema_decay=0.998,
        grad_clip=1.0, ls_eps=0.03, ls_eps_sched="cos", tfms=["median_center", "robust_scale", "smooth_clip"],
        epochs=10, train_bs=512, eval_bs=16384,
    )
    seed_everything(SEED + seed_off)
    dev = torch.device(DEVICE)
    cat_int_cols = cat_cols[:]
    num_cols = [c for c in Xa_df.columns if c not in cat_int_cols]

    def _prep_arrays(d):
        xc = np.column_stack([d[c].cat.codes.to_numpy(dtype=np.int64) if str(d[c].dtype) == "category" else d[c].to_numpy(dtype=np.int64)
                              for c in cat_int_cols])
        xn = d[num_cols].to_numpy(dtype=np.float32)
        return xn, xc

    Xtn, Xtc = _prep_arrays(Xa_df)
    Xvn, Xvc = _prep_arrays(Xb_df)
    Xsn, Xsc = _prep_arrays(Xt_df)

    # Optionally include leak-free GLM logit as a numerical feature!
    if glm_za is not None:
        Xtn = np.column_stack([Xtn, glm_za[:, None]])
        Xvn = np.column_stack([Xvn, glm_zb[:, None]])
        Xsn = np.column_stack([Xsn, glm_zt[:, None]])

    pp = NumericalPreprocessor(cfg["tfms"]).fit(Xtn)
    Xtn, Xvn, Xsn = pp.transform(Xtn), pp.transform(Xvn), pp.transform(Xsn)
    cat_dims = [len(CAT_UNIQ[c]) for c in cat_int_cols]
    cat_max = np.array(cat_dims) - 1
    Xtc = np.clip(Xtc, 0, cat_max)
    Xvc = np.clip(Xvc, 0, cat_max)
    Xsc = np.clip(Xsc, 0, cat_max)

    model = RealMLP(cat_dims, Xtn.shape[1], cfg).to(dev)
    first_id = id(model.first_linear.weight)
    pbld_p, scale_p, first_p, bias_p, other_p = [], [], [], [], []
    for name, p in model.named_parameters():
        if "num_embed" in name:
            pbld_p.append(p)
        elif "scale" in name:
            scale_p.append(p)
        elif id(p) == first_id:
            first_p.append(p)
        elif "bias" in name:
            bias_p.append(p)
        else:
            other_p.append(p)
    LR, WD = cfg["lr"], cfg["weight_decay"]
    pgroups = [
        {"params": scale_p, "lr": LR * cfg["lr_scale_mult"], "weight_decay": WD * cfg["wd_scale_mult"], "lr_base": LR * cfg["lr_scale_mult"]},
        {"params": pbld_p, "lr": LR * cfg["pbld_lr_factor"], "weight_decay": WD, "lr_base": LR * cfg["pbld_lr_factor"]},
        {"params": first_p, "lr": LR * cfg["first_layer_lr_factor"], "weight_decay": WD * cfg["first_layer_wd_factor"], "lr_base": LR * cfg["first_layer_lr_factor"]},
        {"params": other_p, "lr": LR, "weight_decay": WD, "lr_base": LR},
        {"params": bias_p, "lr": LR * cfg["lr_bias_mult"], "weight_decay": WD * cfg["wd_bias_mult"], "lr_base": LR * cfg["lr_bias_mult"]},
    ]
    opt = torch.optim.AdamW(pgroups, betas=(cfg["mom"], cfg["sq_mom"]))

    t_xn = torch.as_tensor(Xtn, dtype=torch.float32, device=dev)
    t_xc = torch.as_tensor(Xtc, dtype=torch.long, device=dev)
    t_y = torch.as_tensor(ya, dtype=torch.float32, device=dev)
    v_xn = torch.as_tensor(Xvn, dtype=torch.float32, device=dev)
    v_xc = torch.as_tensor(Xvc, dtype=torch.long, device=dev)
    s_xn = torch.as_tensor(Xsn, dtype=torch.float32, device=dev)
    s_xc = torch.as_tensor(Xsc, dtype=torch.long, device=dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_auc, best_val, best_state = -1.0, None, None
    order = np.arange(len(ya))
    tot_steps = cfg["epochs"] * len(ya)
    bs, ebs, n_ens = cfg["train_bs"], cfg["eval_bs"], cfg["n_ens"]

    for ep in range(cfg["epochs"]):
        model.train()
        np.random.shuffle(order)
        for st in range(0, len(ya), bs):
            prog = (ep * len(ya) + st) / tot_steps
            ib = order[st:st + bs]
            for g in opt.param_groups:
                g["lr"] = _sched(g["lr_base"], prog, cfg["lr_sched"], cfg["flat_ratio"])
            ls_val = _sched(cfg["ls_eps"], prog, cfg["ls_eps_sched"], cfg["flat_ratio"])
            drop_val = _sched(cfg["dropout"], prog, cfg["p_drop_sched"], cfg["flat_ratio"])
            for dm in model._dropout_modules:
                dm.p = drop_val

            opt.zero_grad()
            logits = model(t_xn[ib], t_xc[ib]).reshape(-1)
            yt = t_y[ib].repeat_interleave(n_ens)
            yt_ls = yt * (1.0 - ls_val) + 0.5 * ls_val
            bce = F.binary_cross_entropy_with_logits(logits, yt_ls, reduction="none")
            prob = torch.sigmoid(logits)
            pt = prob * yt_ls + (1.0 - prob) * (1.0 - yt_ls)
            alpha_t = 0.25 * yt_ls + 0.75 * (1.0 - yt_ls)
            focal = alpha_t * bce * ((1.0 - pt) ** 2.0)
            loss = (0.5 * bce.mean()) + (0.5 * focal.mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()

            with torch.no_grad():
                ms = model.state_dict()
                for k, val in ms.items():
                    if torch.is_floating_point(val):
                        ema_state[k].mul_(cfg["ema_decay"]).add_(val.detach(), alpha=1.0 - cfg["ema_decay"])
                    else:
                        ema_state[k].copy_(val)

        live_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        model.eval()
        with torch.no_grad():
            vp = np.concatenate([
                torch.sigmoid(model(v_xn[s:s + ebs], v_xc[s:s + ebs])).mean(dim=1).squeeze(-1).cpu().numpy()
                for s in range(0, len(yb), ebs)
            ])
        auc_ep = roc_auc_score(yb, vp)
        if auc_ep > best_auc:
            best_auc = auc_ep
            best_val = vp.copy()
            best_state = {k: v.detach().clone() for k, v in ema_state.items()}
        model.load_state_dict(live_state, strict=True)

    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        tp = np.concatenate([
            torch.sigmoid(model(s_xn[s:s + ebs], s_xc[s:s + ebs])).mean(dim=1).squeeze(-1).cpu().numpy()
            for s in range(0, len(Xsn), ebs)
        ])
    del t_xn, t_xc, t_y, v_xn, v_xc, s_xn, s_xc, model, ema_state, best_state
    if GPU:
        torch.cuda.empty_cache()
    return best_val.astype(np.float32), tp.astype(np.float32)

print("=== Model 10: Standalone PyTorch RealMLP (PBLD + EMA + GLM Logit) ===")
t0 = time.time()
oof_mlp = np.zeros(N_TR, dtype=np.float32)
pred_mlp = np.zeros(N_TE, dtype=np.float32)
for k, (tr_i, va_i) in enumerate(FOLDS):
    Xa, Xb, Xt = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=k % 3, add_extra=True)
    za, zb, zt = GLM_MARGINS[k]
    vo, tp = fit_predict_realmlp_fold(Xa, y[tr_i], Xb, y[va_i], Xt, CATS, za, zb, zt, seed_off=k)
    oof_mlp[va_i] = vo
    pred_mlp += tp / N_FOLDS
    print(f"  m10_realmlp fold {k}: AUC {roc_auc_score(y[va_i], vo):.5f}")
    del Xa, Xb, Xt
    gc.collect()
oof["m10_realmlp_pbld"] = oof_mlp
pred["m10_realmlp_pbld"] = pred_mlp
secs["m10_realmlp_pbld"] = time.time() - t0
print(f"=> m10_realmlp_pbld OOF AUC: {roc_auc_score(y, oof['m10_realmlp_pbld']):.5f} ({secs['m10_realmlp_pbld']:.1f}s)\n")
""")

md("## 8. Nested Outer-CV Meta-Stacking, Diagnostics & Submission")
code(r"""
names = list(oof.keys())
summary = pd.DataFrame({
    "oof_auc": {k: roc_auc_score(y, oof[k]) for k in names},
    "seconds": {k: round(secs[k], 1) for k in names},
}).sort_values("oof_auc", ascending=False)
print("=== Individual Model OOF Summary ===")
print(summary.to_string())

# Save every OOF/test array for auditability
manifest = {}
for k in names:
    np.save(OUT / f"oof_{k}.npy", oof[k])
    np.save(OUT / f"test_{k}.npy", pred[k])
    manifest[k] = {"oof_auc": float(roc_auc_score(y, oof[k])), "seconds": round(float(secs[k]), 1)}
(OUT / "oof_manifest.json").write_text(json.dumps(manifest, indent=2))

rk = lambda v: rankdata(v) / len(v)
R = {k: rk(oof[k]) for k in names}
RT = {k: rk(pred[k]) for k in names}
Z = np.column_stack([logit(np.clip(R[k], 1e-6, 1.0 - 1e-6)) for k in names])
ZT = np.column_stack([logit(np.clip(RT[k], 1e-6, 1.0 - 1e-6)) for k in names])

def eval_outer_logreg(C_val: float):
    scores = []
    for sd in (7, 8, 9):
        o = np.zeros(N_TR, dtype=np.float64)
        for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
            o[va_i] = LogisticRegression(C=C_val, max_iter=1000).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i])
        scores.append(roc_auc_score(y, o))
    return float(np.mean(scores)), scores

def eval_outer_hillclimb():
    scores = []
    for sd in (7, 8, 9):
        o = np.zeros(N_TR, dtype=np.float64)
        for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
            ww = {k: 0 for k in names}
            bb, cur = -1.0, np.zeros(len(tr_i))
            for step in range(30):
                cand = {k: roc_auc_score(y[tr_i], (cur * step + R[k][tr_i]) / (step + 1)) for k in names}
                bk = max(cand, key=cand.get)
                if cand[bk] <= bb + 1e-7:
                    break
                bb = cand[bk]; ww[bk] += 1; cur = (cur * step + R[bk][tr_i]) / (step + 1)
            o[va_i] = sum(ww[k] * R[k][va_i] for k in names) / max(1, sum(ww.values()))
        scores.append(roc_auc_score(y, o))
    return float(np.mean(scores)), scores

lr05_mean, lr05_list = eval_outer_logreg(0.05)
lr01_mean, lr01_list = eval_outer_logreg(0.01)
hc_mean, hc_list = eval_outer_hillclimb()

print(f"\nOuter-CV (splits 7,8,9):")
print(f"  Logit-Rank LogReg (C=0.05): {lr05_mean:.6f} {np.round(lr05_list, 6)}")
print(f"  Logit-Rank LogReg (C=0.01): {lr01_mean:.6f} {np.round(lr01_list, 6)}")
print(f"  Rank Hill-Climb (30 steps): {hc_mean:.6f} {np.round(hc_list, 6)}")

cands = [("logreg_c05", lr05_mean), ("logreg_c01", lr01_mean), ("hill_climb", hc_mean)]
winner, win_cv = max(cands, key=lambda x: x[1])
print(f"=> Winning Combiner: {winner} (mean held-out OOF AUC = {win_cv:.6f})")

if winner == "hill_climb":
    w = {k: 0 for k in names}
    bb, cur = -1.0, np.zeros(N_TR)
    for step in range(30):
        cand = {k: roc_auc_score(y, (cur * step + R[k]) / (step + 1)) for k in names}
        bk = max(cand, key=cand.get)
        if cand[bk] <= bb + 1e-7:
            break
        bb = cand[bk]; w[bk] += 1; cur = (cur * step + R[bk]) / (step + 1)
    tot_w = max(1, sum(w.values()))
    w_norm = {k: round(w[k] / tot_w, 4) for k in names}
    print("Hill-climb weights:", w_norm)
    test_score = sum((w[k] / tot_w) * RT[k] for k in names)
else:
    C_win = 0.05 if winner == "logreg_c05" else 0.01
    stk = LogisticRegression(C=C_win, max_iter=1500).fit(Z, y)
    w_coef = pd.Series(stk.coef_[0], index=names).sort_values(ascending=False)
    print("Stacker logit coefficients:\n" + w_coef.round(4).to_string())
    test_score = stk.decision_function(ZT)

sub = pd.DataFrame({ID: test[ID], TARGET: rankdata(test_score) / len(test_score)})
assert len(sub) == N_TE and sub[TARGET].between(0.0, 1.0).all() and not sub[TARGET].isna().any()
sub.to_csv(OUT / "submission.csv", index=False)
print(f"\nSaved {OUT / 'submission.csv'} ({sub.shape}) | Total runtime: {(time.time() - T_START)/60:.1f} min")
print(sub.head())

# Plot summary chart
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ord_s = summary["oof_auc"].sort_values()
axes[0].barh(ord_s.index, ord_s.values, color="#2b6cb0")
axes[0].set_xlim(max(0.94, ord_s.min() - 0.0008), win_cv + 0.0005)
axes[0].axvline(win_cv, color="#c53030", ls="--", lw=1.5, label=f"Stack ({win_cv:.5f})")
axes[0].set_title("S6E11 v4 Individual OOF vs Outer-CV Stack")
axes[0].legend()
corr = np.corrcoef([R[k] for k in names])
im = axes[1].imshow(corr, cmap="Blues", vmin=0.96, vmax=1.0)
axes[1].set_xticks(range(len(names))); axes[1].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
axes[1].set_yticks(range(len(names))); axes[1].set_yticklabels(names, fontsize=8)
axes[1].set_title("OOF Rank Correlation Matrix")
plt.colorbar(im, ax=axes[1], fraction=0.046)
plt.tight_layout()
plt.show()
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
for c in nb["cells"]:
    c["source"] = [line + "\n" for line in c["source"].split("\n")]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Wrote {OUT} ({len(cells)} cells)")
