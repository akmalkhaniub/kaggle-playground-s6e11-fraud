"""Builds fast CPU-only S6E11 sibling notebook (0s queue wait, zero GPU quota).

Combines 7 genuinely diverse self-trained models across 4 families:
1. Sparse Joint GLM (splines + min_freq=10 exact/digit one-hots + TE logits)
2. LightGBM 3-leaf boosted from leak-free inner-CV Joint GLM logits (2 seeds + 1.25x refit)
3. LightGBM 3-leaf Part-5 recipe (2 seeds + 1.25x refit)
4. LightGBM 4-leaf smooth=100 + Original 20K lookups + domain features (+ 1.25x refit)
5. LightGBM 2-leaf stump additive model (+ 1.25x refit)
6. XGBoost CPU hist depth=2 Part-3 recipe (+ 1.25x refit)
7. Scikit-Learn HistGradientBoosting (max_leaf_nodes=4) on numeric/TE/orig/domain view
"""

import json
from pathlib import Path

OUT = Path(r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_cpu_notebook\s6e11_cpu_glm_lgb_fast.ipynb")
OUT.parent.mkdir(parents=True, exist_ok=True)

cells = []


def md(s: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip()})


md(r"""
# S6E11 Credit Card Fraud — CPU Fast Multi-Family Stacking Ensemble

Pure-CPU (`enable_gpu: false`, instant startup) multi-family pipeline combining Sparse Spline Joint GLM, GLM-Boosted Shallow LightGBM, Bagged 2/3/4-Leaf LightGBM, CPU Histogram XGBoost (`max_depth=2`), and Sklearn `HistGradientBoostingClassifier` (`max_leaf_nodes=4`), using zero-leakage `np.bincount` 5-way inner TE over raw features and `FLOATS6` digit/leading-digit keys, plus `uditjain13/credit-card-fraud-detection-2026` lookup features and `1.25x` full-data test refits.
""")

code(r"""
import gc, json, os, random, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.special import logit
from scipy.stats import rankdata

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

import lightgbm as lgb
import xgboost as xgb

SEED = 42
N_FOLDS = 5
REFIT_MULT = 1.25
TARGET, ID = "is_fraud", "id"

np.random.seed(SEED)
random.seed(SEED)
THREADS = os.cpu_count() or 4
T_START = time.time()

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT.mkdir(parents=True, exist_ok=True)
print(f"CPU threads: {THREADS} | XGB {xgb.__version__} | LGB {lgb.__version__}")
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
    print(f"Original dataset: {orig.shape} -> {len(orig_fit):,} clean rows (fraud={o_prior:.4f})")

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
""")

md("## 2. Digit Keys + Bincount 5-Way Inner Target Encoding")
code(r"""
t_prep = time.time()
V15_KEYS = {}
CENTS_TR_DF = pd.DataFrame(index=np.arange(N_TR))
CENTS_TE_DF = pd.DataFrame(index=np.arange(N_TE))

for c in FLOATS6:
    x = np.nan_to_num(full_raw[c].astype(np.float64).to_numpy(), nan=0.0)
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
key_arrays, KEY_NAMES, KEY_CARD = [], [], []

for c in FEATS:
    codes, uniq = pd.factorize(full_raw[c].to_numpy(), sort=False)
    key_arrays.append(codes.astype(np.int32))
    KEY_NAMES.append(f"te_{c}")
    KEY_CARD.append(len(uniq))

for col_k in V15_KEYS_DF.columns:
    codes, uniq = pd.factorize(V15_KEYS_DF[col_k].to_numpy(), sort=False)
    key_arrays.append(codes.astype(np.int32))
    KEY_NAMES.append(f"te_{col_k}")
    KEY_CARD.append(len(uniq))

KEY_CODES = np.column_stack(key_arrays)
del key_arrays, full_raw
gc.collect()
print(f"Indexed {len(KEY_NAMES)} TE keys in {time.time()-t_prep:.1f}s")

def compute_p3_te(tr_idx: np.ndarray, y_tr: np.ndarray, va_idx: np.ndarray | None = None,
                  smooth: float = 20.0, inner: int = 5, seed: int = 0):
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
        parts = [base_df.reset_index(drop=True), cents_df.reset_index(drop=True), pd.DataFrame(te_arr, columns=KEY_NAMES)]
        if add_extra:
            if orig_df.shape[1] > 0:
                parts.append(orig_df.reset_index(drop=True))
            parts.append(dom_df.reset_index(drop=True))
        return pd.concat(parts, axis=1)

    Xa = _assemble(X_RAW_TR.iloc[tr_idx], CENTS_TR_DF.iloc[tr_idx], te_tr, G_TR.iloc[tr_idx], DOM_TR.iloc[tr_idx])
    Xt = _assemble(X_RAW_TE, CENTS_TE_DF, te_ts, G_TE, DOM_TE)
    Xb = _assemble(X_RAW_TR.iloc[va_idx], CENTS_TR_DF.iloc[va_idx], te_va, G_TR.iloc[va_idx], DOM_TR.iloc[va_idx]) if va_idx is not None else None
    return Xa, Xb, Xt
""")

md("## 3. Model 1: Joint Sparse GLM + Leak-Free Inner-CV Base Margins")
code(r"""
VALS_ALL = pd.concat([
    pd.concat([X_RAW_TR[NUMS], X_RAW_TE[NUMS]], axis=0, ignore_index=True).astype(np.float32),
    V15_KEYS_DF.astype(np.float32),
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
    te_tr, te_va, te_ts = compute_p3_te(tr_idx, y_tr, va_idx, smooth=20.0, seed=seed)

    def _logit(arr):
        q = np.clip(arr, 1e-6, 1.0 - 1e-6)
        return np.log(q / (1.0 - q)).astype(np.float32)

    z_tr_raw = DENSE_LOG_ALL.iloc[tr_idx].to_numpy()
    sc_n = StandardScaler().fit(z_tr_raw)
    zn_tr = sc_n.transform(z_tr_raw)
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile").fit(zn_tr)
    oh_c = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(CATS_STR_TR.iloc[tr_idx])
    oh_v = OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32).fit(VALS_ALL.iloc[tr_idx])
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

    m_full = LogisticRegression(C=C, max_iter=1000, tol=5e-5).fit(Da, y_tr)
    zt = m_full.decision_function(Dt).astype(np.float32)
    zb = m_full.decision_function(Db).astype(np.float32) if Db is not None else None
    ncols, nit = Da.shape[1], int(m_full.n_iter_[0])

    if inner_cv_margins and va_idx is not None:
        za = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr_idx, y_tr):
            m_in = LogisticRegression(C=C, max_iter=600, tol=1e-4).fit(Da[itr], y_tr[itr])
            za[iva] = m_in.decision_function(Da[iva]).astype(np.float32)
    else:
        za = None
    del Da, Dt, Db, m_full
    gc.collect()
    return za, zb, zt, ncols, nit

oof, pred, secs = {}, {}, {}
GLM_MARGINS = {}

print("=== Model 1: Joint Sparse GLM (5-fold + 100% full refit) ===")
t0 = time.time()
oof_glm = np.zeros(N_TR, dtype=np.float32)
for k, (tr_i, va_i) in enumerate(FOLDS):
    za, zb, zt, ncols, nit = fit_joint_glm_fold(tr_i, y[tr_i], va_i, C=0.01, seed=0, inner_cv_margins=True)
    oof_glm[va_i] = zb
    GLM_MARGINS[k] = (za, zb, zt)
    print(f"  Joint GLM fold {k}: AUC {roc_auc_score(y[va_i], zb):.5f} ({ncols:,} cols, {nit} iters)")

_, _, pred_glm_full, ncols_f, nit_f = fit_joint_glm_fold(np.arange(N_TR), y, None, C=0.01, seed=0, inner_cv_margins=False)
GLM_FULL_ZA, GLM_FULL_ZT = oof_glm.copy(), pred_glm_full.copy()
oof["m1_joint_glm"], pred["m1_joint_glm"] = oof_glm, pred_glm_full
secs["m1_joint_glm"] = time.time() - t0
print(f"=> m1_joint_glm OOF AUC: {roc_auc_score(y, oof_glm):.5f} ({secs['m1_joint_glm']:.1f}s)\n")
del VALS_ALL, DENSE_LOG_ALL, V15_KEYS_DF
gc.collect()
""")

md("## 4. Shallow Multi-Family GBDTs (GLM-Boost LGBM, 2/3/4-Leaf LGBM, XGB Hist d2, Sklearn HistGB)")
code(r"""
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
    oof[name], pred[name], secs[name] = o, p.astype(np.float32), time.time() - t0
    print(f"=> {name} OOF AUC: {roc_auc_score(y, o):.5f} | full-refit n_iter={n_refit} | {secs[name]:.1f}s\n")
    gc.collect()

# Model 2: LightGBM 3-leaf boosted from Joint GLM logit (2 seeds + 1.25x full refit)
def lgb_glm_boost_fold(k, tr_i, va_i):
    za, zb, _ = GLM_MARGINS[k]
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(2):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=15000, learning_rate=0.04, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y[tr_i], init_score=za, eval_set=[(Xb, y[va_i])], eval_init_score=[zb],
              eval_metric="auc", callbacks=[lgb.early_stopping(180, verbose=False)])
        it = m.best_iteration_ or 800
        vo += (m.predict(Xb, raw_score=True, num_iteration=it) + zb).astype(np.float32) / 2.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def lgb_glm_boost_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(2):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=n_refit, learning_rate=0.04, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y, init_score=GLM_FULL_ZA)
        tp += (m.predict(Xt, raw_score=True) + GLM_FULL_ZT).astype(np.float32) / 2.0
        del Xa, Xt, m
    return tp

run_refit_model("m2_lgb_l3_glm_boost_2s", lgb_glm_boost_fold, lgb_glm_boost_full)

# Model 3: LightGBM 3-leaf Part-5 recipe (2 seeds + 1.25x full refit)
def lgb_p5_l3_fold(k, tr_i, va_i):
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(2):
        Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=15000, learning_rate=0.04, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc", callbacks=[lgb.early_stopping(180, verbose=False)])
        it = m.best_iteration_ or 800
        vo += m.predict_proba(Xb, num_iteration=it)[:, 1].astype(np.float32) / 2.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def lgb_p5_l3_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(2):
        Xa, _, Xt = build_p3_frames(full_idx, y, None, smooth=20.0, seed=s, add_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=n_refit, learning_rate=0.04, num_leaves=3, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255,
            random_state=SEED + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y)
        tp += m.predict_proba(Xt)[:, 1].astype(np.float32) / 2.0
        del Xa, Xt, m
    return tp

run_refit_model("m3_lgb_l3_p5_2s", lgb_p5_l3_fold, lgb_p5_l3_full)

# Model 4: LightGBM 4-leaf heavy smoothing (s=100) + Original 20K lookups + Domain features
def lgb_s100_orig_fold(k, tr_i, va_i):
    Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=100.0, seed=1, add_extra=True)
    m = lgb.LGBMClassifier(
        n_estimators=15000, learning_rate=0.04, num_leaves=4, min_child_samples=120,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=2.0, max_bin=255,
        random_state=SEED + 11, n_jobs=THREADS, verbose=-1,
    )
    m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc", callbacks=[lgb.early_stopping(180, verbose=False)])
    it = m.best_iteration_ or 800
    vo = m.predict_proba(Xb, num_iteration=it)[:, 1].astype(np.float32)
    del Xa, Xb, m
    return vo, float(it)

def lgb_s100_orig_full(n_refit):
    Xa, _, Xt = build_p3_frames(np.arange(N_TR), y, None, smooth=100.0, seed=1, add_extra=True)
    m = lgb.LGBMClassifier(
        n_estimators=n_refit, learning_rate=0.04, num_leaves=4, min_child_samples=120,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=2.0, max_bin=255,
        random_state=SEED + 11, n_jobs=THREADS, verbose=-1,
    )
    m.fit(Xa, y)
    tp = m.predict_proba(Xt)[:, 1].astype(np.float32)
    del Xa, Xt, m
    return tp

run_refit_model("m4_lgb_l4_s100_orig", lgb_s100_orig_fold, lgb_s100_orig_full)

# Model 5: LightGBM 2-leaf purely additive stump GBDT
def lgb_l2_fold(k, tr_i, va_i):
    Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=2, add_extra=False)
    m = lgb.LGBMClassifier(
        n_estimators=20000, learning_rate=0.07, num_leaves=2, min_child_samples=150,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=1.0, max_bin=255,
        random_state=SEED + 22, n_jobs=THREADS, verbose=-1,
    )
    m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc", callbacks=[lgb.early_stopping(220, verbose=False)])
    it = m.best_iteration_ or 1000
    vo = m.predict_proba(Xb, num_iteration=it)[:, 1].astype(np.float32)
    del Xa, Xb, m
    return vo, float(it)

def lgb_l2_full(n_refit):
    Xa, _, Xt = build_p3_frames(np.arange(N_TR), y, None, smooth=20.0, seed=2, add_extra=False)
    m = lgb.LGBMClassifier(
        n_estimators=n_refit, learning_rate=0.07, num_leaves=2, min_child_samples=150,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=1.0, max_bin=255,
        random_state=SEED + 22, n_jobs=THREADS, verbose=-1,
    )
    m.fit(Xa, y)
    tp = m.predict_proba(Xt)[:, 1].astype(np.float32)
    del Xa, Xt, m
    return tp

run_refit_model("m5_lgb_l2_additive", lgb_l2_fold, lgb_l2_full)

# Model 6: XGBoost CPU Hist depth=2 Part-3 recipe (+ 1.25x full refit)
def xgb_d2_cpu_fold(k, tr_i, va_i):
    Xa, Xb, _ = build_p3_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=0, add_extra=False)
    m = xgb.XGBClassifier(
        n_estimators=15000, learning_rate=0.05, max_depth=2, subsample=0.8, colsample_bytree=0.5,
        min_child_weight=8, reg_lambda=1.0, max_bin=256, tree_method="hist", device="cpu",
        eval_metric="auc", early_stopping_rounds=180, enable_categorical=True, max_cat_to_onehot=1,
        random_state=SEED + 33, n_jobs=THREADS,
    )
    m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], verbose=False)
    it = m.best_iteration + 1
    vo = m.predict_proba(Xb, iteration_range=(0, it))[:, 1].astype(np.float32)
    del Xa, Xb, m
    return vo, float(it)

def xgb_d2_cpu_full(n_refit):
    Xa, _, Xt = build_p3_frames(np.arange(N_TR), y, None, smooth=20.0, seed=0, add_extra=False)
    m = xgb.XGBClassifier(
        n_estimators=n_refit, learning_rate=0.05, max_depth=2, subsample=0.8, colsample_bytree=0.5,
        min_child_weight=8, reg_lambda=1.0, max_bin=256, tree_method="hist", device="cpu",
        eval_metric="auc", enable_categorical=True, max_cat_to_onehot=1,
        random_state=SEED + 33, n_jobs=THREADS,
    )
    m.fit(Xa, y, verbose=False)
    tp = m.predict_proba(Xt)[:, 1].astype(np.float32)
    del Xa, Xt, m
    return tp

run_refit_model("m6_xgb_d2_p3_cpu", xgb_d2_cpu_fold, xgb_d2_cpu_full)

# Model 7: Sklearn HistGradientBoostingClassifier (max_leaf_nodes=4) on numeric/TE/orig/dom matrix
print("=== Model 7: Sklearn HistGradientBoosting (max_leaf_nodes=4, GLM-logit + orig + dom) ===")
t0 = time.time()
o_hgb = np.zeros(N_TR, dtype=np.float32)
p_hgb = np.zeros(N_TE, dtype=np.float32)

def _hgb_mat(df, glm_z):
    d = df.copy()
    for c in CATS:
        d[c] = d[c].cat.codes.astype(np.float32)
    arr = d.to_numpy(dtype=np.float32)
    return np.column_stack([arr, glm_z[:, None].astype(np.float32)])

for k, (tr_i, va_i) in enumerate(FOLDS):
    Xa, Xb, Xt = build_p3_frames(tr_i, y[tr_i], va_i, smooth=30.0, seed=k % 3, add_extra=True)
    za, zb, zt = GLM_MARGINS[k]
    m = HistGradientBoostingClassifier(
        max_iter=1500, learning_rate=0.05, max_leaf_nodes=4, min_samples_leaf=100,
        l2_regularization=5.0, max_bins=255, early_stopping=True, n_iter_no_change=60,
        scoring="roc_auc", validation_fraction=0.1, random_state=SEED + k,
    )
    m.fit(_hgb_mat(Xa, za), y[tr_i])
    vo = m.predict_proba(_hgb_mat(Xb, zb))[:, 1].astype(np.float32)
    o_hgb[va_i] = vo
    p_hgb += m.predict_proba(_hgb_mat(Xt, zt))[:, 1].astype(np.float32) / N_FOLDS
    print(f"  m7_sklearn_hgb_l4 fold {k}: AUC {roc_auc_score(y[va_i], vo):.5f} (iters {m.n_iter_})")
    del Xa, Xb, Xt, m
    gc.collect()

oof["m7_sklearn_hgb_l4"], pred["m7_sklearn_hgb_l4"] = o_hgb, p_hgb
secs["m7_sklearn_hgb_l4"] = time.time() - t0
print(f"=> m7_sklearn_hgb_l4 OOF AUC: {roc_auc_score(y, o_hgb):.5f} ({secs['m7_sklearn_hgb_l4']:.1f}s)\n")
""")

md("## 5. Nested Outer-CV Meta-Stacking, Artifacts & Submission")
code(r"""
names = list(oof.keys())
summary = pd.DataFrame({
    "oof_auc": {k: roc_auc_score(y, oof[k]) for k in names},
    "seconds": {k: round(secs[k], 1) for k in names},
}).sort_values("oof_auc", ascending=False)
print("=== Individual Model OOF Summary ===")
print(summary.to_string())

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

winner, win_cv = max([("logreg_c05", lr05_mean), ("logreg_c01", lr01_mean), ("hill_climb", hc_mean)], key=lambda x: x[1])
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
    print("Hill-climb weights:", {k: round(w[k] / tot_w, 4) for k in names})
    test_score = sum((w[k] / tot_w) * RT[k] for k in names)
else:
    C_win = 0.05 if winner == "logreg_c05" else 0.01
    stk = LogisticRegression(C=C_win, max_iter=1500).fit(Z, y)
    print("Stacker logit coefficients:\n" + pd.Series(stk.coef_[0], index=names).sort_values(ascending=False).round(4).to_string())
    test_score = stk.decision_function(ZT)

sub = pd.DataFrame({ID: test[ID], TARGET: rankdata(test_score) / len(test_score)})
assert len(sub) == N_TE and sub[TARGET].between(0.0, 1.0).all() and not sub[TARGET].isna().any()
sub.to_csv(OUT / "submission.csv", index=False)
print(f"\nSaved {OUT / 'submission.csv'} ({sub.shape}) | Total runtime: {(time.time() - T_START)/60:.1f} min")
print(sub.head())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ord_s = summary["oof_auc"].sort_values()
axes[0].barh(ord_s.index, ord_s.values, color="#2b6cb0")
axes[0].set_xlim(max(0.94, ord_s.min() - 0.0008), win_cv + 0.0005)
axes[0].axvline(win_cv, color="#c53030", ls="--", lw=1.5, label=f"Stack ({win_cv:.5f})")
axes[0].set_title("S6E11 CPU Fast Individual OOF vs Outer-CV Stack")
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

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {OUT} ({len(cells)} cells)")
