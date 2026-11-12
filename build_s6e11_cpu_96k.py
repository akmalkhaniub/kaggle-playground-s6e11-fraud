"""Builds CPU Specialist v2 for S6E11:
113-Key Digit-Trie + Curated Top-Pair Joint GLM + 4-Leaf GLM-Boost LGBM
+ 5-Leaf Orig-Domain LGBM + HistGB-L6 + Multi-Layer Perceptron (MLP) Stack.

Uses the exact same StratifiedKFold(5, shuffle=True, random_state=42) split so
all saved oof_*.npy and test_*.npy arrays combine losslessly with CPU v1 & GPU v4.
"""

import json
from pathlib import Path

OUT_DIR = Path(r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_cpu96_notebook")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "s6e11_cpu_96k_pair_glm_boost.ipynb"

cells = []


def md(s: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip()})


md(r"""
# S6E11 Fraud — CPU Specialist v2: 113-Key Digit-Trie + Curated Pair GLM-Boost & MLP

**Complementary diversity for multi-family stacking (same `StratifiedKFold(5, seed=42)`):**
1. **113-Key Digit Trie & Curated Top-Pair Encoder**: Expands `FLOATS6` into 12 digit-position keys (`cents`, `ctens`, `cones`, `int`, `ten`, `hun`, `dec`, `mod10`, `mod100`, `l1`, `l2`, `l3`) plus 16 curated domain/top-feature pairwise crosses and 6-flag bitmask pattern.
2. **Rich Joint Sparse GLM (`C=0.02`)**: Splines + exact/pair OHE (`min_frequency=5`) + 113 standardized TE logits with leak-free 3-way inner-CV base margins.
3. **4-Leaf LightGBM Boosted from Rich GLM** (2 seeds + 1.25x full refit) with clean core features (`colsample=0.6`) so extra keys never dilute strong splitters.
4. **5-Leaf Regularized LightGBM** (`smooth=60`, Orig 20K lookups + Domain features, 2 seeds + 1.25x full refit).
5. **Sklearn HistGradientBoosting (`max_leaf_nodes=6`) + Tabular Neural `MLPClassifier`** for genuine non-tree neural error diversity.
""")

code(r"""
import gc, json, os, random, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logit
from scipy.stats import rankdata

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

import lightgbm as lgb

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
print(f"CPU threads: {THREADS} | LGB {lgb.__version__}")
""")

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
DOM_FULL["amt_per_txn24h"] = (full_raw["amount_usd"] / (full_raw["txn_count_last_24h"].clip(lower=0) + 1.0)).astype(np.float32)
DOM_FULL["cust_card_ratio"] = (full_raw["card_age_months"] / (full_raw["customer_age"].clip(lower=1) * 12.0)).astype(np.float32)
for c in ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km", "merchant_risk_score", "velocity_score"]:
    vc = full_raw[c].value_counts()
    DOM_FULL[f"cnt_{c}"] = full_raw[c].map(vc).astype(np.float32)
DOM_TR = DOM_FULL.iloc[:N_TR].reset_index(drop=True)
DOM_TE = DOM_FULL.iloc[N_TR:].reset_index(drop=True)
""")

code(r"""
t_prep = time.time()
DIGIT_KEYS = {}
CENTS_TR_DF = pd.DataFrame(index=np.arange(N_TR))
CENTS_TE_DF = pd.DataFrame(index=np.arange(N_TE))

for c in FLOATS6:
    x = full_raw[c].astype(np.float64).to_numpy()
    i = np.floor(x).astype(np.int64)
    abs_i = np.abs(i)
    s = pd.Series(abs_i.astype(str))
    cents = (np.round(x * 100.0).astype(np.int64) % 100)
    k_ten = np.floor(x / 10.0).astype(np.int64)
    k_hun = np.floor(x / 100.0).astype(np.int64)
    k_dec = np.floor(x * 10.0 + 1e-6).astype(np.int64)
    k_l1 = (s.str.len() * 10 + s.str[0].astype(int)).to_numpy(dtype=np.int64)
    k_l2 = (s.str.len() * 100 + s.str[:2].astype(int)).to_numpy(dtype=np.int64)
    k_l3 = (s.str.len() * 1000 + s.str[:3].astype(int)).to_numpy(dtype=np.int64)

    CENTS_TR_DF[f"cents_{c}"] = cents[:N_TR].astype(np.int16)
    CENTS_TE_DF[f"cents_{c}"] = cents[N_TR:].astype(np.int16)

    DIGIT_KEYS[f"cents_{c}"] = cents
    DIGIT_KEYS[f"ctens_{c}"] = (cents // 10)
    DIGIT_KEYS[f"cones_{c}"] = (cents % 10)
    DIGIT_KEYS[f"key_int_{c}"] = i
    DIGIT_KEYS[f"key_ten_{c}"] = k_ten
    DIGIT_KEYS[f"key_hun_{c}"] = k_hun
    DIGIT_KEYS[f"key_dec_{c}"] = k_dec
    DIGIT_KEYS[f"key_mod10_{c}"] = (abs_i % 10)
    DIGIT_KEYS[f"key_mod100_{c}"] = (abs_i % 100)
    DIGIT_KEYS[f"key_l1_{c}"] = k_l1
    DIGIT_KEYS[f"key_l2_{c}"] = k_l2
    DIGIT_KEYS[f"key_l3_{c}"] = k_l3

DIGIT_KEYS_DF = pd.DataFrame(DIGIT_KEYS)

# 6-bit boolean flag pattern + 16 curated domain crosses (no noisy 276 brute-force pairs)
base_codes = {}
for c in FEATS:
    codes, uniq = pd.factorize(full_raw[c].to_numpy(), sort=False)
    base_codes[c] = (codes.astype(np.int64), len(uniq))
for c in DIGIT_KEYS_DF.columns:
    codes, uniq = pd.factorize(DIGIT_KEYS_DF[c].to_numpy(), sort=False)
    base_codes[c] = (codes.astype(np.int64), len(uniq))

flag_pat = np.zeros(N_TR + N_TE, dtype=np.int64)
for b in BOOLS:
    flag_pat = flag_pat * 2 + full_raw[b].to_numpy(dtype=np.int64)

PAIR_SPECS = [
    ("key_int_merchant_risk_score", "key_int_velocity_score"),
    ("key_l2_amount_usd", "key_int_merchant_risk_score"),
    ("key_l2_account_balance_usd", "key_l2_amount_usd"),
    ("key_int_hours_since_last_txn", "key_int_distance_from_home_km"),
    ("merchant_category", "channel"),
    ("merchant_category", "auth_method"),
    ("channel", "auth_method"),
    ("device_type", "channel"),
    ("is_foreign_transaction", "ip_country_mismatch"),
    ("used_vpn", "ip_country_mismatch"),
    ("billing_shipping_mismatch", "is_foreign_transaction"),
    ("is_new_merchant", "is_ai_generated_scam_attempt"),
    ("cvv_retry_count", "prior_disputes"),
    ("time_of_day_hour", "channel"),
    ("time_of_day_hour", "day_of_week"),
    ("is_ai_generated_scam_attempt", "auth_method"),
]

PAIR_RAW_DF = pd.DataFrame({"flag_pattern": flag_pat})
for c1, c2 in PAIR_SPECS:
    a1, _ = base_codes[c1]
    a2, n2 = base_codes[c2]
    PAIR_RAW_DF[f"px_{c1}_{c2}"] = a1 * (n2 + 1) + a2

key_arrays, KEY_NAMES, KEY_CARD, IS_CORE_P3 = [], [], [], []
CORE_DIGIT_PREFIXES = ("cents_", "key_int_", "key_ten_", "key_dec_", "key_l1_", "key_l2_")

for c in FEATS:
    arr, card = base_codes[c]
    key_arrays.append(arr.astype(np.int32))
    KEY_NAMES.append(f"te_{c}")
    KEY_CARD.append(card)
    IS_CORE_P3.append(True)

for c in DIGIT_KEYS_DF.columns:
    arr, card = base_codes[c]
    key_arrays.append(arr.astype(np.int32))
    KEY_NAMES.append(f"te_{c}")
    KEY_CARD.append(card)
    IS_CORE_P3.append(c.startswith(CORE_DIGIT_PREFIXES))

for c in PAIR_RAW_DF.columns:
    codes, uniq = pd.factorize(PAIR_RAW_DF[c].to_numpy(), sort=False)
    key_arrays.append(codes.astype(np.int32))
    KEY_NAMES.append(f"te_{c}")
    KEY_CARD.append(len(uniq))
    IS_CORE_P3.append(False)

KEY_CODES = np.column_stack(key_arrays)
CORE_IDX = [idx for idx, flag in enumerate(IS_CORE_P3) if flag]
PAIR_ONLY_IDX = [idx for idx, n in enumerate(KEY_NAMES) if n.startswith("te_px_") or n == "te_flag_pattern"]
VAL_KEY_SET = {f"te_{c}" for c in NUMS} | {f"te_{c}" for c in DIGIT_KEYS_DF.columns} | {f"te_{c}" for c in PAIR_RAW_DF.columns}
VAL_KEY_IDX = [idx for idx, n in enumerate(KEY_NAMES) if n in VAL_KEY_SET]
del key_arrays, base_codes, full_raw, DIGIT_KEYS_DF, PAIR_RAW_DF, DIGIT_KEYS
gc.collect()
print(f"Indexed {len(KEY_NAMES)} TE keys ({len(CORE_IDX)} core + {len(KEY_NAMES)-len(CORE_IDX)} fine/pair) in {time.time()-t_prep:.1f}s")

def compute_te(tr_idx, y_tr, va_idx=None, smooth=20.0, inner=5, seed=0):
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
            te_tr[vj, j] = ((tot_pos - vp + prior * smooth) / (tot_cnt - vc + smooth))[cv]
        full_rate = (tot_pos + prior * smooth) / (tot_cnt + smooth)
        if va_idx is not None:
            te_va[:, j] = full_rate[codes[va_idx]]
        te_ts[:, j] = full_rate[codes[N_TR:]]
    return te_tr, te_va, te_ts

def build_tree_frames(tr_idx, y_tr, va_idx=None, smooth=20.0, seed=0, include_pairs=True, include_extra=False):
    te_tr, te_va, te_ts = compute_te(tr_idx, y_tr, va_idx, smooth=smooth, seed=seed)
    sel_idx = CORE_IDX + (PAIR_ONLY_IDX if include_pairs else [])
    sel_names = [KEY_NAMES[i] for i in sel_idx]

    def _assemble(base_df, cents_df, te_arr, orig_df, dom_df):
        parts = [
            base_df.reset_index(drop=True),
            cents_df.reset_index(drop=True),
            pd.DataFrame(te_arr[:, sel_idx], columns=sel_names),
        ]
        if include_extra:
            if orig_df.shape[1] > 0:
                parts.append(orig_df.reset_index(drop=True))
            parts.append(dom_df.reset_index(drop=True))
        return pd.concat(parts, axis=1)

    Xa = _assemble(X_RAW_TR.iloc[tr_idx], CENTS_TR_DF.iloc[tr_idx], te_tr, G_TR.iloc[tr_idx], DOM_TR.iloc[tr_idx])
    Xt = _assemble(X_RAW_TE, CENTS_TE_DF, te_ts, G_TE, DOM_TE)
    Xb = _assemble(X_RAW_TR.iloc[va_idx], CENTS_TR_DF.iloc[va_idx], te_va, G_TR.iloc[va_idx], DOM_TR.iloc[va_idx]) if va_idx is not None else None
    return Xa, Xb, Xt
""")

code(r"""
LOG_SCALE_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn"]
DENSE_LOG_ALL = pd.concat([X_RAW_TR[NUMS], X_RAW_TE[NUMS]], axis=0, ignore_index=True).astype(np.float32)
for c in LOG_SCALE_COLS:
    DENSE_LOG_ALL[c] = np.log1p(DENSE_LOG_ALL[c].clip(lower=0.0)).astype(np.float32)
DENSE_LOG_NP = DENSE_LOG_ALL.to_numpy(dtype=np.float32)
del DENSE_LOG_ALL
gc.collect()

CATS_STR_TR = X_RAW_TR[CATS].astype(str)
CATS_STR_TE = X_RAW_TE[CATS].astype(str)
BOOL_VALS_TR = X_RAW_TR[BOOLS].to_numpy(dtype=np.float32)
BOOL_VALS_TE = X_RAW_TE[BOOLS].to_numpy(dtype=np.float32)
TMP_TE_DIR = Path("/tmp/c2_fold_te")
TMP_TE_DIR.mkdir(parents=True, exist_ok=True)

def fit_rich_glm_fold(tr_idx, y_tr, va_idx=None, C=0.02, seed=0, inner_cv_margins=True):
    te_tr, te_va, te_ts = compute_te(tr_idx, y_tr, va_idx, smooth=20.0, seed=seed)

    def _logit(arr):
        q = np.clip(arr, 1e-6, 1.0 - 1e-6)
        return np.log(q / (1.0 - q)).astype(np.float32)

    z_tr_raw = DENSE_LOG_NP[tr_idx]
    sc_n = StandardScaler().fit(z_tr_raw)
    zn_tr = sc_n.transform(z_tr_raw).astype(np.float32)
    spl = SplineTransformer(n_knots=8, degree=3, knots="quantile").fit(zn_tr)
    oh_c = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(CATS_STR_TR.iloc[tr_idx])
    oh_v = OneHotEncoder(handle_unknown="ignore", min_frequency=5, dtype=np.float32).fit(KEY_CODES[tr_idx][:, VAL_KEY_IDX])
    sc_e = StandardScaler().fit(_logit(te_tr))

    def _design(idx, bools, cats, te_arr, is_test=False):
        raw_slice = DENSE_LOG_NP[N_TR:] if is_test else DENSE_LOG_NP[idx]
        key_slice = KEY_CODES[N_TR:][:, VAL_KEY_IDX] if is_test else KEY_CODES[idx][:, VAL_KEY_IDX]
        zn = sc_n.transform(raw_slice).astype(np.float32)
        sp_mat = spl.transform(zn).astype(np.float32)
        return sparse.hstack([
            sparse.csr_matrix(zn),
            sparse.csr_matrix(bools),
            oh_c.transform(cats),
            sparse.csr_matrix(sp_mat),
            oh_v.transform(key_slice),
            sparse.csr_matrix(sc_e.transform(_logit(te_arr)).astype(np.float32)),
        ]).tocsr()

    Da = _design(tr_idx, BOOL_VALS_TR[tr_idx], CATS_STR_TR.iloc[tr_idx], te_tr, is_test=False)
    m_full = LogisticRegression(C=C, max_iter=1000, tol=3e-5).fit(Da, y_tr)
    ncols, nit = Da.shape[1], int(m_full.n_iter_[0])

    Dt = _design(None, BOOL_VALS_TE, CATS_STR_TE, te_ts, is_test=True)
    zt = m_full.decision_function(Dt).astype(np.float32)
    del Dt

    if va_idx is not None:
        Db = _design(va_idx, BOOL_VALS_TR[va_idx], CATS_STR_TR.iloc[va_idx], te_va, is_test=False)
        zb = m_full.decision_function(Db).astype(np.float32)
        del Db
    else:
        zb = None
    del m_full, zn_tr, sc_n, spl, oh_c, oh_v, sc_e
    gc.collect()

    if inner_cv_margins and va_idx is not None:
        za = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr_idx, y_tr):
            m_in = LogisticRegression(C=C, max_iter=700, tol=5e-5).fit(Da[itr], y_tr[itr])
            za[iva] = m_in.decision_function(Da[iva]).astype(np.float32)
            del m_in
    else:
        za = None
    del Da
    gc.collect()
    return za, zb, zt, ncols, nit, (te_tr, te_va, te_ts)

oof, pred, secs = {}, {}, {}
GLM_MARGINS = {}

print("=== Model 1: 113-Key + Pair Joint Sparse GLM (C=0.02) ===")
t0 = time.time()
oof_glm = np.zeros(N_TR, dtype=np.float32)
for k, (tr_i, va_i) in enumerate(FOLDS):
    za, zb, zt, ncols, nit, (te_tr, te_va, te_ts) = fit_rich_glm_fold(tr_i, y[tr_i], va_i, C=0.02, seed=0, inner_cv_margins=True)
    oof_glm[va_i] = zb
    GLM_MARGINS[k] = (za, zb, zt)
    np.save(TMP_TE_DIR / f"tr_k{k}.npy", te_tr)
    np.save(TMP_TE_DIR / f"va_k{k}.npy", te_va)
    np.save(TMP_TE_DIR / f"ts_k{k}.npy", te_ts)
    del te_tr, te_va, te_ts
    gc.collect()
    print(f"  glm_113k fold {k}: AUC {roc_auc_score(y[va_i], zb):.5f} ({ncols:,} cols, {nit} iters)")

_, _, pred_glm_full, ncols_f, nit_f, _ = fit_rich_glm_fold(np.arange(N_TR), y, None, C=0.02, seed=0, inner_cv_margins=False)
GLM_FULL_ZA = oof_glm.copy()
GLM_FULL_ZT = pred_glm_full.copy()
oof["c2_glm_113k_c02"] = oof_glm
pred["c2_glm_113k_c02"] = pred_glm_full
secs["c2_glm_113k_c02"] = time.time() - t0
print(f"=> c2_glm_113k_c02 OOF AUC: {roc_auc_score(y, oof_glm):.5f} ({secs['c2_glm_113k_c02']:.1f}s)\n")
gc.collect()
""")

code(r"""
def run_refit_model(name, train_fold_fn, train_full_fn):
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

# Model 2: 4-Leaf LightGBM Boosted from 113-Key Rich GLM (2 seeds + 1.25x full refit)
def lgb_l4_glm_boost_fold(k, tr_i, va_i):
    za, zb, _ = GLM_MARGINS[k]
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(2):
        Xa, Xb, _ = build_tree_frames(tr_i, y[tr_i], va_i, smooth=20.0, seed=s, include_pairs=True, include_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=20000, learning_rate=0.025, num_leaves=4, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_lambda=2.0, max_bin=255,
            random_state=SEED + 100 + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y[tr_i], init_score=za, eval_set=[(Xb, y[va_i])], eval_init_score=[zb],
              eval_metric="auc", callbacks=[lgb.early_stopping(300, verbose=False)])
        it = m.best_iteration_ or 800
        vo += (m.predict(Xb, raw_score=True) + zb).astype(np.float32) / 2.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def lgb_l4_glm_boost_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(2):
        Xa, _, Xt = build_tree_frames(full_idx, y, None, smooth=20.0, seed=s, include_pairs=True, include_extra=False)
        m = lgb.LGBMClassifier(
            n_estimators=n_refit, learning_rate=0.025, num_leaves=4, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_lambda=2.0, max_bin=255,
            random_state=SEED + 100 + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y, init_score=GLM_FULL_ZA)
        tp += (m.predict(Xt, raw_score=True) + GLM_FULL_ZT).astype(np.float32) / 2.0
        del Xa, Xt, m
    return tp

run_refit_model("c2_lgb_l4_glm_boost_113k", lgb_l4_glm_boost_fold, lgb_l4_glm_boost_full)

# Model 3: 5-Leaf Regularized LightGBM (smooth=60 + Pairs + Orig 20K + Domain)
def lgb_l5_orig_pair_fold(k, tr_i, va_i):
    vo, its = np.zeros(len(va_i), dtype=np.float32), []
    for s in range(2):
        Xa, Xb, _ = build_tree_frames(tr_i, y[tr_i], va_i, smooth=60.0, seed=10 + s, include_pairs=True, include_extra=True)
        m = lgb.LGBMClassifier(
            n_estimators=20000, learning_rate=0.03, num_leaves=5, min_child_samples=120,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=5.0, max_bin=255,
            random_state=SEED + 200 + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc", callbacks=[lgb.early_stopping(250, verbose=False)])
        it = m.best_iteration_ or 1000
        vo += m.predict_proba(Xb)[:, 1].astype(np.float32) / 2.0
        its.append(it)
        del Xa, Xb, m
    return vo, float(np.mean(its))

def lgb_l5_orig_pair_full(n_refit):
    tp = np.zeros(N_TE, dtype=np.float32)
    full_idx = np.arange(N_TR)
    for s in range(2):
        Xa, _, Xt = build_tree_frames(full_idx, y, None, smooth=60.0, seed=10 + s, include_pairs=True, include_extra=True)
        m = lgb.LGBMClassifier(
            n_estimators=n_refit, learning_rate=0.03, num_leaves=5, min_child_samples=120,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_lambda=5.0, max_bin=255,
            random_state=SEED + 200 + s, n_jobs=THREADS, verbose=-1,
        )
        m.fit(Xa, y)
        tp += m.predict_proba(Xt)[:, 1].astype(np.float32) / 2.0
        del Xa, Xt, m
    return tp

run_refit_model("c2_lgb_l5_s60_orig_pair", lgb_l5_orig_pair_fold, lgb_l5_orig_pair_full)
""")

code(r"""
def _logit_clip(arr):
    q = np.clip(arr, 1e-6, 1.0 - 1e-6)
    return np.log(q / (1.0 - q)).astype(np.float32)

del KEY_CODES
gc.collect()

# Model 4: Sklearn HistGradientBoosting (max_leaf_nodes=6, 113-key TE + pairs + Orig + GLM logit)
print("=== Model 4: Sklearn HistGradientBoosting (max_leaf_nodes=6, 113-key TE) ===")
t0 = time.time()
oof_hgb = np.zeros(N_TR, dtype=np.float32)
pred_hgb = np.zeros(N_TE, dtype=np.float32)
CAT_INT_TR = np.column_stack([X_RAW_TR[c].cat.codes.to_numpy(dtype=np.float32) for c in CATS])
CAT_INT_TE = np.column_stack([X_RAW_TE[c].cat.codes.to_numpy(dtype=np.float32) for c in CATS])
NUM_BOOL_TR = np.column_stack([X_RAW_TR[NUMS].to_numpy(dtype=np.float32), BOOL_VALS_TR, CAT_INT_TR, G_TR.to_numpy(dtype=np.float32), DOM_TR.to_numpy(dtype=np.float32)])
NUM_BOOL_TE = np.column_stack([X_RAW_TE[NUMS].to_numpy(dtype=np.float32), BOOL_VALS_TE, CAT_INT_TE, G_TE.to_numpy(dtype=np.float32), DOM_TE.to_numpy(dtype=np.float32)])
del CAT_INT_TR, CAT_INT_TE
gc.collect()

for k, (tr_i, va_i) in enumerate(FOLDS):
    te_tr = np.load(TMP_TE_DIR / f"tr_k{k}.npy")
    te_va = np.load(TMP_TE_DIR / f"va_k{k}.npy")
    te_ts = np.load(TMP_TE_DIR / f"ts_k{k}.npy")
    za, zb, zt = GLM_MARGINS[k]
    Xa_h = np.column_stack([NUM_BOOL_TR[tr_i], _logit_clip(te_tr), za])
    Xb_h = np.column_stack([NUM_BOOL_TR[va_i], _logit_clip(te_va), zb])
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=1000, max_leaf_nodes=6, min_samples_leaf=150,
        l2_regularization=5.0, early_stopping=True, n_iter_no_change=35, validation_fraction=0.1,
        random_state=SEED + 300 + k,
    )
    hgb.fit(Xa_h, y[tr_i])
    vo = hgb.predict_proba(Xb_h)[:, 1].astype(np.float32)
    oof_hgb[va_i] = vo
    Xt_h = np.column_stack([NUM_BOOL_TE, _logit_clip(te_ts), zt])
    pred_hgb += hgb.predict_proba(Xt_h)[:, 1].astype(np.float32) / N_FOLDS
    print(f"  c2_hgb_l6_113k fold {k}: AUC {roc_auc_score(y[va_i], vo):.5f} (iters {hgb.n_iter_})")
    del Xa_h, Xb_h, Xt_h, hgb, te_tr, te_va, te_ts
    gc.collect()
oof["c2_hgb_l6_113k"], pred["c2_hgb_l6_113k"], secs["c2_hgb_l6_113k"] = oof_hgb, pred_hgb, time.time() - t0
print(f"=> c2_hgb_l6_113k OOF AUC: {roc_auc_score(y, oof_hgb):.5f} ({secs['c2_hgb_l6_113k']:.1f}s)\n")
del NUM_BOOL_TR, NUM_BOOL_TE
gc.collect()

# Model 5: Tabular Neural MLPClassifier on Standardized Log-Nums + OneHot Cats + 113-Key TE Logits + GLM Logit
print("=== Model 5: Neural MLPClassifier (128, 64) on 113-Key TE Logits + GLM Margin ===")
t0 = time.time()
oof_mlp = np.zeros(N_TR, dtype=np.float32)
pred_mlp = np.zeros(N_TE, dtype=np.float32)
oh_mlp = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32).fit(CATS_STR_TR)
CAT_OHE_TR = oh_mlp.transform(CATS_STR_TR)
CAT_OHE_TE = oh_mlp.transform(CATS_STR_TE)
MLP_DENSE_TR = np.column_stack([DENSE_LOG_NP[:N_TR], BOOL_VALS_TR, CAT_OHE_TR, G_TR.to_numpy(dtype=np.float32)])
MLP_DENSE_TE = np.column_stack([DENSE_LOG_NP[N_TR:], BOOL_VALS_TE, CAT_OHE_TE, G_TE.to_numpy(dtype=np.float32)])
del CAT_OHE_TR, CAT_OHE_TE, DENSE_LOG_NP
gc.collect()

def _scale_inplace(mat, mean, scale):
    mat -= mean
    mat /= scale
    np.clip(mat, -6.0, 6.0, out=mat)
    return mat

for k, (tr_i, va_i) in enumerate(FOLDS):
    te_tr = np.load(TMP_TE_DIR / f"tr_k{k}.npy")
    te_va = np.load(TMP_TE_DIR / f"va_k{k}.npy")
    te_ts = np.load(TMP_TE_DIR / f"ts_k{k}.npy")
    za, zb, zt = GLM_MARGINS[k]
    Xa_m = np.column_stack([MLP_DENSE_TR[tr_i], _logit_clip(te_tr), za])
    Xb_m = np.column_stack([MLP_DENSE_TR[va_i], _logit_clip(te_va), zb])
    del te_tr, te_va
    sc_mean = Xa_m.mean(axis=0, dtype=np.float64).astype(np.float32)
    sc_std = np.where(Xa_m.std(axis=0, dtype=np.float64) < 1e-6, 1.0, Xa_m.std(axis=0, dtype=np.float64)).astype(np.float32)
    _scale_inplace(Xa_m, sc_mean, sc_std)
    _scale_inplace(Xb_m, sc_mean, sc_std)
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu", alpha=2.5, batch_size=2048,
        learning_rate_init=0.001, max_iter=30, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=5, random_state=SEED + 400 + k,
    )
    mlp.fit(Xa_m, y[tr_i])
    vo = mlp.predict_proba(Xb_m)[:, 1].astype(np.float32)
    oof_mlp[va_i] = vo
    del Xa_m, Xb_m
    Xt_m = np.column_stack([MLP_DENSE_TE, _logit_clip(te_ts), zt])
    del te_ts
    _scale_inplace(Xt_m, sc_mean, sc_std)
    pred_mlp += mlp.predict_proba(Xt_m)[:, 1].astype(np.float32) / N_FOLDS
    print(f"  c2_mlp_128_64 fold {k}: AUC {roc_auc_score(y[va_i], vo):.5f} (epochs {mlp.n_iter_})")
    del Xt_m, mlp
    gc.collect()
import shutil as _shutil
_shutil.rmtree(TMP_TE_DIR, ignore_errors=True)
del MLP_DENSE_TR, MLP_DENSE_TE
oof["c2_mlp_128_64"], pred["c2_mlp_128_64"], secs["c2_mlp_128_64"] = oof_mlp, pred_mlp, time.time() - t0
print(f"=> c2_mlp_128_64 OOF AUC: {roc_auc_score(y, oof_mlp):.5f} ({secs['c2_mlp_128_64']:.1f}s)\n")
gc.collect()
""")

code(r"""
names = list(oof.keys())
summary = pd.DataFrame({
    "oof_auc": {k: roc_auc_score(y, oof[k]) for k in names},
    "seconds": {k: round(secs[k], 1) for k in names},
}).sort_values("oof_auc", ascending=False)
print("=== CPU Specialist v2 OOF Summary ===")
print(summary.to_string())

manifest = {}
for k in names:
    np.save(OUT / f"oof_{k}.npy", oof[k])
    np.save(OUT / f"test_{k}.npy", pred[k])
    manifest[k] = {"oof_auc": float(roc_auc_score(y, oof[k])), "seconds": round(float(secs[k]), 1)}
(OUT / "oof_manifest.json").write_text(json.dumps(manifest, indent=2))

rk = lambda v: rankdata(v) / len(v)
Z = np.column_stack([logit(np.clip(rk(oof[k]), 1e-6, 1.0 - 1e-6)) for k in names])
ZT = np.column_stack([logit(np.clip(rk(pred[k]), 1e-6, 1.0 - 1e-6)) for k in names])

scores = []
for sd in (7, 8, 9):
    o = np.zeros(N_TR, dtype=np.float64)
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
        o[va_i] = LogisticRegression(C=0.05, max_iter=1000).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i])
    scores.append(roc_auc_score(y, o))
print(f"CPU v2 Outer-CV (splits 7,8,9): {np.mean(scores):.6f} {np.round(scores, 6)}")

stk = LogisticRegression(C=0.05, max_iter=1500).fit(Z, y)
print("Stacker coefs:\n" + pd.Series(stk.coef_[0], index=names).round(4).to_string())
test_score = stk.decision_function(ZT)

sub = pd.DataFrame({ID: test[ID], TARGET: rankdata(test_score) / len(test_score)})
sub.to_csv(OUT / "submission.csv", index=False)
print(f"Saved {OUT / 'submission.csv'} ({sub.shape}) | Total runtime: {(time.time() - T_START)/60:.1f} min")
print(sub.head())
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
