"""Builds Diverse Neural GPU Specialist (v6) for S6E11:
1. Tuned Fixed-2-Epoch RealMLP (PBLD periodic embeddings, n_ens=8, flat_anneal, EMA, 3-seed bag)
2. TabM-Style Rank-1 BatchEnsemble ResNet with Quantile Piecewise-Linear Numerical Embeddings (PLE, k=16, 2-seed bag)

Uses the exact same StratifiedKFold(5, shuffle=True, random_state=42) split so
oof_g2_realmlp_fixed2e.npy, oof_g2_tabm_rank1_res.npy, and test_*.npy stack
losslessly with CPU v1, GPU v4, GPU Digit-CNN v5, and CPU v2 113-Key.
"""

import json
from pathlib import Path

OUT_DIR = Path(r"G:\ReplitProjects\hackathons\kaggle-playground-s6e11-fraud\kaggle_nn_notebook")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "s6e11_gpu_fixed_realmlp_tabm.ipynb"

cells = []


def md(s: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip()})


md(r"""
# S6E11 Fraud — Diverse Neural GPU Ensemble: Fixed-Epoch `RealMLP` + Quantile-PLE `TabM`

**Why these two neural families add complementary lift to GBDTs, Sparse GLM, and 1D-CNN:**
1. **`g2_realmlp_fixed2e` (3-seed bagged fixed-2-epoch `RealMLP-TD`)**: Uses Periodic Basis with Learned Decay (`PBLDEmbedding`, `sigma=5.0`), `NTPLinear`, tuned 5-group AdamW learning rates, label smoothing (`0.04` cosine decay), mixed `0.5*BCE + 0.5*Focal` loss, and exact **2-epoch fixed schedule** (`use_early_stopping=False`) + `EMA(0.997875)` on digit-floor + decimal + quantile-bin + fold-`TargetEncoder` features. Avoids early-stopping overfitting drift on 700k tabular rows.
2. **`g2_tabm_rank1_res` (2-seed bagged `TabM` Rank-1 BatchEnsemble + Piecewise-Linear Encoding)**: Completely distinct continuous representation (`Q-PLE-L` quantile bin interpolation, no periodic cosine frequencies) + $K=16$ rank-1 modulated MLP ensemble trained with **independent per-head losses** so all 16 sub-networks maintain diversity, enriched with hash-filtered Original 20K smoothed priors and domain interaction ratios.
3. **Aligned CV**: Exact shared `StratifiedKFold(5, shuffle=True, random_state=42)` split for zero-leakage multi-family stacking.
""")

code(r"""
import gc, json, math, os, random, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, TargetEncoder

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
N_FOLDS = 5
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
T_START = time.time()
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT.mkdir(parents=True, exist_ok=True)
print(f"Device: {DEVICE} | Torch: {torch.__version__}")
""")

md("## 1. Load Competition Data, Base Split & Clean Original 20K Priors")
code(r"""
train_path = next(Path("/kaggle/input").rglob("train.csv"))
COMP_DIR = train_path.parent
train = pd.read_csv(COMP_DIR / "train.csv")
test = pd.read_csv(COMP_DIR / "test.csv")

FEATS = [c for c in test.columns if c != ID]
CATS_RAW = train[FEATS].select_dtypes(include=["object", "string", "category"]).columns.tolist()
BOOLS_RAW = train[FEATS].select_dtypes(include=["bool"]).columns.tolist()
NUMS_RAW = [c for c in FEATS if c not in CATS_RAW and c not in BOOLS_RAW]

y = train[TARGET].astype(np.int64).to_numpy()
N_TR, N_TE = len(train), len(test)
FOLDS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(train, y))
print(f"Train: {train.shape} (fraud={y.mean():.4%}) | Test: {test.shape}")

# Leakage-clean Original 20K lookups for TabM domain representation
orig_path = next(iter(Path("/kaggle/input").rglob("credit_card_fraud_2026.csv")), None)
ORIG_TR = pd.DataFrame(index=np.arange(N_TR))
ORIG_TE = pd.DataFrame(index=np.arange(N_TE))

if orig_path is not None:
    orig = pd.read_csv(orig_path)
    full_feats = pd.concat([train[FEATS], test[FEATS]], axis=0, ignore_index=True)
    for b in BOOLS_RAW:
        full_feats[b] = full_feats[b].astype(np.int8)
    for c in CATS_RAW:
        full_feats[c] = full_feats[c].astype(str)
    comp_hash = pd.util.hash_pandas_object(full_feats[FEATS].astype(str), index=False)

    orig_feat_str = orig[FEATS].copy()
    for b in BOOLS_RAW:
        orig_feat_str[b] = orig_feat_str[b].astype(np.int8)
    for c in CATS_RAW:
        orig_feat_str[c] = orig_feat_str[c].astype(str)
    orig_hash = pd.util.hash_pandas_object(orig_feat_str.astype(str), index=False)
    orig_fit = orig.loc[~orig_hash.isin(comp_hash)].reset_index(drop=True)
    oy = orig_fit[TARGET].astype(np.int64).to_numpy()
    o_prior = float(oy.mean())
    print(f"Original dataset: {orig.shape} -> {len(orig_fit):,} clean rows (fraud={o_prior:.4f})")

    for c in ["merchant_risk_score", "velocity_score", "customer_age"] + CATS_RAW + BOOLS_RAW:
        s_tr = full_feats[c].iloc[:N_TR].astype(str).to_numpy()
        s_te = full_feats[c].iloc[N_TR:].astype(str).to_numpy()
        s_or = orig_fit[c].astype(np.int8).astype(str) if c in BOOLS_RAW else orig_fit[c].astype(str)
        agg = pd.DataFrame({"k": s_or, "y": oy}).groupby("k")["y"].agg(["sum", "count"])
        rate = (agg["sum"] + 20.0 * o_prior) / (agg["count"] + 20.0)
        ORIG_TR[f"orig_{c}"] = pd.Series(s_tr).map(rate).fillna(o_prior).astype(np.float32).to_numpy()
        ORIG_TE[f"orig_{c}"] = pd.Series(s_te).map(rate).fillna(o_prior).astype(np.float32).to_numpy()
    del full_feats, orig, orig_fit, orig_feat_str, comp_hash, orig_hash
    gc.collect()
""")

md("## 2. Digit/Decimal/Combo Feature Engineering + Fixed-2-Epoch `RealMLP-TD` (3-Seed Bag)")
code(r"""
def build_realmlp_features(df_tr_in: pd.DataFrame, df_te_in: pd.DataFrame):
    df_tr = df_tr_in[FEATS].copy()
    df_te = df_te_in[FEATS].copy()

    base_cats = CATS_RAW + BOOLS_RAW
    base_nums = list(NUMS_RAW)
    cat_map = {}

    combos = [
        ("merchant_category", "card_type", "txn_count_last_24h"),
        ("merchant_category", "customer_age"),
        ("merchant_category", "channel"),
        ("channel", "auth_method"),
    ]

    # Map with 0 reserved strictly for unknown/unseen test categories
    def _encode_df(df: pd.DataFrame, fit: bool):
        for col in base_cats:
            vals = df[col].astype(str)
            if fit:
                codes, uniq = pd.factorize(vals, sort=True)
                cat_map[col] = {cat: i + 1 for i, cat in enumerate(uniq)}
                df[col] = (codes + 1).astype(np.int32)
            else:
                cmap = cat_map[col]
                df[col] = vals.map(cmap).fillna(0).astype(np.int32)

        for col, dlist in (("amount_usd", (-3,)), ("account_balance_usd", (-1,))):
            for d in dlist:
                dn = f"{col}_d{d}_"
                vals = (np.floor(df[col].to_numpy(dtype=np.float64) * (10.0 ** d)) % 10).astype(np.int32)
                if fit:
                    uniq = sorted(np.unique(vals))
                    cat_map[dn] = {v: i + 1 for i, v in enumerate(uniq)}
                cmap = cat_map[dn]
                df[dn] = pd.Series(vals, index=df.index).map(cmap).fillna(0).astype(np.int32)

        dec_cols = ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]
        for col in dec_cols:
            df[f"_{col}_decimal"] = (df[col].astype(np.float64) % 1.0).round(2).astype(np.float32)

        floor_src = base_nums + [f"_{c}_decimal" for c in dec_cols]
        for col in floor_src:
            cn = f"{col}_cat_" if col in base_nums else f"{col[1:]}_cat_"
            vals = np.floor(df[col].to_numpy(dtype=np.float64)) if col in base_nums else df[col].to_numpy(dtype=np.float32)
            if fit:
                codes, uniq = pd.factorize(vals, sort=True)
                cat_map[cn] = {v: i + 1 for i, v in enumerate(uniq)}
                df[cn] = (codes + 1).astype(np.int32)
            else:
                cmap = cat_map[cn]
                df[cn] = pd.Series(vals, index=df.index).map(cmap).fillna(0).astype(np.int32)

        df = df.drop(["_distance_from_home_km_decimal"], axis=1)

        bin_cfg = {"merchant_risk_score": [7], "hours_since_last_txn": [500, 1000]}
        for col, blist in bin_cfg.items():
            for nb in blist:
                bn = f"{col}_{nb}_quantile_bin_"
                nb_eff = nb if len(df) >= 2000 else min(nb, max(2, len(df) // 4))
                if fit:
                    kb = KBinsDiscretizer(n_bins=nb_eff, encode="ordinal", strategy="quantile", subsample=None)
                    binned = kb.fit_transform(df[[col]]).ravel().astype(np.int32) + 1
                    cat_map[bn] = kb
                else:
                    kb = cat_map[bn]
                    binned = kb.transform(df[[col]]).ravel().astype(np.int32) + 1
                df[bn] = binned

        combo_names = []
        for cols in combos:
            cname = "_".join(cols) + "_"
            combo_names.append(cname)
            s = df[cols[0]].astype(str)
            for c in cols[1:]:
                s = s + "_" + df[c].astype(str)
            if fit:
                codes, uniq = pd.factorize(s, sort=False)
                cat_map[cname] = {cat: i + 1 for i, cat in enumerate(uniq)}
                df[cname] = (codes + 1).astype(np.int32)
            else:
                cmap = cat_map[cname]
                df[cname] = s.map(cmap).fillna(0).astype(np.int32)

        return df, combo_names

    X_rm, combo_names = _encode_df(df_tr, fit=True)
    X_te_rm, _ = _encode_df(df_te, fit=False)
    new_cats = [c for c in X_rm.columns if c.endswith("_")]
    new_nums = [c for c in X_rm.columns if c.startswith("_")]
    all_cats = base_cats + new_cats
    all_nums = base_nums + new_nums
    return X_rm, X_te_rm, all_cats, all_nums, combo_names


class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, tfms):
        self._tfms = [t for t in tfms if t in ("median_center", "robust_scale", "smooth_clip", "l2_normalize")]

    def fit(self, X: np.ndarray, y=None):
        X = np.nan_to_num(X.astype(np.float32), nan=0.0)
        if "median_center" in self._tfms or "robust_scale" in self._tfms:
            self._median = np.median(X, axis=0)
            q_diff = np.quantile(X, 0.75, axis=0) - np.quantile(X, 0.25, axis=0)
            zero_idx = q_diff == 0.0
            q_diff[zero_idx] = 0.5 * (X.max(axis=0)[zero_idx] - X.min(axis=0)[zero_idx])
            self._iqr_factors = 1.0 / (q_diff + 1e-30)
            self._iqr_factors[q_diff == 0.0] = 0.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(X.astype(np.float32), nan=0.0).copy()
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
        return X


class CategoricalFeatureLayer(nn.Module):
    def __init__(self, n_ens: int, cat_dims: list[int], embed_dim: int = 6, onehot_thresh: int = 22):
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
        feats = []
        if self.onehot_features:
            oh_x = x[:, :, self.onehot_features]
            oh_dims = [self.cat_dims[i] for i in self.onehot_features]
            enc = torch.zeros(bs, n_ens, sum(oh_dims), device=x.device)
            start = 0
            for idx, dim in enumerate(oh_dims):
                pos = oh_x[:, :, idx : idx + 1].long()
                enc.scatter_(2, pos + start, 1.0)
                start += dim
            feats.append(enc)
        for emb_list, f_idx in zip(self.embed_layers, self._embed_feature_indices):
            feats.append(torch.cat([emb_list[m](x[:, m, f_idx : f_idx + 1].long()) for m in range(n_ens)], dim=1))
        return torch.cat(feats, dim=2)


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


class RealResidualBlock(nn.Module):
    def __init__(self, n_ens: int, dim: int, dropout: float, activation=nn.SiLU):
        super().__init__()
        self.linear = NTPLinear(n_ens, dim, dim)
        self.act = activation()
        self.drop = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.ones(n_ens, dim) * 0.1)

    def forward(self, x):
        return x + self.drop(self.act(self.linear(x))) * self.res_scale.unsqueeze(0)


class PBLDEmbedding(nn.Module):
    def __init__(self, n_ens: int, n_features: int, hidden_dim: int = 20, out_dim: int = 5, freq_scale: float = 5.0, activation=nn.PReLU):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(n_ens, n_features, hidden_dim))
        nn.init.normal_(self.w1, mean=0.0, std=freq_scale / math.sqrt(hidden_dim))
        self.b1 = nn.Parameter(torch.empty(n_ens, n_features, hidden_dim))
        nn.init.uniform_(self.b1, -math.pi, math.pi)
        self.w2 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim, out_dim - 1) / math.sqrt(hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(n_ens, n_features, out_dim - 1))
        self.act = activation()

    def forward(self, x):
        periodic = torch.cos(2.0 * math.pi * (x.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0)))
        trans = self.act(torch.einsum("bkfh,kfhd->bkfd", periodic, self.w2) + self.b2.unsqueeze(0))
        return torch.cat([x.unsqueeze(-1), trans], dim=-1).flatten(start_dim=2)


class RealMLPNet(nn.Module):
    def __init__(self, cat_dims: list[int], n_num: int, cfg: dict):
        super().__init__()
        n_ens = cfg["n_ens"]
        self.n_ens = n_ens
        self.cate = CategoricalFeatureLayer(n_ens, cat_dims, cfg["embed_dim"], cfg["onehot_thresh"])
        self.num_embed = PBLDEmbedding(n_ens, n_num, cfg["pbld_hidden_dim"], cfg["pbld_out_dim"], cfg["pbld_freq_scale"], cfg["pbld_activation"])
        total_dim = n_num * cfg["pbld_out_dim"] + sum(c if c <= cfg["onehot_thresh"] else cfg["embed_dim"] for c in cat_dims)
        hdims = cfg["hidden_dims"]
        act = cfg["activation"]
        self._dropout_modules = []
        layers = [ScalingLayer(n_ens, total_dim)]
        self.first_linear = NTPLinear(n_ens, total_dim, hdims[0])
        layers.extend([self.first_linear, act()])
        for hdim in hdims[1:]:
            blk = RealResidualBlock(n_ens, hdim, cfg["dropout"], act)
            self._dropout_modules.append(blk.drop)
            layers.append(blk)
        self.hidden = nn.Sequential(*layers)
        self.output_layer = NTPLinear(n_ens, hdims[-1], 1)
        with torch.no_grad():
            self.output_layer.weight.mul_(0.1)
            self.output_layer.bias.zero_()

    def forward(self, x_num, x_cat):
        xn = self.num_embed(x_num.unsqueeze(1).expand(-1, self.n_ens, -1))
        xc = self.cate(x_cat.unsqueeze(1).expand(-1, self.n_ens, -1))
        return self.output_layer(self.hidden(torch.cat([xn, xc], dim=2)))


def _apply_sched(init_val: float, progress: float, sched: str, flat_ratio: float = 0.3) -> float:
    if sched == "constant":
        return init_val
    if sched == "cos":
        return init_val * (math.cos(math.pi * progress) + 1.0) * 0.5
    if sched == "flat_anneal":
        if progress < flat_ratio:
            return init_val
        return init_val * (1.0 - (progress - flat_ratio) / (1.0 - flat_ratio))
    if sched == "expm4t":
        return init_val * math.exp(-4.0 * progress)
    raise ValueError(sched)


def _realmlp_param_groups(model: RealMLPNet, p: dict):
    first_id = id(model.first_linear.weight)
    scale_p, pbld_p, first_w, other_w, bias_p = [], [], [], [], []
    for name, param in model.named_parameters():
        if "num_embed" in name:
            pbld_p.append(param)
        elif "scale" in name:
            scale_p.append(param)
        elif id(param) == first_id:
            first_w.append(param)
        elif "bias" in name:
            bias_p.append(param)
        else:
            other_w.append(param)
    lr, wd = p["lr"], p["weight_decay"]
    return [
        {"params": scale_p, "lr": lr * 10.0, "weight_decay": wd * 0.1},
        {"params": pbld_p, "lr": lr * 0.093, "weight_decay": wd},
        {"params": first_w, "lr": lr * 1.2, "weight_decay": wd * 0.1},
        {"params": other_w, "lr": lr, "weight_decay": wd},
        {"params": bias_p, "lr": lr * 0.1, "weight_decay": wd * 0.5},
    ]


def train_realmlp_fold(X_tr_df, y_tr, X_va_df, y_va, X_te_df, cat_names, num_names, seed: int, cfg: dict):
    seed_everything(seed)
    dev = torch.device(DEVICE)
    prep = NumericalPreprocessor(["median_center", "robust_scale", "smooth_clip"])
    x_tr_n = prep.fit_transform(X_tr_df[num_names].to_numpy(dtype=np.float32))
    x_va_n = prep.transform(X_va_df[num_names].to_numpy(dtype=np.float32))
    x_te_n = prep.transform(X_te_df[num_names].to_numpy(dtype=np.float32))

    x_tr_c = X_tr_df[cat_names].to_numpy(dtype=np.int64)
    x_va_c = X_va_df[cat_names].to_numpy(dtype=np.int64)
    x_te_c = X_te_df[cat_names].to_numpy(dtype=np.int64)
    cat_dims = (np.maximum(1, np.concatenate([x_tr_c, x_va_c, x_te_c], axis=0).max(axis=0)) + 1).tolist()
    cat_max = np.array(cat_dims) - 1
    x_tr_c = np.clip(x_tr_c, 0, cat_max)
    x_va_c = np.clip(x_va_c, 0, cat_max)
    x_te_c = np.clip(x_te_c, 0, cat_max)

    model = RealMLPNet(cat_dims, len(num_names), cfg).to(dev)
    pgs = _realmlp_param_groups(model, cfg)
    for g in pgs:
        g["lr_base"] = g["lr"]
    opt = torch.optim.AdamW(pgs, betas=(0.9, 0.997))

    Xtn = torch.as_tensor(x_tr_n, dtype=torch.float32, device=dev)
    Xtc = torch.as_tensor(x_tr_c, dtype=torch.long, device=dev)
    ytt = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    Xvn = torch.as_tensor(x_va_n, dtype=torch.float32, device=dev)
    Xvc = torch.as_tensor(x_va_c, dtype=torch.long, device=dev)
    Xsn = torch.as_tensor(x_te_n, dtype=torch.float32, device=dev)
    Xsc = torch.as_tensor(x_te_c, dtype=torch.long, device=dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n_ens, bs, eval_bs, epochs = cfg["n_ens"], cfg["train_bs"], cfg["eval_bs"], cfg["epochs"]
    total_steps = max(1, epochs * len(y_tr))
    order = np.arange(len(y_tr))

    for ep in range(epochs):
        model.train()
        np.random.shuffle(order)
        for st in range(0, len(y_tr), bs):
            prog = (ep * len(y_tr) + st) / total_steps
            ib = torch.as_tensor(order[st : st + bs], dtype=torch.long, device=dev)
            for g in opt.param_groups:
                g["lr"] = _apply_sched(g["lr_base"], prog, "flat_anneal", 0.3)
            ls_v = _apply_sched(cfg["ls_eps"], prog, "cos", 0.3)
            dr_v = _apply_sched(cfg["dropout"], prog, "expm4t", 0.3)
            for dm in model._dropout_modules:
                dm.p = dr_v

            opt.zero_grad()
            logits = model(Xtn[ib], Xtc[ib]).reshape(-1)
            tgt = ytt[ib].repeat_interleave(n_ens)
            tgt_s = tgt * (1.0 - ls_v) + 0.5 * ls_v
            l_bce = F.binary_cross_entropy_with_logits(logits, tgt_s)
            p_sig = torch.sigmoid(logits)
            p_t = p_sig * tgt_s + (1.0 - p_sig) * (1.0 - tgt_s)
            a_t = 0.25 * tgt_s + 0.75 * (1.0 - tgt_s)
            l_foc = (F.binary_cross_entropy_with_logits(logits, tgt_s, reduction="none") * ((1.0 - p_t) ** 2.0) * a_t).mean()
            loss = 0.5 * l_bce + 0.5 * l_foc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for key, val in model.state_dict().items():
                    if torch.is_floating_point(val):
                        ema_state[key].mul_(cfg["ema_decay"]).add_(val.detach(), alpha=1.0 - cfg["ema_decay"])
                    else:
                        ema_state[key].copy_(val)

    # Fixed-epoch architecture evaluates directly using the final EMA checkpoint (no val checkpoint cherry-picking)
    model.load_state_dict(ema_state, strict=True)
    model.eval()
    with torch.no_grad():
        va_pred = np.concatenate([
            torch.sigmoid(model(Xvn[s : s + eval_bs], Xvc[s : s + eval_bs])).mean(dim=1).squeeze(-1).cpu().numpy()
            for s in range(0, len(y_va), eval_bs)
        ])
        te_pred = np.concatenate([
            torch.sigmoid(model(Xsn[s : s + eval_bs], Xsc[s : s + eval_bs])).mean(dim=1).squeeze(-1).cpu().numpy()
            for s in range(0, len(x_te_n), eval_bs)
        ])
    del Xtn, Xtc, ytt, Xvn, Xvc, Xsn, Xsc, model, ema_state
    if GPU:
        torch.cuda.empty_cache()
    return va_pred.astype(np.float32), te_pred.astype(np.float32)


REALMLP_CFG = {
    "n_ens": 8,
    "embed_dim": 6,
    "onehot_thresh": 22,
    "hidden_dims": [256, 256, 256],
    "dropout": 0.06,
    "activation": nn.SiLU,
    "pbld_hidden_dim": 20,
    "pbld_out_dim": 5,
    "pbld_freq_scale": 5.0,
    "pbld_activation": nn.PReLU,
    "lr": 0.01,
    "weight_decay": 0.013,
    "ema_decay": 0.997875,
    "ls_eps": 0.04,
    "epochs": 2,
    "train_bs": 256,
    "eval_bs": 10240,
}

t0 = time.time()
X_rm, X_te_rm, RM_CATS_ALL, RM_NUMS, RM_COMBOS = build_realmlp_features(train, test)
print(f"RealMLP engineered: train={X_rm.shape}, test={X_te_rm.shape} | cats={len(RM_CATS_ALL)}, nums={len(RM_NUMS)}")

oof_realmlp_raw = np.zeros(N_TR, dtype=np.float32)
oof_realmlp = np.zeros(N_TR, dtype=np.float32)
pred_realmlp = np.zeros(N_TE, dtype=np.float32)
TE_SRC_COLS = RM_COMBOS + ["hours_since_last_txn"]
RM_SEEDS = 3

for k, (tr_i, va_i) in enumerate(FOLDS):
    fk_start = time.time()
    X_tr_f = X_rm.iloc[tr_i].copy()
    X_va_f = X_rm.iloc[va_i].copy()
    X_ts_f = X_te_rm.copy()

    te = TargetEncoder(target_type="binary", cv=5, smooth="auto", shuffle=True, random_state=SEED + k)
    tr_enc = te.fit_transform(X_tr_f[TE_SRC_COLS], y[tr_i])
    va_enc = te.transform(X_va_f[TE_SRC_COLS])
    ts_enc = te.transform(X_ts_f[TE_SRC_COLS])
    te_names = [f"_te_{c}" for c in TE_SRC_COLS]
    for j, tname in enumerate(te_names):
        X_tr_f[tname] = tr_enc[:, j].astype(np.float32)
        X_va_f[tname] = va_enc[:, j].astype(np.float32)
        X_ts_f[tname] = ts_enc[:, j].astype(np.float32)

    X_tr_f = X_tr_f.drop(RM_COMBOS, axis=1)
    X_va_f = X_va_f.drop(RM_COMBOS, axis=1)
    X_ts_f = X_ts_f.drop(RM_COMBOS, axis=1)
    fold_cats = [c for c in RM_CATS_ALL if c not in RM_COMBOS]
    fold_nums = RM_NUMS + te_names

    vo_bag = np.zeros(len(va_i), dtype=np.float32)
    tp_bag = np.zeros(N_TE, dtype=np.float32)
    for s in range(RM_SEEDS):
        vo, tp = train_realmlp_fold(X_tr_f, y[tr_i], X_va_f, y[va_i], X_ts_f, fold_cats, fold_nums, seed=SEED + k * 20 + s, cfg=REALMLP_CFG)
        vo_bag += vo / RM_SEEDS
        tp_bag += (rankdata(tp) / (len(tp) + 1.0)).astype(np.float32) / RM_SEEDS

    oof_realmlp_raw[va_i] = vo_bag
    oof_realmlp[va_i] = (rankdata(vo_bag) / (len(vo_bag) + 1.0)).astype(np.float32)
    pred_realmlp += tp_bag / N_FOLDS
    print(f"  g2_realmlp_fixed2e fold {k}: 3-seed AUC {roc_auc_score(y[va_i], vo_bag):.5f} ({time.time() - fk_start:.1f}s | total {(time.time()-T_START)/60:.1f}m)")
    del X_tr_f, X_va_f, X_ts_f
    gc.collect()

del X_rm, X_te_rm
gc.collect()
sec_realmlp = time.time() - t0
print(f"=> g2_realmlp_fixed2e raw pooled OOF AUC: {roc_auc_score(y, oof_realmlp_raw):.5f} | fold-rank aligned OOF AUC: {roc_auc_score(y, oof_realmlp):.5f} ({sec_realmlp:.1f}s)\n")
""")

md("## 3. Diverse TabM-Style Rank-1 BatchEnsemble + Quantile-PLE (`g2_tabm_rank1_res`)")
code(r"""
LOG_COLS = ["amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"]


def make_tabm_base(df_tr_in, df_te_in):
    full = pd.concat([df_tr_in[FEATS], df_te_in[FEATS]], axis=0, ignore_index=True)
    num_df = full[NUMS_RAW].astype(np.float32).copy()
    for c in LOG_COLS:
        if c in num_df.columns:
            num_df[c] = np.log1p(num_df[c].clip(lower=0.0)).astype(np.float32)
    num_df["amt_to_bal"] = np.log1p((full["amount_usd"] / (full["account_balance_usd"].clip(lower=0.0) + 1.0)).clip(lower=0.0)).astype(np.float32)
    num_df["travel_speed"] = np.log1p((full["distance_from_home_km"] / (full["hours_since_last_txn"].clip(lower=0.0) + 0.05)).clip(lower=0.0)).astype(np.float32)
    num_df["amt_x_risk"] = (num_df["amount_usd"] * full["merchant_risk_score"].astype(np.float32)).astype(np.float32)
    num_df["vel_x_risk"] = (full["velocity_score"].astype(np.float32) * full["merchant_risk_score"].astype(np.float32)).astype(np.float32)
    num_df["risk_flags"] = full[BOOLS_RAW].sum(axis=1).astype(np.float32)

    bool_np = full[BOOLS_RAW].astype(np.float32).to_numpy()
    cat_cols, cat_dims = [], []
    for c in CATS_RAW:
        codes, uniq = pd.factorize(full[c].astype(str), sort=True)
        cat_cols.append((codes + 1).astype(np.int64))
        cat_dims.append(len(uniq) + 1)
    cat_np = np.column_stack(cat_cols)

    if ORIG_TR.shape[1] > 0:
        orig_np = np.vstack([ORIG_TR.to_numpy(dtype=np.float32), ORIG_TE.to_numpy(dtype=np.float32)])
        x_num_all = np.column_stack([num_df.to_numpy(dtype=np.float32), bool_np, orig_np])
    else:
        x_num_all = np.column_stack([num_df.to_numpy(dtype=np.float32), bool_np])

    return x_num_all[:N_TR], x_num_all[N_TR:], cat_np[:N_TR], cat_np[N_TR:], cat_dims


def fit_quantile_edges(x_tr: np.ndarray, n_bins: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Fit monotonically clean quantile boundaries strictly on training fold
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(x_tr, qs, axis=0).T.astype(np.float32)  # (n_feat, n_bins + 1)
    raw_span = np.diff(edges, axis=1)
    widths = np.where(raw_span > 1e-7, raw_span, 1.0).astype(np.float32)
    mask = ((edges[:, -1:] - edges[:, :1]) > 1e-7).astype(np.float32)
    return edges[:, :-1].copy(), widths, mask


class BatchEnsembleLinear(nn.Module):
    def __init__(self, k_ens: int, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k_ens, in_dim) + torch.randn(k_ens, in_dim) * 0.1)
        self.s = nn.Parameter(torch.ones(k_ens, out_dim) + torch.randn(k_ens, out_dim) * 0.1)
        self.bias = nn.Parameter(torch.zeros(k_ens, out_dim))

    def forward(self, x):
        h = torch.einsum("bki,io->bko", x * self.r.unsqueeze(0), self.weight)
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMPLEModel(nn.Module):
    def __init__(self, edges_lo: np.ndarray, widths: np.ndarray, active_mask: np.ndarray, cat_dims: list[int], k_ens: int = 16, d_ple: int = 8, d_hid: int = 256):
        super().__init__()
        n_num, n_bins = edges_lo.shape
        self.k_ens = k_ens
        self.register_buffer("edges_lo", torch.from_numpy(edges_lo))      # (n_num, n_bins)
        self.register_buffer("widths", torch.from_numpy(widths))          # (n_num, n_bins)
        self.register_buffer("active_mask", torch.from_numpy(active_mask)) # (n_num, 1)
        self.ple_w = nn.Parameter(torch.randn(n_num, n_bins, d_ple) / math.sqrt(n_bins))
        self.ple_b = nn.Parameter(torch.zeros(n_num, d_ple))
        self.cat_embs = nn.ModuleList([nn.Embedding(cd, 8) for cd in cat_dims])
        in_dim = n_num * d_ple + n_num + len(cat_dims) * 8

        self.in_norm = nn.LayerNorm(in_dim)
        self.fc0 = BatchEnsembleLinear(k_ens, in_dim, d_hid)
        self.fc1 = BatchEnsembleLinear(k_ens, d_hid, d_hid)
        self.fc2 = BatchEnsembleLinear(k_ens, d_hid, d_hid)
        self.drop = nn.Dropout(0.15)
        self.head = nn.Parameter(torch.randn(k_ens, d_hid) * (1.0 / math.sqrt(d_hid)))
        self.head_b = nn.Parameter(torch.zeros(k_ens))

    def forward(self, x_raw, x_std, x_cat):
        # Compute Q-PLE on the fly per GPU minibatch (B, n_num, n_bins) -> ~1.8 MB instead of 2 GB
        x_ple = torch.clamp((x_raw.unsqueeze(-1) - self.edges_lo.unsqueeze(0)) / self.widths.unsqueeze(0), 0.0, 1.0) * self.active_mask.unsqueeze(0)
        ple_tok = F.silu(torch.einsum("bfn,fnd->bfd", x_ple, self.ple_w) + self.ple_b.unsqueeze(0)).flatten(start_dim=1)
        cats = torch.cat([emb(x_cat[:, j]) for j, emb in enumerate(self.cat_embs)], dim=1) if self.cat_embs else ple_tok[:, :0]
        feat = self.in_norm(torch.cat([ple_tok, x_std, cats], dim=1))
        h = feat.unsqueeze(1).expand(-1, self.k_ens, -1)
        h = self.drop(F.silu(self.fc0(h)))
        h = h + 0.5 * self.drop(F.silu(self.fc1(h)))
        h = h + 0.5 * self.drop(F.silu(self.fc2(h)))
        return torch.einsum("bkd,kd->bk", h, self.head) + self.head_b.unsqueeze(0)


def train_tabm_fold(x_num_tr_f, x_cat_tr_f, y_tr, x_num_va_f, x_cat_va_f, y_va, x_num_te_f, x_cat_te_f, cat_dims, seed: int, epochs: int = 8):
    seed_everything(seed)
    dev = torch.device(DEVICE)
    n_bins, k_ens, bs, eval_bs = 24, 16, 512, 8192

    sc = StandardScaler().fit(x_num_tr_f)
    xs_tr = np.clip(sc.transform(x_num_tr_f), -8.0, 8.0).astype(np.float32)
    xs_va = np.clip(sc.transform(x_num_va_f), -8.0, 8.0).astype(np.float32)
    xs_te = np.clip(sc.transform(x_num_te_f), -8.0, 8.0).astype(np.float32)

    edges_lo, widths, active_mask = fit_quantile_edges(x_num_tr_f, n_bins=n_bins)

    model = TabMPLEModel(edges_lo, widths, active_mask, cat_dims, k_ens=k_ens, d_ple=8, d_hid=256).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    steps_per_ep = max(1, math.ceil(len(y_tr) / bs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=5e-5)

    Xrt = torch.from_numpy(x_num_tr_f).to(dev)
    Xst = torch.from_numpy(xs_tr).to(dev)
    Xct = torch.from_numpy(x_cat_tr_f).to(dev)
    ytt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)

    Xrv = torch.from_numpy(x_num_va_f).to(dev)
    Xsv = torch.from_numpy(xs_va).to(dev)
    Xcv = torch.from_numpy(x_cat_va_f).to(dev)

    Xrs = torch.from_numpy(x_num_te_f).to(dev)
    Xss = torch.from_numpy(xs_te).to(dev)
    Xcs = torch.from_numpy(x_cat_te_f).to(dev)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_auc, best_val, best_state = -1.0, None, None
    order = np.arange(len(y_tr))

    for ep in range(epochs):
        model.train()
        np.random.shuffle(order)
        for st in range(0, len(y_tr), bs):
            ib = torch.as_tensor(order[st : st + bs], dtype=torch.long, device=dev)
            opt.zero_grad()
            logits = model(Xrt[ib], Xst[ib], Xct[ib])
            tgt = ytt[ib].unsqueeze(1).expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for key, val in model.state_dict().items():
                    if torch.is_floating_point(val):
                        ema_state[key].mul_(0.996).add_(val.detach(), alpha=0.004)
                    else:
                        ema_state[key].copy_(val)

        live_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        model.eval()
        with torch.no_grad():
            vp = np.concatenate([
                torch.sigmoid(model(Xrv[s : s + eval_bs], Xsv[s : s + eval_bs], Xcv[s : s + eval_bs])).mean(dim=1).cpu().numpy()
                for s in range(0, len(y_va), eval_bs)
            ])
        auc_ep = roc_auc_score(y_va, vp)
        if auc_ep > best_auc:
            best_auc, best_val = auc_ep, vp.copy()
            best_state = {k: v.detach().clone() for k, v in ema_state.items()}
        model.load_state_dict(live_state, strict=True)

    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        tp = np.concatenate([
            torch.sigmoid(model(Xrs[s : s + eval_bs], Xss[s : s + eval_bs], Xcs[s : s + eval_bs])).mean(dim=1).cpu().numpy()
            for s in range(0, len(xs_te), eval_bs)
        ])
    del Xrt, Xst, Xct, ytt, Xrv, Xsv, Xcv, Xrs, Xss, Xcs, model, ema_state, best_state
    if GPU:
        torch.cuda.empty_cache()
    return best_val.astype(np.float32), tp.astype(np.float32)


t1 = time.time()
XN_TR, XN_TE, XC_TR, XC_TE, TM_CAT_DIMS = make_tabm_base(train, test)
print(f"TabM base arrays: num={XN_TR.shape}, cat={XC_TR.shape}")

oof_tabm_raw = np.zeros(N_TR, dtype=np.float32)
oof_tabm = np.zeros(N_TR, dtype=np.float32)
pred_tabm = np.zeros(N_TE, dtype=np.float32)
TM_SEEDS = 2
TM_EPOCHS = 7

for k, (tr_i, va_i) in enumerate(FOLDS):
    fk_start = time.time()
    vo_bag = np.zeros(len(va_i), dtype=np.float32)
    tp_bag = np.zeros(N_TE, dtype=np.float32)
    for s in range(TM_SEEDS):
        vo, tp = train_tabm_fold(
            XN_TR[tr_i], XC_TR[tr_i], y[tr_i],
            XN_TR[va_i], XC_TR[va_i], y[va_i],
            XN_TE, XC_TE, TM_CAT_DIMS, seed=SEED + 300 + k * 20 + s, epochs=TM_EPOCHS,
        )
        vo_bag += vo / TM_SEEDS
        tp_bag += (rankdata(tp) / (len(tp) + 1.0)).astype(np.float32) / TM_SEEDS
    oof_tabm_raw[va_i] = vo_bag
    oof_tabm[va_i] = (rankdata(vo_bag) / (len(vo_bag) + 1.0)).astype(np.float32)
    pred_tabm += tp_bag / N_FOLDS
    print(f"  g2_tabm_rank1_res fold {k}: 2-seed AUC {roc_auc_score(y[va_i], vo_bag):.5f} ({time.time() - fk_start:.1f}s | total {(time.time()-T_START)/60:.1f}m)")
    gc.collect()

sec_tabm = time.time() - t1
print(f"=> g2_tabm_rank1_res raw pooled OOF AUC: {roc_auc_score(y, oof_tabm_raw):.5f} | fold-rank aligned OOF AUC: {roc_auc_score(y, oof_tabm):.5f} ({sec_tabm:.1f}s)\n")
""")

md("## 4. Summary, OOF Export & Outer-CV Stack")
code(r"""
oof_dict = {"g2_realmlp_fixed2e": oof_realmlp, "g2_tabm_rank1_res": oof_tabm}
pred_dict = {"g2_realmlp_fixed2e": pred_realmlp, "g2_tabm_rank1_res": pred_tabm}
secs_dict = {"g2_realmlp_fixed2e": sec_realmlp, "g2_tabm_rank1_res": sec_tabm}

names = list(oof_dict.keys())
manifest = {}
for name in names:
    auc = float(roc_auc_score(y, oof_dict[name]))
    manifest[name] = {"oof_auc": auc, "seconds": round(float(secs_dict[name]), 1)}
    np.save(OUT / f"oof_{name}.npy", oof_dict[name])
    np.save(OUT / f"test_{name}.npy", pred_dict[name])
    print(f"  {name:24s} OOF AUC = {auc:.6f} ({secs_dict[name]:.1f}s)")

(OUT / "oof_manifest.json").write_text(json.dumps(manifest, indent=2))
corr = float(np.corrcoef(rankdata(oof_realmlp), rankdata(oof_tabm))[0, 1])
print(f"Rank correlation (RealMLP vs TabM): {corr:.6f}")

rk = lambda v: rankdata(v) / len(v)
Z = np.column_stack([logit(np.clip(rk(oof_dict[k]), 1e-6, 1.0 - 1e-6)) for k in names])
ZT = np.column_stack([logit(np.clip(rk(pred_dict[k]), 1e-6, 1.0 - 1e-6)) for k in names])

scores = []
for sd in (7, 8, 9):
    o = np.zeros(N_TR, dtype=np.float64)
    for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
        o[va_i] = LogisticRegression(C=0.05, max_iter=1000).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i])
    scores.append(roc_auc_score(y, o))
print(f"Combined GPU Neural Outer-CV (7,8,9): {np.mean(scores):.6f} {np.round(scores, 6)}")

stk = LogisticRegression(C=0.05, max_iter=1000).fit(Z, y)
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
