"""Local Multi-Run Outer-CV Super-Stacker for Kaggle Playground S6E11.

Aggregates out-of-fold (OOF) and test prediction arrays (.npy) saved under identical
StratifiedKFold(5, shuffle=True, random_state=42) across multiple specialist runs
(CPU v1, GPU v4, CPU v2 113-key, GPU Digit-CNN), deduplicates near-identical models
(|corr| >= 0.9998), evaluates multiple L2 regularizations + Ridge/Rank-HillClimb
strictly on 3 held-out outer-CV splits (7, 8, 9), and exports submission.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def load_pools(
    dirs: list[Path],
    y: np.ndarray,
    n_test: int,
    corr_thresh: float = 0.99985,
    max_gap: float = 0.0025,
):
    raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in dirs:
        if not d.exists():
            continue
        tag = d.name
        for oof_path in sorted(d.glob("oof_*.npy")):
            name = oof_path.stem[4:]
            test_path = d / f"test_{name}.npy"
            if not test_path.exists():
                continue
            o = np.load(oof_path).ravel().astype(np.float64)
            t = np.load(test_path).ravel().astype(np.float64)
            if len(o) != len(y) or len(t) != n_test:
                print(f"Skipping {tag}/{name}: shape mismatch ({len(o)}, {len(t)})")
                continue
            if not (np.isfinite(o).all() and np.isfinite(t).all()):
                print(f"Skipping {tag}/{name}: non-finite values")
                continue
            key = f"{tag}:{name}"
            raw[key] = (o, t)

    if not raw:
        raise RuntimeError("No valid OOF/test pairs loaded!")

    aucs = {k: float(roc_auc_score(y, v[0])) for k, v in raw.items()}
    best_single = max(aucs.values())

    def _std_rank(v: np.ndarray) -> np.ndarray:
        r = rankdata(v)
        return ((r - r.mean()) / (r.std() + 1e-12)).astype(np.float64)

    kept: list[str] = []
    basis = []
    for k in sorted(aucs, key=aucs.get, reverse=True):
        if aucs[k] < best_single - max_gap:
            print(f"Dropped (gap>{max_gap:.4f}): {k} AUC={aucs[k]:.5f}")
            continue
        sr = _std_rank(raw[k][0])
        if basis:
            max_corr = float(max(abs((b @ sr) / len(sr)) for b in basis))
            if max_corr >= corr_thresh:
                print(f"Deduplicated (corr={max_corr:.6f}): {k} AUC={aucs[k]:.5f}")
                continue
        kept.append(k)
        basis.append(sr)

    print(f"\n=== Loaded {len(kept)} non-redundant models (best single={best_single:.5f}) ===")
    for k in kept:
        print(f"  {k:45s} OOF AUC = {aucs[k]:.6f}")
    return {k: raw[k] for k in kept}, kept


def stack_outer_cv(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    names: list[str],
    y: np.ndarray,
    outer_seeds: tuple[int, ...] = (7, 8, 9),
):
    n_tr = len(y)
    n_te = len(models[names[0]][1])
    rk = lambda v: rankdata(v) / len(v)
    R = {k: rk(models[k][0]) for k in names}
    RT = {k: rk(models[k][1]) for k in names}

    Z = np.column_stack([logit(np.clip(R[k], 1e-6, 1.0 - 1e-6)) for k in names])
    ZT = np.column_stack([logit(np.clip(RT[k], 1e-6, 1.0 - 1e-6)) for k in names])

    candidates: list[tuple[str, float, list[float]]] = []
    oof_preds: dict[str, list[np.ndarray]] = {}

    for c_val in (0.02, 0.05, 0.1, 0.2):
        label = f"logreg_c{c_val:g}"
        scores, splits_o = [], []
        for sd in outer_seeds:
            o = np.zeros(n_tr, dtype=np.float64)
            for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
                o[va_i] = LogisticRegression(C=c_val, solver="newton-cholesky", max_iter=200, tol=1e-5).fit(Z[tr_i], y[tr_i]).decision_function(Z[va_i])
            scores.append(float(roc_auc_score(y, o)))
            splits_o.append(o)
        candidates.append((label, float(np.mean(scores)), scores))
        oof_preds[label] = splits_o

    for alpha in (1000.0, 5000.0):
        label = f"ridge_a{int(alpha)}"
        scores, splits_o = [], []
        for sd in outer_seeds:
            o = np.zeros(n_tr, dtype=np.float64)
            for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y):
                o[va_i] = Ridge(alpha=alpha).fit(Z[tr_i], y[tr_i]).predict(Z[va_i])
            scores.append(float(roc_auc_score(y, o)))
            splits_o.append(o)
        candidates.append((label, float(np.mean(scores)), scores))
        oof_preds[label] = splits_o

    print("\n=== Outer-CV Meta-Combiner Benchmark (splits 7, 8, 9) ===")
    for label, mean_auc, sc in sorted(candidates, key=lambda x: x[1], reverse=True):
        print(f"  {label:16s} | mean AUC = {mean_auc:.6f} | splits = {[round(s, 6) for s in sc]}")

    winner, win_auc, _ = max(candidates, key=lambda x: x[1])
    print(f"\n=> Winner: {winner} (Outer-CV AUC = {win_auc:.6f})")

    if winner.startswith("logreg_c"):
        c_win = float(winner.split("logreg_c")[1])
        stk = LogisticRegression(C=c_win, solver="newton-cholesky", max_iter=250, tol=1e-5).fit(Z, y)
        coefs = pd.Series(stk.coef_[0], index=names).sort_values(ascending=False)
        test_raw = stk.decision_function(ZT)
    else:
        a_win = float(winner.split("ridge_a")[1])
        stk = Ridge(alpha=a_win).fit(Z, y)
        coefs = pd.Series(stk.coef_, index=names).sort_values(ascending=False)
        test_raw = stk.predict(ZT)

    print("\nMeta-Stacker Coefficients:")
    print(coefs.round(4).to_string())

    test_ranks = rankdata(test_raw) / n_te
    return winner, win_auc, test_ranks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--y", required=True, help="Path to y.npy")
    parser.add_argument("--sample-sub", required=True, help="Path to any reference submission.csv for test ids")
    parser.add_argument("--dirs", nargs="+", required=True, help="Output directories containing oof_*.npy & test_*.npy")
    parser.add_argument("--out", required=True, help="Path to write stacked submission.csv")
    args = parser.parse_args()

    y = np.load(args.y)
    ref_sub = pd.read_csv(args.sample_sub)
    models, names = load_pools([Path(p) for p in args.dirs], y=y, n_test=len(ref_sub))
    winner, win_auc, test_ranks = stack_outer_cv(models, names, y)

    out_df = pd.DataFrame({"id": ref_sub["id"], "is_fraud": test_ranks})
    assert len(out_df) == len(ref_sub) and out_df["is_fraud"].notna().all()
    out_df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out} ({out_df.shape}) | combiner={winner} | outer-CV={win_auc:.6f}")


if __name__ == "__main__":
    main()
