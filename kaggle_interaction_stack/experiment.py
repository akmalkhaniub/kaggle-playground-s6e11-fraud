"""Outer-CV model selection over the S6E11 specialist outputs.

Version 1 added models by equal-weight AUC and lost the holdout
(0.950971 vs 0.951098 for logreg C=0.2 on all 22 models). This version
adds or removes a model only when 5-fold logistic AUC on seed 7 improves,
picks the candidate and its C on seed 8, and keeps it only when seeds 9 and 11
beat the published full-stack recipe.
"""

from __future__ import annotations

import functools
import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

print = functools.partial(print, flush=True)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEARCH_SEED = 7
CHOOSE_SEED = 8
HOLDOUT_SEEDS = (9, 11)
C_GRID = (0.02, 0.05, 0.1, 0.2, 0.5)
BASELINE_C = 0.2
CORR_DROP = 0.99985
MAX_GAP = 0.0025
MIN_GAIN = 1e-5
N_JOBS = 4


def _rank_logit(values: np.ndarray) -> np.ndarray:
    ranks = rankdata(values, method="average") / len(values)
    return logit(np.clip(ranks, 1e-6, 1.0 - 1e-6))


def _std_rank(values: np.ndarray) -> np.ndarray:
    ranks = rankdata(values, method="average")
    return ((ranks - ranks.mean()) / (ranks.std() + 1e-12)).astype(np.float64)


def _logit_model(c_value: float, max_iter: int, tol: float) -> LogisticRegression:
    return LogisticRegression(C=c_value, solver="newton-cholesky", max_iter=max_iter, tol=tol)


def _fold_scores(z: np.ndarray, y: np.ndarray, c_value: float, seed: int, max_iter: int, tol: float) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for train_idx, valid_idx in StratifiedKFold(5, shuffle=True, random_state=seed).split(z, y):
        model = _logit_model(c_value, max_iter, tol)
        model.fit(z[train_idx], y[train_idx])
        oof[valid_idx] = model.decision_function(z[valid_idx])
    return oof


def cv_auc(z: np.ndarray, y: np.ndarray, c_value: float, seed: int, max_iter: int = 80, tol: float = 1e-4) -> float:
    started = time.perf_counter()
    score = float(roc_auc_score(y, _fold_scores(z, y, c_value, seed, max_iter, tol)))
    print(
        f"    seed {seed} C={c_value:g} cols {z.shape[1]} auc {score:.6f} "
        f"elapsed {time.perf_counter() - started:.1f}s"
    )
    return score


def load_models(input_root: Path, y: np.ndarray, n_test: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for oof_path in sorted(input_root.rglob("oof_*.npy")):
        test_path = oof_path.with_name("test_" + oof_path.name[len("oof_") :])
        if not test_path.exists():
            continue
        oof = np.load(oof_path).ravel().astype(np.float64)
        test = np.load(test_path).ravel().astype(np.float64)
        if len(oof) != len(y) or len(test) != n_test:
            print(f"skip shape {oof_path.parent.name}/{oof_path.name}: {len(oof)}, {len(test)}")
            continue
        if not (np.isfinite(oof).all() and np.isfinite(test).all()):
            print(f"skip non-finite {oof_path}")
            continue
        raw[f"{oof_path.parent.name}:{oof_path.stem[4:]}"] = (oof, test)
    if not raw:
        raise RuntimeError(f"No oof_*.npy files under {input_root}")
    return raw


def dedup(raw: dict[str, tuple[np.ndarray, np.ndarray]], y: np.ndarray) -> list[str]:
    aucs = {key: float(roc_auc_score(y, pair[0])) for key, pair in raw.items()}
    best = max(aucs.values())
    kept: list[str] = []
    basis: list[np.ndarray] = []
    for key in sorted(aucs, key=aucs.get, reverse=True):
        if aucs[key] < best - MAX_GAP:
            print(f"gap drop {key} {aucs[key]:.5f}")
            continue
        centered = _std_rank(raw[key][0])
        if basis:
            corr = max(abs(float(b @ centered) / len(centered)) for b in basis)
            if corr >= CORR_DROP:
                print(f"corr drop {key} {corr:.6f} auc {aucs[key]:.5f}")
                continue
        kept.append(key)
        basis.append(centered)
        print(f"keep {key} auc {aucs[key]:.6f}")
    return kept


def _best_addition(
    z: np.ndarray, y: np.ndarray, chosen: list[int], current: float
) -> tuple[int | None, float]:
    left = [idx for idx in range(z.shape[1]) if idx not in set(chosen)]

    def score_add(idx: int) -> tuple[int, float]:
        cols = chosen + [idx]
        oof = _fold_scores(z[:, cols], y, BASELINE_C, SEARCH_SEED, 80, 1e-4)
        return idx, float(roc_auc_score(y, oof))

    scored = Parallel(n_jobs=N_JOBS, backend="threading")(delayed(score_add)(idx) for idx in left)
    winner, winner_auc = None, current
    for idx, score in scored:
        if score > winner_auc + MIN_GAIN:
            winner, winner_auc = idx, score
    return winner, winner_auc


def greedy_forward(z: np.ndarray, y: np.ndarray) -> list[int]:
    single = [float(roc_auc_score(y, z[:, idx])) for idx in range(z.shape[1])]
    chosen = [int(np.argmax(single))]
    current = cv_auc(z[:, chosen], y, BASELINE_C, SEARCH_SEED)
    print(f"forward start col {chosen[0]} auc {current:.6f}")
    while len(chosen) < z.shape[1]:
        print(f"forward step size {len(chosen)} remaining {z.shape[1] - len(chosen)}")
        winner, winner_auc = _best_addition(z, y, chosen, current)
        if winner is None:
            print(f"forward stop size {len(chosen)} auc {current:.6f}")
            break
        chosen.append(winner)
        current = winner_auc
        print(f"forward +col {winner} auc {current:.6f} size {len(chosen)}")
    return chosen


def greedy_backward(z: np.ndarray, y: np.ndarray) -> list[int]:
    chosen = list(range(z.shape[1]))
    current = cv_auc(z, y, BASELINE_C, SEARCH_SEED)
    print(f"backward start size {len(chosen)} auc {current:.6f}")
    while len(chosen) > 1:
        print(f"backward step size {len(chosen)}")

        def score_drop(idx: int) -> tuple[int, float]:
            cols = [col for col in chosen if col != idx]
            oof = _fold_scores(z[:, cols], y, BASELINE_C, SEARCH_SEED, 80, 1e-4)
            return idx, float(roc_auc_score(y, oof))

        scored = Parallel(n_jobs=N_JOBS, backend="threading")(delayed(score_drop)(idx) for idx in chosen)
        drop, drop_auc = None, current
        for idx, score in scored:
            if score > drop_auc + MIN_GAIN:
                drop, drop_auc = idx, score
        if drop is None:
            print(f"backward stop size {len(chosen)} auc {current:.6f}")
            break
        chosen.remove(drop)
        current = drop_auc
        print(f"backward -col {drop} auc {current:.6f} size {len(chosen)}")
    return chosen


def choose_c(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best_c, best_score = C_GRID[0], -1.0
    for c_value in C_GRID:
        score = cv_auc(z, y, c_value, CHOOSE_SEED, max_iter=200, tol=1e-5)
        if score > best_score:
            best_c, best_score = c_value, score
    print(f"  chose C={best_c:g} on seed {CHOOSE_SEED} auc {best_score:.6f}")
    return best_c, best_score


def holdout_mean(z: np.ndarray, y: np.ndarray, c_value: float) -> tuple[float, list[float]]:
    scores = [cv_auc(z, y, c_value, seed, max_iter=200, tol=1e-5) for seed in HOLDOUT_SEEDS]
    return float(np.mean(scores)), scores


def fit_test(z: np.ndarray, zt: np.ndarray, y: np.ndarray, c_value: float) -> np.ndarray:
    model = _logit_model(c_value, 250, 1e-5)
    model.fit(z, y)
    return rankdata(model.decision_function(zt), method="average") / len(zt)


def stack_report(raw: dict[str, tuple[np.ndarray, np.ndarray]], names: list[str], y: np.ndarray) -> dict:
    z = np.column_stack([_rank_logit(raw[name][0]) for name in names])
    zt = np.column_stack([_rank_logit(raw[name][1]) for name in names])
    forward_cols = greedy_forward(z, y)
    backward_cols = greedy_backward(z, y)
    options = {
        "forward": forward_cols,
        "backward": backward_cols,
        "full": list(range(z.shape[1])),
    }
    picked_name, picked_cols, picked_c, picked_select = "full", options["full"], BASELINE_C, -1.0
    select_scores: dict[str, float] = {}
    chosen_c: dict[str, float] = {}
    for name, cols in options.items():
        c_value, score = choose_c(z[:, cols], y)
        select_scores[name] = score
        chosen_c[name] = c_value
        if score > picked_select:
            picked_name, picked_cols, picked_c, picked_select = name, cols, c_value, score
    print(
        f"seed {CHOOSE_SEED} pick {picked_name} C={picked_c:g} "
        f"auc {picked_select:.6f} size {len(picked_cols)}"
    )

    print(f"\nHoldout seeds {HOLDOUT_SEEDS}")
    base_mean, base_scores = holdout_mean(z, y, BASELINE_C)
    same_as_baseline = picked_name == "full" and picked_c == BASELINE_C and len(picked_cols) == z.shape[1]
    if same_as_baseline:
        cand_mean, cand_scores = base_mean, base_scores
    else:
        cand_mean, cand_scores = holdout_mean(z[:, picked_cols], y, picked_c)
    use_candidate = cand_mean > base_mean
    print(f"  baseline C={BASELINE_C:g} mean {base_mean:.6f} {[round(s, 6) for s in base_scores]}")
    print(f"  {picked_name} C={picked_c:g} mean {cand_mean:.6f} {[round(s, 6) for s in cand_scores]}")
    print("DECISION", picked_name if use_candidate else "baseline")

    if use_candidate:
        scores = fit_test(z[:, picked_cols], zt[:, picked_cols], y, picked_c)
        used = picked_name
        used_c = picked_c
        used_cols = picked_cols
    else:
        scores = fit_test(z, zt, y, BASELINE_C)
        used = "baseline"
        used_c = BASELINE_C
        used_cols = list(range(z.shape[1]))
    return {
        "names": names,
        "forward_names": [names[idx] for idx in forward_cols],
        "backward_names": [names[idx] for idx in backward_cols],
        "seed8_auc": select_scores,
        "seed8_c": chosen_c,
        "baseline_holdout": base_scores,
        "baseline_holdout_mean": base_mean,
        "candidate": picked_name,
        "candidate_holdout": cand_scores,
        "candidate_holdout_mean": cand_mean,
        "used": used,
        "used_c": used_c,
        "used_names": [names[idx] for idx in used_cols],
        "test_scores": scores,
    }


def find_frame(root: Path, filename: str) -> pd.DataFrame:
    matches = sorted(root.rglob(filename), key=lambda path: path.stat().st_size, reverse=True)
    if not matches:
        raise RuntimeError(f"Missing {filename} under {root}")
    return pd.read_csv(matches[0])


def run_from_kaggle_input() -> None:
    root = Path("/kaggle/input")
    shown = 0
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".npy", ".csv", ".json"}:
            print(f"input {path} {path.stat().st_size}")
            shown += 1
            if shown >= 80:
                break
    train = find_frame(root, "train.csv")
    test = find_frame(root, "test.csv")
    y = train["is_fraud"].to_numpy()
    print(f"rows train {len(y)} test {len(test)} positives {int(y.sum())}")
    raw = load_models(root, y, len(test))
    names = dedup(raw, y)
    report = stack_report(raw, names, y)
    out = pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": report["test_scores"]})
    if len(out) != len(test) or out["is_fraud"].isna().any() or not np.isfinite(out["is_fraud"]).all():
        raise RuntimeError("Submission failed its own checks")
    destination = Path("/kaggle/working")
    out.to_csv(destination / "submission.csv", index=False)
    summary = {key: value for key, value in report.items() if key != "test_scores"}
    (destination / "stack_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def synthetic_self_check() -> None:
    rng = np.random.default_rng(0)
    n, width = 1200, 4
    labels = rng.integers(0, 2, n)
    signal = labels + rng.normal(0, 1.1, n)
    z = np.column_stack([signal + rng.normal(0, 0.3 + 0.15 * i, n) for i in range(width)])
    zt = rng.normal(size=(200, width))
    chosen = greedy_forward(z, labels)
    assert chosen
    c_value, _ = choose_c(z[:, chosen], labels)
    mean_score, scores = holdout_mean(z[:, chosen], labels, c_value)
    assert 0.5 < mean_score < 1.0
    pred = fit_test(z[:, chosen], zt[:, chosen], labels, c_value)
    assert len(pred) == 200 and np.isfinite(pred).all()
    print("synthetic self-check passed", chosen, [round(s, 4) for s in scores])



FROZEN_NAMES = ['s6e11-credit-card-fraud-stacking-ensemble:m5_lgb_l3_p5_3s', 's6e11-credit-card-fraud-stacking-ensemble:m4_xgb_d2_p3_5s', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m2_lgb_l3_glm_boost_2s', 's6e11-credit-card-fraud-stacking-ensemble:m3_lgb_l3_glm_boost_3s', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m3_lgb_l3_p5_2s', 's6e11-credit-card-fraud-stacking-ensemble:m2_xgb_d2_glm_boost_3s', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m6_xgb_d2_p3_cpu', 's6e11-gpu-fixed-epoch-realmlp-and-tabm-ensemble:g2_realmlp_fixed2e', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m5_lgb_l2_additive', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m7_sklearn_hgb_l4', 's6e11-credit-card-fraud-stacking-ensemble:m7_xgb_d1_p3_3s', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m1_joint_glm', 's6e11-credit-card-fraud-stacking-ensemble:m1_joint_glm', 's6e11-cpu-113-key-pair-glm-boost-specialist:c2_lgb_l4_glm_boost_113k', 's6e11-cpu-113-key-pair-glm-boost-specialist:c2_hgb_l6_113k', 's6e11-cpu-113-key-pair-glm-boost-specialist:c2_lgb_l5_s60_orig_pair', 's6e11-cpu-113-key-pair-glm-boost-specialist:c2_glm_113k_c02', 's6e11-cpu-joint-glm-shallow-gbdt-fast-ensemble:m4_lgb_l4_s100_orig', 's6e11-credit-card-fraud-stacking-ensemble:m8_cat_d3_p3', 's6e11-credit-card-fraud-stacking-ensemble:m6_lgb_l4_s100_orig', 's6e11-credit-card-fraud-stacking-ensemble:m9_cat_d4_p3_orig', 's6e11-gpu-digit-character-cnn-deepsets:g_cnn_deepsets']

def probability_logits(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
        raise ValueError('Expected finite base-model probabilities in [0,1]')
    return logit(np.clip(values,1e-6,1-1e-6))


def native_scores(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all(): raise ValueError('Nonfinite native scores')
    return values


def representations(raw,names):
    rank=np.column_stack([_rank_logit(raw[n][0]) for n in names])
    rank_test=np.column_stack([_rank_logit(raw[n][1]) for n in names])
    prob=np.column_stack([native_scores(raw[n][0]) for n in names])
    prob_test=np.column_stack([native_scores(raw[n][1]) for n in names])
    return {'baseline_rank':(rank,rank_test),'nonlinear':(rank,rank_test),'linear_nonlinear_blend':(rank,rank_test)}


def run_controlled():
    import hashlib
    root=Path('/kaggle/input')
    # Read competition frames explicitly; never select unrelated CSVs by file size.
    train_paths=list(root.glob('**/playground-series-s6e11/train.csv'))
    assert len(train_paths)==1,train_paths
    train=pd.read_csv(train_paths[0]); test=pd.read_csv(train_paths[0].with_name('test.csv'))
    y=train['is_fraud'].to_numpy()
    raw=load_models(root,y,len(test))
    assert all(n in raw for n in FROZEN_NAMES), sorted(set(FROZEN_NAMES)-set(raw))
    views=representations(raw,FROZEN_NAMES)
    from sklearn.ensemble import HistGradientBoostingClassifier
    def estimator(name):
        return HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=7,max_depth=3,learning_rate=0.04,l2_regularization=100,min_samples_leaf=200,early_stopping=False,random_state=42)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    def evaluate(name,seed):
        if name=='baseline_rank': return cv_auc(views[name][0],y,0.2,seed,200,1e-5)
        z=views[name][0]; o=np.zeros(len(y))
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=seed).split(z,y):
            m=estimator(name)
            m.fit(z[tr],y[tr]); score=m.decision_function(z[va])
            if name=='linear_nonlinear_blend':
                linear=_logit_model(0.2,200,1e-5).fit(z[tr],y[tr])
                score=0.9*linear.decision_function(z[va])+0.1*score
            o[va]=score
        score=float(roc_auc_score(y,o)); print(name,seed,score); return score
    # Fixed candidate set, unchanged regularization; no model-membership search.
    selection={}
    for name,(z,_) in views.items():
        selection[name]=evaluate(name,17)
    candidate=max(('nonlinear','linear_nonlinear_blend'),key=selection.get)
    confirm={}
    for name in ('baseline_rank',candidate):
        confirm[name]=[evaluate(name,seed) for seed in (19,23)]
    gains=np.array(confirm[candidate])-np.array(confirm['baseline_rank'])
    eligible=selection[candidate]>selection['baseline_rank'] and bool(np.all(gains>0)) and float(gains.mean())>=0.00002
    winner=candidate if eligible else 'baseline_rank'
    destination=Path('/kaggle/working')
    for name in ('baseline_rank',candidate):
        if name=='baseline_rank': prediction=fit_test(*views[name],y,0.2)
        else:
            model=estimator(name).fit(views[name][0],y)
            score=model.decision_function(views[name][1])
            if name=='linear_nonlinear_blend':
                linear=_logit_model(0.2,250,1e-5).fit(views[name][0],y)
                score=0.9*linear.decision_function(views[name][1])+0.1*score
            prediction=rankdata(score)/len(test)
        assert np.isfinite(prediction).all() and len(prediction)==len(test)
        pd.DataFrame({'id':test['id'],'is_fraud':prediction}).to_csv(destination/f'{name}.csv',index=False)
    import shutil
    shutil.copyfile(destination/f'{winner}.csv',destination/'submission.csv')
    report={'selection_seed':17,'confirmation_seeds':[19,23],'fixed_c':0.2,'selection_auc':selection,'confirmation_auc':confirm,'gains':gains.tolist(),'eligible_for_submission':eligible,'candidate':candidate,'winner':winner,'names':FROZEN_NAMES,'input_prediction_hashes':{n:hashlib.sha256(raw[n][0].tobytes()+raw[n][1].tobytes()).hexdigest() for n in FROZEN_NAMES},'limitations':['Existing OOF base predictions; not fully nested base retraining','Repeated split seeds reuse observations, not independent datasets','Historical model selection used these labels','Leaderboard performance is unknown until scored']}
    (destination/'experiment_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


def check_representation():
    margins=np.array([-4.,-1.,2.,7.])
    assert np.array_equal(native_scores(margins),margins)
    try: native_scores(np.array([float('inf')]))
    except ValueError: pass
    else: raise AssertionError('Nonfinite native score accepted')
    a=np.array([0.01,0.2,0.8,0.99])
    assert np.allclose(probability_logits(a),logit(a))
    assert np.isfinite(probability_logits(np.array([0.,1.]))).all()
    for bad in [np.array([-0.1]),np.array([float('nan')]),np.array([1.1])]:
        try: probability_logits(bad)
        except ValueError: pass
        else: raise AssertionError('Invalid probabilities accepted')
    raw={'a':(a,a[::-1])}
    views=representations(raw,['a'])
    assert views['linear_nonlinear_blend'][0].shape==(4,1)
    print('Representation integrity checks passed')

if __name__=='__main__':
    check_representation()
    if Path('/kaggle/input').exists(): run_controlled()
