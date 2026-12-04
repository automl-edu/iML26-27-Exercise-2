"""
IML WS 26/27 - Exercise 1: How does model fit impact feature-effect explanations?

Pipeline
--------
1. Datasets: Friedman #1 (synthetic, ground truth known), Diabetes (regression),
   Breast Cancer Wisconsin (classification). All ship with scikit-learn -> no download.
2. For three model families we build a "complexity ladder" from underfit to overfit:
     - Decision tree        : max_depth       1 ... unlimited
     - Gradient boosting    : n_estimators    1 ... 2000 (depth 4, lr 0.3 -> overfits fast)
     - k-nearest neighbours : k               n/2 ... 1   (small k = complex)
3. Fit diagnosis: train score, 5-fold CV score on the training set, held-out test score.
   The level with the best CV score is "good fit"; less complex levels are "underfit",
   more complex levels with a growing train-test gap are "overfit".
4. Explanations: partial dependence (PDP) and permutation feature importance (PFI).
5. Explanation metrics (each level, B bootstrap refits of the model):
     - instability   : pointwise std of the PDP across bootstrap refits   (consistency)
     - PFI rank agreement : mean pairwise Spearman of PFI vectors across refits (consistency)
     - roughness     : sum |second differences| of the PDP curve           (continuity)
     - fidelity error: RMSE between the model's PDP and the TRUE PDP (Friedman only)
     - noise importance: share of PFI given to the 5 pure-noise features (Friedman only),
                         on train vs test data
   PDP-based metrics are divided by std(y) so they are comparable within a dataset.
"""
from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer, load_diabetes, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, log_loss, r2_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

SEED = 0
N_BOOT = 10        # bootstrap refits per complexity level
GRID_POINTS = 25   # PDP grid resolution
PFI_REPEATS = 5


# --------------------------------------------------------------------------- data
def load_datasets():
    """Return dict name -> (X DataFrame, y array, task, features_to_explain)."""
    out = {}

    X, y = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=SEED)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(10)])
    out["friedman1"] = (X, y, "regression", ["x0", "x2", "x3", "x5"])

    d = load_diabetes(as_frame=True)
    out["diabetes"] = (d.data, d.target.to_numpy(), "regression", ["bmi", "s5", "bp", "age"])

    b = load_breast_cancer(as_frame=True)
    out["breast_cancer"] = (
        b.data, b.target.to_numpy(), "classification",
        ["worst radius", "worst concave points", "mean texture", "worst smoothness"],
    )
    return out


def true_pdp_friedman(feature: str, grid: np.ndarray) -> np.ndarray:
    """Exact partial dependence of the Friedman #1 generating function
    y = 10 sin(pi x0 x1) + 20 (x2-0.5)^2 + 10 x3 + 5 x4, features iid U(0,1).
    Returned up to an additive constant (we always compare centred curves)."""
    g = np.asarray(grid, dtype=float)
    if feature == "x0":  # E_{x1~U(0,1)}[10 sin(pi x0 x1)] = 10 (1 - cos(pi x0)) / (pi x0)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = 10 * (1 - np.cos(np.pi * g)) / (np.pi * g)
        return np.where(g == 0, 0.0, v)
    if feature == "x1":
        return true_pdp_friedman("x0", g)
    if feature == "x2":
        return 20 * (g - 0.5) ** 2
    if feature == "x3":
        return 10 * g
    if feature == "x4":
        return 5 * g
    return np.zeros_like(g)  # x5..x9 are pure noise


# ----------------------------------------------------------------- model ladders
def model_ladder(family: str, task: str, n_train: int):
    """List of (complexity_label, complexity_rank, estimator_factory)."""
    reg = task == "regression"
    if family == "tree":
        Est = DecisionTreeRegressor if reg else DecisionTreeClassifier
        depths = [1, 2, 3, 4, 6, 8, 12, None]
        return [(f"depth={d}", i, (lambda d=d: Est(max_depth=d, random_state=SEED)))
                for i, d in enumerate(depths)]
    if family == "gbm":
        Est = GradientBoostingRegressor if reg else GradientBoostingClassifier
        ns = [1, 3, 10, 30, 100, 300, 1000, 2000]
        return [(f"n_est={n}", i,
                 (lambda n=n: Est(n_estimators=n, max_depth=4, learning_rate=0.3,
                                  random_state=SEED)))
                for i, n in enumerate(ns)]
    if family == "knn":
        Est = KNeighborsRegressor if reg else KNeighborsClassifier
        ks = sorted({max(1, int(n_train * f)) for f in [0.5, 0.25, 0.1, 0.05]} | {10, 5, 2, 1},
                    reverse=True)
        return [(f"k={k}", i, (lambda k=k: make_pipeline(StandardScaler(), Est(n_neighbors=k))))
                for i, k in enumerate(ks)]
    raise ValueError(family)


FAMILIES = ["tree", "gbm", "knn"]


# -------------------------------------------------------------- explanation code
def predict_fn(model, task):
    if task == "classification":
        return lambda X: model.predict_proba(X)[:, 1]
    return model.predict


def ice_curves(model, task, X: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:
    """ICE: for each row and each grid value g, set feature := g and predict.
    Returns (n_rows, G). The PDP is the column mean of this matrix."""
    f = predict_fn(model, task)
    n = len(X)
    Xrep = pd.concat([X] * len(grid), ignore_index=True)
    Xrep[feature] = np.repeat(grid, n)
    return f(Xrep).reshape(len(grid), n).T


def pdp_curve(model, task, X, feature, grid):
    return ice_curves(model, task, X, feature, grid).mean(axis=0)


def scoring_name(task):
    # R^2 for regression; NEGATIVE log-loss for classification (proper scoring rule,
    # higher is better, punishes over-confident 0/1 probabilities of overfit models)
    return "r2" if task == "regression" else "neg_log_loss"


def score(model, task, X, y):
    if task == "regression":
        return r2_score(y, model.predict(X))
    return -log_loss(y, np.clip(model.predict_proba(X)[:, 1], 1e-15, 1 - 1e-15))


def pfi(model, task, X, y, seed):
    scoring = scoring_name(task)
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=PFI_REPEATS,
                               random_state=seed, n_jobs=1)
    return r.importances_mean


def run_level(ds_name, X_tr, y_tr, X_te, y_te, task, feats, grids, family, label, rank, make):
    """Fit one complexity level: main model + bootstrap refits, compute all explanations."""
    rng = np.random.default_rng(SEED + rank)
    y_sd = float(np.std(y_tr))
    rec = {"dataset": ds_name, "family": family, "level": label, "rank": rank}

    # --- fit diagnosis (main model on full training set)
    m = make().fit(X_tr, y_tr)
    rec["train_score"] = score(m, task, X_tr, y_tr)
    rec["test_score"] = score(m, task, X_te, y_te)
    cv = cross_val_score(make(), X_tr, y_tr, cv=5, scoring=scoring_name(task))
    rec["cv_score"], rec["cv_se"] = float(cv.mean()), float(cv.std(ddof=1) / np.sqrt(len(cv)))
    if task == "classification":
        p = m.predict_proba(X_te)[:, 1]
        rec["test_acc"] = accuracy_score(y_te, p > 0.5)
        rec["test_auc"] = roc_auc_score(y_te, p)

    # --- PFI of main model on train and on test
    pfi_tr = pfi(m, task, X_tr, y_tr, SEED)
    pfi_te = pfi(m, task, X_te, y_te, SEED)
    rec["pfi_train"] = pfi_tr.tolist()
    rec["pfi_test"] = pfi_te.tolist()
    rec["pfi_train_test_spearman"] = float(spearmanr(pfi_tr, pfi_te).correlation)

    # --- bootstrap refits -> PDP curves and test PFI vectors
    pdps = {f: [] for f in feats}
    pfis = []
    for b in range(N_BOOT):
        idx = rng.integers(0, len(X_tr), len(X_tr))
        mb = make().fit(X_tr.iloc[idx], y_tr[idx])
        for f in feats:
            pdps[f].append(pdp_curve(mb, task, X_te, f, grids[f]))
        pfis.append(pfi(mb, task, X_te, y_te, SEED + b))
    main_ice = {f: ice_curves(m, task, X_te, f, grids[f]) for f in feats}
    main_pdp = {f: main_ice[f].mean(axis=0) for f in feats}
    rec["ice_main"] = {f: main_ice[f][:40].tolist() for f in feats}  # 40 rows for plots

    rec["pdp_main"] = {f: main_pdp[f].tolist() for f in feats}
    rec["pdp_boot"] = {f: np.array(pdps[f]).tolist() for f in feats}

    inst, rough, ice_rough, amp, fid = {}, {}, {}, {}, {}
    for f in feats:
        # local continuity: average roughness of individual ICE curves
        ice_rough[f] = float(np.abs(np.diff(main_ice[f], 2, axis=1)).sum(axis=1).mean() / y_sd)
        amp[f] = float(np.ptp(main_pdp[f]) / y_sd)  # size of the effect the PDP claims
        P = np.array(pdps[f])                         # (B, G)
        inst[f] = float(P.std(axis=0).mean() / y_sd)  # consistency across refits
        rough[f] = float(np.abs(np.diff(main_pdp[f], 2)).sum() / y_sd)  # continuity
        if ds_name == "friedman1":
            t = true_pdp_friedman(f, grids[f])
            err = (P - P.mean(axis=1, keepdims=True)) - (t - t.mean())
            fid[f] = float(np.sqrt((err ** 2).mean()) / y_sd)
    rec["instability"] = inst
    rec["roughness"] = rough
    rec["ice_roughness"] = ice_rough
    rec["pdp_amplitude"] = amp
    if fid:
        rec["fidelity_err"] = fid

    rho = [spearmanr(a, b).correlation for a, b in combinations(pfis, 2)]
    rec["pfi_rank_agreement"] = float(np.nanmean(rho))
    return rec


def main():
    t0 = time.time()
    datasets = load_datasets()
    meta = {}
    jobs = []
    for name, (X, y, task, feats) in datasets.items():
        strat = y if task == "classification" else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED,
                                                  stratify=strat)
        X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
        grids = {f: np.quantile(X_tr[f], np.linspace(0.05, 0.95, GRID_POINTS)) for f in feats}
        meta[name] = {"task": task, "features": list(X.columns), "explained": feats,
                      "n_train": len(X_tr), "n_test": len(X_te), "y_sd": float(np.std(y_tr)),
                      "grids": {f: g.tolist() for f, g in grids.items()}}
        if name == "friedman1":
            # noise sd = 1 -> best achievable R^2 = 1 - 1/Var(y). Train R^2 above this
            # ceiling means the model is fitting noise (= overfitting by definition).
            meta[name]["bayes_r2_ceiling"] = float(1 - 1.0 / np.var(y))
        for fam in FAMILIES:
            for label, rank, make in model_ladder(fam, task, len(X_tr)):
                jobs.append((name, X_tr, y_tr, X_te, y_te, task, feats, grids, fam, label,
                             rank, make))

    print(f"{len(jobs)} complexity levels to run")
    recs = Parallel(n_jobs=-1, verbose=5)(delayed(run_level)(*j) for j in jobs)

    # label fit regime per (dataset, family): best CV = good
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                       for r in recs])
    df["regime"] = ""
    for (ds, fam), g in df.groupby(["dataset", "family"]):
        # one-standard-error rule: least complex level whose CV score is within one
        # standard error of the best CV score
        best = g.loc[g["cv_score"].idxmax()]
        ok = g[g["cv_score"] >= best["cv_score"] - best["cv_se"]]
        best_rank = ok["rank"].min()
        for i, row in g.iterrows():
            df.loc[i, "regime"] = ("good" if row["rank"] == best_rank
                                   else "underfit" if row["rank"] < best_rank else "overfit")
    for r in recs:
        r["regime"] = df.loc[(df.dataset == r["dataset"]) & (df.family == r["family"])
                             & (df["rank"] == r["rank"]), "regime"].item()

    (RESULTS / "results.json").write_text(json.dumps({"meta": meta, "records": recs}))

    # flat summary table
    rows = []
    for r in recs:
        row = {k: r[k] for k in ["dataset", "family", "level", "rank", "regime",
                                 "train_score", "cv_score", "cv_se", "test_score",
                                 "pfi_rank_agreement", "pfi_train_test_spearman"]}
        row["gap"] = r["train_score"] - r["test_score"]
        row["instability_mean"] = float(np.mean(list(r["instability"].values())))
        row["roughness_mean"] = float(np.mean(list(r["roughness"].values())))
        row["ice_roughness_mean"] = float(np.mean(list(r["ice_roughness"].values())))
        for k in ["test_acc", "test_auc"]:
            if k in r:
                row[k] = r[k]
        if "fidelity_err" in r:
            signal = [f for f in r["fidelity_err"] if f != "x5"]
            row["fidelity_err_mean"] = float(np.mean([r["fidelity_err"][f] for f in signal]))
            row["noise_pdp_amplitude_x5"] = r["pdp_amplitude"]["x5"]
            feats_all = meta["friedman1"]["features"]
            noise_idx = [feats_all.index(f"x{i}") for i in range(5, 10)]
            for part in ["train", "test"]:
                v = np.clip(np.array(r[f"pfi_{part}"]), 0, None)
                row[f"noise_pfi_share_{part}"] = float(v[noise_idx].sum() / v.sum())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["dataset", "family", "rank"])
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print(summary.round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
