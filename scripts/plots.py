"""Make all figures from results/results.json -> figures/*.png"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment import true_pdp_friedman

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
data = json.loads((ROOT / "results" / "results.json").read_text())
META, RECS = data["meta"], data["records"]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAM_COLOR = {"tree": BLUE, "gbm": ORANGE, "knn": AQUA}
FAM_MARK = {"tree": "o", "gbm": "s", "knn": "^"}
FAM_NAME = {"tree": "Decision tree (depth)", "gbm": "Gradient boosting (#trees)",
            "knn": "kNN (k, small = complex)"}
DS_NAME = {"friedman1": "Friedman #1 (synthetic)", "diabetes": "Diabetes",
           "breast_cancer": "Breast cancer"}
PDP_FEAT = {"friedman1": "x2", "diabetes": "bmi", "breast_cancer": "worst concave points"}
DATASETS = ["friedman1", "diabetes", "breast_cancer"]
FAMILIES = ["tree", "gbm", "knn"]
REGIME_BG = {"underfit": "#eef4fc", "good": "#e6f6ef", "overfit": "#fdeee6"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def recs(ds, fam):
    return sorted([r for r in RECS if r["dataset"] == ds and r["family"] == fam],
                  key=lambda r: r["rank"])


def shade_regimes(ax, rs):
    for r in rs:
        ax.axvspan(r["rank"] - 0.5, r["rank"] + 0.5, color=REGIME_BG[r["regime"]], lw=0,
                   zorder=0)


def level_ticks(ax, rs):
    ax.set_xticks([r["rank"] for r in rs])
    ax.set_xticklabels([r["level"].split("=")[1] for r in rs], rotation=0)
    ax.set_xlim(-0.5, len(rs) - 0.5)


# ------------------------------------------------------------ 1. fit curves
def fig_fit_curves():
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.2))
    for i, ds in enumerate(DATASETS):
        for j, fam in enumerate(FAMILIES):
            ax = axes[i, j]
            rs = recs(ds, fam)
            x = [r["rank"] for r in rs]
            shade_regimes(ax, rs)
            ax.plot(x, [r["train_score"] for r in rs], color=BLUE, marker="o", ms=5,
                    label="train")
            ax.errorbar(x, [r["cv_score"] for r in rs], yerr=[r["cv_se"] for r in rs],
                        color=ORANGE, marker="s", ms=5, capsize=2, label="5-fold CV (±SE)")
            ax.plot(x, [r["test_score"] for r in rs], color=AQUA, marker="^", ms=5,
                    label="held-out test")
            if ds == "friedman1":
                ax.axhline(META[ds]["bayes_r2_ceiling"], color=INK2, ls=":", lw=1.2,
                           label="best possible R² (noise ceiling)")
            level_ticks(ax, rs)
            if ds == "breast_cancer":
                ax.set_ylim(-3.5, 0.1)
            if i == 0:
                ax.set_title(FAM_NAME[fam], color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{DS_NAME[ds]}\n" +
                              ("R²" if META[ds]["task"] == "regression" else "− log-loss"))
    h, l = axes[0, 0].get_legend_handles_labels()
    patches = [plt.Rectangle((0, 0), 1, 1, color=c) for c in REGIME_BG.values()]
    fig.legend(h + patches, l + list(REGIME_BG), loc="lower center", ncol=7,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Fit diagnosis: complexity ladders from underfit to overfit "
                 "(shading = regime by 1-SE rule on CV)", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / "01_fit_curves.png")
    plt.close(fig)


# ------------------------------------------------- 2. PDP panels per dataset
def pick_levels(rs):
    good = next(r for r in rs if r["regime"] == "good")
    if good["rank"] == 0:  # simplest level is already "good" -> show the next level instead
        return [good, rs[1], rs[-1]]
    return [rs[0], good, rs[-1]]


def fig_pdp(ds):
    feat = PDP_FEAT[ds]
    grid = np.array(META[ds]["grids"][feat])
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharex=True, sharey=True)
    for i, fam in enumerate(FAMILIES):
        for j, r in enumerate(pick_levels(recs(ds, fam))):
            ax = axes[i, j]
            ax.set_facecolor(REGIME_BG[r["regime"]])
            for b, curve in enumerate(r["pdp_boot"][feat]):
                ax.plot(grid, curve, color=FAM_COLOR[fam], lw=0.8, alpha=0.45,
                        label="bootstrap refits" if b == 0 else None)
            ax.plot(grid, r["pdp_main"][feat], color=INK, lw=2, label="model on full train")
            if ds == "friedman1":
                t = true_pdp_friedman(feat, grid)
                t = t - t.mean() + np.mean(r["pdp_main"][feat])
                ax.plot(grid, t, color=INK2, ls="--", lw=1.5, label="true effect")
            ax.set_title(f"{r['level']}  ·  {r['regime']}  ·  test={r['test_score']:.2f}",
                         fontsize=8.5, color=INK)
            if j == 0:
                ax.set_ylabel(FAM_NAME[fam].split(" (")[0] + "\nPDP " +
                              ("ŷ" if META[ds]["task"] == "regression" else "P(benign)"))
            if i == 2:
                ax.set_xlabel(feat)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{DS_NAME[ds]}: partial dependence of '{feat}' — underfit / good / overfit",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / f"02_pdp_{ds}.png")
    plt.close(fig)


# ---------------------------------------------------------- 3. ICE (continuity)
def fig_ice():
    ds, feat = "friedman1", "x2"
    grid = np.array(META[ds]["grids"][feat])
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for i, fam in enumerate(["tree", "knn"]):
        for j, r in enumerate(pick_levels(recs(ds, fam))):
            ax = axes[i, j]
            ax.set_facecolor(REGIME_BG[r["regime"]])
            ice = np.array(r["ice_main"][feat])[:25]
            ice = ice - ice.mean(axis=1, keepdims=True)  # centred ICE
            for k, c in enumerate(ice):
                ax.plot(grid, c, color=FAM_COLOR[fam], lw=0.8, alpha=0.6,
                        label="centred ICE (25 test points)" if k == 0 else None)
            t = true_pdp_friedman(feat, grid)
            ax.plot(grid, t - t.mean(), color=INK, ls="--", lw=1.8, label="true effect")
            ax.set_title(f"{r['level']}  ·  {r['regime']}  ·  ICE roughness "
                         f"{r['ice_roughness'][feat]:.2f}", fontsize=8.5, color=INK)
            if j == 0:
                ax.set_ylabel(FAM_NAME[fam].split(" (")[0])
            if i == 1:
                ax.set_xlabel(feat)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Local explanations (ICE) of x2 on Friedman #1: overfit models give "
                 "jagged, discontinuous individual effects", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(FIG / "03_ice_friedman.png")
    plt.close(fig)


# -------------------------------------------------- 4. metric curves overview
def mean_metric(r, key, exclude=()):
    v = [val for f, val in r[key].items() if f not in exclude]
    return float(np.mean(v))


METRICS = [
    ("PDP roughness\n(↑ = less continuous)", lambda r: mean_metric(r, "roughness")),
    ("ICE roughness\n(↑ = less continuous)", lambda r: mean_metric(r, "ice_roughness")),
    ("PDP instability\n(↑ = less consistent)",
     lambda r: mean_metric(r, "instability")),
    ("PFI rank agreement\n(↑ = more consistent)",
     lambda r: r["pfi_rank_agreement"]),
]


def fig_metrics():
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(11, 10))
    for i, (name, fn) in enumerate(METRICS):
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            for fam in FAMILIES:
                rs = recs(ds, fam)
                good = next(r["rank"] for r in rs if r["regime"] == "good")
                x = np.array([r["rank"] for r in rs]) - good  # 0 = good fit
                y = [fn(r) for r in rs]
                ax.plot(x, y, color=FAM_COLOR[fam], marker=FAM_MARK[fam], ms=5,
                        label=FAM_NAME[fam].split(" (")[0])
            ax.axvline(0, color=INK2, lw=1, ls=":")
            if i == 0:
                ax.set_title(DS_NAME[ds], color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(name, fontsize=8.5)
            if i == len(METRICS) - 1:
                ax.set_xlabel("complexity steps relative to good fit\n(<0 underfit, >0 overfit)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Explanation quality vs. model fit (PDP metrics in units of std(y))",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIG / "04_metrics_vs_fit.png")
    plt.close(fig)


# --------------------------------------- 5. Friedman ground-truth comparisons
def fig_friedman_truth():
    ds = "friedman1"
    feats = META[ds]["features"]
    noise_idx = [feats.index(f"x{i}") for i in range(5, 10)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for fam in FAMILIES:
        rs = recs(ds, fam)
        good = next(r["rank"] for r in rs if r["regime"] == "good")
        x = np.array([r["rank"] for r in rs]) - good
        kw = dict(color=FAM_COLOR[fam], marker=FAM_MARK[fam], ms=5,
                  label=FAM_NAME[fam].split(" (")[0])
        axes[0].plot(x, [mean_metric(r, "fidelity_err", ("x5",)) for r in rs], **kw)
        for part, ax, ls in [("train", axes[1], "-"), ("test", axes[2], "-")]:
            share = []
            for r in rs:
                v = np.clip(np.array(r[f"pfi_{part}"]), 0, None)
                share.append(100 * v[noise_idx].sum() / v.sum())
            ax.plot(x, share, ls=ls, **kw)
    axes[0].set_ylabel("RMSE(model PDP, true PDP) / std(y)")
    axes[0].set_title("PDP error vs. ground truth (x0, x2, x3)", color=INK, fontsize=10)
    axes[1].set_title("PFI share on 5 pure-noise features — TRAIN data", color=INK,
                      fontsize=10)
    axes[2].set_title("… same models, TEST data", color=INK, fontsize=10)
    for ax in axes[1:]:
        ax.set_ylabel("% of total importance")
        ax.set_ylim(-1, 32)
    for ax in axes:
        ax.axvline(0, color=INK2, lw=1, ls=":")
        ax.set_xlabel("complexity steps relative to good fit")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "05_friedman_ground_truth.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_fit_curves()
    for ds in DATASETS:
        fig_pdp(ds)
    fig_ice()
    fig_metrics()
    fig_friedman_truth()
    print("figures written to", FIG)
