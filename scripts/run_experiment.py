import argparse, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iml_feature_effects.data import load_bike_sharing, load_diabetes_data, load_iris_data
from iml_feature_effects.effects import Amplitude, PartialDependence, Roughness
from iml_feature_effects.evaluate import evaluate
from iml_feature_effects.models import get_models


def plot_effects(dataset, curves, scores, path):
    """One panel per feature, one line per model (blue = simple ... red = complex)."""
    feats = list(curves.feature.unique()); models = list(curves.model.unique())
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(models)))
    fig, axes = plt.subplots(1, len(feats), figsize=(5 * len(feats), 4), squeeze=False)
    for ax, f in zip(axes[0], feats):
        for m, c in zip(models, colors):
            d = curves[(curves.model == m) & (curves.feature == f)]
            fit = scores.loc[scores.model == m, "fit"].iloc[0]
            ax.plot(d.grid, d.effect - d.effect.mean(), color=c, label=f"{m} ({fit})")
        if getattr(dataset, "true_effects", None) and f in dataset.true_effects:
            g = d.grid.to_numpy(); t = dataset.true_effects[f](g)
            ax.plot(g, t - t.mean(), "k--", lw=2, label="TRUE effect")
        ax.set_title(f); ax.set_xlabel("feature value"); ax.set_ylabel("effect on prediction (centred)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"{dataset.name}: partial dependence from underfit to overfit")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bike", action="store_true", help="also use OpenML bike sharing")
    args = ap.parse_args()
    datasets = [load_iris_data(), load_diabetes_data()] + ([load_bike_sharing()] if args.bike else [])
    models = get_models()
    effect = PartialDependence()
    properties = [Roughness(), Amplitude()]

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    all_s, all_c, all_p = [], [], []
    for ds in datasets:
        scores, curves, props = evaluate(ds, models, effect, properties)
        plot_effects(ds, curves, scores, out / f"effects_{ds.name}.png")
        all_s.append(scores); all_c.append(curves); all_p.append(props)
    pd.concat(all_s).to_csv(out / "scores.csv", index=False)
    pd.concat(all_c).to_csv(out / "curves.csv", index=False)
    pd.concat(all_p).to_csv(out / "properties.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.concat(all_s).round(3).to_string(index=False))
    print("\nPer-feature properties:")
    print(pd.concat(all_p).round(3).to_string(index=False))
