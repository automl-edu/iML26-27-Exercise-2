from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. CSV aus dem Ordner "results" einlesen
results_dir = Path("results")
df = pd.read_csv(results_dir / "scores.csv")

models = ["mlp_underfit", "mlp_fit", "mlp_overfit"]
model_labels = ["Underfit", "Fit", "Overfit"]
methods = ["pdp", "ice", "ale"]
method_labels = ["PDP", "ICE", "ALE"]

# Gleiches Farbschema wie in run_experiment.py
method_colors = {
    "pdp": "#1f77b4",  # tab:blue
    "ice": "#7f8c8d",  # neutral gray
    "ale": "#ff7f0e",  # tab:orange
}

# (Spaltenname, Subplot-Titel, Referenzlinie, fester Mindest-Maximalwert)
metrics = [
    ("roughness", "Roughness", None, None),
    ("norm_total_variation", "Normalized Total Variation", 1.0, None),
    ("non_monotonicity", "Non-Monotonicity", None, 1.0),
    ("norm_ice_spread", "Normalized ICE Spread", None, 1.0),
]

x = np.arange(len(models))
bar_width = 0.26

# 2. Pro (dataset, feature) genau einen Plot erzeugen
for (dataset, feature), sub in df.groupby(["dataset", "feature"], sort=False):
  fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
  axes = axes.flatten()

  for ax, (col, title, ref_line, fixed_max) in zip(axes, metrics):
    max_val = sub[col].max()
    y_top = max(fixed_max * 1.16 if fixed_max else 0.15, max_val * 1.22)

    for idx, method in enumerate(methods):
      m_df = sub[sub["method"] == method].set_index("model")
      vals = [m_df.loc[m, col] if m in m_df.index else 0.0 for m in models]
      offset = (idx - 1) * bar_width

      bars = ax.bar(
          x + offset,
          vals,
          width=bar_width * 0.92,
          label=method_labels[idx],
          color=method_colors[method],
          zorder=2,
      )

      # Zahlenwerte über den Balken eintragen
      for bar, val in zip(bars, vals):
        # Bei ICE Spread sind PDP und ALE per Definition immer 0 -> nicht überladen
        if col == "norm_ice_spread" and method != "ice" and val == 0.0:
          continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + y_top * 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )

    # Referenzlinie bei 1.0 für strenge Monotonie (Normalized Total Variation)
    if ref_line is not None:
      ax.axhline(
          ref_line,
          color="#334155",
          linestyle="--",
          linewidth=1.0,
          alpha=0.75,
          zorder=1,
      )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, y_top)
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

  # Gemeinsame Legende und Gesamttitel oberhalb des 2x2-Rasters
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(
      handles,
      labels,
      loc="upper center",
      ncol=3,
      frameon=False,
      fontsize=11,
      bbox_to_anchor=(0.5, 0.96),
  )
  fig.suptitle(
      f"{dataset} – {feature}",
      fontsize=13,
      fontweight="bold",
      y=1.01,
  )

  plt.tight_layout(rect=[0, 0, 1, 0.92])
  out_path = results_dir / f"metrics_{dataset}_{feature}.png"
  fig.savefig(out_path, dpi=300, bbox_inches="tight")
  plt.close(fig)

print("Alle Feature-Metrik-Plots erfolgreich unter 'results/' gespeichert.")