from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. CSV einlesen & Duplikate (durch Features/Methoden) entfernen
csv_path = Path("results") / "scores.csv"
df = pd.read_csv(csv_path)

models = ["mlp_underfit", "mlp_fit", "mlp_overfit"]
model_labels = ["Underfit", "Fit", "Overfit"]

df_models = (
    df[df["model"].isin(models)]
    .drop_duplicates(subset=["dataset", "model"])
    .copy()
)

datasets = df_models["dataset"].unique()
fig, axes = plt.subplots(
    1, len(datasets), figsize=(5.2 * len(datasets), 4.6), sharey=True
)
if len(datasets) == 1:
  axes = [axes]

x = np.arange(len(models))
width = 0.36

# Farben passend zum minimalistischen Beamer-Theme
color_train = "#94A3B8"  # Dezentes Schiefergrau für Train
color_test = "#2563EB"  # Kräftiges Blau für Test

all_r2 = np.concatenate(
    [df_models["train_r2"].values, df_models["test_r2"].values]
)
y_min = min(0.0, all_r2.min() - 0.16)
y_max = max(1.14, all_r2.max() + 0.14)

for ax, dataset in zip(axes, datasets):
  sub = df_models[df_models["dataset"] == dataset].set_index("model")
  train_vals = [sub.loc[m, "train_r2"] for m in models]
  test_vals = [sub.loc[m, "test_r2"] for m in models]

  # Train und Test direkt nebeneinander pro Modell
  bars_train = ax.bar(
      x - width / 2,
      train_vals,
      width,
      label="Train",
      color=color_train,
      zorder=2,
  )
  bars_test = ax.bar(
      x + width / 2,
      test_vals,
      width,
      label="Test",
      color=color_test,
      zorder=2,
  )

  # Werte über/unter den Balken
  for bars in (bars_train, bars_test):
    for bar in bars:
      val = bar.get_height()
      offset = 0.025 if val >= 0 else -0.035
      va = "bottom" if val >= 0 else "top"
      ax.text(
          bar.get_x() + bar.get_width() / 2,
          val + offset,
          f"{val:.2f}",
          ha="center",
          va=va,
          fontsize=9,
          fontweight="bold",
          color="#1E293B",
          zorder=4,
      )

  # Negativen Bereich (R² < 0) visuell abheben
  if y_min < 0:
    ax.axhspan(y_min, 0, color="#FEE2E2", alpha=0.35, zorder=0)

  ax.axhline(0, color="#334155", linewidth=1.0, zorder=3)
  ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
  ax.set_xticks(x)
  ax.set_xticklabels(model_labels, fontsize=11, fontweight="bold")
  ax.set_title(
      dataset.replace("_", " ").title(),
      fontsize=12,
      fontweight="bold",
      color="#1E293B",
      pad=10,
  )
  ax.set_ylim(y_min, y_max)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

axes[0].set_ylabel("$R^2$-Score", fontsize=11, fontweight="bold")

# Gemeinsame Legende oben
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=11,
    bbox_to_anchor=(0.5, 1.03),
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("results/r2_train_vs_test_clean.png", dpi=300, bbox_inches="tight")
plt.show()