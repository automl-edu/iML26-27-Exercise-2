"""Train concrete regressors, evaluate checkpoints, and save feature effects."""

from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import load_concrete, split_rows
from .effects import feature_effects, make_effect_grid
from .models import make_regressor


SEEDS = (13, 29, 53, 71, 97)
EPOCHS = 350
BATCH_SIZE = 128
EARLY = "large (early)"
COLORS = {"small": "#be532e", "medium": "#176858", "large": "#5b4bab", EARLY: "#986626"}


def fit_model(x, y, train, validation, size, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Fit the scaling on training rows and report errors in the original units.
    x_mean = x[train].mean(axis=0)
    x_std = x[train].std(axis=0)
    x_std[x_std == 0] = 1
    y_mean, y_std = y[train].mean(), y[train].std()
    x_scaled = torch.tensor((x - x_mean) / x_std, dtype=torch.float32)
    y_scaled = torch.tensor((y - y_mean) / y_std, dtype=torch.float32)
    model = make_regressor(x.shape[1], size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_function = nn.MSELoss()

    @torch.no_grad()
    def evaluate(rows):
        predictions = model(x_scaled[rows]).squeeze(1).numpy() * y_std + y_mean
        return np.sqrt(np.mean((predictions - y[rows]) ** 2))

    @torch.no_grad()
    def predict(values):
        scaled = torch.tensor((values - x_mean) / x_std, dtype=torch.float32)
        return model(scaled).squeeze(1).numpy() * y_std + y_mean

    history = []
    best_error = np.inf
    for epoch in range(1, EPOCHS + 1):
        shuffled = rng.permutation(train)
        for start in range(0, len(train), BATCH_SIZE):
            batch = shuffled[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_function(model(x_scaled[batch]).squeeze(1), y_scaled[batch])
            loss.backward()
            optimizer.step()
        train_error = evaluate(train)
        validation_error = evaluate(validation)
        history.append((epoch, train_error, validation_error))
        if validation_error < best_error:
            best_error = validation_error
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

    # The two large checkpoints share the same initialization and training run.
    if size == "large":
        checkpoints = [(size, EPOCHS, model.state_dict()), (EARLY, best_epoch, best_weights)]
    else:
        checkpoints = [(size, best_epoch, best_weights)]
    return model, predict, evaluate, checkpoints, np.array(history)


def plot_results(histories, grids, effects, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8), layout="constrained")
    fig.suptitle("Concrete", fontsize=18, fontweight="bold")
    for size, histories_for_size in histories.items():
        runs = np.stack(histories_for_size)
        epochs = runs[0, :, 0]
        for row, title in enumerate(("Training error", "Validation error")):
            ax = axes[row, 0]
            values = runs[:, :, row + 1]
            lower, upper = np.quantile(values, [0.25, 0.75], axis=0)
            ax.plot(epochs, np.median(values, axis=0), color=COLORS[size], label=size.title())
            ax.fill_between(epochs, lower, upper, color=COLORS[size], alpha=0.12)
            ax.set(title=title, xlabel="Epoch", ylabel="RMSE")

    for col, grid in enumerate(grids, start=1):
        for size, color in COLORS.items():
            pdp, ice, ale = zip(*effects[size, grid.label])
            if size == "medium":
                examples = np.linspace(0, ice[0].shape[1] - 1, 6, dtype=int)
                axes[0, col].plot(grid.pdp_points, ice[0][:, examples], color="#52616b", alpha=0.16, lw=0.8)
            for ax, points, values in [(axes[0, col], grid.pdp_points, pdp), (axes[1, col], grid.ale_edges, ale)]:
                values = np.stack(values)
                ax.plot(points, values.mean(axis=0), color=color, label=size.title(),
                        linestyle="--" if size == EARLY else "-", marker="." if len(points) < 20 else None)
                ax.fill_between(points, values.min(axis=0), values.max(axis=0), color=color, alpha=0.13)
        for ax, title in zip(axes[:, col], ("Partial dependence and example ICE", "Accumulated local effects")):
            ax.set(title=title, xlabel=grid.label, ylabel="Change · Compressive strength (MPa)")
            ax.plot(grid.observed, np.full(len(grid.observed), 0.025), "|",
                    color="#52616b", alpha=0.25, transform=ax.get_xaxis_transform())
            ax.axhline(0, color="#d4d9de", lw=0.7, zorder=0)

    axes[0, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "concrete.png", dpi=170)
    plt.close(fig)


def run_experiment(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_concrete()
    features = data.drop(columns="strength")
    x = features.to_numpy(dtype=float)
    y = data["strength"].to_numpy(dtype=float)
    _, groups = np.unique(x, axis=0, return_inverse=True)
    pool, test = split_rows(np.arange(len(y)), groups, 0.20, 2026)
    reference = x[test]
    grids = [
        make_effect_grid(reference, features.columns.get_loc("age"), "Curing age (days)"),
        make_effect_grid(reference, features.columns.get_loc("water"), "Water (kg/m³)"),
    ]
    histories = {size: [] for size in ("small", "medium", "large")}
    effects = {(size, grid.label): [] for size in COLORS for grid in grids}
    metrics, learning_rows, effect_rows = [], [], []

    for seed in SEEDS:
        train, validation = split_rows(pool, groups, 0.25, seed)
        for size in histories:
            model, predict, evaluate, checkpoints, history = fit_model(x, y, train, validation, size, seed)
            histories[size].append(history)
            for epoch, training, validation_error in history:
                learning_rows.append((seed, size, int(epoch), training, validation_error))
            for label, epoch, weights in checkpoints:
                model.load_state_dict(weights)
                train_error, val_error = history[epoch - 1, 1:]
                metrics.append({
                    "seed": seed, "capacity": label, "selected_epoch": epoch,
                    "n_train": len(train), "n_validation": len(validation), "n_test": len(test),
                    "train_rmse": train_error, "validation_rmse": val_error, "test_rmse": evaluate(test),
                })
                print(f"Concrete seed {seed} {label}: validation RMSE {val_error:.3f}", flush=True)
                for grid in grids:
                    pdp, ice, ale = feature_effects(predict, reference, grid)
                    effects[label, grid.label].append((pdp, ice, ale))
                    for method, points, values in [("PDP", grid.pdp_points, pdp), ("ALE", grid.ale_edges, ale)]:
                        effect_rows.extend((seed, label, grid.label, method, point, value)
                                           for point, value in zip(points, values))

    plot_results(histories, grids, effects, output_dir)
    metric_table = pd.DataFrame(metrics)
    metric_table.to_csv(output_dir / "run_metrics.csv", index=False)
    errors = ["train_rmse", "validation_rmse", "test_rmse"]
    summary = metric_table.groupby("capacity", sort=False)[errors].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.to_csv(output_dir / "summary.csv")
    pd.DataFrame(learning_rows, columns=[
        "seed", "capacity", "epoch", "train_rmse", "validation_rmse",
    ]).to_csv(output_dir / "learning_curves.csv", index=False)
    effects_table = pd.DataFrame(effect_rows, columns=[
        "seed", "capacity", "feature", "method", "feature_value", "prediction_change",
    ])
    effects_table.to_csv(output_dir / "feature_effects.csv", index=False)

    stability = []
    for (size, feature, method), group in effects_table.groupby(["capacity", "feature", "method"]):
        curves = group.pivot(index="seed", columns="feature_value", values="prediction_change")
        stability.append({
            "capacity": size, "feature": feature, "method": method,
            "n_reference": len(reference), "lowest_value": curves.columns[0],
            "highest_value": curves.columns[-1],
            "endpoint_change": (curves.iloc[:, -1] - curves.iloc[:, 0]).mean(),
            "rms_between_run_sd": np.sqrt(curves.var().mean()),
        })
    pd.DataFrame(stability).to_csv(output_dir / "effect_stability.csv", index=False)
