"""Reproduce the data checks and numerical summaries cited in the write-up."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

from iml_feature_effects import Dataset, load_diamonds, load_white_wine_quality
from iml_feature_effects.models import make_tree
from run_experiment import RESULTS, SEED, TEST_SIZE


def check_diamonds(dataset: Dataset) -> tuple[dict, pd.DataFrame]:
    dimensions = dataset.X[["x", "y", "z"]]
    flagged = dimensions.le(0).any(axis=1)
    X_dev, _, y_dev, _ = train_test_split(
        dataset.X, dataset.y, test_size=TEST_SIZE, random_state=SEED
    )
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_dev))
    rows = []
    for depth in (1, 2, 4, 6, 10, 16, None):
        for fold, (train, validation) in enumerate(folds, start=1):
            clean_train = train[~flagged.loc[X_dev.index[train]].to_numpy()]
            clean_validation = validation[~flagged.loc[X_dev.index[validation]].to_numpy()]
            scores = []
            # Score both models on the exact same positive-dimension validation rows.
            for fitting_rows in (train, clean_train):
                tree = make_tree(depth, encode_diamonds_categories=True, seed=SEED)
                tree.fit(X_dev.iloc[fitting_rows], y_dev.iloc[fitting_rows])
                predictions = tree.predict(X_dev.iloc[clean_validation])
                scores.append(r2_score(y_dev.iloc[clean_validation], predictions))
            rows.append((str(depth) if depth is not None else "unrestricted", fold, *scores, scores[1] - scores[0]))
    scores = pd.DataFrame(rows, columns=["max_depth", "fold", "all_train_r2", "clean_train_r2", "change"])
    clean = scores.pivot(index="fold", columns="max_depth", values="clean_train_r2")
    summary = {
        "zero_by_dimension": dimensions.eq(0).sum().to_dict(),
        "negative_by_dimension": dimensions.lt(0).sum().to_dict(),
        "flagged_rows": int(flagged.sum()),
        "flagged_development_rows": int(flagged.loc[X_dev.index].sum()),
        "exact_repeat_rows": int(dataset.X.assign(price=dataset.y).duplicated().sum()),
        "dimension_maxima": dimensions.max().to_dict(),
        "development_carat_correlations": X_dev[["carat", "x", "y", "z"]].corr()["carat"].to_dict(),
        "max_absolute_mean_validation_r2_change": scores.groupby("max_depth")["change"].mean().abs().max(),
        "clean_depth_16_minus_unrestricted_by_fold": (clean["16"] - clean["unrestricted"]).tolist(),
    }
    return summary, scores


def summarize_dataset(dataset: Dataset, feature: str, thresholds: list[float]) -> dict:
    _, reference = train_test_split(dataset.X, test_size=TEST_SIZE, random_state=SEED)
    return {
        "rows": len(dataset.X),
        "predictors": dataset.feature_names,
        "target": dataset.y.name,
        "missing_predictor_values": int(dataset.X.isna().sum().sum()),
        "missing_target_values": int(dataset.y.isna().sum()),
        "reference_rows": len(reference),
        "reference_rows_at_or_above": {str(value): int(reference[feature].ge(value).sum()) for value in thresholds},
    }


def summarize_curves(dataset: str, intervals: list[tuple[float, float]], depth: int) -> dict:
    fitted = pd.read_csv(RESULTS / "curves.csv").query("dataset == @dataset")
    refits = pd.read_csv(RESULTS / "refit_curves.csv").query("dataset == @dataset")
    full_curves = fitted.pivot(index="value", columns="model", values="effect")
    curves = refits.pivot(index="value", columns=["model", "refit"], values="effect")
    intermediate, unrestricted = f"good_fit ({depth})", "overfit (unrestricted)"
    changes = []
    for low, high in intervals:
        # The reported endpoints are rounded labels for the nearest saved grid values.
        start, end = curves.index.get_indexer([low, high], method="nearest")
        delta = curves.iloc[end] - curves.iloc[start]
        changes.append(
            {
                "grid_interval": [curves.index[start], curves.index[end]],
                "change_by_refit": {model: delta[model].sort_index().tolist() for model in curves.columns.levels[0]},
            }
        )
    return {
        "grid_points": len(curves),
        "full_fit_mean_absolute_curve_gap": (full_curves[intermediate] - full_curves[unrestricted]).abs().mean(),
        "paired_refit_mean_absolute_curve_gap": (curves[intermediate] - curves[unrestricted]).abs().mean().tolist(),
        "mean_pointwise_refit_sd": curves.T.groupby(level="model").std().mean(axis=1).to_dict(),
        "intervals": changes,
    }


def compare_kaggle(path: Path, dataset: Dataset) -> dict:
    source = pd.read_csv(path)
    local = dataset.X.assign(price=dataset.y)
    extra = source.columns.difference(local.columns).tolist()
    pd.testing.assert_frame_equal(
        local, source.loc[:, local.columns], check_dtype=False, check_exact=False, rtol=0, atol=1e-10
    )
    return {"matching_rows_in_order": len(local), "matching_columns": len(local.columns), "extra_columns": extra}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle-diamonds", type=Path, help="Optional path to the original Kaggle CSV.")
    args = parser.parse_args()

    diamonds, wine = load_diamonds(), load_white_wine_quality()
    sensitivity, sensitivity_scores = check_diamonds(diamonds)
    sweep = pd.read_csv(RESULTS / "depth_sweep_scores.csv")
    sweep["max_depth"] = sweep["max_depth"].astype("Int64").astype("string").fillna("unrestricted")
    depth_gaps = {}
    for name, depth in [("diamonds", "16"), ("white_wine_quality", "4")]:
        scores = sweep.query("dataset == @name").pivot(index="fold", columns="max_depth", values="validation_r2")
        depth_gaps[name] = (scores[depth] - scores["unrestricted"]).tolist()
    summary = {
        "diamonds_data": summarize_dataset(diamonds, "carat", [1, 1.5, 2, 3]),
        "white_wine_data": summarize_dataset(wine, "alcohol", [11, 12, 13]),
        "diamonds_sensitivity": sensitivity,
        "intermediate_minus_unrestricted_validation_r2_by_fold": depth_gaps,
        "diamonds_curves": summarize_curves(diamonds.name, [(0.9, 1.0)], 16),
        "white_wine_curves": summarize_curves(wine.name, [(9.0, 9.2), (11.59, 11.90)], 4),
    }
    if args.kaggle_diamonds:
        summary["kaggle_comparison"] = compare_kaggle(args.kaggle_diamonds, diamonds)

    sensitivity_scores.to_csv(RESULTS / "diamonds_sensitivity.csv", index=False)
    (RESULTS / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS / 'diamonds_sensitivity.csv'} and {RESULTS / 'audit_summary.json'}")


if __name__ == "__main__":
    main()
