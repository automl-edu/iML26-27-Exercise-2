
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold


from .effects import make_grid, instability


def evaluate(dataset, models, effect, properties, n_splits=5, n_grid=30, seed=0):
    properties = list(properties)
    features = list(dataset.X.columns)
    y_scale = float(np.std(dataset.y))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    score_rows, curve_rows, prop_rows = [], [], []

    for model_name, base_model in models.items():
        train_r2s, test_r2s = [], []
        fold_curves = {f: [] for f in features}
        grids = {f: make_grid(dataset.X, f, n_grid=n_grid) for f in features}

        for train_idx, test_idx in kf.split(dataset.X):
            X_train = dataset.X.iloc[train_idx] if hasattr(dataset.X, "iloc") else dataset.X[train_idx]
            y_train = dataset.y.iloc[train_idx] if hasattr(dataset.y, "iloc") else dataset.y[train_idx]
            X_test = dataset.X.iloc[test_idx] if hasattr(dataset.X, "iloc") else dataset.X[test_idx]
            y_test = dataset.y.iloc[test_idx] if hasattr(dataset.y, "iloc") else dataset.y[test_idx]


            # Guard against k > n_train (e.g., knn_k100 on small datasets like Iris)
            model = clone(base_model)
            if hasattr(model, "steps"):
                est = model.steps[-1][1]
                if hasattr(est, "n_neighbors") and est.n_neighbors > len(X_train):
                    est.n_neighbors = len(X_train)

            fitted = model.fit(X_train, y_train)
            train_r2s.append(r2_score(y_train, fitted.predict(X_train)))
            test_r2s.append(r2_score(y_test, fitted.predict(X_test)))

            for f in features:
                fold_curves[f].append(effect.compute(fitted, X_test, f, grids[f]))

        score_rows.append({
            "dataset": dataset.name,
            "model": model_name,
            "train_r2": np.mean(train_r2s),
            "test_r2": np.mean(test_r2s),
            "fit": f"R²={np.mean(test_r2s):.2f}",
        })

        for f in features:
            mean_curve = np.mean(fold_curves[f], axis=0)
            for g_val, eff_val in zip(grids[f], mean_curve):
                curve_rows.append({
                    "dataset": dataset.name,
                    "model": model_name,
                    "feature": f,
                    "grid": g_val,
                    "effect": eff_val,
                })

            prop_entry = {
                "dataset": dataset.name,
                "model": model_name,
                "feature": f,
                "instability": instability(fold_curves[f], y_scale),
                **{p.name: p.compute(mean_curve, y_scale) for p in properties},
            }
            prop_rows.append(prop_entry)

    return pd.DataFrame(score_rows), pd.DataFrame(curve_rows), pd.DataFrame(prop_rows)
