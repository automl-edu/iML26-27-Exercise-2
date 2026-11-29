
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _knn(k):
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))


def get_models():
    """Ordered dict {name: unfitted model}, simplest first."""
    return {"knn_k100": _knn(100), "knn_k25": _knn(25), "knn_k5": _knn(5), "knn_k1": _knn(1)}
