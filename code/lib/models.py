"""Model factory, search spaces and two-stage (random -> grid) hyperparameter tuning."""
import itertools
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import config as C

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

TREE_MODELS = {"RF", "XGBoost", "LightGBM", "CatBoost"}

# ---------------------------------------------------------------- search spaces
# ("int", lo, hi) | ("float", lo, hi) | ("log", lo, hi) | ("cat", [values])
SPACES = {
    "RF": {"n_estimators": ("int", 200, 800), "max_features": ("cat", ["sqrt", "log2", 0.2, 0.33, 0.5]),
           "min_samples_leaf": ("int", 1, 10), "max_depth": ("cat", [None, 10, 20, 30])},
    "SVM": {"C": ("log", 1e-2, 1e3), "gamma": ("log", 1e-4, 1e0)},
    "kNN": {"n_neighbors": ("int", 1, 50), "weights": ("cat", ["uniform", "distance"]), "p": ("cat", [1, 2])},
    "XGBoost": {"n_estimators": ("int", 200, 1000), "max_depth": ("int", 3, 10),
                "learning_rate": ("log", 0.01, 0.3), "subsample": ("float", 0.6, 1.0),
                "colsample_bytree": ("float", 0.5, 1.0), "min_child_weight": ("int", 1, 10),
                "reg_lambda": ("log", 1e-3, 10.0)},
    "LightGBM": {"n_estimators": ("int", 200, 1000), "num_leaves": ("int", 15, 255),
                 "learning_rate": ("log", 0.01, 0.3), "min_child_samples": ("int", 5, 50),
                 "subsample": ("float", 0.6, 1.0), "colsample_bytree": ("float", 0.5, 1.0),
                 "reg_lambda": ("log", 1e-3, 10.0)},
    "CatBoost": {"iterations": ("int", 200, 800), "depth": ("int", 4, 7),
                 "learning_rate": ("log", 0.01, 0.3), "l2_leaf_reg": ("log", 1.0, 10.0)},
    "MLP": {"hidden_layer_sizes": ("cat", [(64,), (128,), (128, 64), (256, 128)]),
            "alpha": ("log", 1e-5, 1e-1), "learning_rate_init": ("log", 1e-4, 1e-2)},
}
# Parameters refined by the stage-2 grid (3 values each around the random-search optimum)
REFINE = {
    "RF": ["min_samples_leaf", "n_estimators"], "SVM": ["C", "gamma"], "kNN": ["n_neighbors"],
    "XGBoost": ["learning_rate", "max_depth", "min_child_weight"],
    "LightGBM": ["learning_rate", "num_leaves", "min_child_samples"],
    "CatBoost": ["depth", "learning_rate", "l2_leaf_reg"], "MLP": ["alpha", "learning_rate_init"],
}


if C.FAST:                                   # smoke test only: small ensembles, one refined parameter
    for _a, _k in [("RF", "n_estimators"), ("XGBoost", "n_estimators"), ("LightGBM", "n_estimators"),
                   ("CatBoost", "iterations")]:
        SPACES[_a][_k] = ("int", 30, 60)
    SPACES["CatBoost"]["depth"] = ("int", 4, 5)
    REFINE = {k: v[:1] for k, v in REFINE.items()}


def parallel_plan(name, n_jobs=None):
    """(outer, inner): CatBoost multiclass is slow single-threaded, so it gets all threads per fit and
    candidates/folds run one after another; the other algorithms run in parallel with one thread each."""
    n_jobs = n_jobs or C.N_JOBS
    return (1, n_jobs) if name == "CatBoost" else (n_jobs, 1)


def _build(name, p, seed, n_jobs, proba=False):
    p = dict(p)
    if name == "RF":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **p)
    if name == "SVM":
        svc = SVC(kernel="rbf", random_state=seed, **p)
        if proba:                            # probabilities only for KernelSHAP (Platt scaling, 3-fold)
            svc = CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False)
        return Pipeline([("scale", StandardScaler()), ("clf", svc)])
    if name == "kNN":
        return Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(n_jobs=n_jobs, **p))])
    if name == "MLP":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", MLPClassifier(activation="relu", early_stopping=True, max_iter=500,
                                               random_state=seed, **p))])
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", random_state=seed, n_jobs=n_jobs, verbosity=0, **p)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(subsample_freq=1, random_state=seed, n_jobs=n_jobs, verbose=-1, **p)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, thread_count=n_jobs if n_jobs > 0 else -1,
                                  verbose=0, allow_writing_files=False, **p)
    raise ValueError(name)


class Model:
    """Classifier with label encoding, so every library sees labels 0..K-1 of the classes present."""

    def __init__(self, name, params, seed, n_jobs=1, proba=False):
        self.name, self.params, self.seed, self.n_jobs, self.proba = name, params, seed, n_jobs, proba

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.est_ = _build(self.name, self.params, self.seed, self.n_jobs, self.proba)
        self.est_.fit(np.asarray(X, dtype=float), self.le_.transform(y))
        return self

    def predict(self, X):
        p = np.asarray(self.est_.predict(np.asarray(X, dtype=float))).ravel().astype(int)
        return self.le_.inverse_transform(p)

    def predict_proba(self, X):
        return self.est_.predict_proba(np.asarray(X, dtype=float))


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


# ---------------------------------------------------------------- tuning
def _draw(spec, rng):
    kind = spec[0]
    if kind == "int":
        return int(rng.integers(spec[1], spec[2] + 1))
    if kind == "float":
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "log":
        return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    vals = spec[1]
    return vals[int(rng.integers(len(vals)))]


def random_candidates(name, n, seed):
    rng = np.random.default_rng(seed)
    space = SPACES[name]
    return [{k: _draw(v, rng) for k, v in space.items()} for _ in range(n)]


def grid_around(name, best):
    space, grids = SPACES[name], {}
    for k, spec in space.items():
        b = best[k]
        if k not in REFINE[name] or spec[0] == "cat":
            grids[k] = [b]
        elif spec[0] == "log":
            grids[k] = sorted({float(np.clip(v, spec[1], spec[2])) for v in (b / 2, b, b * 2)})
        elif spec[0] == "int":
            s = max(1, int(round(0.25 * b)))
            grids[k] = sorted({int(np.clip(v, spec[1], spec[2])) for v in (b - s, b, b + s)})
        else:
            s = 0.1 * (spec[2] - spec[1])
            grids[k] = sorted({float(np.clip(v, spec[1], spec[2])) for v in (b - s, b, b + s)})
    keys = list(grids)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grids[k] for k in keys))]


def _score(name, params, X, y, folds, seed, inner=1):
    scores = []
    for tr, te in folds:
        m = Model(name, params, seed, n_jobs=inner).fit(X[tr], y[tr])
        scores.append(macro_f1(y[te], m.predict(X[te])))
    return float(np.mean(scores))


def tune(name, X, y, groups, seed=None, n_iter=None, n_jobs=None):
    """Stage 1 random search, stage 2 grid search around the best point; spatial block CV on the tuning set."""
    seed = C.TUNE_SEED if seed is None else seed
    n_iter = n_iter or C.N_ITER_RANDOM
    outer, inner = parallel_plan(name, n_jobs)
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    cv = StratifiedGroupKFold(n_splits=C.TUNE_FOLDS, shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, groups))
    hist = []
    for stage, cands in [("random", random_candidates(name, n_iter, seed))]:
        res = Parallel(n_jobs=outer)(delayed(_score)(name, p, X, y, folds, seed, inner) for p in cands)
        hist += [{"stage": stage, "params": json.dumps(p, default=str), "macro_f1": s, "_p": p}
                 for p, s in zip(cands, res)]
    best = max(hist, key=lambda r: r["macro_f1"])["_p"]
    grid = [p for p in grid_around(name, best) if p != best]
    res = Parallel(n_jobs=outer)(delayed(_score)(name, p, X, y, folds, seed, inner) for p in grid)
    hist += [{"stage": "grid", "params": json.dumps(p, default=str), "macro_f1": s, "_p": p}
             for p, s in zip(grid, res)]
    best_row = max(hist, key=lambda r: r["macro_f1"])
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "_p"} for r in hist])
    return best_row["_p"], best_row["macro_f1"], table


def params_to_json(p):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}


def params_from_json(name, p):
    if name == "MLP" and "hidden_layer_sizes" in p:
        p = dict(p, hidden_layer_sizes=tuple(p["hidden_layer_sizes"]))
    return p
