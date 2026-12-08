"""SHAP values for all seven algorithms, feature/group importance and stability across runs."""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from lib.models import TREE_MODELS


def _to_3d(vals, n, p):
    """Normalise SHAP output to an array of shape (n_samples, n_features, n_classes)."""
    if isinstance(vals, list):
        return np.stack(vals, axis=-1)
    vals = np.asarray(vals)
    if vals.ndim == 2:
        return vals[:, :, None]
    if vals.shape[0] == n and vals.shape[1] == p:
        return vals
    if vals.shape[1] == n and vals.shape[2] == p:                 # (classes, n, p)
        return np.moveaxis(vals, 0, -1)
    raise ValueError(f"unexpected SHAP shape {vals.shape}")


def shap_values(model, X_explain, X_background, nsamples, seed):
    """model: lib.models.Model already fitted (SVM must be fitted with proba=True)."""
    import shap
    X_explain = np.asarray(X_explain, float)
    n, p = X_explain.shape
    if model.name in TREE_MODELS:
        if model.name == "CatBoost":
            from catboost import Pool
            vals = model.est_.get_feature_importance(type="ShapValues", data=Pool(X_explain))
            vals = np.asarray(vals)
            vals = vals[:, :, :-1] if vals.ndim == 3 else vals[:, :-1]      # drop expected-value column
            if vals.ndim == 3:                                             # (n, classes, p+1) -> (n, p, classes)
                vals = np.moveaxis(vals, 1, -1)
            return _to_3d(vals, n, p)
        expl = shap.TreeExplainer(model.est_)
        return _to_3d(expl.shap_values(X_explain, check_additivity=False), n, p)
    np.random.seed(seed)                     # KernelSHAP samples coalitions with numpy's global RNG
    bg = np.asarray(X_background, float)
    f = model.predict_proba
    expl = shap.KernelExplainer(f, bg)
    return _to_3d(expl.shap_values(X_explain, nsamples=nsamples, silent=True), n, p)


def feature_importance(arr, names):
    """Mean |SHAP| over samples and classes (overall) and per class."""
    overall = pd.Series(np.abs(arr).mean(axis=(0, 2)), index=names)
    per_class = pd.DataFrame(np.abs(arr).mean(axis=0), index=names)
    return overall, per_class


def group_importance(arr, names, groups):
    """Sum SHAP values of a group per sample and class, then mean absolute value (additivity of SHAP)."""
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    for g, members in groups.items():
        cols = [idx[m] for m in members if m in idx]
        if cols:
            out[g] = np.abs(arr[:, cols, :].sum(axis=1)).mean()
    return pd.Series(out)


def stability(rankings, k):
    """rankings: list of pd.Series (importance by feature). Mean pairwise top-k Jaccard and Kendall tau."""
    jac, tau = [], []
    for a, b in itertools.combinations(rankings, 2):
        ta, tb = set(a.nlargest(k).index), set(b.nlargest(k).index)
        jac.append(len(ta & tb) / len(ta | tb))
        common = a.index.intersection(b.index)
        tau.append(kendalltau(a[common].values, b[common].values).statistic)
    return {"jaccard_topk_mean": float(np.mean(jac)) if jac else np.nan,
            "jaccard_topk_min": float(np.min(jac)) if jac else np.nan,
            "kendall_tau_mean": float(np.mean(tau)) if tau else np.nan,
            "n_runs": len(rankings)}
