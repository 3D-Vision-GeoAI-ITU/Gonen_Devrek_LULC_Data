"""
Design-based accuracy assessment for stratified random sampling (Stehman 2014; Olofsson et al. 2014).

Strata are the basin x stratum cells of the sampling design. Because the strata do not coincide with
the classes of the evaluated maps, all estimators are written in the general form of Stehman (2014):
population totals estimated stratum by stratum, ratio estimators for user's and producer's accuracy.
"""
import numpy as np
import pandas as pd
from scipy import stats


class Design:
    def __init__(self, strata_keys, Nh):
        keys = np.asarray(strata_keys)
        self.labels = sorted(set(keys))
        pos = {k: i for i, k in enumerate(self.labels)}
        self.idx = np.array([pos[k] for k in keys])
        self.H = len(self.labels)
        self.N = np.array([float(Nh[k]) for k in self.labels])
        self.n = np.bincount(self.idx, minlength=self.H).astype(float)
        self.f = self.n / self.N                                  # sampling fraction (finite population correction)
        self.w = (self.N / self.n)[self.idx]                      # expansion weight of each point
        self.Ntot = self.N.sum()

    # per-stratum moments
    def _mean(self, v):
        return np.bincount(self.idx, weights=v, minlength=self.H) / self.n

    def _cov(self, a, b):
        ma, mb = self._mean(a), self._mean(b)
        s = np.bincount(self.idx, weights=a * b, minlength=self.H)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = (s - self.n * ma * mb) / (self.n - 1)
        return np.where(self.n > 1, c, 0.0)

    def total(self, y):
        y = np.asarray(y, float)
        T = (self.N * self._mean(y)).sum()
        V = (self.N ** 2 * (1 - self.f) * self._cov(y, y) / self.n).sum()
        return T, V

    def proportion(self, y):
        T, V = self.total(y)
        return T / self.Ntot, V / self.Ntot ** 2

    def ratio(self, y, x):
        y, x = np.asarray(y, float), np.asarray(x, float)
        Ty, _ = self.total(y)
        Tx, _ = self.total(x)
        if Tx == 0:
            return np.nan, np.nan
        R = Ty / Tx
        s = self._cov(y, y) + R ** 2 * self._cov(x, x) - 2 * R * self._cov(x, y)
        V = (self.N ** 2 * (1 - self.f) * s / self.n).sum() / Tx ** 2
        return R, V


def _ci(est, var, alpha=0.05):
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(var) if np.isfinite(var) else np.nan
    return se, est - z * se, est + z * se


def accuracy_report(design, ref, pred, classes, alpha=0.05):
    """OA, UA, PA, F1 with analytic SE/CI (F1: point estimate; CI from bootstrap) and error matrices."""
    ref, pred = np.asarray(ref), np.asarray(pred)
    oa, v = design.proportion(ref == pred)
    se, lo, hi = _ci(oa, v, alpha)
    summary = {"OA": oa, "OA_se": se, "OA_lo": lo, "OA_hi": hi}
    rows = []
    present = [c for c in classes if (ref == c).any()]
    for c in classes:
        hit = (ref == c) & (pred == c)
        ua, vu = design.ratio(hit, pred == c)
        pa, vp = design.ratio(hit, ref == c)
        f1 = 2 * ua * pa / (ua + pa) if (np.isfinite(ua) and np.isfinite(pa) and ua + pa > 0) else 0.0
        su, ul, uh = _ci(ua, vu, alpha)
        sp, pl, ph = _ci(pa, vp, alpha)
        p_ref, _ = design.proportion(ref == c)
        p_map, _ = design.proportion(pred == c)
        rows.append({"class": c, "UA": ua, "UA_se": su, "UA_lo": ul, "UA_hi": uh,
                     "PA": pa, "PA_se": sp, "PA_lo": pl, "PA_hi": ph, "F1": f1,
                     "ref_share": p_ref, "map_share": p_map, "n_ref_points": int((ref == c).sum()),
                     "n_map_points": int((pred == c).sum())})
    cls = pd.DataFrame(rows)
    summary["macroF1"] = cls.loc[cls["class"].isin(present), "F1"].mean()
    summary["n_points"] = len(ref)
    summary["n_nodata"] = int((~np.isin(pred, classes)).sum())
    return summary, cls, error_matrices(design, ref, pred, classes)


def error_matrices(design, ref, pred, classes):
    """Long table: map class x reference class, point counts and estimated area proportions."""
    map_classes = list(classes) + ([0] if (~np.isin(pred, classes)).any() else [])
    p = np.where(np.isin(pred, classes), pred, 0)
    out = []
    for i in map_classes:
        for j in classes:
            m = (p == i) & (ref == j)
            prop, _ = design.proportion(m)
            out.append({"map_class": i, "ref_class": j, "count": int(m.sum()), "proportion": prop})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- bootstrap (stratified, paired)
def bootstrap_indices(design, B, seed):
    """Resample points with replacement within each stratum; same matrix reused for every map (paired)."""
    rng = np.random.default_rng(seed)
    groups = [np.where(design.idx == h)[0] for h in range(design.H)]
    return np.stack([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
                     for _ in range(B)])


def _metrics_from_sel(ref, pred, w, classes, sel):
    K = len(classes)
    ci = {c: i for i, c in enumerate(classes)}
    r = np.array([ci[v] for v in ref])
    p = np.array([ci.get(v, K) for v in pred])                  # K = no-data column
    present = np.array([(ref == c).any() for c in classes])
    oa = np.empty(len(sel)); mf1 = np.empty(len(sel)); f1 = np.empty((len(sel), K))
    uas = np.empty((len(sel), K)); pas = np.empty((len(sel), K))
    for b, s in enumerate(sel):
        conf = np.bincount(r[s] * (K + 1) + p[s], weights=w[s], minlength=K * (K + 1)).reshape(K, K + 1)
        diag = np.diag(conf[:, :K])
        tot = conf.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            ua = diag / conf[:, :K].sum(0)
            pa = diag / conf.sum(1)
            f = np.where(ua + pa > 0, 2 * ua * pa / (ua + pa), 0.0)
        f = np.nan_to_num(f)
        oa[b] = diag.sum() / tot
        f1[b] = f
        uas[b], pas[b] = ua, pa
        mf1[b] = f[present].mean()
    return oa, mf1, f1, uas, pas


def bootstrap_metrics(design, ref, pred, classes, sel, alpha=0.05):
    oa, mf1, f1, ua, pa = _metrics_from_sel(np.asarray(ref), np.asarray(pred), design.w, classes, sel)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    out = {"OA_boot_lo": np.percentile(oa, q[0]), "OA_boot_hi": np.percentile(oa, q[1]),
           "macroF1_lo": np.percentile(mf1, q[0]), "macroF1_hi": np.percentile(mf1, q[1])}
    pct = lambda a, k: np.nanpercentile(a, q[k], axis=0)
    with np.errstate(all="ignore"):
        f1ci = pd.DataFrame({"class": classes, "F1_lo": pct(f1, 0), "F1_hi": pct(f1, 1),
                             "UA_boot_lo": pct(ua, 0), "UA_boot_hi": pct(ua, 1),
                             "PA_boot_lo": pct(pa, 0), "PA_boot_hi": pct(pa, 1)})
    return out, f1ci, mf1


# ---------------------------------------------------------------- paired comparisons
def paired_oa_difference(design, ref, pred_a, pred_b, alpha=0.05):
    """Design-based difference in OA between two maps evaluated on the same points."""
    ref = np.asarray(ref)
    d = (np.asarray(pred_a) == ref).astype(float) - (np.asarray(pred_b) == ref).astype(float)
    D, V = design.proportion(d)
    se, lo, hi = _ci(D, V, alpha)
    z = D / se if se and se > 0 else np.nan
    p = 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan
    return {"dOA": D, "dOA_se": se, "dOA_lo": lo, "dOA_hi": hi, "p_OA": p,
            "n_discordant": int((d != 0).sum())}


def paired_macro_f1_difference(design, ref, pred_a, pred_b, classes, sel, alpha=0.05):
    a = _metrics_from_sel(np.asarray(ref), np.asarray(pred_a), design.w, classes, sel)[1]
    b = _metrics_from_sel(np.asarray(ref), np.asarray(pred_b), design.w, classes, sel)[1]
    d = a - b
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"dMacroF1_lo": np.percentile(d, q[0]), "dMacroF1_hi": np.percentile(d, q[1]),
            "p_macroF1_boot": min(1.0, p)}


def nadeau_bengio_ttest(a, b, n_train, n_test):
    """Corrected repeated k-fold t-test (Nadeau & Bengio 2003) for paired CV scores."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = (1 / J + n_test / n_train) * d.var(ddof=1)
    if var <= 0:
        return d.mean(), np.nan, np.nan
    t = d.mean() / np.sqrt(var)
    return d.mean(), t, 2 * stats.t.sf(abs(t), J - 1)


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    q = p[ok]
    order = np.argsort(q)
    adj = np.empty_like(q)
    running = 0.0
    m = len(q)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * q[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out
