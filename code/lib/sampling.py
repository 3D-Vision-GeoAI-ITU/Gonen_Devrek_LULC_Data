"""Reference sample allocation and second-interpreter subset."""
import numpy as np
import pandas as pd

import config as C


def allocate(counts):
    """
    counts: DataFrame with columns basin, stratum, n_pixels (layer == "stratum").
    Returns DataFrame basin, stratum, N_h, n_h. Equal allocation of C.REF_PER_STRATUM per stratum;
    strata with fewer than C.REF_MIN_PIXELS pixels get 0 and their points are spread over the other
    strata of the same basin (largest remainders), so every basin keeps 7 x REF_PER_STRATUM points.
    """
    rows = []
    for basin in C.BASIN_NAMES:
        sub = counts[counts.basin == basin].set_index("stratum")["n_pixels"].reindex(C.CLASS_IDS).fillna(0)
        n = pd.Series(C.REF_PER_STRATUM, index=sub.index, dtype=float)
        too_small = sub < max(C.REF_MIN_PIXELS, 1)
        n[too_small] = 0
        n = np.minimum(n, sub)                      # cannot sample more points than pixels
        missing = C.REF_PER_STRATUM * len(C.CLASS_IDS) - n.sum()
        if C.REDISTRIBUTE_WITHIN_BASIN and missing > 0:
            ok = sub.index[~too_small]
            share = np.full(len(ok), missing / len(ok))
            add = np.floor(share)
            rem = int(missing - add.sum())
            add[np.argsort(-(share - add))[:rem]] += 1
            n[ok] = np.minimum(n[ok] + add, sub[ok])
        for h in C.CLASS_IDS:
            rows.append({"basin": basin, "stratum": h, "N_h": int(sub[h]), "n_h": int(n[h])})
    return pd.DataFrame(rows)


def second_interpreter_subset(design):
    """Random subset (stratified by basin x stratum) for the second interpreter."""
    rng = np.random.default_rng(C.SECOND_INTERPRETER_SEED)
    picks = []
    for _, g in design.groupby("stratum_key"):
        k = int(round(len(g) * C.SECOND_INTERPRETER_FRACTION))
        if k > 0:
            picks += list(rng.choice(g.point_id.values, size=k, replace=False))
    return sorted(picks)
