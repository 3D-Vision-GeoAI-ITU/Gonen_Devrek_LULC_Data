"""
Synthetic inputs for a smoke test of the Python steps (04-12) without Earth Engine.
Writes files with the same names and columns as the GEE exports, plus simulated interpreter labels.
Never point LULC_DATA_ROOT at the real data folder when running this.

  export LULC_DATA_ROOT=/tmp/smoke/data LULC_OUT_ROOT=/tmp/smoke/out LULC_RUN_TAG=smoke LULC_FAST=1
  python tools/rev1_make_synthetic.py            # raw GEE-like exports + labels + a small feature raster
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from lib.features import feature_names  # noqa: E402
from lib.sampling import allocate, second_interpreter_subset  # noqa: E402

if Path(C.DATA_ROOT).resolve() == (C.ROOT / "data").resolve():
    sys.exit("set LULC_DATA_ROOT to a scratch folder before generating synthetic data")
rng = np.random.default_rng(1)
for sub in ["raw", "labels"]:
    (C.DATA_ROOT / sub).mkdir(parents=True, exist_ok=True)
names = feature_names()
P = len(names)
BBOX = {"Devrek": (31.3, 40.6, 32.1, 41.3), "Gonen": (27.2, 39.8, 27.8, 40.3)}
NH = {"Devrek": [24e6, 3e6, 4e6, 5e5, 3e5, 2e5, 0], "Gonen": [10e6, 3e6, 6e6, 4e5, 2e5, 3e5, 5e5]}
H2CODE_WC = {1: 10, 2: 30, 3: 40, 4: 50, 5: 60, 6: 80, 7: 90}
H2CODE_ES = {1: 2, 2: 11, 3: 5, 4: 7, 5: 8, 6: 1, 7: 4}

mu = rng.normal(0, 1.2, size=(8, P))
mu[C.BARE] = mu[C.BUILT] + rng.normal(0, 0.5, P)          # confusable pairs
mu[C.FV] = mu[C.CROP] + rng.normal(0, 0.6, P)
mu[C.GRASS] = 0.6 * mu[C.GRASS] + 0.4 * mu[C.CROP]


def feats(classes):
    X = mu[classes] + rng.normal(0, 1.0, size=(len(classes), P))
    X[rng.random(X.shape) < 0.002] = C.NODATA
    return X


centers = {b: {c: [(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(4)] for c in C.CLASS_IDS}
           for b, (x0, y0, x1, y1) in BBOX.items()}


def coords(basin, cls, n):
    x0, y0, x1, y1 = BBOX[basin]
    if cls in (C.WATER, C.BARE, C.BUILT, C.FV):          # rare classes occur in a few clustered patches
        k = rng.integers(0, 4, n)
        cx = np.array([centers[basin][cls][i][0] for i in k]); cy = np.array([centers[basin][cls][i][1] for i in k])
        return cx + rng.normal(0, 0.01, n), cy + rng.normal(0, 0.01, n)
    return rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)


# ---- class_pixel_counts.csv (what 01 exports)
rows = []
for b, v in NH.items():
    for c, n in zip(C.CLASS_IDS, v):
        if n > 0:
            for layer in ["wc", "esri", "stratum", "agreement"]:
                rows.append({"basin": b, "layer": layer, "class": c, "n_pixels": int(n)})
counts = pd.DataFrame(rows)
counts.to_csv(C.DATA_RAW / "rev1_class_pixel_counts.csv", index=False)
alloc = allocate(counts[counts.layer == "stratum"].rename(columns={"class": "stratum"}))

# ---- reference_points_full_<basin>.csv, reference_features_<basin>.csv (what 02 exports) + truth
truth = []
for b in BBOX:
    recs = []
    for _, a in alloc[(alloc.basin == b) & (alloc.n_h > 0)].iterrows():
        s, n = int(a.stratum), int(a.n_h)
        true = np.full(n, s)
        rice = np.zeros(n, int)
        flip = rng.random(n) < {1: .05, 2: .35, 3: .08, 4: .10, 5: .45, 6: .05, 7: .3}[s]
        if s == C.BARE:
            true[flip] = C.BUILT                           # WorldCover generalisation of built-up
        elif s == C.FV:
            true[:] = C.FV
            rice[flip] = 1
            true[flip] = C.CROP
        else:
            true[flip] = rng.choice([c for c in C.CLASS_IDS if c != s], flip.sum())
        x, y = coords(b, s, n)
        wc = np.array([H2CODE_WC[s]] * n)
        es = np.array([H2CODE_ES[t] for t in true])
        if s == C.FV:
            wc[rice == 1] = 40                             # rice: WC cropland, Esri flooded vegetation
            es[rice == 1] = 4
        es[rng.random(n) < 0.15] = H2CODE_ES[s]
        es[rng.random(n) < 0.01] = 10                      # Esri clouds
        for i in range(n):
            recs.append({"basin": b, "stratum": s, "longitude": x[i], "latitude": y[i],
                         "wc_code": wc[i], "esri_code": es[i], "true": true[i], "rice": rice[i]})
    df = pd.DataFrame(recs).sample(frac=1, random_state=3).reset_index(drop=True)
    df["rid"] = np.arange(1, len(df) + 1)
    df[["rid", "basin", "stratum", "longitude", "latitude", "wc_code", "esri_code"]].to_csv(
        C.DATA_RAW / f"rev1_reference_points_full_{b}.csv", index=False)
    F = pd.DataFrame(feats(df.true.values), columns=names)
    pd.concat([df[["rid", "basin"]], F], axis=1).to_csv(C.DATA_RAW / f"rev1_reference_features_{b}.csv", index=False)
    truth.append(df.assign(point_id=[f"{b[0]}{r:04d}" for r in df.rid]))
truth = pd.concat(truth)

# ---- training_raw_<source>_<basin>.csv (what 03 exports): agreement pixels, 5 % label noise
n_cls = math.ceil((C.TRAIN_PER_CLASS + C.TUNE_PER_CLASS) * C.OVERSAMPLE)
for b in BBOX:
    parts = []
    for c in C.CLASS_IDS:
        n = n_cls if NH[b][c - 1] > 0 else 0
        if c == C.FV and n:
            n = 150                                        # few agreement pixels for flooded vegetation
        if n == 0:
            continue
        x, y = coords(b, c, n)
        src = np.where(rng.random(n) < 0.05, rng.choice(C.CLASS_IDS, n), c)
        parts.append(pd.concat([pd.DataFrame({"label": c, "basin": b, "longitude": x, "latitude": y}),
                                pd.DataFrame(feats(src), columns=names)], axis=1))
    pd.concat(parts).to_csv(C.DATA_RAW / f"rev1_training_raw_{C.LABEL_SOURCE}_{b}.csv", index=False)

# ---- interpreter labels (truth with interpretation errors)
lab = truth[["point_id"]].copy()
lab["label"] = np.where(rng.random(len(truth)) < 0.97, truth.true, rng.choice(C.CLASS_IDS, len(truth)))
lab["rice_flag"] = truth.rice.values
lab.loc[lab.rice_flag == 1, "label"] = C.RICE_MAIN_CLASS
for col in ["confidence", "image_source", "image_date", "interpreter", "note"]:
    lab[col] = {"confidence": "high", "image_source": "synthetic", "image_date": "2021-07-01",
                "interpreter": "I1", "note": ""}[col]
lab.to_csv(C.DATA_LAB / "rev1_labels_interpreter1.csv", index=False)
lab.to_csv(C.DATA_LAB / "rev1_reference_labels_final.csv", index=False)
des = truth.assign(stratum_key=truth.basin + "|" + truth.stratum.astype(str))
sub = second_interpreter_subset(des)
l2 = lab[lab.point_id.isin(sub)].copy()
l2["label"] = np.where(rng.random(len(l2)) < 0.9, l2.label, rng.choice(C.CLASS_IDS, len(l2)))
l2.to_csv(C.DATA_LAB / "rev1_labels_interpreter2.csv", index=False)

# ---- small feature raster for rev1_12_predict_subset.py
try:
    import rasterio
    from rasterio.transform import from_origin
    h, w = 40, 50
    cls = rng.choice(C.CLASS_IDS, h * w)
    arr = feats(cls).T.reshape(P, h, w).astype("float32")
    with rasterio.open(C.DATA_RAW / "rev1_features_testsubset.tif", "w", driver="GTiff", height=h, width=w, count=P,
                       dtype="float32", crs=C.PROC_CRS, transform=from_origin(5800000, 2100000, 10, 10)) as dst:
        dst.write(arr)
except ImportError:
    pass
print(f"synthetic data written to {C.DATA_ROOT}: {len(truth)} reference points")
