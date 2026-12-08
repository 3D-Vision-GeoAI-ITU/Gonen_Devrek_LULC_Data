"""
Optional: classify the feature rasters exported for the figure subsets (C.FIGURE_SUBSETS) with the final
pooled models, to draw enlarged map panels (Figures 7-8). Accuracy is never computed from these rasters.

Input : data/raw/features_<subset>*.tif (band order = data/interim/<run>/features_manifest.json)
Output: outputs/<run>/maps/<subset>_<algo>_<scenario>.tif (uint8, 0 = no data)
Usage : python rev1_12_predict_subset.py [--scenario S5] [--algos RF,XGBoost]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402

import config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", default=C.MAIN_SCENARIO)
ap.add_argument("--algos", default=",".join(C.ALGORITHMS))
args = ap.parse_args()

names = json.loads((C.DATA_INT / "rev1_features_manifest.json").read_text())["features"]
med = json.loads((C.DATA_INT / "rev1_imputation_medians.json").read_text())
out_dir = C.OUT / "maps"
out_dir.mkdir(parents=True, exist_ok=True)

for tif in sorted(C.DATA_RAW.glob("rev1_features_*.tif")):
    subset = tif.stem.replace("rev1_features_", "")
    basin = subset.split("-")[0]
    with rasterio.open(tif) as src:
        if src.count != len(names):
            sys.exit(f"{tif.name}: {src.count} bands, manifest has {len(names)}")
        profile = src.profile.copy()
        profile.update(count=1, dtype="uint8", nodata=0, compress="deflate")
        for algo in args.algos.split(","):
            bundle = joblib.load(C.MODELS_DIR / "cross" / f"rev1_{algo}_{args.scenario}_{basin}.joblib")
            model, cols = bundle["model"], bundle["features"]
            try: model.est_.set_params(n_jobs=16)
            except Exception: pass
            idx = [names.index(c) for c in cols]
            dst_path = out_dir / f"rev1_{subset}_{algo}_{args.scenario}_cross.tif"
            with rasterio.open(dst_path, "w", **profile) as dst:
                for row in range(0, src.height, 256):
                    win = Window(0, row, src.width, min(256, src.height - row))
                    arr = src.read([i + 1 for i in idx], window=win).astype(float)   # (bands, h, w)
                    h, w_ = arr.shape[1:]
                    X = arr.reshape(len(idx), -1).T
                    nodata = (X == C.NODATA).all(axis=1) | np.isnan(X).all(axis=1)
                    for j, c in enumerate(cols):
                        bad = (X[:, j] == C.NODATA) | np.isnan(X[:, j])
                        X[bad, j] = med[c]
                    y = np.zeros(len(X), dtype=np.uint8)
                    if (~nodata).any():
                        y[~nodata] = model.predict(X[~nodata]).astype(np.uint8)
                    dst.write(y.reshape(h, w_), 1, window=win)
            print(f"wrote {dst_path}")
