"""
Phase 5a: hyperparameter tuning on the separate tuning set (excluded from CV).
Stage 1 random search (C.N_ITER_RANDOM candidates), stage 2 grid search around the best candidate;
both scored by macro-F1 in 3-fold spatial block CV inside the tuning set.

Conditions: "pooled" (both basins; every algorithm x scenario) and one condition per basin for the
transfer scenario (tuning points of that basin only).
Output: outputs/<run>/params/<condition>/<algo>_<scenario>.json and tuning_history_*.csv
Usage : python rev1_05_tune.py [--algos RF,SVM] [--scenarios S5] [--conditions pooled] [--force]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from lib.features import scenario_columns  # noqa: E402
from lib.io import ensure_dirs, load_samples, params_path, write_json  # noqa: E402
from lib.models import params_to_json, tune  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--algos", default=",".join(C.ALGORITHMS))
ap.add_argument("--scenarios", default=",".join(C.SCENARIOS))
ap.add_argument("--conditions", default="pooled," + ",".join(C.BASIN_NAMES))
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

ensure_dirs()
_, tune_df, _, feats = load_samples()

jobs = []
for cond in args.conditions.split(","):
    scen = args.scenarios.split(",") if cond == "pooled" else [C.TRANSFER_SCENARIO]
    for s in scen:
        for a in args.algos.split(","):
            jobs.append((cond, a, s))

for cond, algo, scn in jobs:
    out = params_path(cond, algo, scn)
    if out.exists() and not args.force:
        print(f"skip (exists): {out}")
        continue
    d = tune_df if cond == "pooled" else tune_df[tune_df.basin == cond]
    cols = scenario_columns(scn, feats)
    t0 = time.time()
    best, score, hist = tune(algo, d[cols].values, d.label.values, d.block.values)
    write_json(out, {"condition": cond, "algorithm": algo, "scenario": scn, "params": params_to_json(best),
                     "tuning_macro_f1": score, "n_tuning_points": len(d), "n_features": len(cols),
                     "n_random": int((hist.stage == "random").sum()), "n_grid": int((hist.stage == "grid").sum())})
    hist.to_csv(out.with_name(f"rev1_tuning_history_{algo}_{scn}.csv"), index=False)
    print(f"{cond:7s} {algo:9s} {scn}: macro-F1 {score:.3f}  ({time.time() - t0:.0f}s)  {best}")
