"""
Phase 5c/6: fit final models and predict the class at every reference point.

Conditions (map_id = "<algorithm>|<scenario>|<condition>"):
  pooled          both basins, train + tune, pooled parameters; every algorithm x scenario
  within          transfer scenario; points of basin B predicted by the model trained on B (B parameters)
  cross           transfer scenario; points of basin B predicted by the model trained on the other basin
  pooled_matched  transfer scenario; points of basin B predicted by a pooled model whose training size is
                  matched to B's single-basin training set (separates domain shift from training size)
Output: predictions/predictions_reference.csv, models/<condition>/*.joblib,
        tables/transfer_training_sets.csv (size and classes present in each training set)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import config as C  # noqa: E402
from lib.features import scenario_columns  # noqa: E402
from lib.io import ensure_dirs, load_samples, params_path  # noqa: E402
from lib.models import Model, params_from_json  # noqa: E402

ensure_dirs()
train, tune, ref, feats = load_samples()
full = pd.concat([train, tune], ignore_index=True)
SEED = C.CV_SEEDS[0]


def load_params(cond, algo, scn):
    return params_from_json(algo, json.loads(params_path(cond, algo, scn).read_text())["params"])


def matched_subsample(pool, n, seed):
    """Stratified (basin x class, proportional) subsample of the pooled set with n points."""
    rng = np.random.default_rng(seed)
    frac = n / len(pool)
    parts = [g.iloc[rng.choice(len(g), size=min(len(g), int(round(len(g) * frac))), replace=False)]
             for _, g in pool.groupby(["basin", "label"])]
    return pd.concat(parts)


def job(algo, scn, cond, target, fit_df, params):
    cols = scenario_columns(scn, feats)
    m = Model(algo, params, SEED, n_jobs=1).fit(fit_df[cols].values, fit_df.label.values)
    tag = f"{algo}_{scn}" + (f"_{target}" if target else "")
    path = C.MODELS_DIR / cond / f"rev1_{tag}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": m, "features": cols}, path)
    pts = ref if target is None else ref[ref.basin == target]
    pred = pd.DataFrame({"point_id": pts.point_id.values, "pred": m.predict(pts[cols].values),
                         "algorithm": algo, "scenario": scn, "condition": cond})
    info = {"algorithm": algo, "scenario": scn, "condition": cond, "target_basin": target or "both",
            "n_train": len(fit_df), "train_basins": ",".join(sorted(fit_df.basin.unique())),
            "classes_in_training": ",".join(map(str, sorted(fit_df.label.unique())))}
    return pred, info


jobs = []
for scn in C.SCENARIOS:
    for algo in C.ALGORITHMS:
        jobs.append((algo, scn, "pooled", None, full, load_params("pooled", algo, scn)))
scn = C.TRANSFER_SCENARIO
for target in C.BASIN_NAMES:
    own = full[full.basin == target]
    for source in C.BASIN_NAMES:
        if source == target:
            continue
        other = full[full.basin == source]
        for algo in C.ALGORITHMS:
            jobs.append((algo, scn, "within", target, own, load_params(target, algo, scn)))
            jobs.append((algo, scn, "cross", target, other, load_params(source, algo, scn)))
            jobs.append((algo, scn, "pooled_matched", target,
                         matched_subsample(full, len(own), C.SAMPLE_SEED + 7), load_params("pooled", algo, scn)))

res = Parallel(n_jobs=C.N_JOBS)(delayed(job)(*j) for j in jobs)
pred = pd.concat([r[0] for r in res], ignore_index=True)
pred["map_id"] = pred.algorithm + "|" + pred.scenario + "|" + pred.condition
pred.to_csv(C.PRED_DIR / "rev1_predictions_reference.csv", index=False)
pd.DataFrame([r[1] for r in res]).to_csv(C.TABLES_DIR / "rev1_transfer_training_sets.csv", index=False)
print(f"{pred.map_id.nunique()} maps, {len(pred)} predictions -> {C.PRED_DIR / 'predictions_reference.csv'}")
