"""
Phase 7: SHAP for the seven algorithms (scenario C.SHAP_SCENARIO, pooled parameters).

The explanation sample (C.SHAP_PER_CLASS points per class, fixed seed) is the same for every algorithm
and every run. Models are refitted on the training part of each CV split (5 folds x 3 seeds); tree models
use all 15 runs (TreeSHAP), SVM/kNN/MLP the first C.SHAP_MAX_RUNS_KERNEL runs (KernelSHAP).
Output (shap/): feature, class and group importance per run, top-k table and stability across runs.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import config as C  # noqa: E402
from lib.features import feature_groups, scenario_columns, shap_groups  # noqa: E402
from lib.io import ensure_dirs, load_samples, params_path  # noqa: E402
from lib.models import TREE_MODELS, Model, params_from_json  # noqa: E402
from lib.shap_tools import feature_importance, group_importance, shap_values, stability  # noqa: E402

ensure_dirs()
train, _, _, feats = load_samples()
scn = C.SHAP_SCENARIO
cols = scenario_columns(scn, feats)
rng = np.random.default_rng(C.SHAP_SEED)

expl = pd.concat([g.iloc[rng.choice(len(g), size=min(len(g), C.SHAP_PER_CLASS), replace=False)]
                  for _, g in train.groupby("label")])
bg = train.iloc[rng.choice(len(train), size=min(len(train), C.SHAP_BACKGROUND), replace=False)]
expl[["sample_id", "basin", "label"]].to_csv(C.SHAP_DIR / "rev1_explanation_sample.csv", index=False)
X_expl, X_bg = expl[cols].values, bg[cols].values

runs = []
for seed in C.CV_SEEDS:
    cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=seed)
    runs += [(seed, k, tr) for k, (tr, _) in enumerate(cv.split(train, train.label.values, train.block.values), 1)]

groups_scn = {g: [c for c in m if c in cols] for g, m in feature_groups(cols).items()}
groups_fine = shap_groups(cols)
feat_rows, class_rows, group_rows, stab_rows, top_rows = [], [], [], [], []

for algo in C.ALGORITHMS:
    params = params_from_json(algo, json.loads(params_path("pooled", algo, scn).read_text())["params"])
    use = runs if algo in TREE_MODELS else runs[:C.SHAP_MAX_RUNS_KERNEL]
    rankings = []
    for seed, k, tr in use:
        d = train.iloc[tr]
        m = Model(algo, params, seed, n_jobs=C.N_JOBS if algo in TREE_MODELS else 1,
                  proba=(algo == "SVM")).fit(d[cols].values, d.label.values)
        arr = shap_values(m, X_expl, X_bg, C.SHAP_KERNEL_NSAMPLES, seed)       # (n, p, classes of model)
        overall, per_class = feature_importance(arr, cols)
        per_class.columns = [int(c) for c in m.classes_]
        rankings.append(overall)
        run = f"s{seed}f{k}"
        feat_rows += [{"algorithm": algo, "run": run, "feature": f, "mean_abs_shap": v} for f, v in overall.items()]
        class_rows += [{"algorithm": algo, "run": run, "feature": f, "class": c, "mean_abs_shap": per_class.loc[f, c]}
                       for f in cols for c in per_class.columns]
        for kind, groups in [("scenario_groups", groups_scn), ("fine_groups", groups_fine)]:
            gi = group_importance(arr, cols, groups)
            group_rows += [{"algorithm": algo, "run": run, "grouping": kind, "group": g, "mean_abs_shap": v}
                           for g, v in gi.items()]
        print(f"{algo:9s} run {run}: top-3 {list(overall.nlargest(3).index)}")
    st = stability(rankings, C.SHAP_TOPK)
    stab_rows.append({"algorithm": algo, **st})
    mean_imp = pd.concat(rankings, axis=1).mean(axis=1).sort_values(ascending=False)
    top_rows += [{"algorithm": algo, "rank": r, "feature": f, "mean_abs_shap": v}
                 for r, (f, v) in enumerate(mean_imp.head(C.SHAP_TOPK).items(), 1)]

pd.DataFrame(feat_rows).to_csv(C.SHAP_DIR / "rev1_shap_feature_importance_runs.csv", index=False)
pd.DataFrame(class_rows).to_csv(C.SHAP_DIR / "rev1_shap_class_importance_runs.csv", index=False)
pd.DataFrame(group_rows).to_csv(C.SHAP_DIR / "rev1_shap_group_importance_runs.csv", index=False)
pd.DataFrame(stab_rows).to_csv(C.SHAP_DIR / "rev1_shap_stability.csv", index=False)
pd.DataFrame(top_rows).to_csv(C.SHAP_DIR / "rev1_shap_topk.csv", index=False)
print(pd.DataFrame(stab_rows).to_string(index=False))
