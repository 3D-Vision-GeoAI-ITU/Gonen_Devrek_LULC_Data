"""
Phase 5b: 5-fold spatial block cross-validation repeated with 3 seeds on the training set, with the
hyperparameters frozen in 05. The scores measure agreement with the (consensus) training labels.
Also runs the within-basin CV of the transfer scenario (basin-tuned parameters).

Output: tables/cv_scores.csv (one row per seed x fold), cv_summary.csv, cv_tests.csv
        (Nadeau-Bengio corrected repeated k-fold t-test; Holm within each family)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import config as C  # noqa: E402
from lib.accuracy import holm, nadeau_bengio_ttest  # noqa: E402
from lib.features import scenario_columns  # noqa: E402
from lib.io import ensure_dirs, load_samples, params_path  # noqa: E402
from lib.models import Model, macro_f1, parallel_plan, params_from_json  # noqa: E402

ensure_dirs()
train, _, _, feats = load_samples()


def splits(d):
    out = []
    for seed in C.CV_SEEDS:
        cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=seed)
        out += [(seed, k, tr, te) for k, (tr, te) in enumerate(cv.split(d, d.label.values, d.block.values), 1)]
    return out


def run_fold(algo, params, X, y, seed, k, tr, te):
    m = Model(algo, params, seed, n_jobs=parallel_plan(algo)[1]).fit(X[tr], y[tr])
    p = m.predict(X[te])
    row = {"seed": seed, "fold": k, "n_train": len(tr), "n_test": len(te),
           "OA": accuracy_score(y[te], p), "macroF1": macro_f1(y[te], p)}
    f1 = f1_score(y[te], p, labels=C.CLASS_IDS, average=None, zero_division=0)
    row.update({f"F1_{c}": v if (y[te] == c).any() else np.nan for c, v in zip(C.CLASS_IDS, f1)})
    return row


jobs = [("pooled", a, s) for s in C.SCENARIOS for a in C.ALGORITHMS]
jobs += [(b, a, C.TRANSFER_SCENARIO) for b in C.BASIN_NAMES for a in C.ALGORITHMS]
rows = []
for cond, algo, scn in jobs:
    pf = params_path(cond, algo, scn)
    if not pf.exists():
        print(f"missing params, run 05 first: {pf}")
        continue
    params = params_from_json(algo, json.loads(pf.read_text())["params"])
    d = (train if cond == "pooled" else train[train.basin == cond]).reset_index(drop=True)
    X, y = d[scenario_columns(scn, feats)].values, d.label.values
    res = Parallel(n_jobs=parallel_plan(algo)[0])(delayed(run_fold)(algo, params, X, y, *sp) for sp in splits(d))
    rows += [dict(r, condition=cond, algorithm=algo, scenario=scn) for r in res]
    m = pd.DataFrame(res)
    print(f"{cond:7s} {algo:9s} {scn}: macro-F1 {m.macroF1.mean():.3f} +/- {m.macroF1.std():.3f}")

cv = pd.DataFrame(rows)
cv.to_csv(C.TABLES_DIR / "rev1_cv_scores.csv", index=False)
summ = (cv.groupby(["condition", "algorithm", "scenario"])
        .agg(OA_mean=("OA", "mean"), OA_sd=("OA", "std"), macroF1_mean=("macroF1", "mean"),
             macroF1_sd=("macroF1", "std"), n_runs=("OA", "size")).reset_index())
summ.to_csv(C.TABLES_DIR / "rev1_cv_summary.csv", index=False)


# ------------------------------------------------------------------ corrected t-tests
def compare(family, cond, a_key, b_key, metric):
    A = cv[(cv.condition == cond) & (cv.algorithm == a_key[0]) & (cv.scenario == a_key[1])].sort_values(["seed", "fold"])
    B = cv[(cv.condition == cond) & (cv.algorithm == b_key[0]) & (cv.scenario == b_key[1])].sort_values(["seed", "fold"])
    if A.empty or B.empty:
        return None
    diff, t, p = nadeau_bengio_ttest(A[metric].values, B[metric].values, A.n_train.mean(), A.n_test.mean())
    return {"family": family, "condition": cond, "metric": metric, "A": "|".join(a_key), "B": "|".join(b_key),
            "mean_diff": diff, "t": t, "p": p}


tests = []
for metric in ["macroF1", "OA"]:
    for algo in C.ALGORITHMS:
        for s1, s0 in C.SCENARIO_CONTRASTS:
            tests.append(compare(f"scenarios_{metric}", "pooled", (algo, s1), (algo, s0), metric))
    algos = C.ALGORITHMS
    for i in range(len(algos)):
        for j in range(i + 1, len(algos)):
            tests.append(compare(f"algorithms_{metric}", "pooled", (algos[i], C.MAIN_SCENARIO),
                                 (algos[j], C.MAIN_SCENARIO), metric))
tests = pd.DataFrame([t for t in tests if t])
if not tests.empty:
    tests["p_holm"] = tests.groupby("family")["p"].transform(lambda s: holm(s.values))
tests.to_csv(C.TABLES_DIR / "rev1_cv_tests.csv", index=False)
print(f"saved {len(cv)} CV scores and {len(tests)} tests to {C.TABLES_DIR}")
