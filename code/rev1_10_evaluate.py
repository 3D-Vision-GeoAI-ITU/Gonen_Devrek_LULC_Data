"""
Phase 8: design-based accuracy assessment on the 840 reference points (runs only after rev1_09_lock.py).

Input : data/labels/reference_labels_final.csv   point_id, label (1-7), rice_flag (0/1), ...
        data/labels/labels_interpreter{1,2}.csv   optional, for inter-interpreter agreement
        data/sealed/reference_design.csv, data/sealed/strata_Nh.csv
        outputs/<run>/predictions/predictions_reference.csv (verified against the lock)
Definitions: "main" (rice paddies = Cropland, as labelled) and "rice_as_FV" (rice paddies = Flooded
vegetation), the latter for the two products only.
Scopes: each basin and both basins combined (14 strata).
Output (tables/): accuracy_summary.csv, accuracy_by_class.csv, error_matrices.csv,
        paired_comparisons.csv, interpreter_agreement.csv, esri_nodata.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

import config as C  # noqa: E402
from lib.accuracy import (Design, accuracy_report, bootstrap_indices, bootstrap_metrics, holm,  # noqa: E402
                          paired_oa_difference)
from lib.evaldata import load, verify_lock  # noqa: E402
from lib.io import ensure_dirs  # noqa: E402

ensure_dirs()
CL = C.CLASS_IDS
lock = verify_lock()
print(f"lock verified ({lock['created']})")
d, maps, nh = load()
pd.DataFrame([{"basin": b, "esri_nodata_points": int((g.esri_h == 0).sum()), "points": len(g)}
              for b, g in d.groupby("basin")]).to_csv(C.TABLES_DIR / "rev1_esri_nodata.csv", index=False)

# ------------------------------------------------------------------ interpreter agreement
f1p, f2p = C.DATA_LAB / "rev1_labels_interpreter1.csv", C.DATA_LAB / "rev1_labels_interpreter2.csv"
if f1p.exists() and f2p.exists():
    a = pd.read_csv(f1p)[["point_id", "label"]].merge(pd.read_csv(f2p)[["point_id", "label"]],
                                                       on="point_id", suffixes=("_1", "_2")).dropna()
    rows = [{"scope": "all", "n": len(a), "agreement": (a.label_1 == a.label_2).mean(),
             "cohen_kappa": cohen_kappa_score(a.label_1, a.label_2)}]
    for c in CL:
        m = (a.label_1 == c) | (a.label_2 == c)
        if m.any():
            rows.append({"scope": f"class_{c}", "n": int(m.sum()),
                         "agreement": (a.label_1[m] == a.label_2[m]).mean(), "cohen_kappa": np.nan})
    pd.DataFrame(rows).to_csv(C.TABLES_DIR / "rev1_interpreter_agreement.csv", index=False)
    print(f"inter-interpreter kappa: {rows[0]['cohen_kappa']:.3f} (n = {len(a)})")

# ------------------------------------------------------------------ accuracy per map, definition, scope
scopes = {b: (d.basin == b).values for b in C.BASIN_NAMES}
scopes["Combined"] = np.ones(len(d), bool)
products = ["WC", "ESRI"]
summ_rows, class_rows, em_rows = [], [], []
cache = {}                                   # (map, definition, scope) -> (bootstrap macro-F1 vector)
designs, sels = {}, {}
for scope, m in scopes.items():
    designs[scope] = Design(d.stratum_key.values[m], nh)
    sels[scope] = bootstrap_indices(designs[scope], C.BOOTSTRAP_B, C.BOOTSTRAP_SEED)

for scope, m in scopes.items():
    des, sel = designs[scope], sels[scope]
    for definition in ["main", "rice_as_FV"]:
        ref = d[f"ref_{definition}"].values[m]
        for map_id in maps.columns:
            if definition != "main" and map_id not in products:
                continue
            p = maps[map_id].values[m]
            if np.isnan(p.astype(float)).any():
                continue
            p = p.astype(int)
            s, cls, em = accuracy_report(des, ref, p, CL, C.ALPHA)
            b, f1ci, mf1 = bootstrap_metrics(des, ref, p, CL, sel, C.ALPHA)
            cache[(map_id, definition, scope)] = mf1
            tag = {"map_id": map_id, "definition": definition, "scope": scope}
            summ_rows.append({**tag, **s, **b})
            class_rows.append(cls.merge(f1ci, on="class").assign(**tag))
            em_rows.append(em.assign(**tag))

summary = pd.DataFrame(summ_rows)
summary.to_csv(C.TABLES_DIR / "rev1_accuracy_summary.csv", index=False)
pd.concat(class_rows).to_csv(C.TABLES_DIR / "rev1_accuracy_by_class.csv", index=False)
pd.concat(em_rows).to_csv(C.TABLES_DIR / "rev1_error_matrices.csv", index=False)


# ------------------------------------------------------------------ paired comparisons
def compare(family, scope, definition, A, B):
    if (A, definition, scope) not in cache or (B, definition, scope) not in cache:
        return None
    m = scopes[scope]
    ref = d[f"ref_{definition}"].values[m]
    r = paired_oa_difference(designs[scope], ref, maps[A].values[m].astype(int), maps[B].values[m].astype(int), C.ALPHA)
    diff = cache[(A, definition, scope)] - cache[(B, definition, scope)]
    q = [100 * C.ALPHA / 2, 100 * (1 - C.ALPHA / 2)]
    sa = summary.set_index(["map_id", "definition", "scope"])
    return {"family": family, "scope": scope, "definition": definition, "A": A, "B": B,
            "dMacroF1": sa.loc[(A, definition, scope), "macroF1"] - sa.loc[(B, definition, scope), "macroF1"],
            "dMacroF1_lo": np.percentile(diff, q[0]), "dMacroF1_hi": np.percentile(diff, q[1]),
            "p_macroF1_boot": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())), **r}


rows = []
pid = lambda a, s, c: f"{a}|{s}|{c}"
for scope in scopes:
    for definition in ["main", "rice_as_FV"]:
        rows.append(compare("products", scope, definition, "WC", "ESRI"))
    for s in C.SCENARIOS:
        for a in C.ALGORITHMS:
            rows.append(compare("models_vs_WC", scope, "main", pid(a, s, "pooled"), "WC"))
    for a in C.ALGORITHMS:
        for s1, s0 in C.SCENARIO_CONTRASTS:
            rows.append(compare("scenarios", scope, "main", pid(a, s1, "pooled"), pid(a, s0, "pooled")))
    for i, a in enumerate(C.ALGORITHMS):
        for b in C.ALGORITHMS[i + 1:]:
            rows.append(compare("algorithms", scope, "main", pid(a, C.MAIN_SCENARIO, "pooled"),
                                pid(b, C.MAIN_SCENARIO, "pooled")))
for scope in C.BASIN_NAMES:                        # transfer: compared within each target basin
    t = C.TRANSFER_SCENARIO
    for a in C.ALGORITHMS:
        for c1, c0 in [("cross", "within"), ("pooled_matched", "within"), ("pooled", "within"),
                       ("cross", "pooled_matched")]:
            rows.append(compare("transfer", scope, "main", pid(a, t, c1), pid(a, t, c0)))

pc = pd.DataFrame([r for r in rows if r])
for col in ["p_OA", "p_macroF1_boot"]:
    pc[col + "_holm"] = pc.groupby(["family", "scope", "definition"])[col].transform(lambda s: holm(s.values))
pc.to_csv(C.TABLES_DIR / "rev1_paired_comparisons.csv", index=False)

show = summary[(summary.scope == "Combined") & (summary.definition == "main")].sort_values("OA", ascending=False)
print(show[["map_id", "OA", "OA_lo", "OA_hi", "macroF1", "macroF1_lo", "macroF1_hi"]].head(15).to_string(index=False))
print(f"saved {len(summary)} accuracy rows and {len(pc)} paired comparisons to {C.TABLES_DIR}")
