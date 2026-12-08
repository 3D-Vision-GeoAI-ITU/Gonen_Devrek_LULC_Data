"""
Phase 9: point-level diagnostics (after the lock).

- commission_heavy_points.csv : for every map and class, the wrong points that carry most of the
                                 commission error (large stratum weight N_h / n_h), e.g. water UA
- rice_points.csv             : class given by each map at rice-flagged points
- built_bare_points.csv       : built-up/bare confusions (WorldCover generalisation and the reverse)
- confusion_pairs.csv         : estimated area share of selected confusions per map
Image chips for the points listed here go to the supplementary material.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from lib.accuracy import Design  # noqa: E402
from lib.evaldata import load, verify_lock  # noqa: E402
from lib.io import ensure_dirs  # noqa: E402

ensure_dirs()
verify_lock()
d, maps, nh = load()
des = Design(d.stratum_key.values, nh)
w = des.w
ref = d.ref_main.values
main_maps = ["WC", "ESRI"] + [f"{a}|{C.MAIN_SCENARIO}|pooled" for a in C.ALGORITHMS]
main_maps = [m for m in main_maps if m in maps.columns]

rows = []
for m in main_maps:
    p = maps[m].values.astype(int)
    for c in C.CLASS_IDS:
        mapped = p == c
        wrong = mapped & (ref != c)
        if not wrong.any():
            continue
        share = w[wrong] / w[wrong].sum()
        order = np.argsort(-share)
        for rank, i in enumerate(np.where(wrong)[0][order][:5], 1):
            rows.append({"map_id": m, "map_class": c, "rank": rank, "point_id": d.point_id[i],
                         "basin": d.basin[i], "stratum": d.stratum[i], "ref_class": ref[i],
                         "weight_pixels": w[i], "share_of_commission": w[i] / w[wrong].sum(),
                         "commission_points": int(wrong.sum()),
                         "UA_loss_from_point": w[i] / w[mapped].sum()})
pd.DataFrame(rows).to_csv(C.TABLES_DIR / "rev1_commission_heavy_points.csv", index=False)

cols = ["point_id", "basin", "stratum", "label"]


def with_maps(mask):
    mask = np.asarray(mask)
    return pd.concat([d.loc[mask, cols].reset_index(drop=True),
                      maps[main_maps].iloc[mask].reset_index(drop=True)], axis=1)


with_maps(d.rice_flag == 1).to_csv(C.TABLES_DIR / "rev1_rice_points.csv", index=False)
bb = ((d.stratum == C.BARE) & (d.label == C.BUILT)).values | ((d.label == C.BARE).values & (maps["WC"].values == C.BUILT))
with_maps(bb).to_csv(C.TABLES_DIR / "rev1_built_bare_points.csv", index=False)

pairs = [(C.BUILT, C.BARE), (C.BARE, C.BUILT), (C.CROP, C.WATER), (C.FV, C.WATER), (C.CROP, C.FV),
         (C.GRASS, C.CROP), (C.GRASS, C.TREE)]
out = []
for m in main_maps:
    p = maps[m].values.astype(int)
    for r, q in pairs:
        share, _ = des.proportion((ref == r) & (p == q))
        out.append({"map_id": m, "ref_class": r, "map_class": q, "points": int(((ref == r) & (p == q)).sum()),
                    "area_share": share})
pd.DataFrame(out).to_csv(C.TABLES_DIR / "rev1_confusion_pairs.csv", index=False)
print(f"diagnostics written to {C.TABLES_DIR}")
