"""
Phase 2a/3 (Python): prepare the reference files for blind interpretation and the training/tuning sets.

Reference  -> data/labels/reference_blind.(csv|geojson)        point_id + coordinates only (for AcATaMa)
           -> data/labels/labels_interpreter1_template.csv
           -> data/labels/second_interpreter_points.csv + template (random 20 %, stratified)
           -> data/sealed/reference_design.csv                 strata and map classes: do not open before 09
           -> data/sealed/strata_Nh.csv                         stratum sizes (pixels)
Training   -> data/interim/<run>/train.csv, tune.csv           buffer applied, tuning blocks separated
           -> data/interim/<run>/reference_features.csv        features at reference points
           -> data/interim/<run>/features_final.json           features after the correlation filter
           -> data/interim/<run>/{buffer_report,sample_sizes,imputation_report}.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from lib.features import feature_names  # noqa: E402
from lib.io import ensure_dirs, read_raw, write_json  # noqa: E402
from lib.sampling import second_interpreter_subset  # noqa: E402
from lib.spatial import add_blocks, add_metric_xy, buffer_keep, split_tuning_blocks, subsample_per_class  # noqa: E402

ensure_dirs()
names = feature_names()
write_json(C.DATA_INT / "rev1_features_manifest.json", {"features": names})
label_cols = ["point_id", "label", "rice_flag", "confidence", "image_source", "image_date", "interpreter", "note"]

# ------------------------------------------------------------------ reference sample
ref = read_raw("reference_points_full_*.csv")
ref["point_id"] = [f"{b[0]}{int(r):04d}" for b, r in zip(ref.basin, ref.rid)]
ref["stratum"] = ref.stratum.astype(int)
ref["stratum_key"] = ref.basin + "|" + ref.stratum.astype(str)
ref["wc_h"] = ref.wc_code.map(C.WC_TO_H).fillna(0).astype(int)
ref["esri_h"] = ref.esri_code.map(C.ESRI_TO_H).fillna(0).astype(int)        # 0 = no data (e.g. Esri clouds)
ref = add_metric_xy(ref).sort_values("point_id").reset_index(drop=True)
ref[["point_id", "basin", "stratum", "stratum_key", "longitude", "latitude", "x", "y",
     "wc_code", "esri_code", "wc_h", "esri_h"]].to_csv(C.DATA_SEALED / "rev1_reference_design.csv", index=False)

counts = pd.read_csv(C.DATA_RAW / "rev1_class_pixel_counts.csv")
nh = counts[counts.layer == "stratum"].rename(columns={"class": "stratum", "n_pixels": "N_h"})
nh["stratum_key"] = nh.basin + "|" + nh.stratum.astype(int).astype(str)
nh[["stratum_key", "basin", "stratum", "N_h"]].to_csv(C.DATA_SEALED / "rev1_strata_Nh.csv", index=False)

blind = ref[["point_id", "longitude", "latitude"]]
blind.to_csv(C.DATA_LAB / "rev1_reference_blind.csv", index=False)
geo = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"point_id": p},
     "geometry": {"type": "Point", "coordinates": [lo, la]}} for p, lo, la in blind.itertuples(index=False)]}
(C.DATA_LAB / "rev1_reference_blind.geojson").write_text(json.dumps(geo))
pd.DataFrame({"point_id": blind.point_id}).reindex(columns=label_cols).to_csv(
    C.DATA_LAB / "rev1_labels_interpreter1_template.csv", index=False)
sub = second_interpreter_subset(ref)
blind[blind.point_id.isin(sub)].to_csv(C.DATA_LAB / "rev1_second_interpreter_points.csv", index=False)
pd.DataFrame({"point_id": sub}).reindex(columns=label_cols).to_csv(
    C.DATA_LAB / "rev1_labels_interpreter2_template.csv", index=False)
print(f"reference points: {len(ref)}  (second interpreter: {len(sub)})")

rf = read_raw("reference_features_*.csv")
rf["point_id"] = [f"{b[0]}{int(r):04d}" for b, r in zip(rf.basin, rf.rid)]
rf = rf.set_index("point_id").loc[ref.point_id].reset_index()
rf[names] = rf[names].replace(C.NODATA, np.nan)

# ------------------------------------------------------------------ training / tuning
raw = read_raw(f"training_raw_{C.LABEL_SOURCE}_*.csv")
raw[names] = raw[names].replace(C.NODATA, np.nan)
raw["label"] = raw.label.astype(int)
raw = add_metric_xy(raw)
keep, dist = buffer_keep(raw, ref)
raw["dist_ref"] = dist
buf = (raw.assign(removed=~keep).groupby(["basin", "label"])
       .agg(sampled=("removed", "size"), removed_by_buffer=("removed", "sum")).reset_index())
raw = add_blocks(raw[keep].reset_index(drop=True))
raw["is_tune_block"] = split_tuning_blocks(raw)

tune = subsample_per_class(raw[raw.is_tune_block], C.TUNE_PER_CLASS, C.SAMPLE_SEED + 1)
train = subsample_per_class(raw[~raw.is_tune_block], C.TRAIN_PER_CLASS, C.SAMPLE_SEED + 2)
for df, tag in [(train, "T"), (tune, "U")]:
    df.insert(0, "sample_id", [f"{tag}{b[0]}{i:05d}" for i, b in enumerate(df.basin, start=1)])

sizes = (pd.concat([train.assign(set="train"), tune.assign(set="tune")])
         .groupby(["set", "basin", "label"]).size().unstack("set").reset_index())
buf = buf.merge(sizes, on=["basin", "label"], how="left")
buf["buffer_m"] = buf.label.map(lambda c: C.BUFFER_BY_CLASS_M.get(int(c), C.BUFFER_DEFAULT_M))
buf.to_csv(C.DATA_INT / "rev1_buffer_report.csv", index=False)
print(buf.to_string(index=False))
low = tune.groupby(["basin", "label"]).size()
for (b, c), n in low[low < C.MIN_TUNE_PER_CLASS_WARN].items():
    print(f"WARNING: tuning set has only {n} points for {b} class {c}")

# ------------------------------------------------------------------ imputation (training medians only)
med = train[names].median()
imp = pd.DataFrame({"feature": names, "median": med.values,
                    "na_train": train[names].isna().sum().values,
                    "na_tune": tune[names].isna().sum().values,
                    "na_reference": rf[names].isna().sum().values})
imp.to_csv(C.DATA_INT / "rev1_imputation_report.csv", index=False)
write_json(C.DATA_INT / "rev1_imputation_medians.json", med.to_dict())
for df in (train, tune, rf):
    df[names] = df[names].fillna(med)

# ------------------------------------------------------------------ correlation filter (training set only)
corr = train[names].corr().abs()
kept, dropped = [], []
for f in names:
    hit = [k for k in kept if corr.loc[f, k] >= C.CORR_THRESHOLD]
    if hit:
        dropped.append({"feature": f, "correlated_with": hit[0], "abs_r": float(corr.loc[f, hit[0]])})
    else:
        kept.append(f)
write_json(C.DATA_INT / "rev1_features_final.json", {"features": kept, "dropped": dropped,
                                                 "threshold": C.CORR_THRESHOLD})
print(f"features kept: {len(kept)} / {len(names)}")

meta = ["sample_id", "basin", "label", "longitude", "latitude", "x", "y", "block", "dist_ref"]
train[meta + names].to_csv(C.DATA_INT / "rev1_train.csv", index=False)
tune[meta + names].to_csv(C.DATA_INT / "rev1_tune.csv", index=False)
rf[["point_id", "basin"] + names].to_csv(C.DATA_INT / "rev1_reference_features.csv", index=False)
print(f"train: {len(train)}  tune: {len(tune)}  reference: {len(rf)}")
