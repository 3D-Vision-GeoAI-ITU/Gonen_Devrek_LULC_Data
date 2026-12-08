"""Load the sealed design, the reference labels and all map classes at the reference points (after the lock)."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

import config as C


def verify_lock():
    lock_file = C.LOCK_DIR / "rev1_lock.json"
    if not lock_file.exists():
        sys.exit("no lock found: run rev1_09_lock.py before opening the reference labels")
    lock = json.loads(lock_file.read_text())
    pred_file = C.PRED_DIR / "rev1_predictions_reference.csv"
    key = os.path.relpath(pred_file, C.ROOT)
    if hashlib.sha256(pred_file.read_bytes()).hexdigest() != lock["files"].get(key):
        sys.exit("predictions differ from the locked version: evaluation refused")
    return lock


def load():
    """Returns d (one row per reference point), maps (point_id x map_id, predicted class) and N_h."""
    design = pd.read_csv(C.DATA_SEALED / "rev1_reference_design.csv")
    nh = pd.read_csv(C.DATA_SEALED / "rev1_strata_Nh.csv").set_index("stratum_key").N_h.to_dict()
    lab = pd.read_csv(C.DATA_LAB / "rev1_reference_labels_final.csv")
    lab["rice_flag"] = lab.rice_flag.fillna(0).astype(int)
    missing = set(design.point_id) - set(lab.point_id)
    if missing:
        sys.exit(f"{len(missing)} reference points have no label, e.g. {sorted(missing)[:5]}")
    if not lab.label.isin(C.CLASS_IDS).all():
        sys.exit("labels must be integers 1-7")
    bad = lab[(lab.rice_flag == 1) & (lab.label != C.RICE_MAIN_CLASS)]
    if len(bad):
        print(f"WARNING: {len(bad)} rice-flagged points are not labelled {C.RICE_MAIN_CLASS} (see protocol)")
    d = (design.merge(lab[["point_id", "label", "rice_flag"]], on="point_id")
         .sort_values("point_id").reset_index(drop=True))
    d["ref_main"] = d.label
    d["ref_rice_as_FV"] = np.where(d.rice_flag == 1, C.RICE_ALT_CLASS, d.label)
    pred = pd.read_csv(C.PRED_DIR / "rev1_predictions_reference.csv")
    wide = pred.pivot(index="point_id", columns="map_id", values="pred")
    maps = (pd.DataFrame({"WC": d.wc_h.values, "ESRI": d.esri_h.values}, index=d.point_id)
            .join(wide).loc[d.point_id])
    return d, maps, nh
