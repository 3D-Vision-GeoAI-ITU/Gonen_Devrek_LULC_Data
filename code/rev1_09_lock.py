"""
Lock K2: freeze all model outputs before the reference labels are opened.

Writes outputs/<run>/lock/lock.json with SHA-256 hashes of the predictions at the reference points,
all tuned parameter files and the prepared samples, plus a read-only copy of the predictions.
rev1_10_evaluate.py refuses to run if the predictions differ from the locked version.
"""
import datetime as dt
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from lib.io import ensure_dirs  # noqa: E402

ensure_dirs()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


pred = C.PRED_DIR / "rev1_predictions_reference.csv"
if not pred.exists():
    sys.exit("run rev1_07_final_predict.py first")
labels = C.DATA_LAB / "rev1_reference_labels_final.csv"
files = [pred] + sorted(C.PARAMS_DIR.rglob("*.json")) + [C.DATA_INT / f for f in
                                                         ("rev1_train.csv", "rev1_tune.csv", "rev1_reference_features.csv",
                                                          "rev1_features_final.json")]
lock = {"created": dt.datetime.now().isoformat(timespec="seconds"), "run": C.RUN_TAG,
        "labels_file_present_at_lock": labels.exists(),
        "files": {os.path.relpath(f, C.ROOT): sha(f) for f in files}}
(C.LOCK_DIR / "rev1_lock.json").write_text(json.dumps(lock, indent=2))
copy = C.LOCK_DIR / "rev1_predictions_reference.locked.csv"
if copy.exists():
    copy.chmod(stat.S_IWUSR | stat.S_IRUSR)
shutil.copy2(pred, copy)
copy.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
print(f"locked {len(files)} files -> {C.LOCK_DIR / 'lock.json'}")
