"""Small I/O helpers shared by the Python steps."""
import json
import sys
from pathlib import Path

import pandas as pd

import config as C


def ensure_dirs():
    for d in [C.DATA_INT, C.DATA_SEALED, C.DATA_LAB, C.PARAMS_DIR, C.MODELS_DIR, C.PRED_DIR,
              C.TABLES_DIR, C.SHAP_DIR, C.LOCK_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)


def read_raw(pattern):
    pattern = "rev1_" + pattern
    files = sorted(Path(C.DATA_RAW).glob(pattern))
    if not files:
        sys.exit(f"missing input: {C.DATA_RAW}/{pattern} (download the GEE export from Drive)")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_samples():
    train = pd.read_csv(C.DATA_INT / "rev1_train.csv")
    tune = pd.read_csv(C.DATA_INT / "rev1_tune.csv")
    ref = pd.read_csv(C.DATA_INT / "rev1_reference_features.csv")
    feats = json.loads((C.DATA_INT / "rev1_features_final.json").read_text())["features"]
    return train, tune, ref, feats


def params_path(condition, algo, scenario):
    return C.PARAMS_DIR / condition / f"rev1_{algo}_{scenario}.json"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
