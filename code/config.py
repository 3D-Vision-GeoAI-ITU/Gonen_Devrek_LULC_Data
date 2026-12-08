"""
Central configuration for the revised experiment.

Every decision fixed in the protocol (Phase 0) is set here, so the protocol
document and the code cannot drift apart. Change values here only before the
reference labels are unsealed (see rev1_09_lock.py).
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RUN_TAG = os.environ.get("LULC_RUN_TAG", "rev1_main")       # e.g. "main" or "wc_only_baseline"
FAST = os.environ.get("LULC_FAST") == "1"              # smoke test with synthetic data (tools/rev1_make_synthetic.py)
DATA_ROOT = Path(os.environ.get("LULC_DATA_ROOT", ROOT / "data"))
OUT_ROOT = Path(os.environ.get("LULC_OUT_ROOT", ROOT / "outputs"))

DATA_RAW = DATA_ROOT / "raw"                # CSVs exported by the GEE scripts (download from Drive)
DATA_INT = DATA_ROOT / "interim" / RUN_TAG  # prepared samples (per run)
DATA_SEALED = DATA_ROOT / "sealed"          # map classes at reference points: do not open before the lock
DATA_LAB = DATA_ROOT / "labels"             # blind file for interpreters + returned labels

OUT = OUT_ROOT / RUN_TAG
PARAMS_DIR = OUT / "params"
MODELS_DIR = OUT / "models"
PRED_DIR = OUT / "predictions"
TABLES_DIR = OUT / "tables"
SHAP_DIR = OUT / "shap"
LOCK_DIR = OUT / "lock"

# ----------------------------------------------------------------------------
# Google Earth Engine
# ----------------------------------------------------------------------------
EE_PROJECT = "your-ee-project"                     # Google Earth Engine project
BASINS = {                                                 # <-- set: basin polygons (HydroSHEDS-derived)
    "Devrek": "projects/your-ee-project/assets/rev1_devrek_basin",
    "Gonen": "projects/your-ee-project/assets/rev1_gonen_basin",
}
DRIVE_FOLDER = "rev1_lulc_revision"

WORLDCOVER_ID = "ESA/WorldCover/v200"                      # 2021, v200, band "Map"
# Esri 10 m annual LULC (Impact Observatory) in the GEE community catalog.
# Asset ID and product version of the Esri time series used.
ESRI_ID = "projects/sat-io/open-datasets/landcover/ESRI_Global-LULC_10m_TS"
ESRI_BAND = "b1"
ESRI_YEAR = 2021

S2_ID = "COPERNICUS/S2_SR_HARMONIZED"
CSPLUS_ID = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CS_BAND = "cs_cdf"
CS_THRESHOLD = 0.60                                        # keep pixels with cs_cdf >= threshold
DEM_ID = "COPERNICUS/DEM/GLO30"

S2_START, S2_END = "2021-05-01", "2021-11-01"              # end date exclusive
SEASONS = {                                                # end dates exclusive
    "spr": ("2021-05-01", "2021-07-01"),
    "sum": ("2021-07-01", "2021-09-01"),
    "aut": ("2021-09-01", "2021-11-01"),
}
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
INDICES = ["ndvi", "evi", "savi", "ndre", "ndwi", "mndwi", "ndmi", "bsi"]  # implemented in lib/ee_layers.py
NDVI_STATS = ["max", "min", "std"]
TERRAIN = ["elev", "slope", "northness", "eastness"]

PROC_CRS = "EPSG:3035"                                     # all sampling and counting on a 10 m LAEA grid
SCALE = 10
TILE_SCALE = 8
NODATA = -9999                                             # features are unmasked to this value before sampling

# Optional small rectangles (lon/lat) exported as feature rasters for map figures (Figures 7-8)
FIGURE_SUBSETS = {
    # "gonen_plain": [27.55, 40.05, 27.70, 40.15],
}

# ----------------------------------------------------------------------------
# Legend
# ----------------------------------------------------------------------------
CLASSES = {
    1: "Tree cover",
    2: "Grassland/shrubland",
    3: "Cropland",
    4: "Built-up",
    5: "Bare/sparse vegetation",
    6: "Permanent water",
    7: "Flooded vegetation",
}
CLASS_IDS = list(CLASSES)
TREE, GRASS, CROP, BUILT, BARE, WATER, FV = 1, 2, 3, 4, 5, 6, 7

# Source code -> harmonised class. Codes not listed are masked (WorldCover 70 snow/ice, 95 mangroves;
# Esri 9 snow/ice, 10 clouds). WorldCover 100 (moss and lichen) -> bare/sparse if it occurs.
WC_TO_H = {10: TREE, 20: GRASS, 30: GRASS, 40: CROP, 50: BUILT, 60: BARE, 80: WATER, 90: FV, 100: BARE}
ESRI_TO_H = {1: WATER, 2: TREE, 4: FV, 5: CROP, 7: BUILT, 8: BARE, 11: GRASS}

# ----------------------------------------------------------------------------
# Reference sample (Phase 2)
# ----------------------------------------------------------------------------
REF_PER_STRATUM = 60            # 7 strata x 2 basins x 60 = 840
REF_SEED = 2026
REF_MIN_PIXELS = 1              # strata with fewer pixels than this get no points
REDISTRIBUTE_WITHIN_BASIN = True  # points of an absent/too-small stratum go to the other strata of that basin
SECOND_INTERPRETER_FRACTION = 0.20
SECOND_INTERPRETER_SEED = 2028
# Rice rule: interpreters label rice paddies as Cropland and set rice_flag = 1.
# The alternative definition (rice -> Flooded vegetation) is evaluated for the two products.
RICE_MAIN_CLASS = CROP
RICE_ALT_CLASS = FV
# Esri no-data (clouds) at a reference point counts as an error; the number is reported (esri_nodata.csv).

# ----------------------------------------------------------------------------
# Training and tuning samples (Phase 3)
# ----------------------------------------------------------------------------
LABEL_SOURCE = os.environ.get("LULC_LABEL_SOURCE", "agreement")   # "agreement" (WC == Esri) or "worldcover"
TRAIN_PER_CLASS = 500           # per basin x class
TUNE_PER_CLASS = 150            # per basin x class, separate tuning points excluded from CV
OVERSAMPLE = 1.6                # sampled in GEE per basin x class = ceil((TRAIN + TUNE) * OVERSAMPLE)
SAMPLE_SEED = 2027
BUFFER_DEFAULT_M = 100          # training/tuning points closer than this to any reference point are removed
BUFFER_BY_CLASS_M = {WATER: 50, BARE: 50}   # distance chosen by the class of the training point
BLOCK_SIZE_M = 5000             # spatial block size (m)
TUNE_BLOCK_FRACTION = 0.20      # share of blocks whose points form the tuning set
TUNE_SPLIT_SEED = 2029
MIN_TUNE_PER_CLASS_WARN = 30
CORR_THRESHOLD = 0.999          # drop one feature of each pair with |r| >= threshold (training set only)

# Feature groups are built from feature names in lib/features.py.
# Map these scenarios to the definitions in the manuscript before running.
SCENARIOS = {
    "S1": ["gs_bands"],
    "S2": ["gs_bands", "gs_idx"],
    "S3": ["gs_bands", "gs_idx", "season_bands", "season_idx", "ndvi_stats"],
    "S4": ["gs_bands", "terrain"],
    "S5": ["gs_bands", "gs_idx", "season_bands", "season_idx", "ndvi_stats", "terrain"],
}
MAIN_SCENARIO = "S5"

# ----------------------------------------------------------------------------
# Models, tuning and cross-validation (Phases 5-7)
# ----------------------------------------------------------------------------
ALGORITHMS = ["RF", "SVM", "kNN", "XGBoost", "LightGBM", "CatBoost", "MLP"]
N_JOBS = int(os.environ.get("LULC_N_JOBS", "-1"))

TUNE_FOLDS = 3                  # spatial block CV inside the tuning set
TUNE_SEED = 7
N_ITER_RANDOM = 40              # stage 1: random search
# stage 2: grid search around the best random-search point (see lib/models.py REFINE)

CV_FOLDS = 5
CV_SEEDS = [11, 23, 37]         # 5 folds x 3 seeds = 15 scores per model

TRANSFER_SCENARIO = MAIN_SCENARIO
BASIN_NAMES = list(BASINS)

SHAP_SCENARIO = MAIN_SCENARIO
SHAP_PER_CLASS = 20             # explanation sample: per class (pooled basins), same for all algorithms
SHAP_BACKGROUND = 50            # background size for kernel-based explainers
SHAP_KERNEL_NSAMPLES = 200
SHAP_MAX_RUNS_KERNEL = 3        # SVM, kNN, MLP: number of CV models explained (slow); tree models use all 15
SHAP_SEED = 99
SHAP_TOPK = 10

# ----------------------------------------------------------------------------
# Accuracy assessment (Phase 8)
# ----------------------------------------------------------------------------
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 4242
ALPHA = 0.05
SCENARIO_CONTRASTS = [("S2", "S1"), ("S3", "S1"), ("S4", "S1"), ("S5", "S3"), ("S5", "S4")]

# ----------------------------------------------------------------------------
# Fast mode for smoke tests only (tools/rev1_make_synthetic.py): LULC_FAST=1. Never for the real analysis.
# ----------------------------------------------------------------------------
if FAST:
    TRAIN_PER_CLASS, TUNE_PER_CLASS = 120, 60
    N_ITER_RANDOM = 3
    BOOTSTRAP_B = 100
    SHAP_PER_CLASS = 3
    SHAP_BACKGROUND = 10
    SHAP_KERNEL_NSAMPLES = 20
    SHAP_MAX_RUNS_KERNEL = 1
    ALGORITHMS = os.environ.get("LULC_ALGOS", ",".join(ALGORITHMS)).split(",")
