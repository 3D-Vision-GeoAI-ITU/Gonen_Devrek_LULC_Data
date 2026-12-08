# Code

Code of the analysis of the Devrek and Gönen basins. All settings are in `config.py`; the scripts are
numbered in the order they run. Every script, data file and output file carries the prefix `rev1_`;
file names in the text below are given without the prefix.

## Design in one table

| Item | Setting (config.py) |
|---|---|
| Legend | 7 classes: Tree cover, Grassland/shrubland, Cropland, Built-up, Bare/sparse vegetation, Permanent water, Flooded vegetation |
| Product mapping | `WC_TO_H`, `ESRI_TO_H` (Esri Rangeland → Grassland/shrubland; WC Herbaceous wetland = Esri Flooded vegetation) |
| Strata | WorldCover classes; stratum 7 = WorldCover 90 ∪ Esri 4, so both products' flooded vegetation is sampled |
| Reference sample | 840 new points, 60 per basin × stratum (redistributed within a basin if a stratum is absent), blind interpretation in AcATaMa, rice flag |
| Rice | main analysis: rice paddies = Cropland; alternative for the two products: rice = Flooded vegetation |
| Training labels | pixels where WorldCover and Esri give the same class (`LABEL_SOURCE = "agreement"`) |
| Buffer | training/tuning points within 100 m of a reference point removed; 50 m for water and bare/sparse (class of the training point) |
| Tuning | separate tuning set (whole spatial blocks, excluded from CV); random search → grid search around the best point; macro-F1 |
| Cross-validation | 5-fold spatial block CV × 3 seeds; Nadeau–Bengio corrected t-test, Holm |
| Accuracy | Stehman (2014) stratified estimators, area-weighted error matrices, 95 % CIs, paired design-based differences |
| Lock | predictions at reference points are hashed (09) before the reference labels are used (10, 11) |

## Run order

| Step | Script | Where | Output |
|---|---|---|---|
| 1 | `rev1_01_gee_maps_strata.py` | GEE | `class_pixel_counts.csv` → put in `data/raw/` |
| — | check class presence, stratum 7 size, agreement pixels per class | manual | — |
| 2 | `rev1_02_gee_reference_sample.py` | GEE | `reference_points_full_*.csv`, `reference_features_*.csv` → `data/raw/` |
| 3 | `rev1_03_gee_training_sample.py` | GEE | `training_raw_agreement_*.csv` (+ optional subset rasters) → `data/raw/` |
| 4 | `rev1_04_prepare_samples.py` | local | blind files for interpreters, sealed design, train/tune sets |
| — | interpretation in AcATaMa (see below) | manual | `data/labels/reference_labels_final.csv` (can run in parallel with 5–8) |
| 5 | `rev1_05_tune.py` | local | tuned parameters per algorithm × scenario (+ per basin for transfer) |
| 6 | `rev1_06_cv.py` | local | CV scores, summary, corrected tests |
| 7 | `rev1_07_final_predict.py` | local | final models; predictions at reference points (pooled, within, cross, pooled_matched) |
| 8 | `rev1_08_shap.py`, `rev1_08b_shap_994.py` | local | SHAP importance, group SHAP, stability (08b: 71 explanation samples per basin and class, 994 in total) |
| 9 | `rev1_09_lock.py` | local | `lock.json`: freezes all predictions **before** labels are used |
| 10 | `rev1_10_evaluate.py` | local | accuracy, error matrices, paired comparisons, inter-interpreter κ |
| 11 | `rev1_11_diagnostics.py` | local | heavy points, rice points, built/bare points, confusion pairs |
| 12 | `rev1_12_predict_subset.py`, `rev1_14_predict_subset_cross.py` | local (optional) | classified rasters (models trained on both basins; cross-basin models) |

GEE exports go to the Drive folder `DRIVE_FOLDER`; download them into `data/raw/` before the next step.

## Before the first run

Set in `config.py`: `EE_PROJECT` and the two basin asset IDs. Other settings:
- `ESRI_ID` / `ESRI_BAND`: asset and product version of Esri 2021.
- `SEASONS`, `S2_START/END`: compositing periods.
- `SCENARIOS`: feature scenarios S1–S5 (groups are built in `lib/features.py`).
- `BLOCK_SIZE_M`: size of the spatial blocks.
- `CS_THRESHOLD`: Cloud Score+ threshold of the cloud mask.

## Interpretation protocol (AcATaMa)

1. Load `data/labels/reference_blind.geojson` (point_id and coordinates only; the order is random and
   carries no class information). Do **not** load the WorldCover/Esri maps or `data/sealed/`.
2. Fill `labels_interpreter1_template.csv` (label 1–7, `rice_flag`, confidence, image source/date) and
   save it as `labels_interpreter1.csv`. Rice paddies: `label = 3` and `rice_flag = 1`.
3. A second interpreter labels `second_interpreter_points.csv` → `labels_interpreter2.csv`.
4. Resolve disagreements by consensus → `reference_labels_final.csv` (all 840 points).

## Runtime

Tuning dominates: per algorithm × scenario, 40 random + up to 27 grid candidates × 3 folds. CatBoost
(multiclass) is the slowest; it gets all threads per fit (`parallel_plan`). Tune in parts if needed:
`python rev1_05_tune.py --algos CatBoost --scenarios S5`. Steps skip parameter files that already exist.

## Test run with synthetic data (no Earth Engine)

```bash
export LULC_DATA_ROOT=/tmp/smoke/data LULC_OUT_ROOT=/tmp/smoke/out LULC_RUN_TAG=smoke LULC_FAST=1
python tools/rev1_make_synthetic.py
for s in 04 05 06 07 08 09 10 11 12; do python rev1_${s}_*.py; done
python tools/rev1_check_estimators.py      # Monte Carlo check of the accuracy estimators
```

`LULC_FAST=1` shrinks samples and search spaces and is not used for the reported results.

## Optional baseline without the agreement filter

```bash
LULC_LABEL_SOURCE=worldcover LULC_RUN_TAG=rev1_wc_only python rev1_03_gee_training_sample.py   # then 04-10 with the same variables
```
Outputs go to `outputs/rev1_wc_only/`; compare `accuracy_summary.csv` of the two runs.

## Note on precision

`tools/rev1_check_estimators.py` confirms that the estimators are unbiased and that the standard errors
match the sampling variability. With 60 points per stratum, OA and paired OA differences have close to
nominal coverage, but intervals for user's/producer's accuracy of a class whose errors fall in a large
stratum (for example commission of a rare class inside tree cover) rest on very few heavily weighted
points and are approximate. `accuracy_by_class.csv` gives both analytic and bootstrap intervals, and
`commission_heavy_points.csv` lists the points that drive them.
