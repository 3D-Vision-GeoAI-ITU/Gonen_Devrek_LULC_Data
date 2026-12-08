# Data and code: land cover mapping in the Devrek and Gönen basins

This repository contains the reference data, training samples, code and result tables of the study

> *Bridging Global and Local Land Cover Mapping: Multi-Temporal Sentinel-2 Classification, Cross-Basin Transferability and Explainability in North-Western Türkiye*.

All files carry the prefix `rev1_`.

## Contents

| Folder | Content |
|---|---|
| `data/reference/` | The 840 independent reference points (420 per basin): sampling design, strata, product classes and final labels |
| `data/training/` | Training and tuning samples (79 features and labels) and the report of the exclusion buffer |
| `code/` | Google Earth Engine and Python scripts of the experiment, numbered in the order they run; all settings in `config.py` |
| `results/rev1_main/` | Result files of the main experiment (training labels from pixels where WorldCover and Esri agree) |
| `results/rev1_wc_only/` | Result files of the comparison experiment (training labels from WorldCover only) |

## Reference data (`data/reference/`)

| File | Content |
|---|---|
| `rev1_reference_design.csv` | 840 points: identifier, basin, stratum, coordinates (WGS 84 and EPSG:3035), WorldCover and Esri class codes and their harmonized classes |
| `rev1_reference_labels_final.csv` | Final label of each point (classes 1-7), rice flag, image source and coordinates |
| `rev1_strata_Nh.csv` | Number of 10 m pixels in each of the 14 strata (basin x stratum) |
| `rev1_class_pixel_counts.csv` | Pixel counts of the product classes and of the agreement pixels per basin |

Class codes: 1 Tree cover, 2 Grassland/shrubland, 3 Cropland, 4 Built-up, 5 Bare/sparse vegetation, 6 Permanent water, 7 Flooded vegetation.

Facts about the label file as deposited: no point is flagged as rice (`rice_flag` is 0 for all 840 points); the columns `confidence`, `image_date` and `note` are empty; `image_source` is "Google Satellite; Sentinel-2 2021 seasonal composites" for all points.

## Training data (`data/training/`)

| File | Rows | Content |
|---|---|---|
| `rev1_train_main.csv`, `rev1_tune_main.csv` | 6,557 / 1,554 | Training and tuning samples of the main experiment |
| `rev1_train_wc_only.csv`, `rev1_tune_wc_only.csv` | 7,000 / 1,541 | Training and tuning samples of the comparison experiment |

Column descriptions are in `data/training/README.md`.

## Result files (`results/rev1_main/`)

| Folder | Content |
|---|---|
| `lock/` | Predictions of all models at the reference points and the hash file written before the reference labels were joined |
| `params/` | Selected hyperparameters for every algorithm, feature scenario and training condition |
| `predictions/` | Predictions at the reference points |
| `tables/` | Accuracy summaries, class-wise accuracies, error matrices (counts and area proportions, per basin and combined), paired tests, cross-validation scores and tests |
| `shap/` | SHAP importances per run, feature and class; group importances; stability measures; the explanation sample (994 samples) |

## Random seeds (`code/config.py`)

| Purpose | Seed |
|---|---|
| Reference sample | 2026 |
| Subsample for the second interpreter | 2028 |
| Training candidates | 2027 |
| Tuning/training block split | 2029 |
| Hyperparameter search | 7 |
| Spatial block cross-validation (3 repetitions) | 11, 23, 37 |
| SHAP explanation sample | 99 |
| Bootstrap | 4242 |

## Running the code

1. Install the packages in `code/requirements.txt`.
2. In `code/config.py`, replace `your-ee-project` with your own Google Earth Engine project and provide the two basin boundaries (HydroSHEDS) as assets with the names given there.
3. Run the scripts in numerical order (`rev1_01` to `rev1_11`); `code/README.md` lists the input and output of each step. Steps 01-03 run in Google Earth Engine, the others locally.
4. `rev1_08b_shap_994.py` is the SHAP step with the explanation sample used in the manuscript (71 samples per basin and class).
5. `rev1_12_predict_subset.py` and `rev1_14_predict_subset_cross.py` classify the feature rasters of the full basins (in-domain and cross-basin models).

Software versions used for the reported results: Python 3.12.16, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, NumPy 2.5.4, pandas 3.1.1, rasterio 1.5.2, SHAP 0.54.1.

## Not included

- Raw Google Earth Engine exports, feature rasters, fitted model files and classified maps of the full basins (file size).
- Sentinel-2, Copernicus GLO-30, ESA WorldCover 2021 and Esri 2021 data, which are available from their providers.

## Licence and citation

To be completed by the authors.
