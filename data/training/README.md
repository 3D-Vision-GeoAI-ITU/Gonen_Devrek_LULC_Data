# Training and tuning samples

| File | Rows | Content |
|---|---|---|
| `rev1_train_main.csv` | 6,557 | Training samples of the main experiment (labels from pixels where WorldCover and Esri agree) |
| `rev1_tune_main.csv` | 1,554 | Tuning samples of the main experiment (whole spatial blocks, not used in cross-validation) |
| `rev1_train_wc_only.csv` | 7,000 | Training samples of the comparison experiment (labels from WorldCover only) |
| `rev1_tune_wc_only.csv` | 1,541 | Tuning samples of the comparison experiment |
| `rev1_buffer_report_main.csv`, `rev1_buffer_report_wc_only.csv` | | Candidates sampled, removed by the exclusion buffer around the reference points, and kept, by basin and class |

Columns: `sample_id`, `basin`, `label` (class code 1-7), `longitude`, `latitude` (WGS 84), `x`, `y` (EPSG:3035), `block` (spatial block), `dist_ref` (distance to the nearest reference point, m), followed by the 79 features.

Feature name prefixes: `gs_` whole period (May-October 2021), `spr_` May-June, `sum_` July-August, `aut_` September-October; each has 10 Sentinel-2 bands and 8 indices. The remaining columns are NDVI statistics (`ndvi_max`, `ndvi_min`, `ndvi_std`) and terrain attributes (`elev`, `slope`, `northness`, `eastness`).
