"""
Phase 1 (GEE): harmonise WorldCover 2021 and Esri 2021 to the 7-class legend, build the strata and
export pixel counts per basin for: each product, the strata, and the WC == Esri agreement layer.

Output (Google Drive -> data/raw/): class_pixel_counts.csv
Checks: classes absent from a basin, the size of stratum 7 in each basin and
the number of agreement pixels per class (the training sample needs TRAIN + TUNE points per class).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ee  # noqa: E402

import config as C  # noqa: E402
from lib import ee_layers as L  # noqa: E402

L.init()
wc, es = L.worldcover_h(), L.esri_h()
st = L.strata()
agree = wc.updateMask(wc.eq(es)).rename("agreement")
wc_raw, es_raw = L.worldcover_raw(), L.esri_raw()

tables = []
for basin in C.BASIN_NAMES:
    g = L.basin_geometry(basin)
    tables += [
        L.frequency_table(wc, "wc", g, basin, "wc"),
        L.frequency_table(es, "esri", g, basin, "esri"),
        L.frequency_table(st, "stratum", g, basin, "stratum"),
        L.frequency_table(agree, "agreement", g, basin, "agreement"),
        L.frequency_table(wc_raw, "wc_code", g, basin, "wc_raw_code"),     # shows WC 70/90/95/100 presence
        L.frequency_table(es_raw, "esri_code", g, basin, "esri_raw_code"),  # shows Esri 9/10 presence
    ]

fc = ee.FeatureCollection(tables).flatten()
L.export_table(fc, "class_pixel_counts", selectors=["basin", "layer", "class", "n_pixels"])
