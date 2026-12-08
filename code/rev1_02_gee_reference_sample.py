"""
Phase 2a (GEE): draw the new reference sample (840 points; 60 per basin x stratum, redistributed within a
basin where a stratum is absent) by stratified random sampling on the strata layer, and extract at the
points (i) the WorldCover/Esri source codes and (ii) the feature stack.

Input : data/raw/class_pixel_counts.csv            (from rev1_01_gee_maps_strata.py)
Output: data/raw/reference_allocation.csv           (local)
        Drive -> data/raw/reference_points_full_<basin>.csv   (contains map codes: handled as sealed by 04)
        Drive -> data/raw/reference_features_<basin>.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ee  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from lib import ee_layers as L  # noqa: E402
from lib.features import feature_names  # noqa: E402
from lib.sampling import allocate  # noqa: E402

counts = pd.read_csv(C.DATA_RAW / "rev1_class_pixel_counts.csv")
counts = counts[counts.layer == "stratum"].rename(columns={"class": "stratum"})
alloc = allocate(counts)
alloc.to_csv(C.DATA_RAW / "rev1_reference_allocation.csv", index=False)
print(alloc.pivot(index="stratum", columns="basin", values="n_h"))
print("total points:", alloc.n_h.sum())

L.init()
PROJ = ee.Projection(C.PROC_CRS)
st = L.strata()
lonlat = ee.Image.pixelLonLat()
codes = L.worldcover_raw().unmask(0).addBands(L.esri_raw().unmask(0))
names = feature_names()

for i, basin in enumerate(C.BASIN_NAMES):
    g = L.basin_geometry(basin)
    a = alloc[(alloc.basin == basin) & (alloc.n_h > 0)]
    pts = st.addBands(lonlat).stratifiedSample(
        numPoints=0, classBand="stratum", region=g, scale=C.SCALE, projection=PROJ,
        seed=C.REF_SEED + i, classValues=[int(v) for v in a.stratum], classPoints=[int(v) for v in a.n_h],
        dropNulls=True, tileScale=C.TILE_SCALE, geometries=True)
    pts = L.add_sequential_id(pts, "rid", C.REF_SEED + 100 + i).map(lambda f: f.set("basin", basin))

    full = codes.sampleRegions(collection=pts, properties=["rid", "basin", "stratum", "longitude", "latitude"],
                               scale=C.SCALE, projection=PROJ, tileScale=C.TILE_SCALE)
    L.export_table(full, f"reference_points_full_{basin}",
                   selectors=["rid", "basin", "stratum", "longitude", "latitude", "wc_code", "esri_code"])

    feats = L.build_features(g).sampleRegions(collection=pts, properties=["rid", "basin"], scale=C.SCALE,
                                              projection=PROJ, tileScale=C.TILE_SCALE)
    L.export_table(feats, f"reference_features_{basin}", selectors=["rid", "basin"] + names)
