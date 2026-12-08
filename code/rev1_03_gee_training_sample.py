"""
Phase 3-4 (GEE): sample training/tuning candidates from pixels where WorldCover and Esri agree
(C.LABEL_SOURCE = "agreement") with the full feature stack, and optionally export feature rasters for
the figure subsets. The buffer, the tuning/training split and the final sizes are applied in 04.

Output: Drive -> data/raw/training_raw_<label_source>_<basin>.csv
        Drive -> features_<subset>.tif (optional, band order = data/interim/<run>/features_manifest.json)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ee  # noqa: E402

import config as C  # noqa: E402
from lib import ee_layers as L  # noqa: E402
from lib.features import feature_names  # noqa: E402
from lib.io import ensure_dirs, write_json  # noqa: E402

ensure_dirs()
names = feature_names()
write_json(C.DATA_INT / "rev1_features_manifest.json", {"features": names})

L.init()
PROJ = ee.Projection(C.PROC_CRS)
label = L.training_label()
lonlat = ee.Image.pixelLonLat()
n_per_class = math.ceil((C.TRAIN_PER_CLASS + C.TUNE_PER_CLASS) * C.OVERSAMPLE)

for i, basin in enumerate(C.BASIN_NAMES):
    g = L.basin_geometry(basin)
    img = label.addBands(lonlat).addBands(L.build_features(g))
    pts = img.stratifiedSample(
        numPoints=0, classBand="label", region=g, scale=C.SCALE, projection=PROJ,
        seed=C.SAMPLE_SEED + i, classValues=C.CLASS_IDS, classPoints=[n_per_class] * len(C.CLASS_IDS),
        dropNulls=True, tileScale=16, geometries=False).map(lambda f: f.set("basin", basin))
    L.export_table(pts, f"training_raw_{C.LABEL_SOURCE}_{basin}",
                   selectors=["label", "basin", "longitude", "latitude"] + names)

for name, (xmin, ymin, xmax, ymax) in C.FIGURE_SUBSETS.items():
    rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax])
    task = ee.batch.Export.image.toDrive(
        image=L.build_features(rect).select(names), description=f"rev1_features_{name}", folder=C.DRIVE_FOLDER,
        fileNamePrefix=f"rev1_features_{name}", region=rect, scale=C.SCALE, crs=C.PROC_CRS, maxPixels=1e13)
    task.start()
    print(f"started export: rev1_features_{name}")
