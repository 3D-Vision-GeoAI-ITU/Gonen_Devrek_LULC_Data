"""Earth Engine layers: harmonised maps, strata, agreement labels and the feature stack."""
import ee

import config as C
from lib.features import feature_names


def init():
    try:
        ee.Initialize(project=C.EE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=C.EE_PROJECT)


def basin_geometry(name):
    return ee.FeatureCollection(C.BASINS[name]).geometry()


# ---------------------------------------------------------------- maps
def worldcover_raw():
    return ee.ImageCollection(C.WORLDCOVER_ID).first().select("Map").rename("wc_code")


def esri_raw():
    y = C.ESRI_YEAR
    col = ee.ImageCollection(C.ESRI_ID).filterDate(f"{y}-01-01", f"{y + 1}-01-01")
    return col.mosaic().select(C.ESRI_BAND).rename("esri_code")


def _remap(img, table, name):
    keys = list(table.keys())
    return img.remap(keys, [table[k] for k in keys]).rename(name)   # unmapped codes become masked


def worldcover_h():
    return _remap(worldcover_raw(), C.WC_TO_H, "wc")


def esri_h():
    return _remap(esri_raw(), C.ESRI_TO_H, "esri")


def strata():
    """Stratum 7 = WorldCover 90 OR Esri 4; strata 1-6 = WorldCover class outside that area."""
    wc, es = worldcover_h(), esri_h()
    fv_any = wc.eq(C.FV).unmask(0).Or(es.eq(C.FV).unmask(0))
    return wc.unmask(0).where(fv_any, C.FV).selfMask().rename("stratum")


def training_label():
    wc = worldcover_h()
    if C.LABEL_SOURCE == "agreement":
        return wc.updateMask(wc.eq(esri_h())).rename("label")
    if C.LABEL_SOURCE == "worldcover":
        return wc.rename("label")
    raise ValueError(C.LABEL_SOURCE)


# ---------------------------------------------------------------- features
def _s2(geom, start, end):
    cs = ee.ImageCollection(C.CSPLUS_ID)

    def prep(im):
        clear = im.select(C.CS_BAND).gte(C.CS_THRESHOLD)
        out = im.select(C.S2_BANDS).updateMask(clear).divide(10000)
        return out.copyProperties(im, ["system:time_start"])

    return (ee.ImageCollection(C.S2_ID).filterBounds(geom).filterDate(start, end)
            .linkCollection(cs, [C.CS_BAND]).map(prep))


def _indices(img):
    nd = lambda a, b: img.normalizedDifference([a, b])
    bsi = img.expression("((s + r) - (n + b)) / ((s + r) + (n + b))",
                         {"s": img.select("B11"), "r": img.select("B4"),
                          "n": img.select("B8"), "b": img.select("B2")})
    nrb = {"n": img.select("B8"), "r": img.select("B4"), "b": img.select("B2")}
    evi = img.expression("2.5 * (n - r) / (n + 6 * r - 7.5 * b + 1)", nrb)
    savi = img.expression("1.5 * (n - r) / (n + r + 0.5)", nrb)
    table = {"ndvi": nd("B8", "B4"), "evi": evi, "savi": savi, "ndwi": nd("B3", "B8"),
             "mndwi": nd("B3", "B11"), "ndbi": nd("B11", "B8"), "ndmi": nd("B8", "B11"),
             "ndre": nd("B8A", "B5"), "bsi": bsi}
    return ee.Image.cat([table[i].rename(i) for i in C.INDICES])


def _composite(geom, start, end, prefix):
    med = _s2(geom, start, end).median()
    img = med.addBands(_indices(med))
    return img.rename([f"{prefix}_{b}" for b in C.S2_BANDS] + [f"{prefix}_{i}" for i in C.INDICES])


def _ndvi_stats(geom):
    ndvi = _s2(geom, C.S2_START, C.S2_END).map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("ndvi"))
    red = (ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
           .combine(ee.Reducer.minMax(), sharedInputs=True)
           .combine(ee.Reducer.percentile([10, 90]), sharedInputs=True))
    s = ndvi.reduce(red)
    order = {"mean": "ndvi_mean", "std": "ndvi_stdDev", "min": "ndvi_min", "max": "ndvi_max",
             "p10": "ndvi_p10", "p90": "ndvi_p90"}
    return s.select([order[k] for k in C.NDVI_STATS], [f"ndvi_{k}" for k in C.NDVI_STATS])


def _terrain():
    col = ee.ImageCollection(C.DEM_ID).select("DEM")
    dem = col.mosaic().setDefaultProjection(col.first().projection())
    slope = ee.Terrain.slope(dem)
    aspect = ee.Terrain.aspect(dem).multiply(3.141592653589793 / 180)
    table = {"elev": dem, "slope": slope, "northness": aspect.cos(), "eastness": aspect.sin()}
    return ee.Image.cat([table[t].rename(t) for t in C.TERRAIN])


def build_features(geom):
    """Feature stack with band names = lib.features.feature_names(), unmasked to C.NODATA."""
    parts = [_composite(geom, C.S2_START, C.S2_END, "gs")]
    parts += [_composite(geom, a, b, s) for s, (a, b) in C.SEASONS.items()]
    parts += [_ndvi_stats(geom), _terrain()]
    img = ee.Image.cat(parts).toFloat()
    names = feature_names()
    return img.select(names).unmask(C.NODATA).clip(geom)


# ---------------------------------------------------------------- helpers
def add_sequential_id(fc, prop, seed):
    """Shuffle (so the order reveals nothing about the stratum) and number features 1..n."""
    fc = fc.randomColumn("_r", seed).sort("_r")
    n = fc.size()
    lst = fc.toList(n)
    seq = ee.List.sequence(0, n.subtract(1))
    return ee.FeatureCollection(seq.map(lambda i: ee.Feature(lst.get(i)).set(prop, ee.Number(i).add(1))))


def frequency_table(img, band, geom, basin, layer):
    hist = ee.Dictionary(img.select(band).reduceRegion(
        reducer=ee.Reducer.frequencyHistogram().unweighted(), geometry=geom,
        crs=C.PROC_CRS, scale=C.SCALE, maxPixels=1e13, tileScale=C.TILE_SCALE).get(band))
    return ee.FeatureCollection(hist.keys().remove("null").map(lambda k: ee.Feature(None, {
        "basin": basin, "layer": layer, "class": ee.Number.parse(k), "n_pixels": hist.get(k)})))


def export_table(fc, name, selectors=None):
    name = "rev1_" + name
    task = ee.batch.Export.table.toDrive(collection=fc, description=name, folder=C.DRIVE_FOLDER,
                                         fileNamePrefix=name, fileFormat="CSV", selectors=selectors)
    task.start()
    print(f"started export: {name}")
    return task
