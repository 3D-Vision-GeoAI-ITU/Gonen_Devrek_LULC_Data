"""Projection, spatial blocks, reference buffer and the tuning/training split."""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

import config as C

_TO_METRIC = Transformer.from_crs("EPSG:4326", C.PROC_CRS, always_xy=True)


def add_metric_xy(df, lon="longitude", lat="latitude"):
    x, y = _TO_METRIC.transform(df[lon].values, df[lat].values)
    return df.assign(x=x, y=y)


def add_blocks(df, size=None):
    size = size or C.BLOCK_SIZE_M
    bx = np.floor(df.x.values / size).astype(np.int64)
    by = np.floor(df.y.values / size).astype(np.int64)
    return df.assign(block=[f"{a}_{b}" for a, b in zip(bx, by)])


def distance_to_reference(df, ref):
    tree = cKDTree(ref[["x", "y"]].values)
    d, _ = tree.query(df[["x", "y"]].values, k=1)
    return d


def buffer_keep(df, ref):
    """True for points outside the class-specific buffer around every reference point."""
    d = distance_to_reference(df, ref)
    thr = df["label"].map(lambda c: C.BUFFER_BY_CLASS_M.get(int(c), C.BUFFER_DEFAULT_M)).values
    return d >= thr, d


def split_tuning_blocks(df):
    """
    Assign whole spatial blocks to the tuning set (C.TUNE_BLOCK_FRACTION of the blocks of each basin);
    tuning and training points therefore never share a block.
    """
    rng = np.random.default_rng(C.TUNE_SPLIT_SEED)
    is_tune = np.zeros(len(df), dtype=bool)
    for basin, g in df.groupby("basin"):
        blocks = np.array(sorted(g.block.unique()))
        k = max(1, int(round(len(blocks) * C.TUNE_BLOCK_FRACTION)))
        chosen = set(rng.choice(blocks, size=k, replace=False))
        is_tune[(df.basin == basin).values & df.block.isin(chosen).values] = True
    return is_tune


def subsample_per_class(df, n, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby(["basin", "label"]):
        take = min(n, len(g))
        parts.append(g.iloc[rng.choice(len(g), size=take, replace=False)])
    return pd.concat(parts).sort_index()
