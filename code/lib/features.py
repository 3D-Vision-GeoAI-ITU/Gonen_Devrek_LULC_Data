"""Feature names, feature groups and scenario column lists (shared by GEE and Python steps)."""
import config as C


def feature_names():
    """Band names of the feature stack, in the order built by lib/ee_layers.build_features."""
    names = [f"gs_{b}" for b in C.S2_BANDS] + [f"gs_{i}" for i in C.INDICES]
    for s in C.SEASONS:
        names += [f"{s}_{b}" for b in C.S2_BANDS] + [f"{s}_{i}" for i in C.INDICES]
    names += [f"ndvi_{k}" for k in C.NDVI_STATS]
    names += list(C.TERRAIN)
    return names


def feature_groups(names):
    """Assign every feature to one group used by the scenarios and by group SHAP."""
    seasons = tuple(f"{s}_" for s in C.SEASONS)
    g = {k: [] for k in ["gs_bands", "gs_idx", "season_bands", "season_idx", "ndvi_stats", "terrain"]}
    for n in names:
        if n.startswith("gs_"):
            g["gs_bands" if n[3:] in C.S2_BANDS else "gs_idx"].append(n)
        elif n.startswith(seasons):
            suffix = n.split("_", 1)[1]
            g["season_bands" if suffix in C.S2_BANDS else "season_idx"].append(n)
        elif n.startswith("ndvi_"):
            g["ndvi_stats"].append(n)
        elif n in C.TERRAIN:
            g["terrain"].append(n)
        else:
            raise ValueError(f"feature {n} has no group")
    return g


def shap_groups(names):
    """Finer groups for group SHAP: S2 bands and indices per season, NDVI statistics, terrain."""
    out = {}
    for n in names:
        if n in C.TERRAIN:
            key = "terrain"
        elif n.startswith("ndvi_"):
            key = "ndvi_stats"
        else:
            period, rest = n.split("_", 1)
            kind = "bands" if rest in C.S2_BANDS else "indices"
            key = f"{period}_{kind}"
        out.setdefault(key, []).append(n)
    return out


def scenario_columns(scenario, available):
    """Columns of a scenario, restricted to features kept after the correlation filter."""
    groups = feature_groups(feature_names())
    cols = [c for grp in C.SCENARIOS[scenario] for c in groups[grp]]
    return [c for c in cols if c in set(available)]
