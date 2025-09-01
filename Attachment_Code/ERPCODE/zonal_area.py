from __future__ import annotations
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Polygon, MultiPolygon


def _cell_polygon(transform, row: int, col: int) -> Polygon:
    x0, y0 = transform * (col, row)
    x1, y1 = transform * (col + 1, row + 1)
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def area_weighted_mean_for_polygon(
    ds: rasterio.io.DatasetReader, arr: np.ndarray, poly: Polygon | MultiPolygon
) -> float:

    row_min, col_min = ~ds.transform * (poly.bounds[0], poly.bounds[3])
    row_max, col_max = ~ds.transform * (poly.bounds[2], poly.bounds[1])
    row_min, row_max = int(np.floor(min(row_min, row_max))), int(np.ceil(max(row_min, row_max)))
    col_min, col_max = int(np.floor(min(col_min, col_max))), int(np.ceil(max(col_min, col_max)))

    total_val, total_area = 0.0, 0.0
    cell_area = abs(ds.transform.a * ds.transform.e)

    for r in range(max(0, row_min), min(ds.height, row_max)):
        for c in range(max(0, col_min), min(ds.width, col_max)):
            geom = _cell_polygon(ds.transform, r, c)
            inter = poly.intersection(geom)
            if not inter.is_empty:
                w = inter.area / cell_area
                v = arr[r, c]
                if not np.isnan(v):
                    total_val += w * v
                    total_area += w
    return total_val / total_area if total_area > 0 else np.nan


def zonal_stats_area(
    gdf, ds: rasterio.io.DatasetReader, arr: np.ndarray, id_col: str = "slum_id"
) -> pd.DataFrame:

    results = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            results.append((row[id_col], np.nan))
            continue

        if isinstance(geom, Polygon):
            mean_val = area_weighted_mean_for_polygon(ds, arr, geom)
        elif isinstance(geom, MultiPolygon):
            vals, areas = [], []
            for part in geom.geoms:
                val = area_weighted_mean_for_polygon(ds, arr, part)
                if not np.isnan(val):
                    vals.append(val)
                    areas.append(part.area)
            mean_val = np.average(vals, weights=areas) if vals else np.nan
        else:
            mean_val = np.nan

        results.append((row[id_col], mean_val))

    return pd.DataFrame(results, columns=[id_col, "mean"])
