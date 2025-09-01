from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import os
import glob
import numpy as np
import pandas as pd
import rasterio

from config import (
    OUT_DIR, DATA_DIR,
    CITY_BOUNDARY_FILE, SLUMS_FILE, TARGET_EPSG,
    LST_DAY_FOLDERS, CHIRPS_2023_DIR,
)
from geo_utils import read_vector, rasterize_mask, read_raster_to_template, save_geotiff
from zonal_area import zonal_stats_area
from indicators_heat import list_daily_files as list_lst_files, build_heat_indicators
from indicators_rain import list_daily_files as list_rain_files, build_rain_indicators



def _pick_template() -> rasterio.io.DatasetReader:

    # 1) CHIRPS
    cands = glob.glob(os.path.join(str(CHIRPS_2023_DIR), "*.tif"))
    if not cands and LST_DAY_FOLDERS:
        # 2) LST
        first = str(LST_DAY_FOLDERS[0])
        cands = glob.glob(os.path.join(first, "*.tif"))
    if not cands:
        raise RuntimeError("No template raster found. Ensure CHIRPS or LST GeoTIFFs exist.")
    return rasterio.open(cands[0])



def _load_masks(template_ds):
    boundary = read_vector(str(CITY_BOUNDARY_FILE), target_epsg=TARGET_EPSG)
    slums = read_vector(str(SLUMS_FILE), target_epsg=boundary.crs.to_epsg() if boundary.crs else None)
    if 'slum_id' not in slums.columns:
        slums['slum_id'] = np.arange(1, len(slums) + 1)

    tgt_epsg = template_ds.crs.to_epsg() if template_ds.crs else None
    if tgt_epsg:
        boundary = boundary.to_crs(epsg=tgt_epsg)
        slums = slums.to_crs(epsg=tgt_epsg)

    city_mask = rasterize_mask(boundary, template_ds)
    slum_mask = rasterize_mask(slums, template_ds)
    non_slum_mask = city_mask & (~slum_mask)

    return boundary, slums, city_mask, slum_mask, non_slum_mask



def _write_indicator_rasters(arrs: Dict[str, np.ndarray], template_ds):
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, arr in arrs.items():
        save_geotiff(Path(OUT_DIR) / f"{name}.tif", arr, template_ds)



def _polygon_table(slums_gdf, template_ds, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:

    frames = []
    for name, arr in arrays.items():
        df = zonal_stats_area(slums_gdf, template_ds, arr, id_col="slum_id")
        df = df.rename(columns={"mean": name})
        frames.append(df)
    out = frames[0]
    for df in frames[1:]:
        out = out.merge(df, on="slum_id", how="outer")
    return out


def _subset_means(slum_mask: np.ndarray, non_slum_mask: np.ndarray, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:

    rows = []
    for name, arr in arrays.items():
        s = float(np.nanmean(arr[slum_mask])) if np.any(slum_mask) else np.nan
        n = float(np.nanmean(arr[non_slum_mask])) if np.any(non_slum_mask) else np.nan
        rows.append({
            "indicator": name,
            "slum_mean": s,
            "non_slum_mean": n,
            "delta": (s - n) if (np.isfinite(s) and np.isfinite(n)) else np.nan
        })
    return pd.DataFrame(rows)



def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with _pick_template() as tmpl:
        boundary, slums, city_mask, slum_mask, non_slum_mask = _load_masks(tmpl)

        lst_files: List[str] = list_lst_files([str(p) for p in LST_DAY_FOLDERS])
        heat = build_heat_indicators(lst_files, tmpl, city_mask)
        _write_indicator_rasters(heat, tmpl)

        chirps_files: List[str] = list_rain_files(str(CHIRPS_2023_DIR))
        rain = build_rain_indicators(chirps_files, tmpl, city_mask)
        _write_indicator_rasters(rain, tmpl)

        poly_df = _polygon_table(slums, tmpl, {**heat, **rain})
        poly_path = Path(OUT_DIR) / "slum_polygon_heat_rain_indicators.csv"
        poly_df.to_csv(poly_path, index=False, encoding="utf-8-sig")

        subset_df = _subset_means(slum_mask, non_slum_mask, {**heat, **rain})
        subset_path = Path(OUT_DIR) / "slum_vs_non_slum_heat_rain.csv"
        subset_df.to_csv(subset_path, index=False, encoding="utf-8-sig")

        print("Saved rasters to:", OUT_DIR)
        print("Saved tables:")
        print(" -", poly_path)
        print(" -", subset_path)


if __name__ == "__main__":
    main()
