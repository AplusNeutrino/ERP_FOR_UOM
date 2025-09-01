from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import os
import glob
import numpy as np
import pandas as pd
import rasterio

from config import (
    OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE, TARGET_EPSG,
    PM25_FOLDERS,
)
from geo_utils import read_vector, rasterize_mask, read_raster_to_template, save_geotiff
from zonal_area import zonal_stats_area
from indicators_pm25 import list_monthly_files, build_pm25_indicators


# ---------------------------- template & masks ----------------------------

def _pick_template() -> rasterio.io.DatasetReader:

    # 1) OUT_DIR
    cands = glob.glob(os.path.join(str(OUT_DIR), "*.tif"))
    if not cands and PM25_FOLDERS:
        # 2) PM2.5 monthly
        first = str(PM25_FOLDERS[0])
        cands = glob.glob(os.path.join(first, "*.tif"))
    if not cands:
        raise RuntimeError("No template raster found. Ensure OUT_DIR or PM25_FOLDERS contain GeoTIFFs.")
    return rasterio.open(cands[0])


def _load_masks(template_ds):
    boundary = read_vector(str(CITY_BOUNDARY_FILE), target_epsg=TARGET_EPSG)
    slums = read_vector(str(SLUMS_FILE), target_epsg=boundary.crs.to_epsg() if boundary.crs else None)
    if "slum_id" not in slums.columns:
        slums["slum_id"] = np.arange(1, len(slums) + 1)

    tgt_epsg = template_ds.crs.to_epsg() if template_ds.crs else None
    if tgt_epsg:
        boundary = boundary.to_crs(epsg=tgt_epsg)
        slums = slums.to_crs(epsg=tgt_epsg)

    city_mask = rasterize_mask(boundary, template_ds)
    slum_mask = rasterize_mask(slums, template_ds)
    non_slum_mask = city_mask & (~slum_mask)
    return boundary, slums, city_mask, slum_mask, non_slum_mask


def _write_indicator_rasters(arrs: Dict[str, np.ndarray], template_ds):
    """Write PM2.5 indicator arrays to OUT_DIR with fixed names."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, arr in arrs.items():
        save_geotiff(Path(OUT_DIR) / f"{name}.tif", arr, template_ds)



def _polygon_table_pm25(slums_gdf, template_ds, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:

    keys = [k for k in ["PM25_index", "PM25_AnnualMean"] if k in arrays]
    frames = []
    for k in keys:
        df = zonal_stats_area(slums_gdf, template_ds, arrays[k], id_col="slum_id").rename(columns={"mean": k})
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["slum_id"])
    out = frames[0]
    for df in frames[1:]:
        out = out.merge(df, on="slum_id", how="outer")
    return out


def _subset_means_pm25(slum_mask: np.ndarray, non_slum_mask: np.ndarray, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:

    rows = []
    for name in ["PM25_index", "PM25_AnnualMean"]:
        if name not in arrays:
            continue
        arr = arrays[name]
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

        monthly_files: List[str] = list_monthly_files([str(p) for p in PM25_FOLDERS])
        if not monthly_files:
            raise RuntimeError("No PM2.5 monthly GeoTIFFs found in PM25_FOLDERS.")

        pm25 = build_pm25_indicators(monthly_files, tmpl, city_mask)

        _write_indicator_rasters(pm25, tmpl)

        poly_df = _polygon_table_pm25(slums, tmpl, pm25)
        poly_csv = Path(OUT_DIR) / "slum_polygon_pm25_indicators.csv"
        poly_df.to_csv(poly_csv, index=False, encoding="utf-8-sig")

        subset_df = _subset_means_pm25(slum_mask, non_slum_mask, pm25)
        subset_csv = Path(OUT_DIR) / "slum_vs_non_slum_PM25.csv"
        subset_df.to_csv(subset_csv, index=False, encoding="utf-8-sig")

        print("Saved rasters to:", OUT_DIR)
        print("Saved tables:")
        print(" -", poly_csv)
        print(" -", subset_csv)


if __name__ == "__main__":
    main()
