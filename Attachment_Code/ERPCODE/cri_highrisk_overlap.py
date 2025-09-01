from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple

import os
import numpy as np
import pandas as pd
import rasterio

from config import OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE, TARGET_EPSG
from geo_utils import read_vector, rasterize_mask, read_raster_to_template, save_geotiff



def _pick_cri_template() -> rasterio.io.DatasetReader:
    p = Path(OUT_DIR) / "CRI_grid.tif"
    if not p.exists():
        raise RuntimeError("CRI_grid.tif not found in OUT_DIR. Run compose_cri.py first.")
    return rasterio.open(p)


def _load_masks(template_ds) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    boundary = read_vector(CITY_BOUNDARY_FILE, target_epsg=TARGET_EPSG)
    slums = read_vector(SLUMS_FILE, target_epsg=boundary.crs.to_epsg() if boundary.crs else None)

    tgt_epsg = template_ds.crs.to_epsg() if template_ds.crs else None
    if tgt_epsg:
        boundary = boundary.to_crs(epsg=tgt_epsg)
        slums = slums.to_crs(epsg=tgt_epsg)

    city_mask = rasterize_mask(boundary, template_ds)
    slum_mask = rasterize_mask(slums, template_ds)
    non_slum_mask = city_mask & (~slum_mask)
    return city_mask, slum_mask, non_slum_mask


def _pixel_area_m2(ds: rasterio.io.DatasetReader) -> float:
    return abs(ds.transform.a * ds.transform.e)


def _binary_from_threshold(arr: np.ndarray, mask: np.ndarray, thr: float) -> np.ndarray:
    out = np.zeros_like(arr, dtype="uint8")
    valid = mask & np.isfinite(arr)
    out[valid & (arr >= thr)] = 1
    return out


def _coverage_table(
    level_name: str,
    bin_map: np.ndarray,
    city_mask: np.ndarray,
    slum_mask: np.ndarray,
    non_slum_mask: np.ndarray,
    pix_area_m2: float,
) -> pd.DataFrame:
    city_total = int(city_mask.sum())
    slum_total = int(slum_mask.sum())
    non_total  = int(non_slum_mask.sum())

    city_hr = int((bin_map & city_mask).sum())
    slum_hr = int((bin_map & slum_mask).sum())
    non_hr  = int((bin_map & non_slum_mask).sum())

    to_km2 = 1.0e-6
    city_total_km2 = city_total * pix_area_m2 * to_km2
    slum_total_km2 = slum_total * pix_area_m2 * to_km2
    non_total_km2  = non_total  * pix_area_m2 * to_km2

    city_hr_km2 = city_hr * pix_area_m2 * to_km2
    slum_hr_km2 = slum_hr * pix_area_m2 * to_km2
    non_hr_km2  = non_hr  * pix_area_m2 * to_km2

    pct = lambda num, den: (100.0 * num / den) if den > 0 else np.nan
    rows = [
        {
            "risk_level": level_name,
            "zone": "city",
            "area_km2": city_hr_km2,
            "zone_total_km2": city_total_km2,
            "share_pct_of_zone": pct(city_hr_km2, city_total_km2),
        },
        {
            "risk_level": level_name,
            "zone": "slum",
            "area_km2": slum_hr_km2,
            "zone_total_km2": slum_total_km2,
            "share_pct_of_zone": pct(slum_hr_km2, slum_total_km2),
        },
        {
            "risk_level": level_name,
            "zone": "non_slum",
            "area_km2": non_hr_km2,
            "zone_total_km2": non_total_km2,
            "share_pct_of_zone": pct(non_hr_km2, non_total_km2),
        },
    ]
    return pd.DataFrame(rows)



def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with _pick_cri_template() as tmpl:
        cri = read_raster_to_template(Path(OUT_DIR) / "CRI_grid.tif", tmpl).astype("float32")
        city_mask, slum_mask, non_slum_mask = _load_masks(tmpl)
        pix_area = _pixel_area_m2(tmpl)

        city_vals = cri[city_mask & np.isfinite(cri)]
        if city_vals.size == 0:
            raise RuntimeError("No valid CRI pixels inside city mask.")
        thr_p90 = float(np.percentile(city_vals, 90))
        thr_p95 = float(np.percentile(city_vals, 95))

        bin90 = _binary_from_threshold(cri, city_mask, thr_p90)
        bin95 = _binary_from_threshold(cri, city_mask, thr_p95)

        profile = tmpl.profile.copy()
        profile.update(dtype="uint8", count=1, nodata=0)
        with rasterio.open(Path(OUT_DIR) / "CRI_highrisk_P90.tif", "w", **profile) as dst:
            dst.write(bin90.astype("uint8"), 1)
        with rasterio.open(Path(OUT_DIR) / "CRI_highrisk_P95.tif", "w", **profile) as dst:
            dst.write(bin95.astype("uint8"), 1)

        cov90 = _coverage_table("P90", bin90.astype(bool), city_mask, slum_mask, non_slum_mask, pix_area)
        cov95 = _coverage_table("P95", bin95.astype(bool), city_mask, slum_mask, non_slum_mask, pix_area)
        coverage = pd.concat([cov90, cov95], ignore_index=True)

        cov_csv = Path(OUT_DIR) / "CRI_highrisk_coverage_stats.csv"
        coverage.to_csv(cov_csv, index=False, encoding="utf-8-sig")

        def _row(df: pd.DataFrame, level: str, zone: str, field: str) -> float:
            val = df[(df["risk_level"] == level) & (df["zone"] == zone)][field]
            return float(val.iloc[0]) if not val.empty else np.nan

        overlap_rows = []
        for level in ["P90", "P95"]:
            overlap_rows.append({
                "risk_level": level,
                "slum_highrisk_area_km2": _row(coverage, level, "slum", "area_km2"),
                "slum_highrisk_share_pct_of_slum": _row(coverage, level, "slum", "share_pct_of_zone"),
                "city_highrisk_area_km2": _row(coverage, level, "city", "area_km2"),
                "city_highrisk_share_pct_of_city": _row(coverage, level, "city", "share_pct_of_zone"),
                "non_slum_highrisk_area_km2": _row(coverage, level, "non_slum", "area_km2"),
                "non_slum_highrisk_share_pct_of_non": _row(coverage, level, "non_slum", "share_pct_of_zone"),
            })
        overlap_df = pd.DataFrame(overlap_rows)
        overlap_csv = Path(OUT_DIR) / "Table_5-x_CRI_highrisk_overlap.csv"
        overlap_df.to_csv(overlap_csv, index=False, encoding="utf-8-sig")

        print("Saved high-risk rasters to:", OUT_DIR)
        print(" - CRI_highrisk_P90.tif")
        print(" - CRI_highrisk_P95.tif")
        print("Saved tables:")
        print(" -", cov_csv)
        print(" -", overlap_csv)


if __name__ == "__main__":
    main()
