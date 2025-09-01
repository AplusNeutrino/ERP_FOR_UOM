from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple

import os
import glob
import numpy as np
import pandas as pd
import rasterio
from scipy import stats 

from config import OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE, TARGET_EPSG
from geo_utils import read_vector, rasterize_mask, read_raster_to_template


def _pick_template() -> rasterio.io.DatasetReader:
    tifs = sorted(Path(OUT_DIR).glob("*.tif"))
    if not tifs:
        raise RuntimeError("No GeoTIFFs found in OUT_DIR. Build indicators first.")
    return rasterio.open(tifs[0])


def _load_masks(template_ds) -> Tuple[np.ndarray, np.ndarray]:
    boundary = read_vector(CITY_BOUNDARY_FILE, target_epsg=TARGET_EPSG)
    slums = read_vector(SLUMS_FILE, target_epsg=boundary.crs.to_epsg() if boundary.crs else None)

    # Align to template CRS
    tgt_epsg = template_ds.crs.to_epsg() if template_ds.crs else None
    if tgt_epsg:
        boundary = boundary.to_crs(epsg=tgt_epsg)
        slums = slums.to_crs(epsg=tgt_epsg)

    city_mask = rasterize_mask(boundary, template_ds)
    slum_mask = rasterize_mask(slums, template_ds)
    non_slum_mask = city_mask & (~slum_mask)
    return slum_mask, non_slum_mask


# sampling 

def sample_slum_non_from_raster(
    tif_path: str | Path,
    template_ds: rasterio.io.DatasetReader,
    slum_mask: np.ndarray,
    non_slum_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    arr = read_raster_to_template(str(tif_path), template_ds).astype("float32")
    slum_vals = arr[slum_mask]
    non_vals = arr[non_slum_mask]
    slum_vals = slum_vals[np.isfinite(slum_vals)]
    non_vals = non_vals[np.isfinite(non_vals)]
    return slum_vals, non_vals


# stats & effect sizes

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype("float64"); y = y.astype("float64")
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    # Pooled SD (unbiased, unequal n)
    nx, ny = len(x), len(y)
    sp2 = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2) if (nx + ny - 2) > 0 else np.nan
    if not np.isfinite(sp2) or sp2 <= 0:
        return np.nan
    return (mx - my) / np.sqrt(sp2)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:

    xy = np.concatenate([x, y])
    ranks = pd.Series(xy).rank(method="average").values
    rx = ranks[: len(x)]
    ry = ranks[len(x):]
    nx, ny = float(len(x)), float(len(y))
    delta = (np.sum(rx) / nx - (nx + ny + 1) / 2.0) / ny
    return float(delta)


def test_two_samples(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    n1, n2 = len(x), len(y)
    mean1, mean2 = float(np.mean(x)), float(np.mean(y))
    med1, med2 = float(np.median(x)), float(np.median(y))

    try:
        u_stat, u_p = stats.mannwhitneyu(x, y, alternative="two-sided")
        u_stat, u_p = float(u_stat), float(u_p)
    except Exception:
        u_stat, u_p = np.nan, np.nan

    try:
        t_stat, t_p = stats.ttest_ind(x, y, equal_var=False)
        t_stat, t_p = float(t_stat), float(t_p)
    except Exception:
        t_stat, t_p = np.nan, np.nan

    try:
        d = float(cohens_d(x, y))
    except Exception:
        d = np.nan
    try:
        cd = float(cliffs_delta(x, y))
    except Exception:
        cd = np.nan

    return {
        "n_slum": n1, "n_non": n2,
        "mean_slum": mean1, "mean_non": mean2,
        "median_slum": med1, "median_non": med2,
        "mannwhitney_u": u_stat, "mannwhitney_p": u_p,
        "welch_t": t_stat, "welch_p": t_p,
        "cohens_d": d, "cliffs_delta": cd,
        "delta_mean": mean_slum_minus_non(mean1, mean2),
    }


def mean_slum_minus_non(m1: float, m2: float) -> float:
    return float(m1 - m2) if (np.isfinite(m1) and np.isfinite(m2)) else np.nan


#batch runner 

def _default_indicator_list() -> List[Path]:

    names = [
        "LST_P95_hotseason.tif",
        "HeatwaveDays_P95.tif",
        "RR_Total_JJAS.tif",
        "RR_ExtremeDays_P99.tif",
        "RR_3DayMax_JJAS.tif",
        "PM25_index.tif",
        "CRI_grid.tif",
    ]
    paths = [Path(OUT_DIR) / n for n in names]
    return [p for p in paths if p.exists()]


def run_batch_tests(indicator_paths: List[Path] | None = None, csv_name: str = "Table_Significance_tests.csv") -> Path:
    if indicator_paths is None:
        indicator_paths = _default_indicator_list()
    if not indicator_paths:
        raise RuntimeError("No indicator rasters found for testing.")

    out_csv = Path(OUT_DIR) / csv_name
    with _pick_template() as tmpl:
        slum_mask, non_mask = _load_masks(tmpl)

        records = []
        for p in indicator_paths:
            slum_vals, non_vals = sample_slum_non_from_raster(p, tmpl, slum_mask, non_mask)
            if len(slum_vals) == 0 or len(non_vals) == 0:
                rec = {
                    "indicator": p.stem,
                    "n_slum": len(slum_vals), "n_non": len(non_vals),
                    "mean_slum": np.nan, "mean_non": np.nan,
                    "median_slum": np.nan, "median_non": np.nan,
                    "mannwhitney_u": np.nan, "mannwhitney_p": np.nan,
                    "welch_t": np.nan, "welch_p": np.nan,
                    "cohens_d": np.nan, "cliffs_delta": np.nan,
                    "delta_mean": np.nan,
                }
            else:
                stats_dict = test_two_samples(slum_vals, non_vals)
                stats_dict["indicator"] = p.stem
                rec = stats_dict
            records.append(rec)

    df = pd.DataFrame.from_records(records)
    df = df[
        [
            "indicator",
            "n_slum", "n_non",
            "mean_slum", "mean_non", "delta_mean",
            "median_slum", "median_non",
            "mannwhitney_u", "mannwhitney_p",
            "welch_t", "welch_p",
            "cohens_d", "cliffs_delta",
        ]
    ]
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv



def main():
    paths = _default_indicator_list()
    out = run_batch_tests(paths, csv_name="Table_Significance_tests.csv")
    print("Saved significance table:", out)


if __name__ == "__main__":
    main()
