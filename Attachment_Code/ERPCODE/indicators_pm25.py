from __future__ import annotations
from typing import List, Dict, Tuple

import os
import re
import glob
import numpy as np
import rasterio

from config import PM25_FOLDERS, HOTSEASON_MONTHS, MONSOON_MONTHS
from geo_utils import read_raster_to_template, normalize_0_100



def list_monthly_files(folders: List[str | "pathlib.Path"]) -> List[str]:
    files: List[str] = []
    for folder in folders:
        if folder and os.path.isdir(str(folder)):
            files.extend(glob.glob(os.path.join(str(folder), "*.tif")))
    files.sort()
    return files


def parse_year_month(fname: str) -> Tuple[int | None, int | None]:

    b = os.path.basename(fname)

    m = re.search(r"(\d{4})[.\-_](\d{2})", b)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return y, mo

    m = re.search(r"(\d{4})(\d{2})", b)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return y, mo

    return None, None



def build_pm25_indicators(
    monthly_files: List[str],
    template_ds: rasterio.io.DatasetReader,
    city_mask: np.ndarray,
) -> Dict[str, np.ndarray]:

    if not monthly_files:
        raise RuntimeError("No PM2.5 monthly files supplied.")

    recs: List[Tuple[int, int, str]] = []
    for p in monthly_files:
        y, mo = parse_year_month(p)
        if y is not None and mo is not None:
            recs.append((y, mo, p))
    if not recs:
        raise RuntimeError("No PM2.5 files with recognizable year-month in names.")
    recs.sort()

    arrays = []
    years, months = [], []
    for y, mo, p in recs:
        a = read_raster_to_template(p, template_ds).astype("float32")
        a[~city_mask] = np.nan
        arrays.append(a)
        years.append(y)
        months.append(mo)

    stack = np.stack(arrays, axis=0)  # float32
    years = np.asarray(years)
    months = np.asarray(months)

    annual_mean = np.nanmean(stack, axis=0).astype("float32")

    hot_mask = np.zeros_like(years, dtype=bool)
    for y, hot_list in HOTSEASON_MONTHS.items():
        hot_mask |= (years == y) & np.isin(months, hot_list)
    hot_mean = np.nanmean(stack[hot_mask], axis=0).astype("float32") if np.any(hot_mask) else np.full_like(annual_mean, np.nan, dtype="float32")

    jjas_mask = np.isin(months, MONSOON_MONTHS)
    monsoon_mean = np.nanmean(stack[jjas_mask], axis=0).astype("float32") if np.any(jjas_mask) else np.full_like(annual_mean, np.nan, dtype="float32")

    p95 = np.nanpercentile(stack, 95, axis=0).astype("float32")

    pm25_index = normalize_0_100(annual_mean, mask=city_mask, invert=False).astype("float32")

    return {
        "PM25_AnnualMean":    annual_mean,
        "PM25_HotSeasonMean": hot_mean,
        "PM25_MonsoonMean":   monsoon_mean,
        "PM25_P95":           p95,
        "PM25_index":         pm25_index,
    }
