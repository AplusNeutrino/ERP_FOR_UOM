from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import os
import re
import glob
import numpy as np
import pandas as pd
import rasterio

from config import OUT_DIR, LST_DAY_FOLDERS, HOTSEASON_MONTHS
from geo_utils import read_raster_to_template, read_vector, rasterize_mask, save_geotiff

def _pick_template() -> rasterio.io.DatasetReader:
    tifs = sorted(Path(OUT_DIR).glob("*.tif"))
    if not tifs:
        for f in LST_DAY_FOLDERS:
            cands = sorted(Path(f).glob("*.tif"))
            if cands:
                return rasterio.open(cands[0])
        raise RuntimeError("No template raster found in OUT_DIR or LST_DAY_FOLDERS.")
    return rasterio.open(tifs[0])


def _group_by_month(files: List[str]) -> Dict[Tuple[int, int], List[str]]:
    def parse_ym(fname: str) -> Optional[Tuple[int, int]]:
        b = os.path.basename(fname)
        m = re.search(r"(\d{4})\.(\d{2})\.(\d{2})", b)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
            return (y, mo)
        m = re.search(r"(\d{4})(\d{2})(\d{2})", b)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
            return (y, mo)
        m = re.search(r"A(\d{4})(\d{3})", b, flags=re.IGNORECASE)
        if m:
            y, doy = int(m.group(1)), int(m.group(2))
            dt = pd.Timestamp(y, 1, 1) + pd.Timedelta(days=doy - 1)
            return (dt.year, dt.month)
        return None

    buckets: Dict[Tuple[int, int], List[str]] = {}
    for f in files:
        ym = parse_ym(f)
        if ym is None:
            continue
        buckets.setdefault(ym, []).append(f)
    for k in buckets:
        buckets[k] = sorted(buckets[k])
    return dict(sorted(buckets.items()))


def _list_all_daily_files(folders: List[Path | str]) -> List[str]:
    files: List[str] = []
    for folder in folders:
        files.extend(glob.glob(os.path.join(str(folder), "*.tif")))
    files.sort()
    return files



def build_monthly_composites(
    lst_daily_files: List[str],
    template_ds: rasterio.io.DatasetReader,
    city_mask: np.ndarray,
    min_valid_days_per_month: int = 6,
    remake_hotseason_p95: bool = True,
) -> None:

    os.makedirs(OUT_DIR, exist_ok=True)
    by_month = _group_by_month(lst_daily_files)
    monthly_medians = []   # (year, month, array)
    for (y, mo), paths in by_month.items():
        arrs = [read_raster_to_template(p, template_ds) for p in paths]
        stack = np.stack(arrs, axis=0).astype("float32")
        stack[:, ~city_mask] = np.nan

        med = np.nanmedian(stack, axis=0).astype("float32")
        valid = np.sum(~np.isnan(stack), axis=0).astype("float32")

        ym = f"{y:04d}-{mo:02d}"
        save_geotiff(Path(OUT_DIR) / f"LST_median_{ym}.tif", med, template_ds)
        save_geotiff(Path(OUT_DIR) / f"LST_validDays_{ym}.tif", valid, template_ds)

        if int(np.nanmedian(valid[city_mask])) >= min_valid_days_per_month:
            monthly_medians.append((y, mo, med))
        else:
            monthly_medians.append((y, mo, np.full_like(med, np.nan, dtype="float32")))

    if remake_hotseason_p95 and monthly_medians:
        hs_arrays = []
        for (y, mo, med) in monthly_medians:
            hot_list = HOTSEASON_MONTHS.get(y, [])
            if mo in hot_list:
                hs_arrays.append(med)
        if hs_arrays:
            hs_stack = np.stack(hs_arrays, axis=0).astype("float32")
            hs_stack[:, ~city_mask] = np.nan
            p95_monthly = np.nanpercentile(hs_stack, 95, axis=0).astype("float32")
            save_geotiff(Path(OUT_DIR) / "LST_P95_hotseason_fromMonthly.tif", p95_monthly, template_ds)



def main():
    with _pick_template() as tmpl:
        city_mask = np.full((tmpl.height, tmpl.width), True, dtype=bool)
        files = _list_all_daily_files(LST_DAY_FOLDERS)
        build_monthly_composites(files, tmpl, city_mask, min_valid_days_per_month=6, remake_hotseason_p95=True)
        print("Monthly composites saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
