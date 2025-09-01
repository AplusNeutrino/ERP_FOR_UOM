from __future__ import annotations
from typing import List, Dict, Optional

import os
import re
import glob
import numpy as np
import pandas as pd
import rasterio

from config import MONSOON_MONTHS, RAIN_EXTREME_P
from geo_utils import read_raster_to_template, normalize_0_100



def list_daily_files(folder: str | "pathlib.Path") -> List[str]:
    """Collect all *.tif under folder, sorted by name."""
    files = glob.glob(os.path.join(str(folder), "*.tif"))
    files.sort()
    return files


def parse_date_from_filename(fname: str) -> Optional[pd.Timestamp]:

    b = os.path.basename(fname)

    m = re.search(r"(\d{4})\.(\d{2})\.(\d{2})", b)
    if m:
        y, mo, d = map(int, m.groups())
        return pd.Timestamp(y, mo, d)

    m = re.search(r"(\d{4})(\d{2})(\d{2})", b)
    if m:
        y, mo, d = map(int, m.groups())
        try:
            return pd.Timestamp(y, mo, d)
        except Exception:
            return None

    m = re.search(r"A(\d{4})(\d{3})", b, flags=re.IGNORECASE)
    if m:
        y, doy = int(m.group(1)), int(m.group(2))
        return pd.Timestamp(y, 1, 1) + pd.Timedelta(days=doy - 1)

    return None



def _filter_jjas(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["date"].dt.month.isin(MONSOON_MONTHS)].copy()


def build_rain_indicators(
    chirps_daily_files: List[str],
    template_ds: rasterio.io.DatasetReader,
    city_mask: np.ndarray,
) -> Dict[str, np.ndarray]:

    recs = []
    for f in chirps_daily_files:
        t = parse_date_from_filename(f)
        if t is not None:
            recs.append((t, f))
    if not recs:
        raise RuntimeError("No CHIRPS files with recognizable dates.")

    df = pd.DataFrame(recs, columns=["date", "path"]).sort_values("date")
    df = _filter_jjas(df)
    if df.empty:
        raise RuntimeError("No CHIRPS files found for monsoon months (JJAS).")

    arrays = [read_raster_to_template(p, template_ds) for p in df["path"].tolist()]
    stack = np.stack(arrays, axis=0).astype("float32")
    stack[:, ~city_mask] = np.nan

    rr_total = np.nansum(stack, axis=0)

    p99 = np.nanpercentile(stack, RAIN_EXTREME_P, axis=0)
    extreme_days = np.sum(stack > p99, axis=0).astype("float32")

    T = stack.shape[0]
    if T >= 3:
        s0 = stack[0:T-2]
        s1 = stack[1:T-1]
        s2 = stack[2:T]
        roll3 = s0 + s1 + s2  # shape [(T-2), H, W]
        roll_max = np.nanmax(roll3, axis=0).astype("float32")
    else:
        roll_max = np.full(rr_total.shape, np.nan, dtype="float32")

    rr_total_n     = normalize_0_100(rr_total,     mask=city_mask, invert=False)
    extreme_days_n = normalize_0_100(extreme_days, mask=city_mask, invert=False)
    rollmax_n      = normalize_0_100(roll_max,     mask=city_mask, invert=False)

    return {
        "RR_Total_JJAS":      rr_total_n.astype("float32"),
        "RR_ExtremeDays_P99": extreme_days_n.astype("float32"),
        "RR_3DayMax_JJAS":    rollmax_n.astype("float32"),
    }
