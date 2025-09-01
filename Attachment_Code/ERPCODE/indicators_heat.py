from __future__ import annotations
from typing import List, Dict

import os
import glob
import numpy as np
import rasterio

from config import HEATWAVE_MIN_RUN
from geo_utils import read_raster_to_template, normalize_0_100



def list_daily_files(folders: List[str | "pathlib.Path"]) -> List[str]:
    files: List[str] = []
    for folder in folders:
        if folder and os.path.isdir(str(folder)):
            files.extend(glob.glob(os.path.join(str(folder), "*.tif")))
    files.sort()
    return files



def _count_members_of_long_runs_1d(binary_seq: np.ndarray, min_run: int) -> int:

    if binary_seq.size == 0:
        return 0

    x = np.concatenate(([0], binary_seq.view(np.int8), [0]))
    diffs = np.diff(x)
    run_starts = np.flatnonzero(diffs == 1)
    run_ends   = np.flatnonzero(diffs == -1)  # exclusive
    lengths = run_ends - run_starts
    long = lengths >= min_run
    if not np.any(long):
        return 0
    return int(np.sum(lengths[long]))


def build_heat_indicators(
    lst_daily_files: List[str],
    template_ds: rasterio.io.DatasetReader,
    city_mask: np.ndarray,
) -> Dict[str, np.ndarray]:

    if not lst_daily_files:
        raise RuntimeError("No LST daily files supplied.")

    arrays = [read_raster_to_template(p, template_ds) for p in lst_daily_files]
    stack = np.stack(arrays, axis=0).astype("float32")
    stack[:, ~city_mask] = np.nan

    p95 = np.nanpercentile(stack, 95, axis=0).astype("float32")

    exceed = (stack > p95).astype("uint8")
    exceed[:, ~city_mask] = 0

    T, H, W = stack.shape
    hw_days = np.full((H, W), np.nan, dtype="float32")

    exceed_2d = exceed.reshape(T, -1)
    is_valid_pixel = np.any(~np.isnan(stack), axis=0).reshape(-1)

    for idx in range(exceed_2d.shape[1]):
        if not is_valid_pixel[idx]:
            continue
        seq = exceed_2d[:, idx]
        cnt = _count_members_of_long_runs_1d(seq, HEATWAVE_MIN_RUN)
        hw_days.flat[idx] = float(cnt)

    lst_p95_norm = normalize_0_100(p95, mask=city_mask, invert=False)
    hw_days_norm = normalize_0_100(hw_days, mask=city_mask, invert=False)

    return {
        "LST_P95_hotseason": lst_p95_norm.astype("float32"),
        "HeatwaveDays_P95":  hw_days_norm.astype("float32"),
    }
