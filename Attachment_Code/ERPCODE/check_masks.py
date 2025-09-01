from __future__ import annotations
from pathlib import Path
import os
import glob
import numpy as np
import rasterio

from config import (
    OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE, TARGET_EPSG,
    CHIRPS_2023_DIR, LST_DAY_FOLDERS
)
from geo_utils import read_vector, rasterize_mask


def _pick_template() -> rasterio.io.DatasetReader:
    cands = glob.glob(os.path.join(str(OUT_DIR), "*.tif"))
    if not cands:
        cands = glob.glob(os.path.join(str(CHIRPS_2023_DIR), "*.tif"))
    if not cands and LST_DAY_FOLDERS:
        cands = glob.glob(os.path.join(str(LST_DAY_FOLDERS[0]), "*.tif"))
    if not cands:
        raise RuntimeError("No template raster found in OUT_DIR / CHIRPS_2023_DIR / LST_DAY_FOLDERS.")
    return rasterio.open(cands[0])


def main():
    with _pick_template() as tmpl:
        boundary = read_vector(str(CITY_BOUNDARY_FILE), target_epsg=TARGET_EPSG)
        slums = read_vector(str(SLUMS_FILE), target_epsg=boundary.crs.to_epsg() if boundary.crs else None)
        tgt_epsg = tmpl.crs.to_epsg() if tmpl.crs else None
        if tgt_epsg:
            boundary = boundary.to_crs(epsg=tgt_epsg)
            slums = slums.to_crs(epsg=tgt_epsg)

        city_mask = rasterize_mask(boundary, tmpl)
        slum_mask = rasterize_mask(slums, tmpl)
        non_slum_mask = city_mask & (~slum_mask)

        # Report
        print("== Template raster ==")
        print("  path:", tmpl.name)
        print("  crs:", tmpl.crs)
        print("  size:", tmpl.width, "x", tmpl.height)
        print("  transform:", tmpl.transform)

        print("== Vectors ==")
        print("  city crs:", boundary.crs)
        print("  slum crs:", slums.crs)
        print("  slum polygons:", len(slums))

        print("== Masks (pixel counts) ==")
        print("  city     :", int(city_mask.sum()))
        print("  slum     :", int(slum_mask.sum()))
        print("  non-slum :", int(non_slum_mask.sum()))

        if slum_mask.sum() == 0:
            print("WARNING: slum mask is empty. Check CRS or slum geometry validity.")
        if city_mask.sum() == 0:
            print("WARNING: city mask is empty. Check city boundary geometry.")

        # Simple consistency check
        overlap = np.logical_and(slum_mask, ~city_mask).sum()
        if overlap > 0:
            print("WARNING: slum mask has pixels outside city mask:", int(overlap))


if __name__ == "__main__":
    main()
