from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import os, gc, time, tempfile
import numpy as np
import pandas as pd
import rasterio

from config import (
    OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE, TARGET_EPSG, CRI_WEIGHTS
)
from geo_utils import read_vector, rasterize_mask, read_raster_to_template
from zonal_area import zonal_stats_area



def _safe_remove(path: str | Path, max_tries=8, sleep_s=0.35):
    p = Path(path)
    if not p.exists():
        return
    for _ in range(max_tries):
        try:
            p.unlink()
            return
        except PermissionError:
            gc.collect()
            time.sleep(sleep_s)
    # last attempt
    os.remove(str(p))

def _write_geotiff_atomic(out_path: str | Path, meta: dict, array: np.ndarray):
    """
    Robust writer for Windows locks:
    1) write to temp in same dir
    2) try delete target; if locked, try rename target -> .bak (with retries)
    3) replace temp -> target (with retries)
    4) best-effort delete .bak
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(dir=str(out_path.parent), suffix=".tif", delete=False) as tf:
        tmp_path = Path(tf.name)

    try:
        with rasterio.open(str(tmp_path), "w", **meta) as dst:
            dst.write(array, 1)

        max_tries = 24
        sleep_s   = 0.5
        bak_path  = out_path.with_suffix(out_path.suffix + ".bak")
        last_err  = None

        for _ in range(max_tries):
            try:
                _safe_remove(out_path)
            except Exception:
                try:
                    if out_path.exists():
                        try:
                            _safe_remove(bak_path)
                        except Exception:
                            pass
                        os.replace(str(out_path), str(bak_path))
                except Exception:
                    last_err = PermissionError("rename target to .bak failed")
                    gc.collect()
                    time.sleep(sleep_s)
                    continue

            try:
                os.replace(str(tmp_path), str(out_path))
                last_err = None
                break
            except PermissionError as e:
                last_err = e
                gc.collect()
                time.sleep(sleep_s)

        if last_err is not None:
            raise last_err

        try:
            _safe_remove(bak_path)
        except Exception:
            pass

    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass



def _pick_template() -> rasterio.io.DatasetReader:
    """pick any existing GeoTIFF in OUT_DIR as template"""
    tifs = sorted(Path(OUT_DIR).glob("*.tif"))
    if not tifs:
        raise RuntimeError("No template found in OUT_DIR. Build indicators first.")
    return rasterio.open(tifs[0])

def _load_masks(template_ds):
    """city/slum masks aligned to template"""
    boundary = read_vector(CITY_BOUNDARY_FILE, target_epsg=TARGET_EPSG)
    slums = read_vector(SLUMS_FILE, target_epsg=boundary.crs.to_epsg() if boundary.crs else None)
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

def _safe_read(name: str, template_ds) -> np.ndarray | None:
    """read OUT_DIR/<name>.tif if exists, else None"""
    p = Path(OUT_DIR) / f"{name}.tif"
    if not p.exists():
        return None
    arr = read_raster_to_template(p, template_ds).astype("float32")
    return arr

def _group_mean(arrs: List[np.ndarray | None]) -> np.ndarray | None:
    """mean of available members; None if all None"""
    vals = [a for a in arrs if a is not None]
    if not vals:
        return None
    stack = np.stack(vals, axis=0)
    return np.nanmean(stack, axis=0).astype("float32")

def _write_if_not_none(name: str, arr: np.ndarray | None, tmpl_ds):
    if arr is None:
        return
    meta = tmpl_ds.meta.copy()
    meta.update(dtype="float32", count=1, nodata=np.float32(np.nan))
    _write_geotiff_atomic(Path(OUT_DIR) / f"{name}.tif", meta, arr)

def _polygon_table(slums_gdf, tmpl, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:
    frames = []
    for k, a in arrays.items():
        if a is None:
            continue
        df = zonal_stats_area(slums_gdf, tmpl, a, id_col="slum_id").rename(columns={"mean": k})
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["slum_id"])
    out = frames[0]
    for df in frames[1:]:
        out = out.merge(df, on="slum_id", how="outer")
    return out

def _subset_means(slum_mask: np.ndarray, non_slum_mask: np.ndarray, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, arr in arrays.items():
        if arr is None:
            continue
        s = float(np.nanmean(arr[slum_mask])) if np.any(slum_mask) else np.nan
        n = float(np.nanmean(arr[non_slum_mask])) if np.any(non_slum_mask) else np.nan
        rows.append({"indicator": name, "slum_mean": s, "non_slum_mean": n, "delta": (s - n)})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with _pick_template() as tmpl:
        boundary, slums, city_mask, slum_mask, non_slum_mask = _load_masks(tmpl)

        lst_p95   = _safe_read("LST_P95_hotseason", tmpl)
        hw_days   = _safe_read("HeatwaveDays_P95", tmpl)

        rr_total  = _safe_read("RR_Total_JJAS", tmpl)
        rr_ext    = _safe_read("RR_ExtremeDays_P99", tmpl)
        rr_3d     = _safe_read("RR_3DayMax_JJAS", tmpl)

        pm25_idx  = _safe_read("PM25_index", tmpl)

        heat_index  = _group_mean([lst_p95, hw_days])
        rain_index  = _group_mean([rr_total, rr_ext, rr_3d])
        pm25_index  = pm25_idx

        _write_if_not_none("heat_index", heat_index, tmpl)
        _write_if_not_none("rain_index", rain_index, tmpl)
        _write_if_not_none("pm25_index", pm25_index, tmpl)

        # compose CRI (weighted)
        components = []
        weights = []
        for gname, garr in [("heat", heat_index), ("rain", rain_index), ("pm25", pm25_index)]:
            if garr is not None and gname in CRI_WEIGHTS and CRI_WEIGHTS[gname] > 0:
                components.append(garr)
                weights.append(float(CRI_WEIGHTS[gname]))
        if not components:
            raise RuntimeError("No group indices available to compose CRI.")

        w = np.asarray(weights, dtype="float32"); w = w / w.sum()
        stack = np.stack(components, axis=0)
        cri = np.nansum(stack * w[:, None, None], axis=0).astype("float32") 
        meta = tmpl.meta.copy()
        meta.update(dtype="float32", count=1, nodata=np.float32(np.nan))
        _write_geotiff_atomic(Path(OUT_DIR) / "CRI_grid.tif", meta, cri)

        arrays = {
            "heat_index": heat_index,
            "rain_index": rain_index,
            "pm25_index": pm25_index,
            "CRI": cri,
        }

        poly_df = _polygon_table(slums, tmpl, arrays)
        poly_csv = Path(OUT_DIR) / "slum_polygon_CRIs.csv"
        poly_df.to_csv(poly_csv, index=False, encoding="utf-8-sig")

        subset_df = _subset_means(slum_mask, non_slum_mask, arrays)
        subset_csv = Path(OUT_DIR) / "slum_vs_non_slum_CRI.csv"
        subset_df.to_csv(subset_csv, index=False, encoding="utf-8-sig")

        print("Saved rasters to:", OUT_DIR)
        print("Saved tables:")
        print(" -", poly_csv)
        print(" -", subset_csv)


if __name__ == "__main__":
    main()
