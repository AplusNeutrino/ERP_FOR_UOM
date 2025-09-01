from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from shapely.ops import unary_union
import os, time, gc, glob
from pathlib import Path
try:
    import rasterio.shutil as rio_shutil
except Exception:
    rio_shutil = None

try:
    from config import TARGET_EPSG, NORM_PERCENTILES
except Exception:
    TARGET_EPSG = None
    NORM_PERCENTILES = (2, 98)

def _safe_delete_dataset(path: str | os.PathLike, retries: int = 5, wait_sec: float = 0.3) -> None:

    p = Path(path)
    if not p.exists():
        return

    for attempt in range(retries):
        try:
            if rio_shutil is not None:
                rio_shutil.delete(str(p))
            else:
                if p.exists():
                    os.remove(p)
                for ext in (".aux.xml", ".ovr", ".msk", ".tfw"):
                    sp = p.with_suffix(p.suffix + ext) if ext.startswith(".aux") else p.with_suffix(ext)
                    if sp.exists():
                        try:
                            os.remove(sp)
                        except Exception:
                            pass
            return
        except Exception:
            gc.collect()
            time.sleep(wait_sec)

    try:
        if p.exists():
            os.remove(p)
    except Exception:
        pass



def read_vector(path: str | "pathlib.Path", target_epsg: Optional[int] = None) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    gdf = gdf[gdf.geometry.notnull()].copy()

    epsg = target_epsg if target_epsg is not None else TARGET_EPSG
    if epsg:
        gdf = gdf.to_crs(epsg=epsg)

    def _fix(g):
        if g is None:
            return None
        try:
            from shapely.validation import make_valid
            g = make_valid(g)
        except Exception:
            try:
                g = g.buffer(0)
            except Exception:
                return None
        return g

    gdf["geometry"] = gdf.geometry.apply(_fix)
    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()

    gdf = gdf.explode(index_parts=False, ignore_index=True)
    keep_types = {"Polygon", "MultiPolygon", "LineString", "MultiLineString"}
    gdf = gdf[gdf.geom_type.isin(keep_types)].copy()

    return gdf


def rasterize_mask(gdf: gpd.GeoDataFrame, reference_ds: rasterio.io.DatasetReader) -> np.ndarray:

    shapes = [(geom, 1) for geom in gdf.geometry if geom is not None]
    mask = rasterize(
        shapes=shapes,
        out_shape=(reference_ds.height, reference_ds.width),
        transform=reference_ds.transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)
    return mask



def _needs_reproject(src_ds: rasterio.io.DatasetReader, tmpl_ds: rasterio.io.DatasetReader) -> bool:
    return (
        (src_ds.crs != tmpl_ds.crs)
        or (src_ds.transform != tmpl_ds.transform)
        or (src_ds.width != tmpl_ds.width)
        or (src_ds.height != tmpl_ds.height)
    )


def reproject_match(src_path: str | "pathlib.Path", template_ds: rasterio.io.DatasetReader) -> np.ndarray:

    dst_arr = np.zeros((template_ds.height, template_ds.width), dtype="float32")
    with rasterio.open(src_path) as src:
        rasterio.warp.reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=template_ds.transform,
            dst_crs=template_ds.crs,
            resampling=Resampling.bilinear,
        )
    return dst_arr


def read_raster_to_template(path: str | "pathlib.Path", template_ds: rasterio.io.DatasetReader) -> np.ndarray:

    with rasterio.open(path) as ds:
        arr = ds.read(1).astype("float32")
        nd = ds.nodata
        if nd is not None:
            arr[arr == nd] = np.nan
        if _needs_reproject(ds, template_ds):
            arr = reproject_match(path, template_ds)
    return arr



def normalize_0_100(
    arr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    invert: bool = False,
    percentiles: Optional[Tuple[float, float]] = None,
) -> np.ndarray:

    lo_p, hi_p = percentiles if percentiles is not None else NORM_PERCENTILES
    a = arr.astype("float64", copy=True)
    if mask is not None:
        a[~mask] = np.nan
    lo = np.nanpercentile(a, lo_p)
    hi = np.nanpercentile(a, hi_p)
    a = (a - lo) / (hi - lo + 1e-9)
    a = np.clip(a, 0.0, 1.0) * 100.0
    if invert:
        a = 100.0 - a
    return a.astype("float32")



def save_geotiff(
    path: str | "pathlib.Path",
    arr: np.ndarray,
    template_ds: rasterio.io.DatasetReader,
    nodata: float = np.nan,
) -> None:
 
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        _safe_delete_dataset(out_path)

    profile = template_ds.profile.copy()
    profile.update(dtype="float32", count=1, nodata=nodata)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr.astype("float32"), 1)

