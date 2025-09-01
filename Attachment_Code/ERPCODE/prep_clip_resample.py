from __future__ import annotations
import os, sys, time, gc, tempfile
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.mask import mask
from shapely.geometry import mapping
import geopandas as gpd

from config import CITY_BOUNDARY_FILE, TARGET_EPSG

def _safe_remove(path: Path, tries=12, sleep=0.4):
    if not path.exists(): return
    for _ in range(tries):
        try:
            path.unlink(); return
        except PermissionError:
            gc.collect(); time.sleep(sleep)
    os.remove(str(path))

def _write_tif_atomic(dst_path: Path, meta: dict, arr: np.ndarray):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(dst_path.parent), suffix=".tif", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with rasterio.open(tmp, "w", **meta) as ds:
            ds.write(arr, 1)
        bak = dst_path.with_suffix(dst_path.suffix + ".bak")
        for _ in range(24):
            try:
                if dst_path.exists():
                    try: _safe_remove(bak)
                    except Exception: pass
                    try: os.replace(str(dst_path), str(bak))
                    except Exception: pass
                os.replace(str(tmp), str(dst_path))
                break
            except PermissionError:
                gc.collect(); time.sleep(0.5)
        try: _safe_remove(bak)
        except Exception: pass
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except Exception: pass

def _load_boundary(target_epsg: int) -> gpd.GeoDataFrame:
    g = gpd.read_file(CITY_BOUNDARY_FILE)
    if target_epsg: g = g.to_crs(epsg=target_epsg)
    return g

def _dst_grid_from_template(tmpl_path: Path):
    with rasterio.open(tmpl_path) as ds:
        return ds.crs, ds.transform, ds.width, ds.height

def _dst_grid_from_bounds(src_crs, dst_epsg, bounds_src, resolution: float):
    dst_crs = rasterio.crs.CRS.from_epsg(dst_epsg)
    transform, width, height = calculate_default_transform(
        src_crs, dst_crs, width=0, height=0,
        left=bounds_src[0], bottom=bounds_src[1], right=bounds_src[2], top=bounds_src[3],
        resolution=resolution
    )
    return dst_crs, transform, width, height

def _mask_to_boundary(arr: np.ndarray, dst_transform, dst_crs, boundary_gdf: gpd.GeoDataFrame, nodata):
    geom_dst = boundary_gdf.to_crs(dst_crs)
    geoms = [mapping(geom) for geom in geom_dst.geometry if geom is not None]

    from rasterio import features
    m = features.geometry_mask(
        geoms, out_shape=arr.shape, transform=dst_transform, invert=True
    )
    out = arr.copy()
    out[~m] = nodata if np.isfinite(nodata) else np.nan
    return out

# ---- core
def warp_clip_one(in_path: Path,
                  out_path: Path,
                  boundary_gdf: gpd.GeoDataFrame,
                  dst_epsg: int = 32643,
                  resolution: float | None = 30.0,
                  template: Path | None = None,
                  resampling: str = "bilinear",
                  keep_dtype: bool = True):
    rs_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "average": Resampling.average,
        "mode": Resampling.mode,
        "max": Resampling.max,
        "min": Resampling.min,
        "med": Resampling.med,
        "q1": Resampling.q1,
        "q3": Resampling.q3,
    }
    rs = rs_map.get(resampling, Resampling.bilinear)

    with rasterio.open(in_path) as src:
        src_nodata = src.nodata
        src_dtype = src.dtypes[0]
        if template:
            dst_crs, dst_transform, dst_w, dst_h = _dst_grid_from_template(template)
        else:
            b_src = boundary_gdf.to_crs(src.crs)
            bounds_src = b_src.total_bounds  # (minx, miny, maxx, maxy)
            if resolution is None:
                raise ValueError("resolution=None and no template: need one of them")
            dst_crs, dst_transform, dst_w, dst_h = _dst_grid_from_bounds(
                src.crs, dst_epsg, bounds_src, resolution
            )

        dst_arr = np.full((dst_h, dst_w), src_nodata if src_nodata is not None else np.nan, dtype=src.read(1).dtype)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=rs,
            dst_nodata=src_nodata
        )

        dst_arr = _mask_to_boundary(dst_arr, dst_transform, dst_crs, boundary_gdf, src_nodata)


        out_dtype = src_dtype if keep_dtype else "float32"
        meta = {
            "driver": "GTiff",
            "height": dst_h,
            "width": dst_w,
            "count": 1,
            "crs": dst_crs,
            "transform": dst_transform,
            "dtype": out_dtype,
            "nodata": src_nodata if src_nodata is not None else np.nan,
            "compress": "lzw",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
        _write_tif_atomic(out_path, meta, dst_arr.astype(out_dtype, copy=False))

def batch_dir(in_dir: Path,
              out_dir: Path,
              pattern: str = "*.tif",
              resampling: str = "bilinear",
              resolution: float | None = 30.0,
              template: Path | None = None,
              dst_epsg: int = 32643):
    bd = _load_boundary(dst_epsg)
    t = str(template) if template else None
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.rglob(pattern))
    print(f"[batch] {in_dir} -> {out_dir} | n={len(files)} | resampling={resampling} | res={resolution} | template={t}")
    for i, f in enumerate(files, 1):
        rel = f.relative_to(in_dir)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  ({i}/{len(files)}) {rel}")
        warp_clip_one(f, dst, boundary_gdf=bd,
                      dst_epsg=dst_epsg, resolution=resolution,
                      template=template, resampling=resampling)

def run_preset_lst(raw_root: Path, out_root: Path, template: Path | None = None):
    # LST daily
    for year in ("2022","2023"):
        in_dir = raw_root / year / "Day"
        out_dir = out_root / year / "Day"
        batch_dir(in_dir, out_dir, pattern="*.tif", resampling="bilinear", resolution=30.0, template=template)

def run_preset_chirps(raw_dir: Path, out_dir: Path, template: Path | None = None):
    # CHIRPS daily
    batch_dir(raw_dir, out_dir, pattern="*.tif", resampling="bilinear", resolution=30.0, template=template)

def run_preset_pm25(raw_root: Path, out_root: Path, template: Path | None = None):
    # PM2.5 monthly
    for year in ("2021","2022","2023"):
        in_dir = raw_root / year
        out_dir = out_root / year
        batch_dir(in_dir, out_dir, pattern="*.tif", resampling="bilinear", resolution=30.0, template=template)

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Clip+reproject+resample rasters to 30m / template")
    ap.add_argument("--mode", choices=["lst","chirps","pm25","dir"], required=True, help="dataset preset or generic dir")
    ap.add_argument("--in", dest="inp", required=True, help="input root/dir")
    ap.add_argument("--out", dest="outp", required=True, help="output root/dir")
    ap.add_argument("--template", dest="template", default=None, help="template GeoTIFF to align (optional)")
    ap.add_argument("--res", dest="res", type=float, default=30.0, help="target pixel size if no template")
    ap.add_argument("--rs", dest="rs", default="bilinear", help="resampling (nearest/bilinear/cubic/average/...)")
    args = ap.parse_args()

    inp = Path(args.inp); outp = Path(args.outp)
    tmpl = Path(args.template) if args.template else None

    if args.mode == "lst":
        run_preset_lst(inp, outp, template=tmpl)
    elif args.mode == "chirps":
        run_preset_chirps(inp, outp, template=tmpl)
    elif args.mode == "pm25":
        run_preset_pm25(inp, outp, template=tmpl)
    else:
        batch_dir(inp, outp, pattern="*.tif", resampling=args.rs, resolution=args.res, template=tmpl)

if __name__ == "__main__":
    main()
