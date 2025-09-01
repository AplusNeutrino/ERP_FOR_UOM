from __future__ import annotations
from typing import Optional, Tuple, Sequence

import os
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pathlib import Path

try:
    from config import CITY_BOUNDARY_FILE as _CITY_PATH, SLUMS_FILE as _SLUMS_PATH
except Exception:
    _CITY_PATH = None
    _SLUMS_PATH = None


def _extent_from_ds(ds: rasterio.io.DatasetReader) -> Tuple[float, float, float, float]:
    x0, y0 = ds.transform * (0, 0)
    x1, y1 = ds.transform * (ds.width, ds.height)
    xmin, xmax = (x0, x1) if x0 < x1 else (x1, x0)
    ymin, ymax = (y1, y0) if y1 < y0 else (y0, y1)
    return xmin, xmax, ymin, ymax


def _load_vectors(city_path: str | os.PathLike, slums_path: str | os.PathLike, target_crs) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    city = gpd.read_file(city_path)
    slum = gpd.read_file(slums_path)
    if target_crs:
        city = city.to_crs(target_crs)
        slum = slum.to_crs(target_crs)
    return city, slum


def _finalize_axes(ax: Axes):
    ax.set_axis_off()
    for spine in ax.spines.values():
        spine.set_visible(False)



def plot_raster_map(
    raster_path: str | os.PathLike,
    city_boundary_file: str | os.PathLike,
    slums_file: str | os.PathLike,
    out_path: str | os.PathLike,
    title: Optional[str] = None,
    cmap: str = "inferno",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    dpi: int = 300,
) -> str:

    with rasterio.open(raster_path) as ds:
        arr = ds.read(1).astype("float32")
        nd = ds.nodata
        if nd is not None:
            arr[arr == nd] = np.nan
        extent = _extent_from_ds(ds)
        city, slum = _load_vectors(city_boundary_file, slums_file, ds.crs)

    fig: Figure
    ax: Axes
    fig, ax = plt.subplots(figsize=(6, 6), dpi=dpi)
    im = ax.imshow(arr, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    city.boundary.plot(ax=ax, color="black", linewidth=0.8)
    slum.boundary.plot(ax=ax, color="gray", linewidth=0.6)

    if title:
        ax.set_title(title, fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    _finalize_axes(ax)

    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)



def plot_cri_highrisk_overlay(
    cri_raster_path: str | os.PathLike,
    binary_mask_path: str | os.PathLike,
    city_boundary_file: str | os.PathLike,
    slums_file: str | os.PathLike,
    out_path: str | os.PathLike,
    title: Optional[str] = None,
    base_cmap: str = "inferno",
    alpha_mask: float = 0.35,
    dpi: int = 300,
) -> str:

    with rasterio.open(cri_raster_path) as base_ds:
        base = base_ds.read(1).astype("float32")
        if base_ds.nodata is not None:
            base[base == base_ds.nodata] = np.nan
        extent = _extent_from_ds(base_ds)

    with rasterio.open(binary_mask_path) as mds:
        mask = mds.read(1).astype("uint8")

    city, slum = _load_vectors(city_boundary_file, slums_file, target_crs=None)
    if city.crs != base_ds.crs:
        city = city.to_crs(base_ds.crs)
    if slum.crs != base_ds.crs:
        slum = slum.to_crs(base_ds.crs)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=dpi)
    im = ax.imshow(base, extent=extent, cmap=base_cmap, origin="upper")
    ax.imshow(np.where(mask == 1, 1, np.nan), extent=extent, cmap="Reds", alpha=alpha_mask, origin="upper")

    city.boundary.plot(ax=ax, color="black", linewidth=0.8)
    slum.boundary.plot(ax=ax, color="gray", linewidth=0.6)

    if title:
        ax.set_title(title, fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    _finalize_axes(ax)
    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


# bar / box plots 

def plot_slum_non_bar(
    csv_path: str | os.PathLike,
    indicator_name: str,
    out_path: str | os.PathLike,
    title: Optional[str] = None,
    dpi: int = 300,
) -> str:
    df = pd.read_csv(csv_path)
    row = df[df["indicator"] == indicator_name]
    if row.empty:
        raise ValueError(f"Indicator '{indicator_name}' not found in {csv_path}")
    s = float(row.iloc[0]["slum_mean"])
    n = float(row.iloc[0]["non_slum_mean"])

    fig, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
    ax.bar(["Slum", "Non-slum"], [s, n])
    ax.set_ylabel(indicator_name)
    if title:
        ax.set_title(title, fontsize=10)
    _finalize_axes(ax)

    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_box_from_arrays(
    slum_vals: np.ndarray,
    non_vals: np.ndarray,
    out_path: str | os.PathLike,
    labels: Sequence[str] = ("Slum", "Non-slum"),
    title: Optional[str] = None,
    dpi: int = 300,
) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=dpi)
    ax.boxplot([slum_vals, non_vals], labels=list(labels), showfliers=False)
    if title:
        ax.set_title(title, fontsize=10)
    _finalize_axes(ax)
    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)

def read_vectors(city_file=None, slum_file=None, crs_epsg=None):
    cpath = Path(city_file if city_file else _CITY_PATH)
    spath = Path(slum_file if slum_file else _SLUMS_PATH)
    city = gpd.read_file(str(cpath))
    slum = gpd.read_file(str(spath))
    if crs_epsg:
        city = city.to_crs(epsg=crs_epsg)
        slum = slum.to_crs(epsg=crs_epsg)
    return city, slum

def read_raster(path):
    ds = rasterio.open(str(path))
    arr = ds.read(1).astype("float32")
    nd = ds.nodata
    if nd is not None:
        arr[arr == nd] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return ds, arr

def savefig(path, dpi=300, white=True):
    """mkdir + save"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if white:
        plt.savefig(str(p), dpi=dpi, bbox_inches="tight", facecolor="white")
    else:
        plt.savefig(str(p), dpi=dpi, bbox_inches="tight")

def gray_cmap():
    return plt.cm.get_cmap("Greys")

def risk_cmap():
    return plt.cm.get_cmap("inferno")