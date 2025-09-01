from __future__ import annotations
import os
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import rasterio
from rasterio import features
from rasterio.plot import plotting_extent

from config import OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE
from plot_utils import read_vectors, read_raster, savefig, gray_cmap, risk_cmap  # reuse

FIG_DIR = Path(OUT_DIR) / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# --- label map
LABEL_MAP: Dict[str, str] = {
    "LST_P95_hotseason":  "Heat P95 Index (0–100)",
    "HeatwaveDays_P95":   "Heatwave Days (≥3, P95)",
    "RR_Total_JJAS":      "Rainfall Total (JJAS, mm)",
    "RR_ExtremeDays_P99": "Extreme Rainfall Days (P99)",
    "RR_3DayMax_JJAS":    "3-day Max Rainfall (JJAS, mm)",
    "PM25_index":         "PM2.5 Exposure Index (0–100)",
    "PM25_AnnualMean":    "PM2.5 Annual Mean (μg/m³)",
    "heat_index":         "Heat Index (0–100)",
    "rain_index":         "Rain Index (0–100)",
    "pm25_index":         "PM2.5 Index (0–100)",
    "CRI":                "Composite Risk Index (0–100)",
}

# --- p-value loader
def load_p_map_from_sig(sig_csv_path: str | Path, label_map: Dict[str, str] = LABEL_MAP) -> Dict[str, float]:
    import unicodedata, re
    def _norm(s: str) -> str:
        s = "" if s is None else str(s)
        s = unicodedata.normalize("NFKD", s).replace("–", "-").replace("—", "-").lower()
        return re.sub(r"[^a-z0-9]+", "", s)
    sig = pd.read_csv(sig_csv_path).copy()
    ind_col = next((c for c in sig.columns if "indicator" in c.lower()), None)
    if ind_col is None:
        raise ValueError("Missing 'indicator' column.")
    def _num(col): return pd.to_numeric(sig[col], errors="coerce").values
    t_cols = [c for c in sig.columns if ("ttest" in c.lower() and "p" in c.lower())]
    m_cols = [c for c in sig.columns if (("mwu" in c.lower() or "mannwhitney" in c.lower()) and "p" in c.lower())]
    g_cols = [c for c in sig.columns if c.lower() in ("p","pvalue","p_value")]
    parts = []
    if t_cols: parts.append(np.nanmin(np.vstack([_num(c) for c in t_cols]), axis=0))
    if m_cols: parts.append(np.nanmin(np.vstack([_num(c) for c in m_cols]), axis=0))
    if g_cols: parts.append(np.nanmin(np.vstack([_num(c) for c in g_cols]), axis=0))
    if not parts: raise ValueError("No p-value column found.")
    p_use = pd.Series(np.nanmin(np.vstack(parts), axis=0))
    inv = {_norm(v): k for k, v in label_map.items()}
    out: Dict[str, float] = {}
    for i, r in sig.iterrows():
        code = inv.get(_norm(r[ind_col]))
        if code is not None and pd.notna(p_use.iloc[i]):
            out[code] = float(p_use.iloc[i])
    return out

def _city_mask_for(ds: rasterio.io.DatasetReader, city_gdf) -> np.ndarray:
    return features.geometry_mask([g for g in city_gdf.geometry],
                                  transform=ds.transform, invert=True,
                                  out_shape=(ds.height, ds.width))

def compute_limits_in_city(arr: np.ndarray, city_mask: np.ndarray, qmin=2, qmax=98) -> Tuple[float, float]:
    vals = arr[city_mask & np.isfinite(arr)]
    if vals.size == 0: return float(np.nanmin(arr)), float(np.nanmax(arr))
    vmin = np.nanpercentile(vals, qmin); vmax = np.nanpercentile(vals, qmax)
    if np.isfinite(vmin) and np.isfinite(vmax) and vmin < vmax:
        return float(vmin), float(vmax)
    return float(np.nanmin(vals)), float(np.nanmax(vals))

def _inpaint_iter(arr: np.ndarray, city_mask: np.ndarray, iters=1) -> np.ndarray:
    a = arr.copy().astype(float)
    nan_mask = city_mask & ~np.isfinite(a)
    if not np.any(nan_mask) or iters <= 0: return a
    for _ in range(int(iters)):
        up, down = np.roll(a, -1, 0), np.roll(a, 1, 0)
        left, right = np.roll(a, -1, 1), np.roll(a, 1, 1)
        neigh = np.stack([up, down, left, right], axis=0)
        valid = np.isfinite(neigh)
        s = np.nansum(np.where(valid, neigh, 0.0), axis=0)
        c = np.sum(valid, axis=0).astype(float)
        est = np.divide(s, np.where(c == 0, np.nan, c))
        a[nan_mask] = np.where(np.isfinite(est[nan_mask]), est[nan_mask], a[nan_mask])
        nan_mask = city_mask & ~np.isfinite(a)
        if not np.any(nan_mask): break
    return a

def _inpaint_idw(arr: np.ndarray, city_mask: np.ndarray, max_search=150, smooth_iters=1) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree
    except Exception:
        return _inpaint_iter(arr, city_mask, iters=max(1, smooth_iters))
    a = arr.copy().astype(float)
    missing = city_mask & ~np.isfinite(a)
    if not np.any(missing): return a
    yy, xx = np.indices(a.shape)
    valid_mask = city_mask & np.isfinite(a)
    pts_valid = np.column_stack((yy[valid_mask], xx[valid_mask]))
    vals_valid = a[valid_mask]
    if pts_valid.shape[0] == 0: return a
    tree = cKDTree(pts_valid)
    target = np.column_stack((yy[missing], xx[missing]))
    dists, idxs = tree.query(target, k=12, distance_upper_bound=float(max_search))
    d = np.atleast_2d(dists); ix = np.atleast_2d(idxs)
    eps = 1e-6; p = 2.0
    w = 1.0 / (np.where(np.isfinite(d), d, np.inf) + eps) ** p
    neigh_vals = vals_valid[np.clip(ix, 0, len(vals_valid)-1)]
    w = np.where(np.isfinite(d), w, 0.0)
    wsum = np.sum(w, axis=1)
    est = np.sum(w * neigh_vals, axis=1) / np.where(wsum == 0, np.nan, wsum)
    a[missing] = est
    return _inpaint_iter(a, city_mask, iters=max(0, int(smooth_iters)))

def plot_indicator_map(
    tif_path: str | Path, unit_label: str,
    qclip=(2, 98), cmap_name="inferno",
    integer_ticks=False, save_name: Optional[str]=None,
    show_title=False, title: Optional[str]=None,
    nodata_values=None, force_range: Optional[Tuple[float,float]]=None,
    slum_color="#95A5A6", slum_linewidth=0.9,
    show_slum_legend=True, interp="nearest",
    smooth_sigma: Optional[float]=None, inpaint_mode: Optional[str]=None,
    inpaint_iters=0, idw_max_search=120, idw_smoothing=1,
    notes: Optional[str]=None, data_sources: Optional[str]=None, footer_fontsize=8
):
    ds, arr = read_raster(str(tif_path))
    city, slums = read_vectors(CITY_BOUNDARY_FILE, SLUMS_FILE, crs_epsg=ds.crs.to_epsg())
    city_mask = _city_mask_for(ds, city)

    a = arr.astype(float)
    if nodata_values is not None:
        for nv in np.atleast_1d(nodata_values): a[a == nv] = np.nan
    a[~city_mask] = np.nan

    if inpaint_mode == "iter" and inpaint_iters > 0:
        a = _inpaint_iter(a, city_mask, iters=inpaint_iters)
    elif inpaint_mode == "idw":
        a = _inpaint_idw(a, city_mask, max_search=idw_max_search, smooth_iters=idw_smoothing)

    if smooth_sigma is not None and smooth_sigma > 0:
        try:
            from scipy.ndimage import gaussian_filter
            med = np.nanmedian(a[city_mask & np.isfinite(a)]) if np.any(city_mask & np.isfinite(a)) else 0.0
            fill = np.where(np.isfinite(a), a, med)
            sm  = gaussian_filter(fill, sigma=float(smooth_sigma))
            a[city_mask] = sm[city_mask]
        except Exception:
            pass

    cmap = plt.cm.get_cmap(cmap_name).copy()
    cmap.set_bad(alpha=0.0); cmap.set_under(cmap(0.0))

    vmin, vmax = (force_range if force_range is not None else compute_limits_in_city(a, city_mask, *qclip))

    fig, ax = plt.subplots(figsize=(7.2, 8))
    extent = plotting_extent(ds)
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin="upper",
                   interpolation=interp, resample=True)
    city.boundary.plot(ax=ax, linewidth=1.0, edgecolor="black")
    slums.boundary.plot(ax=ax, linewidth=slum_linewidth, edgecolor=slum_color, alpha=0.95)
    if show_title and title: ax.set_title(title, fontsize=13, pad=6)
    ax.set_axis_off()

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(unit_label)
    if integer_ticks: cbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    if show_slum_legend:
        handle = Line2D([0], [0], color=slum_color, lw=slum_linewidth, label="Slum boundary")
        leg = ax.legend(handles=[handle], loc="lower left", frameon=True, fontsize=9)
        leg.get_frame().set_alpha(0.85)

    footer = " ".join([
        (notes.strip() if notes else ""),
        (f"Data sources: {data_sources.strip()}." if data_sources else "")
    ]).strip()
    if footer:
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        fig.text(0.01, 0.02, footer, ha="left", va="bottom", fontsize=footer_fontsize, wrap=True)
    else:
        plt.tight_layout()

    if save_name: savefig(os.path.join(FIG_DIR, save_name))
    plt.close(fig)

# CRI high-risk overlay
def plot_cri_highrisk(
    tif_path: str | Path,
    q=90, title: Optional[str]=None, save_name: Optional[str]=None,
    qclip=(2, 98), slum_color="#95A5A6", slum_lw=0.9,
    mask_alpha=0.30, mask_edge=True, mask_edge_lw=0.9,
    notes: Optional[str]=None, data_sources: Optional[str]=None, footer_fontsize=8
):
    ds, arr = read_raster(str(tif_path))
    city, slums = read_vectors(CITY_BOUNDARY_FILE, SLUMS_FILE, crs_epsg=ds.crs.to_epsg())
    city_mask = features.geometry_mask([g for g in city.geometry],
                                       transform=ds.transform, invert=True,
                                       out_shape=(ds.height, ds.width))
    base = arr.astype(float); base[~city_mask] = np.nan
    vals = base[city_mask & np.isfinite(base)]
    if vals.size == 0: raise ValueError("No valid city pixels.")
    vmin_bg, vmax_bg = ((0.0, 100.0) if qclip is None else
                        (float(np.nanpercentile(vals, qclip[0])), float(np.nanpercentile(vals, qclip[1]))))
    thr = float(np.nanpercentile(vals, q))
    high = (base >= thr).astype(float)

    fig, ax = plt.subplots(figsize=(7.2, 8))
    extent = plotting_extent(ds)
    cmap_bg = risk_cmap().copy(); cmap_bg.set_bad(alpha=0.0)
    im = ax.imshow(base, cmap=cmap_bg, vmin=vmin_bg, vmax=vmax_bg,
                   extent=extent, origin="upper", interpolation="bilinear", resample=True)
    cmap_mask = ListedColormap([[1,0,0,0.0], [1,0,0,mask_alpha]])
    ax.imshow(high, cmap=cmap_mask, extent=extent, origin="upper", interpolation="nearest")

    if mask_edge:
        try:
            from scipy.ndimage import binary_dilation
            edge = binary_dilation(high == 1) ^ (high == 1)
            ax.imshow(np.where(edge, 1, np.nan),
                      cmap=ListedColormap([[0,0,0,0],[1,0,0,1]]),
                      extent=extent, origin="upper", interpolation="nearest", alpha=0.9)
        except Exception:
            ax.contour(high.astype(float), levels=[0.5], colors="red",
                       linewidths=mask_edge_lw, extent=extent, origin="upper")

    city.boundary.plot(ax=ax, linewidth=1.0, edgecolor="black")
    slums.boundary.plot(ax=ax, linewidth=slum_lw, edgecolor=slum_color)
    ax.set_axis_off()
    ax.set_title(title or f"CRI high-risk areas (≥P{q})", fontsize=12)

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Index (0–100)")
    ax.legend(handles=[
        Line2D([0],[0], color=slum_color, lw=slum_lw, label="Slum boundary"),
        Patch(facecolor=(1,0,0,mask_alpha), edgecolor="red", label=f"High-risk (≥P{q})")
    ], loc="lower left", frameon=True, fontsize=9)

    footer = " ".join([
        (notes.strip() if notes else ""),
        (f"Data sources: {data_sources.strip()}." if data_sources else "")
    ]).strip()
    if footer:
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        fig.text(0.01, 0.02, footer, ha="left", va="bottom", fontsize=8, wrap=True)
    else:
        plt.tight_layout()

    if save_name: savefig(os.path.join(FIG_DIR, save_name))
    plt.close(fig)

# slum/non bars
def plot_slum_non_bar(
    csv_path: str | Path,
    title: str = "",
    order: Optional[List[str]] = None,
    save_name: Optional[str] = None,
    ylim: Optional[Tuple[float,float]] = None,
    y_label: str = "Mean value",
    colors: Tuple[str,str] = ("#2C3E50", "#E67E22"),
    rotate=0,
    label_map: Optional[Dict[str,str]] = None,
    notes: Optional[str] = None,
    data_sources: Optional[str] = None,
    pvalue_col: Optional[str] = None,
    wrap_width: Optional[int] = 20,
    show_sig: bool = True,
    inline_pvalues: Optional[Dict[str,float]] = None,
    sig_csv_path: Optional[str | Path] = None
):
    import textwrap
    def _stars(p):
        try: p = float(p)
        except Exception: return ''
        if p < 1e-3: return '***'
        if p < 1e-2: return '**'
        if p < 5e-2: return '*'
        return 'ns'

    df = pd.read_csv(csv_path)
    if pvalue_col is None:
        for cand in ["p_value","p","pval","p_val","pvalue","pValue"]:
            if cand in df.columns: pvalue_col = cand; break
    df["_p_value"] = pd.to_numeric(df.get(pvalue_col, np.nan), errors="coerce")

    lm_all = label_map or LABEL_MAP
    if sig_csv_path:
        try:
            p_from_sig = load_p_map_from_sig(sig_csv_path, lm_all)
            for code, p in p_from_sig.items():
                df.loc[df["indicator"] == code, "_p_value"] = float(p)
        except Exception:
            pass
    if inline_pvalues:
        for code, p in inline_pvalues.items():
            df.loc[df["indicator"] == code, "_p_value"] = float(p)

    if order:
        order_safe = [k for k in order if k in set(df["indicator"])]
        df = df.set_index("indicator").loc[order_safe].reset_index()

    codes = df["indicator"].tolist()
    slum = df["slum_mean"].astype(float).values
    non  = df["non_slum_mean"].astype(float).values
    if "delta" in df.columns:
        delta = pd.to_numeric(df["delta"], errors="coerce").values
    elif "delta_slum_minus_non" in df.columns:
        delta = pd.to_numeric(df["delta_slum_minus_non"], errors="coerce").values
    else:
        delta = (df["slum_mean"].astype(float) - df["non_slum_mean"].astype(float)).values
    pvals = df["_p_value"].values if show_sig else None

    lm = label_map or LABEL_MAP
    labels = [lm.get(k, k) for k in codes]
    if wrap_width: labels = ['\n'.join(textwrap.wrap(lab, width=wrap_width)) for lab in labels]

    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.bar(x - w/2, slum, width=w, color=colors[0], label="Slum")
    ax.bar(x + w/2, non,  width=w, color=colors[1], label="Non-slum")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=rotate, ha="center", fontsize=10)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=12, weight="bold")
    ax.margins(x=0.06)
    ax.legend(frameon=True)

    data_max = float(np.nanmax([np.nanmax(slum), np.nanmax(non)]))
    if ylim is None:
        head = 0.18 + 0.07*(data_max > 60)
        y_top = data_max * (1 + head)
        ax.set_ylim(0, y_top)
    else:
        ax.set_ylim(*ylim); y_top = ax.get_ylim()[1]
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    val_pad, delta_pad = 0.02*y_span, 0.08*y_span

    for i, (s, n) in enumerate(zip(slum, non)):
        if np.isfinite(s):
            ax.text(x[i]-w/2, s + val_pad, f"{s:.1f}", ha="center", va="bottom", fontsize=9, color=colors[0])
        if np.isfinite(n):
            ax.text(x[i]+w/2, n + val_pad, f"{n:.1f}", ha="center", va="bottom", fontsize=9, color=colors[1])

    for i, d in enumerate(delta):
        if not np.isfinite(d): continue
        top_pair = max(slum[i], non[i]); y_text = top_pair + delta_pad
        if pvals is not None and np.isfinite(pvals[i]):
            s = _stars(pvals[i]); s = ("" if s == "ns" else s)
        else:
            s = ""
        ax.text(x[i], y_text, f"Δ={d:.2f}{s}", ha="center", va="bottom", fontsize=9, color="black")

    notes_txt = " ".join([
        (notes.strip() if notes else ""),
        (f"Data sources: {data_sources.strip()}." if data_sources else "")
    ]).strip()
    if pvals is not None and np.isfinite(np.nanmax(pvals)):
        notes_txt = (notes_txt + " " if notes_txt else "") + "Significance: * p<0.05, ** p<0.01, *** p<0.001; ns: not significant."

    if notes_txt:
        plt.tight_layout(rect=(0, 0.16, 1, 1))
        fig.text(0.01, 0.02, notes_txt, ha='left', va='bottom', fontsize=8, wrap=True)
    else:
        plt.tight_layout()

    if save_name: savefig(os.path.join(FIG_DIR, save_name))
    plt.close(fig)

# radar (0–100 indices)
def radar_from_index_csv(
    csv_path: str | Path,
    indicators_order=("heat_index","rain_index","pm25_index","CRI"),
    axis_labels=("Heat","Rain","PM2.5","CRI"),
    save_name: Optional[str]=None,
    colors=("#2c3e50", "#e67e22")
):
    df = pd.read_csv(csv_path).set_index("indicator").loc[list(indicators_order)].copy()
    slum_vals = np.clip(df["slum_mean"].astype(float).values, 0, 100)
    non_vals  = np.clip(df["non_slum_mean"].astype(float).values, 0, 100)
    labels = list(axis_labels)
    n = len(labels)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    angles_closed = np.r_[angles, angles[0]]
    slum_closed   = np.r_[slum_vals, slum_vals[0]]
    non_closed    = np.r_[non_vals,  non_vals[0]]

    fig = plt.figure(figsize=(7.2, 7.2))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles_closed, slum_closed, color=colors[0], linewidth=2, label="Slum")
    ax.fill(angles_closed, slum_closed, color=colors[0], alpha=0.12)
    ax.plot(angles_closed, non_closed,  color=colors[1], linewidth=2, label="Non-slum")
    ax.fill(angles_closed, non_closed,  color=colors[1], alpha=0.12)

    ax.set_thetagrids(angles * 180/np.pi, labels, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_rlabel_position(90)
    ax.grid(linewidth=0.7, alpha=0.35)

    for i, (vs, vn) in enumerate(zip(slum_vals, non_vals)):
        r_max = max(vs, vn)
        ax.text(angles[i], np.clip(r_max + 3, 0, 100), f"{r_max:.1f}",
                ha="center", va="center", fontsize=9, color="gray")
        delta = vs - vn
        ax.text(angles[i], np.clip(r_max + 10, 0, 100), f"Δ={delta:.2f}",
                ha="center", va="center", fontsize=9)

    ax.legend(loc="upper left", bbox_to_anchor=(0.04, 1.06), frameon=False)
    plt.tight_layout()
    if save_name: savefig(os.path.join(FIG_DIR, save_name))
    plt.close(fig)
