from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio import features
from rasterio.plot import plotting_extent

from config import OUT_DIR
from plot_utils import read_raster, read_vectors, savefig
from plot_styles import (
    plot_indicator_map,
    plot_slum_non_bar,
    radar_from_index_csv,
    LABEL_MAP,
)

FIG_DIR = Path(OUT_DIR) / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SIG_CSV = Path(OUT_DIR) / "Table_Significance_tests.csv"  

def _first_existing_in_outdir(*names):
    for n in names:
        p = Path(OUT_DIR) / n
        if p.exists():
            return str(p)
    return None

def _city_mask(ds, city):
    return features.geometry_mask([g for g in city.geometry],
                                  transform=ds.transform, invert=True,
                                  out_shape=(ds.height, ds.width))

def _clean(a, nodata):
    x = a.astype("float32", copy=True)
    if nodata is not None:
        x[x == nodata] = np.nan
    x[~np.isfinite(x)] = np.nan
    return x

def _pix_area_m2(ds):
    return abs(ds.transform.a) * abs(ds.transform.e)

# =============================================================================
# FIG 4-1: LST P95 (index 0–100)
# save: FIG_4_1_LST_P95_hotseason_INDEX.png
# =============================================================================
def make_fig_4_1_heat_map():
    plot_indicator_map(
        Path(OUT_DIR) / "LST_P95_hotseason.tif",
        unit_label="Index (0–100)",
        force_range=(0, 100),
        cmap_name="inferno",
        interp="bilinear",
        smooth_sigma=0.6,
        slum_color="#95A5A6",
        slum_linewidth=0.9,
        show_slum_legend=True,
        notes="Hot-season P95 LST standardized to 0–100; higher = hotter extremes.",
        data_sources="MODIS LST",
        save_name="FIG_4_1_LST_P95_hotseason_INDEX.png",
    )

# =============================================================================
# FIG 4-2: Heat & Rain bars
# save: FIG_4_2_Heat_Rain_means_slum_vs_non.png
# =============================================================================
def make_fig_4_2_heat_rain_bars():
    # optional inline p from Table_5-1 if present
    inline_p = {}
    f_heat = Path(OUT_DIR) / "Table_5-1_Heat_Slum_vs_Non_stats.csv"
    if f_heat.exists():
        dfh = pd.read_csv(f_heat)
        p = dfh[["p_value_ttest","p_value_mannwhitney"]].min(axis=1)
        m = {
            "LST P95 (hot season index)": "LST_P95_hotseason",
            "Heatwave days (≥P95)": "HeatwaveDays_P95",
        }
        for lab, pv in zip(dfh["indicator"], p):
            code = m.get(str(lab).strip())
            if code:
                inline_p[code] = float(pv)

    plot_slum_non_bar(
        csv_path=Path(OUT_DIR) / "slum_vs_non_slum_heat_rain.csv",
        title="Slum vs Non-slum: Heat & Rain",
        order=[
            "LST_P95_hotseason","HeatwaveDays_P95",
            "RR_Total_JJAS","RR_ExtremeDays_P99","RR_3DayMax_JJAS"
        ],
        save_name="FIG_4_2_Heat_Rain_means_slum_vs_non.png",
        notes=("Heat: LST P95 index & heatwave days (≥3 above P95). "
               "Rain: JJAS total (mm), P99 extreme days, 3-day max (mm)."),
        data_sources="MODIS LST; CHIRPS rainfall",
        label_map=LABEL_MAP,
        sig_csv_path=str(SIG_CSV),  # will add stars if available
        inline_pvalues=inline_p,
        wrap_width=22,
    )

# =============================================================================
# FIG 4-3: Total Rainfall JJAS (prefer index)
# save: FIG_4_3_RR_Total_JJAS.png
# =============================================================================
def make_fig_4_3_total_rain():
    tif_idx = _first_existing_in_outdir("RR_Total_JJAS_index.tif", "RR_Total_index.tif", "RR_Total_JJAS_IDX.tif")
    tif_raw = _first_existing_in_outdir("RR_Total_JJAS.tif")
    if tif_idx:
        plot_indicator_map(
            tif_idx, unit_label="Index (0–100)",
            force_range=(0, 100), cmap_name="inferno",
            slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
            notes="Monsoon-season total rainfall (JJAS), standardized when available.",
            data_sources="CHIRPS rainfall",
            save_name="FIG_4_3_RR_Total_JJAS.png",
        )
    elif tif_raw:
        plot_indicator_map(
            tif_raw, unit_label="mm",
            qclip=(2, 98), cmap_name="inferno",
            nodata_values=[0, 255, -9999],
            inpaint_mode="idw", idw_max_search=300, idw_smoothing=2,
            slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
            notes="Monsoon-season total rainfall (JJAS), raw mm.",
            data_sources="CHIRPS rainfall",
            save_name="FIG_4_3_RR_Total_JJAS.png",
        )

# =============================================================================
# FIG 4-4: 3-day Max JJAS (prefer index)
# save: FIG_4_4_RR_3DayMax_JJAS.png
# =============================================================================
def make_fig_4_4_3daymax():
    tif_idx = _first_existing_in_outdir("RR_3DayMax_JJAS_index.tif", "RR_3DayMax_index.tif")
    tif_raw = _first_existing_in_outdir("RR_3DayMax_JJAS.tif")
    if tif_idx:
        plot_indicator_map(
            tif_idx, unit_label="Index (0–100)",
            force_range=(0, 100), cmap_name="inferno",
            slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
            notes="Max 3-day cumulative rainfall in JJAS, standardized when available.",
            data_sources="CHIRPS rainfall",
            save_name="FIG_4_4_RR_3DayMax_JJAS.png",
        )
    elif tif_raw:
        plot_indicator_map(
            tif_raw, unit_label="mm",
            qclip=(2, 98), cmap_name="inferno",
            nodata_values=[0, 255, -9999],
            inpaint_mode="idw", idw_max_search=300, idw_smoothing=2,
            slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
            notes="Max 3-day cumulative rainfall in JJAS, raw mm.",
            data_sources="CHIRPS rainfall",
            save_name="FIG_4_4_RR_3DayMax_JJAS.png",
        )

# =============================================================================
# FIG 4-5 & 4-6: PM2.5 annual + index
# save: FIG_4_5_PM25_AnnualMean.png / FIG_4_6_PM25_index.png
# =============================================================================
def make_fig_4_5_6_pm25_maps():
    # 4-5
    plot_indicator_map(
        Path(OUT_DIR) / "PM25_AnnualMean.tif",
        unit_label="μg/m³",
        qclip=(2, 98), cmap_name="inferno",
        integer_ticks=True, interp="bilinear", smooth_sigma=0.6,
        slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
        notes="Annual mean PM2.5 concentration.",
        data_sources="Satellite-derived PM2.5 (2021–2023)",
        save_name="FIG_4_5_PM25_AnnualMean.png",
    )
    # 4-6
    plot_indicator_map(
        Path(OUT_DIR) / "PM25_index.tif",
        unit_label="Index (0–100)",
        force_range=(0, 100), cmap_name="inferno",
        interp="bilinear", smooth_sigma=0.6,
        slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
        notes="Standardized PM2.5 exposure index.",
        data_sources="Satellite-derived PM2.5 (2021–2023)",
        save_name="FIG_4_6_PM25_index.png",
    )

# =============================================================================
# FIG 4-7 & 4-8: PM2.5 seasonal means (shared scale)
# save: FIG_4_7_PM25_mean_hot_season.png / FIG_4_8_PM25_mean_monsoon_season.png
# =============================================================================
def make_fig_4_7_8_pm25_seasonal_maps():
    hot = Path(OUT_DIR) / "PM25_HotSeasonMean.tif"
    mon = Path(OUT_DIR) / "PM25_MonsoonMean.tif"
    if not (hot.exists() and mon.exists()):
        print("Missing PM2.5 seasonal rasters; skip FIG 4-7/4-8.")
        return
    ds_hot, a_hot = read_raster(str(hot))
    ds_mon, a_mon = read_raster(str(mon))
    city, _ = read_vectors(crs_epsg=ds_hot.crs.to_epsg())
    cm_hot = _city_mask(ds_hot, city)
    cm_mon = _city_mask(ds_mon, city)

    def _prep(a, m):
        x = a.astype(float).copy()
        for nv in (-9999, -32768, 65535, 0):
            x[x == nv] = np.nan
        x[~m] = np.nan
        return x

    h = _prep(a_hot, cm_hot)
    m = _prep(a_mon, cm_mon)
    vals = np.concatenate([h[np.isfinite(h)], m[np.isfinite(m)]]) if np.isfinite(h).any() or np.isfinite(m).any() else np.array([])
    if vals.size > 0:
        vmin, vmax = float(np.nanpercentile(vals, 2)), float(np.nanpercentile(vals, 98))
    else:
        vmin, vmax = 0.0, 1.0
    rng = (vmin, vmax)

    plot_indicator_map(
        hot, unit_label="μg/m³",
        force_range=rng, cmap_name="inferno",
        integer_ticks=True, interp="bilinear", smooth_sigma=0.6,
        nodata_values=[-9999, -32768, 65535, 0],
        slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
        notes="Mean PM2.5 during hot season (Mar–May). Shared color scale with FIG 4-8.",
        data_sources="Satellite-derived PM2.5 (2021–2023)",
        save_name="FIG_4_7_PM25_mean_hot_season.png",
    )
    plot_indicator_map(
        mon, unit_label="μg/m³",
        force_range=rng, cmap_name="inferno",
        integer_ticks=True, interp="bilinear", smooth_sigma=0.6,
        nodata_values=[-9999, -32768, 65535, 0],
        slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
        notes="Mean PM2.5 during monsoon season (Jun–Sep). Shared scale with FIG 4-7.",
        data_sources="Satellite-derived PM2.5 (2021–2023)",
        save_name="FIG_4_8_PM25_mean_monsoon_season.png",
    )

# =============================================================================
# FIG 4-9: PM2.5 bars
# save: FIG_4_9_PM25_index_and_annual_slum_vs_non.png
# =============================================================================
def make_fig_4_9_pm25_bars():
    plot_slum_non_bar(
        csv_path=Path(OUT_DIR) / "slum_vs_non_slum_PM25.csv",
        title="Slum vs Non-slum: PM2.5",
        order=["PM25_index","PM25_AnnualMean"],
        save_name="FIG_4_9_PM25_index_and_annual_slum_vs_non.png",
        notes="PM2.5 index (0–100) and annual mean (μg/m³).",
        data_sources="Satellite-derived PM2.5 (2021–2023)",
        label_map=LABEL_MAP,
        sig_csv_path=str(SIG_CSV),
        wrap_width=22,
    )

# =============================================================================
# FIG 4-10: CRI map (0–100)
# save: FIG_4_10_CRI_index.png
# =============================================================================
def make_fig_4_10_cri_map():
    plot_indicator_map(
        Path(OUT_DIR) / "CRI_grid.tif",
        unit_label="Index (0–100)",
        force_range=(0, 100), cmap_name="inferno",
        interp="bilinear", smooth_sigma=0.6,
        slum_color="#95A5A6", slum_linewidth=0.9, show_slum_legend=True,
        notes="Composite Risk Index: heat 0.4, rain 0.3, PM2.5 0.3.",
        data_sources="MODIS LST; CHIRPS; PM2.5 products",
        save_name="FIG_4_10_CRI_index.png",
    )

# =============================================================================
# FIG 4-11: CRI bars (indices 0–100)
# save: FIG_4_11_Indices_slum_vs_non.png
# =============================================================================
def make_fig_4_11_cri_bars():
    plot_slum_non_bar(
        csv_path=Path(OUT_DIR) / "slum_vs_non_slum_CRI.csv",
        title="Slum vs Non-slum: Indices",
        order=["heat_index","rain_index","pm25_index","CRI"],
        save_name="FIG_4_11_Indices_slum_vs_non.png",
        notes="Heat, Rain, PM2.5 indices and composite CRI (0–100).",
        data_sources="Derived from LST, CHIRPS, PM2.5",
        label_map=LABEL_MAP,
        sig_csv_path=str(SIG_CSV),
        wrap_width=22,
    )

# =============================================================================
# FIG 4-12: Radar (0–100 indices)
# save: FIG_4_12_Radar_slum_non.png
# =============================================================================
def make_fig_4_12_radar():
    radar_from_index_csv(
        csv_path=Path(OUT_DIR) / "slum_vs_non_slum_CRI.csv",
        indicators_order=("heat_index","rain_index","pm25_index","CRI"),
        axis_labels=("Heat","Rain","PM2.5","CRI"),
        save_name="FIG_4_12_Radar_slum_non.png",
    )

# =============================================================================
# FIG 4-13: High-risk area distribution (P80/P90/P95)
# save: FIG_4_13_CRI_highrisk_area_distribution.png
# =============================================================================
def make_fig_4_13_highrisk_area_distribution():
    tif = Path(OUT_DIR) / "CRI_grid.tif"
    ds, arr = read_raster(str(tif))
    arr = _clean(arr, ds.nodata)
    city, _ = read_vectors(crs_epsg=ds.crs.to_epsg())
    cm = _city_mask(ds, city)
    vals = arr[cm & np.isfinite(arr)]
    if vals.size == 0:
        print("No valid CRI pixels in city.")
        return
    A = _pix_area_m2(ds)
    pcts = [80, 90, 95]
    areas = []
    for q in pcts:
        thr = float(np.nanpercentile(vals, q))
        high = (arr >= thr) & cm
        areas.append(np.sum(high) * A / 1e6)

    x = np.arange(len(pcts))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.bar(x, areas, color="#7f8c8d")
    ax.set_xticks(x); ax.set_xticklabels([f"P{q}" for q in pcts])
    ax.set_ylabel("Area (km²)")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    for i, v in enumerate(areas):
        ax.text(i, v*1.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    savefig(FIG_DIR / "FIG_4_13_CRI_highrisk_area_distribution.png")
    plt.close(fig)

# =============================================================================
# FIG 4-14: High-risk overlap (Slum vs Non-slum), P80/P90/P95
# save: FIG_4_14_CRI_highrisk_overlap.png
# =============================================================================
def make_fig_4_14_highrisk_overlap_slum_non():
    tif = Path(OUT_DIR) / "CRI_grid.tif"
    ds, arr = read_raster(str(tif))
    arr = _clean(arr, ds.nodata)
    city, slums = read_vectors(crs_epsg=ds.crs.to_epsg())
    cm = _city_mask(ds, city)
    sm = features.rasterize([(g,1) for g in slums.geometry if g is not None and not g.is_empty],
                            out_shape=(ds.height, ds.width),
                            transform=ds.transform, fill=0, dtype="uint8").astype(bool)
    nm = cm & (~sm)

    vals = arr[cm & np.isfinite(arr)]
    if vals.size == 0:
        print("No valid CRI pixels in city.")
        return
    A = _pix_area_m2(ds)
    pcts = [80, 90, 95]
    sl, nn = [], []
    for q in pcts:
        thr = float(np.nanpercentile(vals, q))
        high = (arr >= thr) & cm
        sl.append(np.sum(high & sm) * A / 1e6)
        nn.append(np.sum(high & nm) * A / 1e6)

    x = np.arange(len(pcts)); w = 0.42
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    b1 = ax.bar(x - w/2, sl, width=w, color="#2d4a63", label="High-risk ∩ Slum (km²)")
    b2 = ax.bar(x + w/2, nn, width=w, color="#d97b2b", label="High-risk ∩ Non-slum (km²)")
    ax.set_xticks(x); ax.set_xticklabels([f"P{q}" for q in pcts])
    ax.set_ylabel("Area (km²)")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h*1.02, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    savefig(FIG_DIR / "FIG_4_14_CRI_highrisk_overlap.png")
    plt.close(fig)

# =============================================================================
# batch trigger
# =============================================================================
def make_all_paper_figs():
    make_fig_4_1_heat_map()
    make_fig_4_2_heat_rain_bars()
    make_fig_4_3_total_rain()
    make_fig_4_4_3daymax()
    make_fig_4_5_6_pm25_maps()
    make_fig_4_7_8_pm25_seasonal_maps()
    make_fig_4_9_pm25_bars()
    make_fig_4_10_cri_map()
    make_fig_4_11_cri_bars()
    make_fig_4_12_radar()
    make_fig_4_13_highrisk_area_distribution()
    make_fig_4_14_highrisk_overlap_slum_non()

if __name__ == "__main__":
    make_all_paper_figs()
