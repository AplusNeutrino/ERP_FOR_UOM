from __future__ import annotations
from pathlib import Path
from typing import List
import os

from config import OUT_DIR, CITY_BOUNDARY_FILE, SLUMS_FILE
from plot_utils import (
    plot_raster_map,
    plot_cri_highrisk_overlay,
    plot_slum_non_bar,
)

FIG_DIR = Path(OUT_DIR) / "figs"


def _ensure_figdir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _maybe(path: Path) -> bool:
    return path.exists()


def maps_block():
    _ensure_figdir()

    pairs = [
        # (raster filename in OUT_DIR, output image name)
        ("CRI_grid.tif",           "CRI_grid_map.png"),
        ("LST_P95_hotseason.tif",  "LST_P95_hotseason_map.png"),
        ("RR_Total_JJAS.tif",      "RR_Total_JJAS_map.png"),
        ("PM25_index.tif",         "PM25_index_map.png"),
    ]
    for tif_name, fig_name in pairs:
        tif_path = Path(OUT_DIR) / tif_name
        if not _maybe(tif_path):
            continue
        out_png = FIG_DIR / fig_name
        plot_raster_map(
            raster_path=str(tif_path),
            city_boundary_file=str(CITY_BOUNDARY_FILE),
            slums_file=str(SLUMS_FILE),
            out_path=str(out_png),
            title=tif_name.replace(".tif", ""),
            cmap="inferno",
        )
        print("Saved map:", out_png)


def highrisk_overlays():
    _ensure_figdir()

    cri_path = Path(OUT_DIR) / "CRI_grid.tif"
    if not _maybe(cri_path):
        print("CRI_grid.tif not found; skip overlays.")
        return

    for level, bin_name, fig_name in [
        ("P90", "CRI_highrisk_P90.tif", "fig_5-15_CRI_highrisk_overlap_P90.png"),
        ("P95", "CRI_highrisk_P95.tif", "fig_5-15_CRI_highrisk_overlap_P95.png"),
    ]:
        bin_path = Path(OUT_DIR) / bin_name
        if not _maybe(bin_path):
            continue
        out_png = FIG_DIR / fig_name
        plot_cri_highrisk_overlay(
            cri_raster_path=str(cri_path),
            binary_mask_path=str(bin_path),
            city_boundary_file=str(CITY_BOUNDARY_FILE),
            slums_file=str(SLUMS_FILE),
            out_path=str(out_png),
            title=f"CRI high-risk {level}",
        )
        print("Saved overlay:", out_png)


def slum_non_bars():
    _ensure_figdir()

    # Heat & rain
    heat_rain_csv = Path(OUT_DIR) / "slum_vs_non_slum_heat_rain.csv"
    if _maybe(heat_rain_csv):
        out1 = FIG_DIR / "fig_5-3_heat_exposure_slum_vs_non.png"
        plot_slum_non_bar(
            csv_path=str(heat_rain_csv),
            indicator_name="LST_P95_hotseason",
            out_path=str(out1),
            title="Heat exposure: LST P95 (slum vs non-slum)",
        )
        print("Saved bar:", out1)

        out2 = FIG_DIR / "fig_heatwave_days_slum_vs_non.png"
        try:
            plot_slum_non_bar(
                csv_path=str(heat_rain_csv),
                indicator_name="HeatwaveDays_P95",
                out_path=str(out2),
                title="Heatwave days (slum vs non-slum)",
            )
            print("Saved bar:", out2)
        except Exception:
            pass

        # Rain example bar (total JJAS)
        out3 = FIG_DIR / "fig_rain_total_jjas_slum_vs_non.png"
        try:
            plot_slum_non_bar(
                csv_path=str(heat_rain_csv),
                indicator_name="RR_Total_JJAS",
                out_path=str(out3),
                title="Total rainfall JJAS (slum vs non-slum)",
            )
            print("Saved bar:", out3)
        except Exception:
            pass

    # PM2.5
    pm_csv = Path(OUT_DIR) / "slum_vs_non_slum_PM25.csv"
    if _maybe(pm_csv):
        out4 = FIG_DIR / "fig_pm25_index_slum_vs_non.png"
        try:
            plot_slum_non_bar(
                csv_path=str(pm_csv),
                indicator_name="PM25_index",
                out_path=str(out4),
                title="PM2.5 index (slum vs non-slum)",
            )
            print("Saved bar:", out4)
        except Exception:
            pass

    # CRI
    cri_csv = Path(OUT_DIR) / "slum_vs_non_slum_CRI.csv"
    if _maybe(cri_csv):
        out5 = FIG_DIR / "fig_cri_slum_vs_non.png"
        try:
            plot_slum_non_bar(
                csv_path=str(cri_csv),
                indicator_name="CRI",
                out_path=str(out5),
                title="Composite Risk Index (slum vs non-slum)",
            )
            print("Saved bar:", out5)
        except Exception:
            pass


def main():
    maps_block()
    highrisk_overlays()
    slum_non_bars()
    print("All figures saved under:", FIG_DIR)


if __name__ == "__main__":
    main()
