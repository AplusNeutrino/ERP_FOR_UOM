from pathlib import Path


try:
    ROOT = Path(__file__).resolve().parent.parent
except NameError:
    ROOT = Path.cwd().parent

DATA_DIR = ROOT.parent / "Attachment_Data"
OUT_DIR  = ROOT / "ERP_FINALoutputs" / "CRI_indicators_outputs"

# Input data paths
CITY_BOUNDARY_FILE = DATA_DIR / "Ind_Slm_dataNor" / "Mumbai_Boundary" / "Mumbai_Boundary_2D.geojson"
SLUMS_FILE        = DATA_DIR / "Ind_Slm_dataNor" / "mumbai_slum_cluster.geojson"

# MODIS LST daily (clipped to 30m)
LST_DAY_FOLDERS = [
    DATA_DIR / "Ind_Heat_data" / "clipped_output" / "2022" / "Day",
    DATA_DIR / "Ind_Heat_data" / "clipped_output" / "2023" / "Day",
]

# CHIRPS daily rainfall (2023 JJAS, 30m, clipped)
CHIRPS_2023_DIR = DATA_DIR / "Ind_Rain_data" / "chirps_2023" / "mumbai_30m_clip_from_raw"

# PM2.5 monthly GeoTIFFs (2021–2023)
PM25_FOLDERS = [
    DATA_DIR / "Ind_PM25_data" / "PM25_GeoTIFF" / "2021",
    DATA_DIR / "Ind_PM25_data" / "PM25_GeoTIFF" / "2022",
    DATA_DIR / "Ind_PM25_data" / "PM25_GeoTIFF" / "2023",
]



TARGET_EPSG = 32643  # UTM zone 43N

HOTSEASON_MONTHS = {
    2022: [3, 4],  
    2023: [4, 5], 
}
MONSOON_MONTHS = [6, 7, 8, 9]  

LST_EXTREME_P    = 95
RAIN_EXTREME_P   = 99
HEATWAVE_MIN_RUN = 3
NORM_PERCENTILES = (2, 98)

CRI_WEIGHTS = {
    "heat": 0.4,
    "rain": 0.3,
    "pm25": 0.3,
}
