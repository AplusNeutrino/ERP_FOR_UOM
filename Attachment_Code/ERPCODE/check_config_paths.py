from pathlib import Path
import sys

try:
    import config
except Exception as e:
    print("Failed to import config:", repr(e))
    sys.exit(1)

def count_tifs(p: Path) -> int:
    return len(list(p.glob("*.tif"))) + len(list(p.glob("*.TIF")))

print("== Resolved key paths ==")
print("ROOT (parent of ERPCODE):", (Path(__file__).resolve().parent.parent).resolve())
print("DATA_DIR:", getattr(config, "DATA_DIR", None))
print("OUT_DIR :", getattr(config, "OUT_DIR", None))

print("\n== Vector files ==")
for name in ["CITY_BOUNDARY_FILE", "SLUMS_FILE"]:
    p = Path(getattr(config, name))
    print(f"{name}: {p}  | exists={p.exists()}")

print("\n== LST daily folders ==")
for i, p in enumerate(getattr(config, "LST_DAY_FOLDERS", []), 1):
    p = Path(p)
    print(f"LST[{i}]: {p}  | exists={p.exists()}  | tif_count={count_tifs(p)}")
    # show one example file
    ex = list(p.glob("*.tif"))[:3]
    if ex:
        print("  examples:", [str(x.name) for x in ex])

print("\n== CHIRPS 2023 folder ==")
p = Path(getattr(config, "CHIRPS_2023_DIR"))
print(f"{p}  | exists={p.exists()}  | tif_count={count_tifs(p)}")
ex = list(p.glob("*.tif"))[:3]
if ex:
    print("  examples:", [str(x.name) for x in ex])

print("\n== OUT_DIR (can be empty before first run) ==")
p = Path(getattr(config, "OUT_DIR"))
print(f"{p}  | exists={p.exists()}  | tif_count={count_tifs(p)}")
