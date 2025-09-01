from __future__ import annotations
from pathlib import Path
import os
import re
import glob
import pandas as pd

from config import LST_DAY_FOLDERS


def _parse_date_from_name(fname: str):
    b = os.path.basename(fname)

    m = re.search(r"(\d{4})\.(\d{2})\.(\d{2})", b)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return pd.Timestamp(y, mo, d)

    m = re.search(r"(\d{4})(\d{2})(\d{2})", b)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return pd.Timestamp(y, mo, d)

    m = re.search(r"A(\d{4})(\d{3})", b, flags=re.IGNORECASE)
    if m:
        y, doy = int(m.group(1)), int(m.group(2))
        return pd.Timestamp(y, 1, 1) + pd.Timedelta(days=doy - 1)

    return None


def main():
    folders = [str(p) for p in LST_DAY_FOLDERS]
    files = []
    for f in folders:
        files.extend(glob.glob(os.path.join(f, "*.tif")))
    files.sort()

    rows = []
    for f in files:
        dt = _parse_date_from_name(f)
        rows.append({"file": os.path.basename(f), "parsed_date": dt})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False, justify="left"))


if __name__ == "__main__":
    main()
