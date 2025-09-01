from __future__ import annotations
import sys
from pathlib import Path
from config import OUT_DIR

import build_indicators_and_tables
import build_pm25_and_tables
import compose_cri
import cri_highrisk_overlap
import sig_tests
import make_figures

from make_figures_extended import make_all_paper_figs

def _ok(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def main():
    print("==> STEP 1/6: Heat & Rain indicators + tables")
    build_indicators_and_tables.main()

    print("==> STEP 2/6: PM2.5 indicators + tables")
    build_pm25_and_tables.main()

    print("==> STEP 3/6: Compose CRI + tables")
    compose_cri.main()

    print("==> STEP 4/6: CRI high-risk binaries + coverage tables")
    cri_highrisk_overlap.main()

    print("==> STEP 5/6: Significance tests (slum vs non-slum)")
    sig_tests.main()

    print("==> STEP 6/6: Figures")
    make_figures.main()
    make_all_paper_figs()
    
    print("\nAll done. Outputs in:", Path(OUT_DIR).resolve())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Pipeline failed:", repr(e))
        sys.exit(1)
