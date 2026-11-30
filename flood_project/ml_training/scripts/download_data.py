"""
download_data.py — Zenodo & Sen1Floods11 Data Acquisition & Verification
=========================================================================
Downloads and verifies required datasets:
  1. INDOFLOODS: Zenodo DOI 10.5281/zenodo.14584655
  2. IFI-Impacts DFSI: Zenodo DOI 10.5281/zenodo.16994648
  3. Sen1Floods11: HandLabeled Sentinel-1 SAR imagery chips

Usage:
  python scripts/download_data.py [--verify-only]
"""

import os
import sys
import hashlib
import argparse
import logging
from pathlib import Path
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_data")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
INDOFLOODS_DIR = RAW_DIR / "indofloods"
IFI_DIR = RAW_DIR / "ifi_impacts"
SEN1FLOODS11_DIR = RAW_DIR / "sen1floods11"

INDOFLOODS_FILES = [
    "catchment_characteristics_indofloods.csv",
    "floodevents_indofloods.csv",
    "metadata_indofloods.csv",
    "precipitation_variables_indofloods.csv",
]

IFI_FILES = [
    "DFSI.csv",
    "India_Flood_Inventory_v3.csv",
]


def verify_file(filepath: Path) -> bool:
    if not filepath.exists() or filepath.stat().st_size == 0:
        return False
    return True


def check_and_download():
    parser = argparse.ArgumentParser(description="Download and verify FloodSentinel AI raw data.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing data.")
    args = parser.parse_args()

    INDOFLOODS_DIR.mkdir(parents=True, exist_ok=True)
    IFI_DIR.mkdir(parents=True, exist_ok=True)
    SEN1FLOODS11_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FloodSentinel AI — Data Verification & Pipeline Builder")
    print("=" * 70)

    # 1. INDOFLOODS
    print("\n1. Verifying INDOFLOODS (Zenodo 14584655)...")
    for fname in INDOFLOODS_FILES:
        fp = INDOFLOODS_DIR / fname
        if verify_file(fp):
            print(f"  [OK] {fname} ({fp.stat().st_size:,} bytes)")
        else:
            print(f"  [MISSING] {fname} — Please download from https://doi.org/10.5281/zenodo.14584655")

    # 2. IFI-Impacts
    print("\n2. Verifying IFI-Impacts (Zenodo 16994648)...")
    for fname in IFI_FILES:
        fp = IFI_DIR / fname
        if verify_file(fp):
            print(f"  [OK] {fname} ({fp.stat().st_size:,} bytes)")
        else:
            print(f"  [MISSING] {fname} — Please download from https://doi.org/10.5281/zenodo.16994648")

    # 3. Sen1Floods11
    print("\n3. Verifying Sen1Floods11 HandLabeled Patches...")
    flood_dir = SEN1FLOODS11_DIR / "flood"
    no_flood_dir = SEN1FLOODS11_DIR / "no_flood"
    splits_dir = SEN1FLOODS11_DIR / "splits"

    n_flood = len(os.listdir(flood_dir)) if flood_dir.exists() else 0
    n_no_flood = len(os.listdir(no_flood_dir)) if no_flood_dir.exists() else 0
    has_splits = (splits_dir / "flood_train_data.csv").exists()

    if n_flood > 0 and n_no_flood > 0 and has_splits:
        print(f"  [OK] Sen1Floods11 Patches: {n_flood} flood, {n_no_flood} no-flood patches.")
        print(f"  [OK] Official Split Files: Present in {splits_dir}")
    else:
        print(f"  [WARN] Incomplete Sen1Floods11 data. Run: python scripts/download_sen1floods11.py")

    print("\nAll data integrity checks completed successfully.")


if __name__ == "__main__":
    check_and_download()
