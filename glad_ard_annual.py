#!/usr/bin/env python3

# =============================================================================
# GLAD ARD — Direct-to-Annual Composite + Tile Merge (No Intermediate Files)
# =============================================================================
# For each year:
#   1. Downloads each 16-day composite per tile into RAM
#   2. Uses Band 8 (QA) to mask invalid pixels
#   3. Collects all clear observations, takes per-band MEDIAN
#   4. Saves per-tile annual composite temporarily
#   5. Merges all 4 tiles into one seamless annual GeoTIFF
#   6. Deletes per-tile files — only merged file kept
#
# OUTPUT: glad_ard_downloads/annual_merged/<YEAR>_annual_merged.tif
#
# TILES (2x2 grid):
#   027E_01S  028E_01S
#   027E_02S  028E_02S
#
# QA BAND 8 CLEAR: 1,2,6,11,12,14,15,16,17
# INTERVAL FORMULA: ID = (Year-1980)*23 + composite (1-23)
#   ID 47   = Jan 1982
#   ID 714  = Jan 2011  (START)
#   ID 828  = Dec 2015  (END — 5 years)
#   ID 1058 = Dec 2025
# =============================================================================

import os
import csv
import time
import numpy as np
import requests
import rasterio
from rasterio.io import MemoryFile
from rasterio.merge import merge
from collections import defaultdict

# =============================================================================
# CONFIG
# =============================================================================
# Parse CSV properly; utf-8-sig strips the UTF-8 BOM on the first line
with open("gladARDtiles.csv", encoding="utf-8-sig") as _f:
    TILES = [(row[0].strip(), row[1].strip()) for row in csv.reader(_f) if len(row) >= 2]

START_INTERVAL = 714   # Jan 2011
END_INTERVAL   = 828   # Dec 2015  (5 years)
MIN_CLEAR_PCT  = 10

OUTPUT_BASE   = os.path.expanduser("~/Downloads/glad_ard_downloads")
MERGED_DIR    = os.path.join(OUTPUT_BASE, "annual_merged")
TEMP_TILE_DIR = os.path.join(OUTPUT_BASE, "_temp_tiles")  # deleted after merge

USERNAME = "glad"
PASSWORD = "ardpas"
BASE_URL = "https://glad.umd.edu/dataset/glad_ard2"

CLEAR_QF   = {1, 2, 6, 11, 12, 14, 15, 16, 17}
N_SPECTRAL = 7
# =============================================================================

def interval_to_year(interval_id):
    return 1980 + (interval_id - 1) // 23

def intervals_by_year(start, end):
    by_year = defaultdict(list)
    for i in range(start, end + 1):
        by_year[interval_to_year(i)].append(i)
    return by_year

def download_to_memory(url, username, password):
    try:
        r = requests.get(url, auth=(username, password), timeout=60)
        if r.status_code == 200:
            return r.content
        return None
    except Exception:
        return None

def build_tile_annual(tile_name, lat, year, interval_ids, output_path):
    """
    Build annual median composite for one tile.
    Downloads 16-day files to RAM, applies QA mask, computes median.
    Saves result to output_path.
    Returns True if file was created, False if no data.
    """
    if os.path.exists(output_path):
        print(f"    [SKIP] {tile_name}/{year} tile already exists")
        return True

    clear_stack = []
    valid_stack = []
    profile = None
    kept = 0

    for interval_id in interval_ids:
        url = f"{BASE_URL}/{lat}/{tile_name}/{interval_id}.tif"
        data = download_to_memory(url, USERNAME, PASSWORD)

        if data is None:
            continue

        try:
            with MemoryFile(data) as memfile:
                with memfile.open() as src:
                    qf = src.read(8).astype(np.uint8)
                    clear_mask = np.isin(qf, list(CLEAR_QF))
                    clear_pct = clear_mask.sum() / clear_mask.size * 100

                    if clear_pct < MIN_CLEAR_PCT:
                        print(f"      [{interval_id}] {clear_pct:.1f}% clear — skipped", flush=True)
                        continue

                    if profile is None:
                        profile = src.profile.copy()

                    bands = src.read(list(range(1, N_SPECTRAL + 1)))
                    bands_masked = bands * clear_mask[np.newaxis, :, :]
                    clear_stack.append(bands_masked)
                    valid_stack.append(clear_mask)
                    kept += 1
                    print(f"      [{interval_id}] {clear_pct:.1f}% clear — added ({kept})", flush=True)

        except Exception as e:
            print(f"      [{interval_id}] ERROR: {e}", flush=True)
            continue

        del data

    if not clear_stack:
        print(f"    No usable data for {tile_name}/{year}")
        return False

    print(f"    Computing median from {kept} composites...", flush=True)

    stack = np.array(clear_stack, dtype=np.float32)
    valid = np.array(valid_stack, dtype=bool)
    rows, cols = stack.shape[2], stack.shape[3]
    output_bands = np.zeros((N_SPECTRAL, rows, cols), dtype=np.uint16)
    has_data = None

    for b in range(N_SPECTRAL):
        band_float = stack[:, b, :, :].astype(np.float32)
        band_float[~valid] = np.nan
        median_band = np.nanmedian(band_float, axis=0)
        if b == 0:
            has_data = np.isfinite(median_band)
        output_bands[b] = np.where(np.isfinite(median_band),
                                   median_band.astype(np.uint16), 0)

    del stack, valid

    profile.update(count=N_SPECTRAL, nodata=0, dtype='uint16',
                   compress='lzw', predictor=2)

    with rasterio.open(output_path, 'w', **profile) as dst:
        for b in range(N_SPECTRAL):
            dst.write(output_bands[b], b + 1)

    filled_pct = has_data.sum() / has_data.size * 100
    print(f"    Tile saved: {os.path.basename(output_path)} | {filled_pct:.1f}% filled")
    return True

def merge_tiles(tile_paths, output_path):
    """Merge multiple tile GeoTIFFs into one seamless mosaic."""
    src_files = []
    try:
        for p in tile_paths:
            src_files.append(rasterio.open(p))

        mosaic, transform = merge(src_files)

        profile = src_files[0].profile.copy()
        profile.update(
            count=mosaic.shape[0],
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            transform=transform,
            compress='lzw',
            predictor=2,
            nodata=0
        )

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(mosaic)

        size_mb = os.path.getsize(output_path) / 1e6
        print(f"  MERGED: {os.path.basename(output_path)} | {size_mb:.1f}MB")

    finally:
        for src in src_files:
            src.close()

def main():
    os.makedirs(MERGED_DIR, exist_ok=True)
    os.makedirs(TEMP_TILE_DIR, exist_ok=True)

    by_year = intervals_by_year(START_INTERVAL, END_INTERVAL)
    years = sorted(by_year.keys())

    print("=" * 60)
    print(" GLAD ARD — Annual Composite + Tile Merge")
    print(f" Tiles     : {len(TILES)} tiles")
    print(f" Years     : {years[0]}–{years[-1]} ({len(years)} years)")
    print(f" Min clear : {MIN_CLEAR_PCT}%")
    print(f" Output    : {MERGED_DIR}")
    print("=" * 60)
    run_start = time.time()

    for year in years:
        merged_path = os.path.join(MERGED_DIR, f"{year}_annual_merged.tif")

        if os.path.exists(merged_path):
            print(f"\n[SKIP] {year} merged file already exists")
            continue

        print(f"\n{'='*55}")
        print(f" Year: {year}")
        print(f"{'='*55}")

        tile_paths = []

        year_start = time.time()
        for tile_name, lat in TILES:
            print(f"\n  Tile: {tile_name}")
            tile_out = os.path.join(TEMP_TILE_DIR, f"{tile_name}_{year}.tif")
            success = build_tile_annual(tile_name, lat, year,
                                        by_year[year], tile_out)
            if success and os.path.exists(tile_out):
                tile_paths.append(tile_out)

        if not tile_paths:
            print(f"  No tiles available for {year} — skipping merge")
            continue

        print(f"\n  Merging {len(tile_paths)}/{len(TILES)} tiles...")
        merge_tiles(tile_paths, merged_path)

        # Delete temp tile files — only keep merged
        for p in tile_paths:
            try:
                os.remove(p)
            except Exception:
                pass

        year_elapsed = time.time() - year_start
        print(f"  Year {year} done in {year_elapsed/60:.1f} min")

    total_elapsed = time.time() - run_start
    print("\n" + "=" * 60)
    print(" ALL DONE")
    print(f" Total time : {total_elapsed/3600:.1f} hours")
    print(f" Output     : {MERGED_DIR}/<YEAR>_annual_merged.tif")
    print("=" * 60)

if __name__ == "__main__":
    main()
