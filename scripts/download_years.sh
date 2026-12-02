#!/usr/bin/env bash
# One image per year (the clearest summer day) of the same square, from Sentinel-2 or Landsat.
# Edit the settings below, then run from the project folder:
#
#     bash scripts/download_years.sh
#
# Output: dataset/zones/$NAME/<date>.tif + .png (Sentinel-2, 12 bands, 10 m)
#         dataset/zones/$NAME/landsat_<date>.tif + .png (Landsat, 6 bands, 30 m), scenes.json
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- settings ---------------------------------------------------------------
SOURCE=sentinel           # sentinel: 10 m, 2018-2026 (no 2022) | landsat: 30 m, 1984-2026
LAT=46.77                 # centre of the square (Cluj-Napoca)
LON=23.59
KM=20                     # side of the square, in km
YEARS="2020 2021 2023 2024"   # 2022 is missing from the archive
MONTHS=06-08              # season to pick from (06-08 = June to August)
NAME=cluj_city            # output folder: dataset/zones/$NAME/
# -----------------------------------------------------------------------------

mkdir -p dataset/zones
python -u -m scripts.snapshot --lat "$LAT" --lon "$LON" --km "$KM" \
    --years $YEARS --months "$MONTHS" --name "$NAME" --source "$SOURCE" 2>&1 \
    | grep -v "^  retry" | tee -a "dataset/zones/${NAME}_${SOURCE}.log"
