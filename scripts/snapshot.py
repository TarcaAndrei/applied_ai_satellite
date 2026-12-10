"""Cut a full-resolution square around a point, for one or more years, from Sentinel-2 (10 m,
2018-2026 except 2022) or Landsat (30 m, 1984-2026). For each year it picks the single date that
is clearest *inside the square* (checked with the satellite's own cloud mask, not the tile-wide
cloud cover) and reads only the pixels it needs.

    python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 20 --years 2018 2021 2025
    python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 20 --years 1985 1995 2005 2015 2025 --source landsat
    python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 20 --years 2018 2025 --months 05-09
    python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 4 --date 2025-07-26       # one given day
    python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 20 --date 2018-06-01/2018-08-31

Sources:
    sentinel  Earth Search `sentinel-2-c1-l2a`. 12 bands (sat.bands.L2A_BANDS order, EuroSAT without B10), 10 m.
    landsat   Microsoft Planetary Computer `landsat-c2-l2` (Landsat 4/5/7/8/9, Collection 2 Level-2).
              6 bands: blue, green, red, nir, swir1, swir2, 30 m. No account needed; download URLs are
              signed with a free anonymous token. Landsat 7 images after May 2003 have stripes of
              missing data; they count as not clear, so a Landsat 5/8/9 day is preferred when there is one.

Both are stored the same way: uint16, DN = surface reflectance x 10000 (offsets removed, as in
EuroSAT and scripts.download_cluj), 0 = no data. The square is the same in every year and aligned
to the 640 m patch grid (UTM 34N), so the years overlay pixel for pixel. Output in
dataset/<name>/images/ (default name from lat/lon/km; the Cluj square is --name cluj_images), the
layout scripts.predict_zone and scripts.label_app read:
    <date>.tif / <date>.png              Sentinel-2: all bands / RGB preview
    landsat_<date>.tif / .png            Landsat
    scenes.json                          which scene(s) were used per year and how clear the square was
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
import rasterio
import requests
from pyproj import Transformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sat.bands import L2A_BANDS, composite  # noqa: E402
from sat.eurosat import REPO_ROOT  # noqa: E402
from scripts.download_cluj import (ASSET, BOA_OFFSET_DN, CLEAR_SCL, COLLECTION, CRS, GDAL_ENV,  # noqa: E402
                                   PATCH, RES, STAC_URL, read_window)

DATASET_DIR = REPO_ROOT / "dataset"


# ---------------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Source:
    name: str
    stac_url: str
    collection: str
    bands: tuple[str, ...]          # names written to the GeoTIFF
    assets: tuple[str, ...]         # STAC asset per band
    rgb: tuple[str, str, str]       # band names for the PNG
    res: int                        # output pixel size (m)
    mask_asset: str
    clear: Callable[[np.ndarray], np.ndarray]    # mask raster -> bool clear pixels
    to_dn: Callable[[np.ndarray], np.ndarray]    # raw (C, H, W) -> reflectance x 10000, 0 = no data
    sign: Callable[[str], str] = lambda href: href
    prefix: str = ""                # output file prefix
    gdal_env: dict | None = None


def _s2_to_dn(raw: np.ndarray) -> np.ndarray:
    # c1-l2a: reflectance = DN * 1e-4 - 0.1, so reflectance x 10000 = DN - 1000
    out = np.clip(raw.astype(np.int32) - BOA_OFFSET_DN, 1, 65535)
    return np.where((raw > 0).all(0), out, 0).astype(np.uint16)


# Landsat Collection 2 Level-2 surface reflectance: reflectance = DN * 0.0000275 - 0.2
def _landsat_to_dn(raw: np.ndarray) -> np.ndarray:
    refl_x1e4 = raw.astype(np.float64) * 0.275 - 2000.0
    out = np.clip(np.round(refl_x1e4), 1, 65535)
    return np.where((raw > 0).all(0), out, 0).astype(np.uint16)


# QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow, 6 clear, 7 water
_LANDSAT_BAD = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5)
_LANDSAT_GOOD = (1 << 6) | (1 << 7)


def _landsat_clear(qa: np.ndarray) -> np.ndarray:
    qa = qa.astype(np.uint16)
    return ((qa & _LANDSAT_BAD) == 0) & ((qa & _LANDSAT_GOOD) != 0)


class _PlanetaryComputerToken:
    """Anonymous SAS token for Planetary Computer blob storage (valid ~1 h; refreshed after 30 min)."""
    URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"

    def __init__(self, collection: str):
        self.collection, self.token, self.fetched = collection, None, 0.0

    def __call__(self, href: str) -> str:
        if self.token is None or time.time() - self.fetched > 1800:
            r = requests.get(self.URL.format(collection=self.collection), timeout=60)
            r.raise_for_status()
            self.token, self.fetched = r.json()["token"], time.time()
        return f"{href}?{self.token}"


SOURCES = {
    "sentinel": Source(
        name="sentinel", stac_url=STAC_URL, collection=COLLECTION,
        bands=L2A_BANDS, assets=tuple(ASSET[b] for b in L2A_BANDS), rgb=("B04", "B03", "B02"),
        res=RES, mask_asset="scl", clear=lambda scl: np.isin(scl, CLEAR_SCL), to_dn=_s2_to_dn,
    ),
    "landsat": Source(
        name="landsat", stac_url="https://planetarycomputer.microsoft.com/api/stac/v1", collection="landsat-c2-l2",
        bands=("blue", "green", "red", "nir", "swir1", "swir2"),
        assets=("blue", "green", "red", "nir08", "swir16", "swir22"), rgb=("red", "green", "blue"),
        res=30, mask_asset="qa_pixel", clear=_landsat_clear, to_dn=_landsat_to_dn,
        sign=_PlanetaryComputerToken("landsat-c2-l2"), prefix="landsat_",
        # signed URLs end in a query string, so do not restrict GDAL to paths ending in .tif
        gdal_env={k: v for k, v in GDAL_ENV.items() if k != "CPL_VSIL_CURL_ALLOWED_EXTENSIONS"},
    ),
}


# ---------------------------------------------------------------------------------------------
def square_bounds(lat: float, lon: float, km: float, res: int) -> tuple[float, float, float, float]:
    """A square of about `km` km around (lat, lon) in UTM 34N. Its corners lie on the 640 m patch
    grid and its side is a whole number of `res` pixels (multiple of 640 m at 10 m, 1920 m at 30 m)."""
    step = math.lcm(PATCH * RES, res)
    cx, cy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lon, lat)
    side = max(step, round(km * 1000 / step) * step)
    x0 = round((cx - side / 2) / (PATCH * RES)) * PATCH * RES
    y0 = round((cy - side / 2) / (PATCH * RES)) * PATCH * RES
    return (x0, y0, x0 + side, y0 + side)


def find_scenes(src: Source, bounds, datetime: str, max_cloud: float):
    """Scenes intersecting the square, grouped by acquisition day: {day: [items that day]}."""
    import pystac_client
    from shapely.geometry import box, mapping
    from shapely.ops import transform

    to4326 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    geom = transform(to4326, box(*bounds))
    items = pystac_client.Client.open(src.stac_url).search(
        collections=[src.collection], intersects=mapping(geom), datetime=datetime,
        query={"eo:cloud_cover": {"lt": max_cloud}}).items()
    by_day = defaultdict(list)
    for it in items:
        by_day[it.properties["datetime"][:10]].append(it)
    return by_day


def clear_fraction(src: Source, items, bounds, n: int) -> float:
    """Fraction of the square that is clear on this day (scenes of the same day are combined)."""
    clear = np.zeros((n, n), bool)
    for it in items:
        mask = read_window(src.sign(it.assets[src.mask_asset].href), bounds, (n, n), "nearest")
        clear |= src.clear(mask)
    return float(clear.mean())


def pick_day(src: Source, by_day, bounds, n: int, candidates: int):
    """Among the `candidates` days with the lowest scene cloud cover, the one clearest inside the square."""
    ranked = sorted(by_day.items(), key=lambda kv: np.mean([i.properties["eo:cloud_cover"] for i in kv[1]]))
    best = None
    for day, items in ranked[:candidates]:
        frac = clear_fraction(src, items, bounds, n)
        platforms = ",".join(sorted({i.properties.get("platform", "?") for i in items}))
        print(f"    {day} [{platforms}]: {frac:6.1%} of the square clear")
        if best is None or frac > best[1]:
            best = (day, frac, items)
        if frac > 0.995:
            break
    return best


def read_day(src: Source, items, bounds, n: int) -> np.ndarray:
    """(bands, n, n) uint16 for one day; where scenes overlap, the first valid value is kept."""
    out = np.zeros((len(src.bands), n, n), np.uint16)
    for it in items:
        raw = np.stack([read_window(src.sign(it.assets[a].href), bounds, (n, n), "bilinear") for a in src.assets])
        img = src.to_dn(raw)
        fill = (out[0] == 0) & (img[0] > 0)
        out[:, fill] = img[:, fill]
    return out


def save(src: Source, img: np.ndarray, bounds, path: Path) -> None:
    from rasterio.transform import from_bounds

    n = img.shape[-1]
    plt.imsave(path.with_suffix(".png"), composite(img, src.rgb, source_bands=src.bands))
    with rasterio.open(path.with_suffix(".tif"), "w", driver="GTiff", width=n, height=n, count=len(src.bands),
                       dtype="uint16", crs=CRS, transform=from_bounds(*bounds, n, n), nodata=0,
                       compress="deflate", predictor=2, tiled=True) as dst:
        dst.write(img)
        dst.descriptions = src.bands


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--km", type=float, default=5.0, help="side of the square in km (rounded to the grid)")
    when = ap.add_mutually_exclusive_group(required=True)
    when.add_argument("--years", type=int, nargs="+", help="one picture per year, clearest day in --months")
    when.add_argument("--date", help="YYYY-MM-DD, or START/END (clearest day in the range)")
    ap.add_argument("--source", choices=sorted(SOURCES), default="sentinel")
    ap.add_argument("--months", default="06-08", help="with --years: first-last month, e.g. 06-08")
    ap.add_argument("--max-cloud", type=float, default=60.0, help="skip scenes with more scene-wide cloud (%%)")
    ap.add_argument("--candidates", type=int, default=6, help="days checked per year for clouds in the square")
    ap.add_argument("--name", help="output folder name under dataset/ (images go in its images/)")
    args = ap.parse_args()

    src = SOURCES[args.source]
    bounds = square_bounds(args.lat, args.lon, args.km, src.res)
    n = int((bounds[2] - bounds[0]) / src.res)
    km = n * src.res / 1000
    out_dir = DATASET_DIR / (args.name or f"{args.lat:.3f}_{args.lon:.3f}_{km:g}km") / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{src.name}: square {km:g} km = {n} x {n} px at {src.res} m, UTM 34N bounds {bounds}")
    print(f"output: {out_dir}")

    if args.years:
        m0, m1 = args.months.split("-")
        last = 31 if m1 in ("01", "03", "05", "07", "08", "10", "12") else 29 if m1 == "02" else 30
        periods = {str(y): f"{y}-{m0}-01T00:00:00Z/{y}-{m1}-{last}T23:59:59Z" for y in args.years}
    else:
        d = args.date
        periods = {d: d if "/" in d else f"{d}T00:00:00Z/{d}T23:59:59Z"}

    log_path = out_dir / "scenes.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    with rasterio.Env(**(src.gdal_env or GDAL_ENV)):
        for label, dt in periods.items():
            print(f"[{label}] searching {dt}")
            by_day = find_scenes(src, bounds, dt, args.max_cloud)
            if not by_day:
                print(f"[{label}] no scenes found")
                continue
            day, frac, items = pick_day(src, by_day, bounds, n, args.candidates)
            img = read_day(src, items, bounds, n)
            path = out_dir / f"{src.prefix}{day}"
            save(src, img, bounds, path)
            log[f"{src.prefix}{label}"] = {
                "source": src.name, "date": day, "clear_fraction": round(frac, 4),
                "platforms": sorted({i.properties.get("platform", "?") for i in items}),
                "scenes": [i.id for i in items], "res_m": src.res, "bands": list(src.bands),
                "bounds_utm34n": bounds}
            print(f"[{label}] {day}: {frac:.1%} clear -> {path}.png / .tif")
            log_path.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
