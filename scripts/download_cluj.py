"""Download Sentinel-2 L2A (Earth Search `sentinel-2-c1-l2a`) over Cluj county and build one
cloud-free summer median composite per year.

    python -m scripts.download_cluj --years 2018 2021 2025
    python -m scripts.download_cluj --years 2025 --test        # one 20 km window only, to check values

Output in dataset/cluj/:
    boundary.geojson                    Cluj county (geoBoundaries gbOpen ROU ADM1), EPSG:4326
    items_<year>.json                   the STAC items used (id, date, tile, cloud cover)
    s2_<year>_summer.tif                12 bands in sat.bands.L2A_BANDS order (EuroSAT order without B10),
                                        uint16, DN = reflectance x 10000 (the same convention as EuroSAT),
                                        0 = no valid observation. EPSG:32634, 10 m, grid aligned to 640 m.
    s2_<year>_summer_nobs.tif           uint8, number of clear observations behind each pixel's median

Choices (see PLAN.md, Phase 3):
- Collection 1 is processed with baseline >= 05.00 for every year: reflectance = DN * 0.0001 - 0.1.
  We subtract the 1000 DN offset here, so the output has no offset, like EuroSAT.
- Clear pixel = SCL class 4 (vegetation), 5 (bare soil) or 6 (water). Clouds, shadows, cirrus,
  snow, saturated/defective and "unclassified" pixels are dropped before the median.
- 20 m and 60 m bands are resampled to 10 m bilinearly; SCL with nearest neighbour.
- Snapshots, not every scene: per MGRS tile and month, only the --per-month least cloudy scene(s)
  (default 1, so 3 per tile for June-August). The median of these fills cloud gaps.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
import requests
from rasterio.windows import Window

from sat.bands import L2A_BANDS
from sat.eurosat import REPO_ROOT

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"
GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/ROU/ADM1/"
OUT_DIR = REPO_ROOT / "dataset" / "cluj"

CRS = "EPSG:32634"  # UTM 34N: all four MGRS tiles over Cluj (34TFS/FT/GS/GT) are in zone 34
RES = 10
PATCH = 64  # EuroSAT patch size; the grid origin is snapped to PATCH * RES = 640 m
WINDOW = 2048  # pixels per processing window (32 x 32 patches = 20.5 km); bigger = fewer HTTP opens

# Earth Search asset name for each band, in sat.bands.L2A_BANDS order.
ASSET = {
    "B01": "coastal", "B02": "blue", "B03": "green", "B04": "red", "B05": "rededge1",
    "B06": "rededge2", "B07": "rededge3", "B08": "nir", "B09": "nir09", "B11": "swir16",
    "B12": "swir22", "B8A": "nir08",
}
assert tuple(ASSET) == L2A_BANDS
BOA_OFFSET_DN = 1000  # c1: reflectance = DN * 1e-4 - 0.1
CLEAR_SCL = (4, 5, 6)

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MULTIPLEX="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    VSI_CACHE="TRUE",
    AWS_NO_SIGN_REQUEST="YES",
)


def get_boundary():
    import geopandas as gpd

    path = OUT_DIR / "boundary.geojson"
    if not path.exists():
        meta = requests.get(GEOBOUNDARIES_API, timeout=60).json()
        r = requests.get(meta["gjDownloadURL"], timeout=300)
        r.raise_for_status()
        counties = gpd.read_file(io.BytesIO(r.content))
        cluj = counties[counties.shapeName == "Cluj"][["shapeName", "shapeISO", "geometry"]]
        assert len(cluj) == 1, cluj
        cluj.to_crs("EPSG:4326").to_file(path, driver="GeoJSON")
    return gpd.read_file(path)


def grid_bounds(boundary) -> tuple[float, float, float, float]:
    """Boundary extent in UTM 34N, expanded outward to multiples of 640 m."""
    step = PATCH * RES
    x0, y0, x1, y1 = boundary.to_crs(CRS).total_bounds
    return (np.floor(x0 / step) * step, np.floor(y0 / step) * step,
            np.ceil(x1 / step) * step, np.ceil(y1 / step) * step)


def search(year: int, bbox4326, months: str, max_cloud: float, per_month: int):
    """Per MGRS tile and calendar month, the `per_month` scenes with the lowest cloud cover."""
    import pystac_client

    client = pystac_client.Client.open(STAC_URL)
    m0, m1 = months.split("-")
    items = list(client.search(
        collections=[COLLECTION], bbox=bbox4326,
        datetime=f"{year}-{m0}-01/{year}-{m1}-{31 if m1 in ('07', '08', '10', '12') else 30}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).items())
    groups: dict[tuple[str, str], list] = {}
    for it in items:
        key = (it.properties.get("grid:code", "?"), it.properties["datetime"][:7])
        groups.setdefault(key, []).append(it)
    kept = []
    for (tile, month), its in sorted(groups.items()):
        its.sort(key=lambda i: i.properties["eo:cloud_cover"])
        kept += its[:per_month]
        print(f"  {tile} {month}: {len(its)} scenes, keeping "
              + ", ".join(f"{i.properties['datetime'][:10]} ({i.properties['eo:cloud_cover']:.1f}% cloud)" for i in its[:per_month]))
    return kept


def read_window(href: str, bounds, shape, resampling) -> np.ndarray:
    """Read `bounds` (in CRS) of a COG into an array of `shape`, reprojected to our grid."""
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.transform import from_bounds

    dst_transform = from_bounds(*bounds, width=shape[1], height=shape[0])
    for attempt in range(6):  # network errors (DNS, timeouts) are retried with backoff
        try:
            # GDAL caches a failed open as "file does not exist"; a dummy query string (ignored
            # by S3 and Azure) makes a retry bypass that cache.
            url = href if attempt == 0 else f"{href}{'&' if '?' in href else '?'}retry={attempt}"
            with rasterio.open(url) as src:
                with WarpedVRT(src, crs=CRS, transform=dst_transform, width=shape[1], height=shape[0],
                               resampling=getattr(Resampling, resampling), nodata=0) as vrt:
                    return vrt.read(1)
        except rasterio.errors.RasterioIOError as e:
            if attempt == 5:
                raise
            print(f"  retry {attempt + 1} after: {str(e)[:120]}", flush=True)
            time.sleep(2 ** attempt)


def composite_window(items, bounds, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Median of the clear observations in one window: (12, H, W) uint16 and (H, W) uint8 counts."""
    from concurrent.futures import ThreadPoolExecutor
    from shapely.geometry import box, shape as to_shape
    from pyproj import Transformer

    h = w = WINDOW
    to4326 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    xs, ys = to4326.transform([bounds[0], bounds[2], bounds[0], bounds[2]], [bounds[1], bounds[1], bounds[3], bounds[3]])
    win_geom = box(min(xs), min(ys), max(xs), max(ys))
    items = [it for it in items if to_shape(it.geometry).intersects(win_geom)]
    if not items:
        return np.zeros((len(L2A_BANDS), h, w), np.uint16), np.zeros((h, w), np.uint8)

    def load(it):
        scl = read_window(it.assets["scl"].href, bounds, (h, w), "nearest")
        clear = np.isin(scl, CLEAR_SCL)
        if not clear.any():
            return None
        bands = np.stack([read_window(it.assets[ASSET[b]].href, bounds, (h, w), "bilinear") for b in L2A_BANDS])
        stack = bands.astype(np.float32)
        stack[:, ~clear | (bands == 0).any(0)] = np.nan
        return stack

    with ThreadPoolExecutor(max_workers=workers) as pool:
        stacks = [s for s in pool.map(load, items) if s is not None]
    if not stacks:
        return np.zeros((len(L2A_BANDS), h, w), np.uint16), np.zeros((h, w), np.uint8)
    cube = np.stack(stacks)  # (T, 12, H, W)
    nobs = np.isfinite(cube[:, 0]).sum(0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
        med = np.nanmedian(cube, axis=0)
    med = med - BOA_OFFSET_DN
    out = np.where(np.isfinite(med), np.clip(np.round(med), 1, 65535), 0).astype(np.uint16)
    return out, np.minimum(nobs, 255).astype(np.uint8)


def build_year(year: int, args, boundary) -> None:
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    x0, y0, x1, y1 = grid_bounds(boundary)
    if args.test:  # one window on the grid, centred near Cluj-Napoca (46.77N 23.59E)
        from pyproj import Transformer
        cx, cy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(23.59, 46.77)
        step = PATCH * RES
        x0 = x0 + np.floor((cx - WINDOW * RES / 2 - x0) / step) * step
        y1 = y1 - np.floor((y1 - cy - WINDOW * RES / 2) / step) * step
        x1, y0 = x0 + WINDOW * RES, y1 - WINDOW * RES
    width, height = int((x1 - x0) / RES), int((y1 - y0) / RES)
    transform = from_origin(x0, y1, RES, RES)
    print(f"[{year}] grid {width} x {height} px ({width * height * 1e-6:.0f} Mpx), origin ({x0:.0f}, {y1:.0f})")

    items = search(year, list(boundary.total_bounds), args.months, args.max_cloud, args.per_month)
    print(f"[{year}] {len(items)} scenes used")
    suffix = "_test" if args.test else ""
    (OUT_DIR / f"items_{year}{suffix}.json").write_text(json.dumps([
        {"id": it.id, "datetime": it.properties["datetime"], "tile": it.properties.get("grid:code"),
         "cloud_cover": it.properties["eo:cloud_cover"],
         "processing_baseline": it.properties.get("s2:processing_baseline")} for it in items], indent=1))

    inside = ~geometry_mask(boundary.to_crs(CRS).geometry, out_shape=(height, width), transform=transform)
    profile = dict(driver="GTiff", width=width, height=height, crs=CRS, transform=transform,
                   tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2,
                   BIGTIFF="IF_SAFER")
    img_path = OUT_DIR / f"s2_{year}_summer{suffix}.tif"
    nobs_path = OUT_DIR / f"s2_{year}_summer{suffix}_nobs.tif"
    tmp_img, tmp_nobs = img_path.with_suffix(".tif.part"), nobs_path.with_suffix(".tif.part")

    windows = [(r, c) for r in range(0, height, WINDOW) for c in range(0, width, WINDOW)]
    todo = [(r, c) for r, c in windows if args.test or inside[r:r + WINDOW, c:c + WINDOW].any()]
    print(f"[{year}] {len(todo)} of {len(windows)} windows of {WINDOW} px intersect the county")
    t0 = time.time()
    with rasterio.open(tmp_img, "w", count=len(L2A_BANDS), dtype="uint16", nodata=0, **profile) as dst, \
         rasterio.open(tmp_nobs, "w", count=1, dtype="uint8", **profile) as dst_n:
        dst.descriptions = L2A_BANDS
        dst.update_tags(collection=COLLECTION, year=str(year), months=args.months,
                        max_cloud=str(args.max_cloud), scenes=str(len(items)),
                        dn="reflectance x 10000, BOA offset removed", clear_scl=str(CLEAR_SCL))
        for k, (r, c) in enumerate(todo, 1):
            bounds = (x0 + c * RES, y1 - (r + WINDOW) * RES, x0 + (c + WINDOW) * RES, y1 - r * RES)
            img, nobs = composite_window(items, bounds, args.workers)
            hh, ww = min(WINDOW, height - r), min(WINDOW, width - c)
            win = Window(c, r, ww, hh)
            dst.write(img[:, :hh, :ww], window=win)
            dst_n.write(nobs[None, :hh, :ww], window=win)
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{year}] {k}/{len(todo)} windows, {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left",
                      flush=True)
    os.replace(tmp_img, img_path)
    os.replace(tmp_nobs, nobs_path)
    print(f"[{year}] wrote {img_path} and {nobs_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=[2018, 2021, 2025])
    ap.add_argument("--months", default="06-08", help="first-last month, e.g. 06-08 or 05-09")
    ap.add_argument("--max-cloud", type=float, default=20.0, help="scene-level eo:cloud_cover limit (%%)")
    ap.add_argument("--per-month", type=int, default=1, help="scenes kept per MGRS tile per month (least cloudy)")
    ap.add_argument("--workers", type=int, default=8, help="parallel scene reads per window")
    ap.add_argument("--test", action="store_true", help="one 20 km window over Cluj-Napoca only")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boundary = get_boundary()
    with rasterio.Env(**GDAL_ENV):
        for year in args.years:
            build_year(year, args, boundary)


if __name__ == "__main__":
    main()
