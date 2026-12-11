"""ESA WorldCover 2021 (v200) labels for the Cluj square: one label per 64 x 64 px patch.

    python -m scripts.worldcover

Same approach as the Cluj snapshots (scripts.snapshot): the square is the one shared by the
Sentinel-2 snapshots in dataset/cluj_images/images/ (read from the tifs themselves), the map is read straight from the public S3 bucket
(no account; only the window we need) with scripts.download_cluj.read_window, reprojected onto the
same 10 m UTM 34N grid, and cut with sat.patches.tile into the same 31 x 31 patches, so patch
(row, col) matches the hand labels in ground_truth/ and the model predictions.

- Resampling is nearest neighbour: the values are class codes, so averaging them would invent classes.
- Patch label = the WorldCover class covering the most pixels of the patch (no-data ignored);
  a tie goes to the lower class code, so the result is reproducible.
- `group` maps that label to the 5 coarse groups of scripts.eval_cluj (PLAN.md, Phase 4);
  WorldCover classes with no EuroSAT counterpart become "other".

Output in dataset/cluj_images/worldcover/ (kept apart from ground_truth/, so it never mixes with
the hand labels):
    2021.csv   row, col, label, group, fraction (share of the patch the label covers),
               then the share of every WorldCover class in the patch
    2021.tif   the WorldCover map cut to the square (uint8 class codes, 0 = no data)
    2021.png   the map in the official WorldCover colours, with the patch grid
    2021_patches.png  one colour per patch (its label), with the grid and a legend
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.transform import from_bounds

from sat.eurosat import REPO_ROOT
from sat.patches import tile
from scripts.download_cluj import CRS, GDAL_ENV, PATCH, RES, read_window

ZONE_DIR = REPO_ROOT / "dataset" / "cluj_images"
OUT_DIR = ZONE_DIR / "worldcover"
BUCKET = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
VERSIONS = {2020: "v100", 2021: "v200"}

# code: (name, 5-group of scripts.eval_cluj, official colour)
CLASSES = {
    10: ("Tree cover", "forest", (0, 100, 0)),
    20: ("Shrubland", "grass", (255, 187, 34)),
    30: ("Grassland", "grass", (255, 255, 76)),
    40: ("Cropland", "crops", (240, 150, 255)),
    50: ("Built-up", "built_up", (250, 0, 0)),
    60: ("Bare / sparse vegetation", "other", (180, 180, 180)),
    70: ("Snow and ice", "other", (240, 240, 240)),
    80: ("Permanent water bodies", "water", (0, 100, 200)),
    90: ("Herbaceous wetland", "other", (0, 150, 160)),
    95: ("Mangroves", "other", (0, 207, 117)),
    100: ("Moss and lichen", "other", (250, 230, 160)),
}
CODES = np.array(sorted(CLASSES))


def tile_url(year: int, lat: int, lon: int) -> str:
    """The 3 x 3 degree tile whose south-west corner is (lat, lon)."""
    v = VERSIONS[year]
    name = f"N{lat:02d}E{lon:03d}" if lat >= 0 and lon >= 0 else None
    if name is None:
        raise NotImplementedError("only the north-east quadrant is needed here")
    return f"{BUCKET}/{v}/{year}/map/ESA_WorldCover_10m_{year}_{v}_{name}_Map.tif"


def tiles_for(bounds) -> list[tuple[int, int]]:
    """South-west corners of every 3-degree tile the square touches."""
    from pyproj import Transformer

    to4326 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = bounds
    lons, lats = to4326.transform([x0, x0, x1, x1], [y0, y1, y0, y1])
    lat_lo, lat_hi = int(np.floor(min(lats) / 3) * 3), int(np.floor(max(lats) / 3) * 3)
    lon_lo, lon_hi = int(np.floor(min(lons) / 3) * 3), int(np.floor(max(lons) / 3) * 3)
    return [(la, lo) for la in range(lat_lo, lat_hi + 1, 3) for lo in range(lon_lo, lon_hi + 1, 3)]


def read_map(year: int, bounds) -> np.ndarray:
    """WorldCover class codes on our grid, (H, W) uint8, 0 = no data."""
    h = int(round((bounds[3] - bounds[1]) / RES))
    w = int(round((bounds[2] - bounds[0]) / RES))
    out = np.zeros((h, w), np.uint8)
    for lat, lon in tiles_for(bounds):
        url = tile_url(year, lat, lon)
        print(f"reading {url}", flush=True)
        part = read_window(url, bounds, (h, w), "nearest")
        out = np.where(out == 0, part, out)  # tiles do not overlap; fill where still empty
    return out


def patch_labels(wc: np.ndarray) -> pd.DataFrame:
    patches, rows, cols = tile(wc[None])
    flat = patches.reshape(len(patches), -1)
    counts = np.stack([(flat == c).sum(1) for c in CODES], axis=1)  # (N, 11)
    valid = counts.sum(1)
    unknown = set(np.unique(wc)) - set(CODES) - {0}
    if unknown:
        raise ValueError(f"unexpected WorldCover codes: {sorted(unknown)}")
    share = counts / np.maximum(valid, 1)[:, None]
    best = counts.argmax(1)  # argmax returns the first maximum = lowest code on a tie
    label = np.array([CLASSES[c][0] for c in CODES[best]], dtype=object)
    group = np.array([CLASSES[c][1] for c in CODES[best]], dtype=object)
    label[valid == 0] = ""
    group[valid == 0] = ""
    df = pd.DataFrame({
        "row": np.repeat(np.arange(rows), cols),
        "col": np.tile(np.arange(cols), rows),
        "label": label,
        "group": group,
        "fraction": np.where(valid > 0, share[np.arange(len(best)), best], 0).round(4),
    })
    for i, c in enumerate(CODES):
        df[CLASSES[c][0]] = share[:, i].round(4)
    return df


def save_png(wc: np.ndarray, path) -> None:
    lut = np.zeros((256, 3), np.uint8)
    for c, (_, _, rgb) in CLASSES.items():
        lut[c] = rgb
    img = lut[wc]
    img[::PATCH, :] = 0  # patch grid lines
    img[:, ::PATCH] = 0
    Image.fromarray(img).save(path)


def save_patch_png(df: pd.DataFrame, path, title: str) -> None:
    """One colour per patch (its predominant class), with the patch grid and a legend with counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    by_name = {name: rgb for _, (name, _, rgb) in CLASSES.items()}
    rows, cols = df["row"].max() + 1, df["col"].max() + 1
    img = np.full((rows, cols, 3), 255, np.uint8)  # white = no data
    for r, c, lab in df[["row", "col", "label"]].itertuples(index=False):
        if isinstance(lab, str) and lab:
            img[r, c] = by_name[lab]

    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, cols), minor=True)
    ax.set_yticks(np.arange(-0.5, rows), minor=True)
    ax.grid(which="minor", color="black", linewidth=0.3)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(0, cols, 5))
    ax.set_yticks(range(0, rows, 5))
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    ax.set_title(title)
    counts = df["label"].value_counts()
    handles = [Patch(facecolor=np.array(by_name[n]) / 255, edgecolor="black", label=f"{n} ({k})")
               for n, k in counts.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2021, choices=sorted(VERSIONS))
    args = ap.parse_args()

    # The square of the Sentinel-2 snapshots (all years share it; the Landsat ones use a 30 m grid).
    s2 = sorted(p for p in (ZONE_DIR / "images").glob("20*.tif"))
    all_bounds = set()
    for p in s2:
        with rasterio.open(p) as src:
            if src.crs != CRS or src.res != (RES, RES):
                raise ValueError(f"{p.name}: {src.crs}, {src.res} m, expected {CRS} at {RES} m")
            all_bounds.add(tuple(int(v) for v in src.bounds))
    if len(all_bounds) != 1:
        raise ValueError(f"the Sentinel-2 snapshots do not share one square: {all_bounds}")
    bounds = all_bounds.pop()

    with rasterio.Env(**GDAL_ENV):
        wc = read_map(args.year, bounds)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h, w = wc.shape
    with rasterio.open(OUT_DIR / f"{args.year}.tif", "w", driver="GTiff", height=h, width=w, count=1,
                       dtype="uint8", crs=CRS, transform=from_bounds(*bounds, w, h), nodata=0,
                       compress="deflate") as dst:
        dst.write(wc, 1)
    save_png(wc, OUT_DIR / f"{args.year}.png")

    df = patch_labels(wc)
    df.to_csv(OUT_DIR / f"{args.year}.csv", index=False)
    save_patch_png(df, OUT_DIR / f"{args.year}_patches.png",
                   f"Cluj, ESA WorldCover {args.year}: predominant class per 640 m patch")

    print(f"square {bounds}, {h}x{w} px, no-data pixels: {(wc == 0).mean():.2%}")
    print(f"{len(df)} patches -> {OUT_DIR}")
    print(df["label"].value_counts().to_string())
    print(df["group"].value_counts().to_string())
    print(f"pure patches (>= 70% one class): {(df['fraction'] >= 0.7).sum()}")


if __name__ == "__main__":
    main()
