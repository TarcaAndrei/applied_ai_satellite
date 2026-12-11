"""Built-up change between two images of the same place: the Change tab of ui/app.py.

Each image is classified as in the Classify tab. A patch's built-up probability is
P(Industrial) + P(Residential). Highway is left out on purpose: on Cluj it is mostly rural patches
crossed by a road, and it flips between years (notebooks/02_cluj_showcase.ipynb, sections 2-4).

- new built-up: P < low in the "before" image and P > high in the "after" image
- reverse flag: P > high before and P < low after. Real loss of buildings is rare, so the number of
  reverse flags is a rough count of the false changes to expect among the new ones. On the 8 Cluj
  images (DINOv2, 0.3 / 0.7) pairs one year apart give about 5 forward and 3 reverse flags;
  2018 -> 2026 gives 23 forward and 3 reverse.

The two images must be on the same pixel grid (same size, CRS and transform, as the snapshots of
one zone from scripts.snapshot are), otherwise patch (row, col) is not the same place in both.
Dates are read from the file names (scripts.snapshot writes <YYYY-MM-DD>.tif); images far apart in
the season give more false changes, because crops and grass change colour over the summer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from sat.eurosat import CLASSES, PATCH_SIZE

BUILDINGS: tuple[str, ...] = ("Industrial", "Residential")
BUILDINGS_IDX = [CLASSES.index(c) for c in BUILDINGS]
DEFAULT_LOW, DEFAULT_HIGH = 0.3, 0.7
MAX_SEASON_GAP_DAYS = 31

NEW, REVERSE, NONE, NO_DATA = "new built-up", "reverse (built-up -> other)", "", "no data"
NEW_COLOR = (1.0, 0.0, 0.85)        # magenta outline
REVERSE_COLOR = (0.0, 0.85, 1.0)    # cyan outline


# --------------------------------------------------------------------------- input checks
@dataclass(frozen=True)
class Grid:
    """Pixel grid of a GeoTIFF: CRS (None if not georeferenced), affine transform (a, b, c, d, e, f), size."""
    crs: str | None
    transform: tuple[float, ...] | None
    width: int
    height: int


def same_grid(a: Grid, b: Grid) -> tuple[bool, str]:
    """(ok, message). Sizes must match; CRS and transform too when both files have them."""
    if (a.width, a.height) != (b.width, b.height):
        return False, (f"The images have different sizes ({a.width} x {a.height} px vs {b.width} x {b.height} px), "
                       "so their patches do not cover the same places. Use two snapshots of the same zone.")
    if a.crs is None or b.crs is None or a.transform is None or b.transform is None:
        return True, "At least one image has no georeference; only the sizes could be checked."
    if a.crs != b.crs:
        return False, f"The images are in different coordinate systems ({a.crs} vs {b.crs})."
    pixel = max(abs(a.transform[0]), abs(a.transform[4]), 1e-9)
    if not np.allclose(a.transform, b.transform, rtol=0, atol=0.01 * pixel):
        shift = np.hypot(a.transform[2] - b.transform[2], a.transform[5] - b.transform[5])
        return False, (f"The images are not on the same grid (origins {shift:.0f} m apart, or different pixel size), "
                       "so their patches do not cover the same places. Use two snapshots of the same zone.")
    return True, ""


_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def date_from_name(path: str | Path) -> date | None:
    """The date in a snapshot's file name (YYYY-MM-DD), or None."""
    m = _DATE_RE.search(Path(path).name)
    if not m:
        return None
    try:
        return date(*map(int, m.groups()))
    except ValueError:
        return None


def season_gap_days(a: date, b: date) -> int:
    """Days between the two dates' positions in the year, ignoring the year (Dec 30 and Jan 2 are 3 days apart)."""
    def doy(x: date) -> int:  # day of year in a common (non-leap) year, so leap years do not shift it
        return date(2001, x.month, min(x.day, 28) if x.month == 2 else x.day).timetuple().tm_yday
    d = abs(doy(a) - doy(b))
    return min(d, 365 - d)


def date_notes(a: date | None, b: date | None, max_days: int = MAX_SEASON_GAP_DAYS) -> list[str]:
    """Warnings about the two dates: unknown, far apart in the season, or in the wrong order."""
    if a is None or b is None:
        return ["The date of an image could not be read from its file name (expected YYYY-MM-DD), so the season "
                "could not be checked. Images from different months give more false changes."]
    notes = []
    gap = season_gap_days(a, b)
    if gap > max_days:
        notes.append(f"The images are {gap} days apart in the season ({a:%d %b} vs {b:%d %b}). Crops and grass "
                     "change colour over the year, so expect more false changes; images from the same month work "
                     "best.")
    if a >= b:
        notes.append(f"The 'before' image ({a}) is not older than the 'after' image ({b}).")
    return notes


# --------------------------------------------------------------------------- change
def p_buildings(proba: np.ndarray) -> np.ndarray:
    """(N, 10) class probabilities in CLASSES order -> (N,) P(Industrial) + P(Residential)."""
    return np.asarray(proba)[:, BUILDINGS_IDX].sum(axis=1)


def change_table(proba_before: np.ndarray, proba_after: np.ndarray, valid_before: np.ndarray,
                 valid_after: np.ndarray, cols: int, low: float = DEFAULT_LOW,
                 high: float = DEFAULT_HIGH) -> pd.DataFrame:
    """One row per patch: built-up probability in both images, its rise, and the outcome."""
    if not 0 <= low < high <= 1:
        raise ValueError(f"need 0 <= low < high <= 1, got low={low}, high={high}")
    if proba_before.shape != proba_after.shape:
        raise ValueError(f"different patch grids: {proba_before.shape} vs {proba_after.shape}")
    pb, pa = p_buildings(proba_before), p_buildings(proba_after)
    valid = np.asarray(valid_before, bool) & np.asarray(valid_after, bool)
    new = valid & (pb < low) & (pa > high)
    rev = valid & (pb > high) & (pa < low)
    outcome = np.select([~valid, new, rev], [NO_DATA, NEW, REVERSE], NONE)
    r, c = np.divmod(np.arange(len(pb)), cols)
    names = np.array(CLASSES)
    return pd.DataFrame({
        "row": r, "col": c, "y0": r * PATCH_SIZE, "x0": c * PATCH_SIZE, "valid": valid,
        "pred_before": names[proba_before.argmax(1)], "pred_after": names[proba_after.argmax(1)],
        "p_built_before": pb.round(4), "p_built_after": pa.round(4), "rise": (pa - pb).round(4),
        "outcome": outcome,
    })


def ranked(table: pd.DataFrame, outcome: str = NEW) -> pd.DataFrame:
    """Flagged patches, largest change first."""
    t = table[table["outcome"] == outcome]
    return t.sort_values("rise", ascending=outcome != NEW)


def summary_text(table: pd.DataFrame, low: float, high: float) -> str:
    n_new = int((table.outcome == NEW).sum())
    n_rev = int((table.outcome == REVERSE).sum())
    n_valid = int(table.valid.sum())
    lines = [f"**{n_new} patch{'es' if n_new != 1 else ''} flagged as new built-up** of {n_valid} with data in both "
             f"images: P(Industrial + Residential) below {low:.2f} before and above {high:.2f} after.",
             "",
             f"**Noise estimate: {n_rev} reverse flag{'s' if n_rev != 1 else ''}** (built-up before, not after). "
             "Buildings rarely disappear, so this is a rough count of the false changes to expect among the "
             f"{n_new}."]
    if n_new == 0:
        lines.append("No new built-up at these thresholds; loosen them to see weaker changes.")
    elif n_rev >= n_new:
        lines.append("There are as many reverse flags as new ones, so the list is **mostly noise**. Try images "
                     "from the same month or stricter thresholds.")
    elif n_rev > 0.5 * n_new:
        lines.append("Reverse flags are more than half of the new ones: expect many false changes in the list.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- pictures
def _to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def outline_flags(rgb: np.ndarray, table: pd.DataFrame, width: int = 3, grid: bool = True) -> np.ndarray:
    """RGB image (H, W, 3, float in [0, 1]) with new built-up patches outlined in magenta and reverse flags in
    cyan, as uint8."""
    out = rgb.copy()
    s = PATCH_SIZE
    if grid:
        out[::s, :] = 0.7 * out[::s, :] + 0.3
        out[:, ::s] = 0.7 * out[:, ::s] + 0.3
    for outcome, color in ((REVERSE, REVERSE_COLOR), (NEW, NEW_COLOR)):
        for y0, x0 in zip(table.loc[table.outcome == outcome, "y0"], table.loc[table.outcome == outcome, "x0"]):
            box = out[y0:y0 + s, x0:x0 + s]
            box[:width, :] = box[-width:, :] = color
            box[:, :width] = box[:, -width:] = color
    return _to_uint8(out)


def before_after_thumb(rgb_before: np.ndarray, rgb_after: np.ndarray, y0: int, x0: int,
                       scale: int = 3, gap: int = 4) -> np.ndarray:
    """One patch in both images, side by side (before | after), enlarged `scale` times, as uint8."""
    s = PATCH_SIZE
    a, b = rgb_before[y0:y0 + s, x0:x0 + s], rgb_after[y0:y0 + s, x0:x0 + s]
    pair = np.concatenate([a, np.ones((s, gap, 3)), b], axis=1)
    return _to_uint8(np.kron(pair, np.ones((scale, scale, 1))))
