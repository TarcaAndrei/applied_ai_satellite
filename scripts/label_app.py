"""Build the ground truth of a zone by hand, starting from a model's predictions.

    python -m scripts.label_app                        # serves http://127.0.0.1:8765, zone cluj_images
    python -m scripts.label_app --port 8766            # another port (one per person if you each run one)
    python -m scripts.label_app --summary              # print how much has been reviewed, and exit

Over VS Code Remote-SSH, VS Code forwards the port by itself: open http://localhost:8765 in your
own browser (or in VS Code: "Simple Browser: Show"). The page asks for your name once.

Zone layout (dataset/<zone>/, see scripts.predict_zone):
    images/<date>.png                 what is shown (64 x 64 px = 640 m patches, sat.patches.tile grid)
    <run>/<date>_pred.csv             predictions of each model run, from scripts.predict_zone
    ground_truth/<date>.csv           the labels: one row per patch
        row, col, label, source, labeller, updated
        It starts as an exact copy of the --init-from run's predictions (source = that run's name;
        patches with too little valid data get an empty label). Each label set in the app rewrites
        its row at once, with source = "human". Only rows with source == "human" were checked by a
        person: score models only on those, or the score is partly the model against itself.
        Clearing a label puts the model's prediction back (source = the run again).
        The "copy labels from previous date" button copies all labels of the previous date onto this
        one, with source = "copy:<previous date>": a starting point, still unchecked for this date.
    ground_truth/backups/             the file as it was before each copy
    ground_truth/edits_log.csv        every change, never rewritten:
        ts, labeller, date, row, col, label, previous, previous_source, mode, guess_run, guess,
        guess_shown, note

Several people can label at once, one date each: opening a date claims it for that browser tab
(ground_truth/.claims.json). Others see that date read-only until the claim is released (switching
date, closing the tab, 10 min without activity) or lapses (2 min without the page's heartbeat).
The server refuses labels for a date someone else holds.

Two modes in the page:
    assisted  (default) the current labels and the model guesses are shown; Enter confirms the current
              label of the patch as correct (source becomes "human").
    blind     labels not yet checked by a person and the model guesses stay hidden until you label the
              patch. Use it for patches that will score the models, so the guesses cannot bias you.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel

from sat.eurosat import CLASSES, PATCH_SIZE
from scripts.predict_zone import CLASS_COLORS, DATASET_DIR, images_dir, run_dir

HTML_PATH = Path(__file__).with_suffix(".html")
EXTRA_LABELS = ("Unsure",)
HUMAN = "human"
NOT_RUNS = {"images", "ground_truth"}
GT_FIELDS = ("row", "col", "label", "source", "labeller", "updated")
LOG_FIELDS = ("ts", "labeller", "date", "row", "col", "label", "previous", "previous_source", "mode",
              "guess_run", "guess", "guess_shown", "note")

INIT_RUN = "dinov2_s_linear"   # set by --init-from
DEFAULT_ZONE = "cluj_images"   # set by --zone
_thread_lock = threading.Lock()
CLAIM_TTL = 120     # s: a date stays claimed this long after the last heartbeat (the page sends one every 30 s)


# ---------------------------------------------------------------------------------------------
# Zone data
# ---------------------------------------------------------------------------------------------
def zones() -> list[str]:
    return sorted(p.name for p in DATASET_DIR.iterdir() if (p / "images").is_dir() and dates(p.name))


def dates(zone: str) -> list[str]:
    """Sentinel-2 dates of a zone (Landsat images have no predictions and a different pixel size)."""
    return sorted(p.stem for p in images_dir(zone).glob("*.png") if not p.stem.startswith("landsat_"))


def runs(zone: str) -> list[str]:
    """Model runs with predictions in this zone (dataset/<zone>/<run>/<date>_pred.csv)."""
    return sorted(p.name for p in (DATASET_DIR / zone).iterdir()
                  if p.is_dir() and p.name not in NOT_RUNS and any(p.glob("*_pred.csv")))


def check(zone: str, date: str | None = None) -> None:
    """Only names that exist on disk get through (they end up in file paths)."""
    if zone not in zones():
        raise HTTPException(404, f"unknown zone {zone!r}")
    if date is not None and date not in dates(zone):
        raise HTTPException(404, f"unknown date {date!r} for zone {zone!r}")


@lru_cache(maxsize=12)
def rgb(zone: str, date: str) -> np.ndarray:
    """(H, W, 3) uint8 preview written by scripts.snapshot (same composite as the overlays)."""
    return np.asarray(Image.open(images_dir(zone) / f"{date}.png").convert("RGB"))


def grid(zone: str, date: str) -> tuple[int, int]:
    h, w = rgb(zone, date).shape[:2]
    return h // PATCH_SIZE, w // PATCH_SIZE


def read_pred(zone: str, run: str, date: str) -> pd.DataFrame | None:
    path = run_dir(zone, run) / f"{date}_pred.csv"
    return pd.read_csv(path).sort_values(["row", "col"]).reset_index(drop=True) if path.exists() else None


def image_response(img: Image.Image, fmt: str = "PNG", **kw) -> Response:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return Response(buf.getvalue(), media_type=f"image/{fmt.lower()}",
                    headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------------------------
def gt_dir(zone: str) -> Path:
    return DATASET_DIR / zone / "ground_truth"


def _share(path: Path, mode: int = 0o666) -> None:
    """Let teammates (other users on the server) write the files too."""
    try:
        os.chmod(path, mode)
    except PermissionError:  # someone else owns it; they made it writable already
        pass


@contextmanager
def gt_lock(zone: str):
    """One writer at a time, also across copies of the app run by different people."""
    gt_dir(zone).mkdir(exist_ok=True)
    _share(gt_dir(zone), 0o777)
    with _thread_lock, open(gt_dir(zone) / ".lock", "a") as f:
        _share(gt_dir(zone) / ".lock")
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def model_labels(zone: str, date: str) -> pd.DataFrame:
    """The --init-from run's prediction per patch ("" where the patch has too little valid data)."""
    pred = read_pred(zone, INIT_RUN, date)
    if pred is None:
        raise HTTPException(404, f"no {INIT_RUN} predictions for {zone} {date} to start the ground truth from "
                                 f"(run: python -m scripts.predict_zone --zone {zone} --run {INIT_RUN})")
    return pd.DataFrame({"row": pred.row, "col": pred.col, "label": pred.pred.where(pred.valid, ""),
                         "source": INIT_RUN, "labeller": "", "updated": ""})


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, columns=list(GT_FIELDS))
    _share(tmp)
    os.replace(tmp, path)


def _read_gt_unlocked(zone: str, date: str) -> pd.DataFrame:
    path = gt_dir(zone) / f"{date}.csv"
    if not path.exists():
        _write_atomic(model_labels(zone, date), path)
    return pd.read_csv(path, dtype={"label": str, "source": str, "labeller": str, "updated": str},
                       keep_default_na=False).sort_values(["row", "col"]).reset_index(drop=True)


def read_gt(zone: str, date: str) -> pd.DataFrame:
    """Ground truth of one date, created from the model's predictions the first time it is needed."""
    with gt_lock(zone):
        return _read_gt_unlocked(zone, date)


def load_ground_truth(zone: str = DEFAULT_ZONE, human_only: bool = True) -> pd.DataFrame:
    """All dates' ground truth in one table (with a date column); by default only human-checked rows."""
    frames = [pd.read_csv(p, dtype={"label": str}, keep_default_na=False).assign(date=p.stem)
              for p in sorted(gt_dir(zone).glob("*.csv")) if p.name != "edits_log.csv"]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[*GT_FIELDS, "date"])
    return df[df.source == HUMAN].reset_index(drop=True) if human_only else df


# ---------------------------------------------------------------------------------------------
# Date claims: one person labels a date at a time
# ---------------------------------------------------------------------------------------------
# ground_truth/.claims.json = {date: {labeller, session, since, seen}}; session is one browser tab.
# A claim lapses CLAIM_TTL s after its last heartbeat, so a closed or crashed tab frees the date.
def _claims_path(zone: str) -> Path:
    return gt_dir(zone) / ".claims.json"


def _read_claims_unlocked(zone: str) -> dict:
    try:
        claims = json.loads(_claims_path(zone).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        claims = {}
    now = time.time()
    return {d: c for d, c in claims.items() if now - c["seen"] < CLAIM_TTL}


def _write_claims_unlocked(zone: str, claims: dict) -> None:
    tmp = _claims_path(zone).with_suffix(".tmp")
    tmp.write_text(json.dumps(claims, indent=1))
    _share(tmp)
    os.replace(tmp, _claims_path(zone))


def _holds(claims: dict, date: str, labeller: str, session: str) -> bool:
    """True if this tab may write to `date`, taking the claim if it is free.

    The same person in another tab of theirs takes the claim over (the old tab then becomes read-only).
    """
    c = claims.get(date)
    if c is not None and c["session"] != session and c["labeller"] != labeller:
        return False
    now = time.time()
    since = c["since"] if c is not None and c["session"] == session else now
    for d in [d for d, o in claims.items() if o["session"] == session and d != date]:
        del claims[d]  # a tab works on one date at a time
    claims[date] = {"labeller": labeller, "session": session, "since": since, "seen": now}
    return True


def _public(claims: dict) -> dict:
    return {d: {"labeller": c["labeller"], "since": c["since"]} for d, c in claims.items()}


class ClaimIn(BaseModel):
    zone: str
    date: str = ""       # "" = release whatever this tab holds
    labeller: str = ""
    session: str


# ---------------------------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------------------------
class LabelIn(BaseModel):
    labeller: str
    zone: str
    date: str
    row: int
    col: int
    label: str          # a class, "Unsure", or "" = put the model's prediction back
    mode: str
    guess_run: str = ""
    guess: str = ""
    guess_shown: bool = False
    note: str = ""
    session: str = ""


app = FastAPI(title="ground truth labelling")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PATH.read_text()  # read per request, so editing the page needs no restart


@app.get("/api/meta")
def meta(zone: str | None = None) -> dict:
    all_zones = zones()
    if not all_zones:
        raise HTTPException(404, f"no zone in {DATASET_DIR} has an images/ folder")
    zone = zone or (DEFAULT_ZONE if DEFAULT_ZONE in all_zones else all_zones[0])
    check(zone)
    ds = dates(zone)
    rows, cols = grid(zone, ds[0])
    return {"zone": zone, "zones": all_zones, "dates": ds, "runs": runs(zone), "init_run": INIT_RUN,
            "rows": rows, "cols": cols, "patch": PATCH_SIZE, "classes": CLASSES, "extra": EXTRA_LABELS,
            "colors": CLASS_COLORS}


@app.get("/api/preds/{zone}/{date}")
def preds(zone: str, date: str) -> dict:
    """Per run: predicted class index per patch (row-major, -1 = too little valid data) and confidence."""
    check(zone, date)
    out = {}
    for run in runs(zone):
        df = read_pred(zone, run, date)
        if df is None:
            continue
        idx = df.pred.map({c: i for i, c in enumerate(CLASSES)}).where(df.valid, -1)
        out[run] = {"pred": idx.astype(int).tolist(), "conf": df.confidence.round(3).tolist()}
    return out


@app.get("/api/truth/{zone}/{date}")
def truth(zone: str, date: str) -> dict:
    """Current ground truth, row-major: label, whether a person set it, and who."""
    check(zone, date)
    df = read_gt(zone, date)
    return {"label": df.label.tolist(), "human": (df.source == HUMAN).tolist(), "labeller": df.labeller.tolist(),
            "source": df.source.tolist()}


@app.post("/api/claim")
def claim(x: ClaimIn) -> dict:
    """Claim (or keep claiming: the heartbeat) a date for this tab. Returns who holds every date."""
    check(x.zone, x.date)
    if not x.labeller.strip() or not x.session:
        raise HTTPException(400, "labeller and session are needed")
    with gt_lock(x.zone):
        claims = _read_claims_unlocked(x.zone)
        ok = _holds(claims, x.date, x.labeller.strip(), x.session)
        _write_claims_unlocked(x.zone, claims)
    return {"ok": ok, "holder": _public(claims).get(x.date), "claims": _public(claims)}


@app.post("/api/release")
def release(x: ClaimIn) -> dict:
    check(x.zone)
    with gt_lock(x.zone):
        claims = _read_claims_unlocked(x.zone)
        claims = {d: c for d, c in claims.items() if c["session"] != x.session}
        _write_claims_unlocked(x.zone, claims)
    return {"claims": _public(claims)}


@app.post("/api/labels")
def set_label(x: LabelIn) -> dict:
    check(x.zone, x.date)
    rows, cols = grid(x.zone, x.date)
    labeller = x.labeller.strip()
    if not labeller:
        raise HTTPException(400, "labeller name is empty")
    if not (0 <= x.row < rows and 0 <= x.col < cols):
        raise HTTPException(400, "patch out of range")
    if x.label not in (*CLASSES, *EXTRA_LABELS, ""):
        raise HTTPException(400, f"unknown label {x.label!r}")
    if x.mode not in ("blind", "assisted"):
        raise HTTPException(400, f"unknown mode {x.mode!r}")
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    i = x.row * cols + x.col

    with gt_lock(x.zone):
        claims = _read_claims_unlocked(x.zone)
        if not _holds(claims, x.date, labeller, x.session):
            c = claims[x.date]
            raise HTTPException(409, f"{c['labeller']} is labelling {x.date} now; nothing was saved")
        _write_claims_unlocked(x.zone, claims)
        gt = _read_gt_unlocked(x.zone, x.date)
        assert (gt.row[i], gt.col[i]) == (x.row, x.col), "ground truth rows are not in grid order"
        before = gt.loc[i, ["label", "source"]].tolist()
        if x.label:
            gt.loc[i, ["label", "source", "labeller", "updated"]] = [x.label, HUMAN, labeller, ts]
        else:  # back to the model's prediction
            cols_ = list(GT_FIELDS[2:])
            gt.loc[i, cols_] = model_labels(x.zone, x.date).loc[i, cols_].tolist()
        _write_atomic(gt, gt_dir(x.zone) / f"{x.date}.csv")

        _append_log(x.zone, [{
            "ts": ts, "labeller": labeller, "date": x.date, "row": x.row, "col": x.col,
            "label": x.label, "previous": before[0], "previous_source": before[1], "mode": x.mode,
            "guess_run": x.guess_run, "guess": x.guess, "guess_shown": x.guess_shown,
            "note": x.note.replace("\n", " ")}])
    r = gt.loc[i]
    return {"label": r.label, "human": r.source == HUMAN, "labeller": r.labeller}


def _append_log(zone: str, rows: list[dict]) -> None:
    log = gt_dir(zone) / "edits_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, restval="")
        if new:
            w.writeheader()
        _share(log)
        w.writerows(rows)


def previous_date(zone: str, date: str) -> str | None:
    ds = dates(zone)
    i = ds.index(date)
    return ds[i - 1] if i > 0 else None


class CopyIn(BaseModel):
    zone: str
    date: str
    labeller: str
    session: str


@app.post("/api/copy_previous")
def copy_previous(x: CopyIn) -> dict:
    """Copy all labels of the previous date (every patch) onto this date.

    The copies get source "copy:<previous date>": they are a starting point, not checked for this
    image (the land may have changed), so they count as unchecked until someone confirms them.
    The file as it was is saved to ground_truth/backups/ first.
    """
    check(x.zone, x.date)
    labeller = x.labeller.strip()
    prev = previous_date(x.zone, x.date)
    if prev is None:
        raise HTTPException(400, f"{x.date} is the first date; there is nothing before it")
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with gt_lock(x.zone):
        claims = _read_claims_unlocked(x.zone)
        if not _holds(claims, x.date, labeller, x.session):
            raise HTTPException(409, f"{claims[x.date]['labeller']} is labelling {x.date} now; nothing was copied")
        _write_claims_unlocked(x.zone, claims)
        src = _read_gt_unlocked(x.zone, prev)
        gt = _read_gt_unlocked(x.zone, x.date)
        take = np.ones(len(src), bool)
        replaced_human = int(((gt.source == HUMAN).to_numpy() & take).sum())

        backups = gt_dir(x.zone) / "backups"
        backups.mkdir(exist_ok=True)
        _share(backups, 0o777)
        backup = backups / f"{x.date}_before_copy_{ts.replace(':', '')}.csv"
        gt.to_csv(backup, index=False, columns=list(GT_FIELDS))
        _share(backup)

        log_rows = [{"ts": ts, "labeller": labeller, "date": x.date, "row": int(gt.row[i]), "col": int(gt.col[i]),
                     "label": src.label[i], "previous": gt.label[i], "previous_source": gt.source[i],
                     "mode": "copy", "note": f"copied from {prev} ({src.source[i]} {src.labeller[i]})".strip()}
                    for i in np.flatnonzero(take)]
        gt.loc[take, ["label", "labeller"]] = src.loc[take, ["label", "labeller"]].to_numpy()
        gt.loc[take, "source"] = f"copy:{prev}"
        gt.loc[take, "updated"] = ts
        _write_atomic(gt, gt_dir(x.zone) / f"{x.date}.csv")
        _append_log(x.zone, log_rows)
    return {"previous": prev, "copied": int(take.sum()), "replaced_human": replaced_human, "backup": backup.name}


@app.get("/api/overview/{zone}/{date}.jpg")
def overview(zone: str, date: str, size: int = 992) -> Response:
    check(zone, date)
    img = Image.fromarray(rgb(zone, date))
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    return image_response(img, "JPEG", quality=88)


@app.get("/api/patch/{zone}/{date}/{row}/{col}.png")
def patch(zone: str, date: str, row: int, col: int, context: int = 1) -> Response:
    """The patch with `context` patches of neighbours on each side (black outside the image)."""
    check(zone, date)
    rows, cols = grid(zone, date)
    if not (0 <= row < rows and 0 <= col < cols and 0 <= context <= 3):
        raise HTTPException(400, "patch or context out of range")
    p, img = PATCH_SIZE, rgb(zone, date)
    side = (2 * context + 1) * p
    out = np.zeros((side, side, 3), np.uint8)
    y0, x0 = (row - context) * p, (col - context) * p
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + side, rows * p), min(x0 + side, cols * p)
    out[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
    return image_response(Image.fromarray(out))


def summary() -> None:
    for zone in zones():
        df = load_ground_truth(zone, human_only=False)
        if df.empty:
            continue
        hum = df[df.source == HUMAN]
        print(f"== {zone}: {len(hum)} of {len(df)} patches checked by a person")
        if hum.empty:
            continue
        print(hum.groupby(["labeller", "date"]).size().unstack(fill_value=0).to_string())
        print(hum.label.value_counts().to_string())


def main() -> None:
    global INIT_RUN, DEFAULT_ZONE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", default=DEFAULT_ZONE, help="zone the page opens (folder in dataset/)")
    ap.add_argument("--init-from", default=INIT_RUN, help="run whose predictions a new ground_truth/<date>.csv copies")
    ap.add_argument("--host", default="127.0.0.1", help="keep 127.0.0.1 on the shared server; VS Code forwards it")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--summary", action="store_true", help="print how much is checked and exit")
    args = ap.parse_args()
    INIT_RUN, DEFAULT_ZONE = args.init_from, args.zone
    if args.summary:
        summary()
        return
    import uvicorn
    print(f"[label_app] open http://localhost:{args.port} (ground truth in {gt_dir(DEFAULT_ZONE)})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
