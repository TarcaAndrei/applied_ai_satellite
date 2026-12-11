"""Gradio app: classify a Sentinel-2 image into EuroSAT land-cover classes, patch by patch.

    python -m ui.app                  # http://localhost:7860
    python -m ui.app --share          # also a temporary public gradio.live link
    python -m ui.app --port 8080

Pick a model (DINOv2 linear head, ResNet-18, XGBoost on 82 or on 20 features; weights from weights/), upload a 12-band L2A
GeoTIFF from scripts.snapshot (or a 13-band EuroSAT patch), or pick one already in
dataset/<zone>/images/. Click a patch on the map to see its class probabilities.

The Change tab takes two images of the same zone ("before" and "after") and lists the patches that became
built-up, with a noise estimate (see ui/change.py).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # allow `python ui/app.py` as well as `python -m ui.app`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

from sat.eurosat import CLASSES, PATCH_SIZE, REPO_ROOT  # noqa: E402
from scripts.predict_zone import CLASS_COLORS, NO_DATA_COLOR  # noqa: E402
from ui import change as ch  # noqa: E402
from ui import inference as inf  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset"
MAX_GALLERY = 60  # change candidates shown as before/after thumbnails
MAX_PREVIEW = 4000  # longest side (px) of the images sent to the browser; analysis stays at full size


def _scale(shape) -> float:
    """How much a full-size image is shrunk for display (1.0 = not shrunk)."""
    h, w = shape[:2]
    return max(1.0, max(h, w) / MAX_PREVIEW)


def _preview(img: np.ndarray) -> np.ndarray:
    """Downscale a uint8 image so its longest side is at most MAX_PREVIEW px (display only). Keeps the
    browser payload small and stays under WebP/JPEG's 16383 px limit."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.dtype.kind == "f" else arr.astype(np.uint8)
    s = _scale(arr.shape)
    if s == 1.0:
        return arr
    h, w = arr.shape[:2]
    return np.asarray(PILImage.fromarray(arr).resize((round(w / s), round(h / s)), PILImage.Resampling.LANCZOS))


def dataset_images() -> list[str]:
    """Sentinel-2 snapshots already on disk, as paths relative to dataset/."""
    tifs = sorted(p for p in DATASET_DIR.glob("*/images/*.tif") if not p.stem.startswith("landsat_"))
    return [str(p.relative_to(DATASET_DIR)) for p in tifs]


def legend_html(counts: dict[str, int] | None = None) -> str:
    items = [(c, CLASS_COLORS[c]) for c in CLASSES] + [("no data", NO_DATA_COLOR)]
    chips = []
    for name, color in items:
        n = "" if counts is None else f" <b>{counts.get(name, 0)}</b>"
        chips.append(f'<span style="display:inline-flex;align-items:center;gap:6px;margin:3px 14px 3px 0;">'
                     f'<span style="width:14px;height:14px;background:{color};border:1px solid #888;'
                     f'border-radius:3px;display:inline-block"></span>{name}{n}</span>')
    return '<div style="display:flex;flex-wrap:wrap;font-size:14px">' + "".join(chips) + "</div>"


def run(model: str, upload: str | None, existing: str | None, min_valid: float, alpha: float,
        progress=gr.Progress()):
    path = upload or (str(DATASET_DIR / existing) if existing else None)
    if not path:
        raise gr.Error("Upload a GeoTIFF or pick an image from dataset/.")
    try:
        image, notes = inf.read_l2a(path)
    except Exception as e:  # noqa: BLE001 - show any read problem in the UI
        raise gr.Error(str(e)) from e
    for note in notes:
        gr.Warning(note)

    progress(0.2, desc=f"Loading {model} (first time only)")
    try:
        inf.get_model(model)
    except FileNotFoundError as e:
        raise gr.Error(str(e)) from e
    progress(0.5, desc="Classifying patches")
    pred = inf.predict(image, model, min_valid)

    t = pred.table
    counts = t.loc[t.valid, "pred"].value_counts().to_dict()
    counts["no data"] = int((~t.valid).sum())
    shares = (t.loc[t.valid, "pred"].value_counts(normalize=True).reindex(CLASSES, fill_value=0) * 100).round(1)
    share_df = pd.DataFrame({"class": shares.index, "share (%)": shares.values})

    csv = Path(tempfile.mkdtemp()) / f"{Path(path).stem}_{model.split()[0].lower()}_pred.csv"
    t.to_csv(csv, index=False)

    h, w = pred.rgb.shape[:2]
    summary = (f"**{pred.model_label}** on `{Path(path).name}`: {w} x {h} px -> "
               f"{pred.rows} x {pred.cols} = {len(t)} patches of {PATCH_SIZE} px (640 m), "
               f"{int(t.valid.sum())} with enough data. Mean confidence "
               f"{t.loc[t.valid, 'confidence'].mean():.2f}. Click a patch on the map for details.")
    return (_preview((pred.rgb * 255).astype("uint8")), _preview(inf.overlay(pred, alpha)), legend_html(counts),
            share_df, summary, str(csv), pred, "")


def restyle(pred, alpha: float):
    if pred is None:
        return gr.skip()
    return _preview(inf.overlay(pred, alpha))


def patch_details(pred, evt: gr.SelectData):
    if pred is None or evt.index is None:
        return ""
    x, y = evt.index
    s = _scale(pred.rgb.shape)  # clicks are in preview pixels
    r, c = int(y * s) // PATCH_SIZE, int(x * s) // PATCH_SIZE
    if not (0 <= r < pred.rows and 0 <= c < pred.cols):
        return ""
    row = pred.table.iloc[r * pred.cols + c]
    probs = sorted(((k, row[f"p_{k}"]) for k in CLASSES), key=lambda kv: -kv[1])[:5]
    lines = [f"**Patch row {r}, col {c}** (pixels y {row.y0}, x {row.x0}); "
             f"valid data {row.valid_fraction:.0%}" + ("" if row.valid else " - shown as no data"), ""]
    lines += [f"- {k}: {p:.1%}" for k, p in probs]
    return "\n".join(lines)


# --------------------------------------------------------------------------- Change tab
def _image_path(upload: str | None, existing: str | None, which: str) -> str:
    path = upload or (str(DATASET_DIR / existing) if existing else None)
    if not path:
        raise gr.Error(f"Upload a GeoTIFF or pick an image from dataset/ for the '{which}' image.")
    return path


def run_change(model: str, up_before: str | None, ex_before: str | None, up_after: str | None,
               ex_after: str | None, min_valid: float, low: float, high: float, progress=gr.Progress()):
    if low >= high:
        raise gr.Error(f"The 'before' threshold ({low}) must be below the 'after' threshold ({high}).")
    paths = _image_path(up_before, ex_before, "before"), _image_path(up_after, ex_after, "after")
    try:
        grids = [inf.read_grid(p) for p in paths]
        images, read_notes = zip(*(inf.read_l2a(p) for p in paths))
    except Exception as e:  # noqa: BLE001 - show any read problem in the UI
        raise gr.Error(str(e)) from e
    ok, grid_note = ch.same_grid(*grids)
    if not ok:
        raise gr.Error(grid_note)
    dates = [ch.date_from_name(p) for p in paths]
    notes = ([grid_note] if grid_note else []) + ch.date_notes(*dates)
    for note in [n for ns in read_notes for n in ns] + notes:
        gr.Warning(note)

    progress(0.1, desc=f"Loading {model} (first time only)")
    try:
        inf.get_model(model)
    except FileNotFoundError as e:
        raise gr.Error(str(e)) from e
    progress(0.3, desc="Classifying the 'before' image")
    before = inf.predict(images[0], model, min_valid)
    progress(0.65, desc="Classifying the 'after' image")
    after = inf.predict(images[1], model, min_valid)
    state = {"before": before, "after": after, "names": [Path(p).name for p in paths], "notes": notes}
    return (*render_change(state, low, high), state, "")


def render_change(state: dict, low: float, high: float):
    b, a = state["before"], state["after"]
    t = ch.change_table(b.proba, a.proba, b.valid, a.valid, b.cols, low, high)
    new = ch.ranked(t)
    gallery = [(ch.before_after_thumb(b.rgb, a.rgb, y0, x0),
                f"#{i + 1}  row {r}, col {c}:  {pb:.2f} -> {pa:.2f}")
               for i, (r, c, y0, x0, pb, pa) in enumerate(zip(new.row, new.col, new.y0, new.x0,
                                                               new.p_built_before, new.p_built_after))
               if i < MAX_GALLERY]
    names = state["names"]
    summary = (f"**{b.model_label}**: `{names[0]}` -> `{names[1]}`, {b.rows} x {b.cols} = {len(t)} patches.\n\n"
               + ch.summary_text(t, low, high))
    if len(new) > MAX_GALLERY:
        summary += f"\n\nThe thumbnails show the first {MAX_GALLERY}; the table and CSV have all {len(new)}."
    if state["notes"]:
        summary += "\n\n" + "\n".join(f"- **Warning:** {n}" for n in state["notes"])
    csv = Path(tempfile.mkdtemp()) / f"change_{Path(names[0]).stem}_to_{Path(names[1]).stem}.csv"
    t.to_csv(csv, index=False)
    cols = ["row", "col", "pred_before", "pred_after", "p_built_before", "p_built_after", "rise"]
    width = max(3, round(3 * _scale(b.rgb.shape)))  # so outlines survive the downscale
    return (summary, _preview(ch.outline_flags(b.rgb, t, width)), _preview(ch.outline_flags(a.rgb, t, width)),
            gallery,
            new[cols].reset_index(drop=True), str(csv))


def rethreshold(state, low: float, high: float):
    if state is None:
        return (gr.skip(),) * 6
    if low >= high:
        raise gr.Error(f"The 'before' threshold ({low}) must be below the 'after' threshold ({high}).")
    return render_change(state, low, high)


def _change_patch_text(state: dict, r: int, c: int, low: float, high: float) -> str:
    b, a = state["before"], state["after"]
    if not (0 <= r < b.rows and 0 <= c < b.cols):
        return ""
    i = r * b.cols + c
    t = ch.change_table(b.proba[i:i + 1], a.proba[i:i + 1], b.valid[i:i + 1], a.valid[i:i + 1], 1, low, high)
    outcome = t.outcome.iloc[0] or "not flagged"
    lines = [f"**Patch row {r}, col {c}**: {outcome}. P(Industrial + Residential) "
             f"{t.p_built_before.iloc[0]:.2f} -> {t.p_built_after.iloc[0]:.2f}", ""]
    for name, p in (("Before", b), ("After", a)):
        top = sorted(zip(CLASSES, p.proba[i]), key=lambda kv: -kv[1])[:3]
        lines.append(f"- {name} ({state['names'][0 if p is b else 1]}): " + ", ".join(f"{k} {v:.0%}" for k, v in top))
    return "\n".join(lines)


def change_details(state, low: float, high: float, evt: gr.SelectData):
    if state is None or evt.index is None:
        return ""
    x, y = evt.index
    s = _scale(state["before"].rgb.shape)  # clicks are in preview pixels
    return _change_patch_text(state, int(y * s) // PATCH_SIZE, int(x * s) // PATCH_SIZE, low, high)


def gallery_details(state, low: float, high: float, evt: gr.SelectData):
    if state is None or evt.index is None:
        return ""
    b, a = state["before"], state["after"]
    new = ch.ranked(ch.change_table(b.proba, a.proba, b.valid, a.valid, b.cols, low, high))
    i = evt.index if isinstance(evt.index, int) else evt.index[0]
    if not 0 <= i < len(new):
        return ""
    return _change_patch_text(state, int(new.row.iloc[i]), int(new.col.iloc[i]), low, high)


def build() -> gr.Blocks:
    models = inf.available_models()
    images = dataset_images()
    with gr.Blocks(title="Satellite land-cover classifier") as demo:
        gr.Markdown("# Satellite land-cover classifier\n"
                    "EuroSAT classes per 64 x 64 px patch of a Sentinel-2 L2A image (10 m pixels). "
                    f"Device: `{inf.default_device()}`.")
        if not models:
            gr.Markdown(f"**No weights found in `{inf.WEIGHTS_DIR}`.** Put the `.joblib` (DINOv2), "
                        "`.pt` (ResNet) and/or `*xgb*.json` (XGBoost, 82 or 20 features) file there and restart.")
        with gr.Tab("Classify"):
            pred_state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=1):
                    model = gr.Radio(models, value=models[0] if models else None, label="Model")
                    upload = gr.File(label="Upload GeoTIFF (12-band L2A snapshot or 13-band EuroSAT patch)",
                                     file_types=[".tif", ".tiff"], type="filepath")
                    existing = gr.Dropdown(images, value=None, label="...or an image from dataset/",
                                           visible=bool(images))
                    with gr.Accordion("Options", open=False):
                        min_valid = gr.Slider(0, 1, value=0.5, step=0.05, label="Min. valid data per patch")
                        alpha = gr.Slider(0, 1, value=0.45, step=0.05, label="Overlay opacity")
                    btn = gr.Button("Classify", variant="primary")
                    summary = gr.Markdown()
                    details = gr.Markdown()
                with gr.Column(scale=3):
                    with gr.Row():
                        rgb = gr.Image(label="Sentinel-2 RGB", interactive=False, format="jpeg")
                        over = gr.Image(label="Predicted classes (click a patch)", interactive=False,
                                        format="jpeg")
                    legend = gr.HTML(legend_html())
                    with gr.Row():
                        shares = gr.BarPlot(x="class", y="share (%)", label="Share of classified patches",
                                            sort="-y", height=280)
                        csv = gr.File(label="Per-patch predictions (CSV)")

            btn.click(run, [model, upload, existing, min_valid, alpha],
                      [rgb, over, legend, shares, summary, csv, pred_state, details])
            alpha.release(restyle, [pred_state, alpha], over)
            over.select(patch_details, pred_state, details)

        with gr.Tab("Change"):
            gr.Markdown(
                "Two images of the **same zone** from different years. A patch is flagged as **new built-up** "
                "when P(Industrial + Residential) is below the first threshold in the 'before' image and above "
                "the second in the 'after' image (Highway is left out: on Cluj it is mostly roads through "
                "fields). Patches that went the other way are counted as a **noise estimate**. Images from the "
                "same month work best.")
            change_state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=1):
                    c_model = gr.Radio(models, value=models[0] if models else None, label="Model")
                    with gr.Group():
                        c_up_before = gr.File(label="'Before' GeoTIFF (older)", file_types=[".tif", ".tiff"],
                                              type="filepath")
                        c_ex_before = gr.Dropdown(images, value=None, label="...or from dataset/",
                                                  visible=bool(images))
                    with gr.Group():
                        c_up_after = gr.File(label="'After' GeoTIFF (newer)", file_types=[".tif", ".tiff"],
                                             type="filepath")
                        c_ex_after = gr.Dropdown(images, value=None, label="...or from dataset/",
                                                 visible=bool(images))
                    c_low = gr.Slider(0.05, 0.45, value=ch.DEFAULT_LOW, step=0.05,
                                      label="'Before': P(built-up) below")
                    c_high = gr.Slider(0.55, 0.95, value=ch.DEFAULT_HIGH, step=0.05,
                                       label="'After': P(built-up) above")
                    with gr.Accordion("Options", open=False):
                        c_min_valid = gr.Slider(0, 1, value=0.5, step=0.05, label="Min. valid data per patch")
                    c_btn = gr.Button("Find changes", variant="primary")
                    c_summary = gr.Markdown()
                    c_details = gr.Markdown()
                with gr.Column(scale=3):
                    with gr.Row():
                        c_before_img = gr.Image(label="Before (click a patch)", interactive=False, format="jpeg")
                        c_after_img = gr.Image(label="After: magenta = new built-up, cyan = reverse flag",
                                               interactive=False, format="jpeg")
                    c_gallery = gr.Gallery(label="New built-up, largest change first (before | after)",
                                           columns=4, height=480, object_fit="contain")
                    with gr.Row():
                        c_table = gr.Dataframe(label="New built-up patches", interactive=False)
                        c_csv = gr.File(label="All patches (CSV)")

            change_outputs = [c_summary, c_before_img, c_after_img, c_gallery, c_table, c_csv]
            c_btn.click(run_change, [c_model, c_up_before, c_ex_before, c_up_after, c_ex_after, c_min_valid,
                                     c_low, c_high], change_outputs + [change_state, c_details])
            for slider in (c_low, c_high):
                slider.release(rethreshold, [change_state, c_low, c_high], change_outputs)
            for img in (c_before_img, c_after_img):
                img.select(change_details, [change_state, c_low, c_high], c_details)
            c_gallery.select(gallery_details, [change_state, c_low, c_high], c_details)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    args = ap.parse_args()
    build().queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
