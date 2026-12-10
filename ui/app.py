"""Gradio app: classify a Sentinel-2 image into EuroSAT land-cover classes, patch by patch.

    python -m ui.app                  # http://localhost:7860
    python -m ui.app --share          # also a temporary public gradio.live link
    python -m ui.app --port 8080

Pick a model (DINOv2 linear head, ResNet-18, XGBoost on 82 or on 20 features; weights from weights/), upload a 12-band L2A
GeoTIFF from scripts.snapshot (or a 13-band EuroSAT patch), or pick one already in
dataset/<zone>/images/. Click a patch on the map to see its class probabilities.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # allow `python ui/app.py` as well as `python -m ui.app`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from sat.eurosat import CLASSES, PATCH_SIZE, REPO_ROOT  # noqa: E402
from scripts.predict_zone import CLASS_COLORS, NO_DATA_COLOR  # noqa: E402
from ui import inference as inf  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset"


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
    return ((pred.rgb * 255).astype("uint8"), inf.overlay(pred, alpha), legend_html(counts), share_df,
            summary, str(csv), pred, "")


def restyle(pred, alpha: float):
    if pred is None:
        return gr.skip()
    return inf.overlay(pred, alpha)


def patch_details(pred, evt: gr.SelectData):
    if pred is None or evt.index is None:
        return ""
    x, y = evt.index
    r, c = int(y) // PATCH_SIZE, int(x) // PATCH_SIZE
    if not (0 <= r < pred.rows and 0 <= c < pred.cols):
        return ""
    row = pred.table.iloc[r * pred.cols + c]
    probs = sorted(((k, row[f"p_{k}"]) for k in CLASSES), key=lambda kv: -kv[1])[:5]
    lines = [f"**Patch row {r}, col {c}** (pixels y {row.y0}, x {row.x0}); "
             f"valid data {row.valid_fraction:.0%}" + ("" if row.valid else " - shown as no data"), ""]
    lines += [f"- {k}: {p:.1%}" for k, p in probs]
    return "\n".join(lines)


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
                    rgb = gr.Image(label="Sentinel-2 RGB", interactive=False)
                    over = gr.Image(label="Predicted classes (click a patch)", interactive=False)
                legend = gr.HTML(legend_html())
                with gr.Row():
                    shares = gr.BarPlot(x="class", y="share (%)", label="Share of classified patches",
                                        sort="-y", height=280)
                    csv = gr.File(label="Per-patch predictions (CSV)")

        btn.click(run, [model, upload, existing, min_valid, alpha],
                  [rgb, over, legend, shares, summary, csv, pred_state, details])
        alpha.release(restyle, [pred_state, alpha], over)
        over.select(patch_details, pred_state, details)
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
