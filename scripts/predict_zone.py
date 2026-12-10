"""Run a trained EuroSAT model on whole Sentinel-2 images of a zone and draw the per-patch classes
over the image.

    python -m scripts.predict_zone                                                   # cluj_images, DINOv2 (default run)
    python -m scripts.predict_zone --zone cluj_images --run resnet18_random_l2a12    # ResNet-18, 12 bands
    python -m scripts.predict_zone --dates 2018-08-10 2025-08-28
    python -m scripts.predict_zone --save-patches                                    # also keep the patches

A zone is a folder dataset/<zone>/ laid out as
    images/          <date>.tif / .png from scripts.snapshot
    <run>/           this script's output, one folder per model run
    ground_truth/    hand labels, see scripts.label_app

Input: dataset/<zone>/images/<date>.tif from scripts.snapshot (12 bands in sat.bands.L2A_BANDS
order, DN = reflectance x 10000, 0 = no data).

Each image is cut into the EuroSAT grid of 64 x 64 px (640 m) patches; leftover pixels on the
right and bottom are dropped (the snapshot squares are already multiples of 64, so usually none).
Each patch then gets exactly the preprocessing its model was trained with. The model type follows
from what runs/<run>/ holds:
    model.joblib  (scripts.train_dinov2) RGB only: sat.normalize.dinov2_input (B04/B03/B02,
                  reflectance / 0.3 clipped to [0, 1], bicubic to 224 px, ImageNet mean/std), CLS
                  token of frozen DINOv2 ViT-S/14, then the saved scaler + logistic regression.
    best.pt       (scripts.train_cnn) ResNet-18 on the bands stored in the checkpoint (12 L2A bands),
                  64 px as is, each band standardised with the EuroSAT train-split mean/std
                  (splits/eurosat_ms_band_stats_seed42.json, as EuroSATMS does), softmax of the logits.

Output in dataset/<zone>/<run>/:
    <date>_pred.csv         one row per patch: row, col, pixel offsets, valid fraction, pred, p_<class>
    <date>_overlay.png      RGB image | same image with class colours on the patch grid, and a legend
    <date>_patches.npy      (--save-patches) (N, 12, 64, 64) uint16, same row order as the CSV
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from sat.bands import L2A_BANDS, composite  # noqa: E402
from sat.eurosat import CLASSES, PATCH_SIZE, REPO_ROOT, band_stats  # noqa: E402
from sat.models import resnet18  # noqa: E402
from sat.normalize import dinov2_input  # noqa: E402
from sat.patches import tile, valid_fraction  # noqa: E402
from scripts.train_dinov2 import N_FEATURES, load_dinov2  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset"


def images_dir(zone: str) -> Path:
    return DATASET_DIR / zone / "images"


def run_dir(zone: str, run: str) -> Path:
    """Where the predictions of model run `run` on `zone` go."""
    return DATASET_DIR / zone / run

# Land-cover colours: greens for vegetation, yellows/oranges for crops, blues for water, reds/greys
# for built-up. Fixed per class so maps of different years and zones are comparable.
CLASS_COLORS: dict[str, str] = {
    "AnnualCrop": "#f2d649",
    "Forest": "#1b5e20",
    "HerbaceousVegetation": "#9ccc65",
    "Highway": "#f0f0f0",
    "Industrial": "#8e44ad",
    "Pasture": "#4caf50",
    "PermanentCrop": "#ef8f2f",
    "Residential": "#e53935",
    "River": "#29b6f6",
    "SeaLake": "#1a3c9c",
}
NO_DATA_COLOR = "#000000"
assert tuple(CLASS_COLORS) == CLASSES


class DinoLinear:
    """Frozen DINOv2 ViT-S/14 CLS features + the saved scikit-learn pipeline (RGB input)."""

    label = "DINOv2-S + logistic regression (RGB)"

    def __init__(self, run_dir: Path, device: str) -> None:
        self.clf = joblib.load(run_dir / "model.joblib")
        self.model = load_dinov2(device)
        self.device = device

    @torch.inference_mode()
    def predict_proba(self, patches: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """(N, 12, 64, 64) L2A DNs -> (N, 10) class probabilities."""
        out = []
        for i in range(0, len(patches), batch_size):
            x = dinov2_input(patches[i:i + batch_size], source_bands=L2A_BANDS).to(self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out.append(self.model(x).float().cpu().numpy())
        X = np.concatenate(out)
        assert X.shape == (len(patches), N_FEATURES) and np.isfinite(X).all(), X.shape
        return self.clf.predict_proba(X)


class ResNet:
    """ResNet-18 from scripts.train_cnn: bands from the checkpoint, standardised per band."""

    def __init__(self, run_dir: Path, device: str) -> None:
        ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        if tuple(ckpt["classes"]) != CLASSES:
            raise ValueError(f"checkpoint classes {ckpt['classes']} differ from {CLASSES}")
        self.bands = tuple(ckpt["bands"])
        missing = [b for b in self.bands if b not in L2A_BANDS]
        if missing:
            raise ValueError(f"model needs band(s) {missing}, which Sentinel-2 L2A images do not have")
        self.idx = [L2A_BANDS.index(b) for b in self.bands]
        stats = band_stats()
        self.mean = torch.tensor([stats[b]["mean"] for b in self.bands]).view(1, -1, 1, 1)
        self.std = torch.tensor([stats[b]["std"] for b in self.bands]).view(1, -1, 1, 1)
        self.model = resnet18(len(self.bands), len(CLASSES))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model = self.model.eval().to(device, memory_format=torch.channels_last)
        self.device = device
        self.label = f"ResNet-18 ({len(self.bands)} bands)"

    @torch.inference_mode()
    def predict_proba(self, patches: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """(N, 12, 64, 64) L2A DNs -> (N, 10) class probabilities."""
        out = []
        for i in range(0, len(patches), batch_size):
            x = torch.from_numpy(patches[i:i + batch_size][:, self.idx].astype(np.float32))
            x = ((x - self.mean) / self.std).to(self.device).contiguous(memory_format=torch.channels_last)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out.append(self.model(x).float().softmax(1).cpu().numpy())
        return np.concatenate(out)


def load_predictor(run: str, device: str):
    run_dir = REPO_ROOT / "runs" / run
    if (run_dir / "best.pt").exists():
        return ResNet(run_dir, device)
    if (run_dir / "model.joblib").exists():
        return DinoLinear(run_dir, device)
    raise SystemExit(f"{run_dir} has neither best.pt (CNN) nor model.joblib (DINOv2)")


def draw_overlay(rgb: np.ndarray, pred: np.ndarray, valid: np.ndarray, rows: int, cols: int,
                 title: str, model_label: str, path: Path, alpha: float) -> None:
    """Two panels (image, image + class colours per patch with grid lines) and a legend with counts."""
    p = PATCH_SIZE
    rgb = rgb[:rows * p, :cols * p]
    colors = np.array([to_rgb(CLASS_COLORS[c]) for c in CLASSES] + [to_rgb(NO_DATA_COLOR)])
    cls_grid = np.where(valid, pred, len(CLASSES)).reshape(rows, cols)
    color_px = np.kron(colors[cls_grid], np.ones((p, p, 1)))  # nearest-neighbour upsample to pixels
    blended = (1 - alpha) * rgb + alpha * color_px

    fig, axes = plt.subplots(1, 2, figsize=(22, 11.5), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("Sentinel-2 RGB (B04, B03, B02)")
    axes[1].imshow(blended)
    axes[1].set_title(f"{model_label}, {p} x {p} px patches")
    for edge in np.arange(0, cols * p + 1, p) - 0.5:
        axes[1].axvline(edge, color="white", lw=0.3, alpha=0.6)
    for edge in np.arange(0, rows * p + 1, p) - 0.5:
        axes[1].axhline(edge, color="white", lw=0.3, alpha=0.6)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    counts = np.bincount(pred[valid], minlength=len(CLASSES))
    handles = [Patch(facecolor=CLASS_COLORS[c], edgecolor="black", label=f"{c} ({n})")
               for c, n in zip(CLASSES, counts)]
    if (~valid).any():
        handles.append(Patch(facecolor=NO_DATA_COLOR, edgecolor="black", label=f"no data ({(~valid).sum()})"))
    fig.legend(handles=handles, loc="outside right center", title="class (patches)", fontsize=12, title_fontsize=12)
    fig.suptitle(title, fontsize=15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def predict_image(tif: Path, out_dir: Path, predictor, args) -> None:
    t = time.time()
    with rasterio.open(tif) as src:
        image = src.read()
        bands = tuple(src.descriptions)
    if bands != L2A_BANDS:
        raise ValueError(f"{tif}: bands {bands}, expected {L2A_BANDS} (a Sentinel-2 snapshot, not Landsat)")
    patches, rows, cols = tile(image)
    h, w = image.shape[1:]
    dropped = f", dropped {w - cols * PATCH_SIZE} px right / {h - rows * PATCH_SIZE} px bottom"
    print(f"[{tif.stem}] {w}x{h} px -> {rows} x {cols} = {len(patches)} patches{dropped}")

    vf = valid_fraction(patches)
    valid = vf >= args.min_valid
    proba = predictor.predict_proba(patches)
    pred = proba.argmax(1)

    r, c = np.divmod(np.arange(len(patches)), cols)
    df = pd.DataFrame({"row": r, "col": c, "y0": r * PATCH_SIZE, "x0": c * PATCH_SIZE,
                       "valid_fraction": vf.round(4), "valid": valid,
                       "pred": np.array(CLASSES)[pred], "confidence": proba.max(1).round(4),
                       **{f"p_{k}": proba[:, i].round(4) for i, k in enumerate(CLASSES)}})
    df.to_csv(out_dir / f"{tif.stem}_pred.csv", index=False)
    if args.save_patches:
        np.save(out_dir / f"{tif.stem}_patches.npy", patches)

    rgb = composite(image, source_bands=L2A_BANDS)
    title = f"{args.zone} {tif.stem}: {valid.sum()} patches classified (model run: {args.run})"
    draw_overlay(rgb, pred, valid, rows, cols, title, predictor.label, out_dir / f"{tif.stem}_overlay.png", args.alpha)
    top = df.loc[df.valid, "pred"].value_counts()
    print(f"[{tif.stem}] {time.time() - t:.0f}s; " + ", ".join(f"{k} {v}" for k, v in top.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", default="cluj_images", help="folder in dataset/ with the images in images/")
    ap.add_argument("--dates", nargs="*", default=None, help="image stems to run (default: all Sentinel-2 tifs)")
    ap.add_argument("--run", default="dinov2_s_linear", help="folder in runs/ with model.joblib (DINOv2) or best.pt (CNN)")
    ap.add_argument("--min-valid", type=float, default=0.5, help="patches with less valid data are shown as no data")
    ap.add_argument("--alpha", type=float, default=0.45, help="opacity of the class colours")
    ap.add_argument("--save-patches", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    zone_dir = images_dir(args.zone)
    tifs = sorted(p for p in zone_dir.glob("*.tif") if not p.stem.startswith("landsat_"))
    if args.dates:
        tifs = [p for p in tifs if p.stem in args.dates]
    if not tifs:
        raise SystemExit(f"no Sentinel-2 tifs to run in {zone_dir}")
    out_dir = run_dir(args.zone, args.run)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = load_predictor(args.run, args.device)
    for tif in tifs:
        predict_image(tif, out_dir, predictor, args)
    print(f"[predict_zone] wrote {out_dir}")


if __name__ == "__main__":
    main()
