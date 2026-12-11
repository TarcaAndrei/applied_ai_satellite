"""Model loading and whole-image prediction for the Gradio app (ui/app.py).

Same preprocessing as scripts.predict_zone, but the weights are read from weights/ instead of
runs/<run>/:
    weights/*.joblib   DINOv2-S linear head (scikit-learn pipeline from scripts.train_dinov2)
    weights/*.pt       ResNet-18 checkpoint from scripts.train_cnn
    weights/*xgb*.json XGBoost from scripts.train_xgb: one on the 82 features of sat.features (--features all)
                       and/or one on the 20 spectral-index features (--features index); each file is
                       matched to its option by the number of features it expects
The ResNet also needs the per-band EuroSAT train mean/std it was trained with,
eurosat_ms_band_stats_seed42.json, looked up in weights/ and then splits/.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
import torch
import xgboost as xgb
from matplotlib.colors import to_rgb

from sat.bands import BANDS, L2A_BANDS, composite
from sat.features import feature_names, patch_features
from sat.eurosat import CLASSES, PATCH_SIZE, REPO_ROOT, stats_path
from sat.models import resnet18
from sat.normalize import dinov2_input
from sat.patches import tile, valid_fraction
from scripts.predict_zone import CLASS_COLORS, NO_DATA_COLOR
from scripts.train_dinov2 import N_FEATURES, load_dinov2
from scripts.train_xgb import select as select_features
from ui.change import Grid

WEIGHTS_DIR = REPO_ROOT / "weights"
BAND_STATS_NAME = stats_path().name  # eurosat_ms_band_stats_seed42.json

DINO = "DINOv2-S + linear head (RGB)"
RESNET = "ResNet-18 (12 bands)"
XGB = "XGBoost (82 spectral features)"
XGB_INDEX = "XGBoost (20 spectral-index features)"
MODEL_FILES = {DINO: "*.joblib", RESNET: "*.pt", XGB: "*xgb*.json", XGB_INDEX: "*xgb*.json"}
# XGBoost option -> feature group of scripts.train_xgb.select
XGB_FEATURE_SETS = {XGB: "all", XGB_INDEX: "index"}


def xgb_feature_columns(model: str) -> list[int]:
    """Columns of sat.features.feature_names() that the XGBoost option uses."""
    return select_features(feature_names(), XGB_FEATURE_SETS[model])


_N_FEATURES_CACHE: dict[Path, int] = {}


def _xgb_num_features(path: Path) -> int:
    if path not in _N_FEATURES_CACHE:
        booster = xgb.Booster()
        booster.load_model(path)
        _N_FEATURES_CACHE[path] = booster.num_features()
    return _N_FEATURES_CACHE[path]


def _candidate_files(model: str) -> list[Path]:
    files = sorted(WEIGHTS_DIR.glob(MODEL_FILES[model]))
    if model in XGB_FEATURE_SETS:  # several XGBoost files share the pattern: match on feature count
        n = len(xgb_feature_columns(model))
        files = [f for f in files if _xgb_num_features(f) == n]
    return files


def weight_file(model: str) -> Path:
    files = _candidate_files(model)
    if not files:
        extra = f" expecting {len(xgb_feature_columns(model))} features" if model in XGB_FEATURE_SETS else ""
        raise FileNotFoundError(f"no {MODEL_FILES[model]} file{extra} in {WEIGHTS_DIR} for {model}")
    return files[0]


def available_models() -> list[str]:
    return [m for m in MODEL_FILES if _candidate_files(m)]


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class DinoLinear:
    """Frozen DINOv2 ViT-S/14 CLS features + the saved scaler and logistic regression."""

    def __init__(self, path: Path, device: str) -> None:
        self.clf = joblib.load(path)
        self.model = load_dinov2(device)  # backbone comes from torch.hub (pinned commit), cached after first use
        self.device = device
        self.label = DINO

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


def load_band_stats() -> dict[str, dict[str, float]]:
    for path in (WEIGHTS_DIR / BAND_STATS_NAME, stats_path()):
        if path.exists():
            return json.loads(path.read_text())
    raise FileNotFoundError(
        f"The ResNet needs the EuroSAT band statistics it was trained with ({BAND_STATS_NAME}). "
        f"Copy splits/{BAND_STATS_NAME} from the training machine into weights/ (or splits/).")


class ResNet:
    """ResNet-18 from scripts.train_cnn: bands from the checkpoint, standardised per band."""

    def __init__(self, path: Path, device: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if tuple(ckpt["classes"]) != CLASSES:
            raise ValueError(f"checkpoint classes {ckpt['classes']} differ from {CLASSES}")
        self.bands = tuple(ckpt["bands"])
        missing = [b for b in self.bands if b not in L2A_BANDS]
        if missing:
            raise ValueError(f"model needs band(s) {missing}, which Sentinel-2 L2A images do not have")
        self.idx = [L2A_BANDS.index(b) for b in self.bands]
        stats = load_band_stats()
        self.mean = torch.tensor([stats[b]["mean"] for b in self.bands]).view(1, -1, 1, 1)
        self.std = torch.tensor([stats[b]["std"] for b in self.bands]).view(1, -1, 1, 1)
        self.model = resnet18(len(self.bands), len(CLASSES))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model = self.model.eval().to(device, memory_format=torch.channels_last)
        self.device = device
        self.label = f"ResNet-18 ({len(self.bands)} bands)"

    @torch.inference_mode()
    def predict_proba(self, patches: np.ndarray, batch_size: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(patches), batch_size):
            x = torch.from_numpy(patches[i:i + batch_size][:, self.idx].astype(np.float32))
            x = ((x - self.mean) / self.std).to(self.device).contiguous(memory_format=torch.channels_last)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out.append(self.model(x).float().softmax(1).cpu().numpy())
        return np.concatenate(out)


class XGBoost:
    """XGBoost from scripts.train_xgb on features of sat.features (12 L2A bands, raw reflectance).

    `model` picks the feature set: XGB = all 82 features, XGB_INDEX = the 20 spectral-index features
    (NDVI, NDWI, MNDWI, NDBI, NDRE x mean, std, p10, p90).
    """

    def __init__(self, path: Path, device: str, model: str = XGB) -> None:
        self.cols = xgb_feature_columns(model)
        self.clf = xgb.XGBClassifier()
        self.clf.load_model(path)
        n = self.clf.get_booster().num_features()
        if n != len(self.cols):
            raise ValueError(f"{path.name} expects {n} features; {model} uses {len(self.cols)}")
        if self.clf.n_classes_ != len(CLASSES):
            raise ValueError(f"{path.name} has {self.clf.n_classes_} classes, expected {len(CLASSES)}")
        self.clf.set_params(device=device)
        self.label = model

    def predict_proba(self, patches: np.ndarray, batch_size: int = 1000) -> np.ndarray:
        X = np.concatenate([patch_features(patches[i:i + batch_size], source_bands=L2A_BANDS)
                            for i in range(0, len(patches), batch_size)])
        return self.clf.predict_proba(X[:, self.cols])


_LOADED: dict[tuple[str, str], object] = {}


def get_model(model: str, device: str | None = None):
    """Load once per (model, device) and keep it in memory."""
    device = device or default_device()
    key = (model, device)
    if key not in _LOADED:
        if model in XGB_FEATURE_SETS:
            _LOADED[key] = XGBoost(weight_file(model), device, model)
        else:
            cls = {DINO: DinoLinear, RESNET: ResNet}[model]
            _LOADED[key] = cls(weight_file(model), device)
    return _LOADED[key]


def read_l2a(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """A GeoTIFF as (12, H, W) uint16 in sat.bands.L2A_BANDS order, plus warnings.

    Accepts a 12-band snapshot from scripts.snapshot (bands named in the file) and a 13-band
    EuroSAT MS patch (B10 is dropped).
    """
    notes = []
    with rasterio.open(path) as src:
        image = src.read()
        names = tuple(src.descriptions)
    if names == L2A_BANDS:
        return image, notes
    if names == BANDS:
        return image[[BANDS.index(b) for b in L2A_BANDS]], notes
    if all(n is None for n in names):
        if image.shape[0] == len(BANDS):
            notes.append("No band names in the file; read as 13 EuroSAT bands (B10 dropped).")
            return image[[BANDS.index(b) for b in L2A_BANDS]], notes
        if image.shape[0] == len(L2A_BANDS):
            notes.append(f"No band names in the file; assumed the 12 L2A bands in order {', '.join(L2A_BANDS)}.")
            return image, notes
    raise ValueError(f"Expected 12 Sentinel-2 L2A bands ({', '.join(L2A_BANDS)}) or 13 EuroSAT bands; "
                     f"the file has {image.shape[0]} bands named {names}. Landsat images are not supported.")


def read_grid(path: str | Path) -> Grid:
    """The pixel grid of a GeoTIFF (CRS, transform, size), to check that two images line up."""
    with rasterio.open(path) as src:
        crs = src.crs.to_string() if src.crs else None
        transform = None if crs is None else tuple(src.transform)[:6]
        return Grid(crs, transform, src.width, src.height)


@dataclass
class Prediction:
    rgb: np.ndarray          # (H, W, 3) float in [0, 1], cropped to the patch grid
    proba: np.ndarray        # (N, 10)
    valid: np.ndarray        # (N,) bool
    table: pd.DataFrame      # one row per patch
    rows: int
    cols: int
    model_label: str


def predict(image: np.ndarray, model: str, min_valid: float = 0.5, device: str | None = None) -> Prediction:
    predictor = get_model(model, device)
    patches, rows, cols = tile(image)
    vf = valid_fraction(patches)
    valid = vf >= min_valid
    proba = predictor.predict_proba(patches)
    pred = proba.argmax(1)
    r, c = np.divmod(np.arange(len(patches)), cols)
    table = pd.DataFrame({"row": r, "col": c, "y0": r * PATCH_SIZE, "x0": c * PATCH_SIZE,
                          "valid_fraction": vf.round(4), "valid": valid,
                          "pred": np.array(CLASSES)[pred], "confidence": proba.max(1).round(4),
                          **{f"p_{k}": proba[:, i].round(4) for i, k in enumerate(CLASSES)}})
    rgb = composite(image, source_bands=L2A_BANDS)[:rows * PATCH_SIZE, :cols * PATCH_SIZE]
    return Prediction(rgb, proba, valid, table, rows, cols, predictor.label)


def overlay(p: Prediction, alpha: float = 0.45, grid: bool = True) -> np.ndarray:
    """RGB image with each patch tinted in its class colour, as uint8 (H, W, 3)."""
    s = PATCH_SIZE
    colors = np.array([to_rgb(CLASS_COLORS[c]) for c in CLASSES] + [to_rgb(NO_DATA_COLOR)])
    cls_grid = np.where(p.valid, p.proba.argmax(1), len(CLASSES)).reshape(p.rows, p.cols)
    color_px = np.kron(colors[cls_grid], np.ones((s, s, 1)))
    out = (1 - alpha) * p.rgb + alpha * color_px
    if grid:
        out[::s, :] = out[s - 1::s, :] = 0.5 * out[::s, :] + 0.5
        out[:, ::s] = out[:, s - 1::s] = 0.5 * out[:, ::s] + 0.5
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
