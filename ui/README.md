# Land-cover classifier UI (Gradio)

Classifies a Sentinel-2 image into the 10 EuroSAT classes, one 64 x 64 px (640 m) patch at a time,
with the preprocessing of `scripts.predict_zone`.

```bash
pip install -r requirements.txt
python -m ui.app            # from the repo root -> http://localhost:7860
python -m ui.app --share    # also a temporary public gradio.live link
```

## Weights (`weights/`, gitignored: copy them in by hand)

| Model | File pattern | Extra |
|---|---|---|
| DINOv2-S + linear head (RGB) | `weights/*.joblib` | the DINOv2 backbone is downloaded by `torch.hub` on first use (~85 MB) |
| ResNet-18 (12 bands) | `weights/*.pt` | needs `eurosat_ms_band_stats_seed42.json` (EuroSAT train mean/std) in `weights/` or `splits/` |
| XGBoost (82 spectral features) | `weights/*xgb*.json` | trained with `--features all` |

Only the models whose file is present appear in the app.

## Input

- Upload a 12-band L2A GeoTIFF made by `scripts.snapshot` (or a 13-band EuroSAT MS patch), or
- pick one already in `dataset/<zone>/images/`, e.g.
  `python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 4 --years 2025 --name my_zone`.

Click a patch on the map to see its top-5 class probabilities. The per-patch CSV has the same
columns as `scripts.predict_zone`.
