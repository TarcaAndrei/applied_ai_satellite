# Land-cover map of Cluj from Sentinel-2

Applied AI, Group 1. We train land-cover classifiers on **EuroSAT**, a standard benchmark of labelled Sentinel-2
patches, run them on fresh Sentinel-2 images of **Cluj-Napoca**, and measure how far the score falls "at home".
We check the map against our own hand labels and against **ESA WorldCover**, and use it to look for places where
fields or vegetation became **built-up** between 2018 and 2026.

Example client: a county planning office that wants a yearly list of 640 m × 640 m patches where farmland became
built-up, ranked by confidence, so it can send inspectors.

## Results in short

Full details, setups and caveats are in [RESULTS.md](RESULTS.md); the reasons behind each choice are in
[DECISIONS.md](DECISIONS.md).

### EuroSAT vs Cluj

| Model | Input | EuroSAT test accuracy | Cluj 2018 accuracy |
|---|---|---|---|
| **DINOv2 ViT-S/14, frozen, + logistic regression** | RGB | 0.961 | **0.693** |
| XGBoost, 20 spectral-index features | 12 bands | 0.894 | 0.410 |
| XGBoost, 82 spectral features | 12 bands | 0.946 | 0.264 |
| ResNet-18, trained from scratch | 12 bands | **0.987** | 0.118 |

- The ranking on Cluj is the reverse of EuroSAT. EuroSAT is Level-1C (top of atmosphere) and our Cluj images are
  Level-2A (surface reflectance), so the models that rely on absolute band values break; DINOv2, which only sees
  an RGB picture, transfers best.
- The Cluj numbers are on the 961 patches of the 2018 image. **DINOv2's 0.693 is flattered:** the labels started
  as its own predictions and 620 of them were not changed by hand. An unbiased number needs a random set labelled
  in blind mode (not done yet).

### Built-up against ESA WorldCover 2021

![Built-up, DINOv2 vs WorldCover](docs/images/builtup_dinov2_vs_worldcover_2021.jpg)

DINOv2 finds 119 of the 120 patches where WorldCover's main class is Built-up, but marks 391 patches as built-up in
total (precision 0.30, recall 0.99). Most false alarms are **Highway**: rural patches crossed by a road or a
village built along one. Leaving Highway out (only Industrial + Residential) and counting a patch as built-up in
WorldCover when at least 20% of it is gives precision 0.79 and recall 0.81
([notebook](notebooks/02_cluj_showcase.ipynb), section 3).

### Change candidates, 2018 → 2026

![Change candidates](docs/images/change_candidates_2018_2026.jpg)

The predicted class changes from year to year with the season and the light, so comparing two single images
flags many false changes. Averaging P(built-up) over 2018 + 2019 and over 2025 + 2026, and flagging a patch only
when it goes from below 0.3 to above 0.7, leaves 13 candidates (7 without Highway). About half of the largest
changes show new buildings by eye; they have not been checked by hand yet.

## Repository layout

```
sat/          library code: EuroSAT loader and split, band handling, normalisation, features, models,
              patch grid, metrics
scripts/      command-line tools: training, prediction on a zone, downloads, WorldCover, evaluation,
              labelling app
ui/           Gradio app: Classify tab (one image) and Change tab (two years of the same place)
notebooks/    01: EuroSAT exploration; 02: DINOv2 on Cluj (hand labels, WorldCover, eight years)
tests/        pytest tests
docs/images/  the figures shown in this README
splits/       the fixed 70/15/15 EuroSAT split (seed 42) and the train-split band statistics
RESULTS.md    every experiment: setup, numbers, conclusions, caveats, command to reproduce it
DECISIONS.md  the decisions we took, why, and what we discarded
DEPLOY.md     running the two apps on the lab server
```

Not in git (`.gitignore`): `dataset/` (EuroSAT, Cluj images, predictions, labels, WorldCover), `runs/` (training
outputs), `weights/` (model files for the app) and `figures/`.

## How to run it

Run everything from the repository root.

**1. Install**

```bash
pip install -r requirements.txt
```

On the lab server install the CUDA 12.6 build of PyTorch, as noted at the top of `requirements.txt`.

**2. Data**

- **EuroSAT MS** (13 bands): download `EuroSATallBands.zip` from [Zenodo](https://zenodo.org/records/7711810) and
  extract it to `dataset/EuroSAT_MS/`. The first time it is loaded, `sat/eurosat.py` builds a cache in
  `dataset/cache/` and uses the split in `splits/`.
- **Cluj images**: one clearest summer day per year, from Earth Search (`sentinel-2-c1-l2a`, no account needed).
  2022 is missing from the archive.

  ```bash
  python -m scripts.snapshot --lat 46.77 --lon 23.59 --km 20 --name cluj_images \
      --years 2018 2019 2020 2021 2023 2024 2025 2026
  ```

- **ESA WorldCover 2021** over the same square, read from the public S3 bucket (no account needed):

  ```bash
  python -m scripts.worldcover
  ```

**3. Train** (outputs in `runs/<name>/`)

```bash
python -m scripts.train_xgb --tune                              # XGBoost, 82 features
python -m scripts.train_xgb --features index --max-depth 4      # XGBoost, 20 index features
python -m scripts.train_cnn --lr 3e-4 1e-3                      # ResNet-18, 12 bands
python -m scripts.train_dinov2                                  # DINOv2 + logistic regression
```

**4. Predict on Cluj and evaluate**

```bash
python -m scripts.predict_zone                                  # DINOv2 on every Cluj image
python -m scripts.predict_zone --run resnet18_random_l2a12      # ResNet-18
python -m scripts.eval_cluj                                     # against the hand labels
python -m scripts.compare_worldcover                            # built-up against WorldCover
python -m scripts.make_doc_images                               # the images in docs/images/
```

**5. Apps**

```bash
python -m scripts.label_app      # labelling app, http://127.0.0.1:8765
python -m ui.app                 # classifier app, http://127.0.0.1:7860
```

The classifier app needs the model files in `weights/`: see [ui/README.md](ui/README.md). To run both apps on the
lab server (in tmux, reached through an SSH port forward), see [DEPLOY.md](DEPLOY.md).

**6. Tests**

```bash
python -m pytest tests
```

## Team

- **Andrei**: EuroSAT loader, split and normalisation; the Cluj imagery and yearly snapshots; the app and
  its deployment (with Dragos).
- **Mario**: ResNet-18 and DINOv2 models; the built-up metric; the evaluation on Cluj; labelled the 2019 image.
- **Dragos**: XGBoost baselines; the WorldCover comparison; the app's Change tab and deployment; labelled the
  2018 image.

All three built the labelling app and the Cluj notebook together.
