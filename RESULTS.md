# Results

All EuroSAT numbers use the fixed stratified 70/15/15 split (`splits/eurosat_ms_seed42.csv`, seed 42): fit on
train (18,900), choose settings on val (4,050), score test (4,050) once. Run outputs are in `runs/<name>/`, which
is gitignored, so the numbers that matter are copied here.

## 2026-11-24 · B1: XGBoost on spectral features (EuroSAT)

**Main result: XGBoost reaches 94.6% test accuracy (macro-F1 0.943) from 82 per-patch summary features, without
seeing the patch layout.** That is a high floor: the CNN and DINOv2 models have to beat it to justify themselves on
EuroSAT.

### Setup

- **Features** (`sat/features.py`, 82 in total). Uses only the 12 bands that Cluj's L2A images also have (no B10),
  selected by band name.
  - 60 band features: each band's mean, std and 10th/50th/90th percentiles of reflectance.
  - 20 index features: NDVI, NDWI, MNDWI, NDBI and NDRE, each with mean, std, p10 and p90.
  - 2 texture features: average edge strength of B08 and of RGB brightness.
  - None of them change when a patch is flipped or rotated, so no augmentation is needed.
- **Model** (`scripts/train_xgb.py`). XGBoost with learning rate 0.05, subsample 0.8 and colsample 0.8. Trees
  are added until val log-loss stops improving for 100 rounds. Depth (4/6/8) and `min_child_weight` (1/5) were
  chosen on val accuracy. The best was depth 4, `min_child_weight` 1, 907 trees. Training takes about 15 s on CPU.
- **Comparisons** on the same split and features: the majority class (B0) and a standardised logistic regression.

### Test results

| Model | Features | Test acc | Macro-F1 |
|---|---|---|---|
| B0 majority class | none | 0.111 | 0.020 |
| Logistic regression | all 82 | 0.922 | 0.918 |
| **XGBoost** | **all 82** | **0.946** | **0.943** |
| Logistic regression | 20 index features | 0.817 | 0.807 |
| XGBoost | 20 index features | 0.894 | 0.888 |

Val accuracy for XGBoost with all features is 0.946, the same as test, so choosing settings on val did not overfit.

Test F1 for each class, XGBoost with all features:

| Class | F1 | | Class | F1 |
|---|---|---|---|---|
| Forest | 0.990 | | PermanentCrop | 0.933 |
| SeaLake | 0.990 | | AnnualCrop | 0.932 |
| HerbaceousVegetation | 0.974 | | Pasture | 0.923 |
| Residential | 0.969 | | **Highway** | **0.822** |
| River | 0.953 | | | |
| Industrial | 0.946 | | | |

The most frequent test errors: Highway → Industrial (18), AnnualCrop → PermanentCrop (17), Highway → AnnualCrop
(17), Industrial → Highway (14), Highway → PermanentCrop (12), Residential → Highway (11).

The features with the highest gain: NDVI_p10, MNDWI_mean, B02_std, B8A_mean, NDWI_std, B11_mean.

### Conclusions

1. **Spectrum alone explains most of EuroSAT.** Without any spatial layout, a tree model gets 94.6% and a linear
   model gets 92.2%. Most classes are separable by colour and vegetation/water indices. Part of this is the random
   split: neighbouring patches from the same scene end up in both train and test (see PLAN.md), which makes it easy.
2. **The remaining errors are about shape, not colour.** Highway is the weakest class (F1 0.82). It and the
   AnnualCrop/PermanentCrop pair are where summary statistics run out, because a road or a row of orchard trees
   is a geometric pattern. This is where the CNN and DINOv2 should gain. If they don't improve these classes, they
   add little over B1.
3. **Raw reflectance is worth about 5 points on EuroSAT** (0.946 all features vs 0.894 indices only; 0.922 vs
   0.817 for logistic regression). The model relies on absolute brightness levels. These are exactly what will
   shift between EuroSAT (L1C, top of atmosphere) and Cluj (L2A, surface reflectance, plus the +1000 offset after
   2022). **Prediction to test in Phase 4:** the all-features model will lose more on Cluj than the indices-only
   one, and the gap between them may shrink or reverse. Both models are saved, so this costs only running the
   features on the Cluj patches.
4. **Trees beat the linear model by about 2 points with all features and about 8 points with indices only.** The
   relationships between features and classes are non-linear, especially when only ratios are available.

### Caveats

- Single split, single seed; no confidence intervals yet. With 4,050 test patches, the standard error of accuracy
  is about ±0.4 points, so differences under about 1 point are not meaningful.
- The texture features are only 2 crude edge-strength measures. A richer texture set (e.g. GLCM) would likely
  narrow the Highway gap and should be tried before claiming the deep models win on shape.

### Reproduce

```
python -m scripts.train_xgb --tune                                 # runs/xgb_b1_all
python -m scripts.train_xgb --features index --max-depth 4         # runs/xgb_b1_index
```

## 2026-11-24 · M2: ResNet-18 from random initialisation (EuroSAT)

**Main result: ResNet-18 trained from random weights on the 12 L2A bands reaches 98.7% test accuracy (macro-F1
0.987), 4.1 points above XGBoost. Errors fall from 217 to 52 of 4,050. The gain is largest on Highway (F1 0.82 →
0.98), the class B1 predicted would need spatial layout.**

### Setup

- **Model** (`sat/models.py`). torchvision ResNet-18, `weights=None`, 11.2M parameters. The stem is adapted to
  64 px patches: conv1 is 3×3, stride 1, with 12 input bands, and the max-pool after it is removed, so the last
  stage sees 8×8 instead of 2×2.
- **Input.** The 12 bands that Cluj's L2A images also have (no B10), each standardised with the train-split
  mean/std (`splits/eurosat_ms_band_stats_seed42.json`). Augmentation: random flips and 90° rotations.
- **Training** (`scripts/train_cnn.py`). AdamW, weight decay 5e-4, batch 256, 30 epochs, 2 warm-up epochs then
  cosine decay, bf16 mixed precision, plain cross-entropy (no label smoothing, so the probabilities stay usable
  for the change-detection thresholds). The epoch with the best val macro-F1 is kept.
- **Learning rate** chosen on val: 1e-3 (val macro-F1 0.987, best epoch 27) over 3e-4 (0.985, epoch 23). Within
  noise of each other. About 4.5 minutes in total for both runs on the A100.

### Test results

| Model | Input | Test acc | Macro-F1 |
|---|---|---|---|
| B0 majority class | none | 0.111 | 0.020 |
| B1 XGBoost | 82 spectral features | 0.946 | 0.943 |
| **M2 ResNet-18, random init** | **12 bands, 64×64** | **0.987** | **0.987** |

Val accuracy is 0.988, test 0.987. Train accuracy at the end is 99.6%, so there is only a small train/val gap.

Test F1 for each class:

| Class | ResNet-18 | XGBoost | Gain |
|---|---|---|---|
| **Highway** | **0.981** | **0.822** | **+0.159** |
| AnnualCrop | 0.982 | 0.932 | +0.050 |
| Pasture | 0.980 | 0.923 | +0.057 |
| PermanentCrop | 0.981 | 0.933 | +0.048 |
| Industrial | 0.989 | 0.946 | +0.043 |
| River | 0.984 | 0.953 | +0.031 |
| Residential | 0.996 | 0.969 | +0.027 |
| HerbaceousVegetation | 0.983 | 0.974 | +0.009 |
| Forest | 0.996 | 0.990 | +0.006 |
| SeaLake | 0.994 | 0.990 | +0.004 |

The most frequent test errors (52 in total): HerbaceousVegetation → AnnualCrop (5), River → SeaLake (5),
AnnualCrop → PermanentCrop (4), Pasture → HerbaceousVegetation (4), Highway → Industrial (3).

### Conclusions

1. **Spatial layout is worth about 4 points on EuroSAT, and it goes where B1 predicted.** The classes that gain
   most are the ones defined by shape: Highway (+16 F1 points), then the crop/pasture classes (+5) and Industrial
   (+4). Classes that colour already separates (Forest, SeaLake, HerbaceousVegetation) gain under 1 point.
2. **The remaining errors are between classes that genuinely look alike**: herbaceous vegetation vs crops, river
   vs lake, annual vs permanent crops. No single class stands out any more.
3. **This number is optimistic for the same reason as B1's, probably more so.** With the random split,
   neighbouring patches of the same scene are in train and test, and a CNN can match their textures directly.
4. **Prediction to test in Phase 4:** like XGBoost with all features, the CNN sees absolute reflectance
   (standardised with EuroSAT L1C statistics), so the L1C → L2A shift on Cluj should hurt it. Whether it loses
   more or less than B1 is one of the gap experiments.

### Caveats

- Single split, single seed. At 98.7% on 4,050 patches the standard error is about ±0.2 points, so the gap to
  XGBoost (4.1 points) is real, but the 3e-4 vs 1e-3 difference is not.
- The optional 13-band variant (with B10) has not been run yet: `python -m scripts.train_cnn --bands all`.

### Reproduce

```
python -m scripts.train_cnn --lr 3e-4 1e-3                         # runs/resnet18_random_l2a12
```

## 2026-12-02 · M1: frozen DINOv2-S + logistic regression (EuroSAT)

**Main result: a linear classifier on frozen DINOv2 ViT-S/14 features reaches 96.1% test accuracy (macro-F1
0.959) from RGB only. That is 1.5 points above XGBoost and 2.6 below ResNet-18, which both see 12 bands.**

### Setup

- **Input** (`dinov2_input` in `sat/normalize.py`). B04/B03/B02, reflectance 0-0.3 mapped to 0-1 (clipped), bicubic
  resize 64 -> 224, ImageNet normalisation. Cluj patches should go through the same function.
- **Features.** The CLS token only, 384 numbers per patch. DINOv2 is never trained. No augmentation. The code is
  pinned to one commit of `facebookresearch/dinov2`. Extraction takes about 1 minute on the A100.
- **Classifier** (`scripts/train_dinov2.py`). Standardised logistic regression. C was chosen on val macro-F1 from 8
  values between 0.001 and 3. The best was C = 0.03, inside the range; test was scored once.

### Test results

| Model | Input | Test acc | Macro-F1 |
|---|---|---|---|
| B0 majority class | none | 0.111 | 0.020 |
| B1 XGBoost | 82 spectral features (12 bands) | 0.946 | 0.943 |
| **M1 DINOv2-S frozen + linear** | **RGB, 224 px** | **0.961** | **0.959** |
| M2 ResNet-18, random init | 12 bands, 64x64 | 0.987 | 0.987 |

Train accuracy is 0.984, val 0.966, test 0.961.

Test F1 for each class, sorted by the difference to XGBoost:

| Class | DINOv2 | XGBoost | ResNet-18 | DINOv2 - XGBoost |
|---|---|---|---|---|
| Highway | 0.936 | 0.822 | 0.981 | +0.113 |
| Industrial | 0.979 | 0.946 | 0.989 | +0.033 |
| AnnualCrop | 0.964 | 0.932 | 0.982 | +0.032 |
| Residential | 0.982 | 0.969 | 0.996 | +0.014 |
| Pasture | 0.935 | 0.923 | 0.980 | +0.012 |
| PermanentCrop | 0.940 | 0.933 | 0.981 | +0.007 |
| Forest | 0.994 | 0.990 | 0.996 | +0.004 |
| SeaLake | 0.988 | 0.990 | 0.994 | -0.002 |
| HerbaceousVegetation | 0.950 | 0.974 | 0.983 | -0.024 |
| River | 0.926 | 0.953 | 0.984 | -0.027 |

The most frequent test errors (156 in total): River -> Highway (17), PermanentCrop -> HerbaceousVegetation (14),
Highway -> River (12), AnnualCrop -> PermanentCrop (10), HerbaceousVegetation -> Pasture (8).

### Conclusions

1. **DINOv2 beats XGBoost mainly on Highway**, the class B1 predicted would need spatial layout.
2. **It is worse than XGBoost on River and HerbaceousVegetation.** River and Highway are now confused with each other
   (29 of 156 errors). A plausible reason is that both are long thin shapes and RGB lacks the infrared bands that
   separate water from asphalt. This has not been tested.
3. **ResNet-18 is still the best model on EuroSAT.** The comparison mixes three differences (bands, training on
   EuroSAT, resolution), so it does not say which one matters.
4. **To test in Phase 4:** whether DINOv2 loses less than the 12-band models on Cluj.

### Caveats

- Single split, single seed, and the same optimistic random split as B1 and M2. The standard error of accuracy is
  about +-0.3 points.
- CLS + mean-patch features (768), listed as an option in PLAN.md, were not tried: we chose CLS only.

### Reproduce

```
python -m scripts.train_dinov2                                     # runs/dinov2_s_linear
```

## 2026-12-02 · Built-up vs everything else (EuroSAT test, all models)

**Main result: ResNet-18 misses 10 of 1,200 built-up patches with 2 false alarms among the 2,850 others; DINOv2 misses
26 with 24 false alarms; XGBoost misses 51 with 34.**

Built-up = Highway, Industrial or Residential. Confusing these three with each other is not an error here. The scores
come from the saved test predictions; no model was retrained and no class weights were used.

### Using the predicted class

| Model | Recall | Precision | Missed | False alarms | Missed: Highway / Industrial / Residential | False alarms that are River |
|---|---|---|---|---|---|---|
| XGBoost, 20 index features | 0.937 | 0.941 | 76 | 70 | 67 / 1 / 8 | 9 |
| XGBoost, all features | 0.958 | 0.971 | 51 | 34 | 49 / 0 / 2 | 10 |
| DINOv2-S frozen + linear | 0.978 | 0.980 | 26 | 24 | 21 / 2 / 3 | 21 |
| ResNet-18 | 0.992 | 0.998 | 10 | 2 | 7 / 3 / 0 | 1 |

### Using P(built-up) = P(Highway) + P(Industrial) + P(Residential)

Each cell is missed / false alarms when a patch is flagged above the threshold.

| Model | > 0.2 | > 0.3 | > 0.5 | > 0.7 |
|---|---|---|---|---|
| XGBoost, 20 index features | 41 / 152 | 50 / 110 | 75 / 67 | 121 / 38 |
| XGBoost, all features | 25 / 69 | 35 / 54 | 51 / 31 | 69 / 19 |
| DINOv2-S frozen + linear | 10 / 55 | 15 / 38 | 26 / 25 | 48 / 14 |
| ResNet-18 | 7 / 5 | 7 / 4 | 11 / 2 | 14 / 1 |

### Conclusions

1. **Most misses are Highway, for every model.** Industrial and Residential are
   rarely missed. For DINOv2, most false alarms are rivers.
2. **The threshold trades misses for false alarms without retraining**, so class weights are not needed for that.
3. **These thresholds are not chosen here.** This is the test split, and Cluj will behave differently. Choose them on
   hand-checked Cluj patches, separate from the ones used for the final precision.

### Caveats

- This measures land cover on one date, not change. EuroSAT patches are also mostly one class, while new building in
  Cluj may fill only a corner of a 640 m patch.
- Same single, optimistic random split as above. ResNet-18's counts are small, so they are uncertain.

### Reproduce

```
python -m scripts.eval_built_up                                    # runs/<name>/built_up_test.json
```

## 2026-12-02 · First look at Cluj: M1 and M2 on whole Cluj-Napoca images

**Main result: on real Cluj imagery the ranking flips. DINOv2 + logistic regression (M1, RGB only) gives a
plausible map. ResNet-18 (M2, 12 bands, 98.7% on EuroSAT) does not work at all: it labels 99.4% of patches
AnnualCrop, with about 99% confidence.** No labels yet, so this is a qualitative check, not a score.

### Setup

- **Images** (`scripts/download_years.sh` → `scripts/snapshot.py`): a 19.84 km square centred on Cluj-Napoca
  (46.77 N, 23.59 E), one clear summer Sentinel-2 L2A day per year: 2018-08-10, 2019-07-01, 2020-08-31,
  2021-08-01, 2023-08-14, 2024-07-31, 2025-08-28, 2026-07-31 (no 2022). Each is 1984 × 1984 px, 12 bands, ≥99.6%
  clear. The square is aligned to the 640 m grid, so it cuts into exactly 31 × 31 = 961 patches of 64 × 64 px and
  no pixels are dropped.
- **Inference** (`scripts/predict_zone.py`, tiling in `sat/patches.py`). Each patch gets exactly the
  preprocessing of its training run:
  - M1: B04/B03/B02, reflectance / 0.3 clipped to [0, 1], bicubic to 224 px, ImageNet mean/std, DINOv2 CLS token,
    then the saved scaler + logistic regression.
  - M2: the 12 bands stored in the checkpoint, each standardised with the EuroSAT train-split mean/std.
- **Check that the code is right:** fed through the same `predict_zone` code path, the EuroSAT test patches give
  M2 98.72% accuracy, identical to the training run. The M2 failure below is therefore real, not a bug.

### Patches per class

| Class | M1 2018 | M1 2025 | M1 range, 8 years | M2, 8 years |
|---|---|---|---|---|
| AnnualCrop | 52 | 55 | 42–58 | **950–956** |
| Forest | 136 | 167 | 125–167 | 0 |
| HerbaceousVegetation | 38 | 37 | 33–70 | 0 |
| Highway | 226 | 225 | 207–254 | 0 |
| Industrial | 34 | 41 | 34–54 | 0–5 |
| Pasture | 230 | 190 | 106–230 | 0 |
| PermanentCrop | 67 | 51 | 51–106 | 0 |
| Residential | 131 | 138 | 131–146 | 0 |
| River | 34 | 55 | 27–55 | 2–9 |
| SeaLake | 13 | 2 | 2–22 | 1–2 |

| | M1 DINOv2 | M2 ResNet-18 |
|---|---|---|
| Mean confidence (max probability) | 0.74–0.76 | 0.98–0.995 |
| Same class as the year before | 66–70% of patches | 99.2–99.6% |

### Conclusions

1. **M1 roughly works.** On the overlays, the city centre is Residential, Industrial follows the Someș corridor
   and the airport, the hills to the south are Forest, and the farmland to the north-east is AnnualCrop and
   Pasture. Residential is the most stable class (131–146 patches in every year) and is confident (median 0.93 in
   2025), as are Forest (0.96) and Industrial (0.95). That is good news for the built-up change detection.
2. **M1 overpredicts Highway on Cluj: about 23% of all patches (207–254).** The overlays show it on mixed rural
   patches (villages, field edges, roads through farmland), not only on real roads. River is also predicted where
   there is no river (27–55 patches, median confidence 0.53). As PLAN.md expected, these thin classes do not
   transfer to a real 640 m grid where most cells are mixed.
3. **M1 is too unstable year to year for change detection as it is.** About 30–34% of patches change class
   between consecutive years, and only 66% keep the same class from 2018 to 2025. Real change in that time is far
   smaller. Most of the flips are among the vegetation classes (Pasture 106–230, PermanentCrop 51–106,
   HerbaceousVegetation 33–70), which also depend on the day of the season. Change detection should use
   P(built-up) and the thresholds planned in Phase 5, not the argmax class.
4. **M2 collapses completely, and is confidently wrong.** In every year 950–956 of 961 patches are AnnualCrop,
   with ~99% confidence. Its year-to-year "stability" (99.5%) means only that it outputs the same class
   everywhere. Its 4-point EuroSAT advantage over M1 (98.7% vs 96.1%) does not transfer at all.
5. **Cause: EuroSAT is L1C (top of atmosphere), Cluj is L2A (surface reflectance).** The CNN takes standardised
   absolute values in all 12 bands, and several Cluj bands lie far outside the EuroSAT distribution (mean of the
   2025 image in EuroSAT train-split standard deviations):

   | Band | EuroSAT mean | Cluj mean | z |
   |---|---|---|---|
   | B09 (water vapour) | 730 | 3209 | **+6.2** |
   | B01 (aerosol) | 1354 | 329 | **−4.2** |
   | B02 (blue) | 1118 | 378 | −2.2 |
   | B03 (green) | 1043 | 632 | −1.0 |
   | B04 (red) | 948 | 540 | −0.7 |
   | NIR/SWIR bands | | | −0.1 to +0.7 |

   No single band explains it. Replacing B09 with its EuroSAT mean gives AnnualCrop 507 / SeaLake 281.
   Replacing B01 and B09 gives SeaLake 565. Replacing B01, B02 and B09 gives HerbaceousVegetation 835. The
   network depends on the joint absolute levels. M1 is hurt much less because it sees only RGB through a fixed
   brightness ceiling, and a pretrained model like DINOv2 is fairly robust to the changes in brightness and
   colour that remain.
6. **For the report:** the best benchmark model is the worst one at home. The models that use more of the
   spectrum are the most exposed to the L1C → L2A shift, which is the same prediction made for B1 (conclusion 3
   there). B1 has not been run on Cluj yet.

### Caveats

- No ground truth yet. The statements about M1 come from looking at the overlays, not from a score. The
  WorldCover comparison (Phase 4) and the hand-labelled gold set will turn them into numbers.
- One 20 km square around the city, not the county. It is much more urban than Cluj county overall.
- One date per year, on different days of the summer (1 July to 31 August), so part of M1's year-to-year
  flipping is crop phenology, not model noise.

### Possible fixes for M2 (not done)

- Feed it L1C: download the same days from Earth Search's `sentinel-2-l1c` collection, which matches EuroSAT.
- Retrain on bands that transfer better (e.g. drop B01/B09, or use only indices and per-patch standardisation),
  or on data whose processing level matches Cluj.

### Reproduce

```
bash scripts/download_years.sh       # with YEARS="2018 2019 2020 2021 2023 2024 2025 2026" -> dataset/zones/cluj_city/
python -m scripts.predict_zone --zone cluj_city                               # M1 -> runs/dinov2_s_linear/zones/cluj_city/
python -m scripts.predict_zone --zone cluj_city --run resnet18_random_l2a12   # M2 -> runs/resnet18_random_l2a12/zones/cluj_city/
```

Each run writes `<date>_overlay.png` (RGB | RGB + class colours on the patch grid, with legend) and `<date>_pred.csv`
(one row per patch: grid position, valid fraction, predicted class, confidence, all 10 probabilities).

## 2026-12-10 · Cluj 2018-08-10 scored against the ground truth, all models

**Main result: on the whole 2018 Cluj image (961 patches), DINOv2 + logistic regression (M1) is right on 69.3% of
patches, against 96.1% on EuroSAT. The three models that use all 12 bands or their absolute levels fall much
further: XGBoost on indices 41.0%, XGBoost on all features 26.4%, ResNet-18 11.8%.** The ranking is the reverse of
EuroSAT, as the first look at Cluj predicted. M1's number is flattered by how the labels were made (see Caveats).

### Setup

- **Image:** `dataset/cluj_images/images/2018-08-10.tif`, the 19.84 km square around Cluj-Napoca from the first
  look above, cut into 31 × 31 = 961 patches of 64 × 64 px. All 961 have ≥ 50% valid pixels.
- **Labels:** `dataset/cluj_images/ground_truth/2018-08-10.csv` from `scripts/label_app.py`, every patch scored
  whatever its `source`. It started as a copy of M1's predictions; Dragos checked it in assisted mode (M1's guess on
  screen) and saved 341 labels, 296 of which changed M1's guess. The other 620 rows are M1's prediction, unchanged.
- **Labels per class:** Pasture 288, Residential 199, Forest 165, AnnualCrop 111, Highway 55, PermanentCrop 51,
  HerbaceousVegetation 45, Industrial 33, River 12, SeaLake 2.
- **Models:** the four saved runs, with the same preprocessing as `scripts/predict_zone.py` and the app
  (`ui/inference.py`). M1 and M2 predictions match the saved `predict_zone` outputs for this date exactly.
- **Metrics:** accuracy with a bootstrap 95% interval (2,000 resamples of patches), macro-F1 over the classes that
  have labels, and accuracy after merging into 5 groups (crops, grass = Pasture + HerbaceousVegetation, forest,
  built-up, water).

### All 10 classes

| Model | EuroSAT test acc | Cluj acc (95% CI) | Drop | Macro-F1 | 5-group acc |
|---|---|---|---|---|---|
| **M1 DINOv2-S frozen + linear (RGB)** | 0.961 | **0.693** [0.665, 0.724] | 26.9 | **0.590** | **0.773** |
| XGBoost, 20 index features | 0.894 | 0.410 [0.378, 0.440] | 48.4 | 0.251 | 0.556 |
| XGBoost, all 82 features | 0.946 | 0.264 [0.236, 0.294] | 68.2 | 0.207 | 0.517 |
| M2 ResNet-18 (12 bands) | 0.987 | 0.118 [0.098, 0.139] | 87.0 | 0.040 | 0.173 |

What each model predicts most (patches out of 961):

| Model | Most predicted classes |
|---|---|
| M1 DINOv2 | Pasture 230, Highway 226, Forest 136, Residential 131 |
| XGBoost, 20 indices | Pasture 581, Forest 130, HerbaceousVegetation 113, Highway 92 |
| XGBoost, all features | HerbaceousVegetation 572, Pasture 152, Forest 131, Highway 75 |
| M2 ResNet-18 | AnnualCrop 956 |

### Residential, Industrial, Highway vs Other

The 7 other classes are merged into Other (674 patches); Residential 199, Industrial 33, Highway 55. The 10-class
prediction is mapped the same way. Predicting Other everywhere already gives 0.701 accuracy, so the F1 on the three
built-up classes is the number to compare.

| Model | Acc (95% CI) | Macro-F1, 3 built-up classes | Residential F1 | Industrial F1 | Highway F1 | Other F1 |
|---|---|---|---|---|---|---|
| **M1 DINOv2** | **0.789** [0.763, 0.814] | **0.633** | **0.770** | **0.746** | **0.384** | **0.887** |
| XGBoost, 20 indices | 0.720 [0.690, 0.748] | 0.249 | 0.000 | 0.557 | 0.190 | 0.873 |
| XGBoost, all features | 0.705 [0.675, 0.733] | 0.200 | 0.087 | 0.222 | 0.292 | 0.837 |
| M2 ResNet-18 | 0.702 [0.672, 0.730] | 0.020 | 0.000 | 0.059 | 0.000 | 0.825 |

Where the built-up labels go (rows = label, columns = prediction):

| M1 DINOv2 | Residential | Industrial | Highway | Other |
|---|---|---|---|---|
| Residential (199) | 127 | 7 | 48 | 17 |
| Industrial (33) | 3 | 25 | 5 | 0 |
| Highway (55) | 0 | 0 | 54 | 1 |
| Other (674) | 1 | 2 | 119 | 552 |

### Conclusions

1. **The EuroSAT ranking reverses on Cluj.** The best EuroSAT model (M2, 98.7%) is the worst at home (11.8%), and
   the drop grows with how much a model relies on absolute reflectance in many bands. This is the L1C → L2A shift
   from the first look above, now measured.
2. **B1's prediction holds.** XGBoost on all 82 features loses 68 points; on the 20 index features (ratios, less
   sensitive to absolute levels) it loses 48 and ends up ahead, the reverse of their EuroSAT order (0.946 vs 0.894).
3. **For built-up detection only M1 is usable as it is.** It finds 127 of 199 Residential, 25 of 33 Industrial and
   54 of 55 Highway patches. Its weakness is Highway: it predicts Highway on 119 Other and 48 Residential patches,
   so Highway precision is 0.24. Merged into one built-up class, M1 has recall 0.94 and precision 0.69.
4. **The XGBoost models see vegetation, not towns.** Both send most Residential patches to Other (162 and 133 of
   199); the index model never predicts Residential. They keep some Industrial signal (F1 0.56 with indices).
5. **Much of the 10-class error is in classes that are hard to separate at 640 m.** M1 goes from 0.693 to 0.773
   when Pasture/HerbaceousVegetation and AnnualCrop/PermanentCrop are merged.

### Caveats

- **The labels favour M1.** 620 of the 961 labels are M1's own prediction, which nobody changed; M1 is right on all
  of them by construction. The 341 patches that were saved by hand were mostly corrections of M1, so on those alone
  M1 scores 0.135 (M2 0.202, XGBoost all 0.170, XGBoost indices 0.328). Neither number is M1's true accuracy. If
  the 620 were looked at and accepted, the whole-image number is close to fair, apart from the bias of labelling
  with M1's guess on screen. A random set labelled in blind mode would settle it.
- The other three models are not favoured by the labels, so their numbers and their order are more reliable.
- One date, one 20 km square around the city, one labeller.

### Reproduce

```
tmux new -d -s eval_cluj "bash scripts/run_eval_cluj.sh --dates 2018-08-10"              # 10 classes
tmux new -d -s eval_builtup "bash scripts/run_eval_cluj_builtup.sh --dates 2018-08-10"   # Residential/Industrial/Highway/Other
```

`scripts/eval_cluj.py` writes `dataset/cluj_images/eval/<date>/` (`summary.csv`, `metrics.json`, `confusion_<run>.csv`,
`predictions.csv`); `scripts/eval_cluj_builtup.py` writes the same files to `.../<date>/builtup/`. Both score the
whole image by default; `--human-only` keeps only patches saved by a person, and `--merge-proba` (built-up script)
merges by summing the 7 other probabilities instead of mapping the predicted class.
