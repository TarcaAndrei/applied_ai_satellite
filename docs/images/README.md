# Images

A few small images that show the results without the data. The full-size outputs live in `dataset/`, which is not
in git. The first three are made by `python -m scripts.make_doc_images` (it needs the Cluj snapshots, the DINOv2
predictions and the WorldCover labels to exist already).

## Cluj, 2021-08-01, with the patch grid

![Cluj 2021 with the patch grid](cluj_2021_grid.jpg)

The Sentinel-2 snapshot of Cluj-Napoca (19.84 km square, UTM 34N), cut into 31 x 31 = 961 patches of 64 x 64 px
(640 m), the same size as the EuroSAT patches.

## Built-up: DINOv2 vs ESA WorldCover 2021

![Built-up, DINOv2 vs WorldCover](builtup_dinov2_vs_worldcover_2021.jpg)

WorldCover built-up = Built-up is the class covering most of the patch. DINOv2 built-up = it predicts Highway,
Industrial or Residential. DINOv2 finds 119 of WorldCover's 120 built-up patches, but also marks 272 more, mostly
as Highway along roads and villages outside the city. Made with `scripts/compare_worldcover.py`.

## Change candidates, 2018 -> 2026

![Change candidates](change_candidates_2018_2026.jpg)

Patches where DINOv2's P(built-up), averaged over 2018 and 2019, is below 0.3, and averaged over 2025 and 2026 is
above 0.7. Top: built-up = Highway + Industrial + Residential (13 candidates). Bottom: without Highway (7). Same rule
as `notebooks/02_cluj_showcase.ipynb`. The candidates are not checked by hand yet.

## The app

Screenshots of the classifier app (`ui/app.py`). How to run it: [ui/README.md](../../ui/README.md) and
[DEPLOY.md](../../DEPLOY.md).

### Classify tab

![Classify tab](App_3.png)

Choose a model, upload a Sentinel-2 GeoTIFF or pick an image from `dataset/`, and get the predicted class of every
64 × 64 px patch, with the number of patches per class. Here: DINOv2 on the Cluj image of 2018-08-10.

### Change tab

![Change tab: the two images with the flagged patches](App_1.png)

![Change tab: the flagged patches before and after, and the table](App_2.png)

Two images of the same place from different years. A patch is flagged as new built-up (magenta) when
P(Industrial + Residential) is below the first threshold in the older image and above the second in the newer one;
Highway is left out. Patches that changed the other way (cyan) give an estimate of the false changes. Below the
maps: the flagged patches before and after, largest change first, and a table of all of them. The example is
**Warsaw** (2018-08-23 → 2026-09-28, 94 × 94 patches, 0.3 / 0.7 thresholds), not Cluj, so its counts are not
comparable with the Cluj candidates above.
