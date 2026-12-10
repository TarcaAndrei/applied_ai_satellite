"""Score every trained model against the hand labels of a Cluj image (the "at home" number).

    python -m scripts.eval_cluj                                  # 2018-08-10, all four runs
    python -m scripts.eval_cluj --dates 2018-08-10 2025-08-28
    python -m scripts.eval_cluj --runs dinov2_s_linear xgb_b1_all

For each date, the image dataset/<zone>/images/<date>.tif is cut into the 64 x 64 px patch grid
(sat.patches.tile) and every model run predicts every patch, with the same preprocessing as
scripts.predict_zone / ui.inference. Predictions are compared with ground_truth/<date>.csv
(scripts.label_app).

Which patches are scored: the whole image, i.e. every patch with a class label in
ground_truth/<date>.csv and enough valid data (--min-valid), whatever its source.
--human-only keeps only the rows with source == "human".

Models (runs/<run>/, kind detected from the files):
    model.joblib  DINOv2-S + logistic regression (RGB)
    best.pt       ResNet-18 (bands from the checkpoint)
    model.json    XGBoost; 82 features = all, 20 = spectral indices

Output in dataset/<zone>/eval/<date>/:
    predictions.csv     one row per patch: row, col, valid, gt label/source, pred_<run>, conf_<run>
    metrics.json        per run: accuracy (+ bootstrap 95% CI), macro F1, balanced accuracy,
                        per-class scores, 5-group accuracy, built-up scores, EuroSAT test accuracy
    confusion_<run>.csv rows = hand label, columns = prediction
    summary.csv         one row per run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import xgboost as xgb
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from sat.bands import L2A_BANDS
from sat.eurosat import CLASSES, REPO_ROOT
from sat.metrics import built_up_scores
from sat.patches import tile, valid_fraction
from ui import inference

DATASET_DIR = REPO_ROOT / "dataset"
RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_RUNS = ("dinov2_s_linear", "resnet18_random_l2a12", "xgb_b1_all", "xgb_b1_index")
HUMAN = "human"

# Coarser grouping: EuroSAT splits classes that are hard to tell apart at 10 m (Pasture vs
# HerbaceousVegetation, AnnualCrop vs PermanentCrop), so also score on 5 groups.
GROUPS = {"AnnualCrop": "crops", "PermanentCrop": "crops",
          "Pasture": "grass", "HerbaceousVegetation": "grass",
          "Forest": "forest",
          "Highway": "built_up", "Industrial": "built_up", "Residential": "built_up",
          "River": "water", "SeaLake": "water"}
assert set(GROUPS) == set(CLASSES)


def load_run(run: str, device: str):
    d = RUNS_DIR / run
    if (d / "best.pt").exists():
        return inference.ResNet(d / "best.pt", device)
    if (d / "model.joblib").exists():
        return inference.DinoLinear(d / "model.joblib", device)
    if (d / "model.json").exists():
        booster = xgb.Booster()
        booster.load_model(d / "model.json")
        by_n = {len(inference.xgb_feature_columns(m)): m for m in inference.XGB_FEATURE_SETS}
        n = booster.num_features()
        if n not in by_n:
            raise SystemExit(f"{d}/model.json expects {n} features; known XGBoost feature sets: {by_n}")
        return inference.XGBoost(d / "model.json", device, by_n[n])
    raise SystemExit(f"{d} has none of best.pt, model.joblib, model.json")


def eurosat_test(run: str) -> dict:
    m = json.loads((RUNS_DIR / run / "metrics.json").read_text())
    return {"accuracy": m["test"]["accuracy"], "macro_f1": m["test"]["macro_f1"]}


def bootstrap_ci(correct: np.ndarray, n_boot: int, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(0, len(correct), (n_boot, len(correct)))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def scores(y: np.ndarray, pred: np.ndarray, proba: np.ndarray, n_boot: int) -> dict:
    """y, pred: class indices of the scored patches; proba: (N, 10)."""
    present = sorted(set(y))  # macro scores over the classes that have hand labels
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    correct = (y == pred).astype(float)
    g = np.array([GROUPS[c] for c in CLASSES])
    return {
        "n": int(len(y)),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": bootstrap_ci(correct, n_boot),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy": float(r[present].mean()),
        "group_accuracy": float((g[y] == g[pred]).mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i]),
                          "n_predicted": int((pred == i).sum())} for i, c in enumerate(CLASSES)},
        "built_up": built_up_scores(y, pred, proba),
    }


def evaluate_date(zone: str, date: str, predictors: dict, args) -> pd.DataFrame:
    t = time.time()
    zone_dir = DATASET_DIR / zone
    with rasterio.open(zone_dir / "images" / f"{date}.tif") as src:
        image, bands = src.read(), tuple(src.descriptions)
    if bands != L2A_BANDS:
        raise ValueError(f"{date}.tif: bands {bands}, expected {L2A_BANDS}")
    patches, rows, cols = tile(image)
    vf = valid_fraction(patches)

    gt = pd.read_csv(zone_dir / "ground_truth" / f"{date}.csv", dtype={"label": str, "source": str})
    gt = gt.set_index(["row", "col"]).reindex(pd.MultiIndex.from_product([range(rows), range(cols)]))
    if len(gt) != len(patches):
        raise ValueError(f"{date}: {len(gt)} ground-truth rows for {len(patches)} patches")
    scored = gt.label.isin(CLASSES).to_numpy() & (vf >= args.min_valid)
    if args.human_only:
        scored &= (gt.source == HUMAN).to_numpy()
    y = np.array([CLASSES.index(c) for c in gt.label[scored]])
    print(f"[{date}] {rows} x {cols} = {len(patches)} patches, {int((gt.source == HUMAN).sum())} human labels, "
          f"{scored.sum()} scored (valid >= {args.min_valid})")

    out_dir = zone_dir / "eval" / date
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"row": gt.index.get_level_values(0), "col": gt.index.get_level_values(1),
                          "valid_fraction": vf.round(4), "gt_label": gt.label.to_numpy(),
                          "gt_source": gt.source.to_numpy(), "scored": scored})
    metrics = {"zone": zone, "date": date, "min_valid": args.min_valid, "n_patches": len(patches),
               "n_scored": int(scored.sum()), "gt_label_counts": gt.label[scored].value_counts().to_dict(),
               "human_only": args.human_only, "runs": {}}
    summary = []
    for run, predictor in predictors.items():
        tr = time.time()
        proba = predictor.predict_proba(patches)
        pred = proba.argmax(1)
        table[f"pred_{run}"] = np.array(CLASSES)[pred]
        table[f"conf_{run}"] = proba.max(1).round(4)
        ps, py = pred[scored], proba[scored]
        m = scores(y, ps, py, args.n_boot)
        m["model"] = predictor.label
        m["eurosat_test"] = eurosat_test(run)
        m["gap_accuracy"] = m["eurosat_test"]["accuracy"] - m["accuracy"]
        metrics["runs"][run] = m
        cm = confusion_matrix(y, ps, labels=range(len(CLASSES)))
        pd.DataFrame(cm, index=pd.Index(CLASSES, name="label"), columns=CLASSES).to_csv(out_dir / f"confusion_{run}.csv")
        bu = m["built_up"]["predicted_class"]
        summary.append({"run": run, "model": predictor.label, "n": m["n"],
                        "eurosat_test_acc": round(m["eurosat_test"]["accuracy"], 4),
                        "cluj_acc": round(m["accuracy"], 4),
                        "cluj_acc_ci95": "[{:.3f}, {:.3f}]".format(*m["accuracy_ci95"]),
                        "gap": round(m["gap_accuracy"], 4),
                        "macro_f1": round(m["macro_f1"], 4), "balanced_acc": round(m["balanced_accuracy"], 4),
                        "group_acc": round(m["group_accuracy"], 4),
                        "built_up_recall": round(bu["recall"], 4), "built_up_precision": round(bu["precision"], 4),
                        "seconds": round(time.time() - tr, 1)})
    table.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "summary.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary.drop(columns=["model"]).to_string(index=False))
    print(f"[{date}] {time.time() - t:.0f}s, wrote {out_dir}")
    return summary.assign(date=date)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", default="cluj_images")
    ap.add_argument("--dates", nargs="+", default=["2018-08-10"])
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    ap.add_argument("--min-valid", type=float, default=0.5, help="patches with less valid data are not scored")
    ap.add_argument("--human-only", action="store_true", help="score only patches labelled by a person")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the accuracy CI")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    predictors = {run: load_run(run, args.device) for run in args.runs}
    for date in args.dates:
        evaluate_date(args.zone, date, predictors, args)


if __name__ == "__main__":
    main()
