"""Score every model on 4 classes: Residential, Industrial, Highway, and Other (the 7 other classes merged).

    python -m scripts.eval_cluj_builtup                          # 2018-08-10, all four runs, whole image
    python -m scripts.eval_cluj_builtup --dates 2018-08-10 2025-08-28
    python -m scripts.eval_cluj_builtup --merge-proba            # Other = sum of the 7 probabilities
    python -m scripts.eval_cluj_builtup --human-only             # only patches labelled by a person

Same patches and models as scripts.eval_cluj: the image is cut into 64 x 64 px patches, every run
predicts every patch, and every patch with a class label in ground_truth/<date>.csv is scored.

Merging: the hand labels are mapped to the 4 classes. For the predictions, by default the 10-class
prediction is mapped the same way (a patch predicted Forest counts as Other). With --merge-proba,
P(Other) = sum of the 7 other class probabilities and the prediction is the argmax of the 4,
so many small "other" probabilities can outvote one larger built-up one.

Output in dataset/<zone>/eval/<date>/builtup/:
    predictions.csv      row, col, gt label (4 classes), pred_<run> (4 classes)
    metrics.json         per run: accuracy (+ bootstrap 95% CI), macro F1, per-class precision/recall/F1
    confusion_<run>.csv  rows = hand label, columns = prediction
    summary.csv          one row per run
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import rasterio
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from sat.bands import L2A_BANDS
from sat.eurosat import CLASSES
from sat.patches import tile, valid_fraction
from scripts.eval_cluj import DATASET_DIR, DEFAULT_RUNS, HUMAN, bootstrap_ci, load_run

KEEP = ("Residential", "Industrial", "Highway")
OTHER = "Other"
CLASSES4 = (*KEEP, OTHER)
TO4 = np.array([CLASSES4.index(c) if c in KEEP else CLASSES4.index(OTHER) for c in CLASSES])  # 10-class idx -> 4


def merge(proba: np.ndarray, merge_proba: bool) -> np.ndarray:
    """(N, 10) probabilities -> (N,) predictions in CLASSES4."""
    if not merge_proba:
        return TO4[proba.argmax(1)]
    p4 = np.zeros((len(proba), len(CLASSES4)))
    np.add.at(p4.T, TO4, proba.T)  # sum the columns of each merged class
    return p4.argmax(1)


def scores(y: np.ndarray, pred: np.ndarray, n_boot: int) -> dict:
    labels = range(len(CLASSES4))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    correct = (y == pred).astype(float)
    return {
        "n": int(len(y)),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": bootstrap_ci(correct, n_boot),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1_built_up": float(f[:len(KEEP)].mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i]),
                          "n_predicted": int((pred == i).sum())} for i, c in enumerate(CLASSES4)},
    }


def evaluate_date(zone: str, date: str, predictors: dict, args) -> None:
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
    scored = gt.label.isin(CLASSES).to_numpy() & (vf >= args.min_valid)
    if args.human_only:
        scored &= (gt.source == HUMAN).to_numpy()
    y = TO4[[CLASSES.index(c) for c in gt.label[scored]]]
    counts = {c: int((y == i).sum()) for i, c in enumerate(CLASSES4)}
    print(f"[{date}] {len(patches)} patches, {scored.sum()} scored ({'human only' if args.human_only else 'whole image'}); "
          f"labels: {counts}")

    out_dir = zone_dir / "eval" / date / "builtup"
    out_dir.mkdir(parents=True, exist_ok=True)
    gt4 = np.full(len(patches), "", dtype=object)
    gt4[scored] = np.array(CLASSES4)[y]
    table = pd.DataFrame({"row": gt.index.get_level_values(0), "col": gt.index.get_level_values(1),
                          "gt_label": gt.label.to_numpy(), "gt4": gt4, "scored": scored})
    metrics = {"zone": zone, "date": date, "classes": CLASSES4, "merge_proba": args.merge_proba,
               "human_only": args.human_only, "min_valid": args.min_valid, "label_counts": counts, "runs": {}}
    summary = []
    for run, predictor in predictors.items():
        pred = merge(predictor.predict_proba(patches), args.merge_proba)
        table[f"pred_{run}"] = np.array(CLASSES4)[pred]
        m = scores(y, pred[scored], args.n_boot)
        m["model"] = predictor.label
        metrics["runs"][run] = m
        cm = confusion_matrix(y, pred[scored], labels=range(len(CLASSES4)))
        pd.DataFrame(cm, index=pd.Index(CLASSES4, name="label"), columns=CLASSES4).to_csv(out_dir / f"confusion_{run}.csv")
        row = {"run": run, "n": m["n"], "acc": round(m["accuracy"], 4),
               "acc_ci95": "[{:.3f}, {:.3f}]".format(*m["accuracy_ci95"]),
               "macro_f1": round(m["macro_f1"], 4), "macro_f1_built_up": round(m["macro_f1_built_up"], 4)}
        for c in CLASSES4:
            pc = m["per_class"][c]
            row |= {f"{c}_P": round(pc["precision"], 3), f"{c}_R": round(pc["recall"], 3), f"{c}_F1": round(pc["f1"], 3)}
        summary.append(row)
    table.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", None):
        print(summary.to_string(index=False))
    for run in predictors:
        print(f"\n[{run}] confusion (rows = label, columns = prediction)")
        print(pd.read_csv(out_dir / f"confusion_{run}.csv", index_col=0).to_string())
    print(f"[{date}] {time.time() - t:.0f}s, wrote {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", default="cluj_images")
    ap.add_argument("--dates", nargs="+", default=["2018-08-10"])
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    ap.add_argument("--merge-proba", action="store_true", help="P(Other) = sum of the 7 other probabilities")
    ap.add_argument("--human-only", action="store_true", help="score only patches labelled by a person")
    ap.add_argument("--min-valid", type=float, default=0.5, help="patches with less valid data are not scored")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    predictors = {run: load_run(run, args.device) for run in args.runs}
    for date in args.dates:
        evaluate_date(args.zone, date, predictors, args)


if __name__ == "__main__":
    main()
