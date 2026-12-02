"""Built-up vs other scores from saved test predictions (no retraining).

    python -m scripts.eval_built_up                          # every run with a test_predictions.csv
    python -m scripts.eval_built_up --runs dinov2_s_linear

Writes runs/<name>/built_up_test.json for each run and prints a summary.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from sat.eurosat import CLASSES, REPO_ROOT
from sat.metrics import built_up_scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None, help="run names (default: all with test predictions)")
    args = ap.parse_args()
    runs = REPO_ROOT / "runs"
    names = args.runs or sorted(p.parent.name for p in runs.glob("*/test_predictions.csv"))

    print(f"{'run':26s} {'rule':16s} {'recall':>7s} {'precision':>9s} {'missed':>6s} {'false alarms':>12s}")
    for name in names:
        df = pd.read_csv(runs / name / "test_predictions.csv")
        s = built_up_scores(df["label"].to_numpy(), df["pred"].to_numpy(), df[[f"p_{c}" for c in CLASSES]].to_numpy())
        (runs / name / "built_up_test.json").write_text(json.dumps(s, indent=2))
        rules = {"predicted class": s["predicted_class"], **{f"P > {t}": v for t, v in s["thresholds"].items()}}
        for rule, v in rules.items():
            print(f"{name:26s} {rule:16s} {v['recall']:7.3f} {v['precision']:9.3f} {v['missed']:6d} {v['false_alarms']:12d}")


if __name__ == "__main__":
    main()
