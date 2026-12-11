"""Built-up only: compare a model's Cluj predictions with the ESA WorldCover patch labels.

    python -m scripts.compare_worldcover                                   # dinov2_s_linear, 2021-08-01
    python -m scripts.compare_worldcover --model resnet18_random_l2a12

- WorldCover built-up = the patch's predominant WorldCover class is Built-up (scripts.worldcover).
- Model built-up = the predicted EuroSAT class is Highway, Industrial or Residential (grouped, as in
  sat.metrics.BUILT_UP).
- WorldCover is the reference: "missed" = WorldCover built-up, model not; "false alarm" = the reverse.

Output in dataset/cluj_images/worldcover/:
    <year>_builtup_vs_<model>.png   WorldCover | model | agreement map over the snapshot
    <year>_builtup_vs_<model>.csv   row, col, wc_builtup, wc_builtup_share, model_pred, model_builtup, outcome
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sat.eurosat import REPO_ROOT
from sat.metrics import BUILT_UP

ZONE_DIR = REPO_ROOT / "dataset" / "cluj_images"
WC_DIR = ZONE_DIR / "worldcover"
OUTCOME_COLOUR = {"both": (220, 0, 0), "missed": (0, 110, 255), "false alarm": (255, 170, 0)}


def compare(wc: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    df = wc[["row", "col", "label", "Built-up"]].merge(
        pred[["row", "col", "valid", "pred"]], on=["row", "col"], how="inner", validate="1:1")
    if len(df) != len(wc) or len(df) != len(pred):
        raise ValueError("WorldCover and prediction grids do not match")
    out = pd.DataFrame({"row": df["row"], "col": df["col"],
                        "wc_builtup": df["label"] == "Built-up",
                        "wc_builtup_share": df["Built-up"],
                        "model_pred": df["pred"],
                        "model_builtup": df["pred"].isin(BUILT_UP) & df["valid"].astype(bool)})
    w, m = out["wc_builtup"], out["model_builtup"]
    out["outcome"] = np.select([w & m, w & ~m, ~w & m], ["both", "missed", "false alarm"], "neither")
    return out


def scores(df: pd.DataFrame) -> dict:
    tp = int((df.outcome == "both").sum())
    fn = int((df.outcome == "missed").sum())
    fp = int((df.outcome == "false alarm").sum())
    tn = int((df.outcome == "neither").sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(both=tp, missed=fn, false_alarm=fp, neither=tn,
                agreement=(tp + tn) / len(df), precision=p, recall=r,
                f1=2 * p * r / max(p + r, 1e-9), iou=tp / max(tp + fp + fn, 1))


def plot(df: pd.DataFrame, snapshot: Path, path, model: str, date: str, s: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows, cols = df["row"].max() + 1, df["col"].max() + 1

    def grid(mask, colour):
        img = np.full((rows, cols, 3), 245, np.uint8)
        img[df["row"][mask], df["col"][mask]] = colour
        return img

    rgb = np.asarray(Image.open(snapshot).convert("RGB"))
    patch = rgb.shape[0] // rows
    overlay = rgb.astype(float).copy()
    for o, colour in OUTCOME_COLOUR.items():
        sel = df[df.outcome == o]
        for r, c in zip(sel.row, sel.col):
            blk = overlay[r * patch:(r + 1) * patch, c * patch:(c + 1) * patch]
            blk[:] = 0.45 * blk + 0.55 * np.array(colour)
    overlay = overlay.clip(0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7.6), dpi=130)
    panels = [
        (grid(df.wc_builtup, (220, 0, 0)), f"WorldCover 2021: Built-up is the main class ({int(df.wc_builtup.sum())})", rows),
        (grid(df.model_builtup, (220, 0, 0)), f"{model} {date}: Highway + Industrial + Residential ({int(df.model_builtup.sum())})", rows),
        (overlay, "Agreement, over the snapshot", rgb.shape[0]),
    ]
    for ax, (img, title, n) in zip(axes, panels):
        ax.imshow(img, interpolation="nearest")
        step = n / rows
        ax.set_xticks(np.arange(0, n + 1, step) - 0.5, minor=True)
        ax.set_yticks(np.arange(0, n + 1, step) - 0.5, minor=True)
        ax.grid(which="minor", color="black", linewidth=0.25, alpha=0.6)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_title(title, fontsize=11)
    handles = [Patch(facecolor=np.array(OUTCOME_COLOUR["both"]) / 255, label=f"both built-up ({s['both']})"),
               Patch(facecolor=np.array(OUTCOME_COLOUR["missed"]) / 255, label=f"WorldCover only: missed ({s['missed']})"),
               Patch(facecolor=np.array(OUTCOME_COLOUR["false alarm"]) / 255,
                     label=f"{model} only: false alarm ({s['false_alarm']})")]
    axes[2].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False)
    fig.suptitle(f"Built-up, Cluj {date}: {model} vs ESA WorldCover 2021 (reference)  |  "
                 f"precision {s['precision']:.2f}, recall {s['recall']:.2f}, F1 {s['f1']:.2f}, IoU {s['iou']:.2f}, "
                 f"agreement {s['agreement']:.1%}", fontsize=13, y=1.03)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="dinov2_s_linear")
    ap.add_argument("--date", default="2021-08-01")
    ap.add_argument("--wc-year", type=int, default=2021)
    args = ap.parse_args()

    wc = pd.read_csv(WC_DIR / f"{args.wc_year}.csv")
    pred = pd.read_csv(ZONE_DIR / args.model / f"{args.date}_pred.csv")
    df = compare(wc, pred)
    s = scores(df)

    stem = f"{args.date[:4]}_builtup_vs_{args.model}"
    df.to_csv(WC_DIR / f"{stem}.csv", index=False)
    plot(df, ZONE_DIR / "images" / f"{args.date}.png", WC_DIR / f"{stem}.png", args.model, args.date, s)

    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    fa = df[df.outcome == "false alarm"]
    mi = df[df.outcome == "missed"]
    print("false alarms by predicted class:", fa.model_pred.value_counts().to_dict())
    print("false alarms, WorldCover main class:",
          wc.set_index(["row", "col"]).loc[list(zip(fa.row, fa.col)), "label"].value_counts().to_dict())
    print("missed, what the model said:", mi.model_pred.value_counts().to_dict())
    print(f"built-up share in false-alarm patches: median {fa.wc_builtup_share.median():.2f}; "
          f"in missed patches: median {mi.wc_builtup_share.median():.2f}")
    print(f"-> {WC_DIR / stem}.png / .csv")


if __name__ == "__main__":
    main()
