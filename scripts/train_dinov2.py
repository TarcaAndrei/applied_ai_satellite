"""M1: frozen DINOv2 ViT-S/14 features (CLS token, 384 numbers) + logistic regression, on RGB.

    python -m scripts.train_dinov2

Extracts the features of all patches once (dataset/cache/eurosat_dinov2_vits14_cls.npy), fits on `train`,
chooses the regularisation strength C on `val` macro-F1, scores `test` once.
Writes runs/<name>/{config.json, metrics.json, confusion_test.csv, test_predictions.csv, model.joblib}.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sat.eurosat import CACHE_DIR, CLASSES, REPO_ROOT, load_cache, load_split
from sat.normalize import dinov2_input

# Pinned commit of facebookresearch/dinov2, so every run uses the same code.
DINOV2_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_MODEL = "dinov2_vits14"
N_FEATURES = 384
FEATURES_PATH = CACHE_DIR / "eurosat_dinov2_vits14_cls.npy"


def load_dinov2(device: str) -> torch.nn.Module:
    # skip_validation: torch.hub can only validate branches and tags, not commits.
    model = torch.hub.load(DINOV2_REPO, DINOV2_MODEL, trust_repo=True, skip_validation=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def extract(model: torch.nn.Module, images: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    """(N, 13, 64, 64) raw DNs -> (N, 384) float32 CLS features."""
    out = []
    for i in range(0, len(images), batch_size):
        x = dinov2_input(np.asarray(images[i:i + batch_size])).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def load_features(device: str) -> np.ndarray:
    """Features of every patch, in build_index() order (same row order as the split table)."""
    if FEATURES_PATH.exists():
        return np.load(FEATURES_PATH)
    t = time.time()
    X = extract(load_dinov2(device), load_cache(), device)
    np.save(FEATURES_PATH, X)
    print(f"[dinov2] features {X.shape} in {time.time() - t:.0f}s -> {FEATURES_PATH}")
    return X


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "per_class_f1": dict(zip(CLASSES, map(float, f1_score(y, p, average=None, labels=range(len(CLASSES)))))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, nargs="+", default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
                    help="inverse regularisation strengths to try on val")
    ap.add_argument("--max-iter", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="dinov2_s_linear")
    args = ap.parse_args()
    out = REPO_ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    split = load_split(seed=args.seed)
    X = load_features(args.device)
    assert X.shape == (len(split), N_FEATURES) and np.isfinite(X).all(), X.shape
    y = split["label"].to_numpy()
    m = {s: (split["split"] == s).to_numpy() for s in ("train", "val", "test")}
    print(f"[dinov2] {args.name}: {X.shape[1]} features, " + ", ".join(f"{s} {k.sum()}" for s, k in m.items()))

    tuning, best, best_f1 = [], None, -1.0
    for C in args.C:
        t = time.time()
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=args.max_iter))
        clf.fit(X[m["train"]], y[m["train"]])
        s = scores(y[m["val"]], clf.predict(X[m["val"]]))
        n_iter = int(clf[-1].n_iter_.max())
        tuning.append({"C": C, "val_accuracy": s["accuracy"], "val_macro_f1": s["macro_f1"],
                       "n_iter": n_iter, "fit_seconds": round(time.time() - t, 1)})
        print(f"  C {C:<6g} val acc {s['accuracy']:.4f}  macro-F1 {s['macro_f1']:.4f}  ({n_iter} iterations)")
        if s["macro_f1"] > best_f1:
            best, best_f1, best_C = clf, s["macro_f1"], C

    yte, p_te = y[m["test"]], best.predict(X[m["test"]])
    metrics = {
        "model": "dinov2_vits14 (frozen) + logistic regression", "features": "cls", "n_features": X.shape[1],
        "bands": "RGB", "C": best_C, "seed": args.seed,
        "train": scores(y[m["train"]], best.predict(X[m["train"]])),
        "val": scores(y[m["val"]], best.predict(X[m["val"]])),
        "test": scores(yte, p_te), "tuning": tuning,
    }
    (out / "config.json").write_text(json.dumps({**vars(args), "dinov2_repo": DINOV2_REPO,
                                                 "dinov2_model": DINOV2_MODEL}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(confusion_matrix(yte, p_te, labels=range(len(CLASSES))), index=CLASSES, columns=CLASSES) \
        .to_csv(out / "confusion_test.csv")
    proba = best.predict_proba(X[m["test"]])
    pd.DataFrame({"path": split.loc[m["test"], "path"].to_numpy(), "label": yte, "pred": p_te,
                  **{f"p_{c}": proba[:, i] for i, c in enumerate(CLASSES)}}).to_csv(out / "test_predictions.csv", index=False)
    joblib.dump(best, out / "model.joblib")

    print(f"[dinov2] best C {best_C}")
    for s in ("train", "val", "test"):
        print(f"  {s:5s} acc {metrics[s]['accuracy']:.4f}  macro-F1 {metrics[s]['macro_f1']:.4f}")
    print("  per-class test F1: " + ", ".join(f"{c} {f:.3f}" for c, f in metrics["test"]["per_class_f1"].items()))
    print(f"[dinov2] wrote {out}")


if __name__ == "__main__":
    main()
