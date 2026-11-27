"""Recall per visibility bin.

Each test image gets a visibility score = grayscale RMS contrast (lower = murkier).
Images are split into quantile bins, and recall at IoU >= 0.5 (class-aware) is computed per bin.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO


def rms_contrast(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float(gray.std())


def load_gt(label_path, w, h):
    """YOLO txt -> array of [cls, x1, y1, x2, y2] in pixels."""
    if not label_path.exists():
        return np.zeros((0, 5))
    rows = [list(map(float, line.split())) for line in label_path.read_text().splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 5))
    a = np.array(rows)
    cls, xc, yc, bw, bh = a[:, 0], a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cls, xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], axis=1)


def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def count_matches(gt, pred, thr=0.5):
    """Greedy one-to-one matching; returns number of GT boxes detected."""
    used = np.zeros(len(pred), dtype=bool)
    hit = 0
    for g in gt:
        cand = np.where((pred[:, 0] == g[0]) & ~used)[0] if len(pred) else np.array([], dtype=int)
        if len(cand) == 0:
            continue
        ious = iou(g[1:], pred[cand, 1:])
        best = int(np.argmax(ious))
        if ious[best] >= thr:
            used[cand[best]] = True
            hit += 1
    return hit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11s")
    parser.add_argument("--data", default="data/brackish.yaml")
    parser.add_argument("--bins", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text())
    img_dir = Path(cfg["path"]) / cfg["test"]
    label_dir = img_dir.parent / "labels"
    model = YOLO(f"runs/train/{args.model}/weights/best.pt")

    records = []
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in images:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_gt(label_dir / f"{p.stem}.txt", w, h)
        res = model.predict(img, conf=args.conf, device=args.device, verbose=False)[0]
        b = res.boxes
        pred = np.concatenate([b.cls.cpu().numpy()[:, None], b.xyxy.cpu().numpy()], axis=1) if len(b) else np.zeros((0, 5))
        records.append({"image": p.name, "contrast": rms_contrast(img),
                        "n_gt": len(gt), "n_hit": count_matches(gt, pred)})

    df = pd.DataFrame(records)
    df["visibility_bin"] = pd.qcut(df["contrast"], q=args.bins,
                                   labels=[f"Q{i + 1}" for i in range(args.bins)])  # Q1 = lowest contrast
    summary = df.groupby("visibility_bin", observed=True).agg(
        images=("image", "count"), contrast_mean=("contrast", "mean"),
        gt=("n_gt", "sum"), detected=("n_hit", "sum"))
    summary["recall"] = (summary["detected"] / summary["gt"]).round(4)

    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / f"per_image_{args.model}.csv", index=False)
    summary.to_csv(out_dir / "recall_by_visibility.csv")
    print(summary)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(summary.index.astype(str), summary["recall"])
    ax.set_xlabel("Visibility bin (Q1 = lowest contrast / murkiest)")
    ax.set_ylabel("Recall @ IoU 0.5")
    ax.set_title(f"{args.model}: recall by water visibility")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_dir / "recall_by_visibility.png", dpi=150)
    print(f"Saved results to {out_dir}/")


if __name__ == "__main__":
    main()
