"""Save a gallery of failure cases: ground truth (green) vs. predictions (red).

Run after analyze_visibility.py. Picks the images where the model missed the most
objects (optionally only in the murkiest visibility bin) and draws boxes on them.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from analyze_visibility import load_gt


def draw(img, boxes, color, names, label_pred=False):
    for b in boxes:
        cls, x1, y1, x2, y2 = b[:5]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
        text = names[int(cls)] + (f" {b[5]:.2f}" if label_pred else "")
        cv2.putText(img, text, (int(x1), max(int(y1) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11s")
    parser.add_argument("--data", default="data/brackish.yaml")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--bin", default="Q1", help="visibility bin to sample from (Q1 = murkiest); 'all' for any")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    per_image = pd.read_csv(f"results/per_image_{args.model}.csv")
    per_image["visibility_bin"] = pd.qcut(per_image["contrast"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    df = per_image[per_image["n_gt"] > 0].copy()
    if args.bin != "all":
        df = df[df["visibility_bin"] == args.bin]
    df["missed"] = df["n_gt"] - df["n_hit"]
    picks = df.sort_values(["missed", "n_gt"], ascending=False).head(args.n)

    cfg = yaml.safe_load(Path(args.data).read_text())
    names = cfg["names"]
    img_dir = Path(cfg["path"]) / cfg["test"]
    label_dir = img_dir.parent / "labels"
    model = YOLO(f"runs/train/{args.model}/weights/best.pt")

    out_dir = Path("results/failures"); out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for _, r in picks.iterrows():
        p = img_dir / r["image"]
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_gt(label_dir / f"{p.stem}.txt", w, h)
        b = model.predict(img, conf=args.conf, device=args.device, verbose=False)[0].boxes
        pred = (np.concatenate([b.cls.cpu().numpy()[:, None], b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], axis=1)
                if len(b) else np.zeros((0, 6)))
        vis = draw(img.copy(), gt, (0, 200, 0), names)
        vis = draw(vis, pred, (0, 0, 255), names, label_pred=True)
        cv2.putText(vis, f"{r['image']} | GT {int(r['n_gt'])}, missed {int(r['missed'])}, contrast {r['contrast']:.3f}",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"{p.stem}.jpg"), vis)
        tiles.append(cv2.resize(vis, (640, int(640 * h / w))))

    if tiles:
        th = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
        cv2.imwrite(str(out_dir / "gallery.jpg"), np.vstack(rows))
    print(picks[["image", "visibility_bin", "contrast", "n_gt", "n_hit", "missed"]].to_string(index=False))
    print(f"Saved {len(picks)} images and gallery.jpg to {out_dir}/  (green = ground truth, red = prediction)")


if __name__ == "__main__":
    main()
