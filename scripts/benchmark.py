"""Evaluate trained models on the test split and record accuracy and speed."""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "yolo11m"])
    parser.add_argument("--data", default="data/brackish.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="results/benchmark.csv")
    args = parser.parse_args()

    rows = []
    for name in args.models:
        weights = Path(f"runs/train/{name}/weights/best.pt")
        if not weights.exists():
            print(f"Skip {name}: {weights} not found")
            continue
        model = YOLO(str(weights))
        m = model.val(data=args.data, split="test", imgsz=args.imgsz, batch=1,
                      device=args.device, project=str(Path("runs/val").resolve()), name=name, exist_ok=True)
        speed = m.speed  # ms per image: preprocess, inference, postprocess
        total_ms = speed["preprocess"] + speed["inference"] + speed["postprocess"]
        rows.append({
            "model": name,
            "mAP50": round(m.box.map50, 4),
            "mAP50-95": round(m.box.map, 4),
            "precision": round(m.box.mp, 4),
            "recall": round(m.box.mr, 4),
            "inference_ms": round(speed["inference"], 2),
            "total_ms": round(total_ms, 2),
            "fps": round(1000 / total_ms, 1),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
