"""Train one or more YOLO models on the Brackish dataset with identical settings.

Use --resume to continue an interrupted run (e.g. after a Colab disconnect).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "yolo11m"])
    parser.add_argument("--data", default="data/brackish.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--fraction", type=float, default=1.0, help="fraction of training images to use")
    parser.add_argument("--device", default=None, help="e.g. 0 for first GPU, cpu for CPU")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="resume from last.pt if it exists")
    args = parser.parse_args()

    for name in args.models:
        run_dir = Path("runs/train") / name
        last = run_dir / "weights" / "last.pt"
        if args.resume and last.exists():
            print(f"=== Resuming {name} from {last} ===")
            try:
                YOLO(str(last)).train(resume=True)
                continue
            except AssertionError as e:  # raised when the run already finished
                print(f"Cannot resume {name}: {e}")
                continue

        print(f"=== Training {name} ===")
        model = YOLO(f"{name}.pt")  # COCO-pretrained weights, fine-tuned on Brackish
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            fraction=args.fraction,
            device=args.device,
            seed=args.seed,
            project=str(Path("runs/train").resolve()),  # absolute: newer Ultralytics prefixes relative paths with runs/detect
            name=name,
            exist_ok=True,
        )


if __name__ == "__main__":
    main()
