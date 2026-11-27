"""Plot mAP50-95 against FPS for each model."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/benchmark.csv")
    parser.add_argument("--out", default="results/accuracy_vs_speed.png")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df["fps"], df["mAP50-95"], s=60)
    for _, r in df.iterrows():
        ax.annotate(r["model"], (r["fps"], r["mAP50-95"]), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("Speed (FPS, end-to-end, batch=1)")
    ax.set_ylabel("mAP50-95 (test)")
    ax.set_title("Accuracy vs. speed on Brackish test split")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
