# Underwater YOLO Benchmark

Benchmarking YOLO object detectors for underwater marine animal detection on the **Brackish Dataset**, with a focus on the **accuracy vs. speed trade-off** and **how detection quality drops in low-visibility (turbid) water**.

> Status: work in progress

## Why this project

Real-world underwater cameras (fish farms, environmental monitoring) deal with murky water, small objects, and limited compute. A model that scores well on average can still fail exactly where it matters. This project asks:

1. How do YOLO models of different sizes compare in accuracy (mAP) and speed (FPS)?
2. How does recall change as water visibility gets worse?
3. Which classes and conditions cause the most failures, and why?

## Dataset

[Brackish Dataset](https://vap.aau.dk/the-brackish-dataset/) (Aalborg University): underwater footage from Limfjorden, Denmark, with bounding boxes for 6 classes: `fish`, `small_fish`, `crab`, `shrimp`, `jellyfish`, `starfish`.

- Images are **not** included in this repository. Use `scripts/download_data.py`.
- This project uses the YOLO-format export on Hugging Face (`dronefreak/Brackish`, CC BY 4.0, 11,739 / 1,467 / 1,468 train / val / test images).
- Copyright of the dataset belongs to the original authors. Please cite:

> M. Pedersen, J. B. Haurum, R. Gade, T. B. Moeslund, N. Madsen. "Detection of Marine Animals in a New Underwater Dataset with Varying Visibility." CVPR Workshops, 2019.

## Method

| Step | Script | Output |
|---|---|---|
| 1. Download data | `scripts/download_data.py` | `data/brackish/` |
| 2. Train models | `scripts/train.py` | `runs/train/<model>/weights/best.pt` |
| 3. Benchmark on test split | `scripts/benchmark.py` | `results/benchmark.csv` |
| 4. Plot accuracy vs. speed | `scripts/plot_results.py` | `results/accuracy_vs_speed.png` |
| 5. Visibility analysis | `scripts/analyze_visibility.py` | `results/recall_by_visibility.csv`, `.png` |
| 6. Failure gallery | `scripts/failure_gallery.py` | `results/failures/gallery.jpg` |

**Visibility proxy:** the dataset has no turbidity labels, so each test image is scored by its grayscale RMS contrast (lower contrast ≈ murkier water) and split into quantile bins. Recall at IoU ≥ 0.5 is computed per bin.

## Results

Test split (1,468 images), image size 640, batch size 1, Google Colab T4 GPU. Both models were benchmarked in the same session.

| Model | Epochs | mAP50 | mAP50-95 | Precision | Recall | Inference (ms/img) | Total (ms/img) | FPS |
|---|---|---|---|---|---|---|---|---|
| yolo11n | 30 | 0.9648 | 0.7478 | 0.9446 | 0.9502 | 15.41 | 18.14 | 55.1 |
| yolo11s | 20 | **0.9737** | **0.7655** | **0.9678** | **0.9540** | 15.64 | 17.83 | 56.1 |

Total = preprocess + inference + postprocess; FPS = 1000 / Total. yolo11m was not trained.

**Key findings**

- yolo11s is more accurate on every metric: +1.8 points mAP50-95 and +2.3 points precision over yolo11n.
- Speed is about the same for both (~56 FPS) at batch size 1 on a T4, so the larger model costs almost nothing in latency on this hardware.
- The comparison is not epoch-matched: yolo11s trained for 20 epochs vs. 30 for yolo11n. Its validation mAP50-95 was still rising at the end (0.756 → 0.778 over epochs 17–20), so the gap would likely grow with equal training.

**Failure examples**

- _TBD (add images of missed / false detections and explain them)_

## Reproduce

**Google Colab (recommended):** open `colab_pipeline.ipynb` and run the cells in order. Outputs are saved to Google Drive.

**Local:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py
python scripts/train.py --models yolo11n yolo11s yolo11m --epochs 50
python scripts/benchmark.py --models yolo11n yolo11s yolo11m
python scripts/plot_results.py
python scripts/analyze_visibility.py --model yolo11s
python scripts/failure_gallery.py --model yolo11s --bin Q1
```

Environment used: Google Colab, NVIDIA T4 GPU, `ultralytics` (version from `requirements.txt`), default image size 640, training batch size 16.

## Limitations

- RMS contrast is only a proxy for turbidity; lighting and background also affect it.
- FPS depends heavily on hardware; compare models only within the same machine.
- The class distribution is imbalanced (shrimp and jellyfish are rare).

## License

Code: MIT. Dataset: see the original source and its license.
# Underwater YOLO Benchmark

Benchmarking YOLO object detectors for underwater marine animal detection on the **Brackish Dataset**, with a focus on the **accuracy vs. speed trade-off** and **how detection quality drops in low-visibility (turbid) water**.

> Status: work in progress

## Why this project

Real-world underwater cameras (fish farms, environmental monitoring) deal with murky water, small objects, and limited compute. A model that scores well on average can still fail exactly where it matters. This project asks:

1. How do YOLO models of different sizes compare in accuracy (mAP) and speed (FPS)?
2. How does recall change as water visibility gets worse?
3. Which classes and conditions cause the most failures, and why?

## Dataset

[Brackish Dataset](https://vap.aau.dk/the-brackish-dataset/) (Aalborg University): underwater footage from Limfjorden, Denmark, with bounding boxes for 6 classes: `fish`, `small_fish`, `crab`, `shrimp`, `jellyfish`, `starfish`.

- Images are **not** included in this repository. Use `scripts/download_data.py`.
- This project uses the YOLO-format export on Hugging Face (`dronefreak/Brackish`, CC BY 4.0, 11,739 / 1,467 / 1,468 train / val / test images).
- Copyright of the dataset belongs to the original authors. Please cite:

> M. Pedersen, J. B. Haurum, R. Gade, T. B. Moeslund, N. Madsen. "Detection of Marine Animals in a New Underwater Dataset with Varying Visibility." CVPR Workshops, 2019.

## Method

| Step | Script | Output |
|---|---|---|
| 1. Download data | `scripts/download_data.py` | `data/brackish/` |
| 2. Train models | `scripts/train.py` | `runs/train/<model>/weights/best.pt` |
| 3. Benchmark on test split | `scripts/benchmark.py` | `results/benchmark.csv` |
| 4. Plot accuracy vs. speed | `scripts/plot_results.py` | `results/accuracy_vs_speed.png` |
| 5. Visibility analysis | `scripts/analyze_visibility.py` | `results/recall_by_visibility.csv`, `.png` |
| 6. Failure gallery | `scripts/failure_gallery.py` | `results/failures/gallery.jpg` |

**Visibility proxy:** the dataset has no turbidity labels, so each test image is scored by its grayscale RMS contrast (lower contrast ≈ murkier water) and split into quantile bins. Recall at IoU ≥ 0.5 is computed per bin.

## Results

_To be filled in after experiments._

| Model | mAP50 | mAP50-95 | Precision | Recall | Inference (ms/img) | FPS |
|---|---|---|---|---|---|---|
| yolo11n | | | | | | |
| yolo11s | | | | | | |
| yolo11m | | | | | | |

**Key findings**

- _TBD_

**Failure examples**

- _TBD (add images of missed / false detections and explain them)_

## Reproduce

**Google Colab (recommended):** open `colab_pipeline.ipynb` and run the cells in order. Outputs are saved to Google Drive.

**Local:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py
python scripts/train.py --models yolo11n yolo11s yolo11m --epochs 50
python scripts/benchmark.py --models yolo11n yolo11s yolo11m
python scripts/plot_results.py
python scripts/analyze_visibility.py --model yolo11s
python scripts/failure_gallery.py --model yolo11s --bin Q1
```

Environment used: _fill in (GPU, CUDA, Python, ultralytics version)_

## Limitations

- RMS contrast is only a proxy for turbidity; lighting and background also affect it.
- FPS depends heavily on hardware; compare models only within the same machine.
- The class distribution is imbalanced (shrimp and jellyfish are rare).

## License

Code: MIT. Dataset: see the original source and its license.
