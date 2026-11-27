"""Get the Brackish dataset (YOLO format) and write data/brackish.yaml.

Typical Colab use:
    python scripts/download_data.py --out /content/brackish \
        --cache-zip /content/drive/MyDrive/underwater-yolo-benchmark/brackish.zip

- If the cache zip exists, it is unzipped (fast, a few minutes).
- Otherwise the dataset is downloaded from Hugging Face (slow: ~29k files) and then
  saved to the cache zip so the next session can skip the download.
--skip-download: only (re)write the config for data already in --out.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import yaml


def write_config(out: Path) -> Path:
    yamls = sorted(p for p in out.rglob("data.yaml") if ".cache" not in p.parts)
    if not yamls:
        raise SystemExit(f"data.yaml not found under {out}. Check the downloaded layout.")
    data_yaml = yamls[0]

    cfg = yaml.safe_load(data_yaml.read_text())
    root = data_yaml.parent
    for split in ("train", "val", "test"):
        for d in dict.fromkeys((split, "valid" if split == "val" else split)):
            if (root / d / "images").exists():
                cfg[split] = f"{d}/images"
                break
            # Hugging Face repos split big folders into shards: train/shard_000/images, ...
            shards = sorted(p.relative_to(root).as_posix() for p in (root / d).glob("shard_*/images"))
            if shards:
                cfg[split] = shards
                break
    cfg["path"] = str(root)

    fixed = Path("data/brackish.yaml")
    fixed.parent.mkdir(parents=True, exist_ok=True)
    fixed.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="dronefreak/Brackish")
    parser.add_argument("--out", default="data/brackish")
    parser.add_argument("--cache-zip", default=None, help="zip to reuse / create (e.g. on Google Drive)")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_zip) if args.cache_zip else None
    colab_repo = Path("/content/drive/MyDrive/underwater-yolo-benchmark")
    if cache is None and colab_repo.exists():  # on Colab with Drive mounted: cache by default
        cache = colab_repo / "brackish.zip"

    if args.skip_download:
        pass
    elif cache and cache.exists():
        print(f"Unzipping cached dataset {cache} ...")
        subprocess.run(["unzip", "-q", "-o", str(cache), "-d", str(out)], check=True)
    else:
        import time
        from huggingface_hub import snapshot_download
        print("Downloading from Hugging Face (this can take a long time) ...", flush=True)
        for attempt in range(1, 11):  # resumes: files already in --out are skipped
            try:
                snapshot_download(repo_id=args.repo, repo_type="dataset", local_dir=str(out),
                                  max_workers=args.max_workers)
                break
            except Exception as e:  # network hiccups / rate limits
                print(f"Attempt {attempt} failed: {type(e).__name__}: {e}. Retrying in 30s ...", flush=True)
                time.sleep(30)
        else:
            raise SystemExit("Download failed 10 times. Re-run this cell to resume.")
        if cache:
            print(f"Saving dataset to {cache} for next time ...")
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path("/tmp") / cache.name
            subprocess.run(["zip", "-q", "-r", "-0", str(tmp), ".", "-x", ".cache/*"],
                           cwd=str(out), check=True)
            shutil.copy(tmp, cache)
            tmp.unlink()

    fixed = write_config(out)
    print(f"Dataset at {out}")
    print(f"Config written to {fixed}:")
    print(fixed.read_text())


if __name__ == "__main__":
    main()
