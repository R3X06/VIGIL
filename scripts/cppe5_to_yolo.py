"""Download CPPE-5 from Hugging Face and write it as a YOLO dataset.

CPPE-5 (Dagli & Shaikh, 2021, arXiv:2112.09569) is ~1,000 real photos of medical PPE with
boxes for Coverall, Face_Shield, Gloves, Goggles and Mask. It adds the white and blue
suits and nitrile/latex gloves that SH17 has few of.

It does NOT label person, face or hands. Run scripts/pseudo_label.py on the output before
training, or every unlabelled person in these images teaches the model "background".

Output layout (what prepare_dataset.py reads):
  <out>/train/images, <out>/train/labels, <out>/test/images, <out>/test/labels, <out>/data.yaml

License: the Hugging Face card lists it as "unknown". Fine for a portfolio project; check
before any commercial use.

  python scripts/cppe5_to_yolo.py --out datasets/raw/cppe5_yolo
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REPO = "rishitdagli/cppe-5"
PARQUET = "https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/default/{split}/0000.parquet"
NAMES = ["Coverall", "Face_Shield", "Gloves", "Goggles", "Mask"]  # the dataset's ClassLabel order


def download(split: str, cache: Path) -> Path:
    import urllib.request

    p = cache / f"cppe5_{split}.parquet"
    if not p.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"downloading {split} parquet ...")
        urllib.request.urlretrieve(PARQUET.format(repo=REPO, split=split), p)
    return p


def convert(parquet: Path, out: Path, split: str) -> dict:
    import pandas as pd
    from PIL import Image

    df = pd.read_parquet(parquet)
    (out / split / "images").mkdir(parents=True, exist_ok=True)
    (out / split / "labels").mkdir(parents=True, exist_ok=True)
    n_boxes, clipped, skipped = 0, 0, 0
    for row in df.itertuples(index=False):
        img = Image.open(io.BytesIO(row.image["bytes"]))
        img = img.convert("RGB")
        W, H = img.size  # trust the pixels; a few rows' width/height columns disagree
        stem = f"cppe5_{int(row.image_id):05d}"
        img.save(out / split / "images" / f"{stem}.jpg", quality=95)
        lines = []
        for (x, y, w, h), c in zip(row.objects["bbox"], row.objects["category"]):
            # COCO format: x_min, y_min, width, height in pixels
            x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(W, x + w), min(H, y + h)
            if (x1, y1, x2, y2) != (x, y, x + w, y + h):
                clipped += 1
            if x2 - x1 < 2 or y2 - y1 < 2:
                skipped += 1
                continue
            lines.append(f"{int(c)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (out / split / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        n_boxes += len(lines)
    return {"images": len(df), "boxes": n_boxes, "clipped_to_image": clipped, "dropped_degenerate": skipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "raw" / "cppe5_yolo")
    ap.add_argument("--cache", type=Path, default=ROOT / "datasets" / "raw" / "cppe5_parquet")
    args = ap.parse_args()
    for split in ("train", "test"):
        print(split, convert(download(split, args.cache), args.out, split))
    data = {"path": ".", "train": "train/images", "test": "test/images", "names": list(NAMES)}
    (args.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"-> {args.out}  (next: scripts/pseudo_label.py)")


if __name__ == "__main__":
    main()
