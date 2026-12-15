"""Convert a Roboflow COCO export (split/_annotations.coco.json + images) to YOLO layout.

Writes <out>/<split>/images, <out>/<split>/labels and <out>/data.yaml, which
scripts/prepare_dataset.py then reads like any YOLO dataset.

  python scripts/coco_to_yolo.py --src datasets/raw/sh17_hf/SH17-dataset-1 --out datasets/raw/sh17_yolo
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import yaml


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names: list[str] | None = None
    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    for split_dir in sorted(p for p in args.src.iterdir() if p.is_dir()):
        ann = split_dir / "_annotations.coco.json"
        if not ann.exists() or split_dir.name not in split_map:
            continue
        coco = json.loads(ann.read_text(encoding="utf-8"))
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        # Roboflow adds a supercategory placeholder (id 0, no annotations); keep only used categories.
        used = {a["category_id"] for a in coco["annotations"]}
        cats = [c for c in cats if c["id"] in used or c.get("supercategory") != "none"]
        split_names = [c["name"] for c in cats]
        if names is None:
            names = split_names
        cat_index = {c["id"]: names.index(c["name"]) for c in cats if c["name"] in names}

        split = split_map[split_dir.name]
        img_out, lbl_out = args.out / split / "images", args.out / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        by_img: dict[int, list] = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        counts: Counter = Counter()
        n = 0
        for im in coco["images"]:
            src = split_dir / im["file_name"]
            if not src.exists():
                continue
            w, h = im["width"], im["height"]
            lines = []
            for a in by_img.get(im["id"], []):
                if a["category_id"] not in cat_index:
                    continue
                x, y, bw, bh = a["bbox"]
                if bw <= 0 or bh <= 0:
                    continue
                c = cat_index[a["category_id"]]
                lines.append(f"{c} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                counts[names[c]] += 1
            link_or_copy(src, img_out / src.name)
            (lbl_out / (src.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            n += 1
        print(f"{split}: {n} images, {sum(counts.values())} boxes")

    if names is None:
        raise SystemExit(f"No _annotations.coco.json found under {args.src}")
    (args.out / "data.yaml").write_text(yaml.safe_dump({
        "path": ".", "train": "train/images", "val": "val/images", "test": "test/images",
        "names": {i: n for i, n in enumerate(names)},
    }, sort_keys=False), encoding="utf-8")
    print("classes:", names)


if __name__ == "__main__":
    main()
