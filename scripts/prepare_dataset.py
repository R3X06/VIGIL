"""Remap a YOLO-format PPE dataset onto Vigil's classes and write data/vigil.yaml.

Handles two layouts:
  1. A dataset with data.yaml listing train/val[/test] image dirs (Roboflow exports).
  2. A flat folder: --images DIR --labels DIR plus --names FILE (one class per line,
     or a data.yaml). SH17 can be used this way.

When there is no test split, one is carved out deterministically (hash of file stem),
so the held-out set never changes between runs.

Examples:
  python scripts/prepare_dataset.py --list-classes --src datasets/raw/sh17
  python scripts/prepare_dataset.py --src datasets/raw/sh17 --mapping configs/mappings/sh17.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.config import load_config  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_names(src: Path, names_file: Path | None) -> list[str]:
    f = names_file or (src / "data.yaml")
    if f.suffix in {".yaml", ".yml"}:
        names = yaml.safe_load(f.read_text(encoding="utf-8"))["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        return list(names)
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def split_of(stem: str, val: float, test: float) -> str:
    h = int(hashlib.sha1(stem.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def label_for(img: Path) -> Path:
    # Standard YOLO convention: .../images/x.jpg -> .../labels/x.txt
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def collect(src: Path, args) -> dict[str, list[tuple[Path, Path]]]:
    data_yaml = src / "data.yaml"
    if args.images:
        imgs = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXT)
        lbl_dir = Path(args.labels)
        pairs = [(p, lbl_dir / (p.stem + ".txt")) for p in imgs]
        out: dict[str, list] = {"train": [], "val": [], "test": []}
        for p in pairs:
            out[split_of(p[0].stem, args.val_frac, args.test_frac)].append(p)
        return out
    if not data_yaml.exists():
        sys.exit(f"No data.yaml in {src}; pass --images/--labels/--names for a flat dataset.")
    d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(d.get("path", src))
    base = base if base.is_absolute() else src
    out = {}
    for split in ("train", "val", "test"):
        rel = d.get(split)
        if not rel:
            continue
        # Roboflow exports often write "../train/images", relative to nothing useful.
        candidates = [base / rel, src / rel, src / split / "images", src / "images" / split]
        if split == "val":
            candidates += [src / "valid" / "images", src / "images" / "valid"]
        cand = next((c.resolve() for c in candidates if c.is_dir()), None)
        if cand is None:
            sys.exit(f"Could not find the {split} images for {rel!r} under {src}")
        imgs = sorted(p for p in cand.rglob("*") if p.suffix.lower() in IMG_EXT)
        out[split] = [(p, label_for(p)) for p in imgs]
    if "test" not in out:
        moved = [p for p in out.get("train", []) if split_of(p[0].stem, 0.0, args.test_frac) == "test"]
        out["train"] = [p for p in out["train"] if p not in moved]
        out["test"] = moved
    if "val" not in out:
        moved = [p for p in out["train"] if split_of(p[0].stem, args.val_frac, 0.0) == "val"]
        out["train"] = [p for p in out["train"] if p not in moved]
        out["val"] = moved
    return out


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--mapping", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "vigil")
    ap.add_argument("--images")
    ap.add_argument("--labels")
    ap.add_argument("--names", type=Path)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--list-classes", action="store_true")
    args = ap.parse_args()

    names = read_names(args.src, args.names)
    if args.list_classes:
        for i, n in enumerate(names):
            print(f"{i:3d}  {n}")
        return
    if not args.mapping:
        sys.exit("--mapping is required")

    cfg = load_config()
    mapping = yaml.safe_load(args.mapping.read_text(encoding="utf-8")) or {}
    bad = {v for v in mapping.values() if v is not None and v not in cfg.classes}
    if bad:
        sys.exit(f"Mapping targets not in configs/vigil.yaml classes: {sorted(bad)}")
    src_to_dst = {i: cfg.classes.index(mapping[n]) for i, n in enumerate(names) if mapping.get(n)}
    unmapped = [n for n in names if not mapping.get(n)]
    print(f"Mapped {len(src_to_dst)}/{len(names)} source classes. Dropped: {unmapped}")

    splits = collect(args.src, args)
    stats = {"source": str(args.src), "mapping": str(args.mapping), "splits": {}}
    for split, pairs in splits.items():
        boxes = Counter()
        n_img = 0
        for img, lbl in pairs:
            lines = []
            if lbl.exists():
                for ln in lbl.read_text(encoding="utf-8").splitlines():
                    parts = ln.split()
                    if len(parts) < 5:
                        continue
                    c = int(float(parts[0]))
                    if c in src_to_dst:
                        nc = src_to_dst[c]
                        # Keep only the box (first 4 coords) even if the source has polygons.
                        if len(parts) > 5:
                            xs, ys = list(map(float, parts[1::2])), list(map(float, parts[2::2]))
                            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                            parts = [str(nc), f"{(x1+x2)/2:.6f}", f"{(y1+y2)/2:.6f}", f"{x2-x1:.6f}", f"{y2-y1:.6f}"]
                        else:
                            parts[0] = str(nc)
                        lines.append(" ".join(parts))
                        boxes[cfg.classes[nc]] += 1
            link_or_copy(img, args.out / "images" / split / img.name)
            (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
            (args.out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            n_img += 1
        stats["splits"][split] = {"images": n_img, "boxes": dict(boxes)}
        print(f"{split:5s}: {n_img} images, boxes {dict(boxes)}")
        if n_img == 0:
            print(f"WARNING: the {split} split is empty. Adjust --val-frac/--test-frac or the source splits.")
        missing_cls = [c for c in set(mapping.values()) if c and boxes[c] == 0]
        if n_img and missing_cls:
            print(f"WARNING: no {sorted(missing_cls)} boxes in {split}; per-class metrics for them will be empty.")

    data_yaml = {
        "path": str(args.out.resolve()).replace("\\", "/"),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: n for i, n in enumerate(cfg.classes)},
    }
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "vigil.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Wrote data/vigil.yaml and artifacts/dataset_stats.json")


if __name__ == "__main__":
    main()
