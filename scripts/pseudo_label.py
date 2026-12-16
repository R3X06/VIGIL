"""Fill in classes a dataset doesn't label, using an existing Vigil model.

CPPE-5 labels gear (coverall, gloves, mask) but not person, face or hands. Training on it
as-is would teach the model that every person in those images is background. This script
runs a trained Vigil detector over the images and adds its confident person / face / hands
boxes as extra labels, then writes a new YOLO dataset whose class list is the source's
classes plus the added ones.

Rules, so pseudo-labels don't undo what the new data is for:
  * only classes in --add are taken from the model; the source's own labels are kept as is
  * a box must score at least --conf
  * a pseudo "hands" box that overlaps a labelled glove (IoA >= --glove-ioa) is dropped:
    reading gloved hands as bare hands is the exact confusion the new data should fix

Counts of what was added and dropped go to artifacts/pseudo_label_stats.json.

  python scripts/pseudo_label.py --src datasets/raw/cppe5_yolo --out datasets/raw/cppe5_pseudo \\
      --weights runs/vigil/yolov8s_ppe/weights/best.pt --gloves-class Gloves
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.association import ioa  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def yolo_to_xyxy(parts: list[str], W: int, H: int) -> tuple[float, float, float, float]:
    x, y, w, h = map(float, parts[1:5])
    return ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)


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
    ap.add_argument("--src", type=Path, required=True, help="YOLO dataset with data.yaml and <split>/images, <split>/labels")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--add", nargs="+", default=["person", "face", "hands"])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--gloves-class", default="Gloves", help="source class name of gloves, for the hands rule")
    ap.add_argument("--glove-ioa", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--stats", type=Path, default=ROOT / "artifacts" / "pseudo_label_stats.json")
    args = ap.parse_args()

    from PIL import Image
    from ultralytics import YOLO

    data = yaml.safe_load((args.src / "data.yaml").read_text(encoding="utf-8"))
    src_names = list(data["names"].values()) if isinstance(data["names"], dict) else list(data["names"])
    clash = set(src_names) & set(args.add)
    if clash:
        sys.exit(f"Source already labels {sorted(clash)}; don't pseudo-label them")
    out_names = src_names + list(args.add)
    gloves_idx = src_names.index(args.gloves_class) if args.gloves_class in src_names else None

    model = YOLO(args.weights)
    model_names = model.names
    want = {i for i, n in model_names.items() if n in args.add}
    missing = set(args.add) - {model_names[i] for i in want}
    if missing:
        sys.exit(f"Model {args.weights} has no class {sorted(missing)}")

    added, dropped_glove = Counter(), 0
    n_images = 0
    splits = {}
    for split in ("train", "val", "test"):
        img_dir = args.src / split / "images"
        if not img_dir.is_dir():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        splits[split] = f"{split}/images"
        # A list source is batched whole by Ultralytics; feed small chunks to bound memory.
        results = (r for i in range(0, len(imgs), 8)
                   for r in model.predict([str(p) for p in imgs[i:i + 8]], conf=args.conf, imgsz=args.imgsz,
                                          device=args.device, verbose=False))
        for res in results:
            img = Path(res.path)
            W, H = Image.open(img).size
            lbl = args.src / split / "labels" / (img.stem + ".txt")
            lines = [ln for ln in (lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else []) if ln.strip()]
            gloves = [yolo_to_xyxy(ln.split(), W, H) for ln in lines if gloves_idx is not None and int(ln.split()[0]) == gloves_idx]
            for c, (x1, y1, x2, y2) in zip(res.boxes.cls.tolist(), res.boxes.xyxy.tolist()):
                c = int(c)
                if c not in want:
                    continue
                name = model_names[c]
                if name == "hands" and any(ioa((x1, y1, x2, y2), g) >= args.glove_ioa for g in gloves):
                    dropped_glove += 1
                    continue
                k = out_names.index(name)
                lines.append(f"{k} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                added[name] += 1
            link_or_copy(img, args.out / split / "images" / img.name)
            (args.out / split / "labels").mkdir(parents=True, exist_ok=True)
            (args.out / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            n_images += 1

    (args.out / "data.yaml").write_text(yaml.safe_dump({"path": ".", **splits, "names": out_names}, sort_keys=False),
                                        encoding="utf-8")
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(args.src).replace("\\", "/"), "weights": str(args.weights).replace("\\", "/"),
        "conf": args.conf, "glove_ioa": args.glove_ioa, "images": n_images,
        "added": dict(added), "hands_dropped_on_labelled_gloves": dropped_glove,
    }
    args.stats.parent.mkdir(exist_ok=True)
    args.stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
