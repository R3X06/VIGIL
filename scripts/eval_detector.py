"""Box-level evaluation on the held-out test split.

Writes artifacts/detector_metrics.json (mAP@50, mAP@50-95, per-class AP,
precision/recall) and copies the confusion matrix image into artifacts/.

  python scripts/eval_detector.py --weights runs/vigil/yolov8s_ppe/weights/best.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.config import load_config  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=cfg.detector["weights"])
    ap.add_argument("--data", default=str(ROOT / "data" / "vigil.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="detector_metrics.json",
                    help="file name under artifacts/; the confusion-matrix images are only copied for the default")
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size the weights were trained at")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    kw = {"imgsz": args.imgsz} if args.imgsz else {}
    m = model.val(data=args.data, split=args.split, device=args.device, plots=True,
                  project=str(ROOT / "runs" / "vigil_eval"), name=Path(args.out).stem, exist_ok=True, **kw)
    box = m.box
    names = model.names
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[names[int(c)]] = {"precision": float(p), "recall": float(r),
                                    "ap50": float(ap50), "ap50_95": float(ap)}

    cm = getattr(m, "confusion_matrix", None)
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": args.weights,
        "weights_sha256_16": sha256(Path(args.weights)),
        "data": args.data,
        "split": args.split,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": per_class,
        "confusion_matrix": cm.matrix.tolist() if cm is not None else None,
        "confusion_labels": [names[i] for i in sorted(names)] + ["background"],
        "speed_ms_per_image": dict(m.speed) if hasattr(m, "speed") else None,
    }
    art = ROOT / "artifacts"
    art.mkdir(exist_ok=True)
    (art / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.out == "detector_metrics.json":
        for fname in ("confusion_matrix_normalized.png", "confusion_matrix.png"):
            src = Path(m.save_dir) / fname
            if src.exists():
                shutil.copy2(src, art / fname)
    print(f"mAP@50={out['map50']:.3f}  mAP@50-95={out['map50_95']:.3f}  -> artifacts/{args.out}")


if __name__ == "__main__":
    main()
