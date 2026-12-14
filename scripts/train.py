"""Fine-tune YOLOv8 on the remapped PPE dataset.

  python scripts/train.py --model yolov8s.pt --epochs 60 --device 0

On Colab use notebooks/train_colab.ipynb, which runs this same script.
Weights land in runs/vigil/<name>/weights/best.pt; point configs/vigil.yaml at it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "vigil.yaml"))
    ap.add_argument("--model", default="yolov8s.pt", help="COCO-pretrained starting point")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for first GPU, cpu for CPU")
    ap.add_argument("--name", default="yolov8s_ppe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, project=str(ROOT / "runs" / "vigil"), name=args.name,
        seed=args.seed, deterministic=True, patience=args.patience, exist_ok=True,
    )
    run_dir = ROOT / "runs" / "vigil" / args.name
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "train_run.json").write_text(json.dumps({
        "base_model": args.model, "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
        "seed": args.seed, "data": args.data, "run_dir": str(run_dir),
        "best_weights": str(run_dir / "weights" / "best.pt"),
    }, indent=2), encoding="utf-8")
    print(f"Best weights: {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
