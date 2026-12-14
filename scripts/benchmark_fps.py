"""Throughput on CPU vs GPU.

Measures two numbers per device on the same clip:
  - detector_fps: YOLO + ByteTrack only
  - pipeline_fps: detection + association + rules (no video writing)
The first `--warmup` frames are excluded (model load, CUDA init).

  python scripts/benchmark_fps.py clips/clip01.mp4 --devices cpu 0
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.association import associate  # noqa: E402
from vigil.config import load_config  # noqa: E402
from vigil.rules import RulesEngine  # noqa: E402


def bench(video: Path, device: str, frames: int, warmup: int, cfg) -> dict:
    import cv2

    from vigil.detector import YoloTracker

    tracker = YoloTracker(cfg, device=device)
    engine = RulesEngine(cfg.gear, cfg.rules)
    cap = cv2.VideoCapture(str(video))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    det_t = rule_t = 0.0
    n = idx = 0
    while n < frames:
        ok, img = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop short clips
            ok, img = cap.read()
            if not ok:
                break
        t0 = time.perf_counter()
        fd = tracker.detect_frame(img, idx, idx / fps_src)
        t1 = time.perf_counter()
        engine.update(fd.frame_idx, fd.timestamp_s, associate(fd.detections, cfg.person_class, cfg.min_ioa))
        t2 = time.perf_counter()
        idx += 1
        if idx > warmup:
            det_t += t1 - t0
            rule_t += t2 - t1
            n += 1
    cap.release()
    return {
        "device": device, "frames": n, "imgsz": tracker.imgsz,
        "detector_fps": round(n / det_t, 2) if det_t else None,
        "pipeline_fps": round(n / (det_t + rule_t), 2) if det_t else None,
        "rules_ms_per_frame": round(1000 * rule_t / n, 3) if n else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config()

    import torch

    results = []
    for d in args.devices:
        if d != "cpu" and not torch.cuda.is_available():
            print(f"skip device {d}: CUDA not available")
            continue
        r = bench(args.video, d, args.frames, args.warmup, cfg)
        if d != "cpu":
            r["gpu_name"] = torch.cuda.get_device_name(int(d))
        results.append(r)
        print(r)
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": args.video.name, "weights": cfg.detector["weights"],
        "cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
        "results": results,
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "fps.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
