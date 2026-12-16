"""Fine-tuned YOLO vs zero-shot VLM on the same hand-labelled clips.

Both systems are reduced to window-level flags ("was anyone missing item X in
this window?") and scored against the same ground-truth windows. Writes
artifacts/vlm_compare.json with accuracy, precision/recall, speed and cost.

This makes one API call per window per clip, so it costs money: the script
prints the number of calls and asks before starting (skip with --yes).

  python scripts/vlm_compare.py --clips clips/
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.config import load_config  # noqa: E402
from vigil.evaluation import Interval, to_windows, window_counts  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=ROOT / "clips")
    ap.add_argument("--labels", type=Path, default=ROOT / "labels" / "clips")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "videos")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    from vigil.vlm_baseline import run_vlm_baseline

    cfg = load_config()
    items = cfg.items
    window_s = float(cfg.evaluation.get("window_s", 2.0))

    jobs = []
    for gt_file in sorted(args.labels.glob("*.json")):
        clip = next((p for p in args.clips.glob(gt_file.stem + ".*") if p.suffix.lower() in VIDEO_EXT), None)
        ev = args.runs / gt_file.stem / "events.json"
        if clip is None or not ev.exists():
            print(f"skip {gt_file.stem}: need both the clip and runs/videos/{gt_file.stem}/events.json")
            continue
        jobs.append((gt_file, clip, ev))
    if not jobs:
        sys.exit("Nothing to compare.")

    n_calls = sum(math.ceil(json.loads(g.read_text())["duration_s"] / window_s) for g, _, _ in jobs)
    print(f"{len(jobs)} clips, ~{n_calls} API calls to {cfg.llm.get('model')}.")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        return

    gt_w, yolo_w, vlm_w, per_clip = [], [], [], []
    yolo_time = vlm_time = video_s = 0.0
    vlm_cost = 0.0
    for gt_file, clip, ev_file in jobs:
        gt_doc = json.loads(gt_file.read_text(encoding="utf-8"))
        dur = float(gt_doc["duration_s"])
        gt = [Interval(v["item"], v["start_s"], v["end_s"]) for v in gt_doc["violations"]]
        ev = json.loads(ev_file.read_text(encoding="utf-8"))
        pred = [Interval(e["item"], e["start_s"], e["end_s"]) for e in ev["events"]]
        g, y = to_windows(gt, dur, window_s, items), to_windows(pred, dur, window_s, items)
        v = run_vlm_baseline(clip, items, cfg.llm, cfg.vlm_baseline, window_s)
        n = min(len(g), len(y), len(v["windows"]))
        gt_w += g[:n]; yolo_w += y[:n]; vlm_w += v["windows"][:n]
        yolo_time += ev.get("wall_time_s") or 0.0
        vlm_time += v["total_latency_s"]
        vlm_cost += v["total_cost_usd"] or 0.0
        video_s += dur
        per_clip.append({"clip": gt_file.stem, "vlm": v})
        print(f"{clip.name}: VLM {v['total_latency_s']}s, ${v['total_cost_usd']}")

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window_s": window_s, "items": items, "n_windows": len(gt_w), "video_seconds": round(video_s, 1),
        "yolo": {
            "weights": cfg.detector["weights"],
            "scores": window_counts(yolo_w, gt_w, items),
            "processing_s": round(yolo_time, 2),
            "realtime_factor": round(video_s / yolo_time, 2) if yolo_time else None,
            "cost_usd": 0.0,
            "note": "processing_s is from events.json wall time (includes video annotation).",
        },
        "vlm": {
            "model": cfg.llm.get("model"),
            "backend": cfg.llm.get("backend", "api"),
            "frames_per_window": cfg.vlm_baseline.get("frames_per_window"),
            "scores": window_counts(vlm_w, gt_w, items),
            "processing_s": round(vlm_time, 2),
            "realtime_factor": round(video_s / vlm_time, 2) if vlm_time else None,
            "cost_usd": round(vlm_cost, 4),
            "cost_per_video_hour_usd": round(vlm_cost / video_s * 3600, 2) if video_s else None,
            "prices_per_mtok": [cfg.llm.get("price_in_per_mtok"), cfg.llm.get("price_out_per_mtok")],
        },
        "per_clip": per_clip,
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "vlm_compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("-> artifacts/vlm_compare.json")


if __name__ == "__main__":
    main()
