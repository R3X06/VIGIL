"""Event-level evaluation on your own hand-labelled clips.

For every labels/clips/<clip>.json there must be runs/videos/<clip>/events.json
(produce it with scripts/run_video.py). Writes artifacts/event_eval.json with:
  - event-level precision/recall per item (tIoU matching, one-to-one)
  - window-level scores for the same clips (used for the YOLO vs VLM table)
  - per-clip details, so every number can be traced back to a clip

  python scripts/eval_events.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.config import load_config  # noqa: E402
from vigil.evaluation import (  # noqa: E402
    Interval, PRCounts, event_counts, match_events, merge_counts, to_windows, window_counts,
)


def load_gt(path: Path) -> tuple[list[Interval], float]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [Interval(v["item"], float(v["start_s"]), float(v["end_s"])) for v in d["violations"]], float(d["duration_s"])


def load_pred(path: Path) -> list[Interval]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [Interval(e["item"], float(e["start_s"]), float(e["end_s"])) for e in d["events"]]


def evaluate(labels_dir: Path, runs_dir: Path, cfg) -> dict:
    items = cfg.items
    min_tiou = float(cfg.evaluation.get("min_tiou", 0.3))
    window_s = float(cfg.evaluation.get("window_s", 2.0))
    totals: dict[str, PRCounts] = {}
    all_pred_w, all_gt_w, clips = [], [], []
    missing = []
    run_settings: dict = {}
    id_merges = 0
    for gt_file in sorted(labels_dir.glob("*.json")):
        ev_file = runs_dir / gt_file.stem / "events.json"
        if not ev_file.exists():
            missing.append(gt_file.stem)
            continue
        gt, duration = load_gt(gt_file)
        pred = load_pred(ev_file)
        doc = json.loads(ev_file.read_text(encoding="utf-8"))
        id_merges += doc.get("id_merges", 0)
        settings = {"rules": doc.get("rules"), "tracking": doc.get("tracking")}
        if run_settings and settings != run_settings:
            raise SystemExit(f"{ev_file} was produced with different rules than the other clips: re-run them all")
        run_settings = settings
        counts = event_counts(pred, gt, min_tiou, items)
        merge_counts(totals, counts)
        matches, fps, fns = match_events(pred, gt, min_tiou)
        pw, gw = to_windows(pred, duration, window_s, items), to_windows(gt, duration, window_s, items)
        all_pred_w += pw
        all_gt_w += gw
        clips.append({
            "clip": gt_file.stem, "duration_s": duration, "gt_events": len(gt), "pred_events": len(pred),
            "event_counts": {k: v.to_dict() for k, v in counts.items()},
            "false_positives": [vars(pred[i]) for i in fps],
            "missed": [vars(gt[j]) for j in fns],
            "matched_tiou": [round(s, 3) for _, _, s in matches],
        })
    if missing:
        print(f"No events.json for: {missing} (run scripts/run_video.py on them first)")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "min_tiou": min_tiou,
        "window_s": window_s,
        "rules": run_settings.get("rules") or vars(cfg.rules),
        "tracking": run_settings.get("tracking"),
        "id_merges": id_merges,
        "n_clips": len(clips),
        "event_level": {k: v.to_dict() for k, v in totals.items()},
        "window_level": window_counts(all_pred_w, all_gt_w, items) if clips else None,
        "clips": clips,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=ROOT / "labels" / "clips")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "videos")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "event_eval.json")
    args = ap.parse_args()
    res = evaluate(args.labels, args.runs, load_config())
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    a = res["event_level"].get("all", {})
    print(f"{res['n_clips']} clips  precision={a.get('precision')}  recall={a.get('recall')}  -> {args.out}")


if __name__ == "__main__":
    main()
