"""Measure what each rules change contributes, on the same detections.

Every run of scripts/run_video.py saves the tracker's raw output to detections.jsonl.
This script re-applies the rules to those files under several settings, scores each with
the same evaluation as eval_events.py, and writes artifacts/rules_ablation.json.

The detector never runs here, so every row sees exactly the same boxes and track IDs:
any difference between rows comes from the rules alone. It takes seconds.

  python scripts/ablate_rules.py
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_events import evaluate  # noqa: E402

from vigil.config import StitchConfig, load_config  # noqa: E402
from vigil.pipeline import rerun_rules  # noqa: E402


def variants(cfg):
    secs_only = replace(cfg.rules, end_policy="last_missing")
    return [
        ("seconds thresholds", secs_only, StitchConfig(enabled=False)),
        ("+ events last until resolved", cfg.rules, StitchConfig(enabled=False)),
        ("+ track-ID stitching (v2, current config)", cfg.rules, cfg.stitch),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=ROOT / "labels" / "clips")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "videos")
    ap.add_argument("--v1", type=Path, default=ROOT / "artifacts" / "v1_frame_rules" / "event_eval.json")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "rules_ablation.json")
    args = ap.parse_args()

    base = load_config()
    rows = []
    if args.v1.exists():
        v1 = json.loads(args.v1.read_text(encoding="utf-8"))
        rows.append({"name": "v1: 8-frame thresholds, end at last missing frame", "all": v1["event_level"]["all"],
                     "source": str(args.v1.relative_to(ROOT)).replace("\\", "/")})

    clips = sorted(p.parent for p in args.runs.glob("*/detections.jsonl"))
    if not clips:
        raise SystemExit(f"No detections.jsonl under {args.runs}: re-run scripts/run_video.py first")

    for name, rules, stitch in variants(base):
        cfg = load_config()
        cfg.rules, cfg.stitch = rules, stitch
        with tempfile.TemporaryDirectory() as tmp:
            for run_dir in clips:
                doc = rerun_rules(run_dir, cfg)
                (Path(tmp) / run_dir.name).mkdir()
                (Path(tmp) / run_dir.name / "events.json").write_text(json.dumps(doc), encoding="utf-8")
            res = evaluate(args.labels, Path(tmp), cfg)
        rows.append({"name": name, "rules": vars(rules), "stitch": vars(stitch),
                     "id_merges": res["id_merges"], "all": res["event_level"]["all"],
                     "by_item": {k: v for k, v in res["event_level"].items() if k != "all"}})

    note = ("v1 is the frozen first run. The other rows re-apply the rules to the detections saved by the "
            "current run; each adds one change to the row above. The thresholds were set before re-running, "
            f"but these are the same {len(clips)} clips the v1 errors were diagnosed on, so treat the gain as "
            "in-sample until confirmed on held-out clips.")
    out = {"note": note, "n_clips": len(clips), "rows": rows}
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in rows:
        a = r["all"]
        print(f"{r['name']:52s} TP {a['tp']:2d} FP {a['fp']:2d} FN {a['fn']:2d}  "
              f"P {a['precision']:.3f}  R {a['recall']:.3f}  F1 {a['f1']:.3f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
