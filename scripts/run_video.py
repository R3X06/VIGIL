"""Run the full pipeline on one video or a folder of clips.

  python scripts/run_video.py clips/clip01.mp4
  python scripts/run_video.py clips/ --report

Per clip, writes runs/videos/<clip>/events.json, annotated.mp4, snapshots/ and,
with --report, report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.config import load_config  # noqa: E402
from vigil.pipeline import run_video  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "videos")
    ap.add_argument("--weights")
    ap.add_argument("--device")
    ap.add_argument("--no-annotate", action="store_true")
    ap.add_argument("--report", action="store_true", help="also write report.md with Claude")
    ap.add_argument("--config", type=Path)
    args = ap.parse_args()

    cfg = load_config(args.config)
    clips = sorted(p for p in args.source.iterdir() if p.suffix.lower() in VIDEO_EXT) if args.source.is_dir() else [args.source]
    for clip in clips:
        out = args.out / clip.stem
        res = run_video(clip, out, cfg, weights=args.weights, device=args.device, annotate=not args.no_annotate)
        print(f"{clip.name}: {len(res['events'])} events, {res['pipeline_fps']} fps -> {out}")
        if args.report:
            from vigil.report import write_report
            md, llm, unknown = write_report(res, cfg.llm)
            (out / "report.md").write_text(md, encoding="utf-8")
            (out / "report_meta.json").write_text(json.dumps({
                "model": llm.model, "input_tokens": llm.input_tokens, "output_tokens": llm.output_tokens,
                "latency_s": llm.latency_s, "cost_usd": llm.cost_usd, "uncited_event_ids": unknown}, indent=2), encoding="utf-8")
            if unknown:
                print(f"  WARNING: report cites event IDs the rules engine never produced: {unknown}")


if __name__ == "__main__":
    main()
