"""Detect -> track -> associate -> rules, over a whole video.

`run_on_detections` is the pure core (testable with synthetic detections).
`run_video` wires it to the YOLO tracker, writes snapshots, an annotated video,
events.json and detections.jsonl (every frame's raw tracker output).

Because detections.jsonl holds the detector's output before any rule runs, rule changes
can be re-scored with `rerun_rules` in seconds, on exactly the same detections.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .association import associate
from .config import Config, load_config
from .rules import RulesEngine
from .stitch import TrackStitcher
from .types import Detection, FrameDetections, PersonObservation, ViolationEvent

OnFrame = Callable[[FrameDetections, list[PersonObservation], list[ViolationEvent], list[ViolationEvent]], None]


def run_on_detections(frames: Iterable[FrameDetections], cfg: Config, on_frame: OnFrame | None = None,
                      stats: dict | None = None) -> list[ViolationEvent]:
    engine = RulesEngine(gear=cfg.gear, cfg=cfg.rules)
    s = cfg.stitch
    stitcher = TrackStitcher(cfg.person_class, s.max_gap_s, s.min_iou, s.max_center_dist) if s.enabled else None
    for fd in frames:
        if stitcher is not None:
            fd = stitcher(fd)
        people = associate(fd.detections, cfg.person_class, cfg.min_ioa)
        opened = engine.update(fd.frame_idx, fd.timestamp_s, people)
        if on_frame is not None:
            on_frame(fd, people, opened, engine.open_events())
    if stats is not None:
        stats["id_merges"] = stitcher.merges if stitcher else 0
    return engine.finish()


# -- detection cache ---------------------------------------------------------

def frame_to_json(fd: FrameDetections) -> str:
    return json.dumps({"f": fd.frame_idx, "t": round(fd.timestamp_s, 4), "d": [
        [d.cls, *(round(v, 1) for v in d.box), round(d.conf, 3), d.track_id] for d in fd.detections]})


def load_detections(path: str | Path) -> list[FrameDetections]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out.append(FrameDetections(r["f"], r["t"], [
                Detection(c, (x1, y1, x2, y2), conf, tid) for c, x1, y1, x2, y2, conf, tid in r["d"]]))
    return out


def events_doc(video_name: str, info: dict, cfg: Config, events: list[ViolationEvent], **extra) -> dict:
    return {
        "video": video_name,
        "video_info": info,
        **extra,
        "rules": vars(cfg.rules),
        "tracking": {"stitch": vars(cfg.stitch)},
        "required_gear": {g.item: g.evidence for g in cfg.gear},
        "events": [e.to_dict() for e in events],
    }


def rerun_rules(run_dir: str | Path, cfg: Config) -> dict:
    """Re-apply the rules to a saved run's detections.jsonl. No video or model needed.

    Snapshot paths from the original run are kept only for events whose ID and time
    still match; the annotated video still shows the original run.
    """
    run_dir = Path(run_dir)
    prev = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))
    stats: dict = {}
    events = run_on_detections(load_detections(run_dir / "detections.jsonl"), cfg, stats=stats)
    old = {(e["event_id"], e["start_frame"]): e.get("snapshot_path") for e in prev.get("events", [])}
    for ev in events:
        ev.snapshot_path = old.get((ev.event_id, ev.start_frame))
    keep = {k: prev[k] for k in ("frames_processed", "wall_time_s", "pipeline_fps", "weights") if k in prev}
    return events_doc(prev["video"], prev["video_info"], cfg, events, **keep, id_merges=stats["id_merges"],
                      rules_rerun_from_cache=True)


def run_video(
    video: str | Path,
    out_dir: str | Path,
    cfg: Config | None = None,
    weights: str | None = None,
    device: str | None = None,
    annotate: bool = True,
    max_frames: int | None = None,
) -> dict:
    import cv2

    from .annotate import draw_frame
    from .detector import YoloTracker, video_info

    cfg = cfg or load_config()
    out = Path(out_dir)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    info = video_info(video)
    tracker = YoloTracker(cfg, weights=weights, device=device)

    writer = None
    snapshots: dict[str, str] = {}
    current_img = {}

    def on_frame(fd, people, opened, active):
        nonlocal writer
        img = current_img["img"]
        if opened or annotate:
            vis = draw_frame(img, fd, people, active, cfg)
        for ev in opened:
            p = out / "snapshots" / f"{ev.event_id}_t{ev.track_id}_{ev.item}.jpg"
            cv2.imwrite(str(p), vis)
            snapshots[ev.event_id] = str(p.relative_to(out)).replace("\\", "/")
        if annotate:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (w, h))
            writer.write(vis)

    def frames():
        for fd, img in tracker.iter_video(video, max_frames=max_frames):
            current_img["img"] = img
            yield fd

    t0 = time.perf_counter()
    n_frames = 0

    cache = open(out / "detections.jsonl", "w", encoding="utf-8")

    def counted():
        nonlocal n_frames
        for fd in frames():
            n_frames += 1
            cache.write(frame_to_json(fd) + "\n")
            yield fd

    stats: dict = {}
    try:
        events = run_on_detections(counted(), cfg, on_frame, stats=stats)
    finally:
        cache.close()
        if writer is not None:
            writer.release()
    elapsed = time.perf_counter() - t0
    for ev in events:
        ev.snapshot_path = snapshots.get(ev.event_id)

    result = events_doc(
        Path(video).name, info, cfg, events,
        frames_processed=n_frames,
        wall_time_s=round(elapsed, 3),
        pipeline_fps=round(n_frames / elapsed, 2) if elapsed else None,
        weights=weights or cfg.detector.get("weights"),
        id_merges=stats["id_merges"],
    )
    (out / "events.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
