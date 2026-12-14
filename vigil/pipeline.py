"""Detect -> track -> associate -> rules, over a whole video.

`run_on_detections` is the pure core (testable with synthetic detections).
`run_video` wires it to the YOLO tracker, writes snapshots, an annotated video
and events.json.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .association import associate
from .config import Config, load_config
from .rules import RulesEngine
from .types import FrameDetections, PersonObservation, ViolationEvent

OnFrame = Callable[[FrameDetections, list[PersonObservation], list[ViolationEvent], list[ViolationEvent]], None]


def run_on_detections(frames: Iterable[FrameDetections], cfg: Config, on_frame: OnFrame | None = None) -> list[ViolationEvent]:
    engine = RulesEngine(gear=cfg.gear, cfg=cfg.rules)
    for fd in frames:
        people = associate(fd.detections, cfg.person_class, cfg.min_ioa)
        opened = engine.update(fd.frame_idx, fd.timestamp_s, people)
        if on_frame is not None:
            on_frame(fd, people, opened, engine.open_events())
    return engine.finish()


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

    def counted():
        nonlocal n_frames
        for fd in frames():
            n_frames += 1
            yield fd

    try:
        events = run_on_detections(counted(), cfg, on_frame)
    finally:
        if writer is not None:
            writer.release()
    elapsed = time.perf_counter() - t0
    for ev in events:
        ev.snapshot_path = snapshots.get(ev.event_id)

    result = {
        "video": Path(video).name,
        "video_info": info,
        "frames_processed": n_frames,
        "wall_time_s": round(elapsed, 3),
        "pipeline_fps": round(n_frames / elapsed, 2) if elapsed else None,
        "weights": weights or cfg.detector.get("weights"),
        "rules": vars(cfg.rules),
        "required_gear": {g.item: g.evidence for g in cfg.gear},
        "events": [e.to_dict() for e in events],
    }
    (out / "events.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
