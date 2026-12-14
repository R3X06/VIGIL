"""Ultralytics YOLOv8 + ByteTrack adapter.

This is the only module that touches ultralytics. It turns a video into a stream
of (FrameDetections, frame image) pairs; everything downstream is plain Python.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .types import Detection, FrameDetections


class YoloTracker:
    def __init__(self, cfg: Config, weights: str | None = None, device: str | None = None):
        from ultralytics import YOLO  # imported here so the rest of the package works without it

        self.cfg = cfg
        d = cfg.detector
        self.model = YOLO(weights or d["weights"])
        self.conf = float(d.get("conf", 0.35))
        self.iou = float(d.get("iou", 0.5))
        self.imgsz = int(d.get("imgsz", 640))
        self.tracker = d.get("tracker", "bytetrack.yaml")
        self.device = device
        names = self.model.names  # {idx: name}
        unknown = set(names.values()) - set(cfg.classes)
        if unknown:
            raise ValueError(
                f"Model classes {sorted(unknown)} are not in configs/vigil.yaml `classes`. "
                "Train on the remapped dataset (scripts/prepare_dataset.py) or update the config."
            )
        self.names = names

    def detect_frame(self, frame: np.ndarray, frame_idx: int, timestamp_s: float) -> FrameDetections:
        res = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        dets: list[Detection] = []
        b = res.boxes
        if b is not None and len(b):
            xyxy = b.xyxy.cpu().numpy()
            cls = b.cls.cpu().numpy().astype(int)
            conf = b.conf.cpu().numpy()
            ids = b.id.cpu().numpy().astype(int) if b.id is not None else [None] * len(cls)
            for box, c, p, tid in zip(xyxy, cls, conf, ids):
                name = self.names[int(c)]
                dets.append(Detection(
                    cls=name,
                    box=tuple(float(v) for v in box),
                    conf=float(p),
                    track_id=int(tid) if (tid is not None and name == self.cfg.person_class) else None,
                ))
        return FrameDetections(frame_idx, timestamp_s, dets)

    def iter_video(self, path: str | Path, max_frames: int | None = None) -> Iterator[tuple[FrameDetections, np.ndarray]]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (max_frames is not None and idx >= max_frames):
                    break
                yield self.detect_frame(frame, idx, idx / fps), frame
                idx += 1
        finally:
            cap.release()


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return {"fps": fps, "frames": n, "width": w, "height": h, "duration_s": n / fps if fps else 0.0}
