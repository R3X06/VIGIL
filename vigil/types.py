"""Plain data types shared by the detector adapter, rules engine and evaluation.

Nothing here imports torch or OpenCV, so the decision logic can be tested
without a GPU, a model or a video.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class Detection:
    cls: str
    box: Box
    conf: float
    track_id: int | None = None  # set for tracked classes (persons)


@dataclass
class FrameDetections:
    frame_idx: int
    timestamp_s: float
    detections: list[Detection]


@dataclass
class PersonObservation:
    """What the frame says about one tracked person."""
    track_id: int
    box: Box
    conf: float
    present: set[str] = field(default_factory=set)  # gear + body parts associated to this person
    boxes: dict[str, list[Box]] = field(default_factory=dict)  # the associated boxes, by class


@dataclass
class ViolationEvent:
    event_id: str
    track_id: int
    item: str
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    missing_frames: int          # frames inside the event where the item was judged missing
    snapshot_frame: int          # frame at which the event opened (N-th missing frame)
    snapshot_path: str | None = None
    closed_by: str = "open"      # "gear_seen" | "track_lost" | "end_of_video" | "open"

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration_s"] = round(self.duration_s, 3)
        return d
