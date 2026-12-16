"""Repair tracker ID switches before the rules see them.

ByteTrack gives a person a new ID whenever it loses them for a moment (occlusion, a fast
turn, a camera move). To the rules engine a new ID is a new person, so one bad stretch of
detections turns into several separate alerts. On the first evaluation run one person in a
29 s clip received six IDs.

The stitcher keeps a stable ID per person. When the tracker reports an ID it hasn't seen
before, the stitcher looks for a stable person who vanished within the last `max_gap_s`
and isn't visible in this frame, and whose last box is close to the new one: IoU at least
`min_iou`, or centres within `max_center_dist` of the old box's diagonal. The best such
match inherits the new ID; otherwise the newcomer becomes a new stable person.

Raw tracker IDs are never reused by the stitcher, so a person who is genuinely new and
appears far from anyone who left is never merged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .association import box_area, intersection
from .types import Box, Detection, FrameDetections


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def center_dist_ratio(a: Box, b: Box) -> float:
    """Distance between box centres, relative to the diagonal of `a`."""
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    diag = math.hypot(a[2] - a[0], a[3] - a[1]) or 1.0
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / diag


@dataclass
class TrackStitcher:
    person_class: str
    max_gap_s: float = 2.0
    min_iou: float = 0.3
    max_center_dist: float = 0.5
    _raw_to_stable: dict[int, int] = field(default_factory=dict)
    _last: dict[int, tuple[float, Box]] = field(default_factory=dict)  # stable -> (time, box)
    _next_id: int = 1
    merges: int = 0

    def __call__(self, fd: FrameDetections) -> FrameDetections:
        t = fd.timestamp_s
        persons = [d for d in fd.detections if d.cls == self.person_class and d.track_id is not None]
        known = {self._raw_to_stable[d.track_id] for d in persons if d.track_id in self._raw_to_stable}

        newcomers = [d for d in persons if d.track_id not in self._raw_to_stable]
        # Candidates: people who left recently and aren't visible now.
        candidates = {
            sid: box for sid, (ts, box) in self._last.items()
            if sid not in known and 0 < t - ts <= self.max_gap_s
        }
        scored = []
        for d in newcomers:
            for sid, box in candidates.items():
                ov = iou(box, d.box)
                cd = center_dist_ratio(box, d.box)
                if ov >= self.min_iou or cd <= self.max_center_dist:
                    scored.append((ov - cd, d.track_id, sid))
        scored.sort(reverse=True)
        taken_raw, taken_sid = set(), set()
        for _score, raw, sid in scored:
            if raw in taken_raw or sid in taken_sid:
                continue
            self._raw_to_stable[raw] = sid
            taken_raw.add(raw)
            taken_sid.add(sid)
            self.merges += 1
        for d in newcomers:
            if d.track_id not in self._raw_to_stable:
                self._raw_to_stable[d.track_id] = self._next_id
                self._next_id += 1

        out = []
        for d in fd.detections:
            if d.cls == self.person_class and d.track_id is not None:
                sid = self._raw_to_stable[d.track_id]
                self._last[sid] = (t, d.box)
                d = replace(d, track_id=sid)
            out.append(d)
        return FrameDetections(fd.frame_idx, fd.timestamp_s, out)
