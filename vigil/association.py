"""Attach gear and body-part boxes to tracked people.

Each non-person box goes to the person whose box covers the largest share of it
(intersection over the gear box's own area). A glove box fully inside a person
box has IoA 1.0 even though its IoU with the person is tiny, which is why IoA
and not IoU is the right measure here.
"""
from __future__ import annotations

from .types import Box, Detection, PersonObservation


def box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def ioa(inner: Box, outer: Box) -> float:
    """Share of `inner`'s area that lies inside `outer`."""
    area = box_area(inner)
    return intersection(inner, outer) / area if area > 0 else 0.0


def associate(
    detections: list[Detection],
    person_class: str,
    min_ioa: float = 0.5,
) -> list[PersonObservation]:
    """Group a frame's detections into per-person observations.

    Persons without a track id (the tracker hasn't confirmed them yet) are
    skipped: the rules engine only reasons about people it can follow.
    """
    people = [
        PersonObservation(track_id=d.track_id, box=d.box, conf=d.conf)
        for d in detections
        if d.cls == person_class and d.track_id is not None
    ]
    if not people:
        return []
    for det in detections:
        if det.cls == person_class:
            continue
        best, best_score = None, 0.0
        for p in people:
            s = ioa(det.box, p.box)
            if s > best_score:
                best, best_score = p, s
        if best is not None and best_score >= min_ioa:
            best.present.add(det.cls)
            best.boxes.setdefault(det.cls, []).append(det.box)
    return people
