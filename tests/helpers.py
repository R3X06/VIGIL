from vigil.types import Detection, FrameDetections

PERSON = (100.0, 100.0, 300.0, 600.0)
FACE = (170.0, 110.0, 230.0, 170.0)
MASK = (175.0, 140.0, 225.0, 170.0)
HANDS = (110.0, 350.0, 150.0, 400.0)
GLOVES = (110.0, 350.0, 150.0, 400.0)
COVERALL = (100.0, 180.0, 300.0, 600.0)


def frame(i, fps=10.0, people=None):
    """people: list of (track_id, set of parts present). Each person is offset horizontally."""
    dets = []
    for k, (tid, parts) in enumerate(people or []):
        dx = k * 400.0

        def sh(b):
            return (b[0] + dx, b[1], b[2] + dx, b[3])

        dets.append(Detection("person", sh(PERSON), 0.9, tid))
        boxes = {"face": FACE, "mask": MASK, "hands": HANDS, "gloves": GLOVES, "coverall": COVERALL}
        for p in parts:
            dets.append(Detection(p, sh(boxes[p]), 0.8))
    return FrameDetections(i, i / fps, dets)


FULL = {"face", "mask", "hands", "gloves", "coverall"}
