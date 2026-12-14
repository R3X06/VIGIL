"""Draw tracked people, their gear and active violations on a frame."""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from .types import FrameDetections, PersonObservation, ViolationEvent

GREEN = (60, 180, 75)
RED = (40, 40, 220)
GREY = (170, 170, 170)


def find_ffmpeg() -> str | None:
    """System ffmpeg if on PATH, else the binary bundled with imageio-ffmpeg."""
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_browser_mp4(src, dst) -> bool:
    """Re-encode OpenCV's mp4v output to H.264, which browsers can play. Returns success."""
    import subprocess

    exe = find_ffmpeg()
    if exe is None:
        return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], capture_output=True)
    return r.returncode == 0


def draw_frame(img: np.ndarray, fd: FrameDetections, people: list[PersonObservation],
               active: list[ViolationEvent], cfg: Config) -> np.ndarray:
    vis = img.copy()
    by_track: dict[int, list[str]] = {}
    for ev in active:
        by_track.setdefault(ev.track_id, []).append(ev.item)

    for d in fd.detections:
        if d.cls == cfg.person_class:
            continue
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), GREY, 1)
        cv2.putText(vis, d.cls, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1)

    for p in people:
        x1, y1, x2, y2 = map(int, p.box)
        missing = by_track.get(p.track_id, [])
        color = RED if missing else GREEN
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"#{p.track_id}" + (f" NO {'/'.join(sorted(missing)).upper()}" if missing else " OK")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(vis, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(vis, f"t={fd.timestamp_s:6.2f}s  f={fd.frame_idx}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return vis
