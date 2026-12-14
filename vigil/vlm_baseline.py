"""Zero-shot baseline: ask a vision-language model about sampled frames.

For each `window_s` window of the clip, sample `frames_per_window` frames, send
them to Claude and ask, in a fixed JSON schema, whether anyone visible is
missing each required item. The output has the same shape as
`evaluation.to_windows`, so it is scored on exactly the same windows as the
fine-tuned YOLO pipeline.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import cv2

from .llm import call_claude

PROMPT = """These {n} frame(s) come from a {w:.1f}-second window of factory-floor video.
Required protective equipment: {items}.

For each item, answer: is at least one clearly visible person NOT wearing it?
- Only judge people you can see well enough to tell. If a body part is not visible
  (for example, hands out of frame), do not count that person for that item.
- If nobody is visible, every answer is false.
Return only the JSON object."""


def _schema(items: list[str]) -> dict:
    props = {"people_visible": {"type": "integer"}}
    for it in items:
        props[f"{it}_violation"] = {"type": "boolean"}
    props["notes"] = {"type": "string"}
    return {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }


def _encode(frame, max_side: int) -> str:
    h, w = frame.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


def run_vlm_baseline(video: str | Path, items: list[str], llm_cfg: dict, vlm_cfg: dict, window_s: float) -> dict:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    n_windows = max(1, math.ceil(duration / window_s))
    k = int(vlm_cfg.get("frames_per_window", 1))
    max_side = int(vlm_cfg.get("max_image_side", 768))
    schema = _schema(items)

    windows, calls = [], []
    try:
        for wi in range(n_windows):
            t0, t1 = wi * window_s, min(duration, (wi + 1) * window_s)
            # Evenly spaced sample times inside the window (centre-aligned).
            times = [t0 + (j + 0.5) * (t1 - t0) / k for j in range(k)]
            content = []
            for t in times:
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(n_frames - 1, int(t * fps)))
                ok, frame = cap.read()
                if ok:
                    content.append({"type": "image", "source": {
                        "type": "base64", "media_type": "image/jpeg", "data": _encode(frame, max_side)}})
            if not content:
                windows.append({it: False for it in items})
                continue
            content.append({"type": "text", "text": PROMPT.format(n=len(content), w=t1 - t0, items=", ".join(items))})
            res = call_claude(llm_cfg, [{"role": "user", "content": content}], max_tokens=2000, output_format=schema)
            data = json.loads(res.text)
            windows.append({it: bool(data.get(f"{it}_violation", False)) for it in items})
            calls.append({"window": wi, "latency_s": round(res.latency_s, 3), "input_tokens": res.input_tokens,
                          "output_tokens": res.output_tokens, "cost_usd": res.cost_usd, "raw": data})
    finally:
        cap.release()

    total_latency = sum(c["latency_s"] for c in calls)
    costs = [c["cost_usd"] for c in calls if c["cost_usd"] is not None]
    return {
        "video": Path(video).name,
        "duration_s": duration,
        "window_s": window_s,
        "model": llm_cfg.get("model"),
        "windows": windows,
        "calls": calls,
        "total_latency_s": round(total_latency, 3),
        "seconds_of_video_per_second": round(duration / total_latency, 3) if total_latency else None,
        "total_cost_usd": round(sum(costs), 4) if costs else None,
    }
