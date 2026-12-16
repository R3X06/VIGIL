"""Demo: upload a video, see the annotated output, the event log and the report.

  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vigil.annotate import to_browser_mp4  # noqa: E402
from vigil.config import load_config  # noqa: E402
from vigil.pipeline import run_video  # noqa: E402

st.set_page_config(page_title="Vigil: PPE compliance", layout="wide")
st.title("Vigil: PPE compliance monitor")
st.caption("YOLOv8 detects, ByteTrack follows each person, a deterministic rules engine decides "
           "what is a violation, and Claude writes the report from that log.")

cfg = load_config()
with st.sidebar:
    st.header("Rules")
    open_s = st.slider("Open a violation after gear is missing for (s)", 0.1, 5.0, float(cfg.rules.open_after_s), 0.1)
    close_s = st.slider("Close after gear is seen for (s)", 0.1, 5.0, float(cfg.rules.close_after_s), 0.1)
    stitch_on = st.checkbox("Stitch tracker ID switches", value=cfg.stitch.enabled)
    weights = st.text_input("Weights", cfg.detector["weights"])
    write_llm_report = st.checkbox("Write report with Claude", value=True)

upload = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv", "webm"])
if upload and st.button("Run", type="primary"):
    from dataclasses import replace
    cfg.rules = replace(cfg.rules, open_after_s=open_s, close_after_s=close_s)
    cfg.stitch = replace(cfg.stitch, enabled=stitch_on)
    work = Path(tempfile.mkdtemp(prefix="vigil_"))
    src = work / upload.name
    src.write_bytes(upload.getbuffer())
    with st.spinner("Detecting, tracking, applying rules..."):
        res = run_video(src, work / "out", cfg, weights=weights)
    st.session_state["res"] = res
    st.session_state["out"] = work / "out"

    # OpenCV writes mp4v, which browsers don't play; re-encode to H.264.
    ann = work / "out" / "annotated.mp4"
    h264 = work / "out" / "annotated_h264.mp4"
    st.session_state["video"] = h264 if to_browser_mp4(ann, h264) else None

    if write_llm_report:
        from vigil.report import write_report
        with st.spinner("Writing report..."):
            md, llm, unknown = write_report(res, cfg.llm)
        st.session_state["report"] = (md, llm, unknown)
    else:
        st.session_state.pop("report", None)

if "res" in st.session_state:
    res, out = st.session_state["res"], st.session_state["out"]
    events = res["events"]
    c1, c2 = st.columns([3, 1])
    with c1:
        if st.session_state.get("video"):
            st.video(str(st.session_state["video"]))
        else:
            st.warning("Couldn't convert the annotated video to H.264 for the browser "
                       "(install ffmpeg or `pip install imageio-ffmpeg`).")
            st.download_button("annotated.mp4", (out / "annotated.mp4").read_bytes(), "annotated.mp4")
    with c2:
        st.metric("Violation events", len(events))
        st.metric("People with violations", len({e["track_id"] for e in events}))
        st.metric("Pipeline FPS", res["pipeline_fps"])
        st.caption(f"{res['frames_processed']} frames, {res['video_info']['duration_s']:.1f} s of video")
        st.download_button("events.json", json.dumps(res, indent=2), "events.json")

    if events:
        t1, t2 = st.columns([3, 2])
        with t1:
            st.subheader("Events")
            st.dataframe(
                [{"event": e["event_id"], "track": e["track_id"], "missing": e["item"],
                  "start s": round(e["start_s"], 2), "end s": round(e["end_s"], 2),
                  "duration s": e["duration_s"], "closed by": e["closed_by"]} for e in events],
                hide_index=True, width="stretch",
            )
        with t2:
            st.subheader("Snapshot")
            pick = st.selectbox("Event", [e["event_id"] for e in events], label_visibility="collapsed")
            ev = next(e for e in events if e["event_id"] == pick)
            if ev.get("snapshot_path"):
                st.image(str(out / ev["snapshot_path"]),
                         caption=f"{ev['event_id']}: track {ev['track_id']} without {ev['item']} at {ev['start_s']:.1f}s")
    if "report" in st.session_state:
        md, llm, unknown = st.session_state["report"]
        st.subheader("Shift report")
        if unknown:
            st.error(f"The report cites event IDs that do not exist: {unknown}")
        st.markdown(md)
        st.caption(f"{llm.model} · {llm.input_tokens} in / {llm.output_tokens} out tokens · {llm.latency_s:.1f}s")
