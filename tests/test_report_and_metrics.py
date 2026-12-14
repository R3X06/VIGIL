import json

from vigil.metrics_md import render
from vigil.report import build_messages, check_citations, summarize_events, write_report

DOC = {
    "video": "clip.mp4",
    "video_info": {"duration_s": 30.0},
    "rules": {"open_after_frames": 8},
    "required_gear": {"mask": "face"},
    "events": [
        {"event_id": "EVT-0001", "track_id": 1, "item": "mask", "start_s": 1.0, "end_s": 5.0, "duration_s": 4.0, "closed_by": "gear_seen"},
        {"event_id": "EVT-0002", "track_id": 1, "item": "mask", "start_s": 9.0, "end_s": 10.0, "duration_s": 1.0, "closed_by": "end_of_video"},
        {"event_id": "EVT-0003", "track_id": 2, "item": "gloves", "start_s": 0.0, "end_s": 20.0, "duration_s": 20.0, "closed_by": "track_lost"},
    ],
}


def test_summary_numbers_are_computed_not_generated():
    s = summarize_events(DOC)
    assert s["total_events"] == 3
    assert s["events_by_item"] == {"mask": 2, "gloves": 1}
    assert s["violation_seconds_by_item"] == {"mask": 5.0, "gloves": 20.0}
    assert s["repeat_tracks"] == {"1": 2}
    assert s["longest_event_ids"][0] == "EVT-0003"


def test_messages_contain_events():
    content = build_messages(DOC)[0]["content"]
    assert "EVT-0003" in content and "<summary>" in content


def test_citation_check_flags_invented_ids():
    md = "Worst was EVT-0003, then EVT-0001. Also EVT-0099."
    assert check_citations(md, DOC) == ["EVT-0099"]


def test_empty_shift_makes_no_api_call():
    md, res, unknown = write_report({"events": []}, {})
    assert "No violations" in md and res.input_tokens == 0 and unknown == []


def test_metrics_md_without_artifacts_says_not_run(tmp_path):
    md = render(tmp_path)
    assert md.count("Not run yet") == 5


def test_metrics_md_reads_numbers_from_artifacts(tmp_path):
    (tmp_path / "detector_metrics.json").write_text(json.dumps({
        "weights": "best.pt", "weights_sha256_16": "abc", "split": "test", "generated_at": "now",
        "map50": 0.8123, "map50_95": 0.5, "precision": 0.7, "recall": 0.6,
        "per_class": {"mask": {"ap50": 0.9, "ap50_95": 0.6, "precision": 0.8, "recall": 0.7}},
    }))
    md = render(tmp_path)
    assert "mAP@50 0.812" in md and "| mask | 0.900 |" in md
    assert md.count("Not run yet") == 4
