"""Shift compliance report: the LLM narrates, it never decides.

All numbers in the report come from `summarize_events`, computed in Python from
the rules engine's output. The model gets those numbers plus the event log and
writes prose around them. Afterwards `check_citations` verifies every event ID
the report mentions exists, so a hallucinated incident is caught, not shipped.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from .llm import LLMResult, call_claude

SYSTEM = """You write shift compliance reports for a PPE monitoring system on a factory floor.

You are given (1) a summary computed by the system and (2) the full list of violation
events produced by a deterministic rules engine. The rules engine is the sole authority
on what counts as a violation.

Rules for the report:
- Use only the numbers in the summary and events. Do not compute new statistics, estimate
  totals, or infer violations that are not in the event list.
- Refer to individual incidents by their event ID (e.g. EVT-0003) and track number.
- Track numbers are anonymous IDs from a video tracker, not identities. Never guess who a person is.
- If there are no events, say the shift had no recorded violations and stop.
- How to read the data: `required_gear` maps each item to the body part that must be visible
  before a missing item counts (face for mask, hands for gloves). `null` means the whole person
  is the evidence, which is intended for coverall. `closed_by` is how an event ended:
  `gear_seen` (the item was seen again), `track_lost` (the person left view) or `end_of_video`
  (still open when the footage ended). These are settings, not problems to report.
- If a pattern is suggested by the data (the same track repeating, one item dominating,
  a time cluster), describe it and say it is an observation from this footage only.

Format, in Markdown:
## Summary  (3-5 sentences)
## Most significant incidents  (up to 5, longest or most repeated first, one bullet each)
## Patterns
## Suggested follow-ups  (practical, 2-4 bullets)
"""


def summarize_events(events_doc: dict) -> dict:
    events = events_doc.get("events", [])
    by_item = Counter(e["item"] for e in events)
    by_track = Counter(e["track_id"] for e in events)
    dur_by_item: dict[str, float] = defaultdict(float)
    for e in events:
        dur_by_item[e["item"]] += e["duration_s"]
    longest = sorted(events, key=lambda e: e["duration_s"], reverse=True)[:5]
    return {
        "video": events_doc.get("video"),
        "video_duration_s": round(events_doc.get("video_info", {}).get("duration_s", 0.0), 1),
        "total_events": len(events),
        "events_by_item": dict(by_item),
        "violation_seconds_by_item": {k: round(v, 1) for k, v in dur_by_item.items()},
        "tracks_with_violations": len(by_track),
        "repeat_tracks": {str(t): n for t, n in by_track.items() if n > 1},
        "longest_event_ids": [e["event_id"] for e in longest],
        "rule_settings": events_doc.get("rules"),
        "required_gear": events_doc.get("required_gear"),
    }


def build_messages(events_doc: dict) -> list:
    summary = summarize_events(events_doc)
    slim = [
        {k: e[k] for k in ("event_id", "track_id", "item", "start_s", "end_s", "duration_s", "closed_by")}
        for e in events_doc.get("events", [])
    ]
    content = (
        "<summary>\n" + json.dumps(summary, indent=2) + "\n</summary>\n\n"
        "<events>\n" + json.dumps(slim, indent=2) + "\n</events>\n\n"
        "Write the shift compliance report."
    )
    return [{"role": "user", "content": content}]


def check_citations(report_md: str, events_doc: dict) -> list[str]:
    """Return event IDs mentioned in the report that the rules engine never produced."""
    known = {e["event_id"] for e in events_doc.get("events", [])}
    cited = set(re.findall(r"EVT-\d{4}", report_md))
    return sorted(cited - known)


def write_report(events_doc: dict, llm_cfg: dict) -> tuple[str, LLMResult, list[str]]:
    if not events_doc.get("events"):
        # No reason to spend a call on an empty shift.
        md = "## Summary\nNo violations were recorded by the rules engine for this footage.\n"
        return md, LLMResult(md, 0, 0, 0.0, "none", None, 0.0), []
    res = call_claude(llm_cfg, build_messages(events_doc), system=SYSTEM, max_tokens=8000)
    unknown = check_citations(res.text, events_doc)
    return res.text, res, unknown
