"""Deterministic violation rules.

Per (person, item) the engine sees one of three frame states:

* MISSING  - the evidence part is visible (or no evidence is required) and the item is not
* PRESENT  - the item is associated with the person
* UNKNOWN  - the evidence part is not visible, so the frame says nothing

All thresholds are in seconds, so a rule means the same thing on a 24 fps phone clip and a
50 fps camera:

* A violation opens once the item has been *observed* missing for `open_after_s`: time is
  counted only between consecutive MISSING frames, so a gap of UNKNOWN frames (face turned
  away) neither adds to the run nor breaks it. A single PRESENT frame breaks it.
* It closes once the item has been observed present for `close_after_s` (counted the same
  way), when the person has been out of view for `lost_track_s`, or at the end of the video.

When an event ends depends on `end_policy`:

* "resolved" (default): non-compliance lasts until it is seen to be fixed. A violation closed
  by gear reappearing ends at the first frame the gear was seen again; one closed because the
  person left or the video ended ends at the last time the person was seen. A person whose
  hands drop out of view is still bare-handed.
* "last_missing": the event ends at the last frame the item was actually seen missing
  (the v1 behaviour).

Events always start at the first MISSING frame of the run that opened them, not when the
alert fired.

This module is the only place that decides what a violation is. The LLM layer reads its
output and never feeds back into it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .association import ioa
from .config import GearRule, RulesConfig
from .types import PersonObservation, ViolationEvent

EPS = 1e-6


class FrameState(str, Enum):
    MISSING = "missing"
    PRESENT = "present"
    UNKNOWN = "unknown"


def frame_state(obs: PersonObservation, rule: GearRule) -> FrameState:
    if rule.every_part and rule.evidence is not None:
        items = obs.boxes.get(rule.item, [])
        bare = [b for b in obs.boxes.get(rule.evidence, [])
                if not any(ioa(b, it) >= rule.cover_ioa for it in items)]
        if bare:
            return FrameState.MISSING  # at least one visible part (hand) without the item
    if rule.item in obs.present:
        return FrameState.PRESENT
    if rule.evidence is None or rule.evidence in obs.present:
        return FrameState.MISSING
    return FrameState.UNKNOWN


@dataclass
class _ItemState:
    missing_since_f: int | None = None   # first frame of the current MISSING run
    missing_since_s: float = 0.0
    missing_frames: int = 0
    missing_observed_s: float = 0.0      # time between consecutive MISSING frames in the run
    present_since_f: int | None = None   # first frame of the current PRESENT run
    present_since_s: float = 0.0
    present_observed_s: float = 0.0
    prev_state: FrameState = FrameState.UNKNOWN
    prev_t: float = 0.0
    last_missing_f: int = -1
    last_missing_s: float = 0.0
    open_event: ViolationEvent | None = None

    def reset_runs(self) -> None:
        self.missing_since_f = None
        self.missing_frames = 0
        self.missing_observed_s = 0.0
        self.present_since_f = None
        self.present_observed_s = 0.0
        self.prev_state = FrameState.UNKNOWN

    def observe(self, state: FrameState, t: float) -> float:
        """Time since the previous frame if it had the same state, else 0."""
        dt = t - self.prev_t if self.prev_state is state else 0.0
        self.prev_state, self.prev_t = state, t
        return dt


@dataclass
class RulesEngine:
    gear: list[GearRule]
    cfg: RulesConfig
    events: list[ViolationEvent] = field(default_factory=list)
    _state: dict[tuple[int, str], _ItemState] = field(default_factory=dict)
    _last_seen: dict[int, tuple[int, float]] = field(default_factory=dict)  # track -> (frame, s)
    _counter: int = 0

    def update(self, frame_idx: int, timestamp_s: float, people: list[PersonObservation]) -> list[ViolationEvent]:
        """Feed one frame. Returns events that opened on this frame (for snapshots)."""
        opened: list[ViolationEvent] = []
        for obs in people:
            prev = self._last_seen.get(obs.track_id)
            if prev is not None and timestamp_s - prev[1] >= self.cfg.lost_track_s - EPS:
                # Gone long enough that old runs no longer describe this person.
                for rule in self.gear:
                    st = self._state.get((obs.track_id, rule.item))
                    if st is not None and st.open_event is None:
                        st.reset_runs()
            self._last_seen[obs.track_id] = (frame_idx, timestamp_s)
            for rule in self.gear:
                ev = self._step(obs.track_id, rule.item, frame_state(obs, rule), frame_idx, timestamp_s)
                if ev is not None:
                    opened.append(ev)
        self._close_lost_tracks(timestamp_s)
        return opened

    def finish(self) -> list[ViolationEvent]:
        """Close everything still open at the end of the video and return all events."""
        for (tid, _item), st in self._state.items():
            if st.open_event is not None:
                self._close(st, "end_of_video", tid)
        return sorted(self.events, key=lambda e: (e.start_frame, e.event_id))

    def open_events(self) -> list[ViolationEvent]:
        return [st.open_event for st in self._state.values() if st.open_event is not None]

    # -- internals -------------------------------------------------------

    def _step(self, tid: int, item: str, state: FrameState, f: int, t: float) -> ViolationEvent | None:
        st = self._state.setdefault((tid, item), _ItemState())
        dt = st.observe(state, t)
        if state is FrameState.UNKNOWN:
            return None

        if state is FrameState.PRESENT:
            st.missing_since_f = None
            st.missing_frames = 0
            st.missing_observed_s = 0.0
            if st.present_since_f is None:
                st.present_since_f, st.present_since_s = f, t
                st.present_observed_s = 0.0
            st.present_observed_s += dt
            if st.open_event is not None and st.present_observed_s >= self.cfg.close_after_s - EPS:
                self._close(st, "gear_seen", tid)
            return None

        # MISSING
        st.present_since_f = None
        st.present_observed_s = 0.0
        if st.missing_since_f is None:
            st.missing_since_f, st.missing_since_s = f, t
            st.missing_frames = 0
            st.missing_observed_s = 0.0
        st.missing_frames += 1
        st.missing_observed_s += dt
        st.last_missing_f, st.last_missing_s = f, t
        if st.open_event is not None:
            st.open_event.missing_frames += 1
            return None
        if st.missing_observed_s >= self.cfg.open_after_s - EPS:
            self._counter += 1
            ev = ViolationEvent(
                event_id=f"EVT-{self._counter:04d}",
                track_id=tid,
                item=item,
                start_frame=st.missing_since_f,
                end_frame=f,
                start_s=st.missing_since_s,
                end_s=t,
                missing_frames=st.missing_frames,
                snapshot_frame=f,
            )
            st.open_event = ev
            return ev
        return None

    def _close(self, st: _ItemState, reason: str, tid: int) -> None:
        ev = st.open_event
        assert ev is not None
        if self.cfg.end_policy == "last_missing":
            ev.end_frame, ev.end_s = st.last_missing_f, st.last_missing_s
        elif reason == "gear_seen":
            ev.end_frame, ev.end_s = st.present_since_f, st.present_since_s
        else:  # person left or video ended: unresolved until last seen
            ev.end_frame, ev.end_s = self._last_seen[tid]
        ev.end_frame = max(ev.end_frame, ev.start_frame)
        ev.end_s = max(ev.end_s, ev.start_s)
        ev.closed_by = reason
        self.events.append(ev)
        st.open_event = None
        st.reset_runs()

    def _close_lost_tracks(self, now_s: float) -> None:
        for (tid, _item), st in self._state.items():
            if st.open_event is None:
                continue
            seen = self._last_seen.get(tid)
            if seen is not None and now_s - seen[1] >= self.cfg.lost_track_s - EPS:
                self._close(st, "track_lost", tid)
