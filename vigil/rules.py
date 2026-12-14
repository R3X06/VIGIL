"""Deterministic violation rules.

Per (track, item) the engine sees one of three frame states:

* MISSING  - the evidence part is visible (or no evidence is required) and the item is not
* PRESENT  - the item is associated with the person
* UNKNOWN  - the evidence part is not visible, so the frame says nothing

A violation opens after `open_after_frames` consecutive MISSING frames (UNKNOWN frames
are skipped, not counted and not resetting). It closes after `close_after_frames`
consecutive PRESENT frames, when the track has been gone for `lost_track_frames`, or at
the end of the video. The event spans from the first MISSING frame of the opening streak
to the last MISSING frame seen, so the reported time is when the person was actually
seen without gear, not when the alert fired.

This module is the only place that decides what a violation is. The LLM layer reads its
output and never feeds back into it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import GearRule, RulesConfig
from .types import PersonObservation, ViolationEvent


class FrameState(str, Enum):
    MISSING = "missing"
    PRESENT = "present"
    UNKNOWN = "unknown"


def frame_state(obs: PersonObservation, rule: GearRule) -> FrameState:
    if rule.item in obs.present:
        return FrameState.PRESENT
    if rule.evidence is None or rule.evidence in obs.present:
        return FrameState.MISSING
    return FrameState.UNKNOWN


@dataclass
class _Track:
    missing_streak: int = 0
    present_streak: int = 0
    streak_start_frame: int = -1
    streak_start_s: float = 0.0
    last_missing_frame: int = -1
    last_missing_s: float = 0.0
    open_event: ViolationEvent | None = None


@dataclass
class RulesEngine:
    gear: list[GearRule]
    cfg: RulesConfig
    events: list[ViolationEvent] = field(default_factory=list)
    _state: dict[tuple[int, str], _Track] = field(default_factory=dict)
    _last_seen: dict[int, int] = field(default_factory=dict)
    _counter: int = 0
    _last_frame: int = -1
    _last_s: float = 0.0

    def update(self, frame_idx: int, timestamp_s: float, people: list[PersonObservation]) -> list[ViolationEvent]:
        """Feed one frame. Returns events that opened on this frame (for snapshots)."""
        opened: list[ViolationEvent] = []
        self._last_frame, self._last_s = frame_idx, timestamp_s
        for obs in people:
            prev = self._last_seen.get(obs.track_id)
            if prev is not None and frame_idx - prev >= self.cfg.lost_track_frames:
                # The track was gone long enough that old streaks no longer describe it.
                for rule in self.gear:
                    st = self._state.get((obs.track_id, rule.item))
                    if st is not None and st.open_event is None:
                        st.missing_streak = st.present_streak = 0
            self._last_seen[obs.track_id] = frame_idx
            for rule in self.gear:
                ev = self._step(obs.track_id, rule.item, frame_state(obs, rule), frame_idx, timestamp_s)
                if ev is not None:
                    opened.append(ev)
        self._close_lost_tracks(frame_idx)
        return opened

    def finish(self) -> list[ViolationEvent]:
        """Close everything still open at the end of the video and return all events."""
        for st in self._state.values():
            if st.open_event is not None:
                self._close(st, "end_of_video")
        return sorted(self.events, key=lambda e: (e.start_frame, e.event_id))

    def open_events(self) -> list[ViolationEvent]:
        return [st.open_event for st in self._state.values() if st.open_event is not None]

    # -- internals -------------------------------------------------------

    def _step(self, tid: int, item: str, state: FrameState, f: int, t: float) -> ViolationEvent | None:
        st = self._state.setdefault((tid, item), _Track())
        if state is FrameState.UNKNOWN:
            return None
        if state is FrameState.PRESENT:
            st.present_streak += 1
            st.missing_streak = 0
            if st.open_event is not None and st.present_streak >= self.cfg.close_after_frames:
                self._close(st, "gear_seen")
            return None

        # MISSING
        st.present_streak = 0
        if st.missing_streak == 0:
            st.streak_start_frame, st.streak_start_s = f, t
        st.missing_streak += 1
        st.last_missing_frame, st.last_missing_s = f, t
        if st.open_event is not None:
            st.open_event.missing_frames += 1
            return None
        if st.missing_streak >= self.cfg.open_after_frames:
            self._counter += 1
            ev = ViolationEvent(
                event_id=f"EVT-{self._counter:04d}",
                track_id=tid,
                item=item,
                start_frame=st.streak_start_frame,
                end_frame=f,
                start_s=st.streak_start_s,
                end_s=t,
                missing_frames=st.missing_streak,
                snapshot_frame=f,
            )
            st.open_event = ev
            return ev
        return None

    def _close(self, st: _Track, reason: str) -> None:
        ev = st.open_event
        assert ev is not None
        ev.end_frame, ev.end_s = st.last_missing_frame, st.last_missing_s
        ev.closed_by = reason
        self.events.append(ev)
        st.open_event = None
        st.missing_streak = 0
        st.present_streak = 0

    def _close_lost_tracks(self, frame_idx: int) -> None:
        for (tid, _item), st in self._state.items():
            if st.open_event is None:
                continue
            if frame_idx - self._last_seen.get(tid, frame_idx) >= self.cfg.lost_track_frames:
                self._close(st, "track_lost")
