import pytest

from helpers import FULL, frame
from vigil.config import GearRule, RulesConfig, load_config
from vigil.pipeline import run_on_detections
from vigil.rules import FrameState, RulesEngine, frame_state
from vigil.types import PersonObservation

N = 5


@pytest.fixture
def cfg():
    c = load_config()
    c.rules = RulesConfig(open_after_frames=N, close_after_frames=3, lost_track_frames=10)
    return c


def run(cfg, people_per_frame):
    return run_on_detections([frame(i, people=p) for i, p in enumerate(people_per_frame)], cfg)


def test_frame_state():
    mask = GearRule("mask", "face")
    coverall = GearRule("coverall", None)
    obs = lambda parts: PersonObservation(1, (0, 0, 1, 1), 1.0, set(parts))  # noqa: E731
    assert frame_state(obs({"face", "mask"}), mask) is FrameState.PRESENT
    assert frame_state(obs({"face"}), mask) is FrameState.MISSING
    assert frame_state(obs(set()), mask) is FrameState.UNKNOWN
    assert frame_state(obs(set()), coverall) is FrameState.MISSING


def test_fully_gowned_gives_no_events(cfg):
    assert run(cfg, [[(1, FULL)]] * 50) == []


def test_short_gap_below_n_does_not_alert(cfg):
    no_mask = FULL - {"mask"}
    frames = [[(1, FULL)]] * 10 + [[(1, no_mask)]] * (N - 1) + [[(1, FULL)]] * 10
    assert run(cfg, frames) == []


def test_violation_opens_at_n_and_spans_from_first_missing_frame(cfg):
    no_mask = FULL - {"mask"}
    frames = [[(1, FULL)]] * 10 + [[(1, no_mask)]] * 20 + [[(1, FULL)]] * 10
    (ev,) = run(cfg, frames)
    assert ev.item == "mask" and ev.track_id == 1
    assert ev.start_frame == 10          # first missing frame, not the alert frame
    assert ev.snapshot_frame == 10 + N - 1
    assert ev.end_frame == 29            # last missing frame
    assert ev.missing_frames == 20
    assert ev.closed_by == "gear_seen"
    assert ev.start_s == pytest.approx(1.0) and ev.end_s == pytest.approx(2.9)


def test_unknown_frames_neither_count_nor_reset(cfg):
    # face hidden (no face, no mask) between missing frames: streak should survive and not grow
    no_mask = FULL - {"mask"}
    hidden = FULL - {"mask", "face"}
    frames = [[(1, no_mask)]] * (N - 2) + [[(1, hidden)]] * 20 + [[(1, no_mask)]] * 2
    (ev,) = run(cfg, frames)
    assert ev.start_frame == 0
    assert ev.snapshot_frame == (N - 2) + 20 + 1


def test_face_never_visible_never_alerts_mask(cfg):
    hidden = FULL - {"mask", "face"}
    assert run(cfg, [[(1, hidden)]] * 100) == []


def test_brief_gear_flicker_does_not_close(cfg):
    # close_after_frames=3: two frames of mask in the middle should not split the event
    no_mask = FULL - {"mask"}
    frames = [[(1, no_mask)]] * 10 + [[(1, FULL)]] * 2 + [[(1, no_mask)]] * 10
    (ev,) = run(cfg, frames)
    assert ev.start_frame == 0 and ev.end_frame == 21
    assert ev.closed_by == "end_of_video"


def test_multiple_items_and_people_are_independent(cfg):
    a = FULL - {"mask"}
    b = FULL - {"gloves", "coverall"}
    evs = run(cfg, [[(1, a), (2, b)]] * 20)
    got = sorted((e.track_id, e.item) for e in evs)
    assert got == [(1, "mask"), (2, "coverall"), (2, "gloves")]
    assert len({e.event_id for e in evs}) == 3


def test_lost_track_closes_event(cfg):
    no_mask = FULL - {"mask"}
    frames = [[(1, no_mask)]] * 10 + [[]] * 15
    (ev,) = run(cfg, frames)
    assert ev.closed_by == "track_lost"
    assert ev.end_frame == 9


def test_returning_track_after_long_gap_starts_fresh_streak(cfg):
    no_mask = FULL - {"mask"}
    frames = [[(1, no_mask)]] * (N - 1) + [[]] * 15 + [[(1, no_mask)]] * (N - 1)
    assert run(cfg, frames) == []


def test_reopens_after_close(cfg):
    no_mask = FULL - {"mask"}
    frames = [[(1, no_mask)]] * 8 + [[(1, FULL)]] * 5 + [[(1, no_mask)]] * 8
    evs = run(cfg, frames)
    assert [e.event_id for e in evs] == ["EVT-0001", "EVT-0002"]
    assert evs[1].start_frame == 13


def test_update_returns_opened_events_once():
    eng = RulesEngine([GearRule("coverall", None)], RulesConfig(2, 2, 10))
    obs = [PersonObservation(7, (0, 0, 1, 1), 1.0, set())]
    assert eng.update(0, 0.0, obs) == []
    assert len(eng.update(1, 0.1, obs)) == 1
    assert eng.update(2, 0.2, obs) == []
