from dataclasses import replace

import pytest

from helpers import FULL, frame
from vigil.config import GearRule, RulesConfig, StitchConfig, load_config
from vigil.pipeline import run_on_detections
from vigil.rules import FrameState, RulesEngine, frame_state
from vigil.types import PersonObservation

# helpers.frame() runs at 10 fps. A run of N frames spans (N-1)/10 s, so open_after_s=0.4
# means "N=5 missing frames", close_after_s=0.2 means 3 present frames.
N = 5
RULES = RulesConfig(open_after_s=0.4, close_after_s=0.2, lost_track_s=1.0, end_policy="resolved")


@pytest.fixture
def cfg():
    c = load_config()
    c.rules = RULES
    c.stitch = StitchConfig(enabled=False)  # rules tests see raw track IDs; stitching is tested separately
    return c


def run(cfg, people_per_frame, fps=10.0):
    return run_on_detections([frame(i, fps=fps, people=p) for i, p in enumerate(people_per_frame)], cfg)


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
    assert ev.end_frame == 30            # resolved: ends when the mask is seen again
    assert ev.missing_frames == 20
    assert ev.closed_by == "gear_seen"
    assert ev.start_s == pytest.approx(1.0) and ev.end_s == pytest.approx(3.0)


def test_last_missing_policy_ends_at_last_missing_frame(cfg):
    cfg.rules = replace(RULES, end_policy="last_missing")
    no_mask = FULL - {"mask"}
    (ev,) = run(cfg, [[(1, FULL)]] * 10 + [[(1, no_mask)]] * 20 + [[(1, FULL)]] * 10)
    assert ev.end_frame == 29 and ev.end_s == pytest.approx(2.9)


def test_resolved_policy_keeps_violation_while_hands_out_of_view(cfg):
    # bare hands seen for 1 s, then hands leave the frame for 2 s: still non-compliant
    bare = FULL - {"gloves"}
    hidden = FULL - {"gloves", "hands"}
    frames = [[(1, bare)]] * 10 + [[(1, hidden)]] * 20
    (ev,) = run(cfg, frames)
    assert ev.item == "gloves" and ev.closed_by == "end_of_video"
    assert ev.end_frame == 29 and ev.end_s == pytest.approx(2.9)
    cfg.rules = replace(RULES, end_policy="last_missing")
    (ev,) = run(cfg, frames)
    assert ev.end_frame == 9


def test_thresholds_mean_the_same_at_any_frame_rate(cfg):
    # 0.3 s of missing mask never alerts and 1.0 s always does, at 10 fps and at 50 fps
    no_mask = FULL - {"mask"}
    for fps in (10.0, 50.0):
        k = int(fps)
        short = [[(1, FULL)]] * k + [[(1, no_mask)]] * int(0.3 * fps) + [[(1, FULL)]] * k
        assert run(cfg, short, fps) == []
        long = [[(1, FULL)]] * k + [[(1, no_mask)]] * k + [[(1, FULL)]] * k
        (ev,) = run(cfg, long, fps)
        assert ev.start_s == pytest.approx(1.0) and ev.end_s == pytest.approx(2.0)


def test_unknown_frames_neither_count_nor_reset(cfg):
    # face hidden (no face, no mask) between missing frames: streak should survive and not grow
    no_mask = FULL - {"mask"}
    hidden = FULL - {"mask", "face"}
    frames = [[(1, no_mask)]] * (N - 2) + [[(1, hidden)]] * 20 + [[(1, no_mask)]] * 4
    (ev,) = run(cfg, frames)
    assert ev.start_frame == 0
    # frames 0-2 give 0.2 s observed; the hidden 2 s add nothing and don't reset it; after the
    # gap, frame 23 adds 0 (previous frame was hidden), 24 and 25 add 0.1 s each -> 0.4 s at 25
    assert ev.snapshot_frame == (N - 2) + 20 + 2


def test_face_never_visible_never_alerts_mask(cfg):
    hidden = FULL - {"mask", "face"}
    assert run(cfg, [[(1, hidden)]] * 100) == []


def test_brief_gear_flicker_does_not_close(cfg):
    # close_after_s=0.2 (3 frames): two frames of mask in the middle should not split the event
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
    eng = RulesEngine([GearRule("coverall", None)], RulesConfig(open_after_s=0.1, close_after_s=0.1, lost_track_s=1.0))
    obs = [PersonObservation(7, (0, 0, 1, 1), 1.0, set())]
    assert eng.update(0, 0.0, obs) == []
    assert len(eng.update(1, 0.1, obs)) == 1
    assert eng.update(2, 0.2, obs) == []


def test_bad_end_policy_is_rejected():
    with pytest.raises(ValueError):
        RulesConfig(end_policy="whenever")


def _obs(boxes):
    return PersonObservation(1, (0, 0, 500, 500), 1.0, set(boxes), {k: list(v) for k, v in boxes.items()})


LEFT, RIGHT = (10.0, 300.0, 60.0, 350.0), (200.0, 300.0, 250.0, 350.0)


def test_every_part_one_bare_hand_is_missing():
    rule = GearRule("gloves", "hands", every_part=True)
    # right hand gloved (hands box under a gloves box), left hand bare
    obs = _obs({"hands": [LEFT, RIGHT], "gloves": [RIGHT]})
    assert frame_state(obs, rule) is FrameState.MISSING
    # without every_part the same frame counts as gloved (the v1/v2 behaviour)
    assert frame_state(obs, GearRule("gloves", "hands")) is FrameState.PRESENT


def test_every_part_all_hands_covered_is_present():
    rule = GearRule("gloves", "hands", every_part=True)
    assert frame_state(_obs({"hands": [LEFT, RIGHT], "gloves": [LEFT, RIGHT]}), rule) is FrameState.PRESENT
    # gloves seen, hands not separately detected: still present
    assert frame_state(_obs({"gloves": [LEFT]}), rule) is FrameState.PRESENT
    # nothing visible: unknown
    assert frame_state(_obs({}), rule) is FrameState.UNKNOWN


def test_every_part_tolerates_offset_glove_box():
    rule = GearRule("gloves", "hands", every_part=True, cover_ioa=0.3)
    shifted = (25.0, 300.0, 75.0, 350.0)  # glove box covers 70% of the hand box
    assert frame_state(_obs({"hands": [LEFT], "gloves": [shifted]}), rule) is FrameState.PRESENT


def test_association_keeps_boxes():
    from vigil.association import associate
    from vigil.types import Detection
    dets = [Detection("person", (0, 0, 500, 500), 0.9, 3), Detection("hands", LEFT, 0.8), Detection("hands", RIGHT, 0.8)]
    (p,) = associate(dets, "person")
    assert p.boxes["hands"] == [LEFT, RIGHT] and p.present == {"hands"}
