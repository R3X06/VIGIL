from helpers import FULL, PERSON
from vigil.config import StitchConfig, load_config
from vigil.pipeline import frame_to_json, load_detections, run_on_detections
from vigil.stitch import TrackStitcher
from vigil.types import Detection, FrameDetections

NO_MASK = FULL - {"mask"}


def person_frame(i, tracks, fps=10.0):
    """tracks: list of (raw_track_id, x offset). Person without a mask."""
    dets = []
    for tid, dx in tracks:
        sh = lambda b: (b[0] + dx, b[1], b[2] + dx, b[3])  # noqa: E731
        dets.append(Detection("person", sh(PERSON), 0.9, tid))
        dets.append(Detection("face", sh((170.0, 110.0, 230.0, 170.0)), 0.8))
    return FrameDetections(i, i / fps, dets)


def ids(frames, **kw):
    st = TrackStitcher("person", **kw)
    return [[d.track_id for d in st(f).detections if d.cls == "person"] for f in frames], st.merges


def test_id_switch_in_place_is_merged():
    frames = [person_frame(i, [(1, 0)]) for i in range(10)] + [person_frame(i, [(7, 5)]) for i in range(10, 20)]
    got, merges = ids(frames)
    assert {t for f in got for t in f} == {1} and merges == 1


def test_new_person_far_away_is_not_merged():
    frames = [person_frame(i, [(1, 0)]) for i in range(10)] + [person_frame(i, [(2, 800)]) for i in range(10, 20)]
    got, merges = ids(frames)
    assert got[-1] == [2] and merges == 0


def test_new_id_is_not_given_to_someone_still_visible():
    # person 1 stays; a second track appears right next to them: two people, not one
    frames = [person_frame(i, [(1, 0)]) for i in range(5)] + [person_frame(i, [(1, 0), (2, 20)]) for i in range(5, 10)]
    got, merges = ids(frames)
    assert got[-1] == [1, 2] and merges == 0


def test_gap_longer_than_max_gap_is_not_merged():
    frames = [person_frame(i, [(1, 0)]) for i in range(5)] + [person_frame(i, [(9, 0)]) for i in range(40, 45)]
    got, merges = ids(frames, max_gap_s=2.0)
    assert got[-1] == [2] and merges == 0


def test_stitching_turns_two_alerts_into_one():
    cfg = load_config()
    frames = [person_frame(i, [(1, 0)]) for i in range(20)] + [person_frame(i, [(7, 5)]) for i in range(20, 40)]
    masks = lambda evs: [e for e in evs if e.item == "mask"]  # noqa: E731
    cfg.stitch = StitchConfig(enabled=False)
    assert len(masks(run_on_detections(frames, cfg))) == 2
    cfg.stitch = StitchConfig(enabled=True)
    stats = {}
    (ev,) = masks(run_on_detections(frames, cfg, stats=stats))
    assert ev.start_frame == 0 and ev.end_frame == 39 and stats["id_merges"] == 1


def test_detection_cache_round_trip(tmp_path):
    frames = [person_frame(i, [(1, 0), (3, 800)]) for i in range(3)]
    p = tmp_path / "detections.jsonl"
    p.write_text("".join(frame_to_json(f) + "\n" for f in frames), encoding="utf-8")
    back = load_detections(p)
    assert [f.frame_idx for f in back] == [0, 1, 2]
    assert back[1].detections == frames[1].detections
