from vigil.association import associate, ioa
from vigil.types import Detection


def test_ioa_inside_is_one():
    assert ioa((10, 10, 20, 20), (0, 0, 100, 100)) == 1.0


def test_ioa_half_outside():
    assert ioa((90, 0, 110, 10), (0, 0, 100, 100)) == 0.5


def test_gear_goes_to_covering_person():
    dets = [
        Detection("person", (0, 0, 100, 300), 0.9, 1),
        Detection("person", (200, 0, 300, 300), 0.9, 2),
        Detection("mask", (230, 20, 270, 50), 0.8),
    ]
    people = {p.track_id: p for p in associate(dets, "person", 0.5)}
    assert people[2].present == {"mask"}
    assert people[1].present == set()


def test_overlapping_people_gear_goes_to_larger_share():
    dets = [
        Detection("person", (0, 0, 100, 300), 0.9, 1),
        Detection("person", (80, 0, 180, 300), 0.9, 2),
        Detection("gloves", (85, 100, 125, 140), 0.8),  # mostly inside person 2
    ]
    people = {p.track_id: p for p in associate(dets, "person", 0.5)}
    assert "gloves" in people[2].present
    assert "gloves" not in people[1].present


def test_gear_below_threshold_is_dropped():
    dets = [Detection("person", (0, 0, 100, 100), 0.9, 1), Detection("mask", (90, 0, 130, 10), 0.8)]
    assert associate(dets, "person", 0.5)[0].present == set()


def test_untracked_person_ignored():
    dets = [Detection("person", (0, 0, 100, 100), 0.9, None), Detection("mask", (10, 10, 20, 20), 0.8)]
    assert associate(dets, "person", 0.5) == []
