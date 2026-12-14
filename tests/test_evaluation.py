import pytest

from vigil.evaluation import Interval, event_counts, match_events, tiou, to_windows, window_counts

ITEMS = ["mask", "gloves", "coverall"]


def test_tiou():
    assert tiou(Interval("m", 0, 10), Interval("m", 5, 15)) == pytest.approx(5 / 15)
    assert tiou(Interval("m", 0, 1), Interval("m", 2, 3)) == 0.0


def test_matching_is_one_to_one_and_item_aware():
    gt = [Interval("mask", 0, 10)]
    pred = [Interval("mask", 1, 9), Interval("mask", 0, 10), Interval("gloves", 0, 10)]
    matches, fp, fn = match_events(pred, gt, 0.3)
    assert matches == [(1, 0, 1.0)]   # best tIoU wins
    assert sorted(fp) == [0, 2] and fn == []


def test_counts():
    gt = [Interval("mask", 0, 10), Interval("gloves", 20, 30)]
    pred = [Interval("mask", 2, 10), Interval("coverall", 0, 5)]
    c = event_counts(pred, gt, 0.3, ITEMS)
    assert (c["all"].tp, c["all"].fp, c["all"].fn) == (1, 1, 1)
    assert c["mask"].precision == 1.0
    assert c["gloves"].recall == 0.0
    assert c["coverall"].precision == 0.0
    assert c["all"].f1 == pytest.approx(0.5)


def test_empty_gives_none_not_zero_division():
    c = event_counts([], [], 0.3, ITEMS)
    assert c["all"].precision is None and c["all"].recall is None


def test_windows_and_scores():
    w = to_windows([Interval("mask", 1.0, 4.5)], duration_s=8.0, window_s=2.0, items=ITEMS)
    assert [x["mask"] for x in w] == [True, True, True, False]
    pred = to_windows([Interval("mask", 2.5, 3.0)], 8.0, 2.0, ITEMS)
    s = window_counts(pred, w, ITEMS)
    assert (s["mask"]["tp"], s["mask"]["fn"], s["mask"]["tn"]) == (1, 2, 1)
    assert s["mask"]["accuracy"] == pytest.approx(0.5)
    assert s["all"]["tn"] == 1 + 4 + 4
