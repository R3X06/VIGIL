"""Event-level and window-level evaluation.

The business question is "did we catch the people who weren't gowned?", not
"how good are the boxes?". So predicted violation events are matched to
hand-labelled violation intervals, one-to-one, by item and temporal IoU.

Ground-truth format (one JSON file per clip, see labels/README.md):

    {"clip": "clip01.mp4", "duration_s": 24.0,
     "violations": [{"item": "mask", "start_s": 3.2, "end_s": 9.8, "person": "A"}]}

Track IDs are not compared: the tracker's IDs are arbitrary, and what matters is
that each real violation produced exactly one alert of the right kind at the right time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    item: str
    start_s: float
    end_s: float


def tiou(a: Interval, b: Interval) -> float:
    inter = max(0.0, min(a.end_s, b.end_s) - max(a.start_s, b.start_s))
    union = max(a.end_s, b.end_s) - min(a.start_s, b.start_s)
    if union <= 0:
        # Two zero-length intervals at the same instant.
        return 1.0 if a.start_s == b.start_s else 0.0
    return inter / union


def match_events(pred: list[Interval], gt: list[Interval], min_tiou: float) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Greedy one-to-one matching, highest tIoU first, same item only.

    Returns (matches as (pred_idx, gt_idx, tiou), unmatched pred idx, unmatched gt idx).
    """
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if p.item != g.item:
                continue
            s = tiou(p, g)
            if s >= min_tiou:
                pairs.append((s, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for s, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, s))
    return (
        matches,
        [i for i in range(len(pred)) if i not in used_p],
        [j for j in range(len(gt)) if j not in used_g],
    )


@dataclass
class PRCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float | None:
        d = self.tp + self.fp
        return self.tp / d if d else None

    @property
    def recall(self) -> float | None:
        d = self.tp + self.fn
        return self.tp / d if d else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)

    def to_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": self.precision, "recall": self.recall, "f1": self.f1}


def event_counts(pred: list[Interval], gt: list[Interval], min_tiou: float, items: list[str]) -> dict[str, PRCounts]:
    """Per-item and overall ("all") TP/FP/FN for one clip."""
    matches, fp_idx, fn_idx = match_events(pred, gt, min_tiou)
    out = {k: PRCounts() for k in [*items, "all"]}
    for i, _j, _s in matches:
        out[pred[i].item].tp += 1
        out["all"].tp += 1
    for i in fp_idx:
        out.setdefault(pred[i].item, PRCounts()).fp += 1
        out["all"].fp += 1
    for j in fn_idx:
        out.setdefault(gt[j].item, PRCounts()).fn += 1
        out["all"].fn += 1
    return out


def merge_counts(acc: dict[str, PRCounts], new: dict[str, PRCounts]) -> None:
    for k, c in new.items():
        a = acc.setdefault(k, PRCounts())
        a.tp += c.tp
        a.fp += c.fp
        a.fn += c.fn


def to_windows(intervals: list[Interval], duration_s: float, window_s: float, items: list[str]) -> list[dict[str, bool]]:
    """Reduce intervals to per-window flags: window k covers [k*w, (k+1)*w).

    A window is flagged for an item if any interval of that item overlaps it.
    This is the common ground on which YOLO+rules and a VLM looking at sampled
    frames can be compared.
    """
    n = max(1, math.ceil(duration_s / window_s))
    out = [{it: False for it in items} for _ in range(n)]
    for iv in intervals:
        if iv.item not in items:
            continue
        first = max(0, int(iv.start_s // window_s))
        last = min(n - 1, int(iv.end_s // window_s))
        for k in range(first, last + 1):
            out[k][iv.item] = True
    return out


def window_counts(pred: list[dict[str, bool]], gt: list[dict[str, bool]], items: list[str]) -> dict[str, dict]:
    """Per-item TP/FP/FN/TN over aligned windows, plus accuracy."""
    n = min(len(pred), len(gt))
    res = {}
    for it in [*items, "all"]:
        tp = fp = fn = tn = 0
        for k in range(n):
            its = items if it == "all" else [it]
            for x in its:
                p, g = pred[k].get(x, False), gt[k].get(x, False)
                tp += p and g
                fp += p and not g
                fn += (not p) and g
                tn += (not p) and (not g)
        c = PRCounts(tp, fp, fn)
        total = tp + fp + fn + tn
        res[it] = {**c.to_dict(), "tn": tn, "accuracy": (tp + tn) / total if total else None}
    return res
