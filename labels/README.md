# Hand labels for your own clips

Put each recorded clip in `clips/` (e.g. `clips/clip01.mp4`) and its label in
`labels/clips/clip01.json`, same stem.

```json
{
  "clip": "clip01.mp4",
  "duration_s": 24.0,
  "violations": [
    {"item": "mask",   "start_s": 3.2, "end_s": 9.8,  "person": "A"},
    {"item": "gloves", "start_s": 0.0, "end_s": 24.0, "person": "B", "note": "bare hands the whole clip"}
  ]
}
```

How to label so the numbers mean something:

- **One entry per person per item per continuous period.** If person A takes the mask off
  twice, that's two entries.
- **Label what a careful human sees, not what the model can see.** If hands are clearly bare,
  that's a glove violation even if the detector misses the hands.
- **Only count time when the evidence is visible.** If A turns away for 5 s, the mask violation
  doesn't stop, but don't start one while the face has never been seen.
- Write the labels **before** you look at Vigil's output on that clip, and don't change them after.
  Otherwise the evaluation measures how well you agree with the model.
- Use `person` as a free-text tag (A, B, ...). It isn't compared with track IDs.
- `duration_s` must be the clip length; it sets the number of windows in the VLM comparison.

Suggested clip set (5–10 clips, 15–40 s each), so each failure mode is tested:

| clip | what happens |
|---|---|
| 01 | one person, fully gowned the whole time (should give 0 events) |
| 02 | one person, no mask whole clip |
| 03 | puts on gloves partway through |
| 04 | takes the mask off for ~5 s, puts it back |
| 05 | two people, one compliant, one not |
| 06 | person walks out of frame and back in |
| 07 | turns away from camera for a while (tests the evidence rule) |
| 08 | brief glove removal under 1 s (should *not* alert at N = 8 frames at 30 fps) |

`labels/example_clip.json` shows the format. It sits outside `labels/clips/`, so the evaluation ignores it.
