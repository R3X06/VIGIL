# Evaluation clips

The event-level evaluation uses public stock footage from Pexels (free to use under the
[Pexels license](https://www.pexels.com/license/)). The videos themselves are not in the repo
(`clips/` is gitignored); download them again with the links below and save them as
`clips/pexels_<id>.mp4` at the listed resolution.

| file | source | resolution / fps | length | scenario |
|---|---|---|---:|---|
| pexels_31522468.mp4 | https://www.pexels.com/video/31522468/ | 1280x720, 50 fps | 23.6 s | Gowned worker in pharmaceutical cleanroom (compliant) |
| pexels_31522469.mp4 | https://www.pexels.com/video/31522469/ | 1280x720, 50 fps | 22.4 s | Gowned worker in pharmaceutical cleanroom (compliant) |
| pexels_9898437.mp4 | https://www.pexels.com/video/9898437/ | 1366x720, 25 fps | 36.6 s | Man takes off face mask and latex gloves |
| pexels_7450273.mp4 | https://www.pexels.com/video/7450273/ | 1280x720, 25 fps | 17.1 s | Man takes off face mask (head and shoulders) |
| pexels_6980133.mp4 | https://www.pexels.com/video/6980133/ | 720x1366, 30 fps | 23.4 s | Man takes off face mask (upper body, vertical) |
| pexels_8460397.mp4 | https://www.pexels.com/video/8460397/ | 720x1280, 24 fps | 15.6 s | Man puts on a protective suit |
| pexels_6197562.mp4 | https://www.pexels.com/video/6197562/ | 720x1280, 25 fps | 28.8 s | Man in disposable coverall cleaning floor (compliant) |
| pexels_8540030.mp4 | https://www.pexels.com/video/8540030/ | 1366x720, 25 fps | 19.8 s | Two medical practitioners in masks |
| pexels_8944982.mp4 | https://www.pexels.com/video/8944982/ | 1280x720, 25 fps | 15.6 s | Doctor in mask and face shield |

## Limitations of this clip set

- Staged stock footage, not factory CCTV: framing is closer and lighting better than a fixed
  ceiling camera.
- No clip has one compliant and one non-compliant person together, and none has a sub-second
  glove removal, so those two failure modes are untested.
- SH17's training images also come from Pexels. These are videos, not the same photos, but a
  clip may share a photographer or shoot with a training image, so results may be slightly
  optimistic.
- Labels in `labels/clips/` must be written by watching each clip *before* running Vigil on it,
  and not changed afterwards.

# Held-out clips (final test only)

Picked on 2026-12-16, after the rules v2 changes, to cover cases the 9 clips above lack. They
are **not** used for tuning anything: labels are written and committed first, and Vigil is run
on them once, at the end, with the final model and rules. Videos go in `clips/heldout/`
(gitignored), labels in `labels/heldout/`.

| file | source | resolution / fps | length | scenario |
|---|---|---|---:|---|
| pexels_8538942.mp4 | https://www.pexels.com/video/8538942/ | 1366x720, 25 fps | 47.4 s | Two lab workers (white coverall, blue gown) putting on gloves; hairnets |
| pexels_9894921.mp4 | https://www.pexels.com/video/9894921/ | 720x1366, 25 fps | 23.0 s | Woman in coverall and gloves removes goggles and respirator |
| pexels_6631330.mp4 | https://www.pexels.com/video/6631330/ | 1366x720, 25 fps | 16.9 s | Man in medical gown removes face mask and gloves |
| pexels_32386525.mp4 | https://www.pexels.com/video/32386525/ | 1280x720, 100 fps | 6.7 s | Two technicians in a high-tech manufacturing cleanroom (masks, caps, lab coats) |
| pexels_7231269.mp4 | https://www.pexels.com/video/7231269/ | 1280x720, 25 fps | 33.2 s | Two people in protective suits working at a lab bench |
| pexels_8534432.mp4 | https://www.pexels.com/video/8534432/ | 1280x720, 30 fps | 7.9 s | Close-up: hood, respirator, goggles, yellow gloves |

Score them, once, with:

    python scripts/run_video.py clips/heldout --out runs/heldout
    python scripts/eval_events.py --labels labels/heldout --runs runs/heldout --out artifacts/event_eval_heldout.json
