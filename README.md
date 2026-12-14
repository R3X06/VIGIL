# Vigil: video PPE compliance monitor

Vigil watches video and checks whether each person is wearing the required protective gear (mask,
gloves, coverall). It tracks each person across frames, raises a violation event when gear stays
missing, and has an LLM write the shift report from those events.

It stands in for cleanroom gowning compliance: that footage isn't public, but PPE datasets are.

```
video ─► YOLOv8 (fine-tuned) ─► ByteTrack ─► gear-to-person association ─► rules engine ─► events.json
                                                                                         │
                                                       Claude (narration only) ◄─────────┘──► report.md
```

| Stage | Code | What it does |
|---|---|---|
| Detect | `vigil/detector.py`, `scripts/train.py` | YOLOv8 fine-tuned on 6 classes: `person, face, hands, mask, gloves, coverall` |
| Track | `vigil/detector.py` | `model.track(..., tracker="bytetrack.yaml", persist=True)`, so each person keeps one ID |
| Associate | `vigil/association.py` | Gear and body-part boxes go to the person box that covers most of them (intersection over gear area) |
| Decide | `vigil/rules.py` | Deterministic: a violation opens after N consecutive *missing* frames and closes after M *present* frames |
| Explain | `vigil/report.py` | Claude gets the computed summary and event log and writes the report. Event IDs it cites are checked against the log |

## The rules, exactly

For each tracked person and each required item, every frame is one of:

- **present**: the item is associated with the person
- **missing**: the item is absent, and its *evidence* part is visible (`face` for mask, `hands` for gloves, the person box for coverall)
- **unknown**: the evidence part isn't visible, so the frame says nothing. It neither advances nor resets a streak

A violation opens after `open_after_frames` consecutive missing frames and closes after
`close_after_frames` consecutive present frames, when the track has been gone `lost_track_frames`, or
at the end of the video. Its time span runs from the first missing frame to the last, not from when
the alert fired. All of these numbers are in `configs/vigil.yaml`.

The evidence rule keeps a person who has turned away from the camera from raising a mask alert.

The LLM reads the rules engine's output and never feeds back into it.

## Setup

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For the report and the VLM baseline, sign in to the Claude API with `ant auth login` or set
`ANTHROPIC_API_KEY`.

## Workflow

**1. Data and training** (Colab GPU: `notebooks/train_colab.ipynb`)

```powershell
python scripts/prepare_dataset.py --list-classes --src datasets/raw/sh17
python scripts/prepare_dataset.py --src datasets/raw/sh17 --images ... --labels ... --names ... --mapping configs/mappings/sh17.yaml
python scripts/train.py --model yolov8s.pt --epochs 60 --device 0
python scripts/eval_detector.py
```

The test split is carved out by a hash of each file name, so it is the same on every run.

**2. Run on video**

```powershell
python scripts/run_video.py clips/ --report
```

This writes `runs/videos/<clip>/events.json`, `annotated.mp4`, `snapshots/` and `report.md`.

**3. Event-level evaluation on your own clips.** Record 5–10 clips, label them by hand following
`labels/README.md` *before* looking at model output, and save the labels in `labels/clips/`.

```powershell
python scripts/eval_events.py
python scripts/benchmark_fps.py clips/clip01.mp4 --devices cpu 0
```

**4. Zero-shot VLM comparison** (makes paid API calls and asks before starting)

```powershell
python scripts/vlm_compare.py --clips clips/
```

**5. METRICS.md**

```powershell
python scripts/make_metrics.py
```

Every number in METRICS.md comes from `artifacts/*.json`. Sections whose artifact doesn't exist yet
say "not run yet".

**Demo**

```powershell
streamlit run app/streamlit_app.py
```

## Evaluation design

- **Box level:** mAP@50, mAP@50-95, per-class AP and a confusion matrix on the held-out split.
- **Event level:** a predicted event matches a hand-labelled violation of the same item at temporal
  IoU ≥ 0.3, one-to-one (greedy, best tIoU first). Track IDs aren't compared. Precision and recall are
  reported per item, and every false positive and miss is listed in METRICS.md.
- **YOLO vs VLM:** both are reduced to "was anyone missing item X in this 2 s window?" and scored on
  the same windows, along with throughput and dollar cost per hour of video.
- **Speed:** detector FPS and full pipeline FPS on CPU and GPU, with warm-up frames excluded.

## Tests

```powershell
pytest
```

The rules engine, association, evaluation and METRICS rendering are plain Python and are tested
without a model or a video.

## Layout

```
configs/      vigil.yaml (every decision threshold), dataset class mappings
vigil/        the package (rules, association, detector adapter, pipeline, report, VLM baseline)
scripts/      prepare_dataset, train, eval_detector, run_video, eval_events, benchmark_fps, vlm_compare, make_metrics
app/          Streamlit demo
labels/       hand-label format and guide; your labels go in labels/clips/
notebooks/    Colab training notebook
artifacts/    JSON results that back METRICS.md
tests/
```
