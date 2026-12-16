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
| Decide | `vigil/rules.py` | Deterministic: a violation opens after 0.5 s of *missing* and closes after 1 s of *present* (seconds, not frames) |
| Explain | `vigil/report.py` | Claude gets the computed summary and event log and writes the report. Event IDs it cites are checked against the log |

## Results

All numbers come from [METRICS.md](METRICS.md), which is generated from the JSON files in
`artifacts/`. Event F1 counts whole violation events (a predicted event must overlap a labelled
one at temporal IoU ≥ 0.3); window F1 asks "was anyone missing item X in this 2-second window?".

| Test | Clips | Event F1 | Window F1 | Notes |
|---|---:|---:|---:|---|
| Tuning clips (rules adjusted on these) | 9 | 0.595 | 0.846 | recall 0.92, most errors are false alarms |
| **Held-out clips (run once, blind)** | 6 | **0.421** | **0.727** | masks 4/4; gloves 0/2; 3 coverall false alarms on close-ups |

Detector (YOLOv8s, 960 px, SH17 + CPPE-5): mAP@50 0.688 on the SH17 test split, 0.943 on CPPE-5's.
Speed: 4.2 frames per second on a laptop CPU at 960 px; the rules engine takes 0.05 ms per frame.
GPU speed has not been measured.

**Against a general model.** Claude (`claude-opus-5-5`), with no training, judged one frame per
2-second window of the same 9 clips: window F1 0.874 against Vigil's 0.846, with no false alarms
but half the gloved-hands windows missed, because it declines to judge hands it can't see clearly.
At API prices that is about $45 per hour of video, against nothing for Vigil, which runs locally.
The two fail in opposite ways, which suggests the better system: Vigil watches every frame, and a
VLM double-checks only the moments Vigil flags.

**What limits it.** The held-out failures are the detector, not the rules: gloved hands detected
as bare hands, and close-ups where too little of the body shows to see a coverall. A per-hand
gloves rule ("one bare hand is a violation") was tried after the held-out test and made no net
difference with this detector; it is in the config, off. The v2 detector's training stopped at
epoch 43 of 60 when the free Colab GPU quota ran out.

## The rules, exactly

For each tracked person and each required item, every frame is one of:

- **present**: the item is associated with the person
- **missing**: the item is absent, and its *evidence* part is visible (`face` for mask, `hands` for gloves, the person box for coverall)
- **unknown**: the evidence part isn't visible, so the frame says nothing. It neither advances nor resets a streak

All thresholds are in seconds, so a rule means the same on a 24 fps clip and a 50 fps one.
A violation opens once the item has been missing for `open_after_s` and closes once it has been
seen for `close_after_s`, when the person has been out of view for `lost_track_s`, or at the end of
the video. It starts at the first missing frame, not when the alert fired, and with
`end_policy: resolved` it lasts until it is seen to be fixed: a worker whose bare hands drop out of
view is still bare-handed. All of these numbers are in `configs/vigil.yaml`.

Before the rules run, `vigil/stitch.py` repairs tracker ID switches: a new track ID that appears
where someone vanished moments ago is treated as the same person, so one bad stretch of
detections doesn't turn into several alerts.

Each video run saves the tracker's raw output to `detections.jsonl`, so rule changes can be
re-scored on identical detections in seconds (`scripts/ablate_rules.py`).

The evidence rule keeps a person who has turned away from the camera from raising a mask alert.

The LLM reads the rules engine's output and never feeds back into it.

## Setup

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The report and the VLM baseline call Claude. By default (`llm.backend: claude_code` in
`configs/vigil.yaml`) they run through the Claude Code command line, `claude -p`, signed in with a
Claude account: install Claude Code, run `claude` once and `/login`. That uses the plan's usage
limits, with no API bill. For the Anthropic API instead, set `backend: api` and sign in with
`ant auth login` or set `ANTHROPIC_API_KEY`.

## Workflow

**1. Data and training** (Colab GPU: `notebooks/train_colab_v2.ipynb`; v1 was `notebooks/train_colab.ipynb`)

The current detector (v2) is YOLOv8s trained at 960 px on SH17 plus CPPE-5. CPPE-5 adds medical
suits, gowns and nitrile gloves, which SH17 has few of. It labels only the gear, so person / face /
hands were added to it with the v1 model (`scripts/pseudo_label.py`), dropping any "hands" box that
sits on a labelled glove.

```powershell
python scripts/coco_to_yolo.py --src datasets/raw/sh17_hf/SH17-dataset-1 --out datasets/raw/sh17_yolo
python scripts/cppe5_to_yolo.py
python scripts/pseudo_label.py --src datasets/raw/cppe5_yolo --out datasets/raw/cppe5_pseudo --weights runs/vigil/yolov8s_ppe/weights/best.pt
python scripts/prepare_dataset.py --out datasets/vigil_v2 --src datasets/raw/sh17_yolo --mapping configs/mappings/sh17_hf.yaml --src datasets/raw/cppe5_pseudo --mapping configs/mappings/cppe5_pseudo.yaml
python scripts/train.py --model yolov8s.pt --epochs 60 --imgsz 960 --device 0 --name yolov8s_ppe_v2
python scripts/eval_detector.py
python scripts/eval_detector.py --data data/vigil_test_cppe5_pseudo.yaml --out detector_metrics_cppe5.json
```

The test split is the SH17 one, carved out by a hash of each file name, so it is identical for v1
and v2. CPPE-5's own test images are scored separately. v2 training stopped at epoch 43 of 60 when
the Colab free GPU quota ran out; v1's results are kept in `artifacts/v1_detector/`.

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
notebooks/    Colab training notebooks (v1, v2)
artifacts/    JSON results that back METRICS.md
tests/
```
