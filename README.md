# CampusGuard Vision

Privacy-preserving AI safety monitoring for campus CCTV.
Team **Cypher** | Smart India Hackathon 2026 | Problem Statement SW-63

CampusGuard Vision watches ordinary CCTV footage and raises real-time alerts for
**falls**, **fights** and **unattended bags** — with **no face recognition and
no identity tracking**. It only looks at body boxes, pose keypoints and scene
motion; tracking IDs are short-lived and never linked to a person.

## What's new in v3

v3 focuses on making detection hold up on real CCTV footage, and replaces the
dashboard with a live monitoring UI.

| | v2 | **v3** |
|---|---|---|
| Falls — CAUCAFall held-out subjects | 18 / 25 found, 28 false alarms | **21 / 25 found, 4 false alarms** |
| Falls — UR Fall Dataset | 17 / 30 found, 11 false alarms | **23 / 30 found, 6 false alarms** |
| Fights — RWF-2000 validation clips | 21 / 29 found | **25 / 29 found** |
| False fight alarms on 200 normal clips | ~80 | **4** |
| Speed (RTX 5060 Laptop) | — | ~25 FPS |

Scoring is event-level: an alert counts as correct if it fires within the
labelled incident (1 s before to 3 s after); anything else is a false alarm.

Key changes:

- **Stronger pose + tracking** — YOLO11m-pose at 960 px with a BoT-SORT config
  tuned for CCTV (longer track memory, lower confidence threshold), so small and
  distant people are still tracked.
- **Event-based fall logic** — instead of a classifier on short pose windows, a
  fall is a *sudden drop* in a person's height relative to their own standing
  height, followed by *staying down*. A second path catches falls towards the
  camera (large drop / head going down). Handles tracker ID switches mid-fall.
- **Retrained fight model** — R(2+1)D-18 retrained on densely sampled RWF-2000
  frames with CCTV-style augmentation (zoom, grayscale, blur, noise). At
  inference it looks at a crop around people who are close together, and is
  gated so it only fires when people are actually near each other.
- **Bug fix** — the fight and bag models now read the clean camera frame, not the
  frame with boxes and labels drawn on it.
- **One shared engine** (`campusguard_core.py`) used by the CLI, the batch runner
  and the dashboard, so they always behave identically.
- **Evaluation tooling** — event-level scorer, label builders and offline tuners,
  so every threshold change is measured instead of guessed.
- **New dashboard** — live annotated stream, incident feed with video timestamps
  and confidence, per-type counters, progress, processing FPS, drag-and-drop upload.

Known gap: falls that start from a seated position (there is no standing height
to compare against).

## How it works

```
video frame ──► YOLO11m-pose + BoT-SORT ──► per-person boxes + keypoints
                     │
                     ├──► Fall: standing height → sudden drop → stays down  ──► FALL
                     │
                     ├──► Fight: crop around close-together people, 16-frame
                     │      clip (~4 s) → R(2+1)D-18 → 2 consecutive hits   ──► FIGHT
                     │
                     └──► Bags: YOLOv8 bag detector → bag still, no person
                            within reach for 8 s                            ──► BAG
```

Alerts are drawn on the frame and pushed to the dashboard over a WebSocket.

## Privacy by design

- No facial recognition, no face crops stored or analysed
- No persistent identity — tracking IDs are short-lived and reset
- Only bounding boxes, pose keypoints and scene-level motion are used
- Video is processed locally on the machine running CampusGuard; footage is never uploaded anywhere

## Project structure

```
campusguard/
├── campusguard_core.py        # Shared detection engine (settings presets "v3" / "base")
├── main.py                    # CLI: process one video, save annotated output
├── run_video.py               # Batch runner: videos/folders → annotated video + alert CSV
├── evaluate_events.py         # Event-level scoring against a labels CSV
├── make_labels_ur.py          # Build labels CSV for UR Fall clips
├── make_labels_cauca.py       # Build labels CSV for CAUCAFall clips
├── backend/
│   ├── app.py                 # FastAPI: upload, start/stop, MJPEG stream, WebSocket alerts
│   └── pipeline.py            # Runs the engine in a background thread for the dashboard
├── frontend/                  # Dashboard (plain HTML / CSS / JS)
├── configs/
│   ├── botsort_cctv.yaml      # Tracker settings tuned for CCTV
│   └── labels_*.csv           # Evaluation labels (UR, CAUCAFall tune/test, RWF)
├── modules/
│   ├── fall/fall_event.py     # v3 event-based fall logic
│   ├── fight/                 # Fight preprocessing + training (v2 and v3)
│   ├── bags/                  # Standalone bag-detection test
│   └── tracker/               # Standalone tracking test
├── tools/                     # Signal tracing and offline tuners for fall / fight
└── models/                    # Weights (not in git — see below)
```

## Installation

```bash
git clone https://github.com/sohandev9/campusguard.git
cd campusguard
pip install -r requirements.txt
pip install fastapi "uvicorn[standard]" python-multipart   # dashboard
```

**GPU note:** RTX 50-series (Blackwell, sm_120) needs PyTorch built for CUDA 12.8:

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

Do not use a CPU-only torch build — the pipeline will run but far too slowly
for real-time use.

### Model weights

Weights are not stored in git. The engine looks in `models/` first; the two
Ultralytics models are downloaded automatically if missing.

| File | Used for | Where it comes from |
|---|---|---|
| `yolo11m-pose.pt` | pose + tracking | Ultralytics release (downloaded automatically on first use) |
| `yolov8n.pt` | bag detection | Ultralytics release (downloaded automatically on first use) |
| `fight_r2plus1d_v3_s2.pt` | fight detection | train it (below) or get it from the team |

To train the fight model, download RWF-2000, set `RWF_DIR` in
`modules/fight/preprocess_rwf_v3.py`, then:

```bash
python modules/fight/preprocess_rwf_v3.py      # caches 40 frames per clip
python modules/fight/train_fight_v3.py --stride 2
```

## Usage

### Dashboard

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8800
```

Open <http://localhost:8800>, drop a video onto the camera panel (or use
**Choose Video**) and press **Start Monitoring**.

### Command line

```bash
# one video → annotated output
python main.py --video path/to/clip.mp4 --out data/output.mp4

# a whole folder → annotated videos + <clip>_alerts.csv
python run_video.py --video path/to/folder --out data/out

# compare against the original v2 behaviour
python run_video.py --video path/to/folder --preset base --tag base --no-video
```

### Evaluation

```bash
python run_video.py --video D:/clips/cauca --tag v3 --no-video
python evaluate_events.py --labels configs/labels_cauca_test.csv --tag base,v3
```

Reports recall, detection delay, false alarms and false alarms per hour for
each tag side by side.

## Datasets and references

- **UR Fall Detection Dataset** — fall evaluation
- **CAUCAFall** — fall tuning (subjects 1–5) and held-out testing (subjects 6–10)
- **RWF-2000** — fight training and evaluation
- **YOLO11-pose / YOLOv8** (Ultralytics) — pose estimation, person and bag detection
- **BoT-SORT** — multi-object tracking
- **R(2+1)D-18** (Kinetics-400 pretrained, torchvision) — fight action recognition
