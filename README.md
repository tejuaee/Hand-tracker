# Hand-tracker

Real-time webcam hand tracking that draws a skeletal rig over each hand: grey palm frame, one colour per finger, red knuckles. Built on MediaPipe's HandLandmarker (21 landmarks per hand) with OpenCV. The goal is hand-gesture commands; see [PLAN.md](PLAN.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
./scripts/download_model.sh        # fetches models/hand_landmarker.task
```

**macOS:** the app you launch it from (Terminal, VS Code) needs camera access:
System Settings → Privacy & Security → Camera.

## Run

```bash
.venv/bin/handtracker              # or: .venv/bin/python -m handtracker
.venv/bin/handtracker --camera 1 --max-hands 1
.venv/bin/handtracker --video clip.mp4
```

| Key | Action |
|---|---|
| `Q` / `Esc` | quit |
| `L` | show landmark index numbers |
| `B` | bounding box |
| `F` | per-hand feature panel (finger states, palm direction, pinch) |
| `S` | smoothing on/off (good for comparing jitter) |
| `M` | mirror on/off |

The feature panel shows each finger as `T I M R P` with `+` extended, `~` half, `-` curled.

## Layout

```
src/handtracker/
  skeleton.py   landmark names + bone topology (single source of truth)
  camera.py     capture, mirroring, timestamps
  detector.py   MediaPipe HandLandmarker wrapper -> plain numpy
  filters.py    One Euro filter
  hand.py       Hand model, tracking IDs, smoothing, normalization, history
  features.py   joint angles, finger states, pinch, palm direction, velocity, ML vector
  renderer.py   rig + HUD drawing
  main.py       app loop + CLI
  gestures/     (milestone M5)
tests/          synthetic-hand unit tests: .venv/bin/python -m pytest
```
