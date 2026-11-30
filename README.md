# Hand-tracker

[![CI](https://github.com/tejuaee/Hand-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/tejuaee/Hand-tracker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![Typed](https://img.shields.io/badge/typing-mypy-informational)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Control your computer with hand gestures from an ordinary webcam, without the jitter, double-fires and stuck clicks that raw landmark detectors give you.**
Hand-tracker is for Python developers building touchless interfaces, accessibility tools, creative-coding installations or gesture-driven demos who want *reliable events* (`fist`, `swipe_left`, `pinch_down`), not 21 noisy points per frame.

<!-- DEMO GIF: record with `python -m handtracker.record_clip docs/demo.mp4 --seconds 8`,
     convert with `ffmpeg -i docs/demo.mp4 -vf "fps=15,scale=720:-1" docs/demo.gif`, then uncomment:
<p align="center">
  <img src="docs/demo.gif" alt="Skeletal rig tracking two hands, firing swipe and pinch events" width="720">
</p>
-->

## Features

- **Skeletal rig overlay**: a colour per finger, knuckle markers, an optional rotating 3D view.
- **Stable hand IDs** across frames, with One Euro smoothing that removes jitter without adding lag.
- **Debounced gestures**: 7 poses, `<pose>_hold`, 4 swipes, and pinch press/release with hysteresis, so drags never get stuck.
- **Bind gestures to keys, clicks, scrolls or shell commands** in `gestures.yaml`. Commands start disarmed.
- **Train your own poses** in minutes: record, train (scikit-learn), and the app picks the model up automatically.
- **Use it as a library**: one `Pipeline.process(frame, ts)` call per frame.
- **Engineered for change**: typed (mypy), linted (Ruff), 117 camera-free tests, CI on Linux and macOS.

## Quick start

Takes about 2 minutes and needs Python 3.10–3.12 and a webcam:

```bash
git clone https://github.com/tejuaee/Hand-tracker.git && cd Hand-tracker
make install        # .venv + dependencies + MediaPipe model (~8 MB)
make dev            # opens the camera window
```

Hold up an open palm, make a fist, swipe sideways. Events print in the terminal. Press `C` to arm commands, `Q` to quit.

<details>
<summary>Without make</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
./scripts/download_model.sh
handtracker                         # or: python -m handtracker
```
</details>

**macOS permissions** (System Settings → Privacy & Security), for the app you launch from (Terminal, VS Code):
**Camera** to run at all, **Accessibility** only if you arm commands.

## Use it as a library

```python
import cv2
from handtracker.config import Config
from handtracker.camera import open_camera
from handtracker.pipeline import Pipeline

cfg = Config(max_hands=1)
camera = open_camera(0)
pipeline = Pipeline(cfg)
pipeline.engine.bus.subscribe(lambda ev: print(ev.name, ev.handedness, ev.data))

while (item := camera.read()) is not None:
    frame, ts = item
    result = pipeline.process(frame, ts)          # hands, features, gesture events
    for hand in result.hands:
        pinch = pipeline.engine.pinch(hand.id)
        if pinch and pinch.down:
            print("dragging at", pinch.point)     # normalized 0..1 image coords
```

From another project: `pip install -e ../Hand-tracker`.

## System architecture

```mermaid
flowchart LR
    CAM[camera.py<br/>threaded capture,<br/>monotonic timestamps] --> DET[detector.py<br/>MediaPipe HandLandmarker<br/>adaptive 1-/2-hand]
    DET -->|DetectedHand<br/>numpy only| TRK[hand.py<br/>track IDs, One Euro<br/>smoothing, history]
    TRK -->|Hand| FEAT[features.py<br/>joint angles, finger states,<br/>pinch, palm normal]
    FEAT --> GE[gestures/engine.py]
    subgraph gestures
      GE --> CLF[rules.py / ml.py<br/>pose classifier]
      GE --> DEB[debounce.py<br/>start / hold / cooldown]
      GE --> SW[swipe.py]
      GE --> PIN[pinch.py<br/>hysteresis]
    end
    GE -->|GestureEvent| BUS((EventBus))
    BUS --> CMD[commands.py<br/>gestures.yaml → keys,<br/>clicks, scroll, shell]
    BUS --> APP[main.py App<br/>HUD, recorder]
    TRK --> REN[renderer.py<br/>rig + HUD]
```

`pipeline.py` wires detect → track → features → gestures and is shared by the live app, the video replayer and the benchmark, so all three see identical behaviour.

| Layer | Module | Responsibility |
|---|---|---|
| Input | `camera.py` | Capture on a background thread, drop stale frames, strictly increasing timestamps, black/low-light detection |
| Detection | `detector.py` | The only module that touches MediaPipe types. Converts results to numpy `DetectedHand`s |
| Tracking | `hand.py`, `filters.py` | Nearest-wrist ID matching, dropout grace period, One Euro filter, canonical normalization |
| Features | `features.py` | Flexion angles → finger states, pinch distances in palm units, palm facing, wrist velocity, ML feature vector |
| Gestures | `gestures/` | Pluggable `PoseClassifier` (rules or trained), debouncer, swipe and pinch state machines, `EventBus` |
| Output | `commands.py`, `renderer.py` | YAML-validated bindings executed via pynput; drawing |
| Tooling | `recorder.py`, `train.py`, `replay.py`, `bench.py` | Data capture, training with session-grouped CV, regression clips, profiling |

## Key design decisions

- **Events, not frames.** Raw classifiers flicker. Every pose passes through a debouncer (must hold 150 ms, `_hold` after 800 ms, 400 ms refire cooldown), and pinch uses separate press/release thresholds (0.30 / 0.40 palm widths) plus a 60 ms release delay. A lost hand *always* emits `pinch_up`, so a drag can't get stuck.
- **Scale-free features.** Distances are measured in palm sizes and landmarks are normalized to a canonical right-hand frame, so the same thresholds and trained models work at any distance, rotation, and on either hand.
- **Adaptive two-hand detection.** MediaPipe re-runs palm detection every frame until it finds `num_hands`. With one hand visible that roughly doubles detection time, so a 1-hand landmarker tracks and a 2-hand one scans every 10 frames.
- **Never fall behind the camera.** Capture runs on a background thread that keeps only the newest frame: ~29 FPS on a 30 FPS MacBook camera, versus ~24 when capture and processing take turns (`--no-thread`).
- **Thin MediaPipe boundary.** Only `detector.py` imports MediaPipe; everything downstream is numpy and dataclasses, which is why the suite runs without a camera or model.
- **Safe by default.** Commands start disarmed, bindings are schema-checked at load, shell commands run without a shell. See [SECURITY.md](SECURITY.md) for the trust model.
- **Honest ML evaluation.** `train.py` cross-validates grouped by recording session, so accuracy isn't inflated by near-duplicate neighbouring frames.
- **All thresholds live in [`Config`](src/handtracker/config.py)**, a single typed dataclass. No magic numbers in the logic.

## Controls

| Key | Action |
|---|---|
| `Q` / `Esc` | quit |
| `C` | arm / disarm commands (off at startup) |
| `R` / `V` / `0`–`9` | record on/off, static ↔ sequence mode, pick the label |
| `L` `B` `F` `W` `P` | landmark numbers, bounding box, feature panel, 3D view, stage timings |
| `S` `M` `N` | smoothing, mirror, next camera |

Useful flags: `--max-hands 1`, `--classifier rules|ml|auto`, `--video clip.mp4`, `--camera 1`, `--commands`, `--profile`, `-v`.
If the image is black (for example an idle iPhone Continuity Camera), press `N`.

## Gestures and bindings

| Kind | Events |
|---|---|
| Poses | `open_palm` `fist` `point` `peace` `thumbs_up` `pinch` `ok` |
| Holds | `<pose>_hold` (once, after ~0.8 s) |
| Swipes | `swipe_left` `swipe_right` `swipe_up` `swipe_down` |
| Pinch | `pinch_down` `pinch_up` (with `point` and `distance` in `event.data`) |

```yaml
# gestures.yaml
bindings:
  swipe_right: { action: key, keys: [right], cooldown_ms: 600 }
  fist_hold:   { action: key, keys: [cmd, shift, "4"] }
  pinch_down:  { action: click, button: left }
  peace:       { action: shell, cmd: "say hello", hand: Right }
```

## Training your own poses

1. In the app, press a number to pick a label, then `R` to start and stop recording. Record each label in 2+ sessions, plus some `none`.
2. `python scripts/dataset_stats.py` checks the counts.
3. `python -m handtracker.train` (or `--model knn`) prints session-grouped CV accuracy and a confusion matrix, then saves `models/gesture_classifier.joblib`.
4. Restart. The HUD shows `classifier ml`.

Labels are defined in `Config.static_labels` / `sequence_labels`.

## How to run tests

```bash
make check          # ruff lint + format check, mypy, pytest with coverage (≥75% enforced)
make test           # tests only
```

Tests build synthetic hands geometrically (`tests/conftest.py`) and drive gestures with explicit timestamps, so they are deterministic and need no camera, model or display. CI runs the full matrix (Ubuntu + macOS × Python 3.10–3.12) on every push and PR.

**Regression clips** cover what synthetic hands can't:

```bash
python -m handtracker.record_clip tests/fixtures/open_then_swipe.mp4 --seconds 8
python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --save      # writes expected .json
python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --expect    # PASS / FAIL
```

**Performance:** `make bench` gives headless FPS and per-stage timings, and `handtracker --profile` prints timings on exit.

## Roadmap

See [PLAN.md](PLAN.md). Ideas and PRs welcome: two-hand gestures, a cursor mode, Windows support.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). We use Conventional Commits and every PR runs CI. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE). The MediaPipe hand model is © Google, Apache 2.0.
