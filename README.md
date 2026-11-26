# Hand-tracker

Real-time webcam hand tracking that draws a skeletal rig over each hand (grey palm frame, one colour per finger, red knuckles) and turns hand poses and swipes into commands. Built on MediaPipe's HandLandmarker (21 landmarks per hand) and OpenCV. The roadmap is in [PLAN.md](PLAN.md).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
./scripts/download_model.sh        # fetches models/hand_landmarker.task
```

**macOS permissions** for the app you launch from (Terminal, VS Code), under System Settings → Privacy & Security:
- **Camera**: needed to run at all.
- **Accessibility**: only needed if you arm commands (sending keys and clicks).

## Run

```bash
.venv/bin/handtracker              # or: .venv/bin/python -m handtracker
.venv/bin/handtracker --max-hands 1 --classifier rules
.venv/bin/handtracker --video clip.mp4
```

| Key | Action |
|---|---|
| `Q` / `Esc` | quit |
| `C` | arm / disarm commands (off at startup) |
| `R` | start / stop recording |
| `V` | switch recorder between static poses and sequences |
| `0`–`9` | pick the label to record |
| `L` `B` `F` | landmark numbers, bounding box, feature panel |
| `S` `M` | smoothing on/off, mirror on/off |
| `N` | switch to the next camera |

**Camera choice:** by default the app uses the first camera that shows a real picture. Some cameras open fine but only send black frames, such as an iPhone Continuity Camera that isn't streaming, and macOS reorders cameras when the phone connects. If the image is black, the app says so on screen; press `N` or pass `--camera 1`.

The feature panel shows the hand's current pose in brackets, and each finger as `T I M R P` with `+` extended, `~` half, `-` curled.

## Gestures

Built-in poses (rule-based): `open_palm`, `fist`, `point`, `peace`, `thumbs_up`, `pinch`, `ok`.
Holding a pose for about 0.8 s also fires `<pose>_hold`. Swipes: `swipe_left`, `swipe_right`, `swipe_up`, `swipe_down`.

Bindings live in [gestures.yaml](gestures.yaml): keys, clicks, scrolls, shell commands or log-only. Commands start **disarmed**: matching events print in the terminal (`[commands] swipe_right -> key right (disarmed)`) until you press `C`.

## Training your own poses

1. Run the app, press a number to pick a label (`0` none, `1` open_palm, `2` fist, …), then `R` to record and `R` again to stop. Hold the pose and move your hand around while recording. Record each label in 2 or more separate sessions, and record some `none` (random hand positions) so the model learns when not to fire.
2. Check your counts: `.venv/bin/python scripts/dataset_stats.py`
3. Train: `.venv/bin/python -m handtracker.train` (or `--model knn`). It prints accuracy measured on held-out sessions and a confusion matrix, then saves `models/gesture_classifier.joblib`.
4. Restart the app: it uses the trained model automatically (`classifier ml` in the HUD). Use `--classifier rules` to go back.

The label lists are in `src/handtracker/config.py` (`static_labels`, `sequence_labels`). Any label you add there can be trained and bound in `gestures.yaml`.

## Layout

```
src/handtracker/
  skeleton.py     landmark names + bone topology
  camera.py       capture, mirroring, timestamps
  detector.py     MediaPipe wrapper (adaptive 1-hand / 2-hand) -> numpy
  filters.py      One Euro filter
  hand.py         Hand model, tracking IDs, smoothing, normalization, history
  features.py     joint angles, finger states, pinch, palm direction, velocity, ML vector
  recorder.py     labelled data capture (static CSV, sequence .npz)
  gestures/       rules, trained-model classifier, debouncer, swipes, engine, event bus
  commands.py     gestures.yaml -> keys / clicks / scroll / shell
  train.py        trains the pose classifier
  renderer.py     rig + HUD drawing
  main.py         app loop + CLI
tests/            .venv/bin/python -m pytest
```
