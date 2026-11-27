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
npm run dev                        # sets up .venv + model on first run, then starts the app
npm run dev -- --max-hands 1       # args after -- pass through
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
| `W` | 3D side view of the hand (slowly rotating) |
| `P` | per-stage timings (camera, detect, track, features, gestures, render, display) |
| `S` `M` | smoothing on/off, mirror on/off |
| `N` | switch to the next camera |

**Camera choice:** by default the app uses the first camera that shows a real picture. Some cameras open fine but only send black frames, such as an iPhone Continuity Camera that isn't streaming, and macOS reorders cameras when the phone connects. If the image is black, the app says so on screen; press `N` or pass `--camera 1`.

The feature panel shows the hand's current pose in brackets, and each finger as `T I M R P` with `+` extended, `~` half, `-` curled.

## Gestures

Built-in poses (rule-based): `open_palm`, `fist`, `point`, `peace`, `thumbs_up`, `pinch`, `ok`.
Holding a pose for about 0.8 s also fires `<pose>_hold`. Swipes: `swipe_left`, `swipe_right`, `swipe_up`, `swipe_down`.
Pinch press and release: `pinch_down`, `pinch_up`. These use hysteresis (press below `pinch_press`, release above `pinch_release`) so they don't flicker, which makes them usable for clicks and drags. `engine.pinch(hand_id)` gives the live state (down, point, distance), and a lost hand always sends `pinch_up`.

## Building on this

Other projects use this as a library instead of copying it: in their venv, run `pip install -e ../Hand-tracker`, then use `handtracker.pipeline.Pipeline`. Fixes here apply to all of them. Example: [../Hand-mouse](../Hand-mouse).

Bindings live in [gestures.yaml](gestures.yaml): keys, clicks, scrolls, shell commands or log-only. Commands start **disarmed**: matching events print in the terminal (`[commands] swipe_right -> key right (disarmed)`) until you press `C`.

## Training your own poses

1. Run the app, press a number to pick a label (`0` none, `1` open_palm, `2` fist, …), then `R` to record and `R` again to stop. Hold the pose and move your hand around while recording. Record each label in 2 or more separate sessions, and record some `none` (random hand positions) so the model learns when not to fire.
2. Check your counts: `.venv/bin/python scripts/dataset_stats.py`
3. Train: `.venv/bin/python -m handtracker.train` (or `--model knn`). It prints accuracy measured on held-out sessions and a confusion matrix, then saves `models/gesture_classifier.joblib`.
4. Restart the app: it uses the trained model automatically (`classifier ml` in the HUD). Use `--classifier rules` to go back.

The label lists are in `src/handtracker/config.py` (`static_labels`, `sequence_labels`). Any label you add there can be trained and bound in `gestures.yaml`.

## Testing and performance

```bash
.venv/bin/python -m pytest                                  # unit tests (synthetic hands, no camera)
.venv/bin/python -m handtracker.bench                       # headless FPS + stage timings on the webcam
.venv/bin/handtracker --profile                             # timings printed when you quit
```

**Regression clips.** Record a short clip, save what the pipeline sees as the expected result, and the test suite replays it from then on:

```bash
.venv/bin/python -m handtracker.record_clip tests/fixtures/open_then_swipe.mp4 --seconds 8
.venv/bin/python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --save     # writes .json
.venv/bin/python -m handtracker.replay tests/fixtures/open_then_swipe.mp4 --expect   # PASS / FAIL
```

On this Mac's FaceTime camera (30 FPS) the app runs at about 29 FPS with the background capture thread, and about 24 without it (`--no-thread`).

## Layout

```
src/handtracker/
  skeleton.py     landmark names + bone topology
  camera.py       capture (threaded), mirroring, timestamps, black/low-light checks
  detector.py     MediaPipe wrapper (adaptive 1-hand / 2-hand) -> numpy
  filters.py      One Euro filter
  hand.py         Hand model, tracking IDs, smoothing, normalization, history
  features.py     joint angles, finger states, pinch, palm direction, velocity, ML vector
  recorder.py     labelled data capture (static CSV, sequence .npz)
  gestures/       rules, trained-model classifier, debouncer, swipes, engine, event bus
  commands.py     gestures.yaml -> keys / clicks / scroll / shell
  train.py        trains the pose classifier
  renderer.py     rig + HUD drawing
  pipeline.py     detect -> track -> features -> gestures, shared by app/replay/bench
  profiler.py     per-stage timings
  replay.py       run a video through the pipeline, compare with expected JSON
  bench.py        headless benchmark
  record_clip.py  record test clips
  main.py         app loop + CLI
tests/            .venv/bin/python -m pytest
```
