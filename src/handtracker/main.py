"""App loop: camera -> pipeline (detect, track, features, gestures) -> commands -> render."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import cv2

from .camera import Camera, CameraError, find_camera, open_camera
from .commands import BindingError, CommandDispatcher
from .config import Config
from .gestures import GestureEvent
from .pipeline import Pipeline
from .recorder import Recorder
from .renderer import HudStatus, Renderer

EVENT_SHOW_MS = 1200
BLACK_WARN_FRAMES = 45          # about 1.5 s of black frames before warning
MAX_CAMERAS = 4


def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
    p = argparse.ArgumentParser(description="Real-time hand tracking with a rig overlay and gestures.")
    p.add_argument("--camera", type=int, default=None,
                   help="camera index (default: first camera that shows a picture)")
    p.add_argument("--video", help="read from a video file instead of the camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the image")
    p.add_argument("--no-smoothing", action="store_true", help="start with smoothing off")
    p.add_argument("--no-thread", action="store_true",
                   help="capture on the main thread (default: background capture thread)")
    p.add_argument("--profile", action="store_true", help="print per-stage timings on exit")
    p.add_argument("--model", type=Path, help="path to hand_landmarker.task")
    p.add_argument("--classifier", choices=["auto", "rules", "ml"], default="auto",
                   help="pose classifier (auto = trained model if present, else rules)")
    p.add_argument("--gestures", type=Path, help="gesture bindings file (default gestures.yaml)")
    p.add_argument("--commands", action="store_true", help="start with commands armed")
    a = p.parse_args(argv)

    cfg = Config(
        camera_index=a.camera,
        video_path=a.video,
        width=a.width,
        height=a.height,
        max_hands=a.max_hands,
        mirror=not a.no_mirror,
        smoothing=not a.no_smoothing,
        threaded_camera=not a.no_thread,
        profile=a.profile,
        classifier=a.classifier,
        commands_armed=a.commands,
    )
    if a.model:
        cfg.model_path = a.model
    if a.gestures:
        cfg.commands_path = a.gestures
    return cfg


def _pick_camera_index(cfg: Config) -> int:
    if cfg.camera_index is not None or cfg.video_path is not None:
        return cfg.camera_index or 0
    print("[camera] looking for a camera with a picture...")
    index = find_camera()
    if index is None:
        print("[camera] no camera showed a picture; trying camera 0 (press N in the app to switch)")
        return 0
    print(f"[camera] using camera {index}")
    return index


def run(cfg: Config) -> int:
    try:
        dispatcher = CommandDispatcher.from_file(cfg.commands_path, armed=cfg.commands_armed)
    except BindingError as e:
        print(f"error in {cfg.commands_path}: {e}", file=sys.stderr)
        return 1

    try:
        camera = open_camera(_pick_camera_index(cfg), cfg.width, cfg.height, cfg.mirror,
                             cfg.video_path, cfg.threaded_camera)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    try:
        pipeline = Pipeline(cfg, mirrored=cfg.mirror)
    except FileNotFoundError as e:
        camera.release()
        print(f"error: {e}", file=sys.stderr)
        return 1

    tracker, engine, prof = pipeline.tracker, pipeline.engine, pipeline.profiler
    renderer = Renderer(cfg)
    recorder = Recorder(cfg.data_dir, cfg.static_labels, cfg.sequence_labels)
    print(f"[gestures] classifier: {engine.classifier.name}")

    last_event = {"text": None, "until": 0}

    def show_event(ev: GestureEvent) -> None:
        last_event["text"] = f"{ev.name}  ({ev.handedness})"
        last_event["until"] = ev.timestamp_ms + EVENT_SHOW_MS
        print(f"[gestures] {ev.name} hand#{ev.hand_id} {ev.handedness} conf={ev.confidence:.2f}")

    engine.bus.subscribe(show_event)
    engine.bus.subscribe(dispatcher.handle)

    cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
    w, h = camera.resolution
    cv2.resizeWindow(cfg.window_name, w, h)

    status = HudStatus(classifier=engine.classifier.name)
    start = last = time.perf_counter()
    frames = 0
    try:
        while True:
            with prof.stage("camera"):
                item = camera.read()
            if item is None:
                break
            frame, ts = item

            result = pipeline.process(frame, ts)
            hands = result.hands
            recorder.update(hands)

            with prof.stage("render"):
                for hand in hands:
                    renderer.draw_hand(frame, hand, result.feats[hand.id], engine.pose(hand.id))
                if renderer.flags.show_world and hands:
                    renderer.draw_world_view(frame, hands[0], time.perf_counter() - start)
                if renderer.flags.show_profile:
                    renderer.draw_profile(frame, prof.recent())

                now = time.perf_counter()
                dt, last = now - last, now
                if dt > 0:
                    status.fps = 1.0 / dt if status.fps == 0 else 0.9 * status.fps + 0.1 / dt
                status.detect_ms = prof.recent().get("detect", 0.0)
                status.detector_mode = pipeline.detector.mode
                status.hands = len(hands)
                status.smoothing = tracker.smoothing
                status.mirror = camera.mirror
                status.commands_armed = dispatcher.armed
                status.event = last_event["text"] if ts < last_event["until"] else None
                status.recording = recorder.recording
                status.rec_line = _rec_line(recorder)
                status.warnings = _warnings(camera)
                renderer.draw_hud(frame, status)

            with prof.stage("display"):
                cv2.imshow(cfg.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
            frames += 1

            if key in (ord("q"), 27):
                break
            if key == ord("l"):
                renderer.flags.show_indices = not renderer.flags.show_indices
            elif key == ord("b"):
                renderer.flags.show_bbox = not renderer.flags.show_bbox
            elif key == ord("f"):
                renderer.flags.show_features = not renderer.flags.show_features
            elif key == ord("w"):
                renderer.flags.show_world = not renderer.flags.show_world
            elif key == ord("p"):
                renderer.flags.show_profile = not renderer.flags.show_profile
            elif key == ord("s"):
                tracker.smoothing = not tracker.smoothing
            elif key == ord("m"):
                camera.mirror = not camera.mirror
                pipeline.set_mirrored(camera.mirror)
            elif key == ord("c"):
                dispatcher.armed = not dispatcher.armed
                print(f"[commands] {'ARMED' if dispatcher.armed else 'disarmed'}")
            elif key == ord("n") and not camera.is_file:
                camera = _next_camera(camera, cfg)
                w, h = camera.resolution
                cv2.resizeWindow(cfg.window_name, w, h)
            elif key == ord("r"):
                saved = recorder.toggle_recording()
                if not recorder.recording:
                    print(f"[recorder] {recorder.label}: {recorder.session_count} "
                          f"{'frames' if recorder.mode == 'sequence' else 'rows'}"
                          + (f" -> {saved}" if saved else ""))
            elif key == ord("v"):
                recorder.toggle_mode()
            elif ord("0") <= key <= ord("9"):
                recorder.select(key - ord("0"))

            # Closing the window with the red button also quits.
            if cv2.getWindowProperty(cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder.recording:
            recorder.toggle_recording()
        camera.release()
        pipeline.close()
        cv2.destroyAllWindows()
        if cfg.profile and frames:
            elapsed = time.perf_counter() - start
            print(f"\n{frames} frames in {elapsed:.1f}s = {frames / elapsed:.1f} FPS")
            print(prof.report())
    return 0


def _warnings(camera: Camera) -> List[str]:
    out = []
    if camera.black_frames > BLACK_WARN_FRAMES:
        out.append(f"Camera {camera.index} shows a black image. Press N to try the next camera.")
    elif camera.low_light:
        out.append("Low light: tracking may be unreliable.")
    return out


def _next_camera(current: Camera, cfg: Config) -> Camera:
    """Switch to the next camera index that opens, wrapping around."""
    mirror = current.mirror
    current.release()
    for step in range(1, MAX_CAMERAS + 1):
        index = (current.index + step) % MAX_CAMERAS
        try:
            cam = open_camera(index, cfg.width, cfg.height, mirror, threaded=cfg.threaded_camera)
        except CameraError:
            continue
        print(f"[camera] switched to camera {index}")
        return cam
    # Nothing else opened: go back to the original.
    return open_camera(current.index, cfg.width, cfg.height, mirror, threaded=cfg.threaded_camera)


def _rec_line(rec: Recorder) -> str:
    labels = rec.labels[rec.mode]
    choice = f"[{rec.label_index}] {rec.label}"
    if rec.recording:
        return f"REC {rec.mode}: {choice}  {rec.session_count}"
    return f"{rec.mode} label {choice}  (0-{len(labels) - 1}, R to record)"


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.exit(run(parse_args(argv)))


if __name__ == "__main__":
    main()
