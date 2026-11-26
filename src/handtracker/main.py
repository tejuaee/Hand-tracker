"""App loop: camera -> detect -> track/smooth -> features -> render."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import cv2

from . import features
from .camera import Camera, CameraError
from .config import Config
from .detector import HandDetector
from .hand import HandTracker
from .renderer import Renderer


def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
    p = argparse.ArgumentParser(description="Real-time hand tracking with a rig overlay.")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--video", help="read from a video file instead of the camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--max-hands", type=int, default=2)
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the image")
    p.add_argument("--no-smoothing", action="store_true", help="start with smoothing off")
    p.add_argument("--model", type=Path, help="path to hand_landmarker.task")
    a = p.parse_args(argv)

    cfg = Config(
        camera_index=a.camera,
        video_path=a.video,
        width=a.width,
        height=a.height,
        max_hands=a.max_hands,
        mirror=not a.no_mirror,
        smoothing=not a.no_smoothing,
    )
    if a.model:
        cfg.model_path = a.model
    return cfg


def run(cfg: Config) -> int:
    try:
        camera = Camera(cfg.camera_index, cfg.width, cfg.height, cfg.mirror, cfg.video_path)
    except CameraError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    try:
        detector = HandDetector(
            cfg.model_path,
            max_hands=cfg.max_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            mirrored_input=cfg.mirror,
        )
    except FileNotFoundError as e:
        camera.release()
        print(f"error: {e}", file=sys.stderr)
        return 1

    tracker = HandTracker(cfg)
    renderer = Renderer(cfg)
    cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
    w, h = camera.resolution
    cv2.resizeWindow(cfg.window_name, w, h)

    fps = 0.0
    last = time.perf_counter()
    try:
        while True:
            item = camera.read()
            if item is None:
                break
            frame, ts = item

            detections = detector.detect(frame, ts)
            hands = tracker.update(detections, ts, camera.mirror)
            for hand in hands:
                renderer.draw_hand(frame, hand, features.compute(hand, cfg))

            now = time.perf_counter()
            dt = now - last
            last = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
            renderer.draw_hud(frame, fps, hands, tracker.smoothing, camera.mirror)

            cv2.imshow(cfg.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("l"):
                renderer.flags.show_indices = not renderer.flags.show_indices
            elif key == ord("b"):
                renderer.flags.show_bbox = not renderer.flags.show_bbox
            elif key == ord("f"):
                renderer.flags.show_features = not renderer.flags.show_features
            elif key == ord("s"):
                tracker.smoothing = not tracker.smoothing
            elif key == ord("m"):
                camera.mirror = not camera.mirror
                detector.mirrored_input = camera.mirror

            # Closing the window with the red button also quits.
            if cv2.getWindowProperty(cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.exit(run(parse_args(argv)))


if __name__ == "__main__":
    main()
