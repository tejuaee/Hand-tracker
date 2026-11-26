"""Webcam / video capture (Section 2)."""

from __future__ import annotations

import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


BLACK_FRAME_MEAN = 3.0   # mean pixel value below this counts as a black frame


def _open(index: int) -> cv2.VideoCapture:
    if sys.platform == "darwin":
        return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    return cv2.VideoCapture(index)


def probe_camera(index: int, warmup_s: float = 2.0) -> bool:
    """True if the camera opens and shows a non-black picture within warmup_s.

    Some devices open fine but only ever deliver black frames, e.g. an iPhone
    Continuity Camera that isn't streaming. Cameras also start dark while
    exposure settles, hence the warm-up.
    """
    cap = _open(index)
    try:
        if not cap.isOpened():
            return False
        deadline = time.monotonic() + warmup_s
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.mean() > BLACK_FRAME_MEAN * 3:
                return True
        return False
    finally:
        cap.release()


def find_camera(max_index: int = 4, warmup_s: float = 2.0) -> Optional[int]:
    """First camera index that shows a real picture, or None."""
    for index in range(max_index):
        if probe_camera(index, warmup_s):
            return index
    return None


class Camera:
    """Yields (frame, timestamp_ms) pairs.

    Timestamps are strictly increasing, which MediaPipe's VIDEO mode requires.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = True,
        video_path: Optional[str] = None,
    ) -> None:
        self.mirror = mirror
        self.index = index
        self._is_file = video_path is not None
        self._cap = cv2.VideoCapture(video_path) if self._is_file else _open(index)
        self.black_frames = 0           # consecutive black frames, to warn about a dead camera

        if not self._cap.isOpened():
            if self._is_file:
                raise CameraError(f"Could not open video file: {video_path}")
            raise CameraError(
                f"Could not open camera {index}. Check that a camera is connected and that "
                "this app (Terminal / VS Code) has Camera access in "
                "System Settings > Privacy & Security > Camera."
            )

        if not self._is_file:
            self._set_resolution(width, height)

        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._last_ts = -1
        self._frame_count = 0

    def _set_resolution(self, width: int, height: int) -> None:
        for w, h in ((width, height), (640, 480)):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            if int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == w:
                return

    @property
    def resolution(self) -> Tuple[int, int]:
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read(self) -> Optional[Tuple[np.ndarray, int]]:
        """Returns (BGR frame, timestamp_ms), or None at end of stream or on failure."""
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        # Sample every 4th pixel: plenty to spot a black frame, and cheap.
        self.black_frames = self.black_frames + 1 if frame[::4, ::4].mean() < BLACK_FRAME_MEAN else 0
        if self.mirror:
            frame = cv2.flip(frame, 1)

        if self._is_file:
            # Use video time so playback speed doesn't affect filters or motion features.
            ts = int(self._frame_count * 1000.0 / self._fps)
        else:
            ts = time.monotonic_ns() // 1_000_000
        self._frame_count += 1
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts
        return frame, ts

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
