"""Webcam / video capture (Section 2)."""

from __future__ import annotations

import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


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
        self._is_file = video_path is not None
        if self._is_file:
            self._cap = cv2.VideoCapture(video_path)
        elif sys.platform == "darwin":
            self._cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        else:
            self._cap = cv2.VideoCapture(index)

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
