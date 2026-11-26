"""Landmark detection with MediaPipe's HandLandmarker (Section 3).

Returns plain numpy-based objects so the rest of the app never touches
MediaPipe types.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


@dataclass
class DetectedHand:
    image_pts: np.ndarray    # (21, 3): x, y in 0..1 of the frame; z relative depth (smaller = closer)
    world_pts: np.ndarray    # (21, 3): metres, origin near the hand's centre
    handedness: str          # "Left" or "Right": the person's real hand
    score: float


class HandDetector:
    def __init__(
        self,
        model_path: Path,
        max_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        mirrored_input: bool = True,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run scripts/download_model.sh first."
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        # MediaPipe labels handedness assuming a mirrored (selfie) image. If the
        # frame isn't mirrored, its labels come out swapped.
        self.mirrored_input = mirrored_input

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[DetectedHand]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        hands: List[DetectedHand] = []
        for lms, world, handed in zip(
            result.hand_landmarks, result.hand_world_landmarks, result.handedness
        ):
            label = handed[0].category_name
            if not self.mirrored_input:
                label = "Left" if label == "Right" else "Right"
            hands.append(
                DetectedHand(
                    image_pts=np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64),
                    world_pts=np.array([[p.x, p.y, p.z] for p in world], dtype=np.float64),
                    handedness=label,
                    score=float(handed[0].score),
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
