"""All tunable settings in one place."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Colours are BGR (OpenCV order), matched to the reference rig.
DEFAULT_FINGER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "thumb": (185, 218, 255),   # peach
    "index": (160, 64, 128),    # purple
    "middle": (0, 200, 255),    # yellow
    "ring": (60, 220, 60),      # green
    "pinky": (220, 110, 20),    # blue
}


@dataclass
class Config:
    # Camera (Section 2)
    camera_index: int = 0
    video_path: Optional[str] = None      # read from a file instead of the webcam
    width: int = 1280
    height: int = 720
    mirror: bool = True

    # Detection (Section 3)
    model_path: Path = PROJECT_ROOT / "models" / "hand_landmarker.task"
    max_hands: int = 2
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Rendering (Section 4)
    window_name: str = "Hand Tracking"
    finger_colors: Dict[str, Tuple[int, int, int]] = field(
        default_factory=lambda: dict(DEFAULT_FINGER_COLORS)
    )
    palm_color: Tuple[int, int, int] = (150, 150, 150)
    knuckle_color: Tuple[int, int, int] = (48, 48, 235)

    # Smoothing: One Euro filter (Section 5). Image coords are 0..1, world coords are metres,
    # so they move at different speeds and need different beta values.
    smoothing: bool = True
    filter_min_cutoff: float = 1.5
    filter_beta_image: float = 5.0
    filter_beta_world: float = 20.0
    filter_d_cutoff: float = 1.0

    # Tracking (Section 5)
    track_match_distance: float = 0.2     # max wrist jump between frames, in image units
    track_max_missing_ms: int = 300       # forget a hand after this long unseen
    history_length: int = 30              # frames kept per hand for motion features

    # Finger state thresholds in degrees (Section 6)
    finger_extended_max: float = 90.0     # summed MCP+PIP+DIP flexion
    finger_curled_min: float = 160.0
    thumb_extended_max: float = 50.0      # summed MCP+IP flexion
    thumb_curled_min: float = 90.0
