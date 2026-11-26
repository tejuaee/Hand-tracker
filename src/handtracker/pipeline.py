"""Frame processing shared by the live app, video replay and the benchmark:
detect -> track/smooth -> features -> gestures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import features
from .config import Config
from .detector import HandDetector
from .features import HandFeatures
from .gestures import GestureEngine, GestureEvent
from .hand import Hand, HandTracker
from .profiler import Profiler


@dataclass
class FrameResult:
    timestamp_ms: int
    hands: List[Hand]
    feats: Dict[int, HandFeatures]
    events: List[GestureEvent] = field(default_factory=list)


class Pipeline:
    def __init__(self, cfg: Config, mirrored: bool = True,
                 detector: Optional[HandDetector] = None,
                 engine: Optional[GestureEngine] = None,
                 profiler: Optional[Profiler] = None) -> None:
        self.cfg = cfg
        self.detector = detector or HandDetector(
            cfg.model_path,
            max_hands=cfg.max_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
            mirrored_input=mirrored,
            scan_interval=cfg.second_hand_scan_interval,
        )
        self.tracker = HandTracker(cfg)
        self.engine = engine or GestureEngine(cfg)
        self.profiler = profiler or Profiler()

    def set_mirrored(self, mirrored: bool) -> None:
        self.detector.mirrored_input = mirrored

    def process(self, frame: np.ndarray, timestamp_ms: int) -> FrameResult:
        p = self.profiler
        with p.stage("detect"):
            detections = self.detector.detect(frame, timestamp_ms)
        with p.stage("track"):
            hands = self.tracker.update(detections, timestamp_ms, self.detector.mirrored_input)
        with p.stage("features"):
            feats = {h.id: features.compute(h, self.cfg) for h in hands}
        with p.stage("gestures"):
            events = self.engine.update(hands, feats, timestamp_ms)
        return FrameResult(timestamp_ms, hands, feats, events)

    def close(self) -> None:
        self.detector.close()
