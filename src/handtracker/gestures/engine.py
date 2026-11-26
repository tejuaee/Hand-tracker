from __future__ import annotations

from typing import Dict, List, Optional

from ..config import Config
from ..features import HandFeatures
from ..hand import Hand
from .base import PoseClassifier
from .debounce import PoseDebouncer
from .events import POSE, POSE_HOLD, SWIPE, EventBus, GestureEvent
from .rules import RuleClassifier
from .swipe import SwipeDetector


def make_classifier(cfg: Config) -> PoseClassifier:
    """Pick the pose classifier from cfg.classifier: rules | ml | auto."""
    if cfg.classifier == "rules":
        return RuleClassifier(cfg)
    if cfg.classifier == "ml" or (cfg.classifier == "auto" and cfg.classifier_path.exists()):
        from .ml import MLClassifier
        try:
            return MLClassifier(cfg.classifier_path, cfg.ml_min_confidence)
        except Exception as e:
            if cfg.classifier == "ml":
                raise
            print(f"[gestures] couldn't load {cfg.classifier_path} ({e}); using rules")
    return RuleClassifier(cfg)


class _HandState:
    def __init__(self, cfg: Config) -> None:
        self.debouncer = PoseDebouncer(cfg.pose_hold_ms, cfg.pose_long_hold_ms, cfg.pose_refire_cooldown_ms)
        self.swipe = SwipeDetector(cfg.swipe_window_ms, cfg.swipe_min_distance,
                                   cfg.swipe_axis_ratio, cfg.swipe_cooldown_ms)
        self.raw: Optional[str] = None
        self.confidence = 0.0
        self.last_seen_ms = 0


class GestureEngine:
    def __init__(self, cfg: Config, classifier: Optional[PoseClassifier] = None,
                 bus: Optional[EventBus] = None) -> None:
        self.cfg = cfg
        self.classifier = classifier or make_classifier(cfg)
        self.bus = bus or EventBus()
        self._states: Dict[int, _HandState] = {}

    def pose(self, hand_id: int) -> Optional[str]:
        """The hand's current debounced pose."""
        st = self._states.get(hand_id)
        return st.debouncer.active if st else None

    def update(self, hands: List[Hand], feats: Dict[int, HandFeatures], timestamp_ms: int) -> List[GestureEvent]:
        events: List[GestureEvent] = []
        for hand in hands:
            st = self._states.setdefault(hand.id, _HandState(self.cfg))
            st.last_seen_ms = timestamp_ms
            pred = self.classifier.classify(hand, feats[hand.id])
            st.raw, st.confidence = (pred if pred else (None, 0.0))

            for kind, label in st.debouncer.update(st.raw, hand.timestamp_ms):
                if kind == "start":
                    events.append(self._event(label, POSE, hand, st.confidence))
                elif kind == "hold":
                    events.append(self._event(f"{label}_hold", POSE_HOLD, hand, st.confidence))

            swipe = st.swipe.update(hand)
            if swipe:
                events.append(self._event(swipe[0], SWIPE, hand, 1.0, {"speed": swipe[1]}))

        # Keep state through brief dropouts (same grace period as the tracker), so a
        # one-frame miss doesn't reset debouncing and re-fire the pose.
        for hid in [hid for hid, st in self._states.items()
                    if timestamp_ms - st.last_seen_ms > self.cfg.track_max_missing_ms]:
            del self._states[hid]

        for ev in events:
            self.bus.publish(ev)
        return events

    @staticmethod
    def _event(name, kind, hand, conf, data=None) -> GestureEvent:
        return GestureEvent(name=name, kind=kind, hand_id=hand.id, handedness=hand.handedness,
                            timestamp_ms=hand.timestamp_ms, confidence=conf, data=data or {})
