from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

POSE, POSE_HOLD, SWIPE, PINCH = "pose", "pose_hold", "swipe", "pinch"


@dataclass(frozen=True)
class GestureEvent:
    name: str                  # e.g. "fist", "fist_hold", "swipe_left", "pinch_down"
    kind: str                  # pose | pose_hold | swipe | pinch
    hand_id: int
    handedness: str
    timestamp_ms: int
    confidence: float = 1.0
    data: Dict[str, Any] = field(default_factory=dict)


Listener = Callable[[GestureEvent], None]


class EventBus:
    """Minimal publish/subscribe. A listener that raises doesn't stop the others."""

    def __init__(self) -> None:
        self._listeners: List[Listener] = []

    def subscribe(self, listener: Listener) -> Listener:
        self._listeners.append(listener)
        return listener

    def unsubscribe(self, listener: Listener) -> None:
        self._listeners.remove(listener)

    def publish(self, event: GestureEvent) -> None:
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as e:  # keep the app loop alive
                print(f"[gestures] listener error on {event.name}: {e!r}")
