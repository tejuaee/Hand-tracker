"""Draws the hand rig and HUD onto frames (Section 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import skeleton as sk
from .config import Config
from .features import CURLED, EXTENDED, HandFeatures
from .hand import Hand

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

_STATE_GLYPH = {EXTENDED: "+", CURLED: "-"}


@dataclass
class DebugFlags:
    show_indices: bool = False
    show_bbox: bool = False
    show_features: bool = True


class Renderer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.flags = DebugFlags()
        self._joint_color: Dict[int, Tuple[int, int, int]] = {}
        for name, chain in sk.FINGERS.items():
            for idx in chain:
                self._joint_color[idx] = cfg.finger_colors[name]
        for idx in sk.KNUCKLES:
            self._joint_color[idx] = cfg.knuckle_color

    # ---- per hand -------------------------------------------------------

    def draw_hand(self, frame: np.ndarray, hand: Hand, feats: Optional[HandFeatures] = None) -> None:
        h, w = frame.shape[:2]
        px = np.column_stack([hand.image_pts[:, 0] * w, hand.image_pts[:, 1] * h])
        pts = px.round().astype(int)

        # Size everything from the hand's on-screen palm width, so far hands stay readable.
        palm_px = float(np.linalg.norm(px[sk.INDEX_MCP] - px[sk.PINKY_MCP])) or 1.0
        thickness = int(np.clip(palm_px / 18, 2, 10))
        base_radius = np.clip(palm_px / 12, 3, 16)

        for a, b in sk.PALM_BONES:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), self.cfg.palm_color, thickness, cv2.LINE_AA)
        for name, bones in sk.FINGER_BONES.items():
            color = self.cfg.finger_colors[name]
            for a, b in bones:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, thickness, cv2.LINE_AA)

        # Image z is depth relative to the wrist, roughly in x units: negative = closer.
        # Closer joints get drawn slightly bigger. Draw far joints first so near ones sit on top.
        z = hand.image_pts[:, 2]
        for idx in np.argsort(-z):
            r = int(round(base_radius * float(np.clip(1.0 - z[idx] * 4.0, 0.7, 1.6))))
            cv2.circle(frame, tuple(pts[idx]), r, self._joint_color[idx], -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(pts[idx]), r, WHITE, 1, cv2.LINE_AA)

        if self.flags.show_indices:
            for idx, p in enumerate(pts):
                _text(frame, str(idx), (p[0] + 6, p[1] - 6), 0.4)

        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if self.flags.show_bbox:
            cv2.rectangle(frame, (x0 - 10, y0 - 10), (x1 + 10, y1 + 10), WHITE, 1, cv2.LINE_AA)

        lines = [f"#{hand.id} {hand.handedness} {hand.score:.2f}"]
        if feats is not None and self.flags.show_features:
            fingers = " ".join(
                f"{n[0].upper()}{_STATE_GLYPH.get(s, '~')}" for n, s in feats.finger_states.items()
            )
            lines += [
                fingers,
                f"palm: {feats.palm_facing}",
                f"pinch: {feats.pinch['index']:.2f}",
            ]
        wx, wy = pts[sk.WRIST]
        y = min(wy + 28, h - 18 * len(lines))
        for line in lines:
            _text(frame, line, (max(wx - 40, 4), y), 0.5)
            y += 18

    # ---- HUD ------------------------------------------------------------

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        hands: List[Hand],
        smoothing: bool,
        mirror: bool,
        gesture: Optional[str] = None,
    ) -> None:
        rows = [
            f"FPS {fps:5.1f}",
            f"hands {len(hands)}",
            f"gesture {gesture or '-'}",
            f"smooth {'on' if smoothing else 'off'}  mirror {'on' if mirror else 'off'}",
        ]
        y = 24
        for row in rows:
            _text(frame, row, (10, y), 0.6)
            y += 22
        h = frame.shape[0]
        _text(frame, "Q quit  L labels  B box  F features  S smooth  M mirror", (10, h - 12), 0.45)


def _text(frame: np.ndarray, text: str, org: Tuple[int, int], scale: float) -> None:
    org = (int(org[0]), int(org[1]))
    cv2.putText(frame, text, org, FONT, scale, BLACK, 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, WHITE, 1, cv2.LINE_AA)
