"""Draws the hand rig and HUD onto frames (Section 4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import skeleton as sk
from .config import Config
from .features import CURLED, EXTENDED, HandFeatures
from .hand import Hand

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (96, 96, 240)
GREEN = (140, 220, 120)
DIM = (190, 190, 190)
PANEL = (24, 24, 24)

_STATE_GLYPH = {EXTENDED: "+", CURLED: "-"}


@dataclass
class DebugFlags:
    show_indices: bool = False
    show_bbox: bool = False
    show_features: bool = True
    show_world: bool = False  # 3D side view of the first hand
    show_profile: bool = False  # per-stage timings


class Renderer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.flags = DebugFlags()
        self._joint_color: dict[int, tuple[int, int, int]] = {}
        for name, chain in sk.FINGERS.items():
            for idx in chain:
                self._joint_color[idx] = cfg.finger_colors[name]
        for idx in sk.KNUCKLES:
            self._joint_color[idx] = cfg.knuckle_color

    # ---- per hand -------------------------------------------------------

    def draw_hand(
        self, frame: np.ndarray, hand: Hand, feats: HandFeatures | None = None, pose: str | None = None
    ) -> None:
        h, w = frame.shape[:2]
        px = np.column_stack([hand.image_pts[:, 0] * w, hand.image_pts[:, 1] * h])
        pts = px.round().astype(int)

        # Size everything from the hand's on-screen palm width, so far hands stay readable.
        palm_px = float(np.linalg.norm(px[sk.INDEX_MCP] - px[sk.PINKY_MCP])) or 1.0
        thickness = int(np.clip(palm_px / 40, 1, 4))
        base_radius = np.clip(palm_px / 26, 2, 7)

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
            r = round(base_radius * float(np.clip(1.0 - z[idx] * 4.0, 0.7, 1.6)))
            cv2.circle(frame, tuple(pts[idx]), r, self._joint_color[idx], -1, cv2.LINE_AA)

        if self.flags.show_indices:
            for idx, p in enumerate(pts):
                _text(frame, str(idx), (p[0] + 6, p[1] - 6), 0.4)

        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        if self.flags.show_bbox:
            cv2.rectangle(frame, (x0 - 10, y0 - 10), (x1 + 10, y1 + 10), WHITE, 1, cv2.LINE_AA)

        head = f"{hand.handedness.lower()}"
        if pose:
            head += f"  ·  {pose}"
        lines = [head]
        if feats is not None and self.flags.show_features:
            fingers = " ".join(
                f"{n[0].upper()}{_STATE_GLYPH.get(s, '~')}" for n, s in feats.finger_states.items()
            )
            lines += [fingers, f"{feats.palm_facing}  ·  pinch {feats.pinch['index']:.2f}"]
        wx, wy = pts[sk.WRIST]
        y = min(wy + 26, h - 16 * len(lines) - 36)
        x = max(wx - 40, 8)
        for i, line in enumerate(lines):
            _text(frame, line, (x, y), 0.45, WHITE if i == 0 else DIM)
            y += 16

    # ---- 3D side view ---------------------------------------------------

    def draw_world_view(self, frame: np.ndarray, hand: Hand, t_s: float, size: int = 240) -> None:
        """Inset in the bottom-right corner: the hand's 3D world landmarks, slowly
        turning around the vertical axis so depth is visible."""
        h, w = frame.shape[:2]
        size = min(size, h // 2, w // 3)
        x0, y0 = w - size - 10, h - size - 50
        roi = frame[y0 : y0 + size, x0 : x0 + size]
        roi[:] = (roi * 0.3).astype(roi.dtype)  # darken the background

        pts = hand.world_pts - hand.world_pts.mean(axis=0)
        a = t_s * 0.8  # radians; about one turn per 8 s
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        pts = pts @ rot.T
        scale = size / 0.22  # pixels per metre: a hand is ~0.2 m
        px = (
            np.column_stack([pts[:, 0] * scale + x0 + size / 2, pts[:, 1] * scale + y0 + size / 2])
            .round()
            .astype(int)
        )
        depth = pts[:, 2]

        bones = [(a_, b_, self.cfg.palm_color) for a_, b_ in sk.PALM_BONES]
        for name, fb in sk.FINGER_BONES.items():
            bones += [(a_, b_, self.cfg.finger_colors[name]) for a_, b_ in fb]
        # Painter's algorithm: far bones first.
        for a_, b_, color in sorted(bones, key=lambda b: -(depth[b[0]] + depth[b[1]])):
            cv2.line(frame, tuple(px[a_]), tuple(px[b_]), color, 2, cv2.LINE_AA)
        for idx in np.argsort(-depth):
            cv2.circle(frame, tuple(px[idx]), 3, self._joint_color[idx], -1, cv2.LINE_AA)
        _text(frame, "3D", (x0 + 8, y0 + 18), 0.4, DIM)

    def draw_profile(self, frame: np.ndarray, timings: dict[str, float]) -> None:
        _h, w = frame.shape[:2]
        y = 28
        for k, v in timings.items():
            _text(frame, f"{k:<9}{v:5.1f} ms", (w - 170, y), 0.42, DIM)
            y += 18

    # ---- HUD ------------------------------------------------------------

    def draw_hud(self, frame: np.ndarray, status: HudStatus) -> None:
        h, w = frame.shape[:2]
        hands = f"{status.hands} hand{'' if status.hands == 1 else 's'}"
        head = f"{status.fps:.0f} fps  ·  {status.detect_ms:.1f} ms  ·  {hands}"
        flags = [status.classifier, status.detector_mode]
        flags += [n for n, on in (("smooth", status.smoothing), ("mirror", status.mirror)) if on]
        sub = "  ·  ".join(flags)

        _panel(frame, 12, 12, 12 + 8 * 2 + max(len(head), len(sub)) * 9, 62)
        _text(frame, head, (22, 34), 0.5)
        _text(frame, sub, (22, 54), 0.4, DIM)

        y = 90
        if status.commands_armed:
            cv2.circle(frame, (22, y - 5), 4, RED, -1, cv2.LINE_AA)
            _text(frame, "commands armed", (34, y), 0.45, RED)
            y += 26
        for warning in status.warnings:
            _text(frame, warning, (22, y), 0.5, RED)
            y += 24
        if status.event:
            _text(frame, status.event, (22, y + 8), 0.9, GREEN)
            y += 40
        if status.rec_line:
            _text(frame, status.rec_line, (22, y), 0.5, RED if status.recording else DIM)

        hint = "q quit   l labels   b box   f features   w 3D   p timings   s smooth   m mirror   c commands   n camera   r rec"
        _text(frame, hint, (14, h - 14), 0.38, (150, 150, 150))


@dataclass
class HudStatus:
    fps: float = 0.0
    detect_ms: float = 0.0
    detector_mode: str = "single"
    hands: int = 0
    classifier: str = "rules"
    smoothing: bool = True
    mirror: bool = True
    commands_armed: bool = False
    event: str | None = None
    recording: bool = False
    rec_line: str | None = None
    warnings: list[str] = field(default_factory=list)


def _panel(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.45) -> None:
    """Soft translucent backing so text stays legible without outlines."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    cv2.addWeighted(np.full_like(roi, PANEL), alpha, roi, 1 - alpha, 0, dst=roi)


def _text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    x, y = int(org[0]), int(org[1])
    cv2.putText(frame, text, (x + 1, y + 1), FONT, scale, BLACK, thickness, cv2.LINE_AA)  # soft shadow
    cv2.putText(frame, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
