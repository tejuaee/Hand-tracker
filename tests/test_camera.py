import itertools
import time

import numpy as np
import pytest

from handtracker.camera import Camera, ThreadedCamera


class FakeCapture:
    """Serves numbered frames: pixel value = brightness, frame index stored in [0, 0, 0]."""

    def __init__(self, brightness=(120,), n=None, delay=0.0):
        self.brightness = brightness
        self.n = n
        self.delay = delay
        self.i = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 0

    def set(self, prop, value):
        return True

    def release(self):
        self.released = True

    def read(self):
        if self.delay:
            time.sleep(self.delay)
        if self.n is not None and self.i >= self.n:
            return False, None
        b = self.brightness[min(self.i, len(self.brightness) - 1)]
        f = np.full((48, 64, 3), b, dtype=np.uint8)
        f[0, 0, 0] = self.i % 256
        self.i += 1
        return True, f


def test_black_frames_counted_and_reset():
    cam = Camera(capture=FakeCapture(brightness=(0, 0, 0, 120)), mirror=False)
    for _ in range(3):
        cam.read()
    assert cam.black_frames == 3
    cam.read()
    assert cam.black_frames == 0


def test_low_light_flag():
    dim = Camera(capture=FakeCapture(brightness=(20,)), mirror=False)
    bright = Camera(capture=FakeCapture(brightness=(150,)), mirror=False)
    for _ in range(5):
        dim.read()
        bright.read()
    assert dim.low_light
    assert not bright.low_light


def test_timestamps_strictly_increase():
    cam = Camera(capture=FakeCapture(), mirror=False)
    ts = [cam.read()[1] for _ in range(50)]
    assert all(b > a for a, b in itertools.pairwise(ts))


def test_threaded_returns_newest_and_never_repeats():
    cam = ThreadedCamera(capture=FakeCapture(delay=0.002), mirror=False)
    try:
        seen = []
        for _ in range(20):
            frame, ts = cam.read()
            seen.append((int(frame[0, 0, 0]), ts))
            time.sleep(0.01)  # slow consumer: the thread should drop stale frames
        stamps = [t for _, t in seen]
        assert all(b > a for a, b in itertools.pairwise(stamps))
        assert cam.dropped > 0
    finally:
        cam.release()


def test_threaded_ends_cleanly():
    cam = ThreadedCamera(capture=FakeCapture(n=3), mirror=False)
    got = 0
    while cam.read(timeout=1.0) is not None:
        got += 1
    cam.release()
    assert 1 <= got <= 3


def test_threaded_rejects_video_files(tmp_path):
    with pytest.raises(ValueError, match="live cameras"):
        ThreadedCamera(video_path=str(tmp_path / "x.mp4"), capture=FakeCapture())
