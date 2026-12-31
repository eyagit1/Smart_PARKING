"""Video loading and export."""

import cv2
import numpy as np
import pytest

from src.vision.video_source import VideoSource
from src.vision.visualizer import VideoExporter


@pytest.fixture
def video_path(tmp_path):
    path = tmp_path / "clip.mp4"
    with VideoExporter(path, fps=10) as exporter:
        for index in range(12):
            exporter.write(np.full((120, 160, 3), index * 20, dtype=np.uint8))
    return path


def test_reads_every_frame_in_order(video_path):
    with VideoSource(video_path) as video:
        frames = list(video)
    assert video.fps == pytest.approx(10)
    assert [f.index for f in frames] == list(range(12))
    assert [f.timestamp_seconds for f in frames] == pytest.approx([i / 10 for i in range(12)], abs=0.01)
    assert frames[0].image.shape == (120, 160, 3)
    assert frames[0].image.mean() < frames[-1].image.mean()


def test_missing_file():
    with pytest.raises(FileNotFoundError, match="nothing.mp4"):
        VideoSource("nothing.mp4")


def test_file_that_is_not_a_video(tmp_path):
    path = tmp_path / "fake.mp4"
    path.write_text("not a video")
    with pytest.raises(ValueError, match="Cannot open"):
        VideoSource(path)


class FakeCapture:
    """Capture whose stored times are unusable (always zero)."""

    def __init__(self, frames):
        self.left = frames

    def isOpened(self):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: 20.0, cv2.CAP_PROP_FRAME_COUNT: 3}.get(prop, 0.0)

    def read(self):
        self.left -= 1
        return (True, np.zeros((4, 4, 3), np.uint8)) if self.left >= 0 else (False, None)

    def release(self):
        pass


def test_timestamps_always_increase(monkeypatch, video_path):
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCapture(3))
    times = [f.timestamp_seconds for f in VideoSource(video_path)]
    assert times == pytest.approx([0.0, 0.05, 0.10])


def test_video_without_frames(monkeypatch, video_path):
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCapture(0))
    with pytest.raises(ValueError, match="No frame"):
        list(VideoSource(video_path))


def test_export_rejects_other_formats(tmp_path):
    with pytest.raises(ValueError, match="mp4"):
        VideoExporter(tmp_path / "out.avi", fps=10)


def test_export_rejects_size_change(tmp_path):
    with VideoExporter(tmp_path / "out.mp4", fps=10) as exporter:
        exporter.write(np.zeros((120, 160, 3), np.uint8))
        with pytest.raises(ValueError, match="size changed"):
            exporter.write(np.zeros((60, 80, 3), np.uint8))
