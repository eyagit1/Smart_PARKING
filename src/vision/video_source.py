"""Read frames from a video file or a camera."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_FPS = 30.0


@dataclass(frozen=True)
class VideoFrame:
    """One frame, with its 0-based index and time since the first frame."""

    index: int
    timestamp_seconds: float
    image: np.ndarray  # height x width x 3, BGR, uint8


class VideoSource:
    """Iterate over the frames of a video file (path) or camera (integer).

    Use it as a context manager so that the file or camera is always released.
    """

    def __init__(self, source: str | Path | int) -> None:
        self.is_camera = isinstance(source, int)
        if not self.is_camera and not Path(source).is_file():
            raise FileNotFoundError(f"Video file not found: {source}")
        self.source = source
        self._capture = cv2.VideoCapture(source if self.is_camera else str(source))
        if not self._capture.isOpened():
            self._capture.release()
            kind = "camera" if self.is_camera else "video file"
            raise ValueError(f"Cannot open {kind}: {source}")

        fps = self._capture.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 1000:
            logger.warning("Unknown frame rate for %s, assuming %.0f fps", source, DEFAULT_FPS)
            fps = DEFAULT_FPS
        self.fps: float = float(fps)
        # Reported by the container: an estimate, and 0 for cameras.
        self.frame_count: int = max(0, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT)))

    def __iter__(self) -> Iterator[VideoFrame]:
        index = 0
        previous = -1.0
        start: float | None = None
        while True:
            ok, image = self._capture.read()
            if not ok:
                break
            if self.is_camera:
                now = time.perf_counter()
                start = now if start is None else start
                timestamp = now - start
            else:
                # Phones often record at a variable frame rate, so the time stored
                # in the file is more accurate than index / fps.
                stored = self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                start = stored if start is None else start
                timestamp = stored - start
                if timestamp <= previous:
                    timestamp = previous + 1.0 / self.fps if index else 0.0
            previous = timestamp
            yield VideoFrame(index, timestamp, image)
            index += 1

        if index == 0:
            raise ValueError(f"No frame could be read from: {self.source}")
        if not self.is_camera and index < 0.95 * self.frame_count:
            logger.warning(
                "Read %d of about %d frames from %s: the file may be damaged",
                index, self.frame_count, self.source,
            )

    def release(self) -> None:
        """Close the file or camera."""
        self._capture.release()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
