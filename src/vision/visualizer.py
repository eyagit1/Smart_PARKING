"""Draw results on frames and export annotated videos."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from src.vision.detector import Detection

# BGR colours per COCO class: car, motorcycle, bus, truck.
CLASS_COLOURS = {2: (80, 200, 60), 3: (40, 170, 250), 5: (230, 130, 50), 7: (190, 80, 200)}
DEFAULT_COLOUR = (200, 200, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Return a copy of ``image`` with boxes, class names and confidences."""
    output = image.copy()
    # Scale lines and text so they stay readable at any resolution.
    scale = max(0.4, image.shape[0] / 1080 * 0.7)
    thickness = max(1, round(image.shape[0] / 540))
    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection.bbox_xyxy)
        colour = CLASS_COLOURS.get(detection.class_id, DEFAULT_COLOUR)
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, thickness)

        label = f"{detection.class_name} {detection.confidence:.2f}"
        (width, height), baseline = cv2.getTextSize(label, FONT, scale, 1)
        bottom = max(y1, height + baseline)  # keep the label inside the image
        cv2.rectangle(output, (x1, bottom - height - baseline), (x1 + width, bottom), colour, -1)
        cv2.putText(output, label, (x1, bottom - baseline), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return output


class VideoExporter:
    """Write frames to an MP4 file. The first frame sets the video size."""

    def __init__(self, path: str | Path, fps: float) -> None:
        self.path = Path(path)
        if self.path.suffix.lower() != ".mp4":
            raise ValueError(f"The output video must be an .mp4 file, got: {self.path}")
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None

    def write(self, image: np.ndarray) -> None:
        """Add one BGR frame."""
        size = (image.shape[1], image.shape[0])
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size
            )
            if not writer.isOpened():
                raise OSError(f"Cannot create the output video: {self.path}")
            self._writer, self._size = writer, size
        elif size != self._size:
            raise ValueError(f"Frame size changed from {self._size} to {size}")
        self._writer.write(image)

    def release(self) -> None:
        """Finish the file."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> VideoExporter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
