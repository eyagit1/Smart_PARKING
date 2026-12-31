"""Draw results on frames and export annotated videos."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from src.shared.scene import CountingLine
from src.shared.schemas import FrameResult

# BGR colours that stay distinguishable from each other, chosen by track ID.
TRACK_COLOURS = (
    (80, 200, 60), (250, 170, 40), (60, 140, 250), (200, 90, 200),
    (60, 220, 230), (230, 230, 70), (150, 120, 255), (120, 200, 160),
)
LINE_COLOUR = (0, 220, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text_scale(image: np.ndarray) -> float:
    """Text size that stays readable at any resolution."""
    return max(0.4, image.shape[0] / 1080 * 0.8)


def draw_label(image: np.ndarray, text: str, x: float, y: float, colour: tuple[int, int, int]) -> None:
    """Write black text on a coloured background, kept inside the image."""
    scale = text_scale(image)
    thickness = max(1, round(scale * 1.5))
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    left = int(np.clip(x, 0, max(0, image.shape[1] - width)))
    bottom = int(np.clip(y, height + baseline, image.shape[0]))
    cv2.rectangle(image, (left, bottom - height - baseline), (left + width, bottom), colour, -1)
    cv2.putText(image, text, (left, bottom - baseline), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def draw_lines(image: np.ndarray, lines: Sequence[CountingLine]) -> None:
    """Draw counting lines, with an arrow showing the entry direction."""
    thickness = max(2, round(image.shape[0] / 360))
    for line in lines:
        start, end = np.array(line.start), np.array(line.end)
        cv2.line(image, start.astype(int).tolist(), end.astype(int).tolist(), LINE_COLOUR, thickness)
        middle = (start + end) / 2
        along = end - start
        normal = np.array([-along[1], along[0]]) / np.hypot(*along)
        if np.dot(normal, np.array(line.inside_point) - start) < 0:
            normal = -normal
        tip = middle + normal * image.shape[0] * 0.07
        cv2.arrowedLine(image, middle.astype(int).tolist(), tip.astype(int).tolist(),
                        LINE_COLOUR, thickness, tipLength=0.35)
        draw_label(image, line.line_id, start[0], start[1], LINE_COLOUR)


def draw_result(image: np.ndarray, result: FrameResult, lines: Sequence[CountingLine] = ()) -> np.ndarray:
    """Return a copy with boxes, IDs, trajectories, lines, counters and speed."""
    output = image.copy()
    thickness = max(1, round(image.shape[0] / 540))
    draw_lines(output, lines)
    for vehicle in result.tracked_vehicles:
        colour = TRACK_COLOURS[vehicle.track_id % len(TRACK_COLOURS)]
        x1, y1, x2, y2 = (round(v) for v in vehicle.bbox_xyxy)
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, thickness)
        path = np.array(vehicle.trajectory, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(output, [path], False, colour, thickness + 1)
        draw_label(output, f"#{vehicle.track_id} {vehicle.class_name} {vehicle.confidence:.2f}", x1, y1, colour)
    draw_label(
        output,
        f"Entries {result.total_entries}  Exits {result.total_exits}  {result.processing_fps:.0f} FPS",
        0, 0, (255, 255, 255),
    )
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
