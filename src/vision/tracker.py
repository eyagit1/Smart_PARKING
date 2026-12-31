"""Follow vehicles from frame to frame with ByteTrack or BoT-SORT.

Both predict where each vehicle should be (Kalman filter) and match predictions
with the new detections. ByteTrack first matches confident detections, then uses
weak ones to keep vehicles that are partly hidden. BoT-SORT adds compensation of
camera motion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT, BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from src.vision.config import TrackerSettings
from src.vision.detector import Detection


@dataclass(frozen=True)
class Track:
    """One detection with its identity."""

    track_id: int
    detection: Detection


class VehicleTracker:
    """Give a stable ID to each vehicle within one video session."""

    def __init__(self, settings: TrackerSettings, confidence: float, fps: float) -> None:
        """``confidence`` is the detector threshold needed to start a new track."""
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        args = IterableSimpleNamespace(
            track_high_thresh=confidence,
            new_track_thresh=confidence,
            track_low_thresh=settings.low_confidence,
            track_buffer=max(1, round(settings.max_lost_seconds * fps)),
            match_thresh=settings.match_threshold,
            fuse_score=True,
            # Used by BoT-SORT only. Appearance matching is off: it is slower.
            gmc_method="sparseOptFlow",
            proximity_thresh=0.5,
            appearance_thresh=0.8,
            with_reid=False,
            model="auto",
        )
        self._tracker = (BYTETracker if settings.type == "bytetrack" else BOTSORT)(args)

    def update(self, detections: Sequence[Detection], image: np.ndarray) -> list[Track]:
        """Process the next frame. Call it for every frame, even without detections."""
        rows = np.array(
            [[*d.bbox_xyxy, d.confidence, d.class_id] for d in detections], dtype=np.float32
        ).reshape(-1, 6)
        names = {d.class_id: d.class_name for d in detections}
        output = self._tracker.update(Boxes(rows, image.shape[:2]), image)
        # Columns: x1, y1, x2, y2, track id, confidence, class, detection index.
        return [
            Track(int(row[4]), Detection(int(row[6]), names[int(row[6])], float(row[5]),
                                         tuple(float(v) for v in row[:4])))
            for row in output
        ]

    def reset(self) -> None:
        """Forget all vehicles and restart IDs at 1."""
        self._tracker.reset()
