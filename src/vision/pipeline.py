"""Vision engine: detection, tracking and entry/exit counting in one object."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.shared.scene import Scene
from src.shared.schemas import FrameResult, TrackedVehicle, VehicleEvent
from src.vision.config import DEFAULT_CONFIG, VisionSettings, load_settings
from src.vision.detector import VehicleDetector
from src.vision.line_counter import LineCounter
from src.vision.tracker import VehicleTracker
from src.vision.trajectories import TrajectoryStore
from src.vision.visualizer import draw_result


class VisionPipeline:
    """Process the frames of one video, in order.

    Call :meth:`reset` before starting another video.
    """

    def __init__(
        self,
        settings: VisionSettings,
        scene: Scene | None = None,
        fps: float = 30.0,
        detector: VehicleDetector | None = None,
    ) -> None:
        """``fps`` is the frame rate of the video. ``detector`` can be shared or faked."""
        self.settings = settings
        self._scene = scene
        self.detector = detector or self.create_detector(settings)
        self._tracker = VehicleTracker(settings.tracker, settings.detector.confidence, fps)
        self._trajectories = TrajectoryStore(
            settings.tracker.trajectory_points, settings.tracker.max_lost_seconds * 2
        )
        self.reset()

    @classmethod
    def from_config(
        cls, config: str | Path = DEFAULT_CONFIG, scene: Scene | None = None, fps: float = 30.0
    ) -> VisionPipeline:
        """Create the engine from a settings file."""
        return cls(load_settings(config), scene, fps)

    @staticmethod
    def create_detector(settings: VisionSettings) -> VehicleDetector:
        """Load the detector. It can be reused by several pipelines, one at a time."""
        # ByteTrack needs weak detections too, so the detector must not remove them.
        low = min(settings.detector.confidence, settings.tracker.low_confidence)
        return VehicleDetector(replace(settings.detector, confidence=low))

    @property
    def scene(self) -> Scene | None:
        """Scene in the coordinates of the current video, once a frame was processed."""
        return self._active_scene

    def reset(self) -> None:
        """Start a new video: forget vehicles, IDs, events, counters and frame size."""
        self._tracker.reset()
        self._trajectories.clear()
        self._counter: LineCounter | None = None
        self._active_scene: Scene | None = None
        self._frame_size: tuple[int, int] | None = None
        self._frame_index = 0
        self._last_timestamp = -1.0
        self._seconds_per_frame: float | None = None

    def _start(self, width: int, height: int) -> LineCounter:
        self._frame_size = (width, height)
        self._active_scene = self._scene.scaled_to(width, height) if self._scene else None
        return LineCounter(
            self._active_scene.lines if self._active_scene else (),
            margin_pixels=self.settings.counting.margin_ratio * height,
            confirm_frames=self.settings.counting.confirm_frames,
        )

    def process_frame(self, frame: np.ndarray, timestamp_seconds: float) -> FrameResult:
        """Analyse the next BGR frame. The frame itself is not modified."""
        started = time.perf_counter()
        if timestamp_seconds <= self._last_timestamp:
            raise ValueError("Timestamps must increase. Call reset() before a new video.")
        detections = self.detector.detect(frame)  # also validates the image
        height, width = frame.shape[:2]
        if self._counter is None:
            self._counter = self._start(width, height)
        elif (width, height) != self._frame_size:
            raise ValueError("The frame size changed. Call reset() before a new video.")

        vehicles: list[TrackedVehicle] = []
        events: list[VehicleEvent] = []
        for track in self._tracker.update(detections, frame):
            x1, y1, x2, y2 = track.detection.bbox_xyxy
            anchor = ((x1 + x2) / 2, y2)
            self._trajectories.update(
                track.track_id, anchor,
                (track.detection.class_id, track.detection.class_name), timestamp_seconds,
            )
            events += self._counter.update(track.track_id, anchor, self._frame_index, timestamp_seconds)
            class_id, class_name = self._trajectories.main_class(track.track_id)
            vehicles.append(
                TrackedVehicle(
                    track_id=track.track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=track.detection.confidence,
                    bbox_xyxy=track.detection.bbox_xyxy,
                    center_x=(x1 + x2) / 2,
                    center_y=(y1 + y2) / 2,
                    anchor_point=anchor,
                    trajectory=self._trajectories.trajectory(track.track_id),
                    frame_index=self._frame_index,
                    timestamp_seconds=timestamp_seconds,
                )
            )
        self._counter.forget(self._trajectories.prune(timestamp_seconds))

        elapsed = time.perf_counter() - started
        previous = self._seconds_per_frame
        self._seconds_per_frame = elapsed if previous is None else 0.9 * previous + 0.1 * elapsed
        result = FrameResult(
            frame_index=self._frame_index,
            timestamp_seconds=timestamp_seconds,
            frame_width=width,
            frame_height=height,
            tracked_vehicles=tuple(vehicles),
            new_events=tuple(events),
            total_entries=self._counter.total_entries,
            total_exits=self._counter.total_exits,
            processing_fps=1.0 / self._seconds_per_frame,
        )
        self._frame_index += 1
        self._last_timestamp = timestamp_seconds
        return result

    def annotate(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Return an annotated copy of the frame. The original is unchanged."""
        return draw_result(frame, result, self._active_scene.lines if self._active_scene else ())
