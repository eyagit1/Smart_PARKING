"""Analyse a complete video: vision engine, occupancy and statistics together."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.parking.occupancy import OccupancyMonitor, OccupancySnapshot, ParkingSession
from src.shared.schemas import FrameResult, VehicleEvent
from src.vision.pipeline import VisionPipeline
from src.vision.video_source import VideoFrame
from src.vision.visualizer import draw_label

FREE_COLOUR = (90, 200, 60)
OCCUPIED_COLOUR = (70, 70, 236)
SAMPLE_SECONDS = 1.0


@dataclass
class Report:
    """Everything kept about one analysed video."""

    source: str
    space_ids: tuple[str, ...] = ()
    duration_seconds: float = 0.0
    events: list[VehicleEvent] = field(default_factory=list)
    sessions: list[ParkingSession] = field(default_factory=list)
    samples: list[tuple[float, int]] = field(default_factory=list)  # time, occupied spaces


def summarise(report: Report) -> dict[str, Any]:
    """Main indicators. Values that cannot be known are ``None``."""
    capacity = len(report.space_ids)
    occupied = [count for _, count in report.samples]
    complete = [s.duration_seconds for s in report.sessions if s.complete]
    return {
        "entries": sum(e.event_type == "entry" for e in report.events),
        "exits": sum(e.event_type == "exit" for e in report.events),
        "capacity": capacity,
        "peak_occupied": max(occupied, default=0),
        "mean_occupancy_rate": float(np.mean(occupied)) / capacity if capacity and occupied else None,
        "sessions": len(report.sessions),
        "complete_sessions": len(complete),
        "mean_duration_seconds": float(np.mean(complete)) if complete else None,
    }


def draw_spaces(image: np.ndarray, monitor: OccupancyMonitor, snapshot: OccupancySnapshot) -> None:
    """Draw spaces on the image: filled when occupied, outlined when free."""
    thickness = max(2, round(image.shape[0] / 400))
    polygons = {s.space_id: np.array(s.polygon, dtype=np.int32) for s in monitor.spaces}
    overlay = image.copy()
    for status in snapshot.spaces:
        if status.occupied:
            cv2.fillPoly(overlay, [polygons[status.space_id]], OCCUPIED_COLOUR)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, dst=image)
    for status in snapshot.spaces:
        polygon = polygons[status.space_id]
        colour = OCCUPIED_COLOUR if status.occupied else FREE_COLOUR
        cv2.polylines(image, [polygon], True, colour, thickness)
        x, y = polygon.mean(axis=0)
        draw_label(image, status.space_id, x, y, colour)


class ParkingAnalysis:
    """Process the frames of one video and build its report."""

    def __init__(self, pipeline: VisionPipeline, monitor: OccupancyMonitor, source: str) -> None:
        self.pipeline = pipeline
        self.monitor = monitor
        self._report = Report(source)

    def process(self, frame: VideoFrame) -> tuple[FrameResult, OccupancySnapshot]:
        """Analyse the next frame."""
        result = self.pipeline.process_frame(frame.image, frame.timestamp_seconds)
        snapshot = self.monitor.update(result)
        report = self._report
        report.space_ids = tuple(space.space_id for space in snapshot.spaces)
        report.duration_seconds = frame.timestamp_seconds
        report.events.extend(result.new_events)
        if not report.samples or frame.timestamp_seconds - report.samples[-1][0] >= SAMPLE_SECONDS:
            report.samples.append((frame.timestamp_seconds, snapshot.occupied))
        return result, snapshot

    def annotate(self, frame: VideoFrame, result: FrameResult, snapshot: OccupancySnapshot) -> np.ndarray:
        """Return the frame with spaces, vehicles, lines and counters."""
        image = frame.image.copy()
        if snapshot.spaces:
            draw_spaces(image, self.monitor, snapshot)
        return self.pipeline.annotate(image, result)

    def report(self) -> Report:
        """Report of the frames processed so far."""
        self._report.sessions = self.monitor.sessions()
        return self._report
