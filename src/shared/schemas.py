"""Data exchanged between the vision engine and the parking application.

Conventions
-----------
* Coordinates are pixels of the original frame. The origin is the top-left
  corner, x goes right and y goes down.
* Boxes are ``(x1, y1, x2, y2)``: top-left and bottom-right corners.
* Times are seconds since the first frame of the video, not clock times.
* Track IDs are valid for one video session. They are not permanent vehicle
  identities: a vehicle that disappears for too long may return with a new ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float]
EventType = Literal["entry", "exit"]


@dataclass(frozen=True)
class TrackedVehicle:
    """One vehicle visible in the current frame."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_x: float
    center_y: float
    anchor_point: Point  # bottom centre of the box, close to the ground contact
    trajectory: tuple[Point, ...]  # recent anchor points, oldest first
    frame_index: int
    timestamp_seconds: float


@dataclass(frozen=True)
class VehicleEvent:
    """One confirmed crossing of a counting line.

    ``frame_index`` and ``timestamp_seconds`` give the moment of the crossing.
    The event is delivered a few frames later, once the crossing is confirmed.
    """

    event_id: str
    track_id: int
    event_type: EventType
    line_id: str
    frame_index: int
    timestamp_seconds: float


@dataclass(frozen=True)
class FrameResult:
    """Everything the vision engine knows after one frame."""

    frame_index: int
    timestamp_seconds: float
    frame_width: int
    frame_height: int
    tracked_vehicles: tuple[TrackedVehicle, ...]
    new_events: tuple[VehicleEvent, ...]  # each event appears in one FrameResult only
    total_entries: int
    total_exits: int
    processing_fps: float
