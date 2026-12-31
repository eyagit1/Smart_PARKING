"""Decide which parking spaces are occupied, and for how long.

For each frame, vehicles are assigned to spaces by overlap on the ground. The raw
result flickers (missed detections, cars driving past), so a space changes state
only when the new state has lasted for a few seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.shared.scene import ParkingSpace, Scene
from src.shared.schemas import FrameResult, TrackedVehicle


@dataclass(frozen=True)
class OccupancySettings:
    """See the ``occupancy`` section of ``configs/settings.yaml``."""

    footprint_ratio: float = 0.6
    min_overlap: float = 0.4
    occupied_after_seconds: float = 2.0
    free_after_seconds: float = 3.0

    def __post_init__(self) -> None:
        for name in ("footprint_ratio", "min_overlap"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"occupancy.{name} must be between 0 and 1")
        if min(self.occupied_after_seconds, self.free_after_seconds) < 0:
            raise ValueError("occupancy delays must not be negative")


@dataclass(frozen=True)
class SpaceStatus:
    """State of one space. ``since_seconds`` is when this state began."""

    space_id: str
    occupied: bool
    since_seconds: float
    track_id: int | None


@dataclass(frozen=True)
class ParkingSession:
    """One vehicle staying in one space.

    If the vehicle was already there at the first frame, or still there at the last
    one, the real duration is longer than the measured one.
    """

    space_id: str
    track_id: int | None
    start_seconds: float
    end_seconds: float
    start_observed: bool
    end_observed: bool

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def complete(self) -> bool:
        """True when both arrival and departure were seen."""
        return self.start_observed and self.end_observed


@dataclass(frozen=True)
class OccupancySnapshot:
    """State of all spaces at one moment."""

    timestamp_seconds: float
    spaces: tuple[SpaceStatus, ...]

    @property
    def total(self) -> int:
        return len(self.spaces)

    @property
    def occupied(self) -> int:
        return sum(space.occupied for space in self.spaces)

    @property
    def available(self) -> int:
        return self.total - self.occupied


@dataclass
class _State:
    occupied: bool
    since: float
    track_id: int | None
    start_observed: bool
    change_since: float | None = None
    change_track: int | None = None


def ground_overlap(vehicle: TrackedVehicle, space: ParkingSpace, footprint_ratio: float) -> float:
    """Share of the space covered by the lower part of the vehicle's box.

    The upper part of the box is the body of the vehicle, seen in front of the
    ground behind it. Keeping the lower part avoids filling the row behind.
    """
    x1, y1, x2, y2 = vehicle.bbox_xyxy
    top = y2 - footprint_ratio * (y2 - y1)
    footprint = np.array([(x1, top), (x2, top), (x2, y2), (x1, y2)], dtype=np.float32)
    polygon = np.array(space.polygon, dtype=np.float32)
    area, _ = cv2.intersectConvexConvex(footprint, polygon)
    return float(area) / cv2.contourArea(polygon)


class OccupancyMonitor:
    """Follow the state of the parking spaces during one video."""

    def __init__(self, scene: Scene, settings: OccupancySettings = OccupancySettings()) -> None:
        self._scene = scene
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        """Start a new video."""
        self.spaces: tuple[ParkingSpace, ...] = ()
        self._states: dict[str, _State] = {}
        self._finished: list[ParkingSession] = []
        self._now = 0.0

    def assign(self, vehicles: tuple[TrackedVehicle, ...]) -> dict[str, int]:
        """Return the vehicle in each occupied space, best overlaps first.

        A vehicle takes one space at most, so a tall car does not also fill the
        neighbouring space that its box partly covers.
        """
        pairs = sorted(
            (
                (ground_overlap(vehicle, space, self.settings.footprint_ratio), space.space_id, vehicle.track_id)
                for vehicle in vehicles
                for space in self.spaces
            ),
            key=lambda pair: -pair[0],
        )
        result: dict[str, int] = {}
        for overlap, space_id, track_id in pairs:
            if overlap < self.settings.min_overlap:
                break
            if space_id not in result and track_id not in result.values():
                result[space_id] = track_id
        return result

    def update(self, result: FrameResult) -> OccupancySnapshot:
        """Use the vehicles of one frame."""
        self._now = now = result.timestamp_seconds
        first = not self._states
        if first:
            self.spaces = self._scene.scaled_to(result.frame_width, result.frame_height).spaces
        assigned = self.assign(result.tracked_vehicles)
        for space in self.spaces:
            track_id = assigned.get(space.space_id)
            if first:
                self._states[space.space_id] = _State(track_id is not None, now, track_id, False)
            else:
                self._update_space(space.space_id, track_id, now)
        return OccupancySnapshot(
            now,
            tuple(SpaceStatus(i, s.occupied, s.since, s.track_id) for i, s in self._states.items()),
        )

    def _update_space(self, space_id: str, track_id: int | None, now: float) -> None:
        state = self._states[space_id]
        if (track_id is not None) == state.occupied:
            state.change_since = None
            return
        if state.change_since is None:
            state.change_since, state.change_track = now, track_id
        delay = (
            self.settings.free_after_seconds if state.occupied else self.settings.occupied_after_seconds
        )
        if now - state.change_since < delay:
            return
        if state.occupied:
            self._finished.append(self._session(space_id, state, state.change_since, True))
        # The change really happened when it was first seen, not when confirmed.
        self._states[space_id] = _State(not state.occupied, state.change_since, track_id, True)

    @staticmethod
    def _session(space_id: str, state: _State, end: float, end_observed: bool) -> ParkingSession:
        return ParkingSession(space_id, state.track_id, state.since, end, state.start_observed, end_observed)

    def sessions(self) -> list[ParkingSession]:
        """Finished sessions, then vehicles still parked."""
        ongoing = [
            self._session(space_id, state, self._now, False)
            for space_id, state in self._states.items() if state.occupied
        ]
        return self._finished + ongoing
