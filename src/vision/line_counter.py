"""Count entries and exits when vehicles cross virtual lines.

For each vehicle and line we remember the last *confirmed* side. An event needs:

1. a path between two positions that cuts the finite segment, not only the
   infinite line it belongs to;
2. a position clearly on the new side: farther than a margin, for several frames.

A vehicle that hesitates on the line therefore counts once at most. A new event of
the same type is only possible after the vehicle has crossed back, so genuine
repeated entries are counted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.shared.scene import CountingLine
from src.shared.schemas import Point, VehicleEvent


def signed_distance(line: CountingLine, point: Point) -> float:
    """Distance to the infinite line in pixels, positive on the inside."""
    (x1, y1), (x2, y2) = line.start, line.end

    def cross(p: Point) -> float:
        return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)

    distance = cross(point) / math.hypot(x2 - x1, y2 - y1)
    return distance if cross(line.inside_point) > 0 else -distance


def crosses_segment(line: CountingLine, before: Point, after: Point) -> bool:
    """True if the path from ``before`` to ``after`` cuts the finite segment.

    The two points must be on opposite sides of the infinite line.
    """
    d1, d2 = signed_distance(line, before), signed_distance(line, after)
    ratio = d1 / (d1 - d2)
    x = before[0] + ratio * (after[0] - before[0])
    y = before[1] + ratio * (after[1] - before[1])
    (x1, y1), (x2, y2) = line.start, line.end
    along = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return 0.0 <= along <= 1.0


@dataclass
class _State:
    confirmed_inside: bool
    last_point: Point
    last_inside: bool
    crossed_segment: bool = False
    crossing_frame: int = 0
    crossing_time: float = 0.0
    frames_beyond_margin: int = 0


class LineCounter:
    """Turn vehicle positions into entry and exit events."""

    def __init__(self, lines: Sequence[CountingLine], margin_pixels: float, confirm_frames: int) -> None:
        self.lines = tuple(lines)
        self.margin_pixels = margin_pixels
        self.confirm_frames = confirm_frames
        self.reset()

    def reset(self) -> None:
        """Forget all vehicles and set the counters to zero."""
        self.total_entries = 0
        self.total_exits = 0
        self._states: dict[tuple[str, int], _State] = {}

    def forget(self, track_ids: Sequence[int]) -> None:
        """Delete the state of tracks that no longer exist."""
        gone = set(track_ids)
        if gone:
            self._states = {k: v for k, v in self._states.items() if k[1] not in gone}

    def update(self, track_id: int, point: Point, frame_index: int, timestamp: float) -> list[VehicleEvent]:
        """Give the new position of a vehicle and get the confirmed crossings."""
        events = []
        for line in self.lines:
            event = self._update_line(line, track_id, point, frame_index, timestamp)
            if event:
                events.append(event)
        return events

    def _update_line(
        self, line: CountingLine, track_id: int, point: Point, frame_index: int, timestamp: float
    ) -> VehicleEvent | None:
        distance = signed_distance(line, point)
        if distance == 0:
            return None  # exactly on the line: wait for the next position
        inside = distance > 0
        key = (line.line_id, track_id)
        state = self._states.get(key)
        if state is None:
            self._states[key] = _State(inside, point, inside)
            return None

        if inside != state.last_inside:
            state.crossed_segment = crosses_segment(line, state.last_point, point)
            state.crossing_frame, state.crossing_time = frame_index, timestamp
            state.frames_beyond_margin = 0
        state.last_point, state.last_inside = point, inside

        if inside == state.confirmed_inside:
            return None
        if abs(distance) < self.margin_pixels:
            state.frames_beyond_margin = 0
            return None
        state.frames_beyond_margin += 1
        if state.frames_beyond_margin < self.confirm_frames:
            return None

        state.confirmed_inside = inside
        state.frames_beyond_margin = 0
        if not state.crossed_segment:
            return None  # went around the end of the line
        if inside:
            self.total_entries += 1
        else:
            self.total_exits += 1
        return VehicleEvent(
            event_id=f"E{self.total_entries + self.total_exits:05d}",
            track_id=track_id,
            event_type="entry" if inside else "exit",
            line_id=line.line_id,
            frame_index=state.crossing_frame,
            timestamp_seconds=state.crossing_time,
        )
