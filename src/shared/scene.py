"""Scene file: counting lines and parking spaces of one camera view.

A new video only needs a new scene file, never a code change. Coordinates are
pixels of ``reference_size`` and are scaled to the size of the video used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.schemas import Point


@dataclass(frozen=True)
class CountingLine:
    """Finite counting line. Crossing it towards ``inside_point`` is an entry."""

    line_id: str
    start: Point
    end: Point
    inside_point: Point

    def __post_init__(self) -> None:
        (x1, y1), (x2, y2), (px, py) = self.start, self.end, self.inside_point
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < 1:
            raise ValueError(f"Line '{self.line_id}': start and end must be different")
        if abs((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) / length < 1:
            raise ValueError(f"Line '{self.line_id}': the inside point must not be on the line")


@dataclass(frozen=True)
class ParkingSpace:
    """Convex polygon around the ground area of one parking space."""

    space_id: str
    polygon: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(f"Space '{self.space_id}' needs at least 3 points")
        points = np.array(self.polygon, dtype=float)
        a, b, c = points, np.roll(points, -1, axis=0), np.roll(points, -2, axis=0)
        ab, bc = b - a, c - b
        turns = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
        x, y = points.T
        area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
        if turns.min() < 0 < turns.max():
            raise ValueError(
                f"Space '{self.space_id}' must be convex: give its corners in order around the edge"
            )
        if area < 1:
            raise ValueError(f"Space '{self.space_id}' has no area")


@dataclass(frozen=True)
class Scene:
    """Configuration of one camera view."""

    reference_size: tuple[int, int]  # width, height
    lines: tuple[CountingLine, ...] = ()
    spaces: tuple[ParkingSpace, ...] = ()

    def __post_init__(self) -> None:
        if min(self.reference_size) <= 0:
            raise ValueError("reference_size must contain positive numbers")
        for kind, ids in (
            ("line", [line.line_id for line in self.lines]),
            ("space", [space.space_id for space in self.spaces]),
        ):
            if len(ids) != len(set(ids)):
                raise ValueError(f"Each {kind} needs a different identifier: {ids}")

    def scaled_to(self, width: int, height: int) -> Scene:
        """Return the same scene in the pixel coordinates of another frame size."""
        ref_width, ref_height = self.reference_size
        if (width, height) == (ref_width, ref_height):
            return self
        if abs(width / height - ref_width / ref_height) > 0.02:
            raise ValueError(
                f"The scene was drawn on a {ref_width}x{ref_height} image and does not fit "
                f"a {width}x{height} video. Configure this camera view again."
            )
        fx, fy = width / ref_width, height / ref_height

        def scale(point: Point) -> Point:
            return point[0] * fx, point[1] * fy

        return Scene(
            (width, height),
            tuple(
                CountingLine(l.line_id, scale(l.start), scale(l.end), scale(l.inside_point))
                for l in self.lines
            ),
            tuple(ParkingSpace(s.space_id, tuple(map(scale, s.polygon))) for s in self.spaces),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_size": list(self.reference_size),
            "lines": [
                {
                    "line_id": l.line_id,
                    "start": list(l.start),
                    "end": list(l.end),
                    "inside_point": list(l.inside_point),
                }
                for l in self.lines
            ],
            "spaces": [
                {"space_id": s.space_id, "polygon": [list(p) for p in s.polygon]}
                for s in self.spaces
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scene:
        def point(value: Any) -> Point:
            x, y = value
            return float(x), float(y)

        try:
            width, height = data["reference_size"]
            return cls(
                (int(width), int(height)),
                tuple(
                    CountingLine(
                        str(l["line_id"]), point(l["start"]), point(l["end"]), point(l["inside_point"])
                    )
                    for l in data.get("lines", [])
                ),
                tuple(
                    ParkingSpace(str(s["space_id"]), tuple(point(p) for p in s["polygon"]))
                    for s in data.get("spaces", [])
                ),
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid scene: missing or malformed field {error}") from error


def load_scene(path: str | Path) -> Scene:
    """Read a scene file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Scene file not found: {path}")
    try:
        return Scene.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:  # includes JSON syntax errors
        raise ValueError(f"{path}: {error}") from error


def save_scene(scene: Scene, path: str | Path) -> None:
    """Write a scene file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scene.to_dict(), indent=2) + "\n", encoding="utf-8")
