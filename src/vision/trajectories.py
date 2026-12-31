"""Keep a short, bounded history for each tracked vehicle."""

from __future__ import annotations

from collections import Counter, deque

from src.shared.schemas import Point


class _History:
    def __init__(self, max_points: int) -> None:
        self.points: deque[Point] = deque(maxlen=max_points)
        self.classes: Counter[tuple[int, str]] = Counter()
        self.last_seen = 0.0


class TrajectoryStore:
    """Recent positions and most frequent class of each track.

    Memory stays bounded: each track keeps ``max_points`` positions, and tracks not
    seen for ``max_age_seconds`` are deleted.
    """

    def __init__(self, max_points: int, max_age_seconds: float) -> None:
        self.max_points = max_points
        self.max_age_seconds = max_age_seconds
        self._histories: dict[int, _History] = {}

    def update(self, track_id: int, point: Point, vehicle_class: tuple[int, str], now: float) -> None:
        """Add the position of a track in the current frame."""
        history = self._histories.setdefault(track_id, _History(self.max_points))
        history.points.append(point)
        history.classes[vehicle_class] += 1
        history.last_seen = now

    def trajectory(self, track_id: int) -> tuple[Point, ...]:
        """Positions of a track, oldest first."""
        return tuple(self._histories[track_id].points)

    def main_class(self, track_id: int) -> tuple[int, str]:
        """Most frequent class so far, which hides brief car/truck confusions."""
        return self._histories[track_id].classes.most_common(1)[0][0]

    def prune(self, now: float) -> list[int]:
        """Delete old tracks and return their IDs."""
        old = [i for i, h in self._histories.items() if now - h.last_seen > self.max_age_seconds]
        for track_id in old:
            del self._histories[track_id]
        return old

    def clear(self) -> None:
        self._histories.clear()

    def __len__(self) -> int:
        return len(self._histories)
