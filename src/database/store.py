"""Save analysis reports in a SQLite file."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.parking.analysis import Report
from src.parking.occupancy import ParkingSession
from src.shared.schemas import VehicleEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    duration_seconds REAL NOT NULL,
    space_ids TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
    event_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('entry', 'exit')),
    line_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_seconds REAL NOT NULL,
    PRIMARY KEY (run_id, event_id)
);
CREATE TABLE IF NOT EXISTS sessions (
    run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
    space_id TEXT NOT NULL,
    track_id INTEGER,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    start_observed INTEGER NOT NULL,
    end_observed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS occupancy (
    run_id INTEGER NOT NULL REFERENCES runs ON DELETE CASCADE,
    timestamp_seconds REAL NOT NULL,
    occupied INTEGER NOT NULL,
    PRIMARY KEY (run_id, timestamp_seconds)
);
"""


@dataclass(frozen=True)
class RunInfo:
    """One saved analysis."""

    run_id: int
    created_at: str
    source: str
    duration_seconds: float


class ReportStore:
    """Read and write reports. One connection per operation, safe with Streamlit."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:  # commit, or roll back after an error
                yield db
        finally:
            db.close()

    def save(self, report: Report) -> int:
        """Save a report and return its number."""
        with self._connect() as db:
            run_id = db.execute(
                "INSERT INTO runs (created_at, source, duration_seconds, space_ids) VALUES (?, ?, ?, ?)",
                (datetime.now().isoformat(sep=" ", timespec="seconds"), report.source,
                 report.duration_seconds, json.dumps(report.space_ids)),
            ).lastrowid
            db.executemany(
                "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(run_id, e.event_id, e.track_id, e.event_type, e.line_id, e.frame_index,
                  e.timestamp_seconds) for e in report.events],
            )
            db.executemany(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(run_id, s.space_id, s.track_id, s.start_seconds, s.end_seconds,
                  s.start_observed, s.end_observed) for s in report.sessions],
            )
            db.executemany("INSERT INTO occupancy VALUES (?, ?, ?)", [(run_id, *s) for s in report.samples])
        return run_id

    def runs(self) -> list[RunInfo]:
        """Saved analyses, newest first."""
        with self._connect() as db:
            return [RunInfo(*row) for row in db.execute(
                "SELECT run_id, created_at, source, duration_seconds FROM runs ORDER BY run_id DESC"
            )]

    def load(self, run_id: int) -> Report:
        """Read a report."""
        with self._connect() as db:
            run = db.execute(
                "SELECT source, space_ids, duration_seconds FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run is None:
                raise KeyError(f"Unknown analysis: {run_id}")
            events = db.execute(
                "SELECT event_id, track_id, event_type, line_id, frame_index, timestamp_seconds "
                "FROM events WHERE run_id = ? ORDER BY timestamp_seconds", (run_id,)).fetchall()
            sessions = db.execute(
                "SELECT space_id, track_id, start_seconds, end_seconds, start_observed, end_observed "
                "FROM sessions WHERE run_id = ? ORDER BY start_seconds", (run_id,)).fetchall()
            samples = db.execute(
                "SELECT timestamp_seconds, occupied FROM occupancy WHERE run_id = ? "
                "ORDER BY timestamp_seconds", (run_id,)).fetchall()
        return Report(
            run[0], tuple(json.loads(run[1])), run[2],
            [VehicleEvent(*row) for row in events],
            [ParkingSession(*row[:4], bool(row[4]), bool(row[5])) for row in sessions],
            samples,
        )
