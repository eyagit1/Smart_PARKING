"""Occupancy, durations, statistics and database."""

import pytest

from src.database.store import ReportStore
from src.parking.analysis import Report, summarise
from src.parking.occupancy import OccupancyMonitor, OccupancySettings, ParkingSession
from src.shared.scene import ParkingSpace, Scene
from src.shared.schemas import FrameResult, TrackedVehicle, VehicleEvent


def square(name, x):
    return ParkingSpace(name, ((x, 100), (x + 50, 100), (x + 50, 160), (x, 160)))


SCENE = Scene((400, 200), spaces=(square("P1", 0), square("P2", 50), square("P3", 200)))


def car(x, track_id=1, y=160, w=50):
    box = (x, y - 90, x + w, y)
    return TrackedVehicle(track_id, 2, "car", 0.9, box, x + w / 2, y - 45, (x + w / 2, y), (), 0, 0.0)


def play(monitor, plan, step=0.5):
    """``plan`` lists (seconds, vehicles)."""
    snapshots, now = [], 0.0
    for seconds, vehicles in plan:
        for _ in range(round(seconds / step)):
            snapshots.append(monitor.update(FrameResult(0, now, 400, 200, tuple(vehicles), (), 0, 0, 30.0)))
            now += step
    return snapshots


@pytest.fixture
def monitor():
    return OccupancyMonitor(SCENE, OccupancySettings(0.6, 0.4, 2.0, 3.0))


def occupied(snapshot):
    return [s.space_id for s in snapshot.spaces if s.occupied]


def test_first_frame_sets_the_state(monitor):
    first = play(monitor, [(0.5, [car(0)])])[0]
    assert occupied(first) == ["P1"]
    assert (first.total, first.occupied, first.available) == (3, 1, 2)


def test_one_vehicle_takes_one_space(monitor):
    # Covers 60% of P1 and 40% of P2.
    assert monitor.update(FrameResult(0, 0, 400, 200, (car(20),), (), 0, 0, 1.0)).occupied == 1


def test_two_neighbours(monitor):
    assert occupied(play(monitor, [(0.5, [car(0, 1), car(50, 2)])])[0]) == ["P1", "P2"]


def test_passing_vehicle_is_ignored(monitor):
    snapshots = play(monitor, [(2, []), (1, [car(200)]), (3, [])])
    assert not any(s.occupied for s in snapshots)


def test_short_detection_loss_is_ignored(monitor):
    snapshots = play(monitor, [(3, [car(0)]), (2, []), (3, [car(0)])])
    assert all(s.occupied == 1 for s in snapshots)
    assert len(monitor.sessions()) == 1


def test_complete_session_has_the_real_times(monitor):
    play(monitor, [(5, []), (10, [car(0, track_id=8)]), (6, [])])
    session = monitor.sessions()[0]
    assert (session.space_id, session.track_id) == ("P1", 8)
    assert (session.start_seconds, session.end_seconds) == (5, 15)
    assert session.complete


def test_vehicle_present_at_both_ends_is_not_complete(monitor):
    play(monitor, [(5, [car(0)])])
    session = monitor.sessions()[0]
    assert not session.start_observed and not session.end_observed


def test_new_track_id_does_not_split_a_session(monitor):
    play(monitor, [(5, [car(0, 1)]), (5, [car(0, 2)])])
    assert len(monitor.sessions()) == 1


def test_reset(monitor):
    play(monitor, [(5, [car(0)])])
    monitor.reset()
    assert monitor.sessions() == []


REPORT = Report(
    "clip", ("P1", "P2"), 20.0,
    [VehicleEvent("E00001", 1, "entry", "L1", 5, 0.5), VehicleEvent("E00002", 1, "exit", "L1", 90, 9.0)],
    [ParkingSession("P2", None, 0.0, 20.0, False, False), ParkingSession("P1", 1, 2.0, 8.0, True, True)],
    [(0.0, 1), (1.0, 2), (2.0, 1), (3.0, 0)],
)


def test_summary():
    values = summarise(REPORT)
    assert (values["entries"], values["exits"], values["peak_occupied"]) == (1, 1, 2)
    assert values["mean_occupancy_rate"] == 0.5
    assert values["mean_duration_seconds"] == 6  # the incomplete session is left out


def test_summary_of_an_empty_report():
    values = summarise(Report("clip"))
    assert values["mean_occupancy_rate"] is None and values["mean_duration_seconds"] is None


def test_database_round_trip(tmp_path):
    store = ReportStore(tmp_path / "parking.db")
    first, second = store.save(REPORT), store.save(Report("other"))
    assert [r.run_id for r in store.runs()] == [second, first]
    assert ReportStore(tmp_path / "parking.db").load(first) == REPORT
    with pytest.raises(KeyError):
        store.load(99)
