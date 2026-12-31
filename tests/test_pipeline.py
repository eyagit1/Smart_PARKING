"""Trajectories, scene files and the complete vision pipeline."""

import dataclasses

import numpy as np
import pytest

from src.shared.scene import CountingLine, ParkingSpace, Scene, load_scene, save_scene
from src.vision.config import DetectorSettings, TrackerSettings, VisionSettings
from src.vision.detector import Detection
from src.vision.pipeline import VisionPipeline
from src.vision.trajectories import TrajectoryStore

FRAME = np.zeros((400, 600, 3), dtype=np.uint8)
SCENE = Scene(
    (600, 400),
    (CountingLine("gate", (0, 200), (600, 200), (300, 390)),),
    (ParkingSpace("P1", ((10, 300), (100, 300), (100, 390), (10, 390))),),
)


class FakeDetector:
    """Returns the vehicles planned for each frame. ``None`` means a missed detection."""

    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, image):
        return [
            Detection(2, "car", conf, (x - 40, y - 50, x + 40, y))
            for x, y, conf in (v for v in next(self.frames) if v)
        ]


def run(frames, tracker="bytetrack", scene=SCENE, **options):
    settings = VisionSettings(DetectorSettings(model="x.pt"), TrackerSettings(type=tracker, **options))
    pipeline = VisionPipeline(settings, scene, fps=10, detector=FakeDetector(frames))
    return pipeline, [pipeline.process_frame(FRAME, i / 10) for i in range(len(frames))]


def drive(start, stop, count, x=300, conf=0.9):
    return [[(x, y, conf)] for y in np.linspace(start, stop, count)]


@pytest.mark.parametrize("tracker", ["bytetrack", "botsort"])
def test_one_vehicle_keeps_its_id_and_enters_once(tracker):
    _, results = run(drive(100, 350, 40), tracker)
    assert {v.track_id for r in results for v in r.tracked_vehicles} == {1}
    assert [e.event_type for r in results for e in r.new_events] == ["entry"]
    assert (results[-1].total_entries, results[-1].total_exits) == (1, 0)


def test_two_vehicles_in_opposite_directions():
    frames = [a + b for a, b in zip(drive(100, 350, 40, x=150), drive(350, 100, 40, x=450))]
    _, results = run(frames)
    assert {v.track_id for r in results for v in r.tracked_vehicles} == {1, 2}
    assert (results[-1].total_entries, results[-1].total_exits) == (1, 1)


def test_id_survives_missed_detections():
    frames = drive(100, 350, 40)
    frames[18:24] = [[None]] * 6  # hidden while crossing the line
    _, results = run(frames)
    assert not results[20].tracked_vehicles
    assert {v.track_id for r in results for v in r.tracked_vehicles} == {1}
    assert results[-1].total_entries == 1


def test_weak_detections_extend_a_track_but_do_not_start_one():
    frames = drive(100, 160, 10) + drive(166, 226, 10, conf=0.15)
    _, results = run(frames)
    assert all(len(r.tracked_vehicles) == 1 for r in results)
    _, results = run(drive(100, 160, 10, conf=0.15))
    assert not any(r.tracked_vehicles for r in results)


def test_empty_frames():
    _, results = run([[]] * 5)
    assert all(r.tracked_vehicles == () and r.new_events == () for r in results)


def test_trajectory_is_bounded():
    _, results = run(drive(100, 350, 40), trajectory_points=15)
    vehicle = results[-1].tracked_vehicles[0]
    assert len(vehicle.trajectory) == 15
    assert vehicle.trajectory[-1] == vehicle.anchor_point


def test_result_fields():
    _, results = run(drive(100, 110, 3))
    result = results[-1]
    vehicle = result.tracked_vehicles[0]
    x1, y1, x2, y2 = vehicle.bbox_xyxy
    assert (result.frame_index, result.frame_width, result.frame_height) == (2, 600, 400)
    assert result.timestamp_seconds == vehicle.timestamp_seconds == pytest.approx(0.2)
    assert vehicle.anchor_point == pytest.approx(((x1 + x2) / 2, y2))
    assert vehicle.center_y == pytest.approx((y1 + y2) / 2)
    assert result.processing_fps > 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.total_entries = 5


def test_reset_starts_a_clean_session():
    frames = drive(100, 350, 40)
    pipeline, _ = run(frames)
    pipeline.reset()
    pipeline.detector = FakeDetector(drive(100, 350, 40, x=100))
    second = [pipeline.process_frame(FRAME, i / 10) for i in range(40)]
    assert second[0].frame_index == 0
    assert {v.track_id for r in second for v in r.tracked_vehicles} == {1}
    assert second[0].total_entries == 0 and second[-1].total_entries == 1


def test_wrong_use_is_reported():
    pipeline, _ = run(drive(100, 110, 3))
    with pytest.raises(ValueError, match="reset"):
        pipeline.process_frame(FRAME, 0.0)
    pipeline.detector = FakeDetector([[]])
    with pytest.raises(ValueError, match="size changed"):
        pipeline.process_frame(np.zeros((40, 60, 3), np.uint8), 99.0)


def test_annotation_leaves_the_frame_unchanged():
    pipeline, results = run(drive(100, 110, 3))
    annotated = pipeline.annotate(FRAME, results[-1])
    assert annotated.shape == FRAME.shape and annotated.any() and not FRAME.any()


def test_scene_is_scaled_to_the_video():
    small = Scene((300, 200), (CountingLine("gate", (0, 100), (300, 100), (150, 195)),))
    pipeline, results = run(drive(100, 350, 40), scene=small)
    assert pipeline.scene.lines[0].end == (600, 200)
    assert results[-1].total_entries == 1
    with pytest.raises(ValueError, match="does not fit"):
        small.scaled_to(200, 300)


def test_scene_file_round_trip(tmp_path):
    save_scene(SCENE, tmp_path / "scene.json")
    assert load_scene(tmp_path / "scene.json") == SCENE


@pytest.mark.parametrize("text", ["not json", "{}", '{"reference_size": [10, 10], "lines": [{"line_id": "a"}]}'])
def test_invalid_scene_file(tmp_path, text):
    path = tmp_path / "scene.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="scene.json"):
        load_scene(path)


def test_invalid_spaces():
    with pytest.raises(ValueError, match="convex"):
        ParkingSpace("P", ((0, 0), (10, 10), (10, 0), (0, 10)))
    with pytest.raises(ValueError, match="different identifier"):
        Scene((10, 10), spaces=(ParkingSpace("P", ((0, 0), (9, 0), (9, 9))),) * 2)


def test_old_trajectories_are_deleted():
    store = TrajectoryStore(max_points=5, max_age_seconds=1)
    store.update(1, (0, 0), (2, "car"), now=0)
    store.update(2, (0, 0), (2, "car"), now=2)
    assert store.prune(now=2) == [1]
    assert len(store) == 1


def test_class_is_the_most_frequent_one():
    store = TrajectoryStore(5, 1)
    for name in [(2, "car"), (7, "truck"), (2, "car")]:
        store.update(1, (0, 0), name, 0)
    assert store.main_class(1) == (2, "car")
