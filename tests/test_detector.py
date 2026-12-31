"""Detection settings, result conversion and drawing."""

from pathlib import Path

import numpy as np
import pytest
import torch
import ultralytics
from ultralytics.engine.results import Results

from src.vision.config import DetectorSettings, load_detector_settings
from src.vision.detector import Detection, VehicleDetector, resolve_device
from src.vision.visualizer import draw_detections

IMAGE = np.zeros((100, 200, 3), dtype=np.uint8)


class FakeModel:
    """Returns fixed boxes in the real Ultralytics result type."""

    def __init__(self, rows):
        self.rows = rows
        self.options = None

    def predict(self, image, **options):
        self.options = options
        boxes = torch.tensor(self.rows, dtype=torch.float32).reshape(-1, 6)
        return [Results(image, path="", names={2: "car", 7: "truck"}, boxes=boxes)]


def make_detector(rows, **changes):
    settings = DetectorSettings(model="unused.pt", device="cpu", **changes)
    return VehicleDetector(settings, model=FakeModel(rows))


def test_converts_boxes():
    found = make_detector([[10, 20, 60, 80, 0.9, 2], [100, 10, 150, 40, 0.5, 7]]).detect(IMAGE)
    assert [d.class_name for d in found] == ["car", "truck"]
    assert found[0].class_id == 2
    assert found[0].bbox_xyxy == (10, 20, 60, 80)
    assert found[0].confidence == pytest.approx(0.9)


def test_no_detection_gives_empty_list():
    assert make_detector([]).detect(IMAGE) == []


def test_settings_reach_the_model():
    detector = make_detector([], confidence=0.4, iou=0.6, classes=(2,))
    detector.detect(IMAGE)
    options = detector._model.options
    assert (options["conf"], options["iou"], options["classes"]) == (0.4, 0.6, [2])


def test_rejects_invalid_image():
    with pytest.raises(ValueError, match="BGR"):
        make_detector([]).detect(np.zeros((10, 10), np.uint8))


def test_missing_weights():
    with pytest.raises(FileNotFoundError, match="weights"):
        VehicleDetector(DetectorSettings(model="models/missing.pt", device="cpu"))


def test_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda:0")


@pytest.mark.parametrize("bad", [{"confidence": 1.5}, {"iou": -0.1}, {"image_size": 0}, {"classes": ()}])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        DetectorSettings(model="x.pt", **bad)


def test_project_settings_are_valid():
    assert load_detector_settings().classes == (2, 3, 5, 7)


def test_unknown_setting_is_reported(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("detector: {model: x.pt, confidance: 0.3}")
    with pytest.raises(ValueError, match="confidance"):
        load_detector_settings(path)


def test_drawing_keeps_the_original_image():
    detection = Detection(2, "car", 0.9, (0, 0, 60, 80))
    annotated = draw_detections(IMAGE, [detection])
    assert annotated.shape == IMAGE.shape
    assert annotated.any() and not IMAGE.any()


def test_real_model_on_real_photo():
    """Pretrained YOLO finds the bus in the sample photo shipped with Ultralytics."""
    import cv2

    settings = load_detector_settings()
    if not settings.model_path.is_file():
        pytest.skip("model weights not downloaded")
    photo = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    found = VehicleDetector(settings).detect(photo)
    assert "bus" in [d.class_name for d in found]
    assert all(d.class_id in settings.classes for d in found)
