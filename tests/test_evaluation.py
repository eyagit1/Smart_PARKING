"""Metrics checked on small cases with known answers."""

import numpy as np
import pytest

from evaluation import evaluate_counting, evaluate_detection, evaluate_occupancy, evaluate_tracking
from evaluation.common import FrameTruth, Video, iou_matrix, load_boxes, load_videos
from src.vision.detector import Detection

A, B, FAR = (0, 0, 10, 10), (50, 50, 60, 60), (200, 200, 210, 210)


def truth(*boxes, ignored=(), classes=None):
    n = len(boxes)
    return FrameTruth(np.arange(1, n + 1), np.array(boxes, float).reshape(-1, 4),
                      np.array(classes or [2] * n), np.isin(np.arange(n), ignored))


def found(box, confidence=0.9, class_id=2):
    return Detection(class_id, "car", confidence, box)


def test_iou():
    assert iou_matrix([A], [A, B, (0, 0, 10, 5)])[0] == pytest.approx([1, 0, 0.5])
    assert iou_matrix([], [A]).shape == (0, 1)


def test_perfect_detection():
    m = evaluate_detection.compute_metrics([(truth(A, B), [found(A), found(B)])], 0.25)
    assert (m["precision"], m["recall"], m["f1"]) == (1, 1, 1)
    assert m["vehicle_mAP50_95"] == pytest.approx(1)


def test_missed_false_and_duplicate_detections():
    m = evaluate_detection.compute_metrics([(truth(A, B), [found(A), found(A, 0.8), found(FAR, 0.7)])], 0.25)
    assert (m["true_positives"], m["false_positives"], m["false_negatives"]) == (1, 2, 1)
    assert m["vehicle_mAP50"] == pytest.approx(51 / 101)  # recall stops at 0.5


def test_ignored_vehicles_are_neutral():
    m = evaluate_detection.compute_metrics([(truth(A, B, ignored=[1]), [found(A), found(B)])], 0.25)
    assert (m["true_positives"], m["false_positives"], m["false_negatives"]) == (1, 0, 0)


def test_class_confusion_only_affects_class_metrics():
    m = evaluate_detection.compute_metrics([(truth(A), [found(A, class_id=7)])], 0.25)
    assert m["precision"] == 1 and m["vehicle_mAP50"] == pytest.approx(1) and m["class_mAP50"] == 0


def sequence(ids, frames=10):
    return [(truth(A, B), np.array(ids(i)), np.array([A, B], float)) for i in range(frames)]


def test_perfect_tracking():
    m = evaluate_tracking.compute_metrics({"v": sequence(lambda i: [7, 9])})
    assert (m["HOTA"], m["MOTA"], m["IDF1"]) == pytest.approx((1, 1, 1))
    assert m["id_switches"] == 0


def test_identity_switch():
    m = evaluate_tracking.compute_metrics({"v": sequence(lambda i: [7 if i < 5 else 8, 9])})
    assert m["id_switches"] == 1
    assert m["MOTA"] == pytest.approx(1 - 1 / 20)
    assert m["IDF1"] == pytest.approx(15 / 20)


def test_counting():
    real = [("gate", "entry", 5.0), ("gate", "exit", 20.0), ("gate", "entry", 30.0)]
    predicted = [("gate", "entry", 5.6), ("gate", "entry", 20.0)]
    m = evaluate_counting.compute_metrics({"v": (real, predicted), "empty": ([], [])})
    assert m["event_precision"] == 0.5 and m["event_recall"] == pytest.approx(1 / 3)
    assert (m["entries_MAE"], m["exits_MAE"]) == (0, 0.5)


def test_mot_file(tmp_path):
    gt = tmp_path / "V" / "gt"
    gt.mkdir(parents=True)
    (gt / "labels.txt").write_text("car\ntruck\n")
    (gt / "gt.txt").write_text("1,3,10,20,30,40,1,1,1.0\n2,3,11,20,30,40,0,2,1.0\n")
    loaded = load_boxes(Video("V", tmp_path, 0, 2), tmp_path)
    assert loaded[0].boxes.tolist() == [[10, 20, 40, 60]] and loaded[0].ids.tolist() == [3]
    assert loaded[1].classes.tolist() == [7] and loaded[1].ignored.tolist() == [True]
    assert len(loaded[2].ids) == 0


def test_leakage_is_refused(tmp_path):
    header = "video_id,filename,split,recording_session,annotated_first_frame,annotated_last_frame\n"
    path = tmp_path / "videos.csv"
    path.write_text(header + "A,a.mp4,validation,S1,,\nB,b.mp4,test,S1,,\n")
    with pytest.raises(ValueError, match="leakage"):
        load_videos("test", path)
    path.write_text(header + "A,a.mp4,validation,S1,,\nB,b.mp4,test,S2,,\n")
    assert [v.video_id for v in load_videos("test", path)] == ["B"]


def test_occupancy():
    periods = {"P1": [(0.0, 5.0), (8.0, 9.0)]}
    counts = evaluate_occupancy.compare(periods, 3, {"P1": True, "P2": True})
    counts += evaluate_occupancy.compare(periods, 6, {"P1": False, "P2": False})
    counts += evaluate_occupancy.compare(periods, 8.5, {"P1": False, "P2": False})
    m = evaluate_occupancy.compute_metrics(counts)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert (m["precision"], m["recall"]) == (0.5, 0.5)
