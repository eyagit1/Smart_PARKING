"""Detection metrics: precision, recall, F1, mAP@50 and mAP@50:95.

Example: python -m evaluation.evaluate_detection --split validation
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from evaluation.common import (
    COCO_IDS, FrameTruth, base_parser, iou_matrix, load_boxes, load_videos, save_results, settings_from,
)
from src.vision.detector import Detection, VehicleDetector
from src.vision.video_source import VideoSource

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
Frame = tuple[FrameTruth, Sequence[Detection]]


def match_frame(truth: FrameTruth, boxes: np.ndarray, threshold: float) -> np.ndarray:
    """Match boxes sorted by decreasing confidence. 1: correct, 0: false, -1: ignored."""
    outcome = np.zeros(len(boxes), dtype=int)
    ious = iou_matrix(boxes, truth.boxes)
    free = ~truth.ignored
    for i in range(len(boxes)):
        candidates = np.where(free, ious[i], 0.0)
        if len(candidates) and candidates.max() >= threshold:
            free[candidates.argmax()] = False
            outcome[i] = 1
        elif truth.ignored.any() and ious[i][truth.ignored].max() >= 0.5:
            outcome[i] = -1
    return outcome


def average_precision(frames: Sequence[Frame], threshold: float) -> float | None:
    """Area under the precision-recall curve (101-point interpolation, as in COCO)."""
    total = sum(int((~truth.ignored).sum()) for truth, _ in frames)
    if total == 0:
        return None
    scores, outcomes = [], []
    for truth, detections in frames:
        ordered = sorted(detections, key=lambda d: -d.confidence)
        outcomes.append(match_frame(truth, np.array([d.bbox_xyxy for d in ordered]).reshape(-1, 4), threshold))
        scores.append([d.confidence for d in ordered])
    outcome, score = np.concatenate(outcomes), np.concatenate(scores)
    keep = outcome >= 0
    hits = outcome[keep][np.argsort(-score[keep], kind="stable")]
    if not len(hits):
        return 0.0
    recall = np.cumsum(hits) / total
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(precision, 0.0)[index].mean())


def only_class(frames: Sequence[Frame], class_id: int) -> list[Frame]:
    selected = []
    for truth, detections in frames:
        mask = truth.classes == class_id
        selected.append((
            FrameTruth(truth.ids[mask], truth.boxes[mask], truth.classes[mask], truth.ignored[mask]),
            [d for d in detections if d.class_id == class_id],
        ))
    return selected


def compute_metrics(frames: Sequence[Frame], confidence: float) -> dict[str, object]:
    """All metrics. The "vehicle" metrics do not penalise car/truck confusions."""
    correct = false = 0
    for truth, detections in frames:
        kept = sorted((d for d in detections if d.confidence >= confidence), key=lambda d: -d.confidence)
        outcome = match_frame(truth, np.array([d.bbox_xyxy for d in kept]).reshape(-1, 4), 0.5)
        correct += int((outcome == 1).sum())
        false += int((outcome == 0).sum())
    total = sum(int((~truth.ignored).sum()) for truth, _ in frames)
    precision = correct / (correct + false) if correct + false else 0.0
    recall = correct / total if total else 0.0

    def mean_ap(selected: Sequence[Frame]) -> tuple[float, float] | None:
        values = [average_precision(selected, t) for t in IOU_THRESHOLDS]
        return None if values[0] is None else (values[0], float(np.mean(values)))

    per_class = {n: ap for n, i in COCO_IDS.items() if (ap := mean_ap(only_class(frames, i)))}
    vehicle = mean_ap(frames) or (0.0, 0.0)
    return {
        "annotated_frames": len(frames),
        "annotated_vehicles": total,
        "true_positives": correct,
        "false_positives": false,
        "false_negatives": total - correct,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "vehicle_mAP50": vehicle[0],
        "vehicle_mAP50_95": vehicle[1],
        "class_mAP50": float(np.mean([v[0] for v in per_class.values()])) if per_class else 0.0,
        "class_mAP50_95": float(np.mean([v[1] for v in per_class.values()])) if per_class else 0.0,
        "per_class_AP50": {n: v[0] for n, v in per_class.items()},
    }


def main() -> int:
    args = base_parser("Evaluate vehicle detection.").parse_args()
    try:
        settings = settings_from(args)
        videos = [(v, load_boxes(v)) for v in load_videos(args.split)]
        # mAP needs every candidate, including very weak ones.
        detector = VehicleDetector(replace(settings.detector, confidence=0.001))
        frames: list[Frame] = []
        for video, truth in videos:
            with VideoSource(video.path) as source:
                for frame in source:
                    if frame.index in truth:
                        frames.append((truth[frame.index], detector.detect(frame.image)))
                    if frame.index >= max(truth):
                        break
        metrics = compute_metrics(frames, settings.detector.confidence)
    except (OSError, ValueError) as error:
        print(f"Cannot evaluate: {error}", file=sys.stderr)
        return 1
    for name, value in metrics.items():
        print(f"{name:20} {value:.3f}" if isinstance(value, float) else f"{name:20} {value}")
    print("Saved:", save_results("detection", args.split, settings, detector.device, metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
