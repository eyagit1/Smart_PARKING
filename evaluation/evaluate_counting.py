"""Counting metrics: count error, MAE, event precision and recall.

Example: python -m evaluation.evaluate_counting --split validation
Uses the scene file configs/scenes/<video_id>.json of each video.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluation.common import DATA, base_parser, load_videos, save_results, settings_from
from src.shared.scene import load_scene
from src.vision.config import PROJECT_ROOT
from src.vision.pipeline import VisionPipeline
from src.vision.video_source import VideoSource

TOLERANCE_SECONDS = 1.0  # fixed before any result was seen
Event = tuple[str, str, float]  # line, type, time


def load_events(path: Path) -> list[Event]:
    """Read annotated events. A file with only a header means: no crossing."""
    if not path.is_file():
        raise FileNotFoundError(f"Event annotation missing: {path}. See docs/DATASET.md, section 4.3.")
    with path.open(newline="", encoding="utf-8-sig") as file:
        events = [(r["line_id"], r["event_type"], float(r["timestamp_seconds"])) for r in csv.DictReader(file)]
    wrong = {e[1] for e in events} - {"entry", "exit"}
    if wrong:
        raise ValueError(f"{path}: unknown event types {sorted(wrong)}")
    return events


def count_matches(truth: Sequence[Event], predicted: Sequence[Event], tolerance: float) -> int:
    """Largest number of one-to-one pairs with the same line, type and close times."""
    if not truth or not predicted:
        return 0
    possible = np.array([
        [t[:2] == p[:2] and abs(t[2] - p[2]) <= tolerance for p in predicted] for t in truth
    ])
    rows, columns = linear_sum_assignment(possible, maximize=True)
    return int(possible[rows, columns].sum())


def compute_metrics(videos: dict[str, tuple[Sequence[Event], Sequence[Event]]]) -> dict[str, object]:
    """Metrics from the annotated and predicted events of each video."""
    details, matches = {}, 0
    for name, (truth, predicted) in videos.items():
        row = {"matched_events": count_matches(truth, predicted, TOLERANCE_SECONDS)}
        for kind, plural in (("entry", "entries"), ("exit", "exits")):
            real, found = (sum(e[1] == kind for e in events) for events in (truth, predicted))
            row |= {f"true_{plural}": real, f"predicted_{plural}": found, f"{plural}_error": abs(real - found)}
        details[name] = row
        matches += row["matched_events"]
    real = sum(len(t) for t, _ in videos.values())
    found = sum(len(p) for _, p in videos.values())
    precision = matches / found if found else None
    recall = matches / real if real else None
    return {
        "videos": details,
        "entries_MAE": float(np.mean([d["entries_error"] for d in details.values()])),
        "exits_MAE": float(np.mean([d["exits_error"] for d in details.values()])),
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": 2 * matches / (real + found) if real + found else None,
        "tolerance_seconds": TOLERANCE_SECONDS,
    }


def main() -> int:
    args = base_parser("Evaluate entry and exit counting.").parse_args()
    try:
        settings = settings_from(args)
        events = {}
        for video in load_videos(args.split):
            truth = load_events(DATA / "annotations" / "counting" / f"{video.video_id}.csv")
            scene = load_scene(PROJECT_ROOT / "configs" / "scenes" / f"{video.video_id}.json")
            unknown = {e[0] for e in truth} - {line.line_id for line in scene.lines}
            if unknown:
                raise ValueError(f"{video.video_id}: annotated lines not in the scene: {sorted(unknown)}")
            with VideoSource(video.path) as source:
                pipeline = VisionPipeline(settings, scene, source.fps)
                predicted = [
                    (e.line_id, e.event_type, e.timestamp_seconds)
                    for frame in source
                    for e in pipeline.process_frame(frame.image, frame.timestamp_seconds).new_events
                ]
            events[video.video_id] = (truth, predicted)
        metrics = compute_metrics(events)
    except (OSError, ValueError) as error:
        print(f"Cannot evaluate: {error}", file=sys.stderr)
        return 1
    for name, value in metrics.items():
        if name == "videos":
            for video_id, row in value.items():
                print(video_id, row)
        else:
            print(f"{name:20}", "not defined" if value is None else round(value, 3))
    print("Saved:", save_results("counting", args.split, settings, pipeline.detector.device, metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
