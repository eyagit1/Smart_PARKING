"""Occupancy metrics: is each space correctly seen as occupied or free?

Example: python -m evaluation.evaluate_occupancy --split validation
Annotations: data/annotations/occupancy/<video_id>.csv, one row per occupied period,
with the columns space_id,start_seconds,end_seconds.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.common import DATA, base_parser, load_videos, save_results, settings_from
from src.parking.occupancy import OccupancyMonitor, OccupancySettings
from src.shared.scene import load_scene
from src.vision.config import PROJECT_ROOT, read_section
from src.vision.pipeline import VisionPipeline
from src.vision.video_source import VideoSource

Periods = dict[str, list[tuple[float, float]]]
SAMPLE_SECONDS = 1.0


def load_periods(path: Path, space_ids: set[str]) -> Periods:
    """Read the occupied periods of each space."""
    if not path.is_file():
        raise FileNotFoundError(f"Occupancy annotation missing: {path}. See docs/DATASET.md, section 4.4.")
    periods: Periods = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            start, end = float(row["start_seconds"]), float(row["end_seconds"])
            if row["space_id"] not in space_ids:
                raise ValueError(f"{path}: space '{row['space_id']}' is not in the scene file")
            if end < start:
                raise ValueError(f"{path}: a period of '{row['space_id']}' ends before it starts")
            periods[row["space_id"]].append((start, end))
    return periods


def compare(periods: Periods, time: float, predicted: dict[str, bool]) -> Counter[str]:
    """Count correct and wrong states at one moment."""
    result: Counter[str] = Counter()
    for space_id, occupied in predicted.items():
        real = any(start <= time <= end for start, end in periods.get(space_id, []))
        result[("true" if occupied == real else "false") + ("_occupied" if occupied else "_free")] += 1
    return result


def compute_metrics(counts: Counter[str]) -> dict[str, float | int | None]:
    """"Occupied" is the positive class."""
    tp, fp, tn, fn = (counts[k] for k in ("true_occupied", "false_occupied", "true_free", "false_free"))
    total = tp + fp + tn + fn
    return {
        "checked_states": total,
        "true_occupied": tp, "false_occupied": fp, "true_free": tn, "false_free": fn,
        "accuracy": (tp + tn) / total if total else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def main() -> int:
    args = base_parser("Evaluate parking space occupancy.").parse_args()
    try:
        settings = settings_from(args)
        counts: Counter[str] = Counter()
        for video in load_videos(args.split):
            scene = load_scene(PROJECT_ROOT / "configs" / "scenes" / f"{video.video_id}.json")
            periods = load_periods(
                DATA / "annotations" / "occupancy" / f"{video.video_id}.csv", {s.space_id for s in scene.spaces}
            )
            monitor = OccupancyMonitor(scene, read_section(args.config, "occupancy", OccupancySettings))
            with VideoSource(video.path) as source:
                pipeline = VisionPipeline(settings, scene, source.fps)
                next_sample = 0.0
                for frame in source:
                    now = frame.timestamp_seconds
                    snapshot = monitor.update(pipeline.process_frame(frame.image, now))
                    if now >= next_sample:
                        counts += compare(periods, now, {s.space_id: s.occupied for s in snapshot.spaces})
                        next_sample += SAMPLE_SECONDS
        metrics = compute_metrics(counts)
    except (OSError, ValueError) as error:
        print(f"Cannot evaluate: {error}", file=sys.stderr)
        return 1
    for name, value in metrics.items():
        print(f"{name:20}", "not defined" if value is None else round(value, 3))
    print("Saved:", save_results("occupancy", args.split, settings, pipeline.detector.device, metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
