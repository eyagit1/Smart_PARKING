"""Tracking metrics with TrackEval: HOTA, MOTA, IDF1 and identity switches.

Compares trackers on the same videos with the same detections settings.
Example: python -m evaluation.evaluate_tracking --split validation
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity

from evaluation.common import (
    FrameTruth, base_parser, iou_matrix, load_boxes, load_videos, save_results, settings_from,
)
from src.vision.pipeline import VisionPipeline
from src.vision.video_source import VideoSource

Frame = tuple[FrameTruth, np.ndarray, np.ndarray]  # annotations, predicted IDs, predicted boxes


def prepare(frames: Sequence[Frame]) -> dict[str, object]:
    """Convert one sequence to the format of TrackEval, without the ignored vehicles."""
    gt_ids, tracker_ids, similarities = [], [], []
    for truth, ids, boxes in frames:
        valid = ~truth.ignored
        ious = iou_matrix(truth.boxes, boxes)
        # A prediction on an ignored vehicle is removed, unless it fits a valid one.
        on_valid = ious[valid].max(axis=0, initial=0) >= 0.5
        on_ignored = ious[~valid].max(axis=0, initial=0) >= 0.5
        keep = on_valid | ~on_ignored
        gt_ids.append(truth.ids[valid])
        tracker_ids.append(np.asarray(ids, dtype=int)[keep])
        similarities.append(ious[valid][:, keep])

    def renumber(per_frame: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
        unique = np.unique(np.concatenate(per_frame)) if per_frame else np.array([], int)
        return [np.searchsorted(unique, ids) for ids in per_frame], len(unique)

    gt, gt_count = renumber(gt_ids)
    predicted, predicted_count = renumber(tracker_ids)
    return {
        "num_timesteps": len(frames),
        "gt_ids": gt,
        "tracker_ids": predicted,
        "similarity_scores": similarities,
        "num_gt_ids": gt_count,
        "num_tracker_ids": predicted_count,
        "num_gt_dets": sum(map(len, gt)),
        "num_tracker_dets": sum(map(len, predicted)),
    }


def compute_metrics(sequences: dict[str, Sequence[Frame]]) -> dict[str, object]:
    """Metrics over all sequences together."""
    data = {name: prepare(frames) for name, frames in sequences.items()}
    combined = {}
    for metric in (HOTA(), CLEAR({"PRINT_CONFIG": False}), Identity({"PRINT_CONFIG": False})):
        combined.update(metric.combine_sequences({n: metric.eval_sequence(d) for n, d in data.items()}))
    return {
        "HOTA": float(np.mean(combined["HOTA"])),
        "DetA": float(np.mean(combined["DetA"])),
        "AssA": float(np.mean(combined["AssA"])),
        "MOTA": float(combined["MOTA"]),
        "IDF1": float(combined["IDF1"]),
        "id_switches": int(combined["IDSW"]),
        "fragmentations": int(combined["Frag"]),
        "annotated_vehicles": sum(int(d["num_gt_ids"]) for d in data.values()),
        "predicted_ids": sum(int(d["num_tracker_ids"]) for d in data.values()),
        "annotated_frames": sum(int(d["num_timesteps"]) for d in data.values()),
    }


def main() -> int:
    parser = base_parser("Evaluate and compare trackers.")
    parser.add_argument("--trackers", nargs="+", choices=("bytetrack", "botsort"), default=["bytetrack", "botsort"])
    args = parser.parse_args()
    try:
        settings = settings_from(args)
        videos = [(v, load_boxes(v)) for v in load_videos(args.split)]
        results = {}
        for tracker in args.trackers:
            sequences, seconds, processed = {}, 0.0, 0
            for video, truth in videos:
                frames = sequences[video.video_id] = []
                with VideoSource(video.path) as source:
                    pipeline = VisionPipeline(
                        replace(settings, tracker=replace(settings.tracker, type=tracker)), fps=source.fps
                    )
                    pipeline.detector.warm_up()
                    for frame in source:  # from the start, as in real use
                        before = time.perf_counter()
                        result = pipeline.process_frame(frame.image, frame.timestamp_seconds)
                        seconds += time.perf_counter() - before
                        processed += 1
                        if frame.index in truth:
                            vehicles = result.tracked_vehicles
                            frames.append((
                                truth[frame.index],
                                np.array([v.track_id for v in vehicles], dtype=int),
                                np.array([v.bbox_xyxy for v in vehicles]).reshape(-1, 4),
                            ))
                        if frame.index >= max(truth):
                            break
            results[tracker] = compute_metrics(sequences) | {
                "latency_ms": 1000 * seconds / processed,
                "engine_fps": processed / seconds,
            }
    except (OSError, ValueError) as error:
        print(f"Cannot evaluate: {error}", file=sys.stderr)
        return 1
    for name in next(iter(results.values())):
        values = [r[name] for r in results.values()]
        print(f"{name:20}", *(f"{v:>12.3f}" if isinstance(v, float) else f"{v:>12}" for v in values))
    print("Columns:", *results)
    print("Saved:", save_results("tracking", args.split, settings, pipeline.detector.device, results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
