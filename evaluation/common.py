"""Shared code of the evaluation scripts: annotations, matching and results."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import ultralytics

from src.vision.config import DEFAULT_CONFIG, PROJECT_ROOT, VisionSettings, load_settings

DATA = PROJECT_ROOT / "data"
RESULTS = PROJECT_ROOT / "evaluation" / "results"
COCO_IDS = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
SPLITS = ("development", "validation", "test", "holdout")


@dataclass(frozen=True)
class Video:
    """One row of ``data/videos.csv``."""

    video_id: str
    path: Path
    first_frame: int | None
    last_frame: int | None


@dataclass(frozen=True)
class FrameTruth:
    """Annotated vehicles of one frame."""

    ids: np.ndarray
    boxes: np.ndarray  # x1, y1, x2, y2
    classes: np.ndarray  # COCO identifiers
    ignored: np.ndarray  # True: neither required nor counted as an error


def load_videos(split: str, manifest: Path = DATA / "videos.csv") -> list[Video]:
    """Return the videos of a split, after checking that no session is in two splits."""
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    sessions: dict[str, set[str]] = defaultdict(set)
    ids = [row["video_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{manifest}: a video_id is used twice")
    for row in rows:
        if row["split"] not in SPLITS:
            raise ValueError(f"{manifest}: unknown split '{row['split']}' for {row['video_id']}")
        if not row["recording_session"]:
            raise ValueError(f"{manifest}: recording_session is missing for {row['video_id']}")
        sessions[row["recording_session"]].add(row["split"])
    leaks = {name: sorted(splits) for name, splits in sessions.items() if len(splits) > 1}
    if leaks:
        raise ValueError(f"Data leakage, the same session is in several splits: {leaks}")

    def frame(value: str) -> int | None:
        return int(value) if value.strip() else None

    videos = [
        Video(r["video_id"], DATA / "raw" / r["filename"],
              frame(r["annotated_first_frame"]), frame(r["annotated_last_frame"]))
        for r in rows if r["split"] == split
    ]
    if not videos:
        raise ValueError(f"No video with split '{split}' in {manifest}")
    return videos


def load_boxes(video: Video, folder: Path = DATA / "annotations" / "tracking") -> dict[int, FrameTruth]:
    """Read MOT annotations. Keys are 0-based frame indices of the annotated range."""
    if video.first_frame is None or video.last_frame is None:
        raise ValueError(f"{video.video_id}: fill in the annotated frame range in data/videos.csv")
    gt = folder / video.video_id / "gt"
    for name in ("gt.txt", "labels.txt"):
        if not (gt / name).is_file():
            raise FileNotFoundError(f"Annotation missing: {gt / name}. See docs/DATASET.md, section 4.")
    labels = [l.strip() for l in (gt / "labels.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    unknown = set(labels) - set(COCO_IDS)
    if unknown:
        raise ValueError(f"{gt / 'labels.txt'}: unknown labels {sorted(unknown)}")
    rows: dict[int, list[list[float]]] = defaultdict(list)
    for line in (gt / "gt.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            values = [float(v) for v in line.split(",")[:8]]
            rows[int(values[0]) - 1].append(values)  # MOT frames start at 1
    truth = {}
    for index in range(video.first_frame, video.last_frame + 1):
        data = np.array(rows.get(index, []), dtype=float).reshape(-1, 8)
        x, y, w, h = data[:, 2:6].T
        truth[index] = FrameTruth(
            data[:, 1].astype(int),
            np.stack([x, y, x + w, y + h], axis=1),
            np.array([COCO_IDS[labels[int(c) - 1]] for c in data[:, 7]], dtype=int),
            data[:, 6] == 0,
        )
    if not any(len(t.ids) for t in truth.values()):
        raise ValueError(f"{video.video_id}: no annotation in the declared frame range")
    return truth


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every pair of boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.clip(high - low, 0, None), axis=2)
    area_a, area_b = (np.prod(x[:, 2:] - x[:, :2], axis=1) for x in (a, b))
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--split", choices=SPLITS[:3], default="validation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", help="other weights to compare, for example models/yolov8n.pt")
    parser.add_argument("--device", help="auto, cpu or cuda:0")
    return parser


def settings_from(args: argparse.Namespace) -> VisionSettings:
    settings = load_settings(args.config)
    changes = {k: v for k, v in (("model", args.model), ("device", args.device)) if v}
    return replace(settings, detector=replace(settings.detector, **changes))


def save_results(name: str, split: str, settings: VisionSettings, device: str, results: Any) -> Path:
    """Write results with everything needed to reproduce them."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}_{split}_{Path(settings.detector.model).stem}.json"
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "split": split,
        "environment": {
            "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "settings": asdict(settings),
        "results": results,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
