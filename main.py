"""Command line demonstration of the vision engine.

Example: python main.py --source data/raw/P01_S01_C01.mp4
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from src.vision.config import DEFAULT_CONFIG, PROJECT_ROOT, load_detector_settings
from src.vision.detector import VehicleDetector
from src.vision.video_source import VideoSource
from src.vision.visualizer import VideoExporter, draw_detections

logger = logging.getLogger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect vehicles and export an annotated video.")
    parser.add_argument("--source", required=True, help="video file, or camera number such as 0")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings file")
    parser.add_argument("--output", type=Path, help="annotated .mp4 (default: outputs/<name>_detection.mp4)")
    parser.add_argument("--device", help="override the settings: auto, cpu or cuda:0")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1")
    return args


def run(args: argparse.Namespace) -> None:
    source = int(args.source) if args.source.isdigit() else Path(args.source)
    name = f"camera{source}" if isinstance(source, int) else source.stem
    output = args.output or PROJECT_ROOT / "outputs" / f"{name}_detection.mp4"
    if isinstance(source, Path) and output.resolve() == source.resolve():
        raise ValueError("The output file must be different from the source video")

    settings = load_detector_settings(args.config)
    if args.device:
        settings = replace(settings, device=args.device)

    with VideoSource(source) as video, VideoExporter(output, video.fps) as exporter:
        detector = VehicleDetector(settings)
        detector.warm_up()
        per_class: Counter[str] = Counter()
        frames = empty = 0
        inference_seconds = 0.0
        started = time.perf_counter()
        try:
            for frame in video:
                before = time.perf_counter()
                detections = detector.detect(frame.image)
                inference_seconds += time.perf_counter() - before
                per_class.update(d.class_name for d in detections)
                empty += not detections
                exporter.write(draw_detections(frame.image, detections))
                frames += 1
                if frames % 100 == 0:
                    logger.info("%d frames processed", frames)
                if frames == args.max_frames:
                    break
        except KeyboardInterrupt:
            logger.info("Stopped by the user")
        elapsed = time.perf_counter() - started

    if not frames:
        return
    print(f"Device:                 {detector.device}")
    print(f"Frames:                 {frames} ({empty} without any vehicle)")
    print(f"Detections per frame:   {sum(per_class.values()) / frames:.1f}")
    print(f"Detections by class:    {dict(per_class)}  (all frames added up, not unique vehicles)")
    print(f"Detection latency:      {1000 * inference_seconds / frames:.1f} ms per frame")
    print(f"Overall speed:          {frames / elapsed:.1f} FPS, including reading, drawing and export")
    print(f"Annotated video:        {output}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run(parse_args())
    except (OSError, ValueError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
