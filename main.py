"""Command line demonstration of the vision engine.

Example: python main.py --source data/raw/P01_S01_C01.mp4 --scene configs/scenes/P01_S01_C01.json
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, fields, replace
from pathlib import Path

from src.shared.scene import load_scene
from src.shared.schemas import VehicleEvent
from src.vision.config import DEFAULT_CONFIG, PROJECT_ROOT, load_settings
from src.vision.pipeline import VisionPipeline
from src.vision.video_source import VideoSource
from src.vision.visualizer import VideoExporter

logger = logging.getLogger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track vehicles and count entries and exits.")
    parser.add_argument("--source", required=True, help="video file, or camera number such as 0")
    parser.add_argument("--scene", type=Path, help="scene file with the counting lines")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="settings file")
    parser.add_argument("--output", type=Path, help="annotated .mp4 (default: outputs/<name>.mp4)")
    parser.add_argument("--device", help="override the settings: auto, cpu or cuda:0")
    parser.add_argument("--tracker", choices=("bytetrack", "botsort"), help="override the settings")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1")
    return args


def write_events(path: Path, events: Iterable[VehicleEvent]) -> None:
    """Export events to CSV."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [f.name for f in fields(VehicleEvent)])
        writer.writeheader()
        writer.writerows(asdict(event) for event in events)


def run(args: argparse.Namespace) -> None:
    source = int(args.source) if args.source.isdigit() else Path(args.source)
    name = f"camera{source}" if isinstance(source, int) else source.stem
    output = args.output or PROJECT_ROOT / "outputs" / f"{name}.mp4"
    if isinstance(source, Path) and output.resolve() == source.resolve():
        raise ValueError("The output file must be different from the source video")

    settings = load_settings(args.config)
    if args.device:
        settings = replace(settings, detector=replace(settings.detector, device=args.device))
    if args.tracker:
        settings = replace(settings, tracker=replace(settings.tracker, type=args.tracker))
    scene = load_scene(args.scene) if args.scene else None
    if scene is None:
        logger.warning("No --scene given: vehicles are tracked, but entries and exits are not counted")

    events: list[VehicleEvent] = []
    track_ids: set[int] = set()
    engine_seconds, result = 0.0, None
    with VideoSource(source) as video, VideoExporter(output, video.fps) as exporter:
        pipeline = VisionPipeline(settings, scene, video.fps)
        pipeline.detector.warm_up()
        started = time.perf_counter()
        try:
            for frame in video:
                before = time.perf_counter()
                result = pipeline.process_frame(frame.image, frame.timestamp_seconds)
                engine_seconds += time.perf_counter() - before
                exporter.write(pipeline.annotate(frame.image, result))
                track_ids.update(v.track_id for v in result.tracked_vehicles)
                for event in result.new_events:
                    events.append(event)
                    logger.info("%s: vehicle #%d at %.1f s", event.event_type, event.track_id,
                                event.timestamp_seconds)
                if frame.index + 1 == args.max_frames:
                    break
        except KeyboardInterrupt:
            logger.info("Stopped by the user")
        elapsed = time.perf_counter() - started

    if result is None:
        return
    events_path = output.with_name(f"{output.stem}_events.csv")
    write_events(events_path, events)
    frames = result.frame_index + 1
    print(f"Device / tracker:   {pipeline.detector.device} / {settings.tracker.type}")
    print(f"Frames:             {frames}")
    print(f"Track IDs used:     {len(track_ids)}")
    print(f"Entries / exits:    {result.total_entries} / {result.total_exits}")
    print(f"Engine latency:     {1000 * engine_seconds / frames:.1f} ms per frame")
    print(f"Overall speed:      {frames / elapsed:.1f} FPS, including reading, drawing and export")
    print(f"Annotated video:    {output}")
    print(f"Events:             {events_path}")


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
