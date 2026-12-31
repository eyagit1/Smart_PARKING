# Interface between the two parts

The vision engine (Student 1) turns images into vehicles and events. The parking application (Student 2) turns these into occupancy, statistics and screens. They only share the classes of `src/shared/`.

```text
VideoSource -> VisionPipeline -> FrameResult -> OccupancyMonitor -> OccupancySnapshot
                                      |                                   |
                                      +----------> ParkingAnalysis <------+
                                                         |
                                             Report -> ReportStore -> interface
```

## Minimal example

```python
from src.shared.scene import load_scene
from src.vision.pipeline import VisionPipeline
from src.vision.video_source import VideoSource

scene = load_scene("configs/scenes/P01_S01_C01.json")
with VideoSource("data/raw/P01_S01_C01.mp4") as video:
    pipeline = VisionPipeline.from_config(scene=scene, fps=video.fps)
    for frame in video:
        result = pipeline.process_frame(frame.image, frame.timestamp_seconds)
        for vehicle in result.tracked_vehicles:
            print(vehicle.track_id, vehicle.anchor_point)
        for event in result.new_events:
            print(event.event_type, event.timestamp_seconds)
        annotated = pipeline.annotate(frame.image, result)
```

Call `pipeline.reset()` before another video. It clears IDs, trajectories, events and counters.

## Example of a `FrameResult`

Illustrative values:

```python
FrameResult(
    frame_index=48, timestamp_seconds=1.92, frame_width=1280, frame_height=720,
    tracked_vehicles=(
        TrackedVehicle(
            track_id=2, class_id=2, class_name="car", confidence=0.81,
            bbox_xyxy=(256.0, 412.0, 446.0, 540.0), center_x=351.0, center_y=476.0,
            anchor_point=(351.0, 540.0), trajectory=((343.0, 540.0), (351.0, 540.0)),
            frame_index=48, timestamp_seconds=1.92,
        ),
    ),
    new_events=(), total_entries=0, total_exits=0, processing_fps=54.0,
)
```

## Rules

| Subject | Rule |
|---|---|
| Boxes | `(x1, y1, x2, y2)` in pixels of the original frame, origin at the top left |
| Anchor | Bottom centre of the box, close to the ground contact |
| Time | Seconds since the first frame, always increasing |
| IDs | Valid for one video. Kept for 2 s after a vehicle disappears (`max_lost_seconds`); afterwards it may get a new ID |
| Hidden vehicles | Absent from `tracked_vehicles` while they are not detected |
| Events | Each one appears in a single `FrameResult`. Its time is that of the crossing, delivered a few frames later |
| Duplicates | Counting the same type again requires crossing back first |
| Images | The original is never modified; `annotate` returns a copy |

**Entries minus exits is not the occupancy.** That would need the number of vehicles at the start and all access points. Occupancy is measured on the spaces themselves.

## Scene file

`configs/scenes/<video name>.json` is written by the Configuration page. It can also be edited by hand:

```json
{
  "reference_size": [1280, 720],
  "lines": [
    {"line_id": "L1", "start": [350, 400], "end": [350, 719], "inside_point": [800, 500]}
  ],
  "spaces": [
    {"space_id": "P1", "polygon": [[420, 230], [625, 230], [625, 335], [420, 335]]}
  ]
}
```

- Coordinates are scaled automatically to a video of the same proportions.
- Crossing towards `inside_point` is an entry.
- A space is a convex polygon with its corners in order, drawn **on the ground**.

## How occupancy works

1. Keep the lower 60% of each vehicle's box as an estimate of the ground it covers.
2. Compute the share of each space covered by it.
3. Give each vehicle to one space at most, starting with the best overlaps above 40%.
4. Change the state of a space only if it lasts 2 s (occupied) or 3 s (free).

Durations belong to the space, not to the track ID, so an ID change does not cut a parking period in two.

## Tests

`python -m pytest` covers video loading, detection, line crossing, tracking, occupancy, database and metrics. The camera was not tested.

## Known limitations

- A vehicle that changes ID exactly on the line may not be counted.
- A vehicle parked across two spaces occupies only one.
- If one vehicle replaces another in under 3 s, both stays are merged.
- Small, distant or strongly hidden vehicles may be missed.
- The camera must not move after the configuration.

## Next steps

1. Film, annotate and evaluate real videos ([DATASET.md](DATASET.md), [EXPERIMENTS.md](EXPERIMENTS.md)).
2. Adjust settings on the validation video only.
3. Both students review all the code before the defence.
