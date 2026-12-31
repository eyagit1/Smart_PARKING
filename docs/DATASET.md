# Dataset

**Status:** plan and formats defined. No video has been collected or annotated yet.

## 1. Strategy

The main dataset is a set of parking videos **filmed by the two students**, as the academic specification requires. We use pretrained models, so there is no training set. Videos serve to develop, tune and evaluate.

| Split | Target | Use |
|---|---|---|
| `development` | 2 clips | Building and debugging the code |
| `validation` | 1-2 clips | Choosing thresholds and comparing trackers |
| `test` | 2 clips | Final metrics, computed once settings are frozen |
| `holdout` | 1 clip | Never opened before the defence |

### Preventing data leakage

Consecutive frames are almost identical, so splitting frames of one video between sets would make results look better than they are.

1. A split applies to a whole recording, never to individual frames.
2. All clips from the same `recording_session` (same place, same camera position, same outing) stay in one split.
3. Test clips should come from a different place or camera angle where possible.
4. No setting is changed after looking at test results. If one is, the clip becomes a validation clip and a new test clip is needed.

## 2. Filming guide

### Camera

- Use a tripod or a stable support. The camera must not move, zoom or refocus during a clip.
- Film from a height (first floor or above), at an oblique angle of roughly 30-60 degrees. Avoid a vertical top-down view: the pretrained models have seen few vehicles from directly above.
- Landscape orientation, 1080p, 30 fps, H.264 (on iPhone: Camera > Formats > Most Compatible).
- Keep the entrance **and** some parking spaces in view. Leave room on both sides of the entrance so vehicles are visible before and after crossing the line.
- Record 30-90 seconds per clip, with a few seconds of margin before the first movement.

### Scenarios to cover

One clip can cover several. Asking a friend to drive makes the rare cases possible.

- [ ] One vehicle enters and parks
- [ ] One vehicle leaves a space and exits
- [ ] Several vehicles moving at once
- [ ] Two vehicles moving in opposite directions
- [ ] A vehicle partly hidden by another vehicle, a tree or a post
- [ ] The same vehicle enters, exits, then enters again
- [ ] A vehicle stops on or near the entrance line
- [ ] Parked vehicles that never move
- [ ] Strong shadows
- [ ] Low light or a different time of day
- [ ] A second camera angle or location

### Privacy and permission

- Obtain permission from the owner or manager of the car park, and check the local rules on filming.
- Tell participants they are being filmed and why.
- Faces and number plates are personal data. Blur them in any published video or screenshot.
- Keep raw footage off GitHub and delete it when the project is finished.

## 3. File organisation

```text
data/
├── videos.csv                      # one row per clip: split, conditions, source (in Git)
├── raw/                            # original videos (not in Git)
└── annotations/
    ├── tracking/<video_id>/gt/     # gt.txt and labels.txt (in Git)
    ├── counting/<video_id>.csv     # entry and exit events (in Git)
    └── occupancy/<video_id>.csv    # occupied periods of each space (in Git)
```

Videos stay in `data/raw/` and the split is recorded in `videos.csv`. This avoids large duplicate copies and keeps a single source of truth.

### `data/videos.csv`

| Column | Meaning |
|---|---|
| `video_id` | Short unique name, for example `P01_S01_C01` (place, session, clip) |
| `filename` | File name in `data/raw/` |
| `split` | `development`, `validation`, `test` or `holdout` |
| `recording_session` | Identifier shared by clips from the same outing and camera position |
| `location` | General description, no precise address |
| `recorded_at` | Date and time, `YYYY-MM-DD HH:MM` |
| `lighting` | For example `sunny`, `cloudy`, `shadows`, `low_light` |
| `width`, `height`, `fps`, `duration_seconds` | Read from the file |
| `annotated_first_frame`, `annotated_last_frame` | Boxed range, 0-based and inclusive. Empty if no boxes |
| `source` | `own`, or the name of a public dataset |
| `notes` | Scenarios covered, problems |

For the holdout clip, fill in the row without watching or processing the video.

## 4. Annotation formats

One set of boxes with identities serves both detection and tracking evaluation.

### 4.1 Boxes and identities: MOT format

Exported from CVAT as `MOT 1.1`. One line per vehicle per frame in `gt.txt`:

```text
frame_id, track_id, x, y, w, h, not_ignored, class_id, visibility
```

| Field | Our convention |
|---|---|
| `frame_id` | Starts at **1**. The engine's `frame_index` starts at 0, so `frame_id = frame_index + 1` |
| `track_id` | One number per physical vehicle for the whole clip |
| `x, y, w, h` | Top-left corner, width and height in original pixels |
| `class_id` | Position of the class in `labels.txt`, starting at 1 |

CVAT's documentation gives the column order but not the first frame number or the coordinate convention. **Check them on the first export** by drawing the boxes over the video before annotating more.

### 4.2 Annotation rules

1. Labels: `car`, `motorcycle`, `bus`, `truck`, in that order. Passenger vans count as `car`, goods vans as `truck`.
2. Annotate **every** visible vehicle in the selected range, including parked ones. A missing box would wrongly turn a correct detection into an error.
3. Draw the box around the visible part of the vehicle.
4. Keep the same `track_id` after a temporary occlusion.
5. Mark vehicles as `ignored` if less than about 25% is visible or the box is under about 20 pixels high.
6. Use **Track** mode, not Shape mode. Draw keyframes and let CVAT interpolate, then correct the drift.

Tracking metrics will treat all four classes as one `vehicle` class, so that a car/truck confusion is not counted as a tracking error.

### 4.3 Entry and exit events: CSV

One file per clip, covering its **full** duration:

```csv
video_id,line_id,event_type,timestamp_seconds
```

- `event_type` is `entry` or `exit`.
- `timestamp_seconds` is measured from the start of the clip, when the bottom centre of the vehicle crosses the line.
- `line_id` must match the counting line configured for that clip.
- Write one row per crossing. A vehicle that enters twice gives two `entry` rows.
- A clip with no crossing still needs a file with only the header, to show that it was checked.

Predictions will match a real event of the same type and line within ±1 second. This tolerance is fixed now, before seeing any result.

### 4.4 Occupied spaces: CSV

One row per occupied period, for the full clip:

```csv
space_id,start_seconds,end_seconds
```

`space_id` must match the scene file. Use 0 as the start if the vehicle is already there, and the duration of the clip as the end if it is still there. A vehicle that only drives past is not an occupied period.

### 4.5 Workflow and quality control

1. Create a CVAT task with the four labels and the clip.
2. Annotate 10-20 seconds that contain movement, for at least one validation clip and the two test clips.
3. Export as `MOT 1.1` without images, then copy `gt/` to `data/annotations/tracking/<video_id>/`.
4. Record the annotated range in `videos.csv`.
5. Annotate events for the full clip by watching it at reduced speed.
6. The other student reviews boxes, identity changes and events.

CVAT Online has a free tier but sends the video to an external service. CVAT Community can be installed locally instead. Only upload footage if permission covers it.

## 5. Public datasets

Checked on 31 December 2026. None has been downloaded.

| Dataset | Content | Licence | Role here |
|---|---|---|---|
| [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) | 12,417 images (1280x720), two car parks, sunny, cloudy and rainy. Space coordinates and occupied/vacant labels. 4.6 GB | CC BY 4.0 | Occupancy research (Student 2) |
| [CNRPark+EXT](https://github.com/fabiocarrara/deep-parking) | About 150,000 labelled patches from a 164-space car park (secondary source). Patch archives of 36.6 MB and 449.5 MB | **Not verified**: the official site could not be read | Occupancy research (Student 2). Confirm the licence first |
| [VIRAT](https://viratdata.org/) | Outdoor surveillance video with people and vehicles, tracks on moving objects | Ground video: VIRAT Video Dataset Protection Agreement | Possible extra tracking video |
| [MEVA](https://mevadata.org/) | 328 hours of ground camera video, 516 GB in total | CC BY 4.0 | Possible extra tracking video |

The VIRAT and MEVA home pages do not state which clips show car parks, so clips would have to be selected by hand.

### Advantages and limits

- **Advantages:** varied weather and viewpoints, existing labels, and results that others can compare.
- **Limits:** different cameras from ours, large downloads, licence conditions, and labels that do not match our entry and exit events.
- **PKLot and CNRPark+EXT cannot evaluate tracking.** They contain separate images with occupancy labels. Without consecutive frames and vehicle identities, there is no way to measure identity switches, trajectories or line crossings.

**Decision:** use our own videos as the main dataset. Public video is a fallback for development only. It cannot replace the footage the specification requires.

### References

- Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A. *PKLot - A robust dataset for parking lot classification*. Expert Systems with Applications, 42(11):4937-4949, 2015.
- Amato, G., Carrara, F., Falchi, F., Gennaro, C., Meghini, C., Vairo, C. *Deep learning for decentralized parking lot occupancy detection*. Expert Systems with Applications, 72:327-334, 2017.
- Oh, S. et al. *A Large-scale Benchmark Dataset for Event Recognition in Surveillance Video*. CVPR, 2011.
- Corona, K., Osterdahl, K., Collins, R., Hoogs, A. *MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection*. WACV, 2021.
- CVAT, [MOT format documentation](https://docs.cvat.ai/docs/dataset_management/formats/format-mot/).

## 6. Known limitations

- The dataset will be small, so metrics describe our clips and not all car parks.
- Boxes cover short excerpts because manual annotation is slow.
- Few locations and one season limit the conclusions about generalisation.
