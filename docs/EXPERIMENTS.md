# Experiments

**No result on real video yet.** Fill in this page only with numbers printed by the evaluation scripts. An empty cell means "not measured".

## 1. Checks done on synthetic video

A 34-second clip was generated from a real photo of a bus, moved over a drawn car park. The exact answers are known, so it checks that the software is correct. **It says nothing about accuracy on real car parks, and must not be presented as a project result.**

| Check | Expected | Obtained |
|---|---|---|
| Entries / exits | 2 / 2 | 2 / 2 |
| Event times | 1.92, 15.72, 20.44, 22.52 s | All matched within the 1 s tolerance |
| Vehicle IDs | 2 | 2, no identity switch |
| Occupancy, state checked every second | 68 states | 60 correct (88%) |

The 8 occupancy differences all fall in the seconds after an arrival or a departure. A space changes state only after 2 s (occupied) or 3 s (free), to ignore passing vehicles and brief detection losses. The live display is therefore slightly late, but recorded durations are corrected and start at the real change.

## 2. Protocol for real video

1. Choose settings on the **validation** split only.
2. Compare trackers and models on that split, changing one thing at a time.
3. Freeze `configs/settings.yaml` and commit it.
4. Run the **test** split once, and report the result as it is.

```powershell
python -m evaluation.evaluate_detection --split validation
python -m evaluation.evaluate_tracking --split validation
python -m evaluation.evaluate_counting --split validation
python -m evaluation.evaluate_occupancy --split validation
```

To compare YOLOv8n, download its weights and add `--model models/yolov8n.pt`:

```powershell
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt -OutFile models/yolov8n.pt
```

## 3. Results

### Detection (validation)

| Model | Precision | Recall | F1 | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|
| YOLO11n | | | | | |
| YOLOv8n | | | | | |

### Tracking (validation)

| Tracker | HOTA | MOTA | IDF1 | ID switches | Engine FPS | Latency (ms) |
|---|---|---|---|---|---|---|
| ByteTrack | | | | | | |
| BoT-SORT | | | | | | |

### Final results (test)

| Measure | Value |
|---|---|
| Detection precision / recall / F1 | |
| Detection mAP@50 / mAP@50:95 | |
| HOTA / MOTA / IDF1 / ID switches | |
| Entries: annotated / predicted | |
| Exits: annotated / predicted | |
| Counting MAE, entries / exits | |
| Event precision / recall | |
| Occupancy accuracy / F1 | |
| Hardware | |

### Scenarios

Describe what happened, including failures. Error analysis is part of the grade.

| Scenario | Video | Observation |
|---|---|---|
| Several vehicles | | |
| Partial occlusion | | |
| Shadows or low light | | |
| Another camera angle | | |
| Opposite directions | | |
| Repeated crossings | | |
| Stop on the line | | |

## 4. What the metrics mean

- **Precision:** share of detections that are real vehicles. **Recall:** share of real vehicles found. **F1:** balance of both.
- **mAP@50:** quality over all confidence levels, when a box must overlap the real one by 50%. **mAP@50:95** averages stricter overlaps.
- **MOTA:** penalises misses, false detections and ID switches, and is dominated by detection quality.
- **IDF1:** how long vehicles keep the right identity.
- **HOTA:** balances detection and association.
- **MAE:** average counting error per video.
- **Event precision / recall:** stricter than counts, because a missed entry and a false entry do not cancel out.
