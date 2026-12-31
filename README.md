# Smart Parking Monitoring

Fifth-year semester project (Computer Science, Data Science): Visual Tracking & Intelligent Applications.

The application analyses parking videos to track vehicles, count entries and exits, identify occupied and available spaces, and produce statistics.

**Status:** Phase 3, vehicle detection. Tracking and entry/exit counting are not implemented yet.

## Installation (Windows, PowerShell)

Requires Python 3.11 and about 6 GB of free disk space. An NVIDIA GPU is optional.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Check the environment:

```powershell
python -c "import torch, cv2, ultralytics; print(torch.__version__, cv2.__version__, ultralytics.__version__, 'CUDA:', torch.cuda.is_available())"
```

`CUDA: False` is acceptable: the project then runs on the CPU, more slowly.

## Model weights

Download the official pretrained YOLO11n weights (about 5.4 MB) from the project folder:

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt -OutFile models/yolo11n.pt
```

## Usage

Detect vehicles in a video and export an annotated copy to `outputs/`:

```powershell
python main.py --source data/raw/P01_S01_C01.mp4
```

Useful options: `--device cpu`, `--max-frames 100`, `--output outputs/test.mp4`. Use `--source 0` for a camera and stop with Ctrl+C.

Run the tests:

```powershell
python -m pytest
```

## Structure

| Path | Content | Owner |
|---|---|---|
| `main.py` | Command line demonstration | Student 1 |
| `configs/settings.yaml` | Detection and tracking settings | Student 1 |
| `data/videos.csv` | List of videos with split and filming conditions | Both |
| `data/annotations/` | Evaluation annotations | Both |
| `docs/DATASET.md` | Dataset plan, filming guide, annotation formats | Student 1 |
| `src/vision/` | Detection, tracking, trajectories, entry/exit counting | Student 1 |
| `src/shared/` | Data schemas shared by both parts | Both |
| `src/parking/` (reserved) | Space polygons, occupancy, duration, statistics | Student 2 |
| `src/database/` (reserved) | SQLite storage | Student 2 |
| `src/dashboard/` (reserved) | Streamlit interface and Plotly charts | Student 2 |

Reserved folders are created by their owner.

## Files not stored in Git

Videos, model weights, generated outputs and the virtual environment are excluded. Source videos go in `data/raw/` and model weights in `models/`.

## Branches

- `main`: stable, integrated version
- `feature/vision-tracking`: Student 1
- `feature/parking-dashboard`: Student 2

## Licence note

Ultralytics YOLO is distributed under AGPL-3.0.
