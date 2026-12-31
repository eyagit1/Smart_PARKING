# Smart Parking Monitoring

Fifth-year semester project (Computer Science, Data Science): Visual Tracking & Intelligent Applications.

The application analyses parking videos to:

- detect and track vehicles, with one ID per vehicle during a video;
- count entries and exits across virtual lines;
- show which parking spaces are occupied or free;
- measure parking durations and produce statistics.

A new video needs no code change and no training: lines and spaces are drawn in the interface.

**Status:** all features are implemented and tested on synthetic video. Evaluation on real parking videos is still to be done (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).

## Installation (Windows, PowerShell)

Requires Python 3.11 and about 7 GB of free disk space. An NVIDIA GPU is optional. Run these commands from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt -OutFile models/yolo11n.pt
```

If PyTorch's large download times out, run the `pip install` command again.

## Use the application

```powershell
python -m streamlit run src/dashboard/app.py
```

1. **Source:** choose a video from `data/raw`, import one, or use a camera.
2. **Configuration:** click the 4 ground corners of each space. For the counting line, click its start, its end, then a point inside the car park. Click "Enregistrer".
3. **Analyse:** start the analysis and follow it live. "Arrêter" keeps the results obtained so far.
4. **Statistiques:** charts, tables and CSV export of every saved analysis.

If port 8501 is busy, add `--server.port 8510`.

## Vision engine on the command line

```powershell
python main.py --source data/raw/P01_S01_C01.mp4 --scene configs/scenes/P01_S01_C01.json
```

This writes an annotated video and a CSV of events to `outputs/`. Useful options: `--tracker botsort`, `--device cpu`, `--max-frames 100`.

## Tests and evaluation

```powershell
python -m pytest
python -m evaluation.evaluate_detection --split validation
python -m evaluation.evaluate_tracking --split validation
python -m evaluation.evaluate_counting --split validation
python -m evaluation.evaluate_occupancy --split validation
```

Evaluation needs annotated videos: see [docs/DATASET.md](docs/DATASET.md). Results are saved in `evaluation/results/` with the settings and environment used.

## Structure

| Path | Content | Part |
|---|---|---|
| `src/vision/` | Detection, tracking, trajectories, entry/exit counting | Student 1 |
| `src/shared/` | Data schemas and scene file (lines and spaces) | Both |
| `src/parking/` | Occupancy, parking duration, statistics | Student 2 |
| `src/database/` | SQLite storage | Student 2 |
| `src/dashboard/` | Streamlit interface and Plotly charts | Student 2 |
| `evaluation/` | Reproducible metrics | Both |
| `configs/settings.yaml` | All settings | Both |
| `configs/scenes/` | One JSON file per camera view | Both |
| `data/` | Video list and annotations | Both |
| `main.py` | Command line demonstration | Student 1 |
| `tests/` | Automated tests | Both |

## Documentation

- [Technical report in French](docs/RAPPORT_TECHNIQUE.md)
- [Interface between the two parts](docs/PARTNER_HANDOFF.md)
- [Model comparison](docs/MODEL_COMPARISON.md)
- [Dataset, filming guide and annotation](docs/DATASET.md)
- [Experiments and results](docs/EXPERIMENTS.md)

## Files not stored in Git

Videos, model weights, the database, generated outputs and the virtual environment are excluded. Source videos go in `data/raw/` and model weights in `models/`.

## Branches

- `main`: stable, integrated version
- `feature/vision-tracking`: Student 1
- `feature/parking-dashboard`: Student 2

## Licence note

Ultralytics YOLO is distributed under AGPL-3.0, or a commercial licence.
