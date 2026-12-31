"""Load and validate the vision engine settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "settings.yaml"

T = TypeVar("T")


@dataclass(frozen=True)
class DetectorSettings:
    """Vehicle detection settings. See ``configs/settings.yaml``."""

    model: str
    device: str = "auto"
    image_size: int = 640
    confidence: float = 0.25
    iou: float = 0.7
    agnostic_nms: bool = True
    classes: tuple[int, ...] = (2, 3, 5, 7)

    def __post_init__(self) -> None:
        for name in ("confidence", "iou"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"detector.{name} must be between 0 and 1, got {value}")
        if self.image_size <= 0:
            raise ValueError(f"detector.image_size must be positive, got {self.image_size}")
        if not self.classes:
            raise ValueError("detector.classes must contain at least one class")

    @property
    def model_path(self) -> Path:
        """Model path; relative paths start from the project folder."""
        path = Path(self.model)
        return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class TrackerSettings:
    """Tracking settings."""

    type: str = "bytetrack"
    low_confidence: float = 0.1
    match_threshold: float = 0.8
    max_lost_seconds: float = 2.0
    trajectory_points: int = 60

    def __post_init__(self) -> None:
        if self.type not in ("bytetrack", "botsort"):
            raise ValueError(f"tracker.type must be 'bytetrack' or 'botsort', got '{self.type}'")
        for name in ("low_confidence", "match_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"tracker.{name} must be between 0 and 1, got {value}")
        if self.max_lost_seconds <= 0 or self.trajectory_points < 1:
            raise ValueError("tracker.max_lost_seconds and trajectory_points must be positive")


@dataclass(frozen=True)
class CountingSettings:
    """Line crossing settings."""

    margin_ratio: float = 0.01
    confirm_frames: int = 3

    def __post_init__(self) -> None:
        if self.margin_ratio < 0 or self.confirm_frames < 1:
            raise ValueError("counting.margin_ratio must be >= 0 and confirm_frames >= 1")


@dataclass(frozen=True)
class VisionSettings:
    """All settings of the vision engine."""

    detector: DetectorSettings
    tracker: TrackerSettings = TrackerSettings()
    counting: CountingSettings = CountingSettings()


def read_section(path: str | Path, name: str, cls: type[T], required: bool = False) -> T:
    """Read one section of the settings file into a settings class."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Settings file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = data.get(name) if isinstance(data, dict) else None
    if section is None and not required:
        section = {}
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid '{name}' section in {path}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in section.items()}
    try:
        return cls(**values)
    except TypeError as error:
        raise ValueError(f"Invalid '{name}' section in {path}: {error}") from error


def load_settings(path: str | Path = DEFAULT_CONFIG) -> VisionSettings:
    """Read the vision engine settings."""
    return VisionSettings(
        read_section(path, "detector", DetectorSettings, required=True),
        read_section(path, "tracker", TrackerSettings),
        read_section(path, "counting", CountingSettings),
    )
