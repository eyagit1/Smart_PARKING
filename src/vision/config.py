"""Load and validate the vision engine settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "settings.yaml"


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


def load_detector_settings(path: str | Path = DEFAULT_CONFIG) -> DetectorSettings:
    """Read the ``detector`` section of a YAML settings file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Settings file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("detector"), dict):
        raise ValueError(f"Missing 'detector' section in {path}")
    section = dict(data["detector"])
    if "classes" in section:
        section["classes"] = tuple(section["classes"] or ())
    try:
        return DetectorSettings(**section)
    except TypeError as error:
        raise ValueError(f"Invalid 'detector' section in {path}: {error}") from error
