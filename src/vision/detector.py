"""Detect vehicles in single frames with a pretrained YOLO model.

Detection looks at each frame independently: it says where vehicles are, but not
which vehicle is which from one frame to the next. That is the tracker's role.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.vision.config import DetectorSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """One detected vehicle. The box is (x1, y1, x2, y2) in original-frame pixels."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


def resolve_device(requested: str) -> str:
    """Turn ``auto`` into the GPU if there is one, otherwise the CPU."""
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("A GPU was requested but CUDA is not available. Use 'auto' or 'cpu'.")
    return requested


class VehicleDetector:
    """Pretrained YOLO detector restricted to the configured vehicle classes."""

    def __init__(self, settings: DetectorSettings, model: Any | None = None) -> None:
        """Load the model. ``model`` replaces YOLO in automated tests."""
        self.settings = settings
        self.device = resolve_device(settings.device)
        if model is None:
            if not settings.model_path.is_file():
                raise FileNotFoundError(
                    f"Model weights not found: {settings.model_path}. See README.md, 'Model weights'."
                )
            from ultralytics import YOLO  # imported here because it is slow to load

            model = YOLO(str(settings.model_path))
        self._model = model
        logger.info("Detector ready: %s on %s", settings.model_path.name, self.device)

    def warm_up(self) -> None:
        """Run one blank image, so the slow first call does not distort timings."""
        self.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return the vehicles found in a BGR image. The list may be empty."""
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a BGR image with shape (height, width, 3)")
        result = self._model.predict(
            image,
            device=self.device,
            imgsz=self.settings.image_size,
            conf=self.settings.confidence,
            iou=self.settings.iou,
            agnostic_nms=self.settings.agnostic_nms,
            classes=list(self.settings.classes),
            verbose=False,
        )[0]
        if result.boxes is None:
            return []
        # Columns: x1, y1, x2, y2, confidence, class. Copied to the CPU once.
        return [
            Detection(int(cls), result.names[int(cls)], conf, (x1, y1, x2, y2))
            for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().tolist()
        ]
