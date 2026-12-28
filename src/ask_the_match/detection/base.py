"""Dataset-independent object detector abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ask_the_match.config import DetectorConfig


@dataclass(frozen=True)
class InferenceSettings:
    """Shared inference configuration applied uniformly across detectors."""

    imgsz: int = 640
    conf: float = 0.001
    iou: float = 0.7
    max_det: int = 300
    device: str = "cpu"
    half: bool = False
    batch_size: int = 8


@dataclass
class RawDetections:
    """Unnormalized raw predictions in original image pixel coordinates `(x1, y1, x2, y2)`."""

    xyxy: np.ndarray  # (N, 4) float32
    scores: np.ndarray  # (N,) float32
    class_ids: np.ndarray  # (N,) int64
    names: dict[int, str]
    speed: dict[str, float] = field(default_factory=dict)

    @classmethod
    def empty(cls, names: dict[int, str] | None = None) -> RawDetections:
        """Create an empty detection container."""
        return cls(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
            class_ids=np.zeros((0,), dtype=np.int64),
            names=dict(names or {}),
        )


class Detector(ABC):
    """Abstract base class implemented by all detection backends."""

    def __init__(self, config: DetectorConfig, settings: InferenceSettings) -> None:
        self.config = config
        self.settings = settings
        self.load_seconds: float | None = None

    @abstractmethod
    def load(self) -> float:
        """Load model weights into memory and return elapsed loading time in seconds."""

    @abstractmethod
    def predict_batch(self, images: list[np.ndarray]) -> list[RawDetections]:
        """Run inference on a batch of BGR uint8 images (original shapes)."""

    def predict(self, image: np.ndarray) -> RawDetections:
        """Run inference on a single BGR uint8 image."""
        return self.predict_batch([image])[0]

    @property
    @abstractmethod
    def class_names(self) -> dict[int, str]:
        """Return `{class_id: class_name}` exposed by the loaded model."""

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Return provenance metadata (weights path, hash, revision, backend version)."""
