"""Deterministic mock detector backend for unit tests and offline smoke benchmarks."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ask_the_match.config import DetectorConfig
from ask_the_match.detection.base import Detector, InferenceSettings, RawDetections
from ask_the_match.detection.registry import register


@register("mock")
class MockDetector(Detector):
    """Lightweight deterministic detector producing synthetic or GT-derived detections.

    Configure via `config.defaults`:
      - `gt_lookup`: optional list of dicts with `{xyxy, score, class_id}` per call (or keyed).
      - `fixed_detections`: optional list of `{xyxy, score, class_id}` returned for every image.
      - `jitter_px`: optional float offset added to fixed detections.
      - `model_names`: optional `{id: name}` dict (otherwise derived from `class_mapping`).
    """

    def __init__(self, config: DetectorConfig, settings: InferenceSettings) -> None:
        super().__init__(config, settings)
        custom_names = config.defaults.get("model_names")
        if isinstance(custom_names, dict):
            self._names = {int(k): str(v) for k, v in custom_names.items()}
        else:
            self._names = {i: entry.raw_name for i, entry in enumerate(config.class_mapping)}
        self._fixed: list[dict[str, Any]] = list(config.defaults.get("fixed_detections", []))
        self._per_image: list[list[dict[str, Any]]] | None = config.defaults.get("per_image")
        self._jitter_px = float(config.defaults.get("jitter_px", 0.0))
        self._cursor = 0

    def load(self) -> float:
        t0 = time.perf_counter()
        self.load_seconds = time.perf_counter() - t0
        return self.load_seconds

    def reset_cursor(self) -> None:
        self._cursor = 0

    def predict_batch(self, images: list[np.ndarray]) -> list[RawDetections]:
        outputs: list[RawDetections] = []
        for _ in images:
            if self._per_image is not None:
                items = (
                    self._per_image[self._cursor % len(self._per_image)] if self._per_image else []
                )
                self._cursor += 1
            else:
                items = self._fixed

            if not items:
                outputs.append(RawDetections.empty(self._names))
                continue

            xyxy = np.array([it["xyxy"] for it in items], dtype=np.float32)
            if self._jitter_px:
                xyxy = xyxy + self._jitter_px
            scores = np.array([float(it.get("score", 0.9)) for it in items], dtype=np.float32)
            class_ids = np.array([int(it.get("class_id", 0)) for it in items], dtype=np.int64)
            keep = scores >= self.settings.conf
            outputs.append(
                RawDetections(
                    xyxy=xyxy[keep],
                    scores=scores[keep],
                    class_ids=class_ids[keep],
                    names=dict(self._names),
                    speed={"preprocess": 0.1, "inference": 0.5, "postprocess": 0.1},
                )
            )
        return outputs

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.config.model_id,
            "display_name": self.config.display_name,
            "backend": self.config.backend,
            "backend_version": "mock-1.0",
            "supports_roles": self.config.supports_roles,
            "license": self.config.license,
            "source_url": self.config.source_url,
            "pretraining_dataset": self.config.pretraining_dataset,
            "weights": {"source": "mock", "sha256": None},
            "model_names": {str(k): v for k, v in self._names.items()},
        }
