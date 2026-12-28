"""Ultralytics YOLO detector backend (lazy-imported so tests don't require ultralytics)."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from ask_the_match.config import DetectorConfig
from ask_the_match.detection.base import Detector, InferenceSettings, RawDetections
from ask_the_match.detection.class_mapping import validate_model_classes
from ask_the_match.detection.registry import register
from ask_the_match.detection.weights import resolve_weights

logger = logging.getLogger(__name__)


@register("ultralytics")
class UltralyticsDetector(Detector):
    """Wrapper around Ultralytics YOLO models producing normalized-ready `RawDetections`."""

    def __init__(self, config: DetectorConfig, settings: InferenceSettings) -> None:
        super().__init__(config, settings)
        self._model: Any = None
        self._names: dict[int, str] = {}
        self._kept_class_ids: list[int] = []
        self._weights_provenance: dict[str, Any] = {}
        self._ultralytics_version: str | None = None
        self._active_device: str = settings.device

    def load(self) -> float:
        try:
            import ultralytics  # noqa: PLC0415
            from ultralytics import YOLO  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Install detection dependencies with: "
                "pip install -e '.[detect]'"
            ) from exc

        t0 = time.perf_counter()
        weights_path, prov = resolve_weights(self.config, download=True)
        self._weights_provenance = prov
        self._ultralytics_version = getattr(ultralytics, "__version__", None)
        self._model = YOLO(str(weights_path))
        self._names = {int(k): str(v) for k, v in self._model.names.items()}
        self._kept_class_ids = validate_model_classes(self.config, self._names)
        self.load_seconds = time.perf_counter() - t0
        logger.info(
            "Loaded %s (%s) in %.2fs — keeping class IDs %s",
            self.config.model_id,
            weights_path.name,
            self.load_seconds,
            self._kept_class_ids,
        )
        return self.load_seconds

    def _run_predict(self, images: list[np.ndarray], device: str, half: bool) -> list[Any]:
        return self._model.predict(
            source=images,
            imgsz=self.settings.imgsz,
            conf=self.settings.conf,
            iou=self.settings.iou,
            max_det=self.settings.max_det,
            device=device,
            half=half,
            classes=self._kept_class_ids,
            agnostic_nms=False,
            verbose=False,
        )

    def predict_batch(self, images: list[np.ndarray]) -> list[RawDetections]:
        if self._model is None:
            raise RuntimeError(
                f"Detector '{self.config.model_id}' is not loaded. Call load() first."
            )
        if not images:
            return []

        try:
            results = self._run_predict(images, self._active_device, self.settings.half)
        except RuntimeError as exc:
            if self._active_device == "mps":
                logger.warning(
                    "MPS inference failed for %s (%s); falling back to CPU for remaining batches.",
                    self.config.model_id,
                    exc,
                )
                self._active_device = "cpu"
                results = self._run_predict(images, "cpu", False)
            else:
                raise

        outputs: list[RawDetections] = []
        for res in results:
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                outputs.append(
                    RawDetections(
                        xyxy=np.zeros((0, 4), dtype=np.float32),
                        scores=np.zeros((0,), dtype=np.float32),
                        class_ids=np.zeros((0,), dtype=np.int64),
                        names=self._names,
                        speed={k: float(v) for k, v in (getattr(res, "speed", {}) or {}).items()},
                    )
                )
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = boxes.conf.detach().cpu().numpy().astype(np.float32)
            class_ids = boxes.cls.detach().cpu().numpy().astype(np.int64)
            outputs.append(
                RawDetections(
                    xyxy=xyxy,
                    scores=scores,
                    class_ids=class_ids,
                    names=self._names,
                    speed={k: float(v) for k, v in (getattr(res, "speed", {}) or {}).items()},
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
            "backend_version": self._ultralytics_version,
            "supports_roles": self.config.supports_roles,
            "license": self.config.license,
            "source_url": self.config.source_url,
            "pretraining_dataset": self.config.pretraining_dataset,
            "weights": self._weights_provenance,
            "model_names": {str(k): v for k, v in self._names.items()},
            "kept_class_ids": self._kept_class_ids,
            "active_device": self._active_device,
        }
