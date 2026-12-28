"""Object detection interfaces, backend registry, class mapping, and inference runner."""

# Register built-in backends (Ultralytics is lazy-imported inside the backend class).
from ask_the_match.detection import mock as _mock  # noqa: F401
from ask_the_match.detection import ultralytics_detector as _ultralytics  # noqa: F401
from ask_the_match.detection.base import Detector, InferenceSettings, RawDetections
from ask_the_match.detection.class_mapping import normalize_predictions, validate_model_classes
from ask_the_match.detection.registry import build_detector, list_backends, register

__all__ = [
    "Detector",
    "InferenceSettings",
    "RawDetections",
    "build_detector",
    "list_backends",
    "normalize_predictions",
    "register",
    "validate_model_classes",
]
