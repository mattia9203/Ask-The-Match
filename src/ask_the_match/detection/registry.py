"""Backend registry so new detectors can be added without modifying evaluation code."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from ask_the_match.config import DetectorConfig
from ask_the_match.detection.base import Detector, InferenceSettings

_T = TypeVar("_T", bound=type[Detector])
_REGISTRY: dict[str, type[Detector]] = {}


def register(backend_name: str) -> Callable[[_T], _T]:
    """Class decorator registering a detector backend under `backend_name`."""

    def _decorator(cls: _T) -> _T:
        key = backend_name.strip().lower()
        _REGISTRY[key] = cls
        return cls

    return _decorator


def list_backends() -> list[str]:
    """Return sorted registered backend names."""
    return sorted(_REGISTRY.keys())


def build_detector(config: DetectorConfig, settings: InferenceSettings) -> Detector:
    """Instantiate the registered detector backend for `config`."""
    key = config.backend.strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown detector backend '{config.backend}'. Registered: {list_backends()}"
        )
    return _REGISTRY[key](config, settings)
