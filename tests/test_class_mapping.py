"""Tests for detector YAML configs, class normalization, and name validation."""

from pathlib import Path

import numpy as np
import pytest

from ask_the_match.config import load_detector_config
from ask_the_match.datasets.frame_sources import FrameRef
from ask_the_match.detection.base import RawDetections
from ask_the_match.detection.class_mapping import normalize_predictions, validate_model_classes


def test_repo_detector_configs_load() -> None:
    coco = load_detector_config(Path("configs/detectors/yolo11m_coco.yaml"))
    fb = load_detector_config(Path("configs/detectors/yolo11m_football.yaml"))
    assert coco.model_id == "yolo11m_coco"
    assert coco.supports_roles is False
    assert fb.model_id == "yolo11m_football"
    assert fb.supports_roles is True
    assert len(fb.class_mapping) == 4


def test_validate_model_classes_and_mismatch_error() -> None:
    coco = load_detector_config(Path("configs/detectors/yolo11m_coco.yaml"))
    kept = validate_model_classes(coco, {0: "person", 1: "bicycle", 32: "sports ball"})
    assert kept == [0, 32]

    with pytest.raises(ValueError, match="not present in loaded model.names"):
        validate_model_classes(coco, {0: "human", 1: "car"})


def test_normalize_predictions_drops_unmapped_classes() -> None:
    fb = load_detector_config(Path("configs/detectors/yolo11m_football.yaml"))
    raw = RawDetections(
        xyxy=np.array([[1, 2, 10, 20], [5, 5, 15, 25], [2, 2, 6, 6]], dtype=np.float32),
        scores=np.array([0.9, 0.8, 0.7], dtype=np.float32),
        class_ids=np.array([0, 99, 3], dtype=np.int64),
        names={0: "player", 1: "goalkeeper", 2: "referee", 3: "ball", 99: "cone"},
    )
    ref = FrameRef(clip_id="SNGS-001", frame_id=1, image_id="img_1", timestamp_ms=0.0)
    df = normalize_predictions(raw, ref, fb, run_id="r1", variant_id="fb@640", imgsz=640)
    assert len(df) == 2
    assert df["canonical_class_name"].tolist() == ["person", "ball"]
    assert df["role_class_name"].tolist() == ["player", "ball"]
    assert df["timestamp_ms"].tolist() == [0.0, 0.0]
