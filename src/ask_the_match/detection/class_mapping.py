"""Class-name validation and normalization from raw detections to canonical schema."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ask_the_match.config import ClassMappingEntry, DetectorConfig
from ask_the_match.datasets.frame_sources import FrameRef
from ask_the_match.detection.base import RawDetections
from ask_the_match.schemas import PREDICTION_SCHEMA, to_dataframe


def build_mapping_lookup(cfg: DetectorConfig) -> dict[str, ClassMappingEntry]:
    """Return case-insensitive lookup `{raw_name_lower: ClassMappingEntry}`."""
    return {entry.raw_name.strip().lower(): entry for entry in cfg.class_mapping}


def validate_model_classes(cfg: DetectorConfig, model_names: dict[int, str]) -> list[int]:
    """Verify every configured `raw_name` exists in `model_names` and return kept class IDs."""
    available = {str(name).strip().lower(): int(cid) for cid, name in model_names.items()}
    kept_ids: list[int] = []
    missing: list[str] = []
    for entry in cfg.class_mapping:
        key = entry.raw_name.strip().lower()
        if key not in available:
            missing.append(entry.raw_name)
        else:
            kept_ids.append(available[key])

    if missing:
        raise ValueError(
            f"Detector '{cfg.model_id}' class mapping references names not present in loaded "
            f"model.names: {missing}. Available model classes: {model_names}"
        )
    return sorted(set(kept_ids))


def normalize_predictions(
    raw: RawDetections,
    frame_ref: FrameRef,
    cfg: DetectorConfig,
    run_id: str,
    variant_id: str,
    imgsz: int,
) -> pd.DataFrame:
    """Convert `RawDetections` for one frame into a normalized predictions DataFrame.

    Unmapped raw classes are dropped. All boxes stay in original image pixel coordinates.
    """
    lookup = build_mapping_lookup(cfg)
    rows: list[dict[str, Any]] = []

    n = len(raw.scores)
    for i in range(n):
        cls_id = int(raw.class_ids[i])
        raw_name = str(raw.names.get(cls_id, cls_id))
        entry = lookup.get(raw_name.strip().lower())
        if entry is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in raw.xyxy[i])
        rows.append(
            {
                "run_id": run_id,
                "model_id": cfg.model_id,
                "variant_id": variant_id,
                "clip_id": frame_ref.clip_id,
                "frame_id": frame_ref.frame_id,
                "image_id": frame_ref.image_id,
                "timestamp_ms": frame_ref.timestamp_ms,
                "raw_class_id": cls_id,
                "raw_class_name": raw_name,
                "canonical_class_name": entry.canonical,
                "role_class_name": entry.role,
                "confidence": float(raw.scores[i]),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "imgsz": imgsz,
            }
        )

    return to_dataframe(rows, PREDICTION_SCHEMA)
