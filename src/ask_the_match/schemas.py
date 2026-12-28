"""Canonical DataFrame schemas, dtype enforcement, and Parquet I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PREDICTION_SCHEMA: dict[str, str] = {
    "run_id": "string",
    "model_id": "string",
    "variant_id": "string",
    "clip_id": "string",
    "frame_id": "int64",
    "image_id": "string",
    "timestamp_ms": "Float64",
    "raw_class_id": "int64",
    "raw_class_name": "string",
    "canonical_class_name": "string",
    "role_class_name": "string",
    "confidence": "float64",
    "x1": "float64",
    "y1": "float64",
    "x2": "float64",
    "y2": "float64",
    "imgsz": "int64",
}

GT_SCHEMA: dict[str, str] = {
    "clip_id": "string",
    "frame_id": "int64",
    "image_id": "string",
    "annotation_id": "string",
    "track_id": "Int64",
    "role": "string",
    "canonical_class_name": "string",
    "role_class_name": "string",
    "ignore": "bool",
    "team": "string",
    "jersey": "string",
    "x1": "float64",
    "y1": "float64",
    "x2": "float64",
    "y2": "float64",
    "image_width": "int64",
    "image_height": "int64",
    "split": "string",
    "game_id": "string",
}

PREDICTION_COLUMNS: list[str] = list(PREDICTION_SCHEMA.keys())
GT_COLUMNS: list[str] = list(GT_SCHEMA.keys())


def to_dataframe(rows: list[dict[str, Any]], schema: dict[str, str]) -> pd.DataFrame:
    """Build a DataFrame with enforced columns and dtypes (including when empty)."""
    columns = list(schema.keys())
    if not rows:
        data = {col: pd.Series(dtype=dtype) for col, dtype in schema.items()}
        return pd.DataFrame(data, columns=columns)

    df = pd.DataFrame(rows)
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[columns].copy()
    for col, dtype in schema.items():
        if dtype == "bool":
            df[col] = df[col].fillna(False).astype("bool")
        else:
            df[col] = df[col].astype(dtype)
    return df


def empty_predictions_df() -> pd.DataFrame:
    """Return an empty predictions DataFrame with canonical schema."""
    return to_dataframe([], PREDICTION_SCHEMA)


def empty_gt_df() -> pd.DataFrame:
    """Return an empty ground-truth DataFrame with canonical schema."""
    return to_dataframe([], GT_SCHEMA)


def validate_columns(df: pd.DataFrame, required: list[str], name: str = "DataFrame") -> None:
    """Raise ValueError if any required column is missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def write_parquet(df: pd.DataFrame, path: Path, schema: dict[str, str] | None = None) -> Path:
    """Write a DataFrame to Parquet, optionally validating required columns."""
    if schema is not None:
        validate_columns(df, list(schema.keys()), name=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def read_parquet(path: Path, schema: dict[str, str] | None = None) -> pd.DataFrame:
    """Read a Parquet file, optionally validating and enforcing canonical dtypes."""
    df = pd.read_parquet(path, engine="pyarrow")
    if schema is not None:
        validate_columns(df, list(schema.keys()), name=path.name)
        for col, dtype in schema.items():
            df[col] = df[col].astype(dtype)
    return df
