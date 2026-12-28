"""Tests for canonical prediction schema enforcement and Parquet round-trip."""

from pathlib import Path

from ask_the_match.schemas import (
    PREDICTION_COLUMNS,
    PREDICTION_SCHEMA,
    empty_predictions_df,
    read_parquet,
    to_dataframe,
    write_parquet,
)


def test_empty_predictions_parquet_roundtrip(tmp_path: Path) -> None:
    df = empty_predictions_df()
    assert list(df.columns) == PREDICTION_COLUMNS
    p = write_parquet(df, tmp_path / "empty.parquet", PREDICTION_SCHEMA)
    loaded = read_parquet(p, PREDICTION_SCHEMA)
    assert loaded.empty
    assert list(loaded.columns) == PREDICTION_COLUMNS
    assert str(loaded["frame_id"].dtype) == "int64"
    assert str(loaded["confidence"].dtype) == "float64"


def test_populated_predictions_roundtrip(tmp_path: Path) -> None:
    df = to_dataframe(
        [
            {
                "run_id": "run1",
                "model_id": "m1",
                "variant_id": "m1@640",
                "clip_id": "SNGS-001",
                "frame_id": 1,
                "image_id": "img_1",
                "timestamp_ms": 0.0,
                "raw_class_id": 0,
                "raw_class_name": "person",
                "canonical_class_name": "person",
                "role_class_name": None,
                "confidence": 0.87,
                "x1": 1.0,
                "y1": 2.0,
                "x2": 10.0,
                "y2": 20.0,
                "imgsz": 640,
            }
        ],
        PREDICTION_SCHEMA,
    )
    p = write_parquet(df, tmp_path / "preds.parquet", PREDICTION_SCHEMA)
    loaded = read_parquet(p, PREDICTION_SCHEMA)
    assert len(loaded) == 1
    assert loaded.iloc[0]["clip_id"] == "SNGS-001"
    assert loaded.iloc[0]["confidence"] == 0.87
