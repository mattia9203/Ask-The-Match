"""Tests for fixed-threshold metrics, height-bin recall, and role confusion."""

import numpy as np
import pandas as pd
import pytest

from ask_the_match.evaluation.metrics import (
    compute_fixed_threshold_metrics,
    compute_role_confusion,
    safe_prf,
)


def test_safe_prf_na_rules() -> None:
    assert safe_prf(0, 0, 0)["precision"] is None
    assert safe_prf(0, 0, 0)["recall"] is None
    assert safe_prf(0, 0, 0)["f1"] is None
    assert safe_prf(0, 0, 2)["precision"] is None
    assert safe_prf(0, 0, 2)["recall"] == 0.0
    m = safe_prf(2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-5)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert m["f1"] == pytest.approx(2 / 3, abs=1e-5)


def test_fixed_metrics_per_clip_and_height_bins() -> None:
    items = [
        {
            "clip_id": "c1",
            "frame_id": 1,
            "gt_boxes": np.array([[0, 0, 10, 20], [30, 0, 50, 80]], dtype=float),
            "gt_ignore": np.array([False, False]),
            "pred_boxes": np.array([[0, 0, 10, 20], [90, 90, 100, 100]], dtype=float),
            "pred_scores": np.array([0.9, 0.1]),  # second filtered out by conf=0.25
            "pred_raw_names": ["person", "person"],
        }
    ]
    overall, per_clip, by_height, records = compute_fixed_threshold_metrics(
        items, operating_conf=0.25, match_iou=0.5, class_name="person"
    )
    assert overall["tp"] == 1
    assert overall["fp"] == 0
    assert overall["fn"] == 1
    assert per_clip["c1"]["recall"] == pytest.approx(0.5)
    assert by_height["0-32px"]["recall"] == pytest.approx(1.0)
    assert by_height["64-128px"]["recall"] == pytest.approx(0.0)
    assert {r["status"] for r in records} == {"tp", "fn"}


def test_role_confusion_matrix() -> None:
    gt = pd.DataFrame(
        [
            {
                "clip_id": "c1",
                "frame_id": 1,
                "canonical_class_name": "person",
                "ignore": False,
                "role_class_name": "player",
                "x1": 0,
                "y1": 0,
                "x2": 10,
                "y2": 20,
            },
            {
                "clip_id": "c1",
                "frame_id": 1,
                "canonical_class_name": "person",
                "ignore": False,
                "role_class_name": "referee",
                "x1": 30,
                "y1": 0,
                "x2": 40,
                "y2": 20,
            },
        ]
    )
    preds = pd.DataFrame(
        [
            {
                "clip_id": "c1",
                "frame_id": 1,
                "role_class_name": "player",
                "confidence": 0.9,
                "x1": 0,
                "y1": 0,
                "x2": 10,
                "y2": 20,
            },
            {
                "clip_id": "c1",
                "frame_id": 1,
                "role_class_name": "player",
                "confidence": 0.8,
                "x1": 30,
                "y1": 0,
                "x2": 40,
                "y2": 20,
            },
        ]
    )
    cm = compute_role_confusion(gt, preds, [("c1", 1)], operating_conf=0.25, match_iou=0.5)
    assert cm["matrix"]["player"]["player"] == 1
    assert cm["matrix"]["referee"]["player"] == 1
