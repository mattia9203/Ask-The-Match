"""Tests for bounding-box geometry conversions, validation, IoU, and NMS."""

import numpy as np
import pytest

from ask_the_match.geometry import (
    box_area,
    clip_boxes,
    cxcywh_to_xyxy,
    iou_matrix,
    nms_indices,
    validate_boxes,
    xywh_to_xyxy,
    xyxy_to_xywh,
)


def test_box_conversions_roundtrip() -> None:
    xywh = np.array([[10.0, 20.0, 30.0, 40.0], [0.0, 5.0, 12.5, 8.0]])
    xyxy = xywh_to_xyxy(xywh)
    np.testing.assert_allclose(xyxy, [[10, 20, 40, 60], [0, 5, 12.5, 13]])
    np.testing.assert_allclose(xyxy_to_xywh(xyxy), xywh)

    cxcywh = np.array([[25.0, 40.0, 30.0, 40.0]])
    np.testing.assert_allclose(cxcywh_to_xyxy(cxcywh), [[10, 20, 40, 60]])


def test_clip_validate_and_area() -> None:
    boxes = np.array(
        [
            [-5.0, 2.0, 50.0, 60.0],  # valid after clip
            [10.0, 10.0, 10.0, 20.0],  # zero width
            [5.0, 5.0, np.nan, 15.0],  # non-finite
            [20.0, 20.0, 10.0, 30.0],  # inverted
        ]
    )
    valid = validate_boxes(boxes)
    assert valid.tolist() == [True, False, False, False]

    clipped = clip_boxes(boxes[:1], width=40.0, height=50.0)
    np.testing.assert_allclose(clipped, [[0.0, 2.0, 40.0, 50.0]])
    np.testing.assert_allclose(box_area(clipped), [40.0 * 48.0])


def test_iou_matrix_and_empty_shapes() -> None:
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=float)
    ious = iou_matrix(a, b)
    assert ious.shape == (2, 2)
    assert ious[0, 0] == pytest.approx(1.0)
    # intersection=50, union=150
    assert ious[0, 1] == pytest.approx(1.0 / 3.0)
    assert ious[1, 0] == pytest.approx(0.0)

    empty = np.zeros((0, 4))
    assert iou_matrix(empty, b).shape == (0, 2)
    assert iou_matrix(a, empty).shape == (2, 0)
    assert iou_matrix(empty, empty).shape == (0, 0)


def test_nms_indices() -> None:
    boxes = np.array(
        [
            [0, 0, 10, 10],
            [1, 1, 11, 11],  # overlaps strongly with box 0
            [50, 50, 60, 60],  # disjoint
        ],
        dtype=float,
    )
    scores = np.array([0.8, 0.95, 0.7])
    keep = nms_indices(boxes, scores, iou_threshold=0.5)
    assert keep.tolist() == [1, 2]
    assert nms_indices(np.zeros((0, 4)), np.zeros((0,)), 0.5).tolist() == []
