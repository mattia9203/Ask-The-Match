"""Vectorized bounding-box geometry utilities."""

from __future__ import annotations

import numpy as np


def _as_boxes(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == 4:
        return arr.reshape(1, 4)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected boxes of shape (N, 4), got {arr.shape}")
    return arr


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert top-left `(x, y, w, h)` boxes to `(x1, y1, x2, y2)`."""
    arr = _as_boxes(boxes)
    if len(arr) == 0:
        return arr.copy()
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    out[:, 1] = arr[:, 1]
    out[:, 2] = arr[:, 0] + arr[:, 2]
    out[:, 3] = arr[:, 1] + arr[:, 3]
    return out


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert center `(x_center, y_center, w, h)` boxes to `(x1, y1, x2, y2)`."""
    arr = _as_boxes(boxes)
    if len(arr) == 0:
        return arr.copy()
    half_w = arr[:, 2] * 0.5
    half_h = arr[:, 3] * 0.5
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0] - half_w
    out[:, 1] = arr[:, 1] - half_h
    out[:, 2] = arr[:, 0] + half_w
    out[:, 3] = arr[:, 1] + half_h
    return out


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert `(x1, y1, x2, y2)` boxes to top-left `(x, y, w, h)`."""
    arr = _as_boxes(boxes)
    if len(arr) == 0:
        return arr.copy()
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    out[:, 1] = arr[:, 1]
    out[:, 2] = arr[:, 2] - arr[:, 0]
    out[:, 3] = arr[:, 3] - arr[:, 1]
    return out


def clip_boxes(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    """Clip `(x1, y1, x2, y2)` boxes to `[0, width] x [0, height]`."""
    arr = _as_boxes(boxes)
    if len(arr) == 0:
        return arr.copy()
    out = arr.copy()
    out[:, 0] = np.clip(out[:, 0], 0.0, float(width))
    out[:, 1] = np.clip(out[:, 1], 0.0, float(height))
    out[:, 2] = np.clip(out[:, 2], 0.0, float(width))
    out[:, 3] = np.clip(out[:, 3], 0.0, float(height))
    return out


def validate_boxes(boxes: np.ndarray) -> np.ndarray:
    """Return a boolean mask marking finite boxes with strictly positive width and height."""
    arr = _as_boxes(boxes)
    if len(arr) == 0:
        return np.zeros((0,), dtype=bool)
    finite = np.all(np.isfinite(arr), axis=1)
    positive = (arr[:, 2] > arr[:, 0]) & (arr[:, 3] > arr[:, 1])
    return finite & positive


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Compute area for `(x1, y1, x2, y2)` boxes (clamped at 0 for degenerate boxes)."""
    arr = _as_boxes(boxes)
    if len(arr) == 0:
        return np.zeros((0,), dtype=np.float64)
    w = np.maximum(0.0, arr[:, 2] - arr[:, 0])
    h = np.maximum(0.0, arr[:, 3] - arr[:, 1])
    return w * h


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
    a = _as_boxes(boxes_a)
    b = _as_boxes(boxes_b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = box_area(a)[:, None]
    area_b = box_area(b)[None, :]
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, inter / union, 0.0)
    return iou


def nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Perform greedy class-agnostic Non-Maximum Suppression and return kept indices."""
    arr = _as_boxes(boxes)
    sc = np.asarray(scores, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros((0,), dtype=np.int64)
    if len(arr) != len(sc):
        raise ValueError(f"boxes ({len(arr)}) and scores ({len(sc)}) must have the same length")

    order = np.argsort(-sc, kind="mergesort")
    areas = box_area(arr)
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(arr[i, 0], arr[rest, 0])
        yy1 = np.maximum(arr[i, 1], arr[rest, 1])
        xx2 = np.minimum(arr[i, 2], arr[rest, 2])
        yy2 = np.minimum(arr[i, 3], arr[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)
