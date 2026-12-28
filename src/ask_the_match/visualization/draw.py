"""OpenCV bounding-box drawing helpers for GT, predictions, and TP/FP/FN overlays."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

# BGR colors
COLOR_GT = (40, 200, 40)  # green
COLOR_TP = (255, 140, 0)  # blue-ish
COLOR_FP = (30, 30, 235)  # red
COLOR_FN = (0, 165, 255)  # orange
COLOR_IGNORED = (160, 160, 160)  # gray


def _draw_label(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - th - baseline - 3)
    cv2.rectangle(canvas, (x, top), (x + tw + 4, top + th + baseline + 3), color, -1)
    cv2.putText(
        canvas,
        text,
        (x + 2, top + th + 1),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_gt_boxes(image: np.ndarray, gt_df: pd.DataFrame) -> np.ndarray:
    """Draw ground-truth boxes onto a copy of `image`."""
    canvas = image.copy()
    if gt_df.empty:
        return canvas
    for row in gt_df.itertuples(index=False):
        x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
        color = COLOR_IGNORED if bool(row.ignore) else COLOR_GT
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        lbl = f"GT:{row.role}" + (" (ign)" if bool(row.ignore) else "")
        _draw_label(canvas, lbl, x1, y1, color)
    return canvas


def draw_predictions(
    image: np.ndarray,
    pred_df: pd.DataFrame,
    conf_threshold: float = 0.25,
    title: str | None = None,
) -> np.ndarray:
    """Draw predicted bounding boxes with class and confidence score."""
    canvas = image.copy()
    if not pred_df.empty:
        filtered = pred_df[pred_df["confidence"] >= conf_threshold]
        for row in filtered.itertuples(index=False):
            x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
            color = (0, 220, 255) if row.canonical_class_name == "ball" else COLOR_TP
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            lbl = f"{row.raw_class_name} {float(row.confidence):.2f}"
            _draw_label(canvas, lbl, x1, y1, color)
    if title:
        _draw_label(canvas, title, 8, 24, (30, 30, 30))
    return canvas


def draw_match_overlays(
    image: np.ndarray,
    matches_df: pd.DataFrame,
    gt_df: pd.DataFrame | None = None,
    title: str | None = None,
    show_gt: bool = False,
) -> np.ndarray:
    """Draw TP (blue), FP (red), FN (orange), ignored (gray), and optionally GT (green)."""
    canvas = draw_gt_boxes(image, gt_df) if (show_gt and gt_df is not None) else image.copy()
    if not matches_df.empty:
        for row in matches_df.itertuples(index=False):
            x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
            status = str(row.status)
            if status == "tp":
                color = COLOR_TP
                lbl = f"TP {row.raw_class_name} {float(row.confidence):.2f}"
            elif status == "fp":
                color = COLOR_FP
                lbl = f"FP {row.raw_class_name} {float(row.confidence):.2f}"
            elif status == "fn":
                color = COLOR_FN
                lbl = f"FN {row.class_name}"
            else:
                color = COLOR_IGNORED
                conf_val = float(row.confidence) if pd.notna(row.confidence) else 0.0
                lbl = f"IGN {row.raw_class_name} {conf_val:.2f}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            _draw_label(canvas, lbl, x1, y1, color)

    if title:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            title,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def side_by_side(images: list[np.ndarray]) -> np.ndarray:
    """Concatenate equally sized (or height-matched) images horizontally."""
    if not images:
        raise ValueError("Cannot build side-by-side image from empty list")
    if len(images) == 1:
        return images[0]
    target_h = min(img.shape[0] for img in images)
    resized = []
    for img in images:
        if img.shape[0] != target_h:
            scale = target_h / img.shape[0]
            new_w = max(1, int(round(img.shape[1] * scale)))
            resized.append(cv2.resize(img, (new_w, target_h)))
        else:
            resized.append(img)
    return cv2.hconcat(resized)
