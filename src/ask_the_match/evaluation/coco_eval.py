"""COCO-style multi-image Average Precision (AP50, AP50-95, area breakdowns)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ask_the_match.evaluation.matching import greedy_match
from ask_the_match.geometry import box_area

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, float("inf")),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, float("inf")),
}


def _compute_ap_101(
    tp: np.ndarray, fp: np.ndarray, n_gt: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute COCO 101-point interpolated AP from globally score-sorted TP/FP flags."""
    if n_gt == 0:
        return float("nan"), np.zeros((0,)), np.zeros((0,))
    if tp.size == 0:
        return 0.0, np.zeros((0,)), np.zeros((0,))

    tp_cum = np.cumsum(tp, dtype=np.float64)
    fp_cum = np.cumsum(fp, dtype=np.float64)
    recalls = tp_cum / float(n_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, np.finfo(np.float64).eps)

    # Monotone decreasing precision envelope from right to left.
    pr_env = precisions.copy()
    for i in range(len(pr_env) - 2, -1, -1):
        if pr_env[i + 1] > pr_env[i]:
            pr_env[i] = pr_env[i + 1]

    inds = np.searchsorted(recalls, RECALL_THRESHOLDS, side="left")
    sampled = np.zeros_like(RECALL_THRESHOLDS)
    valid = inds < len(pr_env)
    sampled[valid] = pr_env[inds[valid]]
    return float(sampled.mean()), recalls, precisions


def compute_coco_ap(
    per_image_data: list[dict[str, np.ndarray]],
    max_det: int = 300,
    area_range_name: str = "all",
    include_pr_curve: bool = False,
) -> dict[str, Any]:
    """Compute pooled COCO AP50 and AP50-95 across multiple images for a single class.

    Each element of `per_image_data` must contain:
      - `gt_boxes`: (G, 4) float64 xyxy
      - `gt_ignore`: (G,) bool
      - `pred_boxes`: (P, 4) float64 xyxy
      - `pred_scores`: (P,) float64
    """
    a_min, a_max = AREA_RANGES[area_range_name]

    # Count total non-ignored GT inside area range across all images.
    total_gt = 0
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for item in per_image_data:
        gt_b = np.asarray(item["gt_boxes"], dtype=np.float64).reshape(-1, 4)
        gt_i = np.asarray(item["gt_ignore"], dtype=bool)
        if len(gt_b) > 0:
            gt_a = box_area(gt_b)
            gt_i = gt_i | (gt_a < a_min) | (gt_a > a_max)
            total_gt += int((~gt_i).sum())

        p_b = np.asarray(item["pred_boxes"], dtype=np.float64).reshape(-1, 4)
        p_s = np.asarray(item["pred_scores"], dtype=np.float64)
        if len(p_b) > max_det:
            top = np.argsort(-p_s, kind="mergesort")[:max_det]
            p_b = p_b[top]
            p_s = p_s[top]
        p_a_ign = (
            (box_area(p_b) < a_min) | (box_area(p_b) > a_max)
            if len(p_b) > 0
            else np.zeros((0,), dtype=bool)
        )
        prepared.append((gt_b, gt_i, p_b, p_s, p_a_ign))

    if total_gt == 0:
        return {
            "ap50": None,
            "ap50_95": None,
            "ap_by_iou": {f"{t:.2f}": None for t in IOU_THRESHOLDS},
            "n_gt": 0,
            "n_pred": int(sum(len(x[2]) for x in prepared)),
            "area_range": area_range_name,
            "pr_curve_iou50": None,
        }

    ap_values: list[float] = []
    ap_by_iou: dict[str, float | None] = {}
    pr_curve_50: dict[str, list[float]] | None = None

    for idx, thr in enumerate(IOU_THRESHOLDS):
        all_scores: list[np.ndarray] = []
        all_tp: list[np.ndarray] = []
        all_fp: list[np.ndarray] = []

        for gt_b, gt_i, p_b, p_s, p_a_ign in prepared:
            if len(p_b) == 0:
                continue
            mr = greedy_match(
                gt_boxes=gt_b,
                gt_ignore=gt_i,
                pred_boxes=p_b,
                pred_scores=p_s,
                iou_thr=float(thr),
                pred_area_ignore=p_a_ign,
            )
            all_scores.append(p_s[mr.pred_order])
            all_tp.append((mr.pred_status == "tp").astype(np.float64))
            all_fp.append((mr.pred_status == "fp").astype(np.float64))

        if all_scores:
            scores_cat = np.concatenate(all_scores)
            tp_cat = np.concatenate(all_tp)
            fp_cat = np.concatenate(all_fp)
            # Stable global descending score sort across all images.
            global_order = np.argsort(-scores_cat, kind="mergesort")
            tp_cat = tp_cat[global_order]
            fp_cat = fp_cat[global_order]
            scores_sorted = scores_cat[global_order]
        else:
            tp_cat = np.zeros((0,), dtype=np.float64)
            fp_cat = np.zeros((0,), dtype=np.float64)
            scores_sorted = np.zeros((0,), dtype=np.float64)

        ap, recalls, precisions = _compute_ap_101(tp_cat, fp_cat, total_gt)
        ap_values.append(ap)
        ap_by_iou[f"{thr:.2f}"] = round(ap, 6)

        if include_pr_curve and idx == 0:
            # Downsample PR curve gently if huge so JSON stays lightweight.
            if len(recalls) > 400:
                step = np.linspace(0, len(recalls) - 1, 400, dtype=int)
                recalls_out = recalls[step]
                precisions_out = precisions[step]
                scores_out = scores_sorted[step]
            else:
                recalls_out = recalls
                precisions_out = precisions
                scores_out = scores_sorted
            pr_curve_50 = {
                "recall": [round(float(v), 5) for v in recalls_out],
                "precision": [round(float(v), 5) for v in precisions_out],
                "confidence": [round(float(v), 5) for v in scores_out],
            }

    return {
        "ap50": round(float(ap_values[0]), 6),
        "ap50_95": round(float(np.mean(ap_values)), 6),
        "ap_by_iou": ap_by_iou,
        "n_gt": total_gt,
        "n_pred": int(sum(len(x[2]) for x in prepared)),
        "area_range": area_range_name,
        "pr_curve_iou50": pr_curve_50,
    }
