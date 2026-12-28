"""One-to-one IoU prediction-to-ground-truth matching with ignore semantics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ask_the_match.geometry import iou_matrix


@dataclass
class MatchResult:
    """Matching outcome for one frame and one class at a single IoU threshold."""

    pred_order: np.ndarray  # indices into original pred arrays (sorted by score desc)
    pred_status: np.ndarray  # object array of {"tp", "fp", "ignored"} in pred_order
    pred_matched_gt: np.ndarray  # int64 index into original gt arrays (-1 if unmatched)
    pred_ious: np.ndarray  # float64 matched IoU (0.0 if unmatched)
    fn_gt_indices: np.ndarray  # int64 indices into original gt arrays


def greedy_match(
    gt_boxes: np.ndarray,
    gt_ignore: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    iou_thr: float,
    pred_area_ignore: np.ndarray | None = None,
) -> MatchResult:
    """Perform COCO-style greedy one-to-one matching for a single image and class.

    Rules:
    - Predictions are processed in descending confidence order.
    - Non-ignored ground-truth boxes are preferred over ignored GT boxes.
    - A match requires `IoU >= iou_thr` (one prediction per GT, one GT per prediction).
    - Matching an ignored GT marks the prediction as `"ignored"` (neither TP nor FP).
    - Unmatched predictions flagged by `pred_area_ignore` (area outside eval range) are `"ignored"`.
    - Remaining unmatched non-ignored GT boxes are false negatives.
    """
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    if n_pred == 0:
        fn_idx = np.flatnonzero(~np.asarray(gt_ignore, dtype=bool)) if n_gt else np.zeros((0,), int)
        return MatchResult(
            pred_order=np.zeros((0,), dtype=np.int64),
            pred_status=np.zeros((0,), dtype=object),
            pred_matched_gt=np.zeros((0,), dtype=np.int64),
            pred_ious=np.zeros((0,), dtype=np.float64),
            fn_gt_indices=fn_idx.astype(np.int64),
        )

    gt_ign = np.asarray(gt_ignore, dtype=bool)
    p_area_ign = (
        np.asarray(pred_area_ignore, dtype=bool)
        if pred_area_ignore is not None
        else np.zeros((n_pred,), dtype=bool)
    )

    order = np.argsort(-np.asarray(pred_scores, dtype=np.float64), kind="mergesort")
    status = np.full((n_pred,), "fp", dtype=object)
    matched_gt = np.full((n_pred,), -1, dtype=np.int64)
    matched_ious = np.zeros((n_pred,), dtype=np.float64)

    if n_gt == 0:
        status[p_area_ign[order]] = "ignored"
        return MatchResult(
            pred_order=order.astype(np.int64),
            pred_status=status,
            pred_matched_gt=matched_gt,
            pred_ious=matched_ious,
            fn_gt_indices=np.zeros((0,), dtype=np.int64),
        )

    # Order non-ignored GT before ignored GT (matching pycocotools evaluation priority).
    gt_order = np.argsort(gt_ign.astype(np.int8), kind="mergesort")
    gt_sorted_boxes = gt_boxes[gt_order]
    gt_sorted_ign = gt_ign[gt_order]
    gt_matched = np.zeros((n_gt,), dtype=bool)

    ious = iou_matrix(pred_boxes[order], gt_sorted_boxes)

    for p_pos in range(n_pred):
        orig_p = order[p_pos]
        best_iou = iou_thr
        best_g = -1

        for g_pos in range(n_gt):
            # Ignored GTs cannot be reused? In COCO, an ignored GT may match multiple predictions.
            if gt_matched[g_pos] and not gt_sorted_ign[g_pos]:
                continue
            # If we already matched a non-ignored GT, stop before checking ignored GTs.
            if best_g != -1 and not gt_sorted_ign[best_g] and gt_sorted_ign[g_pos]:
                break
            val = float(ious[p_pos, g_pos])
            if val < best_iou:
                continue
            best_iou = val
            best_g = g_pos

        if best_g != -1:
            gt_matched[best_g] = True
            matched_gt[p_pos] = int(gt_order[best_g])
            matched_ious[p_pos] = best_iou
            status[p_pos] = "ignored" if gt_sorted_ign[best_g] else "tp"
        elif p_area_ign[orig_p]:
            status[p_pos] = "ignored"
        else:
            status[p_pos] = "fp"

    fn_positions = np.flatnonzero(~gt_sorted_ign & ~gt_matched)
    fn_gt_indices = gt_order[fn_positions].astype(np.int64)
    return MatchResult(
        pred_order=order.astype(np.int64),
        pred_status=status,
        pred_matched_gt=matched_gt,
        pred_ious=matched_ious,
        fn_gt_indices=fn_gt_indices,
    )
