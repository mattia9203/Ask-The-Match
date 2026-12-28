"""Tests for greedy one-to-one IoU matching and ignore handling."""

import numpy as np

from ask_the_match.evaluation.matching import greedy_match


def test_one_to_one_matching_and_duplicates() -> None:
    gt = np.array([[0, 0, 10, 10]], dtype=float)
    gt_ign = np.array([False])
    preds = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.7, 0.95])

    mr = greedy_match(gt, gt_ign, preds, scores, iou_thr=0.5)
    assert mr.pred_order.tolist() == [1, 0]
    assert mr.pred_status.tolist() == ["tp", "fp"]
    assert mr.fn_gt_indices.tolist() == []


def test_ignored_gt_does_not_create_fp_or_fn() -> None:
    gt = np.array([[0, 0, 10, 10], [30, 30, 40, 40]], dtype=float)
    gt_ign = np.array([False, True])
    preds = np.array([[30, 30, 40, 40]], dtype=float)
    scores = np.array([0.8])

    mr = greedy_match(gt, gt_ign, preds, scores, iou_thr=0.5)
    assert mr.pred_status.tolist() == ["ignored"]
    assert mr.fn_gt_indices.tolist() == [0]


def test_empty_predictions_and_empty_gt() -> None:
    gt = np.array([[0, 0, 10, 10]], dtype=float)
    mr1 = greedy_match(gt, np.array([False]), np.zeros((0, 4)), np.zeros((0,)), iou_thr=0.5)
    assert mr1.fn_gt_indices.tolist() == [0]

    preds = np.array([[0, 0, 10, 10]], dtype=float)
    mr2 = greedy_match(np.zeros((0, 4)), np.zeros((0,), bool), preds, np.array([0.5]), iou_thr=0.5)
    assert mr2.pred_status.tolist() == ["fp"]
    assert mr2.fn_gt_indices.tolist() == []
