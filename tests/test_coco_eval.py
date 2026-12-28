"""Tests for pooled COCO AP evaluation (plus optional pycocotools cross-check)."""

import numpy as np
import pytest

from ask_the_match.evaluation.coco_eval import compute_coco_ap


def test_perfect_predictions_give_ap_one() -> None:
    items = [
        {
            "gt_boxes": np.array([[10, 10, 50, 80]], dtype=float),
            "gt_ignore": np.array([False]),
            "pred_boxes": np.array([[10, 10, 50, 80]], dtype=float),
            "pred_scores": np.array([0.99]),
        },
        {
            "gt_boxes": np.array([[5, 5, 25, 45]], dtype=float),
            "gt_ignore": np.array([False]),
            "pred_boxes": np.array([[5, 5, 25, 45]], dtype=float),
            "pred_scores": np.array([0.85]),
        },
    ]
    res = compute_coco_ap(items, include_pr_curve=True)
    assert res["ap50"] == pytest.approx(1.0)
    assert res["ap50_95"] == pytest.approx(1.0)
    assert res["pr_curve_iou50"] is not None


def test_empty_predictions_vs_empty_gt() -> None:
    no_preds = [
        {
            "gt_boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "gt_ignore": np.array([False]),
            "pred_boxes": np.zeros((0, 4)),
            "pred_scores": np.zeros((0,)),
        }
    ]
    r1 = compute_coco_ap(no_preds)
    assert r1["ap50"] == 0.0
    assert r1["ap50_95"] == 0.0

    no_gt = [
        {
            "gt_boxes": np.zeros((0, 4)),
            "gt_ignore": np.zeros((0,), bool),
            "pred_boxes": np.array([[0, 0, 10, 10]], dtype=float),
            "pred_scores": np.array([0.9]),
        }
    ]
    r2 = compute_coco_ap(no_gt)
    assert r2["ap50"] is None
    assert r2["ap50_95"] is None
    assert r2["n_gt"] == 0


def test_hand_computed_multi_image_ap50() -> None:
    # Global score order across 2 images: TP (0.9), FP (0.8), TP (0.7) with 2 GTs.
    # Precisions: [1.0, 0.5, 2/3], Recalls: [0.5, 0.5, 1.0].
    # Envelope: 1.0 on [0, 0.5], 2/3 on (0.5, 1.0].
    # 101-point mean: (51 * 1.0 + 50 * (2/3)) / 101
    items = [
        {
            "gt_boxes": np.array([[0, 0, 20, 20]], dtype=float),
            "gt_ignore": np.array([False]),
            "pred_boxes": np.array([[0, 0, 20, 20], [50, 50, 70, 70]], dtype=float),
            "pred_scores": np.array([0.9, 0.8]),
        },
        {
            "gt_boxes": np.array([[10, 10, 30, 30]], dtype=float),
            "gt_ignore": np.array([False]),
            "pred_boxes": np.array([[10, 10, 30, 30]], dtype=float),
            "pred_scores": np.array([0.7]),
        },
    ]
    res = compute_coco_ap(items)
    expected = (51 * 1.0 + 50 * (2.0 / 3.0)) / 101.0
    assert res["ap50"] == pytest.approx(expected, abs=1e-5)


def test_crosscheck_with_pycocotools() -> None:
    pycocotools = pytest.importorskip("pycocotools.coco")
    coco_eval_mod = pytest.importorskip("pycocotools.cocoeval")

    items = [
        {
            "gt_boxes": np.array([[0, 0, 40, 40], [60, 60, 100, 120]], dtype=float),
            "gt_ignore": np.array([False, False]),
            "pred_boxes": np.array(
                [[2, 1, 39, 41], [62, 58, 99, 118], [10, 80, 30, 100]], dtype=float
            ),
            "pred_scores": np.array([0.92, 0.65, 0.55]),
        },
        {
            "gt_boxes": np.array([[10, 10, 25, 25]], dtype=float),
            "gt_ignore": np.array([False]),
            "pred_boxes": np.array([[11, 10, 26, 24], [80, 80, 110, 110]], dtype=float),
            "pred_scores": np.array([0.78, 0.40]),
        },
    ]
    ours = compute_coco_ap(items)

    # Build equivalent COCO GT/DT objects.
    coco_gt = pycocotools.COCO()
    coco_gt.dataset = {
        "info": {},
        "images": [{"id": 1, "width": 200, "height": 200}, {"id": 2, "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [],
    }
    ann_id = 1
    dts = []
    for img_id, item in enumerate(items, start=1):
        for b, ign in zip(item["gt_boxes"], item["gt_ignore"], strict=True):
            x1, y1, x2, y2 = b
            w, h = x2 - x1, y2 - y1
            coco_gt.dataset["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": int(ign),
                }
            )
            ann_id += 1
        for b, s in zip(item["pred_boxes"], item["pred_scores"], strict=True):
            x1, y1, x2, y2 = b
            dts.append(
                {
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(s),
                }
            )
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(dts)
    ev = coco_eval_mod.COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    assert ours["ap50_95"] == pytest.approx(float(ev.stats[0]), abs=1e-3)
    assert ours["ap50"] == pytest.approx(float(ev.stats[1]), abs=1e-3)
