"""Tests for Protocol A merge NMS, ball eligibility policy, and Protocol B N/A handling."""

import pandas as pd

from ask_the_match.config import EvaluationConfig
from ask_the_match.evaluation.evaluate import evaluate_variant
from ask_the_match.evaluation.protocols import apply_merge_nms, eligible_ball_frame_keys
from ask_the_match.schemas import GT_SCHEMA, PREDICTION_SCHEMA, to_dataframe


def test_merge_nms_removes_cross_role_duplicates() -> None:
    preds = to_dataframe(
        [
            {
                "run_id": "r",
                "model_id": "fb",
                "variant_id": "fb@640",
                "clip_id": "c1",
                "frame_id": 1,
                "image_id": "i1",
                "raw_class_id": 0,
                "raw_class_name": "player",
                "canonical_class_name": "person",
                "role_class_name": "player",
                "confidence": 0.9,
                "x1": 10,
                "y1": 10,
                "x2": 30,
                "y2": 50,
                "imgsz": 640,
            },
            {
                "run_id": "r",
                "model_id": "fb",
                "variant_id": "fb@640",
                "clip_id": "c1",
                "frame_id": 1,
                "image_id": "i1",
                "raw_class_id": 2,
                "raw_class_name": "referee",
                "canonical_class_name": "person",
                "role_class_name": "referee",
                "confidence": 0.6,
                "x1": 10,
                "y1": 10,
                "x2": 30,
                "y2": 50,
                "imgsz": 640,
            },
        ],
        PREDICTION_SCHEMA,
    )
    merged = apply_merge_nms(preds, iou_threshold=0.7)
    assert len(merged) == 1
    assert merged.iloc[0]["raw_class_name"] == "player"


def test_ball_policy_and_roles_na() -> None:
    gt = to_dataframe(
        [
            {
                "clip_id": "c1",
                "frame_id": 1,
                "image_id": "1",
                "annotation_id": "a1",
                "role": "player",
                "canonical_class_name": "person",
                "role_class_name": "player",
                "ignore": False,
                "x1": 0,
                "y1": 0,
                "x2": 10,
                "y2": 20,
                "image_width": 64,
                "image_height": 48,
                "split": "valid",
            },
            {
                "clip_id": "c1",
                "frame_id": 1,
                "image_id": "1",
                "annotation_id": "a2",
                "role": "ball",
                "canonical_class_name": "ball",
                "role_class_name": "ball",
                "ignore": False,
                "x1": 20,
                "y1": 20,
                "x2": 26,
                "y2": 26,
                "image_width": 64,
                "image_height": 48,
                "split": "valid",
            },
        ],
        GT_SCHEMA,
    )
    keys = [("c1", 1), ("c1", 2), ("c2", 1)]
    assert eligible_ball_frame_keys(gt, keys, "clip_has_ball_annotations") == {("c1", 1), ("c1", 2)}
    assert eligible_ball_frame_keys(gt, keys, "frames_with_ball_annotations") == {("c1", 1)}

    empty_preds = to_dataframe([], PREDICTION_SCHEMA)
    na_res, _, _ = evaluate_variant(
        gt_df=gt,
        pred_df=empty_preds,
        all_frame_keys=keys,
        protocol="roles",
        eval_cfg=EvaluationConfig(),
        supports_roles=False,
        variant_id="coco@640",
    )
    assert na_res["supported"] is False
    assert na_res["map50"] is None
    assert na_res["per_class"]["player"]["ap50"] is None
    assert pd.isna(na_res["per_class"]["referee"]["recall"])
