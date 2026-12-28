"""Protocol A (shared classes + merge NMS) and Protocol B (football roles) preparation."""

from __future__ import annotations

import pandas as pd

from ask_the_match.geometry import nms_indices
from ask_the_match.schemas import PREDICTION_SCHEMA, empty_predictions_df

SHARED_CLASSES = ["person", "ball"]
ROLE_CLASSES = ["player", "goalkeeper", "referee", "ball"]


def frame_key_series(df: pd.DataFrame) -> pd.Series:
    """Build stable `(clip_id, frame_id)` string keys for grouping."""
    if df.empty:
        return pd.Series(dtype="string")
    return df["clip_id"].astype(str) + "::" + df["frame_id"].astype(str)


def eligible_ball_frame_keys(
    gt_df: pd.DataFrame,
    all_frame_keys: list[tuple[str, int]],
    policy: str = "clip_has_ball_annotations",
) -> set[tuple[str, int]]:
    """Determine which `(clip_id, frame_id)` pairs are eligible for ball evaluation."""
    if gt_df.empty:
        return set()
    ball_gt = gt_df[(gt_df["canonical_class_name"] == "ball") & (~gt_df["ignore"].astype(bool))]
    if ball_gt.empty:
        return set()

    if policy == "frames_with_ball_annotations":
        return set(
            zip(ball_gt["clip_id"].astype(str), ball_gt["frame_id"].astype(int), strict=True)
        )
    if policy == "clip_has_ball_annotations":
        ball_clips = set(ball_gt["clip_id"].astype(str).unique())
        return {(cid, fid) for cid, fid in all_frame_keys if cid in ball_clips}
    raise ValueError(
        f"Unsupported ball_policy '{policy}'. Expected 'clip_has_ball_annotations' "
        "or 'frames_with_ball_annotations'."
    )


def apply_merge_nms(pred_df: pd.DataFrame, iou_threshold: float) -> pd.DataFrame:
    """Apply identical class-agnostic NMS within each canonical class and frame.

    Removes overlapping cross-role duplicates (e.g., `player` + `referee` on the same
    person) when evaluating Protocol A (shared classes).
    """
    if pred_df.empty:
        return empty_predictions_df()

    kept_parts: list[pd.DataFrame] = []
    for _, group in pred_df.groupby(["clip_id", "frame_id", "canonical_class_name"], sort=False):
        if len(group) <= 1:
            kept_parts.append(group)
            continue
        boxes = group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        scores = group["confidence"].to_numpy(dtype=float)
        keep_idx = nms_indices(boxes, scores, iou_threshold=iou_threshold)
        kept_parts.append(group.iloc[keep_idx])

    merged = pd.concat(kept_parts, ignore_index=True)
    for col, dtype in PREDICTION_SCHEMA.items():
        merged[col] = merged[col].astype(dtype)
    return merged


def prepare_protocol_data(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    all_frame_keys: list[tuple[str, int]],
    protocol: str,
    ball_policy: str = "clip_has_ball_annotations",
    merge_nms_iou: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, set[tuple[str, int]]], pd.DataFrame]:
    """Prepare filtered GT, predictions, classes, and per-class eligible frames for a protocol.

    Returns `(gt_proto, pred_proto, classes, eligible_frames_by_class, merged_preds_df)`.
    For Protocol A (`shared`), `merged_preds_df` holds the derived post-merge-NMS predictions.
    """
    frame_set = set(all_frame_keys)
    ball_frames = eligible_ball_frame_keys(gt_df, all_frame_keys, policy=ball_policy)

    if protocol == "shared":
        classes = list(SHARED_CLASSES)
        merged_preds = apply_merge_nms(pred_df, iou_threshold=merge_nms_iou)
        gt_work = gt_df.copy()
        gt_work["_eval_class"] = gt_work["canonical_class_name"].astype("string")
        pred_work = merged_preds.copy()
        pred_work["_eval_class"] = pred_work["canonical_class_name"].astype("string")
        eligible_by_class = {
            "person": set(frame_set),
            "ball": ball_frames,
        }
    elif protocol == "roles":
        classes = list(ROLE_CLASSES)
        merged_preds = pred_df.copy()
        gt_work = gt_df.copy()
        # Non-ignored person roles use `role_class_name`; ignored rows ("other") stay
        # present as ignore=True for person roles via special handling in evaluate.py.
        gt_work["_eval_class"] = gt_work["role_class_name"].astype("string")
        pred_work = pred_df.copy()
        pred_work["_eval_class"] = pred_work["role_class_name"].astype("string")
        eligible_by_class = {
            "player": set(frame_set),
            "goalkeeper": set(frame_set),
            "referee": set(frame_set),
            "ball": ball_frames,
        }
    else:
        raise ValueError(f"Unknown evaluation protocol '{protocol}'. Expected 'shared' or 'roles'.")

    # Drop ball predictions on non-eligible frames so they cannot inflate FPs.
    if not pred_work.empty:
        is_ball = pred_work["_eval_class"] == "ball"
        if is_ball.any():
            keep_mask = ~is_ball
            ball_keys = list(
                zip(
                    pred_work["clip_id"].astype(str), pred_work["frame_id"].astype(int), strict=True
                )
            )
            ball_ok = pd.Series(
                [k in ball_frames for k in ball_keys],
                index=pred_work.index,
                dtype=bool,
            )
            pred_work = pred_work[keep_mask | ball_ok].copy()

    if not gt_work.empty:
        is_ball_gt = gt_work["_eval_class"] == "ball"
        if is_ball_gt.any():
            keep_mask = ~is_ball_gt
            ball_keys = list(
                zip(gt_work["clip_id"].astype(str), gt_work["frame_id"].astype(int), strict=True)
            )
            ball_ok = pd.Series(
                [k in ball_frames for k in ball_keys],
                index=gt_work.index,
                dtype=bool,
            )
            gt_work = gt_work[keep_mask | ball_ok].copy()

    return gt_work, pred_work, classes, eligible_by_class, merged_preds
