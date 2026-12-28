"""Fixed-threshold metrics, height-bin recall, and role confusion matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ask_the_match.evaluation.matching import greedy_match


def safe_prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Compute precision, recall, and F1 using `None` (`N/A`) when denominators are zero."""
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1: float | None = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
    }


def compute_fixed_threshold_metrics(
    per_image_data: list[dict[str, Any]],
    operating_conf: float,
    match_iou: float,
    class_name: str,
    height_bins: list[float] | None = None,
) -> tuple[
    dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]
]:
    """Evaluate fixed-threshold P/R/F1 globally, per clip, and by GT height bins.

    Also returns per-box match records (`tp`, `fp`, `ignored`, `fn`) for qualitative overlays.
    """
    bins = height_bins or [0.0, 32.0, 64.0, 128.0, 100000.0]
    total_tp = total_fp = total_fn = total_ign = 0
    clip_counts: dict[str, list[int]] = {}  # clip_id -> [tp, fp, fn, n_gt, n_pred, n_frames]
    bin_labels = [
        f"{int(bins[i])}-{int(bins[i + 1])}px" if i < len(bins) - 2 else f">={int(bins[i])}px"
        for i in range(len(bins) - 1)
    ]
    bin_counts: dict[str, list[int]] = {lbl: [0, 0] for lbl in bin_labels}  # [matched, total_gt]
    match_records: list[dict[str, Any]] = []

    for item in per_image_data:
        clip_id = str(item["clip_id"])
        frame_id = int(item["frame_id"])
        gt_b = np.asarray(item["gt_boxes"], dtype=np.float64).reshape(-1, 4)
        gt_i = np.asarray(item["gt_ignore"], dtype=bool)
        p_b_all = np.asarray(item["pred_boxes"], dtype=np.float64).reshape(-1, 4)
        p_s_all = np.asarray(item["pred_scores"], dtype=np.float64)
        p_raw_names = item.get("pred_raw_names")

        keep = p_s_all >= operating_conf
        p_b = p_b_all[keep]
        p_s = p_s_all[keep]
        p_names = (
            [p_raw_names[i] for i in np.flatnonzero(keep)] if p_raw_names is not None else None
        )

        mr = greedy_match(gt_b, gt_i, p_b, p_s, iou_thr=match_iou)
        tp = int((mr.pred_status == "tp").sum())
        fp = int((mr.pred_status == "fp").sum())
        ign = int((mr.pred_status == "ignored").sum())
        fn = int(len(mr.fn_gt_indices))

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_ign += ign

        cc = clip_counts.setdefault(clip_id, [0, 0, 0, 0, 0, 0])
        cc[0] += tp
        cc[1] += fp
        cc[2] += fn
        cc[3] += int((~gt_i).sum())
        cc[4] += int(len(p_b))
        cc[5] += 1

        # Track height-bin recall on non-ignored GT boxes.
        fn_set = set(int(i) for i in mr.fn_gt_indices)
        for g_idx in range(len(gt_b)):
            if gt_i[g_idx]:
                continue
            h = float(gt_b[g_idx, 3] - gt_b[g_idx, 1])
            for b_idx, lbl in enumerate(bin_labels):
                if bins[b_idx] <= h < bins[b_idx + 1]:
                    bin_counts[lbl][1] += 1
                    if g_idx not in fn_set:
                        bin_counts[lbl][0] += 1
                    break

        for p_pos in range(len(mr.pred_order)):
            orig_p = int(mr.pred_order[p_pos])
            x1, y1, x2, y2 = (float(v) for v in p_b[orig_p])
            match_records.append(
                {
                    "clip_id": clip_id,
                    "frame_id": frame_id,
                    "class_name": class_name,
                    "raw_class_name": p_names[orig_p] if p_names is not None else class_name,
                    "status": str(mr.pred_status[p_pos]),
                    "confidence": float(p_s[orig_p]),
                    "iou": float(mr.pred_ious[p_pos]),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

        for g_idx in mr.fn_gt_indices:
            x1, y1, x2, y2 = (float(v) for v in gt_b[int(g_idx)])
            match_records.append(
                {
                    "clip_id": clip_id,
                    "frame_id": frame_id,
                    "class_name": class_name,
                    "raw_class_name": class_name,
                    "status": "fn",
                    "confidence": None,
                    "iou": 0.0,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    overall = safe_prf(total_tp, total_fp, total_fn)
    overall["ignored_preds"] = total_ign
    overall["n_gt"] = total_tp + total_fn
    overall["n_pred"] = total_tp + total_fp + total_ign
    overall["n_frames"] = len(per_image_data)

    per_clip: dict[str, dict[str, Any]] = {}
    for cid in sorted(clip_counts.keys()):
        tp_c, fp_c, fn_c, n_gt_c, n_pred_c, n_fr_c = clip_counts[cid]
        entry = safe_prf(tp_c, fp_c, fn_c)
        entry["n_gt"] = n_gt_c
        entry["n_pred"] = n_pred_c
        entry["n_frames"] = n_fr_c
        per_clip[cid] = entry

    by_height: dict[str, dict[str, Any]] = {}
    for lbl in bin_labels:
        matched, total = bin_counts[lbl]
        by_height[lbl] = {
            "matched": matched,
            "n_gt": total,
            "recall": round(matched / total, 6) if total > 0 else None,
        }

    return overall, per_clip, by_height, match_records


def compute_role_confusion(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    all_frame_keys: list[tuple[str, int]],
    operating_conf: float,
    match_iou: float,
) -> dict[str, Any]:
    """Build a role confusion matrix via class-agnostic matching across person roles."""
    roles = ["player", "goalkeeper", "referee"]
    matrix: dict[str, dict[str, int]] = {
        gt_r: {pred_r: 0 for pred_r in [*roles, "missed"]} for gt_r in roles
    }
    unmatched_pred: dict[str, int] = {r: 0 for r in roles}

    gt_persons = (
        gt_df[
            (gt_df["canonical_class_name"] == "person")
            & (~gt_df["ignore"].astype(bool))
            & (gt_df["role_class_name"].isin(roles))
        ]
        if not gt_df.empty
        else gt_df
    )
    pred_persons = (
        pred_df[
            (pred_df["confidence"] >= operating_conf) & (pred_df["role_class_name"].isin(roles))
        ]
        if not pred_df.empty
        else pred_df
    )

    gt_groups = (
        {k: g for k, g in gt_persons.groupby(["clip_id", "frame_id"], sort=False)}
        if not gt_persons.empty
        else {}
    )
    pred_groups = (
        {k: g for k, g in pred_persons.groupby(["clip_id", "frame_id"], sort=False)}
        if not pred_persons.empty
        else {}
    )

    for key in all_frame_keys:
        g_df = gt_groups.get(key)
        p_df = pred_groups.get(key)
        gt_b = (
            g_df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
            if g_df is not None
            else np.zeros((0, 4))
        )
        gt_r = g_df["role_class_name"].astype(str).tolist() if g_df is not None else []
        gt_ign = np.zeros((len(gt_b),), dtype=bool)
        p_b = (
            p_df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
            if p_df is not None
            else np.zeros((0, 4))
        )
        p_s = p_df["confidence"].to_numpy(dtype=float) if p_df is not None else np.zeros((0,))
        p_r = p_df["role_class_name"].astype(str).tolist() if p_df is not None else []

        mr = greedy_match(gt_b, gt_ign, p_b, p_s, iou_thr=match_iou)
        for p_pos in range(len(mr.pred_order)):
            orig_p = int(mr.pred_order[p_pos])
            g_idx = int(mr.pred_matched_gt[p_pos])
            if g_idx >= 0:
                matrix[gt_r[g_idx]][p_r[orig_p]] += 1
            else:
                unmatched_pred[p_r[orig_p]] += 1
        for g_idx in mr.fn_gt_indices:
            matrix[gt_r[int(g_idx)]]["missed"] += 1

    return {
        "roles": roles,
        "operating_conf": operating_conf,
        "match_iou": match_iou,
        "matrix": matrix,
        "unmatched_predictions": unmatched_pred,
    }
