"""Orchestrates protocol-level evaluation for a single detector variant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ask_the_match.config import EvaluationConfig
from ask_the_match.evaluation.coco_eval import AREA_RANGES, compute_coco_ap
from ask_the_match.evaluation.metrics import (
    compute_fixed_threshold_metrics,
    compute_role_confusion,
)
from ask_the_match.evaluation.protocols import ROLE_CLASSES, prepare_protocol_data


def _build_per_image_inputs(
    gt_proto: pd.DataFrame,
    pred_proto: pd.DataFrame,
    class_name: str,
    eligible_frames: list[tuple[str, int]],
    protocol: str,
) -> list[dict[str, Any]]:
    if gt_proto.empty:
        gt_cls = gt_proto
    elif protocol == "roles" and class_name != "ball":
        # Include ignored person rows (e.g. role `other`) when evaluating player/goalkeeper/referee.
        is_target = gt_proto["_eval_class"] == class_name
        is_ignored_person = gt_proto["ignore"].astype(bool) & (
            gt_proto["canonical_class_name"] == "person"
        )
        gt_cls = gt_proto[is_target | is_ignored_person]
    else:
        gt_cls = gt_proto[gt_proto["_eval_class"] == class_name]

    pred_cls = (
        pred_proto[pred_proto["_eval_class"] == class_name] if not pred_proto.empty else pred_proto
    )

    gt_groups = (
        {(str(k[0]), int(k[1])): g for k, g in gt_cls.groupby(["clip_id", "frame_id"], sort=False)}
        if not gt_cls.empty
        else {}
    )
    pred_groups = (
        {
            (str(k[0]), int(k[1])): g
            for k, g in pred_cls.groupby(["clip_id", "frame_id"], sort=False)
        }
        if not pred_cls.empty
        else {}
    )

    items: list[dict[str, Any]] = []
    for key in eligible_frames:
        cid, fid = key
        g = gt_groups.get(key)
        p = pred_groups.get(key)
        items.append(
            {
                "clip_id": cid,
                "frame_id": fid,
                "gt_boxes": (
                    g[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
                    if g is not None
                    else np.zeros((0, 4), dtype=np.float64)
                ),
                "gt_ignore": (
                    g["ignore"].to_numpy(dtype=bool)
                    if g is not None
                    else np.zeros((0,), dtype=bool)
                ),
                "pred_boxes": (
                    p[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
                    if p is not None
                    else np.zeros((0, 4), dtype=np.float64)
                ),
                "pred_scores": (
                    p["confidence"].to_numpy(dtype=np.float64)
                    if p is not None
                    else np.zeros((0,), dtype=np.float64)
                ),
                "pred_raw_names": (
                    p["raw_class_name"].astype(str).tolist() if p is not None else []
                ),
            }
        )
    return items


def _mean_defined(values: list[float | None]) -> float | None:
    defined = [v for v in values if v is not None]
    return round(float(np.mean(defined)), 6) if defined else None


def evaluate_variant(
    gt_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    all_frame_keys: list[tuple[str, int]],
    protocol: str,
    eval_cfg: EvaluationConfig,
    supports_roles: bool,
    variant_id: str,
    output_dir: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate one detector variant under Protocol A (`shared`) or Protocol B (`roles`).

    Returns `(metrics_dict, matches_df, merged_preds_df)`.
    """
    ordered_keys = sorted({(str(c), int(f)) for c, f in all_frame_keys})

    if protocol == "roles" and not supports_roles:
        na_result: dict[str, Any] = {
            "variant_id": variant_id,
            "protocol": protocol,
            "supported": False,
            "reason": "Detector does not support football-specific role classification.",
            "operating_conf": eval_cfg.operating_conf,
            "match_iou": eval_cfg.match_iou,
            "ball_policy": eval_cfg.ball_policy,
            "map50": None,
            "map50_95": None,
            "per_class": {
                cls: {
                    "ap50": None,
                    "ap50_95": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "n_gt": None,
                    "n_pred": None,
                    "n_frames": None,
                    "supported": False,
                }
                for cls in ROLE_CLASSES
            },
            "role_confusion": None,
        }
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / f"{protocol}.json").open("w", encoding="utf-8") as fh:
                json.dump(na_result, fh, indent=2)
        return na_result, pd.DataFrame(), pred_df.iloc[0:0].copy()

    gt_proto, pred_proto, classes, eligible_by_class, merged_preds = prepare_protocol_data(
        gt_df=gt_df,
        pred_df=pred_df,
        all_frame_keys=ordered_keys,
        protocol=protocol,
        ball_policy=eval_cfg.ball_policy,
        merge_nms_iou=eval_cfg.merge_nms_iou,
    )

    per_class: dict[str, Any] = {}
    all_match_records: list[dict[str, Any]] = []
    ap50_vals: list[float | None] = []
    ap50_95_vals: list[float | None] = []

    for cls in classes:
        cls_frames = sorted(eligible_by_class[cls])
        if not cls_frames:
            per_class[cls] = {
                "supported": True,
                "eligible": False,
                "reason": "No eligible annotated frames for this class under current policy.",
                "ap50": None,
                "ap50_95": None,
                "ap_by_area": {k: {"ap50": None, "ap50_95": None, "n_gt": 0} for k in AREA_RANGES},
                "precision": None,
                "recall": None,
                "f1": None,
                "tp": None,
                "fp": None,
                "fn": None,
                "n_gt": 0,
                "n_pred": 0,
                "n_frames": 0,
                "per_clip": {},
                "recall_by_height": {},
                "pr_curve_iou50": None,
            }
            continue

        items = _build_per_image_inputs(gt_proto, pred_proto, cls, cls_frames, protocol=protocol)
        ap_all = compute_coco_ap(
            items,
            max_det=eval_cfg.max_det,
            area_range_name="all",
            include_pr_curve=True,
        )
        ap_by_area: dict[str, dict[str, Any]] = {
            "all": {
                "ap50": ap_all["ap50"],
                "ap50_95": ap_all["ap50_95"],
                "n_gt": ap_all["n_gt"],
            }
        }
        for area_name in ("small", "medium", "large"):
            sub_ap = compute_coco_ap(
                items,
                max_det=eval_cfg.max_det,
                area_range_name=area_name,
                include_pr_curve=False,
            )
            ap_by_area[area_name] = {
                "ap50": sub_ap["ap50"],
                "ap50_95": sub_ap["ap50_95"],
                "n_gt": sub_ap["n_gt"],
            }

        fixed, per_clip, by_height, match_records = compute_fixed_threshold_metrics(
            items,
            operating_conf=eval_cfg.operating_conf,
            match_iou=eval_cfg.match_iou,
            class_name=cls,
            height_bins=eval_cfg.height_bins,
        )
        all_match_records.extend(match_records)

        if ap_all["ap50"] is not None:
            ap50_vals.append(ap_all["ap50"])
        if ap_all["ap50_95"] is not None:
            ap50_95_vals.append(ap_all["ap50_95"])

        per_class[cls] = {
            "supported": True,
            "eligible": True,
            "ap50": ap_all["ap50"],
            "ap50_95": ap_all["ap50_95"],
            "ap_by_iou": ap_all["ap_by_iou"],
            "ap_by_area": ap_by_area,
            "pr_curve_iou50": ap_all["pr_curve_iou50"],
            **fixed,
            "per_clip": per_clip,
            "recall_by_height": by_height,
        }

    role_confusion = None
    if protocol == "roles":
        role_confusion = compute_role_confusion(
            gt_df=gt_df,
            pred_df=pred_df,
            all_frame_keys=ordered_keys,
            operating_conf=eval_cfg.operating_conf,
            match_iou=eval_cfg.match_iou,
        )

    result: dict[str, Any] = {
        "variant_id": variant_id,
        "protocol": protocol,
        "supported": True,
        "operating_conf": eval_cfg.operating_conf,
        "match_iou": eval_cfg.match_iou,
        "ball_policy": eval_cfg.ball_policy,
        "merge_nms_iou": eval_cfg.merge_nms_iou if protocol == "shared" else None,
        "n_frames_total": len(ordered_keys),
        "map50": _mean_defined(ap50_vals),
        "map50_95": _mean_defined(ap50_95_vals),
        "evaluated_classes_in_map": [c for c, d in per_class.items() if d.get("ap50") is not None],
        "per_class": per_class,
        "role_confusion": role_confusion,
    }

    matches_df = pd.DataFrame(all_match_records)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / f"{protocol}.json").open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        if not matches_df.empty:
            matches_df.to_parquet(output_dir / f"matches_{protocol}.parquet", index=False)

    return result, matches_df, merged_preds


def flatten_metrics_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten a protocol metrics dict into tidy long-format CSV rows."""
    rows: list[dict[str, Any]] = []
    vid = result["variant_id"]
    proto = result["protocol"]

    for metric_name in ("map50", "map50_95"):
        rows.append(
            {
                "variant_id": vid,
                "protocol": proto,
                "class_name": "ALL",
                "scope": "all",
                "metric": metric_name,
                "value": result.get(metric_name),
                "n_gt": None,
                "n_pred": None,
                "n_frames": result.get("n_frames_total"),
            }
        )

    for cls, d in result.get("per_class", {}).items():
        for metric_name in ("ap50", "ap50_95", "precision", "recall", "f1", "tp", "fp", "fn"):
            rows.append(
                {
                    "variant_id": vid,
                    "protocol": proto,
                    "class_name": cls,
                    "scope": "all",
                    "metric": metric_name,
                    "value": d.get(metric_name),
                    "n_gt": d.get("n_gt"),
                    "n_pred": d.get("n_pred"),
                    "n_frames": d.get("n_frames"),
                }
            )
        for cid, cd in (d.get("per_clip") or {}).items():
            for metric_name in ("precision", "recall", "f1", "tp", "fp", "fn"):
                rows.append(
                    {
                        "variant_id": vid,
                        "protocol": proto,
                        "class_name": cls,
                        "scope": f"clip:{cid}",
                        "metric": metric_name,
                        "value": cd.get(metric_name),
                        "n_gt": cd.get("n_gt"),
                        "n_pred": cd.get("n_pred"),
                        "n_frames": cd.get("n_frames"),
                    }
                )
        for h_bin, hd in (d.get("recall_by_height") or {}).items():
            rows.append(
                {
                    "variant_id": vid,
                    "protocol": proto,
                    "class_name": cls,
                    "scope": f"height:{h_bin}",
                    "metric": "recall",
                    "value": hd.get("recall"),
                    "n_gt": hd.get("n_gt"),
                    "n_pred": None,
                    "n_frames": d.get("n_frames"),
                }
            )
    return rows
