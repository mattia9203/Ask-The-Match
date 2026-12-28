"""Detection evaluation protocols, IoU matching, COCO AP, and fixed-threshold metrics."""

from ask_the_match.evaluation.coco_eval import compute_coco_ap
from ask_the_match.evaluation.evaluate import evaluate_variant, flatten_metrics_rows
from ask_the_match.evaluation.matching import MatchResult, greedy_match
from ask_the_match.evaluation.protocols import (
    ROLE_CLASSES,
    SHARED_CLASSES,
    apply_merge_nms,
    eligible_ball_frame_keys,
    prepare_protocol_data,
)

__all__ = [
    "MatchResult",
    "ROLE_CLASSES",
    "SHARED_CLASSES",
    "apply_merge_nms",
    "compute_coco_ap",
    "eligible_ball_frame_keys",
    "evaluate_variant",
    "flatten_metrics_rows",
    "greedy_match",
    "prepare_protocol_data",
]
