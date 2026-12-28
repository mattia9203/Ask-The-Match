"""Visualization utilities for overlays, qualitative failure analysis, plots, and reports."""

from ask_the_match.visualization.draw import (
    draw_gt_boxes,
    draw_match_overlays,
    draw_predictions,
    side_by_side,
)
from ask_the_match.visualization.plots import generate_plots
from ask_the_match.visualization.qualitative import generate_qualitative_outputs
from ask_the_match.visualization.report import generate_run_report

__all__ = [
    "draw_gt_boxes",
    "draw_match_overlays",
    "draw_predictions",
    "generate_plots",
    "generate_qualitative_outputs",
    "generate_run_report",
    "side_by_side",
]
