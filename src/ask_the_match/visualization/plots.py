"""Matplotlib figures for object detection benchmark comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _plot_grouped_bars(
    labels: list[str],
    series: dict[str, list[float | None]],
    title: str,
    ylabel: str,
    output_path: Path,
    ylim: tuple[float, float] | None = (0.0, 1.05),
) -> Path | None:
    if not labels or not series:
        return None
    fig, ax = plt.subplots(figsize=(max(6.5, len(labels) * 1.9), 4.5))
    x = np.arange(len(labels))
    width = 0.78 / max(1, len(series))
    for i, (name, vals) in enumerate(series.items()):
        plotted = [float(v) if v is not None else 0.0 for v in vals]
        offset = (i - (len(series) - 1) / 2.0) * width
        bars = ax.bar(x + offset, plotted, width=width, label=name)
        for bar, orig in zip(bars, vals, strict=True):
            text = "N/A" if orig is None else f"{orig:.3f}"
            y_pos = 0.02 if orig is None else bar.get_height() + 0.015
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                text,
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    return _save(fig, output_path)


def generate_plots(
    results: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    plots_dir: Path,
) -> list[Path]:
    """Generate benchmark comparison charts and return their paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    variants = sorted(results.keys())
    if not variants:
        return generated

    # 1. mAP comparison (Protocol A — shared)
    shared_variants = [v for v in variants if "shared" in results[v]]
    if shared_variants:
        p = _plot_grouped_bars(
            labels=shared_variants,
            series={
                "mAP50": [results[v]["shared"].get("map50") for v in shared_variants],
                "mAP50-95": [results[v]["shared"].get("map50_95") for v in shared_variants],
            },
            title="Protocol A (Shared Classes): mAP Comparison",
            ylabel="mAP",
            output_path=plots_dir / "map_comparison.png",
        )
        if p:
            generated.append(p)

        # 2. P / R / F1 comparison for canonical person
        p = _plot_grouped_bars(
            labels=shared_variants,
            series={
                "Precision": [
                    results[v]["shared"]["per_class"]["person"].get("precision")
                    for v in shared_variants
                ],
                "Recall": [
                    results[v]["shared"]["per_class"]["person"].get("recall")
                    for v in shared_variants
                ],
                "F1": [
                    results[v]["shared"]["per_class"]["person"].get("f1") for v in shared_variants
                ],
            },
            title="Protocol A (Shared 'person'): Precision, Recall & F1",
            ylabel="Score",
            output_path=plots_dir / "prf_comparison_person.png",
        )
        if p:
            generated.append(p)

        # 3. Per-class AP50 (shared)
        shared_classes = ["person", "ball"]
        p = _plot_grouped_bars(
            labels=shared_classes,
            series={
                v: [results[v]["shared"]["per_class"][c].get("ap50") for c in shared_classes]
                for v in shared_variants
            },
            title="Protocol A: Per-Class AP50",
            ylabel="AP50",
            output_path=plots_dir / "per_class_ap50_shared.png",
        )
        if p:
            generated.append(p)

        # 4. PR curves (shared classes)
        for cls in shared_classes:
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            has_curve = False
            for v in shared_variants:
                curve = results[v]["shared"]["per_class"][cls].get("pr_curve_iou50")
                if curve and curve.get("recall"):
                    ap_val = results[v]["shared"]["per_class"][cls].get("ap50")
                    lbl = f"{v} (AP50={ap_val:.3f})" if ap_val is not None else v
                    ax.plot(curve["recall"], curve["precision"], label=lbl, linewidth=1.8)
                    has_curve = True
            if has_curve:
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.set_title(f"Precision-Recall Curve (Protocol A, {cls}, IoU=0.50)")
                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.05)
                ax.grid(True, linestyle="--", alpha=0.4)
                ax.legend()
                generated.append(_save(fig, plots_dir / f"pr_curve_shared_{cls}.png"))
            else:
                plt.close(fig)

        # 5. Recall by GT box height bins (shared person)
        sample_bins = list(
            results[shared_variants[0]]["shared"]["per_class"]["person"]
            .get("recall_by_height", {})
            .keys()
        )
        if sample_bins:
            p = _plot_grouped_bars(
                labels=sample_bins,
                series={
                    v: [
                        results[v]["shared"]["per_class"]["person"]["recall_by_height"]
                        .get(b, {})
                        .get("recall")
                        for b in sample_bins
                    ]
                    for v in shared_variants
                },
                title="Recall by Ground-Truth Box Height (Shared 'person')",
                ylabel="Recall",
                output_path=plots_dir / "recall_by_height_person.png",
            )
            if p:
                generated.append(p)

    # 6. Protocol B: per-class AP50 & role confusion matrix (role-capable models only)
    role_variants = [v for v in variants if results[v].get("roles", {}).get("supported")]
    if role_variants:
        role_classes = ["player", "goalkeeper", "referee", "ball"]
        p = _plot_grouped_bars(
            labels=role_classes,
            series={
                v: [results[v]["roles"]["per_class"][c].get("ap50") for c in role_classes]
                for v in role_variants
            },
            title="Protocol B (Role-Capable Models): Per-Class AP50",
            ylabel="AP50",
            output_path=plots_dir / "per_class_ap50_roles.png",
        )
        if p:
            generated.append(p)

        for v in role_variants:
            cm = results[v]["roles"].get("role_confusion")
            if not cm:
                continue
            rows_lbl = cm["roles"]
            cols_lbl = [*cm["roles"], "missed"]
            mat = np.array([[cm["matrix"][r][c] for c in cols_lbl] for r in rows_lbl], dtype=float)
            fig, ax = plt.subplots(figsize=(6.0, 4.2))
            im = ax.imshow(mat, cmap="Blues")
            ax.set_xticks(np.arange(len(cols_lbl)))
            ax.set_yticks(np.arange(len(rows_lbl)))
            ax.set_xticklabels(cols_lbl)
            ax.set_yticklabels(rows_lbl)
            ax.set_xlabel("Predicted Role")
            ax.set_ylabel("Ground-Truth Role")
            ax.set_title(f"Role Confusion Matrix ({v})")
            for i in range(len(rows_lbl)):
                for j in range(len(cols_lbl)):
                    ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=10)
            fig.colorbar(im, ax=ax, shrink=0.8)
            safe_v = v.replace("@", "_")
            generated.append(_save(fig, plots_dir / f"role_confusion_{safe_v}.png"))

    # 7. Inference speed comparison (FPS & latency)
    var_meta = metadata.get("variants", [])
    if var_meta:
        v_labels = [vm["variant_id"] for vm in var_meta]
        fps_vals = [vm["timing"].get("inference_fps") or 0.0 for vm in var_meta]
        lat_vals = [vm["timing"].get("latency_mean_ms") or 0.0 for vm in var_meta]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
        ax1.bar(v_labels, fps_vals, color="#2f7ed8")
        ax1.set_title("Inference FPS (Higher is Better)")
        ax1.set_ylabel("Frames / sec")
        ax1.tick_params(axis="x", rotation=20)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        ax2.bar(v_labels, lat_vals, color="#e07b39")
        ax2.set_title("Mean Inference Latency (Lower is Better)")
        ax2.set_ylabel("ms / frame")
        ax2.tick_params(axis="x", rotation=20)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        generated.append(_save(fig, plots_dir / "speed_comparison.png"))

        # 8. Accuracy vs resolution (only when multiple imgsz evaluated)
        unique_res = sorted({int(vm["imgsz"]) for vm in var_meta})
        if len(unique_res) > 1:
            fig, ax = plt.subplots(figsize=(6.8, 4.4))
            by_model: dict[str, list[tuple[int, float]]] = {}
            for vm in var_meta:
                vid = vm["variant_id"]
                mid = vm["model_id"]
                ap_p = (
                    results.get(vid, {})
                    .get("shared", {})
                    .get("per_class", {})
                    .get("person", {})
                    .get("ap50_95")
                )
                if ap_p is not None:
                    by_model.setdefault(mid, []).append((int(vm["imgsz"]), float(ap_p)))
            for mid, pts in sorted(by_model.items()):
                pts_sorted = sorted(pts)
                ax.plot(
                    [pt[0] for pt in pts_sorted],
                    [pt[1] for pt in pts_sorted],
                    marker="o",
                    label=mid,
                )
            ax.set_xlabel("Input Resolution (imgsz)")
            ax.set_ylabel("AP50-95 (Shared 'person')")
            ax.set_title("Accuracy vs. Inference Resolution")
            ax.set_xticks(unique_res)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()
            generated.append(_save(fig, plots_dir / "accuracy_vs_resolution.png"))

    return generated
