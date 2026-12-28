"""Markdown and CSV comparison report generation for a benchmark run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ask_the_match.config import BenchmarkConfig
from ask_the_match.datasets.manifest import load_manifest
from ask_the_match.visualization.plots import generate_plots
from ask_the_match.visualization.qualitative import generate_qualitative_outputs


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data available._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def _load_results_from_disk(run_dir: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    metrics_root = run_dir / "metrics"
    if not metrics_root.is_dir():
        return results
    for vdir in sorted(p for p in metrics_root.iterdir() if p.is_dir()):
        results[vdir.name] = {}
        for proto_file in sorted(vdir.glob("*.json")):
            results[vdir.name][proto_file.stem] = json.loads(proto_file.read_text(encoding="utf-8"))
    return results


def generate_run_report(
    run_dir: Path,
    cfg: BenchmarkConfig | None = None,
    with_qualitative: bool = True,
    make_video: bool = False,
) -> Path:
    """Build comparison CSV/MD, plots, qualitative examples, and `report.md`."""
    if cfg is None:
        cfg = BenchmarkConfig.model_validate(
            yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        )
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    manifest = load_manifest(run_dir / "manifest.json")
    results = _load_results_from_disk(run_dir)

    timing_by_variant = {v["variant_id"]: v["timing"] for v in metadata.get("variants", [])}
    meta_by_variant = {v["variant_id"]: v for v in metadata.get("variants", [])}

    # Build primary comparison table (Protocol A — shared classes).
    primary_rows: list[dict[str, Any]] = []
    for vid in sorted(results.keys()):
        shared = results[vid].get("shared", {})
        person = shared.get("per_class", {}).get("person", {})
        ball = shared.get("per_class", {}).get("ball", {})
        timing = timing_by_variant.get(vid, {})
        vm = meta_by_variant.get(vid, {})
        primary_rows.append(
            {
                "Model": vid,
                "imgsz": vm.get("imgsz", "N/A"),
                "Frames": shared.get("n_frames_total", "N/A"),
                "GT Person": person.get("n_gt", "N/A"),
                "AP50 Person": _fmt(person.get("ap50")),
                "AP50-95 Person": _fmt(person.get("ap50_95")),
                "Precision": _fmt(person.get("precision")),
                "Recall": _fmt(person.get("recall")),
                "F1": _fmt(person.get("f1")),
                "AP50 Ball": _fmt(ball.get("ap50")),
                "AP50-95 Ball": _fmt(ball.get("ap50_95")),
                "FPS": _fmt(timing.get("inference_fps"), 2),
                "Latency ms (mean)": _fmt(timing.get("latency_mean_ms"), 2),
                "Latency ms (med)": _fmt(timing.get("latency_median_ms"), 2),
                "Peak GPU MB": _fmt(timing.get("peak_gpu_memory_mb"), 1),
            }
        )
    comparison_df = pd.DataFrame(primary_rows)
    comparison_df.to_csv(run_dir / "comparison.csv", index=False)
    comparison_md = _df_to_md(comparison_df)
    (run_dir / "comparison.md").write_text(comparison_md + "\n", encoding="utf-8")

    # Protocol B table (role-specific; N/A for non-role detectors).
    role_rows: list[dict[str, Any]] = []
    for vid in sorted(results.keys()):
        roles = results[vid].get("roles", {})
        pc = roles.get("per_class", {})
        row: dict[str, Any] = {
            "Model": vid,
            "Supports Roles": "Yes" if roles.get("supported") else "No",
        }
        for cls in ("player", "goalkeeper", "referee", "ball"):
            d = pc.get(cls, {})
            row[f"AP50 {cls}"] = _fmt(d.get("ap50"))
            row[f"AP50-95 {cls}"] = _fmt(d.get("ap50_95"))
            row[f"R {cls}"] = _fmt(d.get("recall"))
        role_rows.append(row)
    role_df = pd.DataFrame(role_rows)

    # Height-bin recall table (shared person).
    height_rows: list[dict[str, Any]] = []
    for vid in sorted(results.keys()):
        rbh = (
            results[vid]
            .get("shared", {})
            .get("per_class", {})
            .get("person", {})
            .get("recall_by_height", {})
        )
        for h_bin, d in rbh.items():
            height_rows.append(
                {
                    "Model": vid,
                    "Height Bin": h_bin,
                    "GT Count": d.get("n_gt", 0),
                    "Recall": _fmt(d.get("recall")),
                }
            )
    height_df = pd.DataFrame(height_rows)

    # Per-clip table (shared person).
    clip_rows: list[dict[str, Any]] = []
    for vid in sorted(results.keys()):
        pc_map = (
            results[vid]
            .get("shared", {})
            .get("per_class", {})
            .get("person", {})
            .get("per_clip", {})
        )
        for cid, d in pc_map.items():
            clip_rows.append(
                {
                    "Model": vid,
                    "Clip": cid,
                    "Frames": d.get("n_frames", 0),
                    "GT": d.get("n_gt", 0),
                    "TP": d.get("tp", 0),
                    "FP": d.get("fp", 0),
                    "FN": d.get("fn", 0),
                    "Precision": _fmt(d.get("precision")),
                    "Recall": _fmt(d.get("recall")),
                    "F1": _fmt(d.get("f1")),
                }
            )
    clip_df = pd.DataFrame(clip_rows)

    # Generate plots & qualitative examples.
    plot_paths = generate_plots(results, metadata, run_dir / "plots")
    qual_paths: list[Path] = []
    if with_qualitative:
        qual_paths = generate_qualitative_outputs(run_dir, cfg=cfg, make_video=make_video)

    env = metadata.get("environment", {})
    hw = env.get("hardware", {})
    eval_sub = manifest.subsets.get(metadata.get("evaluated_subset", manifest.evaluate_subset))
    ball_clips_count = sum(1 for v in metadata.get("ball_annotated_clips", {}).values() if v)
    total_clips_count = len(metadata.get("ball_annotated_clips", {}))

    eval_subset_name = metadata.get("evaluated_subset")
    gpu_label = hw.get("gpu_name") or "None (CPU/MPS)"
    git_info = env.get("git", {})
    lines = [
        f"# Object Detection Benchmark Report — `{metadata['run_id']}`",
        "",
        f"- **Benchmark config:** `{cfg.name}`",
        f"- **Manifest hash:** `{manifest.manifest_hash[:16]}` (`{eval_subset_name}` subset)",
        f"- **Match overlap status:** `{manifest.match_overlap.get('status')}`",
        f"- **Frames evaluated:** {metadata.get('num_frames')} across {total_clips_count} clip(s)",
        f"- **Clips with ball annotations:** {ball_clips_count}/{total_clips_count} "
        f"(policy: `{cfg.evaluation.ball_policy}`)",
        f"- **Operating point:** `conf >= {cfg.evaluation.operating_conf}`, "
        f"`IoU >= {cfg.evaluation.match_iou}`, `merge_nms_iou = {cfg.evaluation.merge_nms_iou}`",
        f"- **Device / precision:** `{metadata.get('device')}` / `half={metadata.get('half')}`",
        f"- **Hardware:** {env.get('os')} {env.get('machine')} · Python {env.get('python')} "
        f"· GPU: {gpu_label}",
        f"- **Git commit:** `{git_info.get('commit') or 'N/A'}` (dirty: `{git_info.get('dirty')}`)",
        "",
        "> **Note:** If this run used `configs/benchmarks/smoke.yaml`, treat metrics strictly "
        "as a pipeline sanity check rather than a final benchmark comparison.",
        "",
        "## 1. Protocol A — Shared Class Comparison",
        "",
        "Football-specific roles (`player`, `goalkeeper`, `referee`) are merged into canonical "
        "`person` with identical class-agnostic merge NMS applied to all detectors.",
        "",
        comparison_md,
        "",
        "## 2. Protocol B — Football-Specific Role Evaluation",
        "",
        "Detectors that do not predict football roles are marked `N/A` (never zero).",
        "",
        _df_to_md(role_df),
        "",
        "## 3. Small / Distant Object Recall (GT Height Bins, Shared `person`)",
        "",
        _df_to_md(height_df),
        "",
        "## 4. Per-Clip Summary (Shared `person`)",
        "",
        _df_to_md(clip_df),
        "",
        "## 5. Model Provenance & Timing",
        "",
    ]

    for m in metadata.get("models", []):
        w = m.get("weights", {})
        lines.append(
            f"- **{m['model_id']}** (`{m.get('backend')}`, license `{m.get('license')}`): "
            f"source=`{w.get('source')}`, sha256=`{str(w.get('sha256') or 'N/A')[:16]}`"
        )
    lines.append("")
    if plot_paths:
        lines.append("## 6. Generated Plots")
        lines.append("")
        for p in plot_paths:
            lines.append(f"![{p.stem}](plots/{p.name})")
        lines.append("")
    if qual_paths:
        lines.append("## 7. Qualitative Overlays")
        lines.append("")
        for p in qual_paths:
            lines.append(f"- [{p.name}](qualitative/{p.name})")
        lines.append("")

    lines.extend(
        [
            "## 8. Limitations & Methodological Notes",
            "",
            "- **Pretraining overlap:** Potential overlap between "
            "`martinjolif/yolo-football-player-detection` training data (Roboflow Universe) and "
            "SoccerNet-GSR-2024 cannot be completely ruled out; see `docs/DATASETS_AND_MODELS.md`.",
            "- **Unannotated spectators:** Spectators outside the pitch are generally unannotated "
            "in SoccerNet-GSR and therefore count as false positives (particularly impacting "
            "general-purpose COCO `person`).",
            "- **Ball availability:** Ball metrics are reported only on eligible frames under "
            "the configured policy and marked `N/A` when no ball annotations exist.",
            "- **Do not redistribute footage:** Keep qualitative overlays and generated videos "
            "local.",
        ]
    )
    if eval_sub is not None:
        lines.append(
            f"- **Evaluated clip count:** {eval_sub.num_clips} clip(s), "
            f"{eval_sub.num_frames} frame(s)."
        )

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
