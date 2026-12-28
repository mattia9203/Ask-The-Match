"""End-to-end benchmark preparation, multi-detector inference, and evaluation."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from ask_the_match.benchmark.run_dir import create_run_dir
from ask_the_match.config import (
    BenchmarkConfig,
    DetectorConfig,
    load_detector_config,
)
from ask_the_match.datasets.frame_sources import FrameRef
from ask_the_match.datasets.manifest import (
    Manifest,
    build_manifest,
    load_manifest,
    save_manifest,
)
from ask_the_match.datasets.soccernet_gsr import FrameInfo, SoccerNetGSRDataset
from ask_the_match.detection import InferenceSettings, build_detector
from ask_the_match.detection.runner import run_inference
from ask_the_match.detection.timing import resolve_device, resolve_half
from ask_the_match.env_info import collect_env_info
from ask_the_match.evaluation.evaluate import evaluate_variant, flatten_metrics_rows
from ask_the_match.paths import outputs_dir, resolve_path
from ask_the_match.schemas import (
    GT_SCHEMA,
    PREDICTION_SCHEMA,
    read_parquet,
    write_parquet,
)

logger = logging.getLogger(__name__)


def _iter_manifest_frames(
    ordered_frames: list[FrameInfo],
    clip_id_by_path: dict[Path, str],
) -> Iterator[tuple[FrameRef, np.ndarray]]:
    for fi in ordered_frames:
        img = cv2.imread(str(fi.file_path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"Failed to read manifest frame image: {fi.file_path}")
        ref = FrameRef(
            clip_id=clip_id_by_path[fi.file_path],
            frame_id=fi.frame_id,
            image_id=fi.image_id,
            timestamp_ms=fi.timestamp_ms,
            path=fi.file_path,
        )
        yield ref, img


def _build_frame_lookup(
    dataset: SoccerNetGSRDataset,
    manifest: Manifest,
    subset_name: str,
) -> tuple[pd.DataFrame, dict[str, bool], list[FrameInfo], dict[Path, str]]:
    clips_frames = manifest.evaluation_clip_frames(subset_name)
    gt_df, ball_by_clip, ordered_frames = dataset.gt_dataframe(clips_frames)
    clip_id_by_path: dict[Path, str] = {}
    for cid in sorted(clips_frames.keys()):
        split, fids = clips_frames[cid]
        clip = dataset.load_clip(split, cid)
        wanted = set(fids)
        for fi in clip.frames:
            if fi.frame_id in wanted:
                clip_id_by_path[fi.file_path] = cid
    # Sort deterministically by (clip_id, frame_id) so every detector sees the exact same order.
    ordered_frames.sort(key=lambda fi: (clip_id_by_path[fi.file_path], fi.frame_id))
    return gt_df, ball_by_clip, ordered_frames, clip_id_by_path


def prepare_benchmark_manifest(
    cfg: BenchmarkConfig, base_dir: Path | None = None
) -> tuple[Manifest, Path]:
    """Build and persist the benchmark manifest JSON."""
    dataset_root = resolve_path(cfg.dataset.root, base=base_dir)
    dataset = SoccerNetGSRDataset(dataset_root, split_dirs=cfg.dataset.splits)
    manifest = build_manifest(dataset, cfg)
    manifest_path = resolve_path(cfg.manifest.path, base=base_dir)
    save_manifest(manifest, manifest_path)
    logger.info(
        "Saved manifest (%s) to %s — eval subset '%s': %d clips, %d frames, match overlap=%s",
        manifest.manifest_hash[:12],
        manifest_path,
        manifest.evaluate_subset,
        manifest.subsets[manifest.evaluate_subset].num_clips,
        manifest.subsets[manifest.evaluate_subset].num_frames,
        manifest.match_overlap["status"],
    )
    return manifest, manifest_path


def _load_detector_configs(
    cfg: BenchmarkConfig,
    models_filter: list[str] | None,
    base_dir: Path | None = None,
) -> list[DetectorConfig]:
    det_cfgs = [load_detector_config(resolve_path(p, base=base_dir)) for p in cfg.detectors]
    if models_filter:
        wanted = {m.strip() for m in models_filter if m.strip()}
        det_cfgs = [d for d in det_cfgs if d.model_id in wanted]
        if not det_cfgs:
            raise ValueError(f"No configured detectors matched filter: {sorted(wanted)}")
    return det_cfgs


def evaluate_run(
    run_dir: Path,
    model_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate all (or selected) predicted variants inside an existing run directory."""
    with (run_dir / "config.yaml").open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    cfg = BenchmarkConfig.model_validate(raw_cfg)
    manifest = load_manifest(run_dir / "manifest.json")
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    gt_df = read_parquet(run_dir / "ground_truth.parquet", GT_SCHEMA)

    subset_name = metadata.get("evaluated_subset", manifest.evaluate_subset)
    clips_frames = manifest.evaluation_clip_frames(subset_name)
    all_frame_keys = [
        (cid, int(fid)) for cid, (_, fids) in sorted(clips_frames.items()) for fid in fids
    ]

    det_meta_by_model = {m["model_id"]: m for m in metadata.get("models", [])}
    preds_root = run_dir / "predictions"
    variant_dirs = sorted(p for p in preds_root.iterdir() if p.is_dir())

    tidy_rows: list[dict[str, Any]] = []
    results_index: dict[str, dict[str, Any]] = {}

    for vdir in variant_dirs:
        variant_id = vdir.name
        model_id = variant_id.split("@", 1)[0]
        if model_filter and model_id not in model_filter and variant_id not in model_filter:
            continue
        pred_path = vdir / "predictions.parquet"
        if not pred_path.is_file():
            continue
        pred_df = read_parquet(pred_path, PREDICTION_SCHEMA)
        model_info = det_meta_by_model.get(model_id, {})
        supports_roles = bool(model_info.get("supports_roles", False))

        metrics_dir = run_dir / "metrics" / variant_id
        results_index[variant_id] = {}
        for proto in cfg.evaluation.protocols:
            res, _matches_df, merged_df = evaluate_variant(
                gt_df=gt_df,
                pred_df=pred_df,
                all_frame_keys=all_frame_keys,
                protocol=proto,
                eval_cfg=cfg.evaluation,
                supports_roles=supports_roles,
                variant_id=variant_id,
                output_dir=metrics_dir,
            )
            results_index[variant_id][proto] = res
            tidy_rows.extend(flatten_metrics_rows(res))
            if proto == "shared":
                write_parquet(
                    merged_df,
                    vdir / "predictions_merged_shared.parquet",
                    PREDICTION_SCHEMA,
                )

    metrics_df = pd.DataFrame(tidy_rows)
    metrics_df.to_csv(run_dir / "metrics.csv", index=False)
    return results_index


def run_benchmark(
    cfg: BenchmarkConfig,
    manifest: Manifest | None = None,
    models_filter: list[str] | None = None,
    device_override: str | None = None,
    subset_override: str | None = None,
    base_dir: Path | None = None,
    base_outputs_dir: Path | None = None,
    cli_args: dict[str, Any] | None = None,
) -> tuple[str, Path, dict[str, Any]]:
    """Run inference for every `(detector x imgsz)` variant, then evaluate and report."""
    if manifest is None:
        manifest_path = resolve_path(cfg.manifest.path, base=base_dir)
        if manifest_path.is_file():
            manifest = load_manifest(manifest_path)
        else:
            manifest, _ = prepare_benchmark_manifest(cfg, base_dir=base_dir)

    subset_name = subset_override or manifest.evaluate_subset
    dataset_root = resolve_path(cfg.dataset.root, base=base_dir)
    dataset = SoccerNetGSRDataset(dataset_root, split_dirs=cfg.dataset.splits)
    gt_df, ball_by_clip, ordered_frames, clip_id_by_path = _build_frame_lookup(
        dataset, manifest, subset_name
    )

    det_cfgs = _load_detector_configs(cfg, models_filter, base_dir=base_dir)
    device = resolve_device(device_override or cfg.inference.device)
    half = resolve_half(cfg.inference.half, device)

    run_id, run_dir = create_run_dir(cfg.name, base_outputs_dir=base_outputs_dir or outputs_dir())
    logger.info(
        "Created benchmark run %s at %s (device=%s, half=%s)", run_id, run_dir, device, half
    )

    # Save resolved config, manifest copy, and GT parquet.
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, sort_keys=False)
    save_manifest(manifest, run_dir / "manifest.json")
    write_parquet(gt_df, run_dir / "ground_truth.parquet", GT_SCHEMA)

    model_metadata_list: list[dict[str, Any]] = []
    variants_list: list[dict[str, Any]] = []

    for det_cfg in det_cfgs:
        # Ensure we record model-level metadata even when sweeping multiple resolutions.
        recorded_model = False
        for imgsz in cfg.inference.imgsz_list:
            variant_id = f"{det_cfg.model_id}@{imgsz}"
            settings = InferenceSettings(
                imgsz=imgsz,
                conf=cfg.inference.conf_collect,
                iou=cfg.inference.nms_iou,
                max_det=cfg.inference.max_det,
                device=device,
                half=half,
                batch_size=cfg.inference.batch_size,
            )
            detector = build_detector(det_cfg, settings)
            detector.load()
            if not recorded_model:
                model_metadata_list.append(detector.metadata())
                recorded_model = True

            logger.info("Running inference for %s on %d frames...", variant_id, len(ordered_frames))
            vdir = run_dir / "predictions" / variant_id
            frames_iter = _iter_manifest_frames(ordered_frames, clip_id_by_path)
            _, timing_dict = run_inference(
                detector=detector,
                cfg=det_cfg,
                frames=frames_iter,
                settings=settings,
                run_id=run_id,
                variant_id=variant_id,
                warmup_iters=cfg.inference.warmup_iters,
                output_dir=vdir,
            )
            variants_list.append(
                {
                    "variant_id": variant_id,
                    "model_id": det_cfg.model_id,
                    "display_name": det_cfg.display_name,
                    "supports_roles": det_cfg.supports_roles,
                    "imgsz": imgsz,
                    "timing": timing_dict,
                }
            )

    metadata = {
        "run_id": run_id,
        "benchmark_name": cfg.name,
        "evaluated_subset": subset_name,
        "manifest_hash": manifest.manifest_hash,
        "match_overlap": manifest.match_overlap,
        "ball_annotated_clips": ball_by_clip,
        "num_frames": len(ordered_frames),
        "device": device,
        "half": half,
        "cli_args": cli_args or {},
        "environment": collect_env_info(cwd=base_dir),
        "models": model_metadata_list,
        "variants": variants_list,
    }
    with (run_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    results = evaluate_run(run_dir)
    # Generate plots, qualitative overlays, and final report.
    from ask_the_match.visualization.report import generate_run_report  # noqa: PLC0415

    generate_run_report(run_dir, cfg=cfg)
    return run_id, run_dir, results
