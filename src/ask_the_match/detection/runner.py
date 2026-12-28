"""Batched inference runner producing normalized predictions Parquet and timing JSON."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ask_the_match.config import DetectorConfig
from ask_the_match.datasets.frame_sources import FrameRef
from ask_the_match.detection.base import Detector, InferenceSettings
from ask_the_match.detection.class_mapping import normalize_predictions
from ask_the_match.detection.timing import (
    TimingStats,
    cuda_sync,
    peak_gpu_memory_mb,
    reset_peak_gpu_memory,
)
from ask_the_match.schemas import PREDICTION_SCHEMA, empty_predictions_df, write_parquet

logger = logging.getLogger(__name__)


def run_inference(
    detector: Detector,
    cfg: DetectorConfig,
    frames: Iterable[tuple[FrameRef, np.ndarray]],
    settings: InferenceSettings,
    run_id: str,
    variant_id: str,
    warmup_iters: int = 0,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run batched inference with warm-up, CUDA synchronization, and schema normalization."""
    load_seconds = detector.load_seconds
    if load_seconds is None:
        load_seconds = detector.load()

    timing = TimingStats(
        device=settings.device,
        half=settings.half,
        batch_size=settings.batch_size,
        imgsz=settings.imgsz,
        load_seconds=float(load_seconds),
        warmup_iters=warmup_iters,
        num_frames=0,
        io_seconds=0.0,
    )

    dfs: list[pd.DataFrame] = []
    warmed_up = False
    wall_t0 = time.perf_counter()

    def _process_batch(batch_refs: list[FrameRef], batch_imgs: list[np.ndarray]) -> None:
        nonlocal warmed_up
        if not warmed_up:
            if warmup_iters > 0:
                logger.debug("Running %d warm-up iteration(s) for %s", warmup_iters, variant_id)
                for _ in range(warmup_iters):
                    cuda_sync(settings.device)
                    detector.predict_batch(batch_imgs)
                    cuda_sync(settings.device)
            reset_peak_gpu_memory(settings.device)
            if hasattr(detector, "reset_cursor"):
                detector.reset_cursor()
            warmed_up = True

        cuda_sync(settings.device)
        t0 = time.perf_counter()
        raw_list = detector.predict_batch(batch_imgs)
        cuda_sync(settings.device)
        elapsed = time.perf_counter() - t0
        timing.inference_seconds += elapsed
        timing.num_frames += len(batch_imgs)
        per_img_ms = (elapsed * 1000.0) / len(batch_imgs)
        timing.per_image_ms.extend([per_img_ms] * len(batch_imgs))

        for ref, raw in zip(batch_refs, raw_list, strict=True):
            if raw.speed:
                timing.speed_breakdowns.append(raw.speed)
            dfs.append(
                normalize_predictions(
                    raw=raw,
                    frame_ref=ref,
                    cfg=cfg,
                    run_id=run_id,
                    variant_id=variant_id,
                    imgsz=settings.imgsz,
                )
            )

    buf_refs: list[FrameRef] = []
    buf_imgs: list[np.ndarray] = []
    it = iter(frames)
    while True:
        io_t0 = time.perf_counter()
        try:
            ref, img = next(it)
        except StopIteration:
            timing.io_seconds += time.perf_counter() - io_t0
            break
        timing.io_seconds += time.perf_counter() - io_t0
        buf_refs.append(ref)
        buf_imgs.append(img)
        if len(buf_imgs) >= settings.batch_size:
            _process_batch(buf_refs, buf_imgs)
            buf_refs, buf_imgs = [], []
    if buf_imgs:
        _process_batch(buf_refs, buf_imgs)

    timing.peak_gpu_memory_mb = peak_gpu_memory_mb(settings.device)
    timing.wall_seconds = time.perf_counter() - wall_t0

    pred_df = pd.concat(dfs, ignore_index=True) if dfs else empty_predictions_df()
    # Ensure strict canonical dtypes after concat.
    for col, dtype in PREDICTION_SCHEMA.items():
        pred_df[col] = pred_df[col].astype(dtype)

    timing_dict = timing.to_dict()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_parquet(pred_df, output_dir / "predictions.parquet", PREDICTION_SCHEMA)
        with (output_dir / "timing.json").open("w", encoding="utf-8") as fh:
            json.dump(timing_dict, fh, indent=2)

    return pred_df, timing_dict
