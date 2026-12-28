"""Device selection, CUDA synchronization, and inference timing statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def resolve_device(requested: str = "auto") -> str:
    """Resolve inference device (`auto` prefers CUDA > MPS > CPU)."""
    req = requested.strip().lower()
    if req != "auto":
        return req
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def resolve_half(requested: bool | str, device: str) -> bool:
    """Enable FP16 only on CUDA when set to `auto`."""
    if isinstance(requested, bool):
        return requested and device.startswith("cuda")
    if str(requested).strip().lower() == "auto":
        return device.startswith("cuda")
    return str(requested).strip().lower() in ("true", "1", "yes") and device.startswith("cuda")


def cuda_sync(device: str) -> None:
    """Synchronize CUDA stream for accurate wall-clock timing."""
    if not device.startswith("cuda"):
        return
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def reset_peak_gpu_memory(device: str) -> None:
    """Reset CUDA peak memory tracker prior to a benchmark run."""
    if not device.startswith("cuda"):
        return
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def peak_gpu_memory_mb(device: str) -> float | None:
    """Return peak CUDA allocated memory in MiB, or None when unsupported."""
    if not device.startswith("cuda"):
        return None
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except ImportError:
        pass
    return None


@dataclass
class TimingStats:
    """Aggregated computational performance metrics for one detector variant."""

    device: str
    half: bool
    batch_size: int
    imgsz: int
    load_seconds: float
    warmup_iters: int
    num_frames: int
    per_image_ms: list[float] = field(default_factory=list)
    io_seconds: float = 0.0
    inference_seconds: float = 0.0
    wall_seconds: float = 0.0
    speed_breakdowns: list[dict[str, float]] = field(default_factory=list)
    peak_gpu_memory_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        arr = np.asarray(self.per_image_ms, dtype=np.float64)
        mean_ms = float(arr.mean()) if arr.size else None
        median_ms = float(np.median(arr)) if arr.size else None
        p95_ms = float(np.percentile(arr, 95)) if arr.size else None
        inf_fps = (self.num_frames / self.inference_seconds) if self.inference_seconds > 0 else None
        e2e_fps = (self.num_frames / self.wall_seconds) if self.wall_seconds > 0 else None

        breakdown_mean: dict[str, float] = {}
        if self.speed_breakdowns:
            keys = sorted({k for d in self.speed_breakdowns for k in d})
            for k in keys:
                vals = [d[k] for d in self.speed_breakdowns if k in d]
                if vals:
                    breakdown_mean[k] = round(float(np.mean(vals)), 4)

        return {
            "device": self.device,
            "half": self.half,
            "batch_size": self.batch_size,
            "imgsz": self.imgsz,
            "load_seconds": round(self.load_seconds, 4),
            "warmup_iters": self.warmup_iters,
            "num_frames": self.num_frames,
            "inference_seconds": round(self.inference_seconds, 4),
            "io_seconds": round(self.io_seconds, 4),
            "wall_seconds": round(self.wall_seconds, 4),
            "latency_mean_ms": round(mean_ms, 3) if mean_ms is not None else None,
            "latency_median_ms": round(median_ms, 3) if median_ms is not None else None,
            "latency_p95_ms": round(p95_ms, 3) if p95_ms is not None else None,
            "inference_fps": round(inf_fps, 2) if inf_fps is not None else None,
            "end_to_end_fps": round(e2e_fps, 2) if e2e_fps is not None else None,
            "peak_gpu_memory_mb": self.peak_gpu_memory_mb,
            "speed_breakdown_mean_ms": breakdown_mean,
        }
