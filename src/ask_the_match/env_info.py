"""Capture hardware, software environment, and git state for experiment provenance."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_info(cwd: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            res = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                return res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    commit = _run(["rev-parse", "HEAD"])
    status = _run(["status", "--porcelain"])
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError):
        pass
    return None


def _torch_hw_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_installed": False,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_memory_gb": None,
        "mps_available": False,
    }
    try:
        import torch  # noqa: PLC0415

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
        mps_backend = getattr(torch.backends, "mps", None)
        info["mps_available"] = bool(mps_backend and mps_backend.is_available())
    except ImportError:
        pass
    return info


def collect_env_info(cwd: Path | None = None) -> dict[str, Any]:
    """Collect reproducible hardware, software, and git metadata."""
    target_cwd = cwd or Path.cwd()
    packages = [
        "ask-the-match",
        "numpy",
        "pandas",
        "pyarrow",
        "opencv-python",
        "pydantic",
        "huggingface-hub",
        "ultralytics",
        "torch",
        "pycocotools",
        "matplotlib",
    ]
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "python": sys.version.split()[0],
        "packages": {name: _pkg_version(name) for name in packages},
        "hardware": _torch_hw_info(),
        "git": _git_info(target_cwd),
    }
