"""Immutable run directory creation and lookup."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime
from pathlib import Path

from ask_the_match.paths import outputs_dir


def create_run_dir(name: str, base_outputs_dir: Path | None = None) -> tuple[str, Path]:
    """Create a unique, non-overwriting timestamped run directory under `outputs/runs/`."""
    out_root = base_outputs_dir or outputs_dir()
    runs_root = out_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{safe_name or 'run'}_{secrets.token_hex(3)}"
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=False, exist_ok=False)

    (out_root / "latest_run.txt").write_text(run_id, encoding="utf-8")
    return run_id, run_dir


def resolve_run_dir(run_id: str, base_outputs_dir: Path | None = None) -> tuple[str, Path]:
    """Resolve a `run_id` (or `'latest'`) to `(resolved_run_id, run_dir)`."""
    out_root = base_outputs_dir or outputs_dir()
    if run_id == "latest":
        latest_file = out_root / "latest_run.txt"
        if not latest_file.is_file():
            raise FileNotFoundError(
                f"No latest run pointer found at {latest_file}. Run a benchmark first."
            )
        resolved = latest_file.read_text(encoding="utf-8").strip()
    else:
        resolved = run_id

    run_dir = out_root / "runs" / resolved
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Benchmark run directory not found: {run_dir}")
    return resolved, run_dir
