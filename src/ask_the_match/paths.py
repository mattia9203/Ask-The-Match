"""Cross-platform path helpers with environment-variable overrides."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory (falling back to CWD if installed non-editable)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


def _resolve_dir(env_var: str, default_name: str, base: Path | None = None) -> Path:
    raw = os.getenv(env_var)
    if raw:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (base or repo_root()) / p
    return (base or repo_root()) / default_name


def data_dir(base: Path | None = None) -> Path:
    """Return the directory for datasets (`ATM_DATA_DIR` override)."""
    return _resolve_dir("ATM_DATA_DIR", "data", base)


def models_dir(base: Path | None = None) -> Path:
    """Return the directory for model weights (`ATM_MODELS_DIR` override)."""
    return _resolve_dir("ATM_MODELS_DIR", "models", base)


def outputs_dir(base: Path | None = None) -> Path:
    """Return the directory for benchmark runs and reports (`ATM_OUTPUTS_DIR` override)."""
    return _resolve_dir("ATM_OUTPUTS_DIR", "outputs", base)


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    """Resolve a relative path against `base` (defaults to repo root or CWD)."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    root = base or repo_root()
    candidate = root / p
    if candidate.exists() or (root / "pyproject.toml").is_file():
        return candidate
    return Path.cwd() / p
