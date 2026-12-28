"""Weight resolution, download, caching, and SHA-256 provenance tracking."""

from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from ask_the_match.config import DetectorConfig
from ask_the_match.datasets.soccernet_gsr import file_sha256
from ask_the_match.paths import models_dir, resolve_path

logger = logging.getLogger(__name__)


def resolve_weights(
    cfg: DetectorConfig,
    base_models_dir: Path | None = None,
    download: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Resolve (and optionally download) model weights and return `(path, provenance)`."""
    root = base_models_dir or models_dir()
    w = cfg.weights
    provenance: dict[str, Any] = {
        "source": w.source,
        "repo_id": w.repo_id,
        "filename": w.filename or w.name,
        "requested_revision": w.revision,
        "resolved_revision": None,
        "path": None,
        "size_bytes": None,
        "sha256": None,
    }

    if w.source == "local":
        if not w.path:
            raise ValueError(f"Detector '{cfg.model_id}' has source='local' without weights.path")
        target = resolve_path(w.path)
        if not target.is_file() and w.path:
            target = Path(w.path)
        if not target.is_file():
            raise FileNotFoundError(f"Local weights file not found for '{cfg.model_id}': {target}")

    elif w.source == "huggingface":
        if not w.repo_id or not w.filename:
            raise ValueError(
                f"Detector '{cfg.model_id}' requires weights.repo_id and weights.filename"
            )
        safe_repo = w.repo_id.replace("/", "__")
        target_dir = root / "huggingface" / safe_repo
        target = target_dir / w.filename
        token = os.getenv("HF_TOKEN") or None

        if download:
            target_dir.mkdir(parents=True, exist_ok=True)
            try:
                api = HfApi(token=token)
                info = api.model_info(w.repo_id, revision=w.revision)
                provenance["resolved_revision"] = info.sha
            except Exception as exc:
                logger.warning("Could not query HF revision metadata for %s: %s", w.repo_id, exc)
                provenance["resolved_revision"] = w.revision

            local_path = hf_hub_download(
                repo_id=w.repo_id,
                filename=w.filename,
                revision=w.revision,
                local_dir=str(target_dir),
                token=token,
            )
            target = Path(local_path)
        elif not target.is_file():
            raise FileNotFoundError(
                f"Weights not downloaded for '{cfg.model_id}': {target}. "
                "Run `ask-the-match models download`."
            )

    elif w.source == "ultralytics_asset":
        if not w.name:
            raise ValueError(f"Detector '{cfg.model_id}' requires weights.name")
        target_dir = root / "ultralytics"
        target = target_dir / w.name
        if download and not target.is_file():
            target_dir.mkdir(parents=True, exist_ok=True)
            downloaded = False
            try:
                from ultralytics.utils.downloads import attempt_download_asset  # noqa: PLC0415

                result = Path(attempt_download_asset(str(target)))
                if result.is_file():
                    target = result
                    downloaded = True
            except Exception as exc:
                logger.warning(
                    "ultralytics attempt_download_asset failed for %s (%s); trying direct URL.",
                    w.name,
                    exc,
                )
            if not downloaded:
                if not w.url:
                    raise RuntimeError(
                        f"Failed to download '{w.name}' via Ultralytics and no weights.url set."
                    )
                logger.info("Downloading %s -> %s", w.url, target)
                urllib.request.urlretrieve(w.url, str(target))  # noqa: S310
        elif not target.is_file():
            raise FileNotFoundError(
                f"Weights not downloaded for '{cfg.model_id}': {target}. "
                "Run `ask-the-match models download`."
            )
        provenance["resolved_revision"] = w.url

    else:
        raise ValueError(f"Unsupported weights source '{w.source}'")

    provenance["path"] = str(target)
    provenance["size_bytes"] = target.stat().st_size
    provenance["sha256"] = file_sha256(target)
    return target, provenance
