"""Safe download and partial-fetch utilities for SoccerNet-GSR-2024."""

from __future__ import annotations

import logging
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

logger = logging.getLogger(__name__)

DEFAULT_HF_REPO = "SoccerNet/SN-GSR-2024"
LARGE_DOWNLOAD_THRESHOLD_BYTES = 1 * 1024**3  # 1 GiB


def format_bytes(num_bytes: int | None) -> str:
    """Human-readable byte size formatting."""
    if num_bytes is None:
        return "unknown size"
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or None


def _handle_hf_error(exc: Exception, repo_id: str) -> RuntimeError:
    if isinstance(exc, GatedRepoError):
        return RuntimeError(
            f"Repository '{repo_id}' is gated. Accept the dataset terms on "
            f"https://huggingface.co/datasets/{repo_id} and authenticate via "
            "`huggingface-cli login` or the HF_TOKEN environment variable."
        )
    if isinstance(exc, HfHubHTTPError) and getattr(exc.response, "status_code", None) in (401, 403):
        return RuntimeError(
            f"Access denied to '{repo_id}' (HTTP {exc.response.status_code}). "
            "Check your Hugging Face login (`huggingface-cli login`) or HF_TOKEN."
        )
    return RuntimeError(f"Hugging Face request failed for '{repo_id}': {exc}")


def remote_info(repo_id: str = DEFAULT_HF_REPO) -> dict[str, Any]:
    """Inspect remote SN-GSR-2024 files, sizes, revision, and gating status."""
    api = HfApi(token=_hf_token())
    try:
        info = api.dataset_info(repo_id, files_metadata=True)
    except Exception as exc:
        raise _handle_hf_error(exc, repo_id) from exc

    files = [
        {"filename": s.rfilename, "size_bytes": s.size, "size_human": format_bytes(s.size)}
        for s in (info.siblings or [])
        if s.rfilename.endswith(".zip")
    ]
    return {
        "repo_id": repo_id,
        "sha": info.sha,
        "gated": bool(getattr(info, "gated", False)),
        "private": bool(getattr(info, "private", False)),
        "files": sorted(files, key=lambda f: f["filename"]),
    }


def safe_extract(
    zip_path: Path,
    dest_dir: Path,
    skip_existing: bool = True,
) -> int:
    """Safely extract a zip archive preventing zip-slip path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        total_uncompressed = sum(m.file_size for m in zf.infolist() if not m.is_dir())
        free_bytes = shutil.disk_usage(dest_resolved).free
        if free_bytes < total_uncompressed:
            raise OSError(
                f"Insufficient disk space to extract {zip_path.name}: "
                f"need {format_bytes(total_uncompressed)}, have {format_bytes(free_bytes)}."
            )

        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe zip member path rejected: {member.filename}")
            target = (dest_resolved / member_path).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Zip member escapes destination directory: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if skip_existing and target.is_file() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    return extracted


def _normalize_member_relpath(member_name: str, split: str) -> Path:
    """Strip an optional leading `<split>/` prefix so extraction lands inside `dest/<split>/`."""
    parts = Path(member_name).parts
    if parts and parts[0] == split:
        parts = parts[1:]
    if not parts or any(p in ("..", "") for p in parts) or Path(member_name).is_absolute():
        raise ValueError(f"Unsafe zip member path rejected: {member_name}")
    return Path(*parts)


def download_split(
    split: str,
    dest_root: Path,
    repo_id: str = DEFAULT_HF_REPO,
    method: str = "hf",
    yes: bool = False,
    extract: bool = True,
) -> Path:
    """Download a full SN-GSR-2024 split archive with size reporting and safety checks."""
    if method == "soccernet":
        try:
            from SoccerNet.Downloader import SoccerNetDownloader  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "The 'SoccerNet' package is not installed. "
                "Install it with: pip install -e '.[soccernet]' or use --method hf."
            ) from exc
        if not yes:
            raise RuntimeError(
                "Full split download via SoccerNetDownloader requires confirmation (--yes). "
                "Use `ask-the-match dataset remote-info` to inspect sizes first."
            )
        dest_root.mkdir(parents=True, exist_ok=True)
        downloader = SoccerNetDownloader(LocalDirectory=str(dest_root))
        downloader.downloadDataTask(task="gamestate-2024", split=[split])
        zip_path = dest_root / "gamestate-2024" / f"{split}.zip"
    elif method == "hf":
        info = remote_info(repo_id)
        filename = f"{split}.zip"
        match = next((f for f in info["files"] if f["filename"] == filename), None)
        if match is None:
            available = [f["filename"] for f in info["files"]]
            raise FileNotFoundError(
                f"Split archive '{filename}' not found in '{repo_id}'. Available: {available}"
            )
        size_bytes = match["size_bytes"]
        logger.info("Remote archive %s/%s: %s", repo_id, filename, format_bytes(size_bytes))
        if (size_bytes is None or size_bytes >= LARGE_DOWNLOAD_THRESHOLD_BYTES) and not yes:
            raise RuntimeError(
                f"Refusing to download large archive ({format_bytes(size_bytes)}) without --yes. "
                "Re-run with --yes, or use `ask-the-match dataset fetch-sample` for a small subset."
            )
        archive_dir = dest_root / "gamestate-2024"
        archive_dir.mkdir(parents=True, exist_ok=True)
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(archive_dir),
                token=_hf_token(),
            )
        except Exception as exc:
            raise _handle_hf_error(exc, repo_id) from exc
        zip_path = Path(local)
    else:
        raise ValueError(f"Unsupported download method '{method}'. Expected 'hf' or 'soccernet'.")

    split_dir = dest_root / split
    if extract and zip_path.is_file():
        logger.info("Extracting %s -> %s", zip_path, split_dir)
        # Inspect whether zip already contains a top-level `<split>/` folder.
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        has_split_prefix = bool(names) and all(n.startswith(f"{split}/") for n in names[:50])
        target_dir = dest_root if has_split_prefix else split_dir
        count = safe_extract(zip_path, target_dir)
        logger.info("Extracted %d new files into %s", count, target_dir)
    return split_dir


def fetch_partial(
    split: str,
    dest_root: Path,
    repo_id: str = DEFAULT_HF_REPO,
    clips: list[str] | None = None,
    num_clips: int | None = None,
    labels_only: bool = False,
    frame_stride: int = 25,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Fetch only selected labels and/or strided frames from a remote HF zip via HTTP ranges."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")
    remote_zip = f"datasets/{repo_id}/{split}.zip"
    fs = HfFileSystem(token=_hf_token())
    split_dir = dest_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    split_resolved = split_dir.resolve()

    extracted_files = 0
    extracted_bytes = 0
    selected_clips: list[str] = []

    try:
        with fs.open(remote_zip, "rb") as remote_fh, zipfile.ZipFile(remote_fh, "r") as zf:
            by_clip: dict[str, list[zipfile.ZipInfo]] = {}
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = _normalize_member_relpath(member.filename, split)
                if len(rel.parts) < 2:
                    continue
                clip_id = rel.parts[0]
                by_clip.setdefault(clip_id, []).append(member)

            all_clip_ids = sorted(by_clip.keys())
            if clips:
                missing = [c for c in clips if c not in by_clip]
                if missing:
                    raise FileNotFoundError(
                        f"Requested clips not found in '{split}.zip': {missing[:5]}"
                    )
                selected_clips = list(clips)
            else:
                selected_clips = all_clip_ids[:num_clips] if num_clips else all_clip_ids

            for cid in selected_clips:
                members = sorted(by_clip[cid], key=lambda m: m.filename)
                label_members = [m for m in members if m.filename.endswith("Labels-GameState.json")]
                img_members = [
                    m for m in members if m.filename.lower().endswith((".jpg", ".jpeg", ".png"))
                ]

                to_fetch = list(label_members)
                if not labels_only:
                    strided = img_members[::frame_stride]
                    if max_frames is not None:
                        strided = strided[:max_frames]
                    to_fetch.extend(strided)

                for member in to_fetch:
                    rel = _normalize_member_relpath(member.filename, split)
                    target = (split_resolved / rel).resolve()
                    if not target.is_relative_to(split_resolved):
                        raise ValueError(f"Zip member escapes destination: {member.filename}")
                    if target.is_file() and target.stat().st_size == member.file_size:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted_files += 1
                    extracted_bytes += member.file_size
    except (GatedRepoError, HfHubHTTPError) as exc:
        raise _handle_hf_error(exc, repo_id) from exc

    return {
        "repo_id": repo_id,
        "split": split,
        "total_clips_in_archive": len(all_clip_ids),
        "selected_clips": selected_clips,
        "labels_only": labels_only,
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "extracted_files": extracted_files,
        "extracted_bytes": extracted_bytes,
        "extracted_human": format_bytes(extracted_bytes),
        "dest_dir": str(split_dir),
    }
