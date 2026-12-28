"""Deterministic benchmark manifests with subset separation and match-overlap checks."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ask_the_match.config import BenchmarkConfig
from ask_the_match.datasets.soccernet_gsr import SoccerNetGSRDataset


@dataclass
class SubsetManifest:
    """Exact clips and frames selected for a named subset."""

    split: str
    frame_stride: int
    max_frames_per_clip: int | None
    clips: dict[str, list[int]]  # clip_id -> sorted frame_ids
    game_ids: dict[str, str | None]  # clip_id -> game_id
    labels_sha256: dict[str, str]  # clip_id -> sha256
    ball_annotated_clips: dict[str, bool] = field(default_factory=dict)

    @property
    def num_clips(self) -> int:
        return len(self.clips)

    @property
    def num_frames(self) -> int:
        return sum(len(fids) for fids in self.clips.values())


@dataclass
class Manifest:
    """Reproducible benchmark manifest."""

    schema_version: str
    benchmark_name: str
    dataset_root: str
    seed: int
    evaluate_subset: str
    subsets: dict[str, SubsetManifest]
    match_overlap: dict[str, Any]
    manifest_hash: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        subsets = {name: SubsetManifest(**sub) for name, sub in data["subsets"].items()}
        return cls(
            schema_version=data["schema_version"],
            benchmark_name=data["benchmark_name"],
            dataset_root=data["dataset_root"],
            seed=int(data["seed"]),
            evaluate_subset=data["evaluate_subset"],
            subsets=subsets,
            match_overlap=data["match_overlap"],
            manifest_hash=data["manifest_hash"],
            created_at=data["created_at"],
        )

    def evaluation_clip_frames(
        self, subset_name: str | None = None
    ) -> dict[str, tuple[str, list[int]]]:
        """Return `{clip_id: (split, frame_ids)}` for the requested subset."""
        name = subset_name or self.evaluate_subset
        if name not in self.subsets:
            raise KeyError(
                f"Subset '{name}' not found in manifest. Available: {sorted(self.subsets.keys())}"
            )
        sub = self.subsets[name]
        return {cid: (sub.split, list(fids)) for cid, fids in sorted(sub.clips.items())}


def _compute_manifest_hash(
    subsets: dict[str, SubsetManifest], seed: int, evaluate_subset: str
) -> str:
    payload = {
        "seed": seed,
        "evaluate_subset": evaluate_subset,
        "subsets": {
            name: {
                "split": sub.split,
                "frame_stride": sub.frame_stride,
                "max_frames_per_clip": sub.max_frames_per_clip,
                "clips": {cid: sub.clips[cid] for cid in sorted(sub.clips.keys())},
                "labels_sha256": {
                    cid: sub.labels_sha256[cid] for cid in sorted(sub.labels_sha256.keys())
                },
            }
            for name, sub in sorted(subsets.items())
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _check_match_overlap(subsets: dict[str, SubsetManifest]) -> dict[str, Any]:
    names = sorted(subsets.keys())
    unknown_subsets: list[str] = []
    games_by_subset: dict[str, set[str]] = {}
    for name in names:
        gids = {g for g in subsets[name].game_ids.values() if g is not None}
        if not gids and subsets[name].num_clips > 0:
            unknown_subsets.append(name)
        games_by_subset[name] = gids

    pairwise: dict[str, list[str]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = sorted(games_by_subset[a] & games_by_subset[b])
            if overlap:
                pairwise[f"{a}__vs__{b}"] = overlap

    if unknown_subsets:
        status = "unknown"
    elif pairwise:
        status = "overlap_detected"
    else:
        status = "disjoint"

    return {
        "status": status,
        "unknown_game_id_subsets": unknown_subsets,
        "overlapping_games": pairwise,
    }


def build_manifest(
    dataset: SoccerNetGSRDataset,
    cfg: BenchmarkConfig,
) -> Manifest:
    """Build a deterministic manifest separating subsets by match when `game_id` is available."""
    rng = random.Random(cfg.manifest.seed)
    subsets: dict[str, SubsetManifest] = {}
    used_clips_by_split: dict[str, set[str]] = {}

    for sub_name, sub_cfg in cfg.manifest.subsets.items():
        available = dataset.clips(sub_cfg.split, require_labels=True)
        if not available:
            raise FileNotFoundError(
                f"No labeled clips found for subset '{sub_name}' "
                f"(split '{sub_cfg.split}') under {dataset.root}. "
                "Download data with `ask-the-match dataset fetch-sample` or "
                "`ask-the-match dataset download`."
            )

        excluded_games: set[str] = set()
        for prev_name in sub_cfg.exclude_games_from:
            if prev_name in subsets:
                excluded_games.update(
                    g for g in subsets[prev_name].game_ids.values() if g is not None
                )

        # Load candidate clips deterministically and filter by labeled frames and game exclusion.
        candidates = list(sub_cfg.clip_ids) if sub_cfg.clip_ids else available
        loaded = []
        used_in_split = used_clips_by_split.setdefault(sub_cfg.split, set())
        for cid in sorted(candidates):
            if cid not in available:
                raise FileNotFoundError(
                    f"Clip '{cid}' requested for subset '{sub_name}' not found in '{sub_cfg.split}'"
                )
            if not sub_cfg.clip_ids and cid in used_in_split:
                continue
            clip = dataset.load_clip(sub_cfg.split, cid)
            if not clip.labeled_frames:
                continue
            if not sub_cfg.clip_ids and not any(f.file_path.is_file() for f in clip.labeled_frames):
                continue
            if not sub_cfg.clip_ids and excluded_games and clip.info.game_id in excluded_games:
                continue
            loaded.append(clip)

        if not loaded:
            raise ValueError(
                f"No eligible clips left for subset '{sub_name}' after filtering "
                f"(excluded games: {sorted(excluded_games)})."
            )

        if (
            sub_cfg.num_clips is not None
            and not sub_cfg.clip_ids
            and len(loaded) > sub_cfg.num_clips
        ):
            chosen_indices = sorted(rng.sample(range(len(loaded)), k=sub_cfg.num_clips))
            selected = [loaded[i] for i in chosen_indices]
        else:
            selected = loaded

        clips_map: dict[str, list[int]] = {}
        game_ids: dict[str, str | None] = {}
        sha_map: dict[str, str] = {}
        ball_map: dict[str, bool] = {}

        for clip in selected:
            stride = max(1, sub_cfg.frame_stride)
            labeled = [f for f in clip.labeled_frames if (f.frame_id - 1) % stride == 0]
            if not labeled and clip.labeled_frames:
                labeled = [clip.labeled_frames[0]]
            if sub_cfg.max_frames_per_clip is not None:
                labeled = labeled[: sub_cfg.max_frames_per_clip]
            frame_ids = sorted(f.frame_id for f in labeled)
            if not frame_ids:
                continue
            # Also require the image files to exist on disk so partial fetches work seamlessly.
            existing_fids = sorted(f.frame_id for f in labeled if f.file_path.is_file())
            if not existing_fids:
                continue
            clips_map[clip.info.clip_id] = existing_fids
            game_ids[clip.info.clip_id] = clip.info.game_id
            sha_map[clip.info.clip_id] = clip.labels_sha256
            ball_map[clip.info.clip_id] = clip.ball_annotated_clip
            used_in_split.add(clip.info.clip_id)

        if not clips_map:
            raise FileNotFoundError(
                f"Subset '{sub_name}' matched labeled JSONs, but no image frames exist on disk "
                f"under {dataset.root / sub_cfg.split}. Fetch images with "
                "`ask-the-match dataset fetch-sample` (without --labels-only)."
            )

        subsets[sub_name] = SubsetManifest(
            split=sub_cfg.split,
            frame_stride=sub_cfg.frame_stride,
            max_frames_per_clip=sub_cfg.max_frames_per_clip,
            clips=dict(sorted(clips_map.items())),
            game_ids=dict(sorted(game_ids.items())),
            labels_sha256=dict(sorted(sha_map.items())),
            ball_annotated_clips=dict(sorted(ball_map.items())),
        )

    manifest_hash = _compute_manifest_hash(subsets, cfg.manifest.seed, cfg.manifest.evaluate_subset)
    return Manifest(
        schema_version="1.0",
        benchmark_name=cfg.name,
        dataset_root=str(dataset.root),
        seed=cfg.manifest.seed,
        evaluate_subset=cfg.manifest.evaluate_subset,
        subsets=subsets,
        match_overlap=_check_match_overlap(subsets),
        manifest_hash=manifest_hash,
        created_at=datetime.now(UTC).isoformat(),
    )


def save_manifest(manifest: Manifest, path: str | Path) -> Path:
    """Persist a manifest as pretty-printed JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(manifest.to_dict(), fh, indent=2, sort_keys=True)
    return p


def load_manifest(path: str | Path) -> Manifest:
    """Load a manifest JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return Manifest.from_dict(data)
