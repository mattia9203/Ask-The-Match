"""Failure-focused qualitative frame selection, side-by-side exports, and video rendering."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import cv2
import pandas as pd

from ask_the_match.config import BenchmarkConfig
from ask_the_match.datasets.manifest import load_manifest
from ask_the_match.datasets.soccernet_gsr import SoccerNetGSRDataset
from ask_the_match.paths import resolve_path
from ask_the_match.schemas import GT_SCHEMA, read_parquet
from ask_the_match.visualization.draw import draw_match_overlays, side_by_side

logger = logging.getLogger(__name__)


def _select_interesting_frames(
    gt_df: pd.DataFrame,
    matches_by_variant: dict[str, pd.DataFrame],
    max_frames: int,
    seed: int = 0,
) -> list[tuple[str, int, str]]:
    """Select diverse diagnostic frames: top FN, top FP, missed ball, GK/referee, and random."""
    all_keys = sorted({(str(r.clip_id), int(r.frame_id)) for r in gt_df.itertuples(index=False)})
    if not all_keys or max_frames <= 0:
        return []

    selected: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int]] = set()

    def _add(key: tuple[str, int], reason: str) -> None:
        if key not in seen and len(selected) < max_frames:
            seen.add(key)
            selected.append((key[0], key[1], reason))

    # Aggregate FP/FN counts across variants.
    fn_counts: dict[tuple[str, int], int] = {}
    fp_counts: dict[tuple[str, int], int] = {}
    missed_ball_keys: set[tuple[str, int]] = set()
    for mdf in matches_by_variant.values():
        if mdf.empty:
            continue
        for row in mdf.itertuples(index=False):
            key = (str(row.clip_id), int(row.frame_id))
            if row.status == "fn":
                fn_counts[key] = fn_counts.get(key, 0) + 1
                if row.class_name == "ball":
                    missed_ball_keys.add(key)
            elif row.status == "fp":
                fp_counts[key] = fp_counts.get(key, 0) + 1

    # 1. Top FN frames
    for key, _ in sorted(fn_counts.items(), key=lambda kv: -kv[1])[:2]:
        _add(key, "top_fn")
    # 2. Top FP frames
    for key, _ in sorted(fp_counts.items(), key=lambda kv: -kv[1])[:2]:
        _add(key, "top_fp")
    # 3. Missed ball frame
    for key in sorted(missed_ball_keys)[:2]:
        _add(key, "missed_ball")
    # 4. Goalkeeper / referee presence
    if not gt_df.empty:
        gk_ref = gt_df[gt_df["role"].isin(["goalkeeper", "referee"])]
        for row in gk_ref.drop_duplicates(["clip_id", "frame_id"]).head(2).itertuples(index=False):
            _add((str(row.clip_id), int(row.frame_id)), "gk_ref")
    # 5. Seeded random remainder
    rng = random.Random(seed)
    remaining = [k for k in all_keys if k not in seen]
    rng.shuffle(remaining)
    for key in remaining:
        _add(key, "sample")
        if len(selected) >= max_frames:
            break

    return selected


def render_annotated_video(
    frame_paths: list[tuple[tuple[str, int], Path]],
    matches_by_variant: dict[str, pd.DataFrame],
    gt_df: pd.DataFrame,
    output_path: Path,
    fps: float = 5.0,
) -> Path | None:
    """Render side-by-side annotated frames into a local MP4 video."""
    if not frame_paths or not matches_by_variant:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for (cid, fid), img_path in frame_paths:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            gt_f = gt_df[(gt_df["clip_id"] == cid) & (gt_df["frame_id"] == fid)]
            panels = []
            for vid, mdf in sorted(matches_by_variant.items()):
                mf = (
                    mdf[(mdf["clip_id"] == cid) & (mdf["frame_id"] == fid)]
                    if not mdf.empty
                    else mdf
                )
                panels.append(
                    draw_match_overlays(
                        img,
                        mf,
                        gt_df=gt_f,
                        title=f"{vid} | {cid} #{fid}",
                    )
                )
            combined = side_by_side(panels)
            if writer is None:
                h, w = combined.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), (w, h))
            writer.write(combined)
    finally:
        if writer is not None:
            writer.release()
    return output_path if output_path.is_file() else None


def generate_qualitative_outputs(
    run_dir: Path,
    cfg: BenchmarkConfig,
    clip_filter: str | None = None,
    frame_filter: int | None = None,
    make_video: bool = False,
) -> list[Path]:
    """Generate side-by-side TP/FP/FN comparison images (and optional video) for a run."""
    qual_dir = run_dir / "qualitative"
    qual_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(run_dir / "manifest.json")
    gt_df = read_parquet(run_dir / "ground_truth.parquet", GT_SCHEMA)

    # Resolve frame file paths from the dataset root recorded in manifest/config.
    dataset = SoccerNetGSRDataset(resolve_path(cfg.dataset.root), split_dirs=cfg.dataset.splits)
    if not dataset.root.is_dir():
        dataset = SoccerNetGSRDataset(Path(manifest.dataset_root), split_dirs=cfg.dataset.splits)

    frame_path_map: dict[tuple[str, int], Path] = {}
    clips_frames = manifest.evaluation_clip_frames()
    for cid, (split, fids) in clips_frames.items():
        if clip_filter and cid != clip_filter:
            continue
        try:
            clip = dataset.load_clip(split, cid)
        except FileNotFoundError:
            continue
        wanted = set(fids)
        for fi in clip.frames:
            if fi.frame_id in wanted and fi.file_path.is_file():
                frame_path_map[(cid, fi.frame_id)] = fi.file_path

    if not frame_path_map:
        logger.warning("No source image frames available on disk for qualitative overlays.")
        return []

    matches_by_variant: dict[str, pd.DataFrame] = {}
    metrics_root = run_dir / "metrics"
    if metrics_root.is_dir():
        for vdir in sorted(p for p in metrics_root.iterdir() if p.is_dir()):
            mpath = vdir / "matches_shared.parquet"
            if mpath.is_file():
                matches_by_variant[vdir.name] = pd.read_parquet(mpath)

    if not matches_by_variant:
        return []

    if clip_filter and frame_filter is not None:
        selected = [(clip_filter, frame_filter, "requested")]
    else:
        selected = _select_interesting_frames(
            gt_df=gt_df[gt_df["clip_id"] == clip_filter] if clip_filter else gt_df,
            matches_by_variant=matches_by_variant,
            max_frames=cfg.reporting.qualitative_frames,
            seed=cfg.reporting.seed,
        )

    saved: list[Path] = []
    for cid, fid, reason in selected:
        img_path = frame_path_map.get((cid, fid))
        if img_path is None:
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gt_f = gt_df[(gt_df["clip_id"] == cid) & (gt_df["frame_id"] == fid)]
        panels = []
        for vid, mdf in sorted(matches_by_variant.items()):
            mf = mdf[(mdf["clip_id"] == cid) & (mdf["frame_id"] == fid)] if not mdf.empty else mdf
            panels.append(
                draw_match_overlays(
                    img,
                    mf,
                    gt_df=gt_f,
                    title=f"{vid} | {cid} #{fid} ({reason})",
                )
            )
        combined = side_by_side(panels)
        out_path = qual_dir / f"{cid}_{fid:06d}_{reason}.jpg"
        cv2.imwrite(str(out_path), combined)
        saved.append(out_path)

    if make_video or cfg.reporting.make_video:
        ordered_items = sorted(frame_path_map.items())
        if clip_filter:
            ordered_items = [item for item in ordered_items if item[0][0] == clip_filter]
        vid_path = render_annotated_video(
            ordered_items,
            matches_by_variant,
            gt_df,
            qual_dir / "comparison.mp4",
        )
        if vid_path is not None:
            saved.append(vid_path)

    return saved
