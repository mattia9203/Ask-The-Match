"""SoccerNet-GSR-2024 dataset adapter, parser, and annotation validator."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ask_the_match.datasets.frame_sources import parse_frame_id
from ask_the_match.geometry import clip_boxes, cxcywh_to_xyxy, validate_boxes, xywh_to_xyxy
from ask_the_match.schemas import GT_SCHEMA, to_dataframe

logger = logging.getLogger(__name__)

PERSON_EVAL_ROLES = {"player", "goalkeeper", "referee"}
BALL_ROLES = {"ball", "sports ball"}


@dataclass
class ClipInfo:
    """Clip-level metadata parsed from `Labels-GameState.json['info']`."""

    clip_id: str
    split: str
    clip_dir: Path
    image_dir: Path
    labels_path: Path
    game_id: str | None = None
    frame_rate: float | None = None
    seq_length: int | None = None
    raw_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameInfo:
    """Frame-level metadata parsed from `Labels-GameState.json['images']`."""

    image_id: str
    frame_id: int
    file_name: str
    file_path: Path
    width: int
    height: int
    is_labeled: bool
    has_labeled_person: bool | None
    timestamp_ms: float | None
    ignore_regions: Any = None


@dataclass
class ParseReport:
    """Audit counts for annotation parsing and validation on a clip."""

    total_annotations: int = 0
    object_annotations: int = 0
    non_object_annotations: int = 0
    valid_annotations: int = 0
    skipped_missing_bbox: int = 0
    skipped_invalid_bbox: int = 0
    skipped_unknown_image: int = 0
    ignored_role_annotations: int = 0
    ball_annotations: int = 0
    frames_with_ignore_regions: int = 0
    labeled_frame_rule: str = "is_labeled"
    role_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class ClipAnnotations:
    """Parsed clip metadata, frames, ground-truth rows, and validation report."""

    info: ClipInfo
    frames: list[FrameInfo]
    annotations: list[dict[str, Any]]
    categories: dict[str, dict[str, Any]]
    report: ParseReport
    labels_sha256: str

    @property
    def ball_annotated_clip(self) -> bool:
        """True if this clip contains at least one valid ball annotation."""
        return self.report.ball_annotations > 0

    @property
    def labeled_frames(self) -> list[FrameInfo]:
        """Frames eligible for person detection evaluation."""
        annotated_image_ids = {row["image_id"] for row in self.annotations}
        eligible: list[FrameInfo] = []
        for f in self.frames:
            if f.has_labeled_person is not None:
                if f.is_labeled and f.has_labeled_person:
                    eligible.append(f)
            elif self.report.labeled_frame_rule == "is_labeled":
                if f.is_labeled:
                    eligible.append(f)
            elif f.image_id in annotated_image_ids:
                eligible.append(f)
        return eligible


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_bbox_image(bbox_image: Any) -> np.ndarray | None:
    """Parse a SoccerNet-GSR `bbox_image` dict into `(x1, y1, x2, y2)` or None."""
    if not isinstance(bbox_image, dict):
        return None
    w = bbox_image.get("w")
    h = bbox_image.get("h")
    if w is None or h is None:
        return None
    try:
        wf = float(w)
        hf = float(h)
        if "x" in bbox_image and "y" in bbox_image and bbox_image["x"] is not None:
            box = xywh_to_xyxy(np.array([[float(bbox_image["x"]), float(bbox_image["y"]), wf, hf]]))
        elif (
            "x_center" in bbox_image
            and "y_center" in bbox_image
            and bbox_image["x_center"] is not None
        ):
            box = cxcywh_to_xyxy(
                np.array([[float(bbox_image["x_center"]), float(bbox_image["y_center"]), wf, hf]])
            )
        else:
            return None
    except (TypeError, ValueError):
        return None
    return box[0]


def _resolve_role(
    ann: dict[str, Any],
    categories: dict[str, dict[str, Any]],
) -> str:
    """Resolve semantic role from annotation attributes, falling back to category metadata."""
    attrs = ann.get("attributes")
    if isinstance(attrs, dict):
        role_val = attrs.get("role")
        if role_val is not None and str(role_val).strip():
            return str(role_val).strip().lower()

    cat_id = ann.get("category_id")
    if cat_id is not None:
        for key in (str(cat_id), str(int(cat_id)) if isinstance(cat_id, float) else str(cat_id)):
            cat = categories.get(key)
            if cat and cat.get("name"):
                return str(cat["name"]).strip().lower()
    return "other"


def _map_role_to_taxonomy(role: str) -> tuple[str, str | None, bool]:
    """Return `(canonical_class_name, role_class_name, ignore)` for a GT role."""
    if role in BALL_ROLES:
        return "ball", "ball", False
    if role in PERSON_EVAL_ROLES:
        return "person", role, False
    # `other` (e.g. coaches/staff) or unknown person roles are ignored rather than penalized.
    return "person", None, True


class SoccerNetGSRDataset:
    """Adapter for SoccerNet Game State Reconstruction 2024 directory trees."""

    def __init__(self, root: str | Path, split_dirs: dict[str, str] | None = None) -> None:
        self.root = Path(root)
        self.split_dirs = split_dirs or {}

    def _split_path(self, split: str) -> Path:
        return self.root / self.split_dirs.get(split, split)

    def splits(self) -> list[str]:
        """Return available split names discovered under the dataset root."""
        if not self.root.is_dir():
            return []
        known = list(self.split_dirs.keys()) if self.split_dirs else None
        if known is not None:
            return [s for s in known if self._split_path(s).is_dir()]
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )

    def clips(self, split: str, require_labels: bool = False) -> list[str]:
        """Return sorted clip IDs under `split`."""
        sdir = self._split_path(split)
        if not sdir.is_dir():
            return []
        out: list[str] = []
        for entry in sorted(sdir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            labels = entry / "Labels-GameState.json"
            if require_labels and not labels.is_file():
                continue
            if labels.is_file() or (entry / "img1").is_dir():
                out.append(entry.name)
        return out

    def load_clip(self, split: str, clip_id: str) -> ClipAnnotations:
        """Load and validate a single clip's `Labels-GameState.json`."""
        clip_dir = self._split_path(split) / clip_id
        labels_path = clip_dir / "Labels-GameState.json"
        if not labels_path.is_file():
            raise FileNotFoundError(
                f"Labels-GameState.json not found for clip '{split}/{clip_id}': {labels_path}"
            )
        try:
            with labels_path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {labels_path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {labels_path}, got {type(raw).__name__}")

        for key in ("images", "annotations"):
            if key not in raw or not isinstance(raw[key], list):
                raise ValueError(f"Missing or invalid '{key}' list in {labels_path}")

        info_raw = raw.get("info") if isinstance(raw.get("info"), dict) else {}
        im_dir_name = str(info_raw.get("im_dir") or "img1")
        image_dir = clip_dir / im_dir_name

        fps_raw = info_raw.get("frame_rate")
        try:
            frame_rate = float(fps_raw) if fps_raw not in (None, "", 0, "0") else None
        except (TypeError, ValueError):
            frame_rate = None

        game_id_raw = info_raw.get("game_id")
        game_id = str(game_id_raw) if game_id_raw not in (None, "") else None

        seq_len_raw = info_raw.get("seq_length")
        try:
            seq_length = int(seq_len_raw) if seq_len_raw not in (None, "") else None
        except (TypeError, ValueError):
            seq_length = None

        clip_info = ClipInfo(
            clip_id=clip_id,
            split=split,
            clip_dir=clip_dir,
            image_dir=image_dir,
            labels_path=labels_path,
            game_id=game_id,
            frame_rate=frame_rate,
            seq_length=seq_length,
            raw_info=info_raw,
        )

        # Build dynamic category lookup from dataset metadata (never hard-coded).
        categories: dict[str, dict[str, Any]] = {}
        for cat in raw.get("categories", []):
            if isinstance(cat, dict) and "id" in cat:
                categories[str(cat["id"])] = cat

        report = ParseReport()
        has_is_labeled = any("is_labeled" in img for img in raw["images"] if isinstance(img, dict))
        has_person_flag = any(
            "has_labeled_person" in img for img in raw["images"] if isinstance(img, dict)
        )
        if has_person_flag:
            report.labeled_frame_rule = "is_labeled_and_has_labeled_person"
        elif has_is_labeled:
            report.labeled_frame_rule = "is_labeled"
        else:
            report.labeled_frame_rule = "has_annotations"

        frames: list[FrameInfo] = []
        frames_by_id: dict[str, FrameInfo] = {}
        for idx, img in enumerate(raw["images"], start=1):
            if not isinstance(img, dict):
                continue
            image_id = str(img.get("image_id", img.get("id", idx)))
            file_name = str(img.get("file_name", f"{idx:06d}.jpg"))
            frame_id = parse_frame_id(file_name, fallback=idx)
            width = int(img.get("width", 0) or 0)
            height = int(img.get("height", 0) or 0)
            is_labeled = bool(img.get("is_labeled", True))
            hlp = img.get("has_labeled_person")
            has_labeled_person = bool(hlp) if hlp is not None else None
            ts = ((frame_id - 1) * 1000.0 / frame_rate) if frame_rate and frame_rate > 0 else None
            ignore_regions = None
            if "ignore_regions_x" in img or "ignore_regions_y" in img or "ignore_regions" in img:
                ignore_regions = {
                    k: img[k]
                    for k in ("ignore_regions", "ignore_regions_x", "ignore_regions_y")
                    if k in img
                }
                if any(ignore_regions.values()):
                    report.frames_with_ignore_regions += 1

            fi = FrameInfo(
                image_id=image_id,
                frame_id=frame_id,
                file_name=file_name,
                file_path=image_dir / file_name,
                width=width,
                height=height,
                is_labeled=is_labeled,
                has_labeled_person=has_labeled_person,
                timestamp_ms=ts,
                ignore_regions=ignore_regions,
            )
            frames.append(fi)
            frames_by_id[image_id] = fi

        frames.sort(key=lambda f: f.frame_id)

        rows: list[dict[str, Any]] = []
        for ann in raw["annotations"]:
            if not isinstance(ann, dict):
                continue
            report.total_annotations += 1
            supercat = str(ann.get("supercategory") or "").strip().lower()
            if supercat and supercat != "object":
                # Pitch / camera annotations are kept out of object detection GT.
                report.non_object_annotations += 1
                continue
            if not supercat and "bbox_image" not in ann:
                report.non_object_annotations += 1
                continue

            report.object_annotations += 1
            image_id = str(ann.get("image_id", ""))
            frame = frames_by_id.get(image_id)
            if frame is None:
                report.skipped_unknown_image += 1
                continue

            if "bbox_image" not in ann or ann["bbox_image"] is None:
                report.skipped_missing_bbox += 1
                continue

            xyxy = _parse_bbox_image(ann["bbox_image"])
            if xyxy is None:
                report.skipped_invalid_bbox += 1
                continue

            box_2d = xyxy.reshape(1, 4)
            if not bool(validate_boxes(box_2d)[0]):
                report.skipped_invalid_bbox += 1
                continue

            if frame.width > 0 and frame.height > 0:
                box_2d = clip_boxes(box_2d, width=frame.width, height=frame.height)
                if not bool(validate_boxes(box_2d)[0]):
                    report.skipped_invalid_bbox += 1
                    continue

            role = _resolve_role(ann, categories)
            canonical, role_class, ignore = _map_role_to_taxonomy(role)
            report.role_counts[role] = report.role_counts.get(role, 0) + 1
            if ignore:
                report.ignored_role_annotations += 1
            if canonical == "ball":
                report.ball_annotations += 1

            attrs = ann.get("attributes") if isinstance(ann.get("attributes"), dict) else {}
            track_id_raw = ann.get("track_id")
            try:
                track_id = int(track_id_raw) if track_id_raw is not None else None
            except (TypeError, ValueError):
                track_id = None

            team_raw = attrs.get("team")
            jersey_raw = attrs.get("jersey")

            x1, y1, x2, y2 = (float(v) for v in box_2d[0])
            rows.append(
                {
                    "clip_id": clip_id,
                    "frame_id": frame.frame_id,
                    "image_id": image_id,
                    "annotation_id": str(ann.get("id", f"{image_id}_{report.valid_annotations}")),
                    "track_id": track_id,
                    "role": role,
                    "canonical_class_name": canonical,
                    "role_class_name": role_class,
                    "ignore": ignore,
                    "team": str(team_raw) if team_raw not in (None, "") else None,
                    "jersey": str(jersey_raw) if jersey_raw not in (None, "") else None,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "image_width": frame.width,
                    "image_height": frame.height,
                    "split": split,
                    "game_id": game_id,
                }
            )
            report.valid_annotations += 1

        if report.frames_with_ignore_regions > 0:
            logger.debug(
                "Clip %s has %d frames with ignore_regions metadata (parsed, not applied).",
                clip_id,
                report.frames_with_ignore_regions,
            )

        return ClipAnnotations(
            info=clip_info,
            frames=frames,
            annotations=rows,
            categories=categories,
            report=report,
            labels_sha256=file_sha256(labels_path),
        )

    def gt_dataframe(
        self,
        clips_frames: dict[str, tuple[str, list[int]]],
    ) -> tuple[pd.DataFrame, dict[str, bool], list[FrameInfo]]:
        """Build a canonical GT DataFrame for selected `(split, clip_id -> frame_ids)`.

        Returns `(gt_df, ball_annotated_by_clip, ordered_frames)`.
        """
        rows: list[dict[str, Any]] = []
        ball_by_clip: dict[str, bool] = {}
        ordered_frames: list[FrameInfo] = []

        for clip_id in sorted(clips_frames.keys()):
            split, frame_ids = clips_frames[clip_id]
            clip = self.load_clip(split, clip_id)
            ball_by_clip[clip_id] = clip.ball_annotated_clip
            wanted = set(frame_ids)
            for fi in clip.frames:
                if fi.frame_id in wanted:
                    ordered_frames.append(fi)
            for ann in clip.annotations:
                if ann["frame_id"] in wanted:
                    rows.append(ann)

        return to_dataframe(rows, GT_SCHEMA), ball_by_clip, ordered_frames

    def inspect(self, split: str | None = None) -> dict[str, Any]:
        """Summarize available splits, clips, label coverage, and parse reports."""
        target_splits = [split] if split else self.splits()
        summary: dict[str, Any] = {
            "root": str(self.root),
            "exists": self.root.is_dir(),
            "splits": {},
        }
        for sp in target_splits:
            clip_ids = self.clips(sp)
            split_info: dict[str, Any] = {
                "num_clips": len(clip_ids),
                "labeled_clips": 0,
                "unlabeled_clips": 0,
                "total_frames": 0,
                "labeled_frames": 0,
                "game_ids": set(),
                "role_counts": {},
                "clips_with_ball": 0,
                "parse_warnings": {
                    "skipped_missing_bbox": 0,
                    "skipped_invalid_bbox": 0,
                    "skipped_unknown_image": 0,
                    "frames_with_ignore_regions": 0,
                },
                "clips": [],
            }
            for cid in clip_ids:
                labels_path = self._split_path(sp) / cid / "Labels-GameState.json"
                if not labels_path.is_file():
                    split_info["unlabeled_clips"] += 1
                    split_info["clips"].append({"clip_id": cid, "has_labels": False})
                    continue
                clip = self.load_clip(sp, cid)
                split_info["labeled_clips"] += 1
                n_labeled = len(clip.labeled_frames)
                split_info["total_frames"] += len(clip.frames)
                split_info["labeled_frames"] += n_labeled
                if clip.info.game_id:
                    split_info["game_ids"].add(clip.info.game_id)
                if clip.ball_annotated_clip:
                    split_info["clips_with_ball"] += 1
                for role, cnt in clip.report.role_counts.items():
                    split_info["role_counts"][role] = split_info["role_counts"].get(role, 0) + cnt
                split_info["parse_warnings"]["skipped_missing_bbox"] += (
                    clip.report.skipped_missing_bbox
                )
                split_info["parse_warnings"]["skipped_invalid_bbox"] += (
                    clip.report.skipped_invalid_bbox
                )
                split_info["parse_warnings"]["skipped_unknown_image"] += (
                    clip.report.skipped_unknown_image
                )
                split_info["parse_warnings"]["frames_with_ignore_regions"] += (
                    clip.report.frames_with_ignore_regions
                )
                split_info["clips"].append(
                    {
                        "clip_id": cid,
                        "has_labels": True,
                        "game_id": clip.info.game_id,
                        "num_frames": len(clip.frames),
                        "labeled_frames": n_labeled,
                        "ball_annotations": clip.report.ball_annotations,
                        "labeled_frame_rule": clip.report.labeled_frame_rule,
                        "valid_annotations": clip.report.valid_annotations,
                    }
                )
            split_info["game_ids"] = sorted(split_info["game_ids"])
            summary["splits"][sp] = split_info
        return summary
