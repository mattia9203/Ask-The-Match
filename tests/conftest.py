"""Shared synthetic fixtures mimicking the verified SoccerNet-GSR-2024 layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


def _write_jpg(
    path: Path, width: int = 64, height: int = 48, color: tuple[int, int, int] = (40, 120, 40)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _make_box_obj(
    ann_id: str,
    image_id: str,
    track_id: int,
    role: str,
    x: float,
    y: float,
    w: float,
    h: float,
    team: str | None = None,
    jersey: str | None = None,
    category_id: int = 1,
    include_role_attr: bool = True,
) -> dict[str, Any]:
    attrs: dict[str, Any] = {"team": team, "jersey": jersey}
    if include_role_attr:
        attrs["role"] = role
    return {
        "id": ann_id,
        "image_id": image_id,
        "track_id": track_id,
        "supercategory": "object",
        "category_id": category_id,
        "attributes": attrs,
        "bbox_image": {
            "x": x,
            "y": y,
            "x_center": x + w * 0.5,
            "y_center": y + h * 0.5,
            "w": w,
            "h": h,
        },
    }


def build_synthetic_sngsr(root: Path) -> Path:
    """Create a tiny SoccerNet-GSR-like tree: 2 splits, 3 clips, 2 game_ids, 4 frames/clip."""
    categories = [
        {"id": 1, "name": "player", "supercategory": "object"},
        {"id": 2, "name": "goalkeeper", "supercategory": "object"},
        {"id": 3, "name": "referee", "supercategory": "object"},
        {"id": 4, "name": "ball", "supercategory": "object"},
        {"id": 5, "name": "pitch", "supercategory": "pitch"},
    ]

    specs = [
        ("train", "SNGS-001", "100", True),
        ("train", "SNGS-002", "100", False),
        ("valid", "SNGS-003", "200", False),
    ]

    for split, clip_id, game_id, has_ball in specs:
        clip_dir = root / split / clip_id
        img_dir = clip_dir / "img1"
        images = []
        annotations = []

        for fid in range(1, 5):
            fname = f"{fid:06d}.jpg"
            _write_jpg(img_dir / fname, width=64, height=48)
            image_id = f"{clip_id}_{fid:06d}"
            # Frame 4 is intentionally unlabeled.
            is_labeled = fid <= 3
            images.append(
                {
                    "image_id": image_id,
                    "file_name": fname,
                    "width": 64,
                    "height": 48,
                    "is_labeled": is_labeled,
                    "has_labeled_person": is_labeled,
                }
            )
            if not is_labeled:
                continue

            # Player, goalkeeper, referee, and ignored 'other'
            annotations.append(
                _make_box_obj(
                    f"{image_id}_p1",
                    image_id,
                    1,
                    "player",
                    4,
                    8,
                    12,
                    26,
                    team="left",
                    jersey="10",
                    category_id=1,
                )
            )
            annotations.append(
                _make_box_obj(
                    f"{image_id}_gk",
                    image_id,
                    2,
                    "goalkeeper",
                    22,
                    6,
                    10,
                    30,
                    team="right",
                    jersey="1",
                    category_id=2,
                )
            )
            # Referee uses category fallback (no attributes.role) to test metadata resolution.
            annotations.append(
                _make_box_obj(
                    f"{image_id}_ref",
                    image_id,
                    3,
                    "referee",
                    40,
                    10,
                    10,
                    24,
                    team=None,
                    jersey=None,
                    category_id=3,
                    include_role_attr=False,
                )
            )
            annotations.append(
                _make_box_obj(
                    f"{image_id}_oth",
                    image_id,
                    4,
                    "other",
                    54,
                    2,
                    8,
                    20,
                    team=None,
                    jersey=None,
                    category_id=1,
                )
            )
            if has_ball and fid in (1, 2):
                annotations.append(
                    _make_box_obj(
                        f"{image_id}_ball", image_id, 99, "ball", 30, 30, 6, 6, category_id=4
                    )
                )

        # Add non-object pitch, missing bbox_image, degenerate box, and unknown image_id rows.
        annotations.append(
            {
                "id": "pitch_1",
                "image_id": f"{clip_id}_000001",
                "supercategory": "pitch",
                "category_id": 5,
            }
        )
        annotations.append(
            {
                "id": "missing_bbox",
                "image_id": f"{clip_id}_000001",
                "track_id": 50,
                "supercategory": "object",
                "category_id": 1,
                "attributes": {"role": "player", "team": "left", "jersey": None},
            }
        )
        annotations.append(
            _make_box_obj(
                f"{clip_id}_degen", f"{clip_id}_000001", 51, "player", 10, 10, 0, 15, category_id=1
            )
        )
        annotations.append(
            _make_box_obj(
                f"{clip_id}_unk", "does_not_exist", 52, "player", 10, 10, 10, 15, category_id=1
            )
        )

        payload = {
            "info": {
                "id": clip_id,
                "name": clip_id,
                "game_id": game_id,
                "frame_rate": 25,
                "seq_length": 4,
                "im_dir": "img1",
            },
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        (clip_dir / "Labels-GameState.json").write_text(json.dumps(payload), encoding="utf-8")

    return root


@pytest.fixture()
def synthetic_sngsr(tmp_path: Path) -> Path:
    """Fixture providing a small synthetic SoccerNet-GSR-2024 directory tree."""
    return build_synthetic_sngsr(tmp_path / "SoccerNetGS")
