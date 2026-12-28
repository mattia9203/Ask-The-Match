"""Frame sources for image sequences and local video files."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class FrameRef:
    """Identifier metadata for a single video or dataset frame."""

    clip_id: str
    frame_id: int
    image_id: str
    timestamp_ms: float | None = None
    path: Path | None = None


def parse_frame_id(filename: str, fallback: int) -> int:
    """Extract integer 1-based frame index from a filename stem when numeric."""
    stem = Path(filename).stem
    try:
        return int(stem)
    except ValueError:
        digits = "".join(ch for ch in stem if ch.isdigit())
        return int(digits) if digits else fallback


class ImageSequenceSource:
    """Iterates over ordered image files in a directory."""

    def __init__(
        self,
        directory: str | Path,
        clip_id: str | None = None,
        fps: float | None = None,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.directory}")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self.clip_id = clip_id or self.directory.parent.name or self.directory.name
        self.fps = fps
        self.stride = stride
        self.max_frames = max_frames
        self._files = sorted(
            p
            for p in self.directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def __len__(self) -> int:
        selected = self._files[:: self.stride]
        if self.max_frames is not None:
            selected = selected[: self.max_frames]
        return len(selected)

    def __iter__(self) -> Iterator[tuple[FrameRef, np.ndarray]]:
        count = 0
        for idx, img_path in enumerate(self._files):
            if idx % self.stride != 0:
                continue
            if self.max_frames is not None and count >= self.max_frames:
                break
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Failed to read image: {img_path}")
            frame_id = parse_frame_id(img_path.name, fallback=idx + 1)
            ts = ((frame_id - 1) * 1000.0 / self.fps) if self.fps and self.fps > 0 else None
            ref = FrameRef(
                clip_id=self.clip_id,
                frame_id=frame_id,
                image_id=img_path.stem,
                timestamp_ms=ts,
                path=img_path,
            )
            yield ref, image
            count += 1


class VideoSource:
    """Iterates over frames from a local video file using OpenCV."""

    def __init__(
        self,
        video_path: str | Path,
        clip_id: str | None = None,
        stride: int = 1,
        max_frames: int | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self.clip_id = clip_id or self.video_path.stem
        self.stride = stride
        self.max_frames = max_frames

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise OSError(f"Failed to open video file: {self.video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps: float | None = fps if fps > 0 else None
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()

    def __iter__(self) -> Iterator[tuple[FrameRef, np.ndarray]]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise OSError(f"Failed to open video file: {self.video_path}")
        try:
            idx = 0
            yielded = 0
            while True:
                if self.max_frames is not None and yielded >= self.max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % self.stride == 0:
                    frame_id = idx + 1
                    ts = (idx * 1000.0 / self.fps) if self.fps else None
                    ref = FrameRef(
                        clip_id=self.clip_id,
                        frame_id=frame_id,
                        image_id=f"{frame_id:06d}",
                        timestamp_ms=ts,
                        path=self.video_path,
                    )
                    yield ref, frame
                    yielded += 1
                idx += 1
        finally:
            cap.release()
