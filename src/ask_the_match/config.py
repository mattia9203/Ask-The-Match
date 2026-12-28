"""Pydantic configuration models and YAML loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class WeightsConfig(BaseModel):
    """Location and provenance for detector weights."""

    source: Literal["ultralytics_asset", "huggingface", "local"]
    name: str | None = None
    url: str | None = None
    repo_id: str | None = None
    filename: str | None = None
    revision: str = "main"
    path: str | None = None


class ClassMappingEntry(BaseModel):
    """Mapping from a model's raw class name to canonical/role taxonomies."""

    raw_name: str
    canonical: Literal["person", "ball"]
    role: Literal["player", "goalkeeper", "referee", "ball"] | None = None


class DetectorConfig(BaseModel):
    """Configuration for a single object detector."""

    model_id: str
    display_name: str
    backend: str = "ultralytics"
    supports_roles: bool = False
    license: str = "unknown"
    source_url: str | None = None
    pretraining_dataset: str | None = None
    notes: str | None = None
    weights: WeightsConfig
    class_mapping: list[ClassMappingEntry]
    defaults: dict[str, Any] = Field(default_factory=dict)


class SubsetConfig(BaseModel):
    """Definition of one dataset subset inside a benchmark manifest."""

    split: str
    num_clips: int | None = None
    clip_ids: list[str] | None = None
    frame_stride: int = 1
    max_frames_per_clip: int | None = None
    exclude_games_from: list[str] = Field(default_factory=list)


class DatasetConfig(BaseModel):
    """Dataset location and split directory mapping."""

    type: Literal["soccernet_gsr"] = "soccernet_gsr"
    root: str = "data/SoccerNetGS"
    splits: dict[str, str] = Field(default_factory=lambda: {"valid": "valid"})


class ManifestConfig(BaseModel):
    """Manifest generation settings."""

    path: str = "outputs/manifests/baseline.json"
    seed: int = 42
    evaluate_subset: str = "evaluation"
    subsets: dict[str, SubsetConfig]


class InferenceConfig(BaseModel):
    """Shared inference settings applied identically to all evaluated detectors."""

    imgsz: int | list[int] = 640
    conf_collect: float = 0.001
    nms_iou: float = 0.7
    max_det: int = 300
    batch_size: int = 8
    device: str = "auto"
    half: bool | Literal["auto"] = "auto"
    warmup_iters: int = 3

    @property
    def imgsz_list(self) -> list[int]:
        """Return configured resolutions as a list (primary first)."""
        if isinstance(self.imgsz, int):
            return [self.imgsz]
        return list(self.imgsz)

    @field_validator("conf_collect")
    @classmethod
    def _validate_conf(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("conf_collect must be in [0, 1]")
        return v

    @field_validator("batch_size")
    @classmethod
    def _validate_batch(cls, v: int) -> int:
        if v < 1:
            raise ValueError("batch_size must be >= 1")
        return v


class EvaluationConfig(BaseModel):
    """Evaluation protocol and threshold settings."""

    operating_conf: float = 0.25
    match_iou: float = 0.5
    protocols: list[Literal["shared", "roles"]] = Field(default_factory=lambda: ["shared", "roles"])
    ball_policy: Literal["clip_has_ball_annotations", "frames_with_ball_annotations"] = (
        "clip_has_ball_annotations"
    )
    merge_nms_iou: float = 0.7
    max_det: int = 300
    height_bins: list[float] = Field(default_factory=lambda: [0.0, 32.0, 64.0, 128.0, 100000.0])


class ReportingConfig(BaseModel):
    """Qualitative analysis and report settings."""

    qualitative_frames: int = 12
    seed: int = 0
    make_video: bool = False


class BenchmarkConfig(BaseModel):
    """Top-level benchmark configuration."""

    name: str
    description: str | None = None
    dataset: DatasetConfig
    manifest: ManifestConfig
    detectors: list[str]
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
    return data


def load_detector_config(path: str | Path) -> DetectorConfig:
    """Load and validate a detector configuration YAML file."""
    return DetectorConfig.model_validate(load_yaml(path))


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    """Load and validate a benchmark configuration YAML file."""
    return BenchmarkConfig.model_validate(load_yaml(path))
