"""Dataset adapters, frame sources, download utilities, and benchmark manifests."""

from ask_the_match.datasets.frame_sources import FrameRef, ImageSequenceSource, VideoSource
from ask_the_match.datasets.manifest import Manifest, build_manifest, load_manifest, save_manifest
from ask_the_match.datasets.soccernet_gsr import (
    ClipAnnotations,
    ClipInfo,
    FrameInfo,
    ParseReport,
    SoccerNetGSRDataset,
)

__all__ = [
    "ClipAnnotations",
    "ClipInfo",
    "FrameInfo",
    "FrameRef",
    "ImageSequenceSource",
    "Manifest",
    "ParseReport",
    "SoccerNetGSRDataset",
    "VideoSource",
    "build_manifest",
    "load_manifest",
    "save_manifest",
]
