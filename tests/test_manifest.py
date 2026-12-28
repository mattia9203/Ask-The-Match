"""Tests for deterministic benchmark manifests and game-level separation."""

from pathlib import Path

from ask_the_match.config import BenchmarkConfig, DatasetConfig, ManifestConfig, SubsetConfig
from ask_the_match.datasets.manifest import build_manifest, load_manifest, save_manifest
from ask_the_match.datasets.soccernet_gsr import SoccerNetGSRDataset


def test_manifest_deterministic_hash_and_game_exclusion(
    synthetic_sngsr: Path, tmp_path: Path
) -> None:
    ds = SoccerNetGSRDataset(synthetic_sngsr)
    cfg = BenchmarkConfig(
        name="test_manifest",
        dataset=DatasetConfig(
            root=str(synthetic_sngsr), splits={"train": "train", "valid": "valid"}
        ),
        manifest=ManifestConfig(
            path=str(tmp_path / "m.json"),
            seed=7,
            evaluate_subset="evaluation",
            subsets={
                "exploration": SubsetConfig(split="train", num_clips=1, frame_stride=2),
                "evaluation": SubsetConfig(
                    split="valid",
                    num_clips=1,
                    frame_stride=1,
                    exclude_games_from=["exploration"],
                ),
            },
        ),
        detectors=[],
    )
    m1 = build_manifest(ds, cfg)
    m2 = build_manifest(ds, cfg)
    assert m1.manifest_hash == m2.manifest_hash
    assert m1.match_overlap["status"] == "disjoint"
    # Stride 2 on labeled frames [1, 2, 3] selects [1, 3].
    exp_frames = next(iter(m1.subsets["exploration"].clips.values()))
    assert exp_frames == [1, 3]
    # Unlabeled frame 4 must never appear.
    eval_frames = m1.subsets["evaluation"].clips["SNGS-003"]
    assert eval_frames == [1, 2, 3]

    out = save_manifest(m1, tmp_path / "manifest.json")
    loaded = load_manifest(out)
    assert loaded.manifest_hash == m1.manifest_hash


def test_manifest_skips_labeled_clips_without_images(synthetic_sngsr: Path, tmp_path: Path) -> None:
    # Delete images from SNGS-001 so only SNGS-002 has image frames on disk.
    for jpg in (synthetic_sngsr / "train" / "SNGS-001" / "img1").glob("*.jpg"):
        jpg.unlink()

    ds = SoccerNetGSRDataset(synthetic_sngsr)
    cfg = BenchmarkConfig(
        name="test_skip_no_images",
        dataset=DatasetConfig(
            root=str(synthetic_sngsr),
            splits={"train": "train"},
        ),
        manifest=ManifestConfig(
            path=str(tmp_path / "m2.json"),
            seed=42,
            evaluate_subset="evaluation",
            subsets={
                "evaluation": SubsetConfig(split="train", num_clips=1, frame_stride=1),
            },
        ),
        detectors=[],
    )
    manifest = build_manifest(ds, cfg)
    assert list(manifest.subsets["evaluation"].clips.keys()) == ["SNGS-002"]
