"""Tests for SoccerNet-GSR-2024 parsing, validation, and error handling."""

from pathlib import Path

import pytest

from ask_the_match.datasets.soccernet_gsr import SoccerNetGSRDataset


def test_parse_clip_metadata_roles_and_audit(synthetic_sngsr: Path) -> None:
    ds = SoccerNetGSRDataset(synthetic_sngsr)
    assert ds.splits() == ["train", "valid"]
    assert ds.clips("train") == ["SNGS-001", "SNGS-002"]

    clip = ds.load_clip("train", "SNGS-001")
    assert clip.info.game_id == "100"
    assert clip.info.frame_rate == 25.0
    assert clip.ball_annotated_clip is True
    assert len(clip.frames) == 4
    # Frame 4 has is_labeled=False / has_labeled_person=False
    assert [f.frame_id for f in clip.labeled_frames] == [1, 2, 3]
    assert clip.frames[0].timestamp_ms == pytest.approx(0.0)
    assert clip.frames[1].timestamp_ms == pytest.approx(40.0)

    r = clip.report
    assert r.non_object_annotations == 1  # pitch
    assert r.skipped_missing_bbox == 1
    assert r.skipped_invalid_bbox == 1  # zero width
    assert r.skipped_unknown_image == 1
    assert r.ignored_role_annotations == 3  # role == "other" across 3 labeled frames
    assert r.ball_annotations == 2
    assert r.labeled_frame_rule == "is_labeled_and_has_labeled_person"

    # Referee resolved from categories when attributes.role is missing.
    roles = {row["role"] for row in clip.annotations}
    assert roles == {"player", "goalkeeper", "referee", "other", "ball"}
    other_rows = [row for row in clip.annotations if row["role"] == "other"]
    assert all(row["ignore"] is True for row in other_rows)


def test_clip_without_ball(synthetic_sngsr: Path) -> None:
    ds = SoccerNetGSRDataset(synthetic_sngsr)
    clip = ds.load_clip("valid", "SNGS-003")
    assert clip.ball_annotated_clip is False
    assert clip.report.ball_annotations == 0


def test_missing_and_malformed_json_errors(tmp_path: Path) -> None:
    ds = SoccerNetGSRDataset(tmp_path)
    with pytest.raises(FileNotFoundError, match="Labels-GameState.json not found"):
        ds.load_clip("valid", "MISSING")

    bad_dir = tmp_path / "valid" / "BAD"
    bad_dir.mkdir(parents=True)
    bad_file = bad_dir / "Labels-GameState.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        ds.load_clip("valid", "BAD")
