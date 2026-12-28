"""Tests for zip-slip rejection and remote info size formatting."""

import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ask_the_match.datasets.download import format_bytes, remote_info, safe_extract


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")

    with pytest.raises(ValueError, match="Unsafe zip member path"):
        safe_extract(bad_zip, tmp_path / "dest")


def test_safe_extract_normal_file(tmp_path: Path) -> None:
    good_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("SNGS-001/img1/000001.jpg", b"fakejpg")

    count = safe_extract(good_zip, tmp_path / "dest")
    assert count == 1
    assert (tmp_path / "dest" / "SNGS-001" / "img1" / "000001.jpg").is_file()


def test_remote_info_mocked() -> None:
    sib1 = MagicMock(rfilename="valid.zip", size=1024 * 1024 * 10)
    sib2 = MagicMock(rfilename="README.md", size=24)
    mock_info = MagicMock(sha="abc123", gated=False, private=False, siblings=[sib1, sib2])

    with patch("ask_the_match.datasets.download.HfApi") as mock_api_cls:
        mock_api_cls.return_value.dataset_info.return_value = mock_info
        info = remote_info("SoccerNet/SN-GSR-2024")

    assert info["sha"] == "abc123"
    assert info["gated"] is False
    assert len(info["files"]) == 1
    assert info["files"][0]["filename"] == "valid.zip"
    assert format_bytes(1024) == "1.00 KiB"
