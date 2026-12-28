"""End-to-end benchmark smoke test using mock detectors and synthetic SN-GSR data."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from ask_the_match.cli import app

runner = CliRunner()


def test_end_to_end_cli_benchmark_smoke(
    synthetic_sngsr: Path,
    tmp_path: Path,
    monkeypatch,
) -> None:
    out_root = tmp_path / "outputs"
    monkeypatch.setenv("ATM_OUTPUTS_DIR", str(out_root))

    # Ground-truth boxes in synthetic SNGS-003 (valid split) across frames 1, 2, 3.
    gt_boxes = [
        {"xyxy": [4, 8, 16, 34], "score": 0.95, "class_id": 0},  # player
        {"xyxy": [22, 6, 32, 36], "score": 0.92, "class_id": 1},  # goalkeeper
        {"xyxy": [40, 10, 50, 34], "score": 0.90, "class_id": 2},  # referee
    ]
    coco_boxes = [
        {"xyxy": [4, 8, 16, 34], "score": 0.95, "class_id": 0},
        {"xyxy": [22, 6, 32, 36], "score": 0.92, "class_id": 0},
        {"xyxy": [40, 10, 50, 34], "score": 0.90, "class_id": 0},
    ]

    coco_yaml = tmp_path / "mock_coco.yaml"
    coco_yaml.write_text(
        yaml.safe_dump(
            {
                "model_id": "mock_coco",
                "display_name": "Mock COCO",
                "backend": "mock",
                "supports_roles": False,
                "license": "MIT",
                "weights": {"source": "local", "path": "unused"},
                "class_mapping": [
                    {"raw_name": "person", "canonical": "person", "role": None},
                    {"raw_name": "sports ball", "canonical": "ball", "role": "ball"},
                ],
                "defaults": {"fixed_detections": coco_boxes},
            }
        ),
        encoding="utf-8",
    )

    fb_yaml = tmp_path / "mock_fb.yaml"
    fb_yaml.write_text(
        yaml.safe_dump(
            {
                "model_id": "mock_football",
                "display_name": "Mock Football",
                "backend": "mock",
                "supports_roles": True,
                "license": "MIT",
                "weights": {"source": "local", "path": "unused"},
                "class_mapping": [
                    {"raw_name": "player", "canonical": "person", "role": "player"},
                    {"raw_name": "goalkeeper", "canonical": "person", "role": "goalkeeper"},
                    {"raw_name": "referee", "canonical": "person", "role": "referee"},
                    {"raw_name": "ball", "canonical": "ball", "role": "ball"},
                ],
                "defaults": {"fixed_detections": gt_boxes},
            }
        ),
        encoding="utf-8",
    )

    bench_yaml = tmp_path / "smoke_bench.yaml"
    bench_yaml.write_text(
        yaml.safe_dump(
            {
                "name": "smoke_test",
                "dataset": {
                    "type": "soccernet_gsr",
                    "root": str(synthetic_sngsr),
                    "splits": {"valid": "valid"},
                },
                "manifest": {
                    "path": str(tmp_path / "manifest.json"),
                    "seed": 42,
                    "evaluate_subset": "evaluation",
                    "subsets": {
                        "evaluation": {"split": "valid", "num_clips": 1, "frame_stride": 1}
                    },
                },
                "detectors": [str(coco_yaml), str(fb_yaml)],
                "inference": {"imgsz": 640, "batch_size": 2, "device": "cpu", "warmup_iters": 1},
                "evaluation": {"operating_conf": 0.25, "match_iou": 0.5},
                "reporting": {"qualitative_frames": 2, "seed": 0, "make_video": False},
            }
        ),
        encoding="utf-8",
    )

    prep = runner.invoke(app, ["benchmark", "prepare", "--config", str(bench_yaml)])
    assert prep.exit_code == 0, prep.output

    run1 = runner.invoke(app, ["benchmark", "run", "--config", str(bench_yaml)])
    assert run1.exit_code == 0, run1.output
    run1_id = (out_root / "latest_run.txt").read_text(encoding="utf-8").strip()
    run1_dir = out_root / "runs" / run1_id

    for rel in (
        "config.yaml",
        "metadata.json",
        "manifest.json",
        "ground_truth.parquet",
        "metrics.csv",
        "comparison.csv",
        "comparison.md",
        "report.md",
        "predictions/mock_coco@640/predictions.parquet",
        "predictions/mock_coco@640/predictions_merged_shared.parquet",
        "predictions/mock_coco@640/timing.json",
        "predictions/mock_football@640/predictions.parquet",
        "metrics/mock_coco@640/shared.json",
        "metrics/mock_coco@640/roles.json",
        "metrics/mock_football@640/roles.json",
    ):
        assert (run1_dir / rel).is_file(), f"Missing artifact: {rel}"

    assert list((run1_dir / "plots").glob("*.png"))
    assert list((run1_dir / "qualitative").glob("*.jpg"))

    report_text = (run1_dir / "report.md").read_text(encoding="utf-8")
    assert "AP50 Person" in report_text
    assert "1.0000" in report_text
    assert "N/A" in report_text

    # A second run must create a distinct run directory (never overwrite).
    run2 = runner.invoke(app, ["benchmark", "run", "--config", str(bench_yaml)])
    assert run2.exit_code == 0, run2.output
    run2_id = (out_root / "latest_run.txt").read_text(encoding="utf-8").strip()
    assert run2_id != run1_id
    assert run1_dir.is_dir()
