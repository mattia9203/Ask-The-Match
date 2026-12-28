"""Command-line interface for Ask the Match."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import typer
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from ask_the_match.benchmark.pipeline import (
    evaluate_run,
    prepare_benchmark_manifest,
    run_benchmark,
)
from ask_the_match.benchmark.run_dir import create_run_dir, resolve_run_dir
from ask_the_match.config import load_benchmark_config, load_detector_config
from ask_the_match.datasets.download import (
    DEFAULT_HF_REPO,
    download_split,
    fetch_partial,
    format_bytes,
    remote_info,
)
from ask_the_match.datasets.frame_sources import ImageSequenceSource, VideoSource
from ask_the_match.datasets.manifest import load_manifest
from ask_the_match.datasets.soccernet_gsr import SoccerNetGSRDataset
from ask_the_match.detection import InferenceSettings, build_detector
from ask_the_match.detection.runner import run_inference
from ask_the_match.detection.timing import resolve_device, resolve_half
from ask_the_match.detection.weights import resolve_weights
from ask_the_match.logging_utils import configure_logging
from ask_the_match.paths import data_dir, outputs_dir, repo_root, resolve_path
from ask_the_match.visualization.draw import draw_predictions
from ask_the_match.visualization.qualitative import generate_qualitative_outputs
from ask_the_match.visualization.report import generate_run_report

load_dotenv()

console = Console()
logger = logging.getLogger(__name__)

app = typer.Typer(
    name="ask-the-match",
    help="Ask the Match — football analytics & object detection benchmark CLI.",
    no_args_is_help=True,
)
dataset_app = typer.Typer(help="Inspect, download, and sample SoccerNet-GSR-2024.")
models_app = typer.Typer(help="Download and inspect pretrained detector weights.")
benchmark_app = typer.Typer(help="Prepare manifests, run benchmarks, evaluate, and report.")
detect_app = typer.Typer(help="Run inference on local videos or image folders.")

app.add_typer(dataset_app, name="dataset")
app.add_typer(models_app, name="models")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(detect_app, name="detect")


@app.callback()
def main_callback(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    configure_logging(verbose=verbose)


def _default_detector_configs() -> list[Path]:
    cfg_dir = repo_root() / "configs" / "detectors"
    if not cfg_dir.is_dir():
        return []
    return sorted(cfg_dir.glob("*.yaml"))


def _default_dataset_root() -> Path:
    return data_dir() / "SoccerNetGS"


# ---------------------------------------------------------------------------
# dataset commands
# ---------------------------------------------------------------------------


@dataset_app.command("inspect")
def dataset_inspect(
    root: Path | None = typer.Option(
        None, "--root", help="Path to local SoccerNetGS directory (default: data/SoccerNetGS)."
    ),
    split: str | None = typer.Option(None, "--split", help="Inspect a single split only."),
    json_out: bool = typer.Option(False, "--json", help="Print full JSON summary."),
) -> None:
    """Inspect locally available SoccerNet-GSR splits, clips, annotations, and ball coverage."""
    ds_root = resolve_path(root) if root else _default_dataset_root()
    dataset = SoccerNetGSRDataset(ds_root)
    summary = dataset.inspect(split=split)
    if json_out:
        console.print_json(json.dumps(summary))
        return

    if not summary["exists"] or not summary["splits"]:
        console.print(
            f"[yellow]No SoccerNet-GSR splits found under {ds_root}.[/yellow]\n"
            "Inspect remote sizes with [bold]ask-the-match dataset remote-info[/bold] "
            "or fetch a small sample with "
            "[bold]ask-the-match dataset fetch-sample --split valid "
            "--num-clips 2 --frame-stride 50 --max-frames 10[/bold]."
        )
        return

    table = Table(title=f"SoccerNet-GSR Local Summary ({ds_root})")
    for col in ("Split", "Clips (lbl/unlbl)", "Frames (lbl/tot)", "Games", "Ball clips", "Roles"):
        table.add_column(col)
    for sp, info in summary["splits"].items():
        roles_str = ", ".join(f"{k}:{v}" for k, v in sorted(info["role_counts"].items())) or "-"
        table.add_row(
            sp,
            f"{info['labeled_clips']}/{info['unlabeled_clips']}",
            f"{info['labeled_frames']}/{info['total_frames']}",
            str(len(info["game_ids"])),
            str(info["clips_with_ball"]),
            roles_str,
        )
    console.print(table)
    for sp, info in summary["splits"].items():
        pw = info["parse_warnings"]
        if any(pw.values()):
            console.print(f"[dim]{sp} parse audit: {pw}[/dim]")


@dataset_app.command("remote-info")
def dataset_remote_info(
    repo_id: str = typer.Option(DEFAULT_HF_REPO, "--repo-id", help="Hugging Face dataset repo ID."),
) -> None:
    """Show remote SN-GSR-2024 split archive sizes, revision, and access requirements."""
    info = remote_info(repo_id=repo_id)
    table = Table(title=f"{info['repo_id']} (sha: {str(info['sha'])[:12]}, gated: {info['gated']})")
    table.add_column("Archive")
    table.add_column("Size")
    table.add_column("Bytes", justify="right")
    for f in info["files"]:
        table.add_row(
            f["filename"], f["size_human"], f"{f['size_bytes']:,}" if f["size_bytes"] else "?"
        )
    console.print(table)


@dataset_app.command("download")
def dataset_download(
    split: str = typer.Option(
        ..., "--split", help="Split to download: train, valid, test, or challenge."
    ),
    dest: Path | None = typer.Option(None, "--dest", help="Destination dataset root directory."),
    method: str = typer.Option("hf", "--method", help="Download backend: 'hf' or 'soccernet'."),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Confirm downloading large archives (>1 GiB)."
    ),
    no_extract: bool = typer.Option(False, "--no-extract", help="Skip zip extraction."),
) -> None:
    """Download a full SoccerNet-GSR-2024 split (reports size and requires --yes for >1 GiB)."""
    dest_root = resolve_path(dest) if dest else _default_dataset_root()
    if method == "hf" and not yes:
        info = remote_info()
        match = next((f for f in info["files"] if f["filename"] == f"{split}.zip"), None)
        if match:
            console.print(
                f"Archive [bold]{split}.zip[/bold] is "
                f"[bold]{format_bytes(match['size_bytes'])}[/bold]."
            )
    out = download_split(
        split=split,
        dest_root=dest_root,
        method=method,
        yes=yes,
        extract=not no_extract,
    )
    console.print(f"[green]Split ready at {out}[/green]")


@dataset_app.command("fetch-sample")
def dataset_fetch_sample(
    split: str = typer.Option("valid", "--split", help="Remote split archive to sample from."),
    dest: Path | None = typer.Option(None, "--dest", help="Destination dataset root directory."),
    clips: list[str] | None = typer.Option(None, "--clip", help="Specific clip ID(s) to fetch."),
    num_clips: int | None = typer.Option(None, "--num-clips", help="Number of clips to fetch."),
    labels_only: bool = typer.Option(
        False, "--labels-only", help="Download only Labels-GameState.json files."
    ),
    frame_stride: int = typer.Option(25, "--frame-stride", help="Sample every Nth frame."),
    max_frames: int | None = typer.Option(None, "--max-frames", help="Max frames per clip."),
) -> None:
    """Fetch only labels and/or strided frames from Hugging Face without downloading full zips."""
    dest_root = resolve_path(dest) if dest else _default_dataset_root()
    summary = fetch_partial(
        split=split,
        dest_root=dest_root,
        clips=clips,
        num_clips=num_clips,
        labels_only=labels_only,
        frame_stride=frame_stride,
        max_frames=max_frames,
    )
    console.print(
        f"[green]Fetched {summary['extracted_files']} file(s) ({summary['extracted_human']}) "
        f"from {len(summary['selected_clips'])}/{summary['total_clips_in_archive']} clip(s) "
        f"into {summary['dest_dir']}[/green]"
    )


# ---------------------------------------------------------------------------
# models commands
# ---------------------------------------------------------------------------


@models_app.command("download")
def models_download(
    detector: list[Path] | None = typer.Option(
        None, "--detector", help="Detector YAML path(s). Defaults to all in configs/detectors/."
    ),
) -> None:
    """Download configured pretrained detector weights and print provenance checksums."""
    paths = [resolve_path(p) for p in detector] if detector else _default_detector_configs()
    if not paths:
        raise typer.BadParameter("No detector YAML configs found.")
    for p in paths:
        cfg = load_detector_config(p)
        local_path, prov = resolve_weights(cfg, download=True)
        console.print(
            f"[green]Downloaded {cfg.model_id}[/green] -> {local_path} "
            f"({format_bytes(prov['size_bytes'])}, sha256={prov['sha256'][:16]}...)"
        )


@models_app.command("info")
def models_info(
    detector: list[Path] | None = typer.Option(
        None, "--detector", help="Detector YAML path(s). Defaults to all in configs/detectors/."
    ),
) -> None:
    """Show configured detectors, licensing, local weight availability, and SHA-256 digests."""
    paths = [resolve_path(p) for p in detector] if detector else _default_detector_configs()
    table = Table(title="Configured Detectors")
    for col in ("Model ID", "Backend", "Roles", "License", "Status", "Size", "SHA-256"):
        table.add_column(col)
    for p in paths:
        cfg = load_detector_config(p)
        try:
            _, prov = resolve_weights(cfg, download=False)
            status = "[green]ready[/green]"
            size = format_bytes(prov["size_bytes"])
            sha = prov["sha256"][:12]
        except FileNotFoundError:
            status = "[yellow]missing[/yellow]"
            size = "-"
            sha = "-"
        table.add_row(
            cfg.model_id,
            cfg.backend,
            "Yes" if cfg.supports_roles else "No (N/A)",
            cfg.license,
            status,
            size,
            sha,
        )
    console.print(table)


# ---------------------------------------------------------------------------
# benchmark commands
# ---------------------------------------------------------------------------


@benchmark_app.command("prepare")
def benchmark_prepare(
    config: Path = typer.Option(..., "--config", help="Benchmark YAML config path."),
) -> None:
    """Build and save a deterministic benchmark manifest."""
    cfg = load_benchmark_config(resolve_path(config))
    manifest, manifest_path = prepare_benchmark_manifest(cfg)
    console.print(
        f"[green]Manifest saved:[/green] {manifest_path}\n"
        f"Hash: {manifest.manifest_hash}\n"
        f"Match overlap status: {manifest.match_overlap['status']}"
    )
    for name, sub in manifest.subsets.items():
        console.print(
            f"  - {name}: split={sub.split}, clips={sub.num_clips}, frames={sub.num_frames}"
        )


@benchmark_app.command("run")
def benchmark_run_cmd(
    config: Path = typer.Option(..., "--config", help="Benchmark YAML config path."),
    manifest_path: Path | None = typer.Option(
        None, "--manifest", help="Optional explicit manifest JSON path."
    ),
    models: str | None = typer.Option(
        None, "--models", help="Comma-separated model_ids to run (default: all configured)."
    ),
    device: str | None = typer.Option(None, "--device", help="Device override: auto/cuda/mps/cpu."),
    subset: str | None = typer.Option(None, "--subset", help="Manifest subset override."),
) -> None:
    """Run full fair comparison: inference -> evaluation -> plots -> qualitative -> report."""
    cfg = load_benchmark_config(resolve_path(config))
    manifest = load_manifest(resolve_path(manifest_path)) if manifest_path else None
    models_filter = [m.strip() for m in models.split(",")] if models else None
    run_id, run_dir, _ = run_benchmark(
        cfg=cfg,
        manifest=manifest,
        models_filter=models_filter,
        device_override=device,
        subset_override=subset,
        cli_args={
            "config": str(config),
            "manifest": str(manifest_path) if manifest_path else None,
            "models": models,
            "device": device,
            "subset": subset,
        },
    )
    console.print(
        f"[green]Benchmark complete![/green]\nRun ID: {run_id}\nReport: {run_dir / 'report.md'}"
    )


@benchmark_app.command("infer")
def benchmark_infer(
    config: Path = typer.Option(..., "--config", help="Benchmark YAML config path."),
    model: str = typer.Option(..., "--model", help="Single model_id to run inference for."),
    device: str | None = typer.Option(None, "--device", help="Device override."),
    subset: str | None = typer.Option(None, "--subset", help="Manifest subset override."),
) -> None:
    """Run inference and evaluation for a single configured detector."""
    cfg = load_benchmark_config(resolve_path(config))
    run_id, run_dir, _ = run_benchmark(
        cfg=cfg,
        models_filter=[model],
        device_override=device,
        subset_override=subset,
        cli_args={"config": str(config), "model": model, "device": device, "subset": subset},
    )
    console.print(f"[green]Inference complete:[/green] {run_id} ({run_dir})")


@benchmark_app.command("evaluate")
def benchmark_evaluate(
    run_id: str = typer.Option("latest", "--run-id", help="Run ID or 'latest'."),
    model: str | None = typer.Option(None, "--model", help="Optional model_id/variant_id filter."),
) -> None:
    """Re-run evaluation metrics on saved predictions in a benchmark run directory."""
    resolved_id, run_dir = resolve_run_dir(run_id)
    results = evaluate_run(run_dir, model_filter=[model] if model else None)
    console.print(
        f"[green]Re-evaluated {len(results)} variant(s) in run {resolved_id}[/green] -> "
        f"{run_dir / 'metrics.csv'}"
    )


@benchmark_app.command("report")
def benchmark_report(
    run_id: str = typer.Option("latest", "--run-id", help="Run ID or 'latest'."),
    no_qualitative: bool = typer.Option(False, "--no-qualitative", help="Skip overlay generation."),
) -> None:
    """Regenerate plots, comparison tables, and `report.md` for an existing run."""
    resolved_id, run_dir = resolve_run_dir(run_id)
    report_path = generate_run_report(run_dir, with_qualitative=not no_qualitative)
    console.print(f"[green]Report regenerated for {resolved_id}:[/green] {report_path}")


@benchmark_app.command("visualize")
def benchmark_visualize(
    run_id: str = typer.Option("latest", "--run-id", help="Run ID or 'latest'."),
    clip: str | None = typer.Option(None, "--clip", help="Optional clip_id filter."),
    frame: int | None = typer.Option(None, "--frame", help="Optional frame_id filter."),
    video: bool = typer.Option(False, "--video", help="Render side-by-side MP4 video."),
) -> None:
    """Generate side-by-side qualitative overlay images (and optional video) for a run."""
    resolved_id, run_dir = resolve_run_dir(run_id)
    cfg = load_benchmark_config(run_dir / "config.yaml")
    saved = generate_qualitative_outputs(
        run_dir,
        cfg=cfg,
        clip_filter=clip,
        frame_filter=frame,
        make_video=video,
    )
    console.print(f"[green]Generated {len(saved)} visualization(s) for {resolved_id}[/green]")
    for p in saved:
        console.print(f"  - {p}")


# ---------------------------------------------------------------------------
# detect commands (inference-only on local video or image sequence)
# ---------------------------------------------------------------------------


def _run_local_detection(
    detector_cfg_path: Path,
    source: Path,
    is_video: bool,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    stride: int,
    max_frames: int | None,
    batch_size: int,
    output_dir: Path | None,
    save_annotated: bool,
) -> None:
    cfg = load_detector_config(resolve_path(detector_cfg_path))
    resolved_dev = resolve_device(device)
    half = resolve_half("auto", resolved_dev)
    settings = InferenceSettings(
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=resolved_dev,
        half=half,
        batch_size=batch_size,
    )
    detector = build_detector(cfg, settings)
    detector.load()

    src_path = resolve_path(source)
    frame_source = (
        VideoSource(src_path, stride=stride, max_frames=max_frames)
        if is_video
        else ImageSequenceSource(src_path, stride=stride, max_frames=max_frames)
    )

    if output_dir is not None:
        out_dir = resolve_path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = out_dir.name
    else:
        run_id, out_dir = create_run_dir(f"detect_{cfg.model_id}", base_outputs_dir=outputs_dir())

    variant_id = f"{cfg.model_id}@{imgsz}"
    pred_df, timing = run_inference(
        detector=detector,
        cfg=cfg,
        frames=frame_source,
        settings=settings,
        run_id=run_id,
        variant_id=variant_id,
        warmup_iters=1,
        output_dir=out_dir,
    )

    with (out_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "run_id": run_id,
                "source": str(src_path),
                "model": detector.metadata(),
                "timing": timing,
                "num_predictions": len(pred_df),
            },
            fh,
            indent=2,
        )
    with (out_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, sort_keys=False)

    if save_annotated:
        ann_source = (
            VideoSource(src_path, stride=stride, max_frames=max_frames)
            if is_video
            else ImageSequenceSource(src_path, stride=stride, max_frames=max_frames)
        )
        if is_video:
            writer = None
            fps = (ann_source.fps or 25.0) / max(1, stride)
            out_vid = out_dir / "annotated.mp4"
            try:
                for ref, frame in ann_source:
                    fpreds = (
                        pred_df[pred_df["frame_id"] == ref.frame_id]
                        if not pred_df.empty
                        else pred_df
                    )
                    drawn = draw_predictions(frame, fpreds, conf_threshold=conf, title=variant_id)
                    if writer is None:
                        h, w = drawn.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps), (w, h)
                        )
                    writer.write(drawn)
            finally:
                if writer is not None:
                    writer.release()
        else:
            ann_dir = out_dir / "annotated"
            ann_dir.mkdir(parents=True, exist_ok=True)
            for ref, frame in ann_source:
                fpreds = (
                    pred_df[pred_df["frame_id"] == ref.frame_id] if not pred_df.empty else pred_df
                )
                drawn = draw_predictions(frame, fpreds, conf_threshold=conf, title=variant_id)
                cv2.imwrite(str(ann_dir / f"{ref.frame_id:06d}.jpg"), drawn)

    console.print(
        f"[green]Detection complete:[/green] {len(pred_df)} prediction(s) on "
        f"{timing['num_frames']} frame(s) -> {out_dir}"
    )


@detect_app.command("video")
def detect_video(
    detector: Path = typer.Option(..., "--detector", help="Detector YAML config path."),
    source: Path = typer.Option(..., "--source", help="Path to local video file."),
    imgsz: int = typer.Option(640, "--imgsz", help="Inference input resolution."),
    conf: float = typer.Option(0.25, "--conf", help="Confidence threshold."),
    iou: float = typer.Option(0.7, "--iou", help="NMS IoU threshold."),
    device: str = typer.Option("auto", "--device", help="Device: auto/cuda/mps/cpu."),
    stride: int = typer.Option(1, "--stride", help="Process every Nth frame."),
    max_frames: int | None = typer.Option(None, "--max-frames", help="Maximum frames to process."),
    batch_size: int = typer.Option(8, "--batch-size", help="Inference batch size."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output directory."),
    no_annotate: bool = typer.Option(False, "--no-annotate", help="Skip annotated video export."),
) -> None:
    """Run inference on a local video file (no ground truth required)."""
    _run_local_detection(
        detector_cfg_path=detector,
        source=source,
        is_video=True,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        stride=stride,
        max_frames=max_frames,
        batch_size=batch_size,
        output_dir=output_dir,
        save_annotated=not no_annotate,
    )


@detect_app.command("frames")
def detect_frames(
    detector: Path = typer.Option(..., "--detector", help="Detector YAML config path."),
    source: Path = typer.Option(..., "--source", help="Directory containing image frames."),
    imgsz: int = typer.Option(640, "--imgsz", help="Inference input resolution."),
    conf: float = typer.Option(0.25, "--conf", help="Confidence threshold."),
    iou: float = typer.Option(0.7, "--iou", help="NMS IoU threshold."),
    device: str = typer.Option("auto", "--device", help="Device: auto/cuda/mps/cpu."),
    stride: int = typer.Option(1, "--stride", help="Process every Nth frame."),
    max_frames: int | None = typer.Option(None, "--max-frames", help="Maximum frames to process."),
    batch_size: int = typer.Option(8, "--batch-size", help="Inference batch size."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output directory."),
    no_annotate: bool = typer.Option(False, "--no-annotate", help="Skip annotated frame export."),
) -> None:
    """Run inference on a directory of image frames (no ground truth required)."""
    _run_local_detection(
        detector_cfg_path=detector,
        source=source,
        is_video=False,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        stride=stride,
        max_frames=max_frames,
        batch_size=batch_size,
        output_dir=output_dir,
        save_annotated=not no_annotate,
    )


if __name__ == "__main__":
    app()
