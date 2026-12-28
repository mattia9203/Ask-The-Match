# Ask the Match

An end-to-end AI-powered football analytics platform — transforming broadcast match footage into structured tracking and event data, tactical metrics, and grounded natural-language match analysis.

> **Current Implementation Status:** **Phase 1 — Object Detection & Reproducible Benchmark** is implemented. Future phases (tracking, team assignment, pitch projection, data platform, metrics, LLM assistant, web app, and cloud deployment) are designed in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) and **not implemented yet**.

## Example Future Use Cases

Once later phases are built, the platform will answer questions grounded strictly in computed tracking data (with supporting charts and video timestamps):

- *"Which player covered the most distance?"*
- *"When was the defensive block less compact?"*
- *"Which team dominated a particular area of the pitch?"*
- *"Show me the sequence in which the midfield left excessive space between the lines."*

## Target Architecture

```mermaid
flowchart TD
    A["Football Video / Frames"] --> B["Phase 1: Object Detection<br/>(Implemented)"]
    B --> C["Phase 2: Multi-Object Tracking"]
    C --> D["Phase 3: Team Assignment"]
    D --> E["Phase 4: Pitch Landmark Detection<br/>& Coordinate Projection"]
    E --> F["Structured Tracking Data (Parquet)"]
    F --> G["Phase 5: Data Platform (DuckDB / BigQuery + dbt)"]
    G --> H["Phase 6: Football Metrics & Event Detection"]
    H --> I["Phase 7: LLM Assistant (Tools / Text-to-SQL / RAG)"]
    I --> J["Phase 8: Interactive Application"]
    J -.-> K["Phase 9: Cloud & MLOps (Docker / Terraform / GCP)"]
```

## Project Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Object detection & fair benchmark | **Implemented** |
| 2 | Multi-object tracking (ByteTrack / BoT-SORT) | Planned |
| 3 | Team assignment (color clustering / DINOv2 / SigLIP) | Planned |
| 4 | Pitch detection & coordinate projection | Planned |
| 5 | Data engineering platform (Parquet, DuckDB/BigQuery, dbt) | Planned |
| 6 | Football metrics & event detection | Planned |
| 7 | LLM-powered assistant | Planned |
| 8 | Interactive application (Streamlit / custom web app) | Planned |
| 9 | Cloud deployment & productionization (Docker, Terraform, GCP) | Planned |

See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) for full details per phase, architectural decisions, and candidate technologies.

## Current Scope: Object Detection Benchmark

Compares two pretrained detectors fairly without fine-tuning:

| Model ID | Architecture | Source | Pretraining Data | Mapped Classes | Roles? | License |
|---|---|---|---|---|---|---|
| `yolo11m_coco` | Ultralytics YOLO11m | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) | COCO 2017 | `person`→`person`, `sports ball`→`ball` | No (`N/A`) | AGPL-3.0 |
| `yolo11m_football` | Ultralytics YOLO11m | [martinjolif/yolo-football-player-detection](https://huggingface.co/martinjolif/yolo-football-player-detection) | `martinjolif/football-player-detection` (Roboflow) | `player`/`goalkeeper`/`referee`→`person`, `ball`→`ball` | Yes | AGPL-3.0 |

Primary research and evaluation dataset: **[SoccerNet-GSR-2024](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024)** ([sn-gamestate](https://github.com/SoccerNet/sn-gamestate)).

The architecture is backend-extensible via a detector registry (`src/ask_the_match/detection/registry.py`) so additional YOLO checkpoints, RF-DETR, or dedicated ball detectors can be plugged in without rewriting evaluation logic.

## Repository Structure

```text
Ask-The-Match/
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml
├── configs/
│   ├── detectors/          # yolo11m_coco.yaml, yolo11m_football.yaml
│   └── benchmarks/         # baseline.yaml, smoke.yaml, resolution_sweep.yaml
├── docs/
│   ├── PROJECT_PLAN.md
│   ├── ARCHITECTURE.md
│   ├── DETECTION_BENCHMARK.md
│   └── DATASETS_AND_MODELS.md
├── src/ask_the_match/
│   ├── datasets/           # SoccerNet-GSR adapter, downloader, manifest, frame sources
│   ├── detection/          # Detector ABC, registry, Ultralytics & mock backends, runner
│   ├── evaluation/         # Protocols A/B, IoU matching, COCO AP, metrics
│   ├── benchmark/          # Run directory & multi-model orchestration
│   ├── visualization/      # Overlays, qualitative failure analysis, plots, report
│   └── cli.py              # `ask-the-match` Typer CLI
├── scripts/                # Convenience wrappers for smoke subset fetching
├── notebooks/              # Google Colab benchmark template
├── tests/                  # Automated unit & synthetic end-to-end smoke tests
├── data/                   # Local datasets (gitignored)
├── models/                 # Downloaded weights (gitignored)
└── outputs/                # Immutable benchmark runs & reports (gitignored)
```

## Prerequisites

- **Python:** `>=3.10,<3.13` (Python **3.11** recommended; tested on **3.12**).
- **Optional GPU:** NVIDIA CUDA GPU (e.g., RTX 4060 Ti 8 GB VRAM) recommended for full benchmarks; CPU and Apple MPS are supported for development and smoke checks.

## Installation

### Windows (PowerShell + NVIDIA CUDA — Recommended for Full Benchmarks)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[detect,dev]"
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

### macOS (Apple Silicon / CPU / MPS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[detect,dev]"
```

> On Apple MPS, FP16 is disabled automatically for stability; if MPS raises a runtime error during inference, the Ultralytics backend logs a warning and falls back to CPU.
>
> **iCloud Drive warning:** If `~/Desktop` or `~/Documents` is synced with iCloud Drive ("Optimize Mac Storage"), macOS may evict project or virtualenv files to dataless cloud stubs, causing Python/`pip`/`pytest` to hang. Create your virtualenv outside iCloud (e.g., `python3.12 -m venv ~/.venvs/ask-the-match`) or name it `.venv.nosync`, and mark the repo folder **Keep Downloaded** in Finder (or move it outside iCloud-synced folders).

### Google Colab

Open [notebooks/colab_benchmark.ipynb](notebooks/colab_benchmark.ipynb) on a GPU runtime, which installs `.[detect,dev]`, downloads model weights, fetches a subset (or mounts Google Drive), and executes the CLI with `--device cuda`.

### Minimal / CI Install (No PyTorch / Ultralytics Required)

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

Optionally install SoccerNet's official downloader extra: `pip install -e ".[soccernet]"`.

Copy `.env.example` to `.env` if you need to override runtime directories or supply an optional `HF_TOKEN` (never commit `.env`).

## Model Weights & Dataset Acquisition

### 1. Download Pretrained Detector Weights

```bash
ask-the-match models download
ask-the-match models info
```

Weights are saved under `models/` (gitignored) with SHA-256 provenance recorded inside every run's `metadata.json`.

### 2. Inspect & Download SoccerNet-GSR-2024

Full split archives are large (`train.zip` ~9.1 GiB, `valid.zip` ~10.4 GiB, `test.zip` ~8.2 GiB, `challenge.zip` ~5.0 GiB). Check sizes first:

```bash
ask-the-match dataset remote-info
```

**Recommended to start (partial fetch via HTTP range reads — no full 10+ GiB zip download):**

```bash
# Labels only for a small sample (all 58 valid JSONs total ~1.30 GiB due to pitch/camera metadata)
ask-the-match dataset fetch-sample --split valid --labels-only --num-clips 2

# Small smoke sample (2 clips, every 50th frame, max 10 frames/clip)
ask-the-match dataset fetch-sample --split valid --num-clips 2 --frame-stride 50 --max-frames 10

# Inspect local dataset summary
ask-the-match dataset inspect --split valid
```

**Full split download (requires `--yes` for archives >1 GiB):**

```bash
ask-the-match dataset download --split valid --method hf --yes
```

See [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) for manual download instructions, `SoccerNetDownloader` usage, and using an existing local dataset folder.

## Quick Start: Local Video Inference (No Ground Truth Needed)

```bash
ask-the-match detect video \
  --detector configs/detectors/yolo11m_football.yaml \
  --source path/to/clip.mp4 \
  --imgsz 640 \
  --conf 0.25 \
  --stride 2
```

For a directory of image frames:

```bash
ask-the-match detect frames \
  --detector configs/detectors/yolo11m_coco.yaml \
  --source path/to/img1
```

Outputs `predictions.parquet`, `timing.json`, `metadata.json`, and annotated media under `outputs/runs/<run_id>/`.

## Reproducing the Detection Benchmark

```bash
# Smoke test (fast sanity check)
ask-the-match benchmark prepare --config configs/benchmarks/smoke.yaml
ask-the-match benchmark run --config configs/benchmarks/smoke.yaml

# Primary fair comparison (640 px, identical frames & settings)
ask-the-match benchmark prepare --config configs/benchmarks/baseline.yaml
ask-the-match benchmark run --config configs/benchmarks/baseline.yaml

# Optional multi-resolution sweep (kept separate from primary comparison)
ask-the-match benchmark run --config configs/benchmarks/resolution_sweep.yaml

# Regenerate report/plots or render side-by-side failure analysis video
ask-the-match benchmark report --run-id latest
ask-the-match benchmark visualize --run-id latest --video
```

### Other Useful Commands

```bash
ask-the-match benchmark infer --config configs/benchmarks/baseline.yaml --model yolo11m_football
ask-the-match benchmark evaluate --run-id latest
```

## Comparison Methodology

Because COCO groups all humans into `person` while the football detector separates `player`, `goalkeeper`, and `referee`, naive multiclass mAP comparisons are misleading. This benchmark runs two protocols:

- **Protocol A (Shared classes):** Merges football human roles into canonical `person` and applies identical class-agnostic merge NMS (`merge_nms_iou: 0.7`) to both models within each canonical class. Ball evaluation runs only on frames eligible under `ball_policy` (marked `N/A` when no ball annotations exist).
- **Protocol B (Football-specific roles):** Evaluates `player`, `goalkeeper`, `referee`, and `ball` independently plus a role confusion matrix. Models without role support (`yolo11m_coco`) report `N/A`, never `0`.

Both detectors see the **exact same manifest frames**, resolution, confidence cutoff (`0.001` for untruncated AP curves), NMS IoU (`0.7`), `max_det` (`300`), device, and precision. AP50 and AP50–95 are computed pooled across all evaluated images (COCO 101-point interpolation), never averaged per frame. Full details: [docs/DETECTION_BENCHMARK.md](docs/DETECTION_BENCHMARK.md).

## Benchmark Output Artifacts

Every run creates an immutable directory `outputs/runs/<UTC_TIMESTAMP>_<name>_<hex>/`:

- `config.yaml`, `metadata.json` (hardware, software, git commit, model SHA-256), `manifest.json`
- `ground_truth.parquet`
- `predictions/<variant_id>/predictions.parquet`, `predictions_merged_shared.parquet`, `timing.json`
- `metrics/<variant_id>/shared.json`, `roles.json`, `matches_shared.parquet`, `matches_roles.parquet`
- `metrics.csv`, `comparison.csv`, `comparison.md`
- `plots/*.png` (mAP, P/R/F1, per-class AP, PR curves, height-bin recall, speed, role confusion, resolution sweep)
- `qualitative/*.jpg` (side-by-side TP/FP/FN overlays; optional `comparison.mp4`)
- `report.md`

> **No benchmark results are fabricated or hard-coded in this README.** Run the benchmark on your target machine and inspect `outputs/runs/<run_id>/report.md`.

## Known Limitations

- **Pretraining data overlap:** Overlap between `martinjolif/football-player-detection` (Roboflow Universe) and SoccerNet-GSR-2024 cannot be completely ruled out; see [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md).
- **Unannotated spectators:** Spectators outside the pitch are generally not labeled in SoccerNet-GSR and appear as false positives (affecting COCO `person` especially).
- **Ball annotation sparsity:** Quantitative ball evaluation requires clips with verified ball ground truth; otherwise ball metrics report `N/A`.
- **Single-stage phase:** Tracking, team assignment, calibration, metrics, LLM assistant, and cloud deployment are not implemented yet.

## Attribution & Licensing

- **Models:** [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) and [martinjolif/yolo-football-player-detection](https://huggingface.co/martinjolif/yolo-football-player-detection) are licensed under **AGPL-3.0**.
- **Dataset:** [SoccerNet-GSR-2024](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024) (`gpl-3.0` on Hugging Face; also observe SoccerNet's terms at https://www.soccer-net.org/data). Do **not** commit or redistribute broadcast footage or rendered videos containing restricted footage.
- **Repository code:** Released under the MIT License (note that installing/bundling AGPL-3.0 model weights carries separate obligations).
