# Architecture — Ask the Match

## 1. End-to-End Target Architecture (Full Project)

Only the **Object Detection & Benchmark** stage (highlighted conceptually below) is implemented in Phase 1. All subsequent stages are planned in [PROJECT_PLAN.md](PROJECT_PLAN.md).

```mermaid
flowchart TD
    A["Football Match Video / Frames"] --> B["Phase 1: Object Detection<br/>(Implemented)"]
    B --> C["Phase 2: Multi-Object Tracking"]
    C --> D["Phase 3: Team Assignment"]
    D --> E["Phase 4: Pitch Landmark Detection<br/>& Camera Calibration"]
    E --> F["Structured Tracking Data<br/>(Parquet)"]
    F --> G["Phase 5: Data Platform<br/>(DuckDB/BigQuery + dbt)"]
    G --> H["Phase 6: Football Metrics<br/>& Event Detection"]
    H --> I["Phase 7: LLM-Powered Assistant<br/>(Tools / Text-to-SQL / RAG)"]
    I --> J["Phase 8: Interactive Application<br/>(Streamlit / Web App)"]
    J -.-> K["Phase 9: Cloud & MLOps<br/>(Docker / Terraform / GCP / CI-CD)"]
```

## 2. Phase 1: Object Detection Benchmark Data Flow

```mermaid
flowchart LR
    subgraph Inputs
        DS["SoccerNet-GSR-2024<br/>(Images + Labels-GameState.json)"]
        CFG["YAML Configs<br/>(Detectors + Benchmark)"]
    end

    subgraph Core["ask_the_match"]
        ADP["datasets.soccernet_gsr<br/>Adapter & Validator"]
        MAN["datasets.manifest<br/>Deterministic Manifest"]
        DET["detection.registry<br/>& Detector Backends"]
        NORM["detection.class_mapping<br/>Normalization"]
        RUN["detection.runner<br/>& Timing"]
        EVAL["evaluation.protocols<br/>Matching / COCO AP / Metrics"]
        VIZ["visualization<br/>Plots / Overlays / Report"]
    end

    subgraph Outputs["outputs/runs/&lt;run_id&gt;/"]
        P["predictions.parquet<br/>+ timing.json"]
        GT["ground_truth.parquet"]
        M["metrics.csv / JSON<br/>+ comparison.csv"]
        R["report.md + plots/<br/>+ qualitative/"]
    end

    DS --> ADP --> MAN
    CFG --> MAN
    CFG --> DET
    MAN -->|"Identical frames"| RUN
    DET --> RUN --> NORM --> P
    ADP --> GT
    P --> EVAL
    GT --> EVAL
    EVAL --> M --> VIZ --> R
```

## 3. Module Responsibilities

```text
src/ask_the_match/
├── cli.py                # Typer CLI entry point (dataset, models, benchmark, detect)
├── config.py             # Pydantic schemas & YAML loading
├── paths.py              # Cross-platform repo paths (overridable via env vars)
├── logging_utils.py      # Rich/standard logging configuration
├── env_info.py           # Hardware, OS, Python, library & git provenance capture
├── geometry.py           # Vectorized xywh/xyxy conversions, clipping, validation, IoU
├── schemas.py            # Canonical DataFrame schemas, dtype enforcement & Parquet I/O
├── datasets/
│   ├── soccernet_gsr.py  # SoccerNet-GSR adapter, validation & ParseReport
│   ├── download.py       # Remote info, gated/size checks, safe zip extraction, partial fetch
│   ├── manifest.py       # Reproducible subset manifests with game-level overlap checks
│   └── frame_sources.py  # Image sequence & local video frame readers
├── detection/
│   ├── base.py           # FrameRef, RawDetections, InferenceSettings, Detector ABC
│   ├── registry.py       # Backend registry (@register) for extensible detector loading
│   ├── weights.py        # Weight resolution, HF Hub / asset download & SHA-256 provenance
│   ├── class_mapping.py  # Raw -> canonical/role mapping & validation against model.names
│   ├── ultralytics_detector.py  # Lazy-imported Ultralytics YOLO backend
│   ├── mock.py           # Deterministic mock detector for tests & smoke runs
│   ├── timing.py         # Device selection, CUDA sync & timing stats aggregator
│   └── runner.py         # Batched inference loop producing Parquet + timing.json
├── evaluation/
│   ├── protocols.py      # Protocol A (shared + merge NMS), Protocol B (roles), ball policy
│   ├── matching.py       # Greedy one-to-one IoU matching with ignore semantics
│   ├── coco_eval.py      # Multi-image COCO-style AP50 / AP50-95 evaluator (no frame avg)
│   ├── metrics.py        # Fixed-threshold P/R/F1, per-clip, height bins, role confusion
│   └── evaluate.py       # Variant evaluation orchestration & match table export
├── benchmark/
│   ├── run_dir.py        # Immutable timestamped run directory creation & latest pointer
│   └── pipeline.py       # Prepare manifest & run multi-model/multi-res benchmark
└── visualization/
    ├── draw.py           # OpenCV box overlays (GT, TP, FP, FN, side-by-side)
    ├── qualitative.py    # Failure-focused frame selection & annotated video writer
    ├── plots.py          # Matplotlib figures (mAP, P/R/F1, PR curves, speed, res sweep)
    └── report.py         # Markdown comparison report & CSV/MD summary tables
```

## 4. Extensibility: Adding a New Detector

The evaluation, visualization, and reporting layers depend **only** on the normalized Parquet schema, never on a specific detector library.

1. **Another Ultralytics checkpoint** (e.g., YOLO11l, YOLO12, custom fine-tuned football YOLO):
   - Add a new YAML under `configs/detectors/<name>.yaml` specifying `backend: ultralytics`, `weights`, `class_mapping`, and `supports_roles`.
   - Reference it in a benchmark YAML or pass `--detector`. **No Python code changes required.**
2. **A non-Ultralytics backend** (e.g., RF-DETR, dedicated ball detector, ONNXRuntime/TensorRT):
   - Subclass `ask_the_match.detection.base.Detector` (`load`, `predict_batch`, `class_names`, `metadata`).
   - Register it with `@register("<backend_name>")` in `ask_the_match/detection/registry.py`.
   - Reference `backend: <backend_name>` in a detector YAML. The evaluation pipeline works unchanged.

## 5. Canonical Data Schemas

### Normalized Predictions (`predictions.parquet`)

Raw detector outputs (`RawDetections`: `xyxy`, `scores`, `class_ids`, `names`, `speed`) are kept separate from normalized rows. All coordinates are in the **original image pixel space**.

| Column | Type | Description |
|---|---|---|
| `run_id` | `string` | Unique benchmark/detection run identifier |
| `model_id` | `string` | Detector identifier from config (e.g. `yolo11m_coco`) |
| `variant_id` | `string` | Model + resolution variant (e.g. `yolo11m_coco@640`) |
| `clip_id` | `string` | Clip/video identifier |
| `frame_id` | `int64` | 1-based frame index within clip |
| `image_id` | `string` | Dataset image identifier |
| `timestamp_ms` | `float64` (nullable) | Frame timestamp in milliseconds, if fps/metadata known |
| `raw_class_id` | `int64` | Original model class integer ID |
| `raw_class_name` | `string` | Original model class label |
| `canonical_class_name` | `string` | Shared class (`person` or `ball`) |
| `role_class_name` | `string` (nullable) | Role class (`player`, `goalkeeper`, `referee`, `ball`, or null) |
| `confidence` | `float64` | Detection confidence score `[0, 1]` |
| `x1`, `y1`, `x2`, `y2` | `float64` | Bounding box corners in original image pixels |
| `imgsz` | `int64` | Inference input resolution |

### Ground Truth (`ground_truth.parquet`)

| Column | Type | Description |
|---|---|---|
| `clip_id` | `string` | Clip directory name |
| `frame_id` | `int64` | 1-based frame index parsed from filename |
| `image_id` | `string` | Dataset `image_id` string |
| `annotation_id` | `string` | Annotation identifier |
| `track_id` | `int64` (nullable) | Ground-truth track ID |
| `role` | `string` | Raw role from annotation attributes/categories |
| `canonical_class_name` | `string` | Shared class (`person` or `ball`) |
| `role_class_name` | `string` (nullable) | Role class (`player`, `goalkeeper`, `referee`, `ball`, or null) |
| `ignore` | `bool` | `True` for non-evaluated roles (e.g., `other`) |
| `team` | `string` (nullable) | `left`, `right`, or null |
| `jersey` | `string` (nullable) | Jersey number string, if visible |
| `x1`, `y1`, `x2`, `y2` | `float64` | Clipped bounding box in original image pixels |
| `image_width`, `image_height` | `int64` | Original image dimensions |
| `split` | `string` | Dataset split (`train`, `valid`, `test`) |
| `game_id` | `string` (nullable) | Match identifier from clip metadata |

## 6. Benchmark Run Directory Layout

Each run creates an immutable directory under `outputs/runs/<run_id>/`:

```text
outputs/runs/<UTC_TIMESTAMP>_<name>_<hex>/
├── config.yaml                          # Resolved benchmark & detector configs
├── metadata.json                        # Hardware, OS, versions, git commit, model SHA-256
├── manifest.json                        # Exact evaluated clips, frames, hashes & overlap check
├── ground_truth.parquet                 # Normalized GT for evaluated frames
├── predictions/
│   └── <variant_id>/
│       ├── predictions.parquet          # Normalized raw-class predictions (low conf cutoff)
│       ├── predictions_merged_shared.parquet  # Derived post-merge-NMS table for Protocol A
│       └── timing.json                  # Load time, latency stats, FPS, peak GPU VRAM
├── metrics/
│   └── <variant_id>/
│       ├── shared.json                  # Protocol A structured metrics + PR curves
│       ├── roles.json                   # Protocol B structured metrics + role confusion (or N/A)
│       └── matches_<protocol>.parquet   # Per-prediction TP/FP/ignored + FN records
├── metrics.csv                          # Tidy long-format metrics across all variants/scopes
├── comparison.csv                       # Flat comparison table
├── comparison.md                        # Markdown comparison summary table
├── plots/                               # Generated PNG charts
├── qualitative/                         # Overlay & side-by-side failure analysis images (+ optional mp4)
└── report.md                            # Self-contained experiment report
```
