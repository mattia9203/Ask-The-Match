# Object Detection Benchmark Methodology

This document defines the fair comparison protocol between general-purpose and football-specific pretrained detectors in Phase 1 of **Ask the Match**.

## 1. Why Dual Protocols?

The two initial models use different label taxonomies:

| General-Purpose YOLO11m (COCO) | Football-Specific YOLO11m |
|---|---|
| `person` (id 0) | `player` |
| `person` (id 0) | `goalkeeper` |
| `person` (id 0) | `referee` |
| `sports ball` (id 32) | `ball` |

Directly comparing their native multiclass mAP scores would be invalid because a football detector splits `person` into three harder fine-grained classes while COCO groups them into one. To make the comparison fair and informative, every benchmark evaluates **two protocols**:

### Protocol A — Shared Class Evaluation

- Canonical classes: `person`, `ball`.
- Football-specific roles (`player`, `goalkeeper`, `referee`) are mapped to `person`.
- COCO `person` is mapped to `person`; both models' ball classes (`sports ball`, `ball`) are mapped to `ball`.
- **Ground-truth inclusion & ignore policy:**
  - `player`, `goalkeeper`, and `referee` annotations with valid `bbox_image` are included as evaluated `person` ground truth (`ignore=False`).
  - `other` roles (e.g., coaches, staff, medical personnel) and unrecognized person roles are marked `ignore=True` so matching a labeled-but-out-of-scope person does not unfairly penalize precision, and missing them does not penalize recall.
  - Spectators/crowd outside the pitch are generally **not** annotated in SoccerNet-GSR; detections on spectators therefore appear as false positives for both models (especially affecting COCO `person`, documented as a known limitation).
  - Unlabeled frames (`is_labeled=False`, or `has_labeled_person=False` when present) are excluded from evaluation.
- **Duplicate handling (class-agnostic merge NMS):**
  - Because Ultralytics runs **per-class** NMS by default (`agnostic=False`), a football-specific detector can output overlapping boxes for different original roles (e.g., `player` and `referee`) on the same person.
  - During Protocol A evaluation, **identical class-agnostic NMS within each canonical class** (`merge_nms_iou`, default `0.7`) is applied to **both** models' predictions before matching and AP calculation.
  - Raw normalized predictions remain preserved in `predictions.parquet`; the derived merged table is saved separately as `predictions_merged_shared.parquet`.
- **Ball evaluation policy:**
  - Configurable via `evaluation.ball_policy`:
    - `clip_has_ball_annotations` (default): evaluate `ball` only on frames from clips containing at least one ball annotation; frames in those clips without a ball box count as "no visible ball".
    - `frames_with_ball_annotations`: evaluate `ball` only on frames that have at least one ball annotation.
  - Ball predictions on excluded frames are dropped before evaluation.
  - If zero frames are eligible (common in SoccerNet-GSR where ball annotations are often absent), ball metrics are reported as `N/A` (never `0.0`) and excluded from mAP.

### Protocol B — Football-Specific Role Evaluation

- Evaluated classes: `player`, `goalkeeper`, `referee`, `ball`.
- Uses the model's `role_class_name` directly (no merging).
- For role-capable models (`supports_roles: true`), computes AP50, AP50–95, P/R/F1, and a **role confusion matrix** (class-agnostic matching of person-role predictions to non-ignored person GT at `operating_conf` and `match_iou`, showing predicted role vs GT role plus missed count).
- For models with `supports_roles: false` (e.g., COCO YOLO11m), **all Protocol B metrics are reported as `N/A`** (`null` in JSON, `N/A` in tables/reports) rather than misleading zeros.

## 2. Fair Experimental Settings

In the primary comparison (`configs/benchmarks/baseline.yaml`), both detectors receive:

- Exactly the same manifest frames (loaded identically in the same order).
- The same ground-truth annotations.
- The same input resolution (`imgsz: 640` for primary comparison; multi-resolution sweeps live separately in `configs/benchmarks/resolution_sweep.yaml`).
- The same low prediction collection threshold (`conf_collect: 0.001`) so precision-recall curves are not prematurely truncated.
- The same NMS IoU threshold (`nms_iou: 0.7`), `max_det: 300`, device, precision (`half`), and `batch_size`.
- Fixed-threshold operating point (`operating_conf: 0.25`, `match_iou: 0.5`) documented explicitly in every table.

Additional resolution/confidence experiments are kept in separate config files and separate run directories.

## 3. Metric Definitions

### Matching & Fixed-Threshold Metrics

- Predictions are filtered to `confidence >= operating_conf` and sorted descending by confidence.
- **Greedy one-to-one matching** (COCO semantics) matches each prediction against the highest-IoU unmatched non-ignored GT above `match_iou`. If no non-ignored GT matches, it checks ignored GT boxes and marks the prediction `ignored` (neither TP nor FP).
- Unmatched predictions are **FP**; unmatched non-ignored GT boxes are **FN**.
- `Precision = TP / (TP + FP)` (`N/A` when `TP + FP == 0`).
- `Recall = TP / (TP + FN)` (`N/A` when `TP + FN == 0`).
- `F1 = 2 * P * R / (P + R)` (`N/A` when either is `N/A` or sum is `0`).
- Reported globally, per class, per clip, and by GT box height bins (`<32 px`, `32–64 px`, `64–128 px`, `>=128 px`) to diagnose distant/small-player misses.

### Average Precision (AP50, AP50–95, mAP)

- Computed **across all evaluated images pooled together** (never by averaging per-frame AP/mAP).
- Uses 10 IoU thresholds `0.50, 0.55, ..., 0.95` and COCO **101-point recall interpolation** over the monotone decreasing precision envelope.
- `max_det` per image is enforced (default 300).
- Area-range breakdowns follow COCO semantics: `all`, `small` (`area < 32²`), `medium` (`32² <= area < 96²`), `large` (`area >= 96²`). GT outside the area range is ignored, and unmatched predictions outside the range are ignored.
- Classes with zero non-ignored GT instances return `AP = None` (`N/A`) and are excluded from `mAP`.
- Cross-checked against `pycocotools` in automated tests when `pycocotools` is installed.

## 4. Computational Metrics

Timing is measured per detector variant:

- **Model loading time** is recorded separately from inference.
- `warmup_iters` batches are executed before timing begins and excluded from statistics.
- On CUDA devices, `torch.cuda.synchronize()` brackets every timed inference call; peak VRAM is captured via `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()`. On CPU/MPS, GPU memory is reported as `N/A`.
- Recorded metrics:
  - Per-image inference latency: mean, median, p95 (ms).
  - Inference FPS (excluding image I/O).
  - End-to-end wall time and FPS (including frame reading & normalization).
  - Ultralytics preprocess/inference/postprocess breakdown means (when provided by the backend).

## 5. Data Subsets & Manifest

Manifests (`outputs/manifests/*.json`) separate:

- **Exploration:** small subset for inspecting behavior and failure modes.
- **Development:** tuning operating thresholds / post-processing (excludes exploration `game_id`s).
- **Evaluation:** held-out subset for final model comparisons (excludes exploration and development `game_id`s when metadata is available).

Every manifest records clip IDs, frame IDs, SHA-256 hashes of `Labels-GameState.json`, game-level overlap status (or `unknown` if `game_id` is absent), and a deterministic `manifest_hash`.

## 6. How to Reproduce

```bash
# 1. Inspect available dataset & download model weights
ask-the-match dataset inspect --split valid
ask-the-match models download

# 2. Prepare reproducible manifest
ask-the-match benchmark prepare --config configs/benchmarks/baseline.yaml

# 3. Run full fair comparison (inference + evaluation + plots + report)
ask-the-match benchmark run --config configs/benchmarks/baseline.yaml

# 4. Regenerate report or visualizations for a past run
ask-the-match benchmark report --run-id latest
ask-the-match benchmark visualize --run-id latest
```

## 7. Results

> **No benchmark results are recorded in this repository yet.** Real numbers are generated exclusively by executing the benchmark CLI and stored under `outputs/runs/<run_id>/report.md` (gitignored). Do not treat any placeholder or documentation example as an experimental result.
