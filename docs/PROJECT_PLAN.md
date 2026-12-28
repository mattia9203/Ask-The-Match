# Ask the Match — Project Plan

> **Status:** Living planning document. Only **Phase 1 (Object Detection & Benchmark)** is in the current implementation scope. Phases 2–9 are documented here for architectural alignment and have **not** been implemented yet.

## 1. Vision & Scope

**Ask the Match** transforms broadcast football match footage into structured tracking and event data, computes tactical and statistical metrics, and exposes them through a grounded natural-language AI assistant with accompanying visualizations and video segments.

### Compute Constraints & Design Principles

- **Local-first development:** Designed for an NVIDIA RTX 4060 Ti (8 GB VRAM, 26 GB RAM) on Windows, while remaining runnable on macOS (Apple M1, 8 GB RAM, CPU/MPS) for development/testing and on Google Colab / GCP for larger workloads.
- **Data-engineering rigor:** Parquet as the canonical interchange format, deterministic manifests, immutable run directories, schema validation, and reproducible CLI workflows.
- **Evidence-driven modeling:** Evaluate strong pretrained baselines before investing time in custom training or fine-tuning.

## 2. Roadmap Overview

| Phase | Name | MVP / Future | Status |
|---|---|---|---|
| 1 | Object detection & benchmark | MVP | **In progress (current scope)** |
| 2 | Multi-object tracking | MVP | Planned |
| 3 | Team assignment | MVP | Planned |
| 4 | Pitch detection & coordinate projection | MVP | Planned |
| 5 | Data engineering platform | MVP (local DuckDB + dbt) / Future (GCS + BigQuery + orchestration) | Planned |
| 6 | Football metrics & event detection | MVP (physical + block metrics) / Future (complex event detection) | Planned |
| 7 | LLM assistant | MVP (tool calling / text-to-SQL) / Future (RAG + video grounding) | Planned |
| 8 | Application development | MVP (Streamlit) / Future (custom React/FastAPI app) | Planned |
| 9 | Cloud deployment & productionization | Future (Docker, Terraform, Cloud Run/Batch, full CI/CD) | Planned |

## 3. Architectural Decisions (Made)

These decisions are committed and implemented or reflected in Phase 1:

1. **Language & ecosystem:** Python (`>=3.10,<3.13`; 3.11 recommended, 3.12 tested), PyTorch, `src/` package layout with `pyproject.toml`.
2. **Pretrained-first detection:** Start with existing pretrained detectors (`yolo11m.pt` on COCO and `martinjolif/yolo-football-player-detection` on Hugging Face) — no model training or fine-tuning in Phase 1.
3. **Primary research dataset:** SoccerNet Game State Reconstruction 2024 (`SoccerNet/SN-GSR-2024`), using a manifest-driven subset workflow and match-level splits where metadata permits.
4. **Configuration & CLI:** YAML-driven detector and benchmark configs validated with Pydantic; Typer CLI entry point (`ask-the-match`).
5. **Interchange format:** Apache Parquet with explicit column schemas and dtypes (`predictions.parquet`, `ground_truth.parquet`).
6. **Coordinate convention:** All detection bounding boxes are stored in original image pixel coordinates (`x1, y1, x2, y2`), with raw model outputs conceptually separated from normalized predictions.
7. **Fair cross-taxonomy evaluation:** Dual protocol — Protocol A (shared `person`/`ball` with canonical merge NMS) and Protocol B (football-specific roles with explicit `N/A` for unsupported models).
8. **CI baseline:** GitHub Actions running Ruff lint/format and `pytest` on Ubuntu and Windows without requiring GPU, weights, or dataset downloads.

## 4. Candidate Technologies (To Evaluate)

These technologies are **not** locked in; each will be evaluated in its respective phase:

| Phase | Area | Candidates to Evaluate |
|---|---|---|
| 1 (future) | Alternative detectors | RF-DETR, other football-specific YOLO checkpoints, dedicated small-object/SAHI ball detectors |
| 2 | Multi-object tracking | ByteTrack, BoT-SORT (with/without camera motion compensation), OC-SORT |
| 3 | Team assignment | HSV/LAB jersey color clustering (K-Means/GMM) baseline vs DINOv2 / SigLIP visual embeddings + clustering/projection |
| 4 | Pitch detection & projection | Keypoint-based homography (HRNet/YOLO-Pose), SoccerNet calibration baselines, temporal smoothing/filtering |
| 5 | Data warehouse & storage | Local Parquet + DuckDB (MVP) vs Google Cloud Storage + BigQuery (cloud) |
| 5 | Transformations & quality | dbt (`dbt-duckdb` locally, `dbt-bigquery` in cloud) |
| 5 | Orchestration | Airflow vs Dagster (vs lightweight Prefect/Make for MVP) |
| 6 | Metric libraries | Custom NumPy/Pandas/DuckDB SQL + `mplsoccer` for pitch visualizations; `kloppy` compatibility |
| 7 | LLM integration | Function calling / structured tools, text-to-SQL over curated mart tables, optional RAG over tactical definitions/match notes |
| 8 | Frontend / app | Streamlit (MVP) vs custom FastAPI + React/Next.js web application |
| 9 | Infrastructure & MLOps | Docker, Terraform, GitHub Actions (extended build/deploy), Cloud Run / Vertex AI / GCE GPU workers |

---

## 5. Phase-by-Phase Development Plan

### Phase 1 — Object Detection (MVP — Current Scope)

- **Objectives:** Establish a reproducible detection baseline; compare general-purpose vs football-specific pretrained detectors fairly; quantify failure modes (small/distant players, overlaps, roles, ball); select a detector for Phase 2; decide whether fine-tuning is warranted.
- **Technical approach:** Modular detector interface with registry pattern, YAML configs, normalized Parquet outputs, dual evaluation protocols (shared vs role-specific), COCO-style AP computation, fixed-threshold P/R/F1, timing benchmarks with warmup & CUDA sync, qualitative overlays.
- **Candidate models/technologies:** Ultralytics YOLO11m (COCO), `martinjolif/yolo-football-player-detection` (YOLO11m fine-tuned). *Future:* RF-DETR, dedicated ball detectors, resolution/tiling (SAHI).
- **Required datasets:** SoccerNet-GSR-2024 (`SN-GSR-2024`).
- **Inputs / Outputs:**
  - *Inputs:* Video frames (`img1/*.jpg` or local `.mp4`), `Labels-GameState.json`, detector/benchmark YAML configs.
  - *Outputs:* `predictions.parquet`, `ground_truth.parquet`, `timing.json`, `metrics.csv` / JSON, `comparison.csv`, `report.md`, plots, qualitative images/videos, `metadata.json`, `manifest.json`.
- **Implementation tasks:** Dataset downloader & adapter; manifest builder; detector base/registry/Ultralytics/mock; geometry & schemas; matching/COCO AP/metrics; protocols; CLI; plots/report/visualization; unit & smoke tests; CI workflow.
- **Dependencies:** None (foundation phase).
- **Evaluation metrics:** AP50, AP50–95, mAP50, mAP50–95 (COCO 101-point, area breakdowns); P/R/F1/TP/FP/FN at documented operating threshold & IoU; per-clip & height-bin recall; role confusion matrix; load time, mean/median/p95 latency, FPS, peak GPU VRAM.
- **Deliverables:** Repository structure, docs, working CLI, tests & CI, reproducible benchmark run artifacts (once executed on target hardware with real data).
- **Acceptance criteria:** Fair comparison executed on identical manifest frames; metrics & plots generated without fabrication; tests & lint pass; reproducible from `README.md`.
- **Fine-tuning decision criteria (gate to Phase 1.5 vs Phase 2):** Consider fine-tuning or alternative detectors if (a) person recall at height `<32 px` is below ~0.70, (b) ball AP50 is too low to support event/possession logic and a dedicated ball detector is needed, or (c) goalkeeper/referee confusion materially degrades downstream team assignment.
- **Risks & limitations:** Pretraining data overlap cannot be fully ruled out; unannotated spectators count as FPs; SoccerNet-GSR annotations focus on athletes (ball availability must be verified per clip); 8 GB VRAM caps batch size at high resolutions (e.g., 1280).

### Phase 2 — Multi-Object Tracking

- **Objectives:** Associate frame-level detections into temporally consistent player, referee, and (optionally) ball trajectories across a clip or match half.
- **Technical approach:** Tracking-by-detection using the selected Phase 1 detector. Evaluate motion/appearance association algorithms and camera motion compensation (CMC) for broadcast panning. *MVP:* ByteTrack with tuned thresholds. *Future:* BoT-SORT with ReID embeddings, tracklet stitching across short occlusions, separate ball tracking (e.g., TrackNet/Kalman).
- **Candidate models/technologies:** ByteTrack, BoT-SORT (via Ultralytics/BoxMOT/custom), OC-SORT, OSNet/FastReID appearance features.
- **Required datasets:** SoccerNet-GSR-2024 (provides `track_id` ground truth).
- **Inputs / Outputs:**
  - *Inputs:* `predictions.parquet` (or live video + detector), video frames.
  - *Outputs:* `tracks.parquet` (`run_id`, `clip_id`, `frame_id`, `timestamp_ms`, `track_id`, `x1..y2`, `confidence`, `canonical_class_name`, `role_class_name`, `is_interpolated`).
- **Implementation tasks:** Tracker abstraction interface; ByteTrack adapter; BoT-SORT adapter; TrackEval integration; ID-switch and occlusion analysis; annotated track visualization.
- **Dependencies:** Phase 1 (selected detector & `predictions.parquet` schema).
- **Evaluation metrics:** HOTA, DetA, AssA, MOTA, IDF1, ID switches, fragmentations (via TrackEval on SoccerNet-GSR).
- **Deliverables:** Tracking module, tracker comparison report, `tracks.parquet` schema, annotated track videos.
- **Acceptance criteria:** Selected tracker achieves stable IDs on broadcast pan clips and runs comfortably on RTX 4060 Ti; reproducible comparison between at least two trackers on the same detector outputs.
- **Risks & limitations:** Heavy occlusion in penalty boxes causes ID switches; broadcast camera cuts break naive trackers (requires shot-boundary detection); ball tracking is dramatically harder than player tracking.

### Phase 3 — Team Assignment

- **Objectives:** Assign each player/goalkeeper track to team A, team B, goalkeeper, or referee (distinct from match officials) consistently across the clip/match.
- **Technical approach:** *MVP:* Crop upper-body/torso regions (excluding pitch green via HSV mask) and apply color clustering (K-Means / GMM in LAB/HSV) with track-level majority voting. *Future:* Self-supervised visual embeddings (DINOv2 or SigLIP) + UMAP/PCA + clustering or few-shot linear classifier; goalkeeper-to-team association using spatial/side cues.
- **Candidate models/technologies:** OpenCV LAB/HSV color clustering; DINOv2 (`vit_s14`/`vit_b14`), SigLIP embeddings; scikit-learn K-Means/HDBSCAN/AgglomerativeClustering.
- **Required datasets:** SoccerNet-GSR-2024 (`attributes.team` = `left`/`right`, `attributes.role`).
- **Inputs / Outputs:**
  - *Inputs:* Video frames, `tracks.parquet`.
  - *Outputs:* `team_assignments.parquet` (`clip_id`, `track_id`, `frame_id`, `team_label`, `role_refined`, `confidence`, `embedding_method`).
- **Implementation tasks:** Crop extractor with padding & grass masking; color clustering baseline; embedding extractor + clustering; track-level temporal smoothing; confusion analysis for kits/shadows/goalkeepers.
- **Dependencies:** Phase 2 (`tracks.parquet`).
- **Evaluation metrics:** Team classification accuracy (up to cluster permutation), macro F1, clustering purity, referee/goalkeeper confusion rate, stability within a tracklet.
- **Deliverables:** Team assignment module, baseline vs embedding benchmark report, visual validation strips.
- **Acceptance criteria:** High accuracy across varied lighting/shadows and kit colors; reproducible ablation of crop strategy and temporal voting.
- **Risks & limitations:** Similar/striped kits, harsh stadium shadows, goalkeeper kits distinct from outfield players, and small/blurred distant crops.

### Phase 4 — Pitch Detection & Coordinate Projection

- **Objectives:** Detect pitch lines/keypoints, estimate per-frame camera homography/calibration, and project player foot-point coordinates onto a canonical 2D pitch plane (105 m × 68 m).
- **Technical approach:** *MVP:* Pretrained pitch keypoint detector + RANSAC homography estimation projecting bounding-box bottom-center (`(x1+x2)/2, y2`) to meters, with temporal smoothing (Kalman/EMA) and reprojection-error gating. *Future:* Full 3D camera calibration (radial distortion, pan-tilt-zoom model), SoccerNet calibration models (PnLCalib/TVCalib-style), pitch-bounds filtering for spectators.
- **Candidate models/technologies:** YOLO-Pose / HRNet pitch keypoint models, OpenCV `findHomography` (RANSAC/USAC), SciPy/Savitzky-Golay smoothing.
- **Required datasets:** SoccerNet-GSR-2024 (`bbox_pitch`, `lines`/camera annotations), SoccerNet Camera Calibration dataset (optional).
- **Inputs / Outputs:**
  - *Inputs:* Video frames, `tracks.parquet`, `team_assignments.parquet`.
  - *Outputs:* `homographies.parquet` (`clip_id`, `frame_id`, `H_3x3`, `num_inliers`, `reproj_error_px`, `valid`), `tracking_pitch.parquet` (`clip_id`, `frame_id`, `timestamp_ms`, `track_id`, `team_label`, `role`, `x_m`, `y_m`, `in_pitch_bounds`, `coord_confidence`).
- **Implementation tasks:** Keypoint detector adapter; homography solver + validity checks; coordinate projection & smoothing; 2D minimap renderer; comparison against SoccerNet-GSR `bbox_pitch`.
- **Dependencies:** Phases 2–3.
- **Evaluation metrics:** Reprojection error, SoccerNet calibration JaC (Accuracy@5), Euclidean foot-point error (meters) vs `bbox_pitch`, end-to-end GS-HOTA (optional integration).
- **Deliverables:** Calibration/projection module, 2D minimap overlay videos, `tracking_pitch.parquet`, error analysis report.
- **Acceptance criteria:** Median projected player error within acceptable tactical tolerance (e.g., <1.5–2.0 m on well-framed broadcast shots); graceful rejection/interpolation when too few keypoints are visible.
- **Risks & limitations:** Close-ups and zoomed replays lack visible pitch markings; planar homography ignores lens distortion and player height; extrapolating beyond visible keypoints amplifies error rapidly.

### Phase 5 — Data Engineering Platform

- **Objectives:** Ingest raw CV pipeline outputs into a tested, modeled, analytics-ready data warehouse with clear grain, lineage, and data-quality guarantees.
- **Technical approach:** *MVP (local):* Partitioned Parquet lake (`raw`/`bronze`) + DuckDB + `dbt-duckdb` implementing medallion layers (`staging` -> `intermediate` -> `marts`). *Future (cloud):* Google Cloud Storage (object store) + BigQuery + `dbt-bigquery` + Airflow or Dagster orchestration.
- **Candidate models/technologies:** Parquet, DuckDB, Google Cloud Storage, BigQuery, dbt, Airflow vs Dagster, Great Expectations / dbt tests.
- **Required datasets:** Outputs from Phases 1–4 across multiple clips/matches.
- **Inputs / Outputs:**
  - *Inputs:* `tracks.parquet`, `team_assignments.parquet`, `tracking_pitch.parquet`, match/clip metadata.
  - *Outputs:* Clean marts: `dim_matches`, `dim_clips`, `dim_tracks`, `fct_player_tracking` (frame-level, 10 Hz or native fps with smoothed velocity/acceleration), `fct_team_shape`, `fct_events` (once Phase 6 exists); dbt docs & test artifacts.
- **Implementation tasks:** Define canonical schemas & contracts; build local Parquet loader into DuckDB; write dbt staging/intermediate/mart models; add uniqueness/not-null/range/referential-integrity tests; document lineage; *future:* port to GCS/BigQuery + orchestrator DAG.
- **Dependencies:** Phases 2–4.
- **Evaluation metrics:** dbt test pass rate, data freshness, row-count reconciliation, query latency on analytical marts, schema contract compliance.
- **Deliverables:** `dbt/` project, DuckDB bootstrap script, data dictionary, ER diagram, data-quality test suite.
- **Acceptance criteria:** Idempotent pipeline rebuild from raw Parquet; 100% passing dbt tests; documented marts ready for metrics and LLM querying.
- **Risks & limitations:** Schema drift between CV experiments; unrealistic speed spikes from tracking/homography jitter requiring explicit filtering & quarantine flags; DuckDB concurrency limits if moving to multi-user web traffic.

### Phase 6 — Football Metrics & Event Detection

- **Objectives:** Compute validated tactical and physical metrics directly from modeled tracking data and prototype simple rule-based event/phase detection.
- **Technical approach:** *MVP:* Vectorized SQL (dbt/DuckDB) and Python computations with outlier clamping & smoothing: distance covered, speed zones/sprints, team centroid, block width/length/compactness (convex hull & bounding box), line-to-line spacing (defensive/midfield/attacking lines via K-Means/clustering along pitch X), pitch control / zone dominance (Voronoi / grid occupancy). *Future:* Ball-dependent events (passes, shots, possessions, line-breaking passes) once ball tracking quality is validated.
- **Candidate models/technologies:** DuckDB SQL, Pandas/NumPy/SciPy, `mplsoccer`, optional `kloppy` export.
- **Required datasets:** Phase 5 marts (`fct_player_tracking`, `fct_team_shape`).
- **Inputs / Outputs:**
  - *Inputs:* Clean pitch-projected tracking marts.
  - *Outputs:* `mart_player_physical_summary`, `mart_team_compactness_timeseries`, `mart_zone_dominance`, `mart_tactical_sequences` (start/end timestamps & clip IDs for notable intervals).
- **Implementation tasks:** Velocity/acceleration smoothing & sanity caps; distance & sprint calculators; defensive/midfield line detectors; compactness & inter-line gap metrics; zone dominance grid; static tactical plot generators (heatmaps, pitch shapes, compactness timelines).
- **Dependencies:** Phase 5.
- **Evaluation metrics:** Sanity checks against known football physical ranges (max speed ~35–37 km/h, distance/minute); manual inspection against video segments for detected tactical sequences; precision/recall on a small hand-labeled sample for any event detectors.
- **Deliverables:** Metric SQL/Python library, unit tests on synthetic trajectories, validation notebook, tactical visualization gallery.
- **Acceptance criteria:** Every metric traces back to documented formulas, handles missing frames/occlusions explicitly, and exposes clip + timestamp links for video grounding.
- **Risks & limitations:** Partial-match/clip footage skews cumulative totals (must report both absolute and per-minute / observed-window stats); missing ball data blocks true possession/pass detection; team line clustering is noisy during transitions/set pieces.

### Phase 7 — LLM Assistant

- **Objectives:** Enable natural-language tactical and statistical questions grounded strictly in computed data, returning citations (tables/metrics), visualizations, and relevant video segment references.
- **Technical approach:** *MVP:* LLM with structured **function calling / tool use** over pre-built analytics functions (e.g., `get_top_distance_players`, `find_least_compact_windows`, `get_zone_dominance`, `find_interline_space_sequences`) + read-only SQL fallback over safe mart views (**text-to-SQL** with validation & row limits). *Future:* Hybrid RAG over match reports/tactical glossary, multi-turn follow-ups, automated chart/clip selection.
- **Candidate models/technologies:** Gemini / OpenAI / Claude / local Ollama models (provider-agnostic interface); Pydantic tool schemas; DuckDB read-only execution; SQL AST validator (`sqlglot`).
- **Required datasets:** Phase 5–6 analytical marts + a curated evaluation set of 20–30 realistic football questions with verified ground-truth answers.
- **Inputs / Outputs:**
  - *Inputs:* User natural-language question, optional match/clip filter.
  - *Outputs:* Grounded text answer, executed query/tool trace, data payload, visualization spec, list of `(clip_id, start_ms, end_ms)` video segments.
- **Implementation tasks:** Define typed tool catalog; build read-only query executor with guardrails; prompt & citation design; refusal/uncertainty handling for unsupported questions (e.g., missing ball/xG); evaluation harness measuring accuracy & faithfulness.
- **Dependencies:** Phases 5–6.
- **Evaluation metrics:** Tool/SQL execution success rate, factual answer accuracy on curated Q&A benchmark, groundedness/hallucination rate (every claim tied to tool output), latency, token cost per query.
- **Deliverables:** Assistant module, curated Q&A evaluation suite, prompt/tool documentation, logged evaluation results.
- **Acceptance criteria:** Answers key example questions accurately using real data; refuses or qualifies unanswerable questions; cites exact windows and data limits; zero fabricated numbers.
- **Risks & limitations:** Text-to-SQL hallucinating columns or wrong aggregations; LLM inventing football causality beyond observed tracking data; API cost/latency and privacy considerations.

### Phase 8 — Application Development

- **Objectives:** Provide an interactive UI combining natural-language chat, tactical pitch visualizations, metric tables, and synchronized video clip playback.
- **Technical approach:** *MVP:* **Streamlit** application connecting to DuckDB marts, the LLM assistant, `mplsoccer` plots, and local/signed video snippets. *Future:* Custom FastAPI backend + React/TypeScript frontend with interactive timeline scrubbing and live match-state canvas.
- **Candidate models/technologies:** Streamlit (MVP) vs FastAPI + React/Next.js + Plotly/ECharts; FFmpeg for clip slicing.
- **Required datasets:** Phase 5–7 outputs + locally stored video clips (non-redistributed).
- **Inputs / Outputs:**
  - *Inputs:* User queries, filter selections, selected video segments.
  - *Outputs:* Interactive web UI rendering tables, pitch plots, compactness charts, and short video excerpts.
- **Implementation tasks:** Match/clip selector; chat UI with tool-trace expandable panel; synchronized pitch & video viewer; caching & error states; local packaging.
- **Dependencies:** Phases 6–7.
- **Evaluation metrics:** End-to-end query-to-render p95 latency, UI error rate, qualitative usability review across core user journeys.
- **Deliverables:** Running MVP web app, screenshots/demo GIF (using permitted footage only), usage instructions.
- **Acceptance criteria:** A user can select a match, ask the four core example questions, inspect the supporting numbers/charts, and jump to the matching clip segment without editing code.
- **Risks & limitations:** Video licensing prevents hosting copyrighted broadcast footage publicly; Streamlit state/reruns can be sluggish on heavy plots without caching.

### Phase 9 — Cloud Deployment & Productionization (Future)

- **Objectives:** Package the full platform for reproducible cloud execution, automated batch processing, monitoring, and public portfolio demonstration (with compliant footage/synthetic demo data).
- **Technical approach:** Containerize CV workers (GPU Docker image) and app/API (CPU image); provision GCS, BigQuery, Artifact Registry, Cloud Run, and batch GPU compute via **Terraform**; orchestrate DAGs with Airflow/Dagster; automate lint/test/build/deploy via **GitHub Actions**; add basic observability (structured logs, run cost/latency dashboards).
- **Candidate models/technologies:** Docker, Terraform, GCP (Cloud Storage, BigQuery, Cloud Run, GCE/Batch GPU), GitHub Actions, MLflow/W&B or GCS artifact registry.
- **Required datasets:** Processed demo clips (license-compliant) + synthetic demo match.
- **Inputs / Outputs:**
  - *Inputs:* Video upload / GCS trigger, versioned configs & container tags.
  - *Outputs:* Deployed app URL, reproducible Terraform state, automated batch runs, monitoring dashboards.
- **Implementation tasks:** Dockerfiles (CPU & CUDA); Terraform modules; cloud dbt profile; CI/CD deploy pipelines; budget alerts & teardown scripts.
- **Dependencies:** Phases 5–8.
- **Evaluation metrics:** Deployment reproducibility (`terraform plan` clean), cloud cost per match processed, pipeline SLA/runtime, uptime and p95 latency.
- **Deliverables:** IaC templates, Dockerfiles, deployment runbook, architecture cost estimate.
- **Acceptance criteria:** Clean deploy & destroy in GCP within free-credit budget; documented security/IAM least-privilege setup; no hardcoded secrets.
- **Risks & limitations:** GPU cloud costs can burn credits quickly without strict auto-shutdown/budget alerts; broadcast footage licensing prohibits public redistribution in a hosted demo.
