# Datasets and Models

This document records verified provenance, class mappings, versions, file sizes, licensing, and overlap caveats for all datasets and pretrained models used in Phase 1.

## 1. Pretrained Models

### Model A — General-Purpose YOLO11m (COCO)

| Field | Value |
|---|---|
| `model_id` | `yolo11m_coco` |
| Architecture | Ultralytics YOLO11m |
| Weight file | `yolo11m.pt` |
| Source URL | https://docs.ultralytics.com/models/yolo11 |
| Release asset | `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt` |
| Pretraining dataset | COCO 2017 (80 classes) |
| Relevant classes | `person` (COCO id `0`) -> `person`; `sports ball` (COCO id `32`) -> `ball` (80 classes verified) |
| Weight size / SHA-256 | `40,684,120` bytes (38.80 MiB) · `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` |
| Supports football roles | No (`N/A` in Protocol B) |
| License | **AGPL-3.0** (Ultralytics) |
| Config file | [configs/detectors/yolo11m_coco.yaml](../configs/detectors/yolo11m_coco.yaml) |

### Model B — Football-Specific YOLO11m

| Field | Value |
|---|---|
| `model_id` | `yolo11m_football` |
| Architecture | Ultralytics YOLO11m (fine-tuned) |
| Hugging Face repo | `martinjolif/yolo-football-player-detection` |
| Model URL | https://huggingface.co/martinjolif/yolo-football-player-detection |
| Verified commit SHA | `5e83fafa8d564243001ce8e063612a618a138fbe` (last modified `2026-01-10T18:32:54.000Z`) |
| Weight file | `yolo-football-player-detection.pt` (`40,583,084` bytes / 38.70 MiB) |
| Local SHA-256 | `69c652bfa9814ef882c439617f04b8fd5749b6b8455aaa3c36110bc2e802aadd` |
| Gated / Private | No (`gated: false`, `private: false`) |
| License | **AGPL-3.0** |
| Verified `model.names` | `{0: 'ball', 1: 'goalkeeper', 2: 'player', 3: 'referee'}` |
| Training dataset | `martinjolif/football-player-detection` (commit `e8b8cea002692efd74c945fcdad63e729adc5671`, CC BY 4.0) |
| Training dataset origin | Roboflow Universe `football-project-pifbc/football-players-detection-3zvbc-yyhdl` (v1, `names: ['ball', 'goalkeeper', 'player', 'referee']`) |
| Config file | [configs/detectors/yolo11m_football.yaml](../configs/detectors/yolo11m_football.yaml) |

> **Local SHA-256 note:** Checksum verification is computed automatically when weights are downloaded and recorded inside each benchmark run's `metadata.json`. Run `ask-the-match models info` after downloading to inspect local hashes and verified `model.names`.

### Pretraining vs. Benchmark Overlap Analysis

- **Model A (COCO):** Trained on general-domain COCO 2017 images (no broadcast SoccerNet matches expected, though sports photographs are present).
- **Model B (`martinjolif/yolo-football-player-detection`):** Trained on `martinjolif/football-player-detection`, whose Roboflow source uses filenames such as `08fd33_3_6_png...`, `40cd38_7_6_png...`, `42ba34_1_5_png...`, `4b770a_1_4_png...`, and `538438_3_6_png...` — consistent with public Bundesliga/broadcast clips circulated on Roboflow rather than SoccerNet-GSR-2024. **However**, because the full provenance of every image in that Roboflow upload is not audited, potential overlap with SoccerNet-GSR-2024 **cannot be completely ruled out** and is recorded as a benchmark limitation rather than claiming guaranteed zero overlap.

## 2. Dataset — SoccerNet Game State Reconstruction 2024 (SN-GSR-2024)

| Field | Value |
|---|---|
| Hugging Face repo | `SoccerNet/SN-GSR-2024` |
| Verified commit SHA | `3cc710eb6d53a23350a3d2863311c1c0a2e645d7` (last modified `2024-09-25T12:42:37.000Z`) |
| Reference URLs | https://huggingface.co/datasets/SoccerNet/SN-GSR-2024 · https://github.com/SoccerNet/sn-gamestate · https://www.soccer-net.org/data |
| Gated / Private | No (`gated: false`, `private: false`) on Hugging Face |
| HF Card License | `gpl-3.0` (see also SoccerNet's data usage terms on soccer-net.org) |

### Public Labels Availability (Verified)

| Split Archive | Exact Bytes | Approx. Size | Verified `Labels-GameState.json` Status |
|---|---|---|---|
| `train.zip` | `9,755,097,159` | ~9.09 GiB | Expected public (not fetched in smoke check) |
| `valid.zip` | `11,169,497,921` | ~10.40 GiB | **58/58 clips labeled** (43,500 frames, 3 games, **58/58 clips have ball annotations**; total ~1.30 GiB for all 58 JSONs alone) |
| `test.zip` | `8,845,186,210` | ~8.24 GiB | **49 `Labels-GameState.json` files** present (50 top-level entries) |
| `challenge.zip` | `5,310,696,725` | ~4.95 GiB | **0 `Labels-GameState.json` files** (37 top-level entries; unlabeled, cannot evaluate quantitatively) |

> **Verified note:** `valid.zip` annotations alone (`--labels-only`) total ~1.30 GiB across 58 clips because each JSON stores per-frame pitch/camera geometry. Use `--num-clips` if you only want a small local sample. Also note that `valid` spans only **3 distinct `game_id`s** across its 58 clips, limiting match-level separation inside `valid`; exploration and development subsets are therefore drawn from `train` by design in `configs/benchmarks/baseline.yaml`.

### Expected Directory Layout

```text
data/SoccerNetGS/
├── train/
│   └── <clip_id>/
│       ├── Labels-GameState.json
│       └── img1/
│           ├── 000001.jpg
│           └── ...
├── valid/
│   └── <clip_id>/
│       ├── Labels-GameState.json
│       └── img1/
├── test/          # optional
└── challenge/     # optional (often unlabeled)
```

### Verified Annotation Schema (`Labels-GameState.json`)

Directly verified against live `SoccerNet/SN-GSR-2024` `valid.zip` (all 58 clips parsed with zero errors) and cross-referenced with `TrackingLaboratory/tracklab`:

- Top-level keys: `['info', 'images', 'annotations', 'categories']`.
- `info` keys: `version`, `game_id`, `id`, `num_tracklets`, `action_position`, `action_class`, `visibility`, `game_time_start`, `game_time_stop`, `clip_start`, `clip_stop`, `name`, `im_dir` (`"img1"`), `frame_rate` (`25`), `seq_length`, `im_ext`.
- `images` keys: `is_labeled`, `image_id`, `file_name`, `height` (`1080`), `width` (`1920`), `has_labeled_person`, `has_labeled_pitch`, `has_labeled_camera`, `ignore_regions_y`, `ignore_regions_x`.
- `categories`: `1: player`, `2: goalkeeper`, `3: referee`, `4: ball`, `5: pitch` (26 pitch lines), `6: camera`, `7: other`. (Resolved dynamically from each file, never hard-coded.)
- `annotations` (for `supercategory == "object"`):
  - `id`, `image_id`, `track_id`, `supercategory`, `category_id`
  - `attributes`: `role` (`player`, `goalkeeper`, `referee`, `ball`, `other`), `jersey` (string or `null`), `team` (`left`, `right`, or `null`)
  - `bbox_image`: `x`, `y`, `x_center`, `y_center`, `w`, `h` (original pixel coords)
  - `bbox_pitch` and `bbox_pitch_raw`: projected pitch foot-point coordinates in meters (used in Phase 4)
- Verified `(category_id, role)` pairs across all 58 `valid` clips: `[(1, 'player'), (2, 'goalkeeper'), (3, 'referee'), (4, 'ball'), (7, 'other')]`.
- `ignore_regions_x` / `ignore_regions_y` are parsed and logged as metadata counts, **not** applied to filter predictions.

## 3. Downloading the Dataset

### Option A — Small Smoke Subset via CLI (Recommended to Start)

Uses HTTP range reads (`HfFileSystem`) to pull **only** `Labels-GameState.json` and/or strided frames without downloading a 9–11 GiB zip archive:

```bash
# Labels only for a small sample (all 58 valid JSONs total ~1.30 GiB)
ask-the-match dataset fetch-sample --split valid --labels-only --num-clips 2

# Small smoke sample (e.g., 2 clips, every 50th frame, max 10 frames/clip)
ask-the-match dataset fetch-sample --split valid --num-clips 2 --frame-stride 50 --max-frames 10
```

### Option B — Full Split via CLI

Reports exact size and asks for confirmation before downloading files larger than 1 GiB:

```bash
ask-the-match dataset download --split valid --method hf
# Or via the official SoccerNet package (requires: pip install -e ".[soccernet]")
ask-the-match dataset download --split valid --method soccernet
```

### Option C — Manual Download

1. **Hugging Face CLI:**
   ```bash
   huggingface-cli download SoccerNet/SN-GSR-2024 valid.zip \
     --repo-type dataset \
     --local-dir data/SoccerNetGS/gamestate-2024
   unzip data/SoccerNetGS/gamestate-2024/valid.zip -d data/SoccerNetGS/valid
   ```
2. **Official SoccerNet Python package:**
   ```python
   from SoccerNet.Downloader import SoccerNetDownloader

   downloader = SoccerNetDownloader(LocalDirectory="data/SoccerNetGS")
   downloader.downloadDataTask(task="gamestate-2024", split=["valid"])
   ```
3. **Existing local directory:** Point `dataset.root` in your benchmark YAML (or set `ATM_DATA_DIR` in `.env`) to your existing SoccerNetGS folder.

## 4. Licensing & Data Usage Considerations

- **No footage redistribution:** Do not commit or redistribute SoccerNet video frames, archives, or rendered annotated videos containing broadcast footage. Keep all data and outputs inside gitignored directories (`data/`, `models/`, `outputs/`).
- **Model licenses:** Both YOLO11m weights (Ultralytics) and `martinjolif/yolo-football-player-detection` carry **AGPL-3.0** licenses. Review AGPL-3.0 obligations before commercial or hosted deployment.
- **Attribution:** Cite the SoccerNet-GSR paper, Ultralytics YOLO11, `martinjolif/yolo-football-player-detection`, and the Roboflow training dataset authors in any published work.
