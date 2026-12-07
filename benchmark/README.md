# Quantitative Benchmarking (`benchmark/`)

Reusable **three-tier evaluation toolkit** for comparing frozen **Spec2Track** outputs against existing **DeepLabCut** (single- or multi-animal), **SLEAP** (`.analysis.csv`), and **blinded multi-rater (3-rater) human ground truth**—without treating DLC/SLEAP as ground truth.

---

## Overview

| Tier | Purpose | Tool | Outputs |
|---|---|---|---|
| **Tier 1** | Full-recording Spec2Track vs. DLC/SLEAP concordance & valid-frame coverage | `eval_vs_dlc.py` / `eval_predation.py` / `eval_looming.py` / `eval_openfield.py` / `eval_hbox.py` / `eval_pupil.py` / `eval_rheotaxis.py` / `eval_zfish_okr.py` / `eval_pole_descent.py` | `tier1_summary.json`, `tier1_summary.csv`, `tier1_frame_comparison.csv`, `tier1_comparison_plot.png` |
| **Tier 2** | Stratified raw unannotated frames for blinded multi-rater human scoring, consensus truth, & inter-rater noise floors | `eval_vs_dlc.py --export-tier2` + `adjudicate_blinded.py --mode tier2` / `--score-tier2` + `eval_multirater_consensus.py` | `tier2_human_frames/`, `tier2_blinded_manifest.csv`, `tier2_accuracy_summary.json`, `tier2_multirater_table.csv` |
| **Tier 3** | Blinded, identically styled `Method A` vs. `Method B` adjudication, 3-rater majority consensus & Fleiss' κ / Gwet's AC1 | `eval_vs_dlc.py --export-tier3` + `adjudicate_blinded.py` / `--summarize` + `eval_multirater_consensus.py` | `tier3_ab_pairs/`, `tier3_adjudication_bar.png`, `tier3_unblinded_summary.json`, `tier3_multirater_table.csv` |

---

## 1. Inspect Schemas & Bodyparts

```bash
python benchmark/eval_vs_dlc.py path/to/video_tracked.csv path/to/pose.csv --inspect
```

Auto-detects:
- **Spec2Track assay presets:** `zfish_adult_okr`, `zfish_larval_okr_tail`, `pupil`, `open_field`, `h_box`, `looming`, `predation_mouse`, `predation_dunnart`, `zfish_rheotaxis`, `pole_descent`, and `custom`.
- **Pose CSV formats:** Single-animal DLC (3-row header), multi-animal DLC (4-row header), SLEAP `.analysis.csv` (`frame_idx`, `<bp>.x`, `<bp>.y`, `<bp>.score`), and flat generic `<bp>_x`/`<bp>_y` CSVs.

---

## 2. Run Tier 1 Comparison + Export Tier 2 & Tier 3 Blinded Packets

```bash
python benchmark/eval_vs_dlc.py \
    path/to/session_tracked.csv \
    path/to/sessionDLC_or_SLEAP.csv \
    --video path/to/session.avi \
    --out-dir results/session_eval \
    --min-likelihood 0.6 \
    --export-tier2 60 \
    --export-tier3 40
```

### Coordinate Options for Arena/Position Assays
When comparing world-calibrated Spec2Track coordinates (`cm` or `mm`) against raw pixel DLC/SLEAP outputs, supply either a camera calibration homography or pixel scale:
```bash
python benchmark/eval_vs_dlc.py openfield_tracked.csv openfieldDLC.csv \
    --spec-x x_cm --spec-y y_cm \
    --dlc-bodyparts bodypart1,bodypart2,bodypart3 \
    --homography calibration_H.json \
    --out-dir results/open_field
```
Alternatively, pass `--px-per-unit <float>` or a JSON config via `--mapping config.json`.

---

## 3. Blinded Human Annotation & Unblinding Statistics

### Tier 3 (Blinded A/B Disagreement Adjudication)
Raters see identically styled side-by-side panels (`Method A` vs. `Method B`, randomly swapped per frame with zero method hints):
```bash
# 1. Launch GUI for rater1 (keys: 1/A = A better, 2/B = B better, 3/X = Both wrong, 4/U = Unscorable)
python benchmark/adjudicate_blinded.py results/session_eval/tier3_blinded_manifest.csv --rater rater1

# 2. Unblind & compute exact two-sided binomial p-value + 95% Wilson CIs
python benchmark/adjudicate_blinded.py \
    --summarize results/session_eval/tier3_scores_rater1.csv \
    --key results/session_eval/tier3_key_DO_NOT_OPEN.csv \
    --out-dir results/session_eval
```

### Tier 2 (Multi-Rater Human Ground Truth)
```bash
# 1. Two raters annotate raw randomized frames independently
python benchmark/adjudicate_blinded.py results/session_eval/tier2_blinded_manifest.csv \
    --mode tier2 --landmarks L_eye_post L_eye_ant R_eye_post R_eye_ant --rater rater1

# 2. Unblind and compute Spec2Track-Human, DLC-Human, and Human1-Human2 noise floor
python benchmark/adjudicate_blinded.py \
    --score-tier2 results/session_eval/tier2_human_rater1.csv \
    --rater2 results/session_eval/tier2_human_rater2.csv \
    --key results/session_eval/tier2_key_DO_NOT_OPEN.csv \
    --tier1 results/session_eval/tier1_frame_comparison.csv \
    --eval-mode angle \
    --out-dir results/session_eval
```

---

## 4. Multi-Session Predation Suite (`eval_predation.py`, Dunnarts + Mice)

Evaluates all `predation_dunnart_*` and `predation_mouse_*` folders strictly up to `capture_frame.txt`, harmonizing DLC pixels through each video's 3D arena calibration (`Z = 1.5 cm` predator, `Z = 0.0 cm` cricket) and applying identical Johnson et al. (2021) / Krizan et al. (2024) epoch definitions (`contact < 4 cm`, `approach` speed `> 10 cm/s` & closing rate `> 7 cm/s`):

```bash
# 1. Run Tier 1 concordance + export 80 Tier 2 frames & 50 Tier 3 blinded A/B pairs
python benchmark/eval_predation.py --predation-dir ../predation

# 2. Blinded Tier 2 landmark clicking (predator torso, nose, cricket)
python benchmark/adjudicate_blinded.py \
    ../predation/benchmark_results/tier2_blinded/tier2_blinded_manifest.csv \
    --mode tier2 --landmarks predator_torso predator_nose cricket --rater rater1

# 3. Unblind multi-video Tier 2 accuracy in px & cm (no separate --tier1 needed)
python benchmark/adjudicate_blinded.py \
    --score-tier2 ../predation/benchmark_results/tier2_blinded/tier2_human_rater1.csv \
    --rater2 ../predation/benchmark_results/tier2_blinded/tier2_human_rater2.csv \
    --key ../predation/benchmark_results/tier2_blinded/tier2_key_DO_NOT_OPEN.csv \
    --eval-mode multi_point \
    --out-dir ../predation/benchmark_results/tier2_blinded

# 4. Blinded Tier 3 A/B adjudication & unblinding
python benchmark/adjudicate_blinded.py \
    ../predation/benchmark_results/tier3_blinded/tier3_blinded_manifest.csv --rater rater1
python benchmark/adjudicate_blinded.py \
    --summarize ../predation/benchmark_results/tier3_blinded/tier3_scores_rater1.csv \
    --key ../predation/benchmark_results/tier3_blinded/tier3_key_DO_NOT_OPEN.csv \
    --out-dir ../predation/benchmark_results/tier3_blinded
```

---

## 5. Multi-Session Looming Suite (`eval_looming.py`, Untrimmed Full & Trim DLC)

Evaluates frozen full-video Spec2Track `*_tracked.csv` outputs across all populated `looming_*` folders against raw uncorrected DLC outputs. By default (`--source auto`), it uses full-length untrimmed DLC CSVs (`<stem>DLC*.csv`) for exact 1:1 frame-by-frame evaluation across all frames, and automatically falls back to `Trim_*.mp4` sub-frame timestamp alignment (`--source trim`) if only trimmed DLC files are present. Uses each video's 3D arena calibration (`Z = 1.5 cm` from `track_looming.py`), maps DLC keypoints (`objectA` = torso, `bodypart4 -> 0.5*(bodypart2+bodypart3)` = heading), applies identical escape kinematics (`reaction_time_s` at `speed > 40 cm/s` in `[0, 6] s`, `peak_escape_speed_cm_s`, `shelter_entry_latency_s`), and preserves any existing `tier2_human_*.csv` annotations while refreshing `tier2_key_DO_NOT_OPEN.csv` in place:

```bash
# 1. Run Tier 1 concordance + refresh Tier 2 key (if already scored) + export Tier 3 A/B pairs
python Spec2Track/benchmark/eval_looming.py --looming-dir looming

# 2. Blinded Tier 2 landmark clicking (mouse torso and head)
python Spec2Track/benchmark/adjudicate_blinded.py \
    looming/benchmark_results/tier2_blinded/tier2_blinded_manifest.csv \
    --mode tier2 --landmarks mouse_torso mouse_head --rater rater1

# 3. Unblind multi-video Tier 2 accuracy in px & cm
python Spec2Track/benchmark/adjudicate_blinded.py \
    --score-tier2 looming/benchmark_results/tier2_blinded/tier2_human_rater1.csv \
    --rater2 looming/benchmark_results/tier2_blinded/tier2_human_rater2.csv \
    --key looming/benchmark_results/tier2_blinded/tier2_key_DO_NOT_OPEN.csv \
    --eval-mode multi_point \
    --out-dir looming/benchmark_results/tier2_blinded

# 4. Blinded Tier 3 A/B adjudication & unblinding
python Spec2Track/benchmark/adjudicate_blinded.py \
    looming/benchmark_results/tier3_blinded/tier3_blinded_manifest.csv --rater rater1
python Spec2Track/benchmark/adjudicate_blinded.py \
    --summarize looming/benchmark_results/tier3_blinded/tier3_scores_rater1.csv \
    --key looming/benchmark_results/tier3_blinded/tier3_key_DO_NOT_OPEN.csv \
    --out-dir looming/benchmark_results/tier3_blinded
```

---

## 6. Multi-Session Open-Field & H-Box Suites (`eval_openfield.py`, `eval_hbox.py`)

Both suites evaluate frozen Spec2Track `*_tracked.csv` trajectories against raw uncorrected DLC through each session's 3D camera calibration (`Z = 1.5 cm`), reporting frame-level concordance and harmonized assay endpoints (light-cone avoidance in Open Field; dark/light Refuge-Corridor-Feeding Zone occupancy & 3-zone agreement in H-Box):

```bash
# Open Field (open_field_1..11): stitches 6 cropped DLC chunks + dlc_crop_offset_xy per session
python Spec2Track/benchmark/eval_openfield.py --openfield-dir open_field

# H-Box (h_box_1..6): restricts to active post-intro frames; summarizes Nov18 (n=5) & Jun15 (h_box_6)
python Spec2Track/benchmark/eval_hbox.py --hbox-dir h_box

# Optional blinded Tier 2 / Tier 3 packet export (e.g., 6 frames & 4 A/B pairs per video):
python Spec2Track/benchmark/eval_openfield.py --openfield-dir open_field --tier2-per-video 6 --tier3-per-video 4
python Spec2Track/benchmark/eval_hbox.py --hbox-dir h_box --tier2-per-video 8 --tier3-per-video 6

# Blinded Tier 2 landmark clicking (Open Field example; replace open_field with h_box for H-Box)
python Spec2Track/benchmark/adjudicate_blinded.py \
    open_field/benchmark_results/tier2_blinded/tier2_blinded_manifest.csv \
    --mode tier2 --landmarks mouse_torso --rater rater1

# Unblind Tier 2 accuracy in px & cm (pass --rater2 ... for two-rater inter-rater noise floor; use eval_multirater_consensus.py for 3 raters)
python Spec2Track/benchmark/adjudicate_blinded.py \
    --score-tier2 open_field/benchmark_results/tier2_blinded/tier2_human_rater1.csv \
    --key open_field/benchmark_results/tier2_blinded/tier2_key_DO_NOT_OPEN.csv \
    --eval-mode multi_point \
    --out-dir open_field/benchmark_results/tier2_blinded
```

---

## 7. Multi-Session Head-Fixed Pupil Suite (`eval_pupil.py`, Left & Right Eye)

Evaluates frozen Spec2Track `*_tracked.csv` outputs across `pupil_1..6` against raw uncorrected DeepLabCut (`DLC_resnet50_Ji-Kang PLROct1shuffle1_100000`, 8 rim keypoints with duplicate top landmarks `bodypart1`/`bodypart8` deduplicated into 7 distinct angular landmarks). Summarizes cohorts separately across `all_sessions (n=6)`, `left_eye_LE (n=3)`, and `right_eye_RE (n=3)`, including relaxed 4-point Kasa circle (`dlc_circle_L0.6_k4`) and unfiltered (`dlc_raw_L0.0`) sensitivity checks plus a likelihood-threshold sweep:

```bash
# 1. Run Tier 1 concordance + export 60 Tier 2 human frames & 48 Tier 3 blinded A/B pairs
python Spec2Track/benchmark/eval_pupil.py --pupil-dir pupil --tier2-per-video 10 --tier3-per-video 8

# 2. Blinded Tier 2 pupil rim clicking (6 rim points with live preview ellipse; select occluded + Enter on blink frames)
python Spec2Track/benchmark/adjudicate_blinded.py \
    pupil/benchmark_results/tier2_blinded/tier2_blinded_manifest.csv \
    --mode tier2 --landmarks rim_1 rim_2 rim_3 rim_4 rim_5 rim_6 --rater rater1

# 3. Unblind Tier 2 pupil ellipse accuracy (pass --rater2 ... for two-rater noise floor; use eval_multirater_consensus.py for 3 raters)
python Spec2Track/benchmark/adjudicate_blinded.py \
    --score-tier2 pupil/benchmark_results/tier2_blinded/tier2_human_rater1.csv \
    --key pupil/benchmark_results/tier2_blinded/tier2_key_DO_NOT_OPEN.csv \
    --eval-mode pupil_ellipse \
    --out-dir pupil/benchmark_results/tier2_blinded

# 4. Blinded Tier 3 A/B adjudication & unblinding
python Spec2Track/benchmark/adjudicate_blinded.py \
    pupil/benchmark_results/tier3_blinded/tier3_blinded_manifest.csv --rater rater1
python Spec2Track/benchmark/adjudicate_blinded.py \
    --summarize pupil/benchmark_results/tier3_blinded/tier3_scores_rater1.csv \
    --key pupil/benchmark_results/tier3_blinded/tier3_key_DO_NOT_OPEN.csv \
    --out-dir pupil/benchmark_results/tier3_blinded
```

---

## 8. Multi-Session Larval Zebrafish Rheotaxis Suite (`eval_rheotaxis.py`)

Evaluates frozen Spec2Track `*_tracked.csv` outputs across `zfish_rheotaxis_1..7` (`69,986` frames @ `500 fps`, `0.0313253 mm/px`) against raw uncorrected collaborator DeepLabCut outputs (`DLC_resnet50_500fps_free-swimmingJun26shuffle1_200000`) without treating DLC as ground truth. Harmonizes `head` ↔ `eye_mid` (`0.5*(lefteye+righteye)`), individual eye positions, `heading_deg` ↔ `eye_perp` (orthogonal to `righteye -> lefteye`), and definition-invariant perpendicular tail-midline distance + cumulative tail tip angle. Reports calibrated `in_chamber_fov` (`y` between `mesh_y_top` and `min(H-30, mesh_y_bot+20)`) as the primary acquisition-valid biological endpoint comparison alongside `all_frames` sensitivity checks and a cross-method physical/anatomical plausibility sweep (`L in [0.0, 0.95]`):

```bash
python Spec2Track/benchmark/eval_rheotaxis.py --rheotaxis-dir zfish_rheotaxis
```

---

## 9. Multi-Session Adult & Larval Zebrafish OKR Suite (`eval_zfish_okr.py`)

Evaluates all 6 OKR recordings (`zfish_adult/Example1–3` vs. SLEAP `.analysis.csv`; `zfish_larva/Example1–3` vs. DLC), quantifying angular concordance (`left_eye_angle_deg`, `right_eye_angle_deg`, `conjugate_eye_angle_deg`), IOD-normalized eye center error, sync-flash gating, downstream OKR slow-phase velocities/saccades, and `Example1` failure rescues (`0%` baseline coverage):

```bash
python Spec2Track/benchmark/eval_zfish_okr.py --workspace-dir .
```

---

## 10. Multi-Session 3D Pole Descent Metric & Calibration Audit (`eval_pole_descent.py`)

Audits all 6 recordings (`pole_descent_1..6`) using independent 2-plane 3D checkerboard reprojection (`cb_rmse_px` across `~685` corners/video), 3D bounding compliance, step continuity, `|angle_to_shallow_deg|` descent progression, and shallow quadrant selection:

```bash
python Spec2Track/benchmark/eval_pole_descent.py --pole-dir pole_descent
```

---

## 11. All-10-Assay Single-Core CPU Throughput & SHA-256 Determinism (`eval_throughput_determinism.py`)

Audits static AST purity (0 AI/network imports, 0 RNG calls) and runs every frozen tracker twice sequentially offline on CPU (`--workers 1 --no-video --no-gui`) to verify identical byte-for-byte CSV `SHA-256` hashes, `0.0` numeric difference, and processed fps vs. real-time speedups:

```bash
python Spec2Track/benchmark/eval_throughput_determinism.py --workspace-dir .
```

---

## 12. Cross-Assay Physical & Contextual Plausibility Audit (`eval_physical_plausibility.py`)

Quantifies physically/contextually impossible predictions across H-Box, Open Field, Looming, and Predation (out-of-arena localization, non-stutter 1-frame teleportation, H-Box `not_present` pre-intro phantoms, and DLC's dropout-vs.-violation trade-off across likelihood thresholds `L ∈ [0.0, 0.95]`):

```bash
python Spec2Track/benchmark/eval_physical_plausibility.py --workspace-dir .
```

---

## 13. Zero-Shot Foundation-Model Benchmark (`SuperAnimal-TopViewMouse` & `SAM 2.1`)

Reusable five-script pipeline comparing frozen **Spec2Track** and **Custom DLC** against zero-shot **DeepLabCut `SuperAnimal-TopViewMouse`** (`hrnet_w32` + `fasterrcnn_resnet50_fpn_v2`, default `video_adapt=False` plus optional grayscale & `video_adapt=True` controls) and **official Meta `SAM 2.1`** (`facebook/sam2.1-hiera-base-plus`) across all **9 Looming sessions** (`20,436` frames) and **10 Predation sessions** (`5` mouse + `5` dunnart, `4,104` pre-capture frames), plus an extended top-view SuperAnimal generalization check on native-grayscale **Open Field** & **H-Box** Tier 2 cohorts and a **10-assay Capability & Pipeline Completeness Matrix**:

- **Scope, shared world geometry & fair SAM 2.1 framing:** Neither `SuperAnimal-TopViewMouse` nor `SAM 2.1` performs camera calibration, lens undistortion, arena/shelter geometry extraction, or stimulus synchronization natively; for head-to-head spatial scoring, both foundation models are projected through **Spec2Track's** 3D arena camera calibrators (`Z = 1.5 cm` predator/mouse, `Z = 0.0 cm` cricket), shelter regions, and Looming stimulus timestamps. `SAM 2.1` is explicitly evaluated as **unassisted single-click frame-0 propagation** (`1` positive point click/target seeded from Spec2Track's calibrated frame-0 position—no bounding boxes, no mid-video re-prompting, and no object-detector wrapper). Accordingly, its outputs reflect two architectural properties rather than segmentation failure alone: a **tail-inclusive mask centroid shift** relative to human/Spec2Track torso midpoints and **shelter-occlusion tracking loss** in `7/9` Looming sessions (`57.07%` full-session / `63.89%` Tier 2 dropout). On NVIDIA B300, `SAM 2.1` ran with `--offload-video-to-cpu`, temporary JPEG disk extraction, and eager `bfloat16` without `torch.compile`, so both end-to-end (`24.43 fps`) and inference-only (`26.17 fps`) rates are reported separately.
- **`run_superanimal_benchmark.py`**: Runs `deeplabcut.video_inference_superanimal` on CUDA/MPS/CPU across Looming and Predation videos, exports standardized 27-keypoint flat CSVs (`<session>_superanimal.csv`, preserving `-1.0` missing-detection sentinels transparently) and per-video timing JSONs (`<session>_timing.json`). Supports `--grayscale {none,luma,red}`, `--video-adapt`, `--detector-epochs`, and `--pose-epochs` to quantify illumination-channel vs. domain sensitivity.
- **`run_sam2_benchmark.py`**:
  - `--prepare-prompts`: Seeds 1-click frame-0 prompts from calibrated positions, verifies initial single-frame masks, writes `init_prompts.json`, and saves the 19-panel montage `sam2_init_prompts_and_masks.png`.
  - `--run`: Propagates `facebook/sam2.1-hiera-base-plus` across every video (including a Blackwell `cudnn_sdp` guard for CUDA `bfloat16`), extracting mask centroids, areas, connected-component counts, bounding boxes, and logits into `<session>_sam2.csv` + `<session>_timing.json`.
- **`eval_foundation_models.py`**: Evaluates all four methods through the shared 3D calibrators against **3-rater blinded human consensus** (`--raters rater1 rater2 rater3`, plus author-excluded `r2_r3_midpoint` and independent `R2–R3` inter-rater noise floors), scores **all 6 landmarks** including `mouse_head` and `predator_nose`, replaces circular `*_vs_spec` Panel C bars with non-circular human-consensus endpoints (Looming Shelter F1 on all `72` frames; Predation predator–cricket distance Pearson `r` on `70` pairs) alongside full-session coverage, sweeps DLC/SuperAnimal Pareto curves (`L ∈ {0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95}`), and exports `foundation_models_comparison_overview.png` and `foundation_models_visual_examples.png`.
- **`eval_superanimal_topview_extended.py`**: Runs (`--run-inference` in `behavior_tracking_dlc`) and evaluates (`--evaluate` in `behavior_tracking`) `SuperAnimal-TopViewMouse` across Tier 2 **Looming (`luma_gray`, `video_adapt=True`)**, **Open Field** (`66` frames + light-epoch breakdown), **H-Box** (`60` frames + zone F1), and **H-Box `not_present` empty-arena frames** (`60` frames), generating `superanimal_all4_topview_summary.{csv,json}` and `superanimal_topview_all4_assays.png`.
- **`build_capability_matrix.py`**: Synthesizes `capability_completeness_matrix.{csv,md,png,pdf}` comparing all 4 paradigms across all 10 neuroethological assays on target coverage, anatomical keypoints/angles, native 3D calibration/sync, zero-click batch automation, and CPU-only `SHA-256` determinism.
- **`benchmark_results/foundation_models/bench_local_m4_throughput.py`**: Measures local Apple M4 Max (MPS GPU & CPU) clip wall/inference throughput (`--stage prepare|superanimal|sam2|aggregate`) and decomposes same-machine Spec2Track vs. foundation-model **exact-clip (`182f`) and startup/calibration vs. steady-state marginal throughput** (`--stage parity`, writing `local_m4_throughput_parity.csv` and `local_m4_throughput.json`).

```bash
# 1. Run SuperAnimal-TopViewMouse inference (GPU recommended; add --grayscale luma --video-adapt for domain controls)
python Spec2Track/benchmark/run_superanimal_benchmark.py \
    --data-root . --out-dir benchmark_results/foundation_models/superanimal \
    --device cuda:0 --batch-size 32 --detector-batch-size 16 --skip-existing

# 2. Generate & visually verify SAM 2.1 frame-0 single-click prompts, then propagate
python Spec2Track/benchmark/run_sam2_benchmark.py \
    --prepare-prompts --data-root . --spec-root Spec2Track \
    --out-dir benchmark_results/foundation_models/sam2 --device cpu
python Spec2Track/benchmark/run_sam2_benchmark.py \
    --run --data-root . --prompts-json benchmark_results/foundation_models/sam2/init_prompts.json \
    --out-dir benchmark_results/foundation_models/sam2 --device cuda --dtype bfloat16 --skip-existing

# 3. Run unified 3-rater 4-way evaluation, extended top-view SuperAnimal audit, capability matrix & M4 parity
python Spec2Track/benchmark/eval_foundation_models.py \
    --workspace-dir . --foundation-dir benchmark_results/foundation_models
python Spec2Track/benchmark/eval_superanimal_topview_extended.py --evaluate --workspace-dir .
python Spec2Track/benchmark/build_capability_matrix.py --workspace-dir .
python benchmark_results/foundation_models/bench_local_m4_throughput.py --stage parity --workspace-dir .
```

---

## 14. Multi-Rater (3-Rater) Consensus & Inter-Rater Reliability (`eval_multirater_consensus.py`)

Aggregates blinded Tier 2 landmark CSVs (`5` assays, `338` frames) and Tier 3 blinded A/B scores (`3` assays, `143` pairs) across three independent human raters (`rater1,rater2,rater3`) without modifying individual rater CSVs. Computes 3-rater median/majority consensus ground truth, all three pairwise human noise floors (highlighting independent non-author `R2–R3` reliability), author-excluded `R2+R3` sensitivity analyses, Tier 3 95% Wilson CIs & exact binomial tests, Fleiss' κ, and Gwet's AC1, exporting `multirater_summary.json`, `tier2_multirater_table.csv`, `tier3_multirater_table.csv`, `tier3_multirater_votes.csv`, and `multirater_overview.{png,pdf}`:

```bash
python Spec2Track/benchmark/eval_multirater_consensus.py --workspace-dir .
```

---

## 15. Post-Hoc Filtered DeepLabCut Baseline Control (`eval_dlc_postproc.py`)

Evaluates standard post-processing applied to existing DeepLabCut outputs (`L >= 0.6` and unfiltered `L >= 0.0`): Spec2Track's calibrated arena bounds (`> 1.5 cm` rejected as `NaN`), a 5-frame centered rolling median filter (analogous to `deeplabcut.filterpredictions`), strictly interior `<= 5`-frame linear gap interpolation, and post-interpolation arena re-verification, plus matching 5-frame median and `<= 5`-frame interpolation on Pupil ellipse trajectories (`x, y, diameter`). Reports full-session spatial plausibility (`2,616,022` target-frames + `3,129` pre-intro H-Box frames), Mouse Pupil LE/RE coverage (`497,004` frames), and blinded Tier 2 three-rater consensus localization (`338` frames), exporting `dlc_postproc_summary.json`, `dlc_postproc_plausibility_summary.csv`, `dlc_postproc_tier2_summary.csv`, and `dlc_postproc_pupil_summary.csv` (manuscript S2 Table):

```bash
python Spec2Track/benchmark/eval_dlc_postproc.py --workspace-dir .
```

---

## 16. AST 7-Stage Convergence & Prompt Attribution (`analyze_script_convergence.py`)

CPU-only static Python AST and metric-linkage audit spanning all canonical trackers and cross-MLLM sandboxes (39 scripts across 5 MLLMs), confirming zero AI/network/RNG imports while quantifying operation prevalence across Pipeline Stages S1–S7, prompt-structure causal attribution (`spec.md` vs. minimal prompts), and cross-MLLM functional convergence (pairwise Jaccard `0.86–0.95`, Gwet's `AC1 = 0.90`). Outputs CSVs and `script_convergence_summary.json` into `benchmark_results/script_convergence/`:

```bash
python Spec2Track/benchmark/analyze_script_convergence.py
```
