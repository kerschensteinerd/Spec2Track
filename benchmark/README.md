# Quantitative Benchmarking (`benchmark/`)

Reusable **three-tier evaluation toolkit** for comparing frozen **Spec2Track** outputs against existing **DeepLabCut** (single- or multi-animal), **SLEAP** (`.analysis.csv`), and **blinded dual-rater human ground truth**—without treating DLC/SLEAP as ground truth.

---

## Overview

| Tier | Purpose | Tool | Outputs |
|---|---|---|---|
| **Tier 1** | Full-recording Spec2Track vs. DLC/SLEAP concordance & valid-frame coverage | `eval_vs_dlc.py` / `eval_predation.py` / `eval_looming.py` / `eval_openfield.py` / `eval_hbox.py` / `eval_pupil.py` | `tier1_summary.json`, `tier1_summary.csv`, `tier1_frame_comparison.csv`, `tier1_comparison_plot.png` |
| **Tier 2** | Stratified raw unannotated frames for blinded dual-rater human scoring + inter-rater noise floor | `eval_vs_dlc.py --export-tier2` + `adjudicate_blinded.py --mode tier2` / `--score-tier2` | `tier2_human_frames/`, `tier2_blinded_manifest.csv`, `tier2_accuracy_summary.json` |
| **Tier 3** | Blinded, identically styled `Method A` vs. `Method B` adjudication on large disagreements & one-sided dropouts | `eval_vs_dlc.py --export-tier3` + `adjudicate_blinded.py` / `--summarize` | `tier3_ab_pairs/`, `tier3_adjudication_bar.png`, `tier3_unblinded_summary.json` (Wilson CIs + binomial test) |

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

### Tier 2 (Dual-Rater Human Ground Truth)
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

# Unblind Tier 2 accuracy in px & cm (pass --rater2 ... for dual-rater inter-rater noise floor)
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

# 3. Unblind Tier 2 pupil ellipse accuracy (pass --rater2 ... for dual-rater noise floor)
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

## 8. Cross-Assay Physical & Contextual Plausibility Audit (`eval_physical_plausibility.py`)

Quantifies physically/contextually impossible predictions across H-Box, Open Field, Looming, and Predation (out-of-arena localization, non-stutter 1-frame teleportation, H-Box `not_present` pre-intro phantoms, and DLC's dropout-vs.-violation trade-off across likelihood thresholds `L ∈ [0.0, 0.95]`):

```bash
python Spec2Track/benchmark/eval_physical_plausibility.py --workspace-dir .
```
