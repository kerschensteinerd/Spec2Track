# Spec2Track Assay Prompt Template

Copy the template below into `assays/<species>/<your_assay>/spec.md`, fill in the `[bracketed]` domain fields, and pair it with [`spec2track_development_protocol.md`](spec2track_development_protocol.md). The fixed development protocol already enforces inspect-first frame checks, CPU-only runtime, `_cal_overlay.png`/`_spotcheck.png`/`_trace_qc.png` self-QC, `--from-csv`/CLI flags, and the lazy-imported `tkinter` GUI—so `spec.md` stays short and strictly assay-specific.

---

## Specification Template (Copy & Fill)

````markdown
# Spec2Track Assay Specification: [Assay Name]

## 1. Biological Readout & Accuracy Priorities
- **Assay / behavior:** [Species, preparation, and task, e.g., overhead open-field spotlight avoidance | agarose-embedded adult zebrafish OKR]
- **Primary downstream measurement(s):** [Exact metrics, formulas, or manuscript definitions, e.g., compartment occupancy % during Light ON vs. OFF; `conjugate_eye_angle_deg = 0.5*(L+R)`; `nose_cricket_dist_cm`]
- **Where accuracy matters most:** [Boundaries, transitions, or subtle features where small pixel errors break biological conclusions]

## 2. Recordings, Raw-Input Rules & Held-Out Split
- **Development folder / files:** [Path(s) to 1–4 development recordings]
- **Raw-input exclusion rule:** [e.g., Use raw `.avi` only; ignore companion `.mp4`, `*DLC*`, `*_tracked.*`, `*_rendered.*`, `cropped/`]
- **Per-video condition manifest:**
  - `[video_1]`: [Resolution, fps, lighting/epochs, key edge cases covered]
  - `[video_2]`: [e.g., strong wall glare / 2× magnification / shifted camera / dark control]
- **Held-out / sealed test video(s) (Optional):** [Path(s) that must NOT be inspected, tuned on, or run during development]
- **Companion logs / preprocessing (Optional):** [e.g., Concatenate chunk `.avi`s first; read `FrameTimestamps.csv` / `LightEventLog.csv`; stimulus specs in `manuscript.pdf`]
- **Cross-session variation (must auto-adapt):** [e.g., Camera shift/crop/magnification (`IOD` 2×+), shelter/spotlight location, brightness drift, animal size/coat]

## 3. Target Anatomy, Landmarks & Kinematics
- **Target(s) & landmarks:** [e.g., Mouse torso center (excluding head/tail) + nose; pupil ellipse; bilateral eye chord centers + anterior/posterior poles; 9 equal-arclength midline points `tail_0..tail_8`]
- **Critical anatomical & optical cues + size:** [e.g., Dark mouse ~8×3 cm; dark medial RPE half-ellipse (`b_rpe ≈ 0.62a`) + transparent lateral cornea/lens dome (`b_cor ≈ 0.36a`); pale ears + tapered fat tail; `IOD ≈ 10–14 px`]
- **Motion & physical constraints:** [e.g., Max speed/step, cannot cross walls, smooth OKR pursuit + fast saccades `<= 45°`, discrete aerial jumps]

## 4. Camera Optics, Spatial Calibration & Coordinate Conventions
- **Camera viewpoint & lens:** [e.g., Overhead wide-angle with barrel distortion | Tilted overhead RGB | Rectilinear macro camera]
- **Physical dimensions & scale:** [Exact floor/wall/object dimensions in cm or mm (convert inches), target plane height `Z` (e.g., `1.5 cm`), fixed `mm/px` if known, OR per-video anatomical ruler (`IOD`)]
- **Movable landmarks (Optional):** [e.g., Shelter dome, spotlight circle, shallow checkerboard quadrant, chamber walls/mesh]
- **Coordinate origin, axes & angular convention:** [Origin `(0, 0)` and `+X`/`+Y`/`+Z` directions; `0°` reference, `+` = CCW / `-` = CW, and anatomical `left_eye`/`right_eye` handedness relative to forward heading]

## 5. Illumination, Stimuli/Epochs & Known Distractors ("Do NOT Track")
- **Base illumination:** [e.g., IR grayscale | Red room RGB | Transilluminated brightfield | Ambient RGB]
- **Stimuli / epochs / sync events:** [e.g., Light ON/OFF blocks; looming expansions on mirror; `t = 10 s` flow onset; white sync flashes + adjacent rolling-shutter partial flashes]
- **Known distractors to ignore:** [Glossy wall reflections, specular floor/agarose glare, corneal IR glints, whiskers/barbels, opercular gills, striations, bubbles, meniscus stripes, experimenter hands]

## 6. Edge-Case State Machine (`NaN` vs. Inferred Policy)
| Condition / Event | State Label (`tracking_state`) | Coordinate Policy |
|---|---|---|
| [Target clearly observed] | `visible` | Direct calibrated coordinates/metrics |
| [Animal absent / out of FOV] | `not_present` / `absent` | Output `NaN` (no overlay) |
| [Eyelid blink / sync flash / violent struggle] | `blink` / `flash` / `struggle` | Output `NaN` (do NOT interpolate; re-lock after) |
| [Behind wall / shelter / predator capture] | `occluded` / `occluded_by_<pred>` | Smoothly infer via DP or assign predator head |
| [Shadow / mesh / low-conf / mid-air jump] | `partial` / `low_conf` / `interpolated` | Report clean visible extent or linear gap interp |

## 7. Assay-Specific Outputs & Acceptance Tolerances
- **Domain CSV columns** *(added to `frame`, `time_s`, `tracking_state`)*: [Exact column names & units, e.g., `x_cm`, `y_cm`, `zone`, `visible_light` | `left_eye_rel_deg`, `tail_tip_angle_deg`]
- **Verification movie layout & stride:** [Side-by-side / above-below / direct overlay; panel contents; `--video-stride` default if `> 60 fps`]
- **Quantitative QC targets:** [e.g., Calibration `RMSE < 1.5 px`, `0` out-of-bounds frames, max step `< threshold`, 100% handedness invariance, expected epoch durations]
````

---

## Visual Review & Feedback Loop

- **Option A — [`review_tracked_video.py`](../utils/review_tracked_video.py) export bundle (recommended):**
  Flag problem intervals in the `Video Review` tab or intermediate pipeline operations in the `Pipeline Stages` tab (using `--inspect-stages` `_stages.json` bundles or automatic `_tracking_cache/` fallback), export a unified `<stem>_feedback.md` + `<stem>_feedback_frames/`, and pass them back with:
  > *Review `<stem>_feedback.md` and the attached crops, inspect those frames in the raw video, fix the underlying logic (not a frame-specific hack), re-run all development videos, and verify both the fixed frames and unaffected regression clips.*
- **Option B — Quick timestamped note:**
  ```markdown
  In `[video_name]` around `[MM:SS–MM:SS]` (frame `[N]`), the tracker [describe failure]. Inspect those frames, fix the underlying logic (no frame-specific hack), re-run all development videos, and show before/after spot-checks plus `[MM:SS–MM:SS]` in `[regression_video]` to confirm zero regressions.
  ```

---

## Why These 7 Sections Matter (Empirical Lessons Across 10 Assays)
- **Raw-input & held-out seals (Sec. 2):** Prevents accidentally inspecting companion `.mp4`s with baked-in dots or leaking sealed generalization recordings.
- **Anatomical & optical cues (Sec. 3):** Two sentences describing asymmetric anatomy (e.g., dark medial RPE vs. transparent cornea dome, or pale ears + tapered tail) eliminated ~30° bias without training labels.
- **Explicit axis & handedness conventions (Sec. 4):** Stating `0°`, `+CCW/-CW`, and dorsal left/right eye projection upfront prevents silent sign flips and handedness swaps.
- **Exhaustive distractors (Sec. 5):** Naming wall reflections, agarose glare, rolling-shutter partial flashes, and meniscus stripes guides masking before Turn 0 synthesis.
- **Explicit `NaN` vs. inferred table (Sec. 6):** Separating unmeasurable events (`blink`, `flash`, `struggle`, `not_present` → `NaN`) from bridged states (`occluded`, `partial`) prevents fabricated interpolation.
