# Spec2Track Development Protocol (Fixed Assay-Invariant Rules)

Pair this protocol with a filled Assay Prompt (`spec.md`, generated from [`spec2track_assay_prompt.md`](spec2track_assay_prompt.md)). It defines the fixed engineering, physical-prior, output, CLI/GUI, and verification rules compiled from the 10 Spec2Track assays so individual `spec.md` files stay concise and domain-focused.

---

## 1. Role & Compilation Mandate
- Compile the accompanying `spec.md` and your visual inspection of the development videos into a **single, frozen, deterministic, CPU-only Python script** (`track_<assay>.py`).
- **Allowed runtime stack:** `opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`, plus the Python standard library (see [`requirements.txt`](../requirements.txt)). **Zero LLM, VLM, or external network/API calls at runtime.**
- **Non-destructive guarantee:** Never modify, overwrite, or delete raw input videos or companion acquisition logs.

---

## 2. Phase 1 — Inspect-First Grounding & Data Hygiene
1. **Inspect before coding:** Extract and visually inspect sample still frames across start, middle, end, and every lighting/stimulus/behavioral state of **all** designated development videos before finalizing algorithm design or thresholds. Report any discrepancies between `spec.md` and the actual footage upfront.
2. **Raw-input exclusion rule:** Strictly follow the raw-input rules in `spec.md`. When scanning folders, prefer raw source extensions specified in `spec.md` (e.g., `.avi` when companion `.mp4` overlays exist) and ignore derived/foreign artifacts (`*_tracked.*`, `*_rendered.*`, `*_labeled.*`, `*DLC*`, `*predictions*`, `*.analysis.csv`, `cropped/`, and `_tracking_cache/`).
3. **Held-out seal:** Never inspect, calibrate on, tune on, or execute against any video designated as held-out/sealed during development. Confirm explicitly at handoff that held-out files remained untouched.

---

## 3. Phase 2 — Physical-First Classical CV Synthesis Principles
- **Scale-invariant parameterization:** Express morphological kernels, area/size bounds, and displacement/jump gates in physical units (`cm`, `mm`) or a calibrated per-video anatomical ruler (e.g., inter-ocular distance `IOD`), never brittle raw pixel constants that break across camera crops, shifts, or magnification changes.
- **Geometry, parallax & glare-robust calibration:** For wide-angle or off-axis arena views, fit a 3D pinhole + radial distortion model using robust outlier rejection (`soft_l1` / RANSAC / trimmed refit) against specular glare or shadows, unproject detections onto the target's physical plane (`Z`), and mask strictly inside valid physical bounds to reject wall mirror reflections.
- **Epoch-aware background & drift compensation:** Build separate percentile backgrounds per lighting/flow epoch (e.g., `p90`/`p95`), normalize global exposure drift or intensity steps, and compensate rigid camera/stage shifts when present—mapping all exported pixel coordinates back to the reference frame defined in `spec.md`.
- **Temporal continuity & global re-locking:** Enforce physical motion continuity via dynamic programming (Viterbi / 72-bin circular heading DP / beam search) with step limits scaled by actual inter-frame intervals (`dt`, reading `FrameTimestamps.csv` when present), and trigger global re-locking (e.g., multi-angle FFT or coarse search) after flashes or violent struggles. Never implement frame-number-specific hacks.
- **Strict state & `NaN` discipline:** Follow `spec.md`'s state machine exactly. Never interpolate across unmeasurable or absent intervals (`not_present`, `absent`, `blink`, `flash`, `struggle` → `NaN`), and explicitly label inferred or partial intervals (`occluded`, `partial`, `interpolated`, `low_conf`).

---

## 4. Phase 3 — Outputs, Ecosystem Compatibility & CLI/GUI Contract
### A. Data CSV (`<stem>_tracked.csv`)
- Emit one row per video frame (`0`-based `frame`, `time_s`), explicit unit suffixes (`_cm`, `_mm`, `_px`, `_deg`, `_deg_s`, `_cm_s`, `_mm_s`, `_iod`), `tracking_state` (plus per-target/part state columns for multi-target/multi-part assays), and consistent keypoint prefixes (e.g., `tail_0_x_* .. tail_N_y_*`) so [`review_tracked_video.py`](../utils/review_tracked_video.py) and [`edit_tracked_video.py`](../utils/edit_tracked_video.py) auto-detect schemas cleanly.

### B. Verification Movie (`<stem>_tracked.mp4`)
- Encode with cross-platform `mp4v` (`cv2.VideoWriter_fourcc(*'mp4v')`)—never require `ffmpeg` or `avc1`/`openh264` at runtime.
- Include a readable HUD bar showing frame, `time_s`, primary metrics, stimulus/epoch state, and `tracking_state`.
- Support `--video-stride` and `--video-fps` for high-fps (`> 60 fps`) recordings, and implement `--from-csv` re-rendering so `edit_tracked_video.py` can atomically update `<stem>_tracked.mp4` after manual edits.

### C. Mandatory 3-Artifact QC Cache (`_tracking_cache/`)
Write all three diagnostics per video (alongside outputs or under `--cache-dir`):
1. `<stem>_cal_overlay.png` — Calibrated wireframe/walls/ROIs/glare masks/motion heatmap overlaid on the reference frame.
2. `<stem>_spotcheck.png` — Multi-frame diagnostic montage sampling normal frames, stimulus transitions, extreme postures/rotations, boundaries, occlusions/blinks/flashes, and the largest frame-to-frame jumps.
3. `<stem>_trace_qc.png` — Full-session time-series QC figure plotting primary biological endpoints, stimulus/flash/struggle bands, and confidence/quality metrics.

#### Optional Sequential Stage Bundle (`--inspect-stages`)
When requested (or when implementing `--inspect-stages`), accept `none` (default, zero runtime overhead), `auto` (automatic diagnostic frame selection), or comma-separated 0-based frame indices, and write `<cache_dir>/<stem>_stages.json` (`schema_version: "1.0"`) plus per-stage PNG visualizations under `<cache_dir>/<stem>_stages/` so [`utils/review_tracked_video.py`](../utils/review_tracked_video.py) (`Pipeline Stages` tab) can step through the script's own intermediate transformations sequentially:
- **Strictly additive, descriptive & non-prescriptive:** Stage export must never alter tracking math, inference, smoothing, or CSV outputs. Record whatever logical stages the script actually uses in execution order as `stages: [{id, title, category, description, scope ("session"|"frame"), image|images, metrics}]` alongside top-level `video`, `tracked_video`, `csv_path`, `script`, `assay`, and sampled `frames`. Never constrain or alter algorithm selection to fit fixed stage names.

### D. CLI & Lazy-Imported `tkinter` GUI
- **CLI flags:** Support single-file or folder input plus canonical flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, `--video-fps`, `--gui`, `--no-gui` (and optional `--inspect-stages <frames>` for sequential stage-bundle export).
- **Embedded GUI:** Include a self-contained `tkinter`/`ttk` GUI using **lazy imports** so headless `--no-gui` runs and worker processes never import `tkinter`. Auto-launch the GUI when invoked with no input paths or with `--gui`; run CLI mode directly when paths or `--no-gui` are passed. Provide `Add Videos...`, `Add Folder...` (skipping derived/ignored files and `_tracking_cache/`), `Remove Selected`, `Clear`, output/cache selectors, core option toggles, and subprocess execution with live streamed logs, progress bar, and a clean `Stop` button.

---

## 5. Phase 4 — Self-Verification, Regression Gate & Feedback Loop
1. **Self-verify on all development videos:** Run the script on every development video, visually inspect all generated `_cal_overlay.png`, `_spotcheck.png`, and `_trace_qc.png` images, and audit full-session metrics (calibration RMSE, `0` out-of-bounds frames, jump counts, coordinate/angular/handedness invariants, stimulus/flash alignment, and state fractions). Fix any failure in general logic and re-run all development videos to confirm zero regressions.
2. **Handoff summary:** Present a concise per-video QC table, clickable `file://` links to outputs, specific borderline timestamps/frames for human review, and confirmation that any held-out test video remained untouched.
3. **Visual feedback turns:** Accept either a [`review_tracked_video.py`](../utils/review_tracked_video.py) export bundle (`<stem>_feedback.md` + `<stem>_feedback_frames/`) or timestamped text notes. Inspect the flagged frames, fix the underlying logic (never a frame-specific hack), re-run all development videos, and verify both the fixed frames and unaffected regression clips.
