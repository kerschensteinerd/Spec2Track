# Behavior Tracking Development Request — Head-Fixed Pupil

*Note: Archived specification used to synthesize [`track_pupil.py`](track_pupil.py). Local machine file paths have been generalized.*

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Head-fixed pupil tracking
- **Primary downstream measurement:** pupil diameter over time with a parallel trace of the stimulus based on image brightness
- **Where accuracy matters most:** accurate blink rejection and unbiased pupil diameter across dim/bright states

## 2. Development Videos & Companion Files
- **Folder / file paths:** `<path/to/pupil_development_videos/>`
- **What each video covers (conditions / edge cases):**
  - `<path/to/pupil_1/left_eye_session.mp4>`: left eye standard session with Dark/Light cycles, animal A
  - `<path/to/pupil_2/right_eye_session.mp4>`: right eye standard session with Dark/Light cycles, animal A
- **What varies across future recordings (must auto-adapt):** camera position and angle of viewing the eye might change as could the overall image brightness and contrast.

## 3. Target(s) to Track
- **Target definition(s):** Pupil ellipse (center, major/minor axes, equivalent diameter, area)
- **Appearance & approximate size:** dark pupil (~0.4–2.5 mm) inside ~3 mm eye

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Side (different angle relative to eye in different videos) close-up macro camera
- **Spatial calibration & scale:**
  - dark pupil (~0.4–2.5 mm) inside ~3 mm eye

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Infrared (IR) grayscale
- **Expected lighting / stimulus changes during video:** repeated visible light steps to different brightnesses (~30 s steps)
- **Known distractors to ignore ("do NOT track"):** corneal IR glint inside pupil, whiskers/eyelids

## 6. Absence, Occlusion & Edge Cases
- **Occlusion / blinks:** Do NOT interpolate—flag as `blink` and output `NaN`

## 7. Required Outputs
1. **Verification movie (`<stem>_tracked.mp4`):**
   - Layout: Direct overlay on raw video (e.g., fitted pupil ellipse + excluded glint)
   - Visuals: HUD showing frame, time, metric, stimulus state, and tracking state
2. **Data CSV (`<stem>_tracked.csv`):**
   - Required columns: `frame`, `time_s`, `pupil_x_px`, `pupil_y_px`, `pupil_diam_px`, `tracking_state` (`visible` / `blink`), `visible_light` (`ON`/`OFF`)
3. **Lightweight QC outputs (in `_tracking_cache/`):**
   - Calibration/ROI overlay image (`_cal_overlay.png`)
   - Multi-frame spot-check grid (`_spotcheck.png`) sampling normal frames, lighting transitions, edge/boundary frames, occlusions/blinks, and the largest frame-to-frame jumps

## 8. Development Process & Technical Constraints
- **Inspect first:** Before finalizing the design, extract and visually inspect sample frames from **all** provided development videos (across start/middle/end and every lighting state). Report any discrepancies with the description above.
- **Self-verify before handing back:** Run the script on all development videos, inspect the generated `_cal_overlay.png` and `_spotcheck.png` images with your vision capability, and check full-session quantitative metrics (calibration RMSE, missing/occluded fraction, step-size jump counts, detected light/stimulus block durations). Fix clear failures and verify fixes do not regress other development videos.
- **Runtime requirements:** Produce a standalone, reproducible local CPU Python script (e.g., OpenCV, NumPy, SciPy, Pandas) with **no LLM or API calls at runtime**. Support running on either a single video or a folder of videos via CLI (include `--no-video`, `--calibrate-only`, and `--skip-existing` flags where appropriate), save outputs alongside inputs (or to `--output-dir`), and never modify or delete raw input videos.
- **Summary for my review:** Report the quantitative QC metrics per video and point me to specific timestamps/frames (including any borderline or uncertain cases) that I should visually inspect.
