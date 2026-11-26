# Behavior Tracking Development Request — Pole Descent Visual Cliff

*Note: Archived specification used to synthesize [`track_pole_descent.py`](track_pole_descent.py).*

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Pole descent visual cliff test
- **Primary downstream measurement:** Choice of shallow vs. deep quadrants. Angular position relative to shallow quadrant as a function of position in depth (distance from the surface [along the pole; on the cone])

## 2. Development Videos & Companion Files
- **Folder / file paths:** `pole_descent` with subfolders `pole_descent_1 ... _6` each containing one video.
- **What each video covers (conditions / edge cases):** all videos standard cases
- **What varies across future recordings (must auto-adapt):** I think the camera position might shift. If not across these videos, it could in future videos and we should be robust to that

## 3. Target(s) to Track
- **Target definition(s):** Single mouse placed by an experimenter on the pole
- **Appearance & approximate size:** Dark mouse against a checkerboard pattern in background
- **Motion constraints:** Continuous motion

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** overhead and tilted slightly from side. Wide-angle, may have distortion
- **Spatial calibration & scale:**
  - Size of the box with the platforms 32 x 32 inches (convert all measurements into cm). Height of pole incl. cone 18 1/8 inches. Height of pole up to cone 15 1/4 inches. Distance of deep quadrants from surface 10 1/2 inches
- **Coordinate system (if positional):** put lower left corner of the surface at `(0, 0)` cm

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Ambient room light (RGB)
- **Known distractors to ignore ("do NOT track"):** Reflections from the overhead lights

## 6. Absence, Occlusion & Edge Cases
- **Animal absence (Optional):** Mouse placed on pole by experimenter some time after the beginning.

## 7. Required Outputs
1. **Verification movie (`<stem>_tracked.mp4`):**
   - Layout: Side-by-side (raw left, schematic right)
   - Visuals: Distortion-corrected schematic with zone boundaries, target marker with depth from surface color-coded, ~2–3 s fading trail, HUD showing frame, time, coordinates/metric
2. **Data CSV (`<stem>_tracked.csv`):**
   - Required columns: `frame`, `time_s`, mouse position in `x_cm`, `y_cm`, `z_cm` (from surface), angular position of mouse to shallow quadrant (following Boone et al., 2021)
3. **Lightweight QC outputs (in `_tracking_cache/`):**
   - Calibration/ROI overlay image (`_cal_overlay.png`)
   - Multi-frame spot-check grid (`_spotcheck.png`) sampling normal frames, lighting transitions, edge/boundary frames, occlusions/blinks, and the largest frame-to-frame jumps

## 8. Development Process & Technical Constraints
- **Inspect first:** Before finalizing the design, extract and visually inspect sample frames from **all** provided development videos (across start/middle/end and every lighting state). Report any discrepancies with the description above.
- **Self-verify before handing back:** Run the script on all development videos, inspect the generated `_cal_overlay.png` and `_spotcheck.png` images with your vision capability, and check full-session quantitative metrics (calibration RMSE, missing/occluded fraction, step-size jump counts, detected light/stimulus block durations). Fix clear failures and verify fixes do not regress other development videos.
- **Runtime requirements:** Produce a standalone, reproducible local CPU Python script (e.g., OpenCV, NumPy, SciPy, Pandas) with **no LLM or API calls at runtime**. Support running on either a single video or a folder of videos via CLI (include `--no-video`, `--calibrate-only`, `--skip-existing`, `--workers`, `--gui`, and `--no-gui` flags where appropriate), save outputs alongside inputs (or to `--output-dir`), and never modify or delete raw input videos.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI embedded in the script (using lazy `tkinter` imports so headless `--no-gui` CLI runs and worker processes never load Tk). Launch the GUI automatically when invoked with no input arguments or with `--gui` (while passing paths runs directly in CLI mode and `--no-gui` disables GUI launch). Provide multi-file (`Add Videos...` / `Add Files...`) and folder (`Add Folder...`, skipping `*_tracked.*` and `_tracking_cache/`) selectors with deduplicated queue management (`Remove Selected`, `Clear`), controls for key options (output folder, verification video toggle, `--skip-existing`, `--workers`), and subprocess execution with live streamed logs, a progress bar, and a `Stop` button that cleanly terminates the run.
- **Summary for my review:** Report the quantitative QC metrics per video and point me to specific timestamps/frames (including any borderline or uncertain cases) that I should visually inspect.
