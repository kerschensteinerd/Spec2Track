# Behavior Tracking Development Request — Looming-Evoked Escape

*Note: Archived specification used to synthesize [`track_looming.py`](track_looming.py).*

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Escape from looming. Looming stimuli are triggered by the experimenter when the mice enter the threat zone (which includes a novel object to encourage exploration). Looming stimuli are repeated expansions of a dark spot over the threat zone. Dimensions of the stimuli and contrast (vary between different movies) are described in the accompanying manuscript (`20261112_MS_g2Loom`). The arena also includes a shelter on the right side of the arena, the threat zone is on the left. The stimulus is partially visible in a mirror on the outside of the lower border of the arena.
- **Primary downstream measurement:** Position of the mouse. Speed of the mouse. Heading of the mouse (the direction the head is pointing). Distance from the shelter.

## 2. Development Videos & Companion Files
- **Folder / file paths:** in `looming_1` to `_10` in the `looming` folder
- **What each video covers (conditions / edge cases):**
  - the videos have somewhat different camera positions and different stimulus contrasts.
- **What varies across future recordings (must auto-adapt):** camera position and changes in the novel object and shelter positions.

## 3. Target(s) to Track
- **Target definition(s):** Single mouse—report torso center (midpoint of trunk, excluding head/tail). Also heading direction
- **Appearance & approximate size:** Dark mouse (~8 × 3 cm) on light gray floor
- **Motion constraints:** Continuous motion, cannot teleport across walls, stays within arena interior

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Overhead off to one side with distortion
- **Spatial calibration & scale:**
  - *If arena:* 20 cm × 60 cm. Novel object & threat zone on the left. Shelter on the right.
- **Coordinate system (if positional):** lower-left interior floor corner = `(0, 0)` cm

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Red room light (RGB)
- **Expected lighting / stimulus changes during video:** Expanding dark spots (different contrasts in different movies)
- **Known distractors to ignore ("do NOT track"):** Wall reflections, overhead stimulus mirror outside lower border

## 6. Absence, Occlusion & Edge Cases
- No absences; occasional partial occlusion near/inside translucent shelter dome

## 7. Required Outputs
1. **Verification movie (`<stem>_tracked.mp4`):**
   - Layout: Above-below (raw top, schematic bottom)
   - Visuals: Distortion-corrected schematic with threat/shelter zone boundaries, target marker (green dot + yellow heading arrow), ~2–3 s fading trail, HUD showing frame, time, coordinates/metric, stimulus state, and tracking state
2. **Data CSV (`<stem>_tracked.csv`):**
   - Required columns: `frame`, `time_s`, `x_cm`, `y_cm`, `distance_to_shelter_cm`, `heading_deg`, `speed_cm_s`, `stimulus` (`ON`/`OFF`)
3. **Lightweight QC outputs (in `_tracking_cache/`):**
   - Calibration/ROI overlay image (`_cal_overlay.png`)
   - Multi-frame spot-check grid (`_spotcheck.png`) sampling normal frames, lighting transitions, edge/boundary frames, occlusions, and the largest frame-to-frame jumps

## 8. Development Process & Technical Constraints
- **Inspect first:** Before finalizing the design, extract and visually inspect sample frames from **all** provided development videos (across start/middle/end and every lighting state). Report any discrepancies with the description above.
- **Self-verify before handing back:** Run the script on all development videos, inspect the generated `_cal_overlay.png` and `_spotcheck.png` images with your vision capability, and check full-session quantitative metrics (calibration RMSE, missing/occluded fraction, step-size jump counts, detected light/stimulus block durations). Fix clear failures and verify fixes do not regress other development videos.
- **Runtime requirements:** Produce a standalone, reproducible local CPU Python script (e.g., OpenCV, NumPy, SciPy, Pandas) with **no LLM or API calls at runtime**. Support running on either a single video or a folder of videos via CLI (include `--no-video`, `--calibrate-only`, `--skip-existing`, `--workers`, `--gui`, and `--no-gui` flags where appropriate), save outputs alongside inputs (or to `--output-dir`), and never modify or delete raw input videos.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI embedded in the script (using lazy `tkinter` imports so headless `--no-gui` CLI runs and worker processes never load Tk). Launch the GUI automatically when invoked with no input arguments or with `--gui` (while passing paths runs directly in CLI mode and `--no-gui` disables GUI launch). Provide multi-file (`Add Videos...` / `Add Files...`) and folder (`Add Folder...`, skipping `*_tracked.*` and `_tracking_cache/`) selectors with deduplicated queue management (`Remove Selected`, `Clear`), controls for key options (output folder, verification video toggle, `--skip-existing`, `--workers`), and subprocess execution with live streamed logs, a progress bar, and a `Stop` button that cleanly terminates the run.
- **Summary for my review:** Report the quantitative QC metrics per video and point me to specific timestamps/frames (including any borderline or uncertain cases) that I should visually inspect.
