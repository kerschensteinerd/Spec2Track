# Behavior Tracking Development Request

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Fat-tailed dunnart-cricket predation
- **Primary downstream measurement:** position of fat-tailed dunnart and cricket in the arena, heading angle of dunnart relative to cricket, dunnart speed, cricket speed, dunnart-cricket distance.
- **Where accuracy matters most:** Sometimes, the cricket will be occluded by the fat-tailed dunnart or leave the visible area when it jumps. When the cricket becomes occluded by the dunnart (after being visible very close to the dunnart before) and eventually reappears close to the dunnart (or doesn't reappear at all), we should assume that the cricket position is the same as the dunnart's head position (`occluded_by_dunnart`). For jumps/gaps away from the dunnart, interpolate between confidently identified positions before and after (`interpolated`).

## 2. Development Videos & Companion Files
- **Folder / file paths:** `predation_dunnart_1` to `_5` in `predation` folder. Ignore `predation_mouse` for now.
- **What each video covers (conditions / edge cases):** all videos are standard lighting (`1280×720` at ~30 fps), with slight differences in camera position/cropping, arena creases, and trial duration/capture outcomes.
- **What varies across future recordings (must auto-adapt):** camera position and distortion, position and scale of the arena in the video frame.

## 3. Target(s) to Track
- **Target definition(s):** Predator fat-tailed dunnart (torso + head/nose) + cricket prey
- **Appearance & approximate size:** Brown/gray fat-tailed dunnart (~8–9 × 3.5 cm with fleshy tapered fat tail and large pale ears) on light gray floor
- **Motion constraints:** Dunnart: continuous motion, cannot teleport across walls, stays within arena interior. Cricket jumps and may leave visible area during some jumps. At other times the cricket will become occluded by the dunnart.

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Overhead (and somewhat off to side) wide-angle lens (distortion present)
- **Spatial calibration & scale:**
  - *If arena:* 45 cm x 38 cm
- **Coordinate system (if positional):** lower-left interior floor corner = `(0, 0)` cm

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Ambient room light (RGB)
- **Expected lighting / stimulus changes during video:** constant illumination
- **Known distractors to ignore ("do NOT track"):** possible reflections of dunnarts and crickets in the walls of the arena, although most of the videos are cropped aggressively to minimize this, as well as subtle floor-mat creases.

## 6. Absence, Occlusion & Edge Cases
- **Animal absence (Optional):** Cricket may be introduced after start or already be present. Cricket is consumed by the dunnart after capture and may disappear or fragment thereafter.
- **Occlusion / blinks:** Cricket may/will become occluded by dunnart during capture (use dunnart head position) and may leave visible area of the arena during some jumps (interpolate).

## 7. Required Outputs
1. **Verification movie (`<stem>_tracked.mp4`):**
   - Layout: Side-by-side (raw overlay left, distortion-corrected `45 × 38 cm` schematic right) with live HUD at bottom.
   - Visuals: Distortion-corrected schematic with arena boundaries, dunnart torso + head/nose + heading arrow, cricket marker (`visible`, `occluded_by_dunnart` on dunnart head, `interpolated` during jumps), ~2.5 s fading trails, aiming line, and HUD showing frame, time, coordinates/metrics, and tracking state.
2. **Data CSV (`<stem>_tracked.csv`):**
   - Required columns: `frame`, `time_s`, `dunnart_x_cm`, `dunnart_y_cm`, `dunnart_nose_x_cm`, `dunnart_nose_y_cm`, `dunnart_speed_cm_s`, `dunnart_heading_deg`, `dunnart_tracking_state`, `cricket_x_cm`, `cricket_y_cm`, `cricket_speed_cm_s`, `cricket_tracking_state` (`visible` / `occluded_by_dunnart` / `interpolated` / `not_present`), `dunnart_cricket_dist_cm`, `nose_cricket_dist_cm`, `heading_rel_cricket_deg`, `tracking_state`.
3. **Lightweight QC outputs (in `_tracking_cache/`):**
   - Calibration/ROI overlay image (`_cal_overlay.png`)
   - Multi-frame spot-check grid (`_spotcheck.png`) sampling normal frames, closest approaches, occlusions, jumps, and edge/boundary frames
   - Full-session trace plot (`_trace_qc.png`)

## 8. Development Process & Technical Constraints
- **Inspect first:** Before finalizing the design, extract and visually inspect sample frames from **all** provided development videos (across start/middle/end and every lighting state). Report any discrepancies with the description above.
- **Self-verify before handing back:** Run the script on all development videos, inspect the generated `_cal_overlay.png` and `_spotcheck.png` images with your vision capability, and check full-session quantitative metrics (calibration RMSE, missing/occluded fraction, step-size jump counts). Fix clear failures and verify fixes do not regress other development videos.
- **Runtime requirements:** Produce a standalone, reproducible local CPU Python script (e.g., OpenCV, NumPy, SciPy, Pandas) with **no LLM or API calls at runtime**. Support running on either a single video or a folder of videos via CLI (include `--no-video`, `--calibrate-only`, `--skip-existing`, `--workers`, `--gui`, and `--no-gui` flags where appropriate), save outputs alongside inputs (or to `--output-dir`), and never modify or delete raw input videos.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI embedded in the script (using lazy `tkinter` imports so headless `--no-gui` CLI runs and worker processes never load Tk). Launch the GUI automatically when invoked with no input arguments or with `--gui` (while passing paths runs directly in CLI mode and `--no-gui` disables GUI launch). Provide multi-file (`Add Videos...` / `Add Files...`) and folder (`Add Folder...`, skipping `*_tracked.*` and `_tracking_cache/`) selectors with deduplicated queue management (`Remove Selected`, `Clear`), controls for key options (output folder, verification video toggle, `--skip-existing`, `--workers`), and subprocess execution with live streamed logs, a progress bar, and a `Stop` button that cleanly terminates the run.
- **Summary for my review:** Report the quantitative QC metrics per video and point me to specific timestamps/frames (including any borderline or uncertain cases) that I should visually inspect.
