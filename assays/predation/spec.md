# Behavior Tracking Development Request — Mouse-Cricket Predation

*Note: Archived specification used to synthesize [`track_predation_mouse.py`](track_predation_mouse.py).*

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Mouse-cricket predation
- **Primary downstream measurement:** Position of mouse and cricket in the arena, heading angle of mouse relative to cricket, mouse speed, cricket speed, mouse-cricket distance.
- **Where accuracy matters most:** Sometimes the cricket will be occluded by the mouse or leave the visible area when it jumps. *(Post-review refinement: when the cricket becomes occluded by the mouse—disappearing close to the mouse and either reappearing close to the mouse or not reappearing at all—assign the mouse head/nose position (`occluded_by_mouse`) rather than linearly interpolating; keep linear interpolation (`interpolated`) for jumps/absences away from the mouse.)*

## 2. Development Videos & Companion Files
- **Folder / file paths:** `predation_mouse_1` to `_5` in `predation` folder. Ignore `predation_dunnart` for now.
- **What each video covers (conditions / edge cases):** All videos use constant illumination, but the cropping and distortions of the arena differ (`predation_mouse_2` and `_3` are uncropped with wide reflective Perspex walls; `predation_mouse_4` and `_5` are heavily black-masked into a smaller subwindow).
- **What varies across future recordings (must auto-adapt):** Camera position and distortion, position and pixel scale of the arena in the video frame.

## 3. Target(s) to Track
- **Target definition(s):** Predator mouse (torso + head/nose) + cricket prey.
- **Appearance & approximate size:** Dark mouse (`~8 × 3 cm`) and small dark cricket on light gray floor.
- **Motion constraints:** Mouse: continuous motion, cannot teleport across walls, stays within arena interior. Cricket jumps and may leave visible area during some jumps; at other times the cricket becomes occluded by the mouse.

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Overhead (and somewhat off to side) wide-angle lens (distortion present).
- **Spatial calibration & scale:** Arena floor `45 cm × 38 cm`.
- **Coordinate system:** Lower-left interior floor corner = `(0, 0)` cm.

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Ambient room light (note: development recordings are monochrome grayscale).
- **Expected lighting / stimulus changes during video:** Constant illumination.
- **Known distractors to ignore ("do NOT track"):** Reflections of mice and crickets in the Perspex walls of the arena.

## 6. Absence, Occlusion & Edge Cases
- **Animal absence (Optional):** Cricket may be introduced after start or already be present; cricket is captured/consumed by mouse and may disappear thereafter.
- **Occlusion / blinks:** Cricket becomes occluded by the mouse during capture/pinning and may briefly blur or leave the visible area during jumps.

## 7. Required Outputs
1. **Verification movie (`<stem>_tracked.mp4`):**
   - Layout: Side-by-side (raw overlay left, distortion-corrected `45 × 38 cm` schematic right) with live HUD at bottom.
   - Visuals: Floor outline, mouse torso/head/heading arrow, cricket marker (`visible`, `occluded_by_mouse` at mouse head, `interpolated` during non-mouse-occluded jumps), ~2.5 s fading trails, aiming line, and live HUD metrics.
2. **Data CSV (`<stem>_tracked.csv`):**
   - Columns: `frame`, `time_s`, `mouse_x_cm`, `mouse_y_cm`, `mouse_nose_x_cm`, `mouse_nose_y_cm`, `mouse_speed_cm_s`, `mouse_heading_deg`, `mouse_tracking_state`, `cricket_x_cm`, `cricket_y_cm`, `cricket_speed_cm_s`, `cricket_tracking_state` (`visible` / `occluded_by_mouse` / `interpolated` / `not_present`), `mouse_cricket_dist_cm`, `nose_cricket_dist_cm`, `heading_rel_cricket_deg`, `tracking_state`.
3. **Lightweight QC outputs (in `_tracking_cache/`):**
   - Calibration/ROI overlay image (`_cal_overlay.png`)
   - Multi-frame spot-check grid (`_spotcheck.png`) sampling normal frames, closest approaches, occlusions, jumps, and boundary frames
   - Full-session trace summary (`_trace_qc.png`)

## 8. Development Process & Technical Constraints
- **Inspect first:** Extract and visually inspect sample frames from all development videos before finalizing design, and report discrepancies.
- **Self-verify before handing back:** Run on all development videos, inspect `_cal_overlay.png`, `_spotcheck.png`, and `_trace_qc.png`, and verify calibration RMSE, step jumps, and state transitions with zero regressions.
- **Runtime requirements:** Standalone, reproducible local CPU Python script (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`) with no LLM or API calls at runtime, supporting single videos or folders via CLI (`--no-video`, `--calibrate-only`, `--skip-existing`, `--workers`, `--gui`, `--no-gui`) and never modifying or deleting raw input videos.
- **Graphical user interface (GUI):** Self-contained, cross-platform `tkinter`/`ttk` GUI using lazy imports, launched when invoked with no arguments or `--gui`, with multi-file/folder queue management, option toggles, live streamed logs, progress bar, and clean `Stop` termination.
