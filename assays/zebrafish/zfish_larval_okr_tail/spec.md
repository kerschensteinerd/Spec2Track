# Spec2Track Assay Specification: Agarose-Embedded Larval Zebrafish Eye-Rotation & Tail-Motion Tracking

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Dorsal-view agarose-embedded (trunk restrained in agarose, head and eyes free, tail partially or freely moving within/beyond the agarose channel) larval zebrafish oculomotor (bilateral horizontal eye rotation / optokinetic response) and tail-motion assay.
- **Primary downstream measurement:**
  - **Bilateral horizontal eye rotation:** Per-eye orientation angle (`left_eye_angle_deg`, `right_eye_angle_deg`) relative to the larval head anterior-posterior axis, baseline-centered rotation (`left_eye_rel_deg`, `right_eye_rel_deg`), angular velocities (`left_eye_vel_deg_s`, `right_eye_vel_deg_s`), conjugate eye position (`conjugate_eye_angle_deg`), and eye vergence (`eye_vergence_deg`).
  - **Recommended anatomical landmarks for eye rotation:** Because single edge points can blur at lower magnification or shift slightly under optical focus changes, each eye is represented by **3 landmarks**: its **pivot center** `(cx, cy)` plus the **anterior (nasal) pole** and **posterior (temporal) pole** along the rotating dark eyecup's major axis (equivalent to the rotating eye ellipse and its perpendicular lateral gaze axis). Tracking the full rotating eyecup and outer limbus/lens rim inside an eye-only mask prevents static neck/head textures from biasing rotation toward `0°`.
  - **Tail midline kinematics:** 9 equal-arclength midline keypoints (`tail_0 .. tail_8`, from anterior tail base behind the swim bladder to the distal tracked tip), yielding `tail_length_px`, scale-normalized `tail_length_iod`, `tail_tip_angle_deg`, `tail_bend_sum_deg`, `tail_tip_disp_iod`, `tail_mean_curvature_rad_iod`, and `tail_max_curvature_rad_iod`.
- **Where accuracy matters most:**
  - Exact localization of each eye's true geometric center (never pulled posteriorly into the dark neck/agarose junction), zero-shrinkage sub-degree tracking of smooth pursuit and fast saccades across both high- and low-magnification optics, clean rejection of white synchronization flashes (`NaN`, no interpolation), and robust separation of the larval tail midline from stationary agarose channel striations, bubbles, and dark illumination shadows.

## 2. Development Videos & Companion Files
- **Folder path:** `zfish_larva/`
- **Raw input rule (CRITICAL):** Work strictly from the raw `.avi` files in each folder. Ignore all companion `.mp4` files, `.tif` snapshots, DeepLabCut (`*DLC*`) CSVs, and `*_labeled.mp4` overlays (some `.mp4` videos have tracking dots baked in or come from prior tracking attempts).
- **Development videos & edge cases covered:**
  - `zfish_larva/Example1 could not tracked/Fish2_2026-08-26_9dpf_wt_0000.avi`: `1170×582`, `10.0 fps`, `1000` frames (`100.0 s`), MJPG grayscale. Lower magnification (`IOD ≈ 44–55 px`), head near frame center (`x ≈ 645, y ≈ 338`, facing right), softer optical focus, bright vertical glass/slit edge directly adjacent to the eyes, two 5-frame (`0.5 s`) saturated white sync flashes (`frames 156–160` and `761–765`), clear conjugate OKR eye sawtooth cycles, and a tail that transitions from straight (`frames 0–250`) to a sustained downward bend (`frames 350–999`).
  - `zfish_larva/Example2 tracked/Fish1_2026-11-17_7dpf_wt_0000.avi`: `1550×862`, `10.0 fps`, `1000` frames (`100.0 s`), MJPG grayscale. High magnification (`IOD ≈ 98–105 px`), head near right border (`x ≈ 1380, y ≈ 502`, facing right), crisp dark elliptical eyes with translucent lateral lens apertures, strong horizontal agarose holder striations and dark circular bubbles near channel walls, transient rigid stage/holder shifts (`dx ∈ [-3.6, +7.5] px`, `dy ∈ [-11.2, +6.2] px` peaking around `frames 350–450`), two 5-frame white sync flashes (`frames 105–109` and `710–714`), and active tail beats throughout.
  - `zfish_larva/Example3 tracked/Fish1_again-20260807_0000.avi`: `1045×584`, `10.0 fps`, `1000` frames (`100.0 s`), MJPG color-stored monochrome. Medium-low magnification (`IOD ≈ 46–55 px`), head near right border (`x ≈ 900–925, y ≈ 360`, facing right), very dark dorsal neck/brain behind/medial to the eyes, bright specular reflection patch on the dorsal head midline, drifting foreground visual-grating reflections near the snout (`frames 660–760`), an ambient illumination drop around `frame 60`, two 5-frame white sync flashes (`frames 77–81` and `682–686`), clear OKR eye sawtooth rotations, and a mostly immobile tail whose distal half enters a deep dark illumination shadow (`x < 520`) bounded by a curved meniscus/agarose arc (`x ≈ 520`).
- **What varies across future recordings (must auto-adapt):** Camera magnification (`2×+` resolution/scale differences), fish/head position within the frame, fish orientation, optical focus sharpness, background brightness and spatial vignetting, ambient lighting steps, transient rigid stage/holder shifts up to `±15 px`, and stationary agarose holder texture.

## 3. Target(s) to Track
- **Anatomical head frame:**
  - `head` midpoint `(head_x_px, head_y_px)` between the left and right eye centers, forward anatomical axis `head_angle_deg` pointing from the trunk/swim bladder through the inter-ocular midpoint toward the snout, and session inter-ocular distance `iod_px` used as an automatic magnification-invariant ruler (`IOD`).
- **Bilateral eyes (`left_eye`, `right_eye`):**
  - Anatomically defined in dorsal view relative to the forward heading vector `(cos θ, sin θ)` in `(+X right, +Y up)` dorsal world coordinates (`left_eye` = positive projection onto `(-sin θ, cos θ)`, which is the upper eye when facing `+X`; `right_eye` = lower eye when facing `+X`).
  - For each eye, track center `(cx, cy)`, anterior (nasal) pole `(ant_x, ant_y)`, posterior (temporal) pole `(post_x, post_y)`, major/minor semi-axes `(semi_major_px, semi_minor_px)`, horizontal angle relative to `head_angle_deg` (`+` = CCW / leftward gaze in dorsal world view, `-` = CW / rightward gaze), baseline-centered relative angle, angular velocity, and rotational template correlation score.
- **9 equal-arclength tail keypoints (`tail_0 .. tail_8`):**
  - `tail_0` anchored at the anterior tail base (`~1.45 × IOD` posterior to the head midpoint, centered on the dark trunk/swim bladder), marching posteriorly along the midline up to `~9.3 × IOD` (when fully visible) and uniformly resampled into 9 arclength-equidistant points ending at `tail_8`.
- **Appearance & motion constraints:**
  - Head and agarose-embedded body remain nearly stationary within the field of view except for small rigid stage/holder drift or flex (`<= 15 px`), compensated by rigid registration before tracking.
  - Eyes rotate smoothly around their socket pivots during optokinetic pursuit and jump rapidly during fast reset saccades (`<= 42°` from baseline).
  - Tail motion is smooth across consecutive `10 fps` frames within a corridor centered behind the head.

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Overhead brightfield/transilluminated macro camera (`10 fps` in development set) with negligible lens distortion; no fixed arena walls.
- **Spatial calibration & scale:** No fixed `mm/px` ruler across rigs because magnification varies between recordings. Report spatial coordinates in raw image pixels (`px`) and normalize tail length, tip displacement, and curvature by each recording's calibrated inter-ocular distance (`IOD`, `iod_px`).
- **Coordinate system:**
  - Image pixel coordinates: origin `(0, 0)` at top-left, `+X` right, `+Y` down.
  - Angular / kinematic convention (dorsal world view, `+X` right, `+Y` up): `0°` = `+X`, `+90°` = `+Y` (CCW). Eye rotation angles and tail-tip bend angles are expressed relative to the fish's own head axis with `+` = counterclockwise (leftward in dorsal view) and `-` = clockwise (rightward in dorsal view).

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Transilluminated monochrome grayscale (`10 fps`), ranging from bright uniform field (Example 2) to strong left-sided vignette shadow (Example 3).
- **Expected lighting / stimulus events:**
  - Two brief (`~0.5 s`, 5-frame) full-frame white synchronization flashes (`mean_gray > 235` or `>= 70%` saturated pixels) separated by `~60.5 s` (`605` frames), segmenting `PRE_FLASH`, `FLASH`, `BETWEEN_FLASHES`, and `POST_FLASH` epochs.
  - Occasional step or drift in ambient room illumination (e.g., `frame 60` in Example 3).
- **Known distractors to ignore ("do NOT track"):**
  - Horizontal agarose block striations/grooves and dark circular air bubbles in/around the agarose channel (Example 2).
  - Bright vertical glass/slit edges adjacent to the eyes (Example 1).
  - Dark dorsal neck/brain pigmentation behind and medial to the eyes, bright dorsal head specular reflections, and drifting foreground visual-stimulus reflections in front of the snout (Example 3).
  - Curved meniscus/agarose arcs at shadow boundaries (Example 3).

## 6. Absence, Occlusion & Edge Cases
- **White synchronization flashes (`flash`):** Do NOT interpolate across flash frames — detect automatically (`sync_flash = ON`), flag `eye_tracking_state = flash`, `tail_tracking_state = flash`, and `tracking_state = flash`, and output `NaN` for all coordinates, angles, and velocities.
- **Stage/holder drift or flex:** Compensate rigid frame translation per frame relative to the session median reference before eye and tail estimation, then map all output keypoints back into raw unstabilized image pixel coordinates.
- **Low-confidence / occluded eyes:** Output `NaN` and `eye_tracking_state = occluded` if rotational match correlation drops below `0.55`; mark `low_conf` if between `0.55` and `0.78`.
- **Partial tail visibility / dark illumination shadow:** When the distal tail enters a deep dark shadow or exits the frame (e.g., Example 3), stop midline tracing cleanly before the shadow/meniscus arc, report only the clearly visible extent, and label `tail_tracking_state = partial` (or `occluded` with `NaN` if `< 2.0 × IOD` is trackable).

## 7. Required Outputs
All outputs are written alongside each input `.avi` (or to `--output-dir`), never modifying raw `.avi` files:

1. **Data CSV (`<stem>_tracked.csv`):**
   - One row per video frame with columns:
     - `frame`, `time_s`, `sync_flash` (`OFF` / `ON`), `stim_epoch` (`PRE_FLASH` / `FLASH` / `BETWEEN_FLASHES` / `POST_FLASH` / `SESSION`)
     - `stage_dx_px`, `stage_dy_px`, `iod_px`, `head_x_px`, `head_y_px`, `head_angle_deg`
     - `left_eye_x_px`, `left_eye_y_px`, `left_eye_ant_x_px`, `left_eye_ant_y_px`, `left_eye_post_x_px`, `left_eye_post_y_px`, `left_eye_semi_major_px`, `left_eye_semi_minor_px`, `left_eye_angle_deg`, `left_eye_rel_deg`, `left_eye_vel_deg_s`, `left_eye_corr`
     - `right_eye_x_px`, `right_eye_y_px`, `right_eye_ant_x_px`, `right_eye_ant_y_px`, `right_eye_post_x_px`, `right_eye_post_y_px`, `right_eye_semi_major_px`, `right_eye_semi_minor_px`, `right_eye_angle_deg`, `right_eye_rel_deg`, `right_eye_vel_deg_s`, `right_eye_corr`
     - `conjugate_eye_angle_deg`, `eye_vergence_deg`
     - `tail_0_x_px`, `tail_0_y_px`, ..., `tail_8_x_px`, `tail_8_y_px`
     - `tail_length_px`, `tail_length_iod`, `tail_tip_angle_deg`, `tail_bend_sum_deg`, `tail_tip_disp_iod`, `tail_mean_curvature_rad_iod`, `tail_max_curvature_rad_iod`
     - `eye_tracking_state` (`visible` / `low_conf` / `occluded` / `flash`), `tail_tracking_state` (`visible` / `partial` / `occluded` / `flash`), `tracking_state` (`visible` / `partial` / `occluded` / `flash`)
2. **Verification Movie (`<stem>_tracked.mp4`):**
   - Dual side-by-side layout:
     - **Left panel:** Full stabilized-overlay view on raw video showing head-zoom ROI box, head forward axis arrow, 9 color-graded tail midline keypoints `tail_0..tail_8` + smooth curve (amber dashed when `partial`), and eye markers.
     - **Right panel:** High-magnification zoomed head/eyes inset showing fitted rotating eye ellipses (`cyan` = `left_eye`, `magenta` = `right_eye`), major-axis line, anterior nasal pole (filled dot), posterior temporal pole (open circle), outward lateral gaze tick, and live angle annotations.
     - **Bottom HUD bar:** Frame, `time_s`, `sync_flash`/`stim_epoch`, `L_eye` & `R_eye` relative angles, `conjugate`/`vergence`, `tail_tip_angle_deg`, `tail_bend_sum_deg`, `IOD`, stage shift, and `tracking_state`.
3. **Lightweight QC Outputs (in `<output-dir>/_tracking_cache/`):**
   - `<stem>_cal_overlay.png`: Stabilized session median image with calibrated head axis, eye centers/ellipses, IOD ruler, tail corridor, and illumination-matched motion (`bg_p92 - med_stab`) heatmap.
   - `<stem>_spotcheck.png`: `4×3` diagnostic grid (full-fish tail overlay + zoomed head/eye inset) sampling start, pre-flash, white sync flash, peak CCW/CW eye rotations, largest saccade, peak left/right tail bends, largest stage shift, mid-session, late OKR, and end.
   - `<stem>_trace_qc.png`: Multi-panel session QC trace plotting `left_eye_rel_deg` & `right_eye_rel_deg` (with gold flash bands), `conjugate_eye_angle_deg` & `eye_vergence_deg`, `tail_tip_angle_deg` & `tail_bend_sum_deg`, and stage shift / eye correlation / `tail_length_iod`.

## 8. Development Process & Technical Constraints
- **Inspect first:** Visually inspect sample frames across start, middle, flash events, peak eye rotations, tail bends, stage shifts, and end of all 3 `.avi` development videos before finalizing design thresholds.
- **Self-verify before handing back:** Run the script on all 3 development `.avi` files, visually inspect all generated `_cal_overlay.png`, `_spotcheck.png`, and `_trace_qc.png` outputs, and verify quantitative QC metrics (flash detection accuracy, eye correlation stability, quiet jitter vs saccade amplitude, zero shrinkage on peak CCW/CW rotations, tail length stability, and stage-shift compensation). Fix any failure in general logic and re-run all 3 videos to confirm zero regressions.
- **Runtime requirements:** Standalone local CPU Python script (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`) with **no LLM or API calls at runtime**. Support CLI flags `--gui`, `--no-gui`, `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, and `--video-fps`. Save outputs alongside inputs (or to `--output-dir`), prefer `.avi` when scanning folders, ignore companion `.mp4`/`*DLC*` files, and never modify or delete raw input videos.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI (`ZfishLarvaTrackerGUI`, lazily imported so headless `--no-gui` CLI runs and worker processes never load Tk). Launch the GUI automatically when invoked with no input arguments or with `--gui`. Provide `Add Videos...`, `Add Folder...` (preferring `.avi` and skipping `*_tracked.*`, `*DLC*`, and `_tracking_cache/`), `Remove Selected`, `Clear`, output-dir selector, option toggles (`Verification video`, `Skip existing`, `Workers`, `Video stride`), and subprocess execution with live streamed logs, progress bar, and a `Stop` button.
- **Summary for my review:** Report per-video quantitative QC metrics, clickable `file://` links to all outputs, and specific timestamps/frames for visual inspection.
