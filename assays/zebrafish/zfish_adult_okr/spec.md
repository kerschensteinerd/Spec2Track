# Spec2Track Assay Specification: Agarose-Embedded Adult Zebrafish Eye-Rotation Tracking

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Overhead dorsal-view agarose-embedded adult zebrafish oculomotor assay (body trunk restrained in agarose while the head and eyes remain free to move/rotate; the fish cannot swim, though head position and yaw can drift or shift abruptly during occasional struggles).
- **Primary downstream measurement:**
  - **Bilateral horizontal eye rotation relative to the head axis:** Per-frame rigid head-axis-referenced anatomical orientation angles (`left_eye_angle_deg`, `right_eye_angle_deg`, where `0°` = iris plane parallel to the head sagittal axis / optical gaze straight lateral, `+` = CCW / leftward, `-` = CW / rightward), baseline-centered eye rotation (`left_eye_rel_deg`, `right_eye_rel_deg`), angular velocities (`left_eye_vel_deg_s`, `right_eye_vel_deg_s`), conjugate eye position (`conjugate_eye_angle_deg`), and eye vergence (`eye_vergence_deg`).
  - **3-DOF rigid head pose:** Per-frame symmetry-refined head midpoint `(head_x_px, head_y_px)` and forward head heading (`head_angle_deg`) tracked independently of eye rotation (with both spherical eyeballs masked out) so head drift, post-struggle lateral shifts, and yaw tilts are cleanly subtracted from raw eye angles.
  - **True dorsal adult eye anatomy (3 landmarks per asymmetric eye):** Viewed from above, each adult zebrafish eye comprises a straight **iris/pupil chord (`A — P`, semi-major axis `a`)**, a **dark medial RPE/retina half-ellipse** (`b_rpe ≈ 0.62a`) facing the head, and a slimmer **transparent lateral cornea dome + visible spherical lens** (`b_cor ≈ 0.36a`). Each eye is calibrated to locate its socket pivot and oriented resting iris/pupil chord, tracking the iris-chord midpoint `(cx, cy)` (`semi_major_px = a`, `semi_minor_px = b_rpe`), the **anterior (nasal) RPE corner** `(ant_x, ant_y)`, and the **posterior (temporal) RPE corner** `(post_x, post_y)`, with the outward optical/gaze axis pointing perpendicular to `A — P` through the lens and transparent cornea. Tracking the rotating eye sector (`|theta| <= 135°` centered laterally) in polar coordinates prevents static medial cranium textures from shrinking eye rotation toward `0°`.
- **Where accuracy matters most:**
  - Exact localization of both eyeballs during calibration (unaffected by one-sided shadow streaks, dark edge vignettes, bottom agarose glare, or wider pectoral fins/shoulders).
  - Uninterrupted 3-DOF rigid head tracking and automatic global re-locking after white sync flashes and violent struggle/blur episodes.
  - Zero-shrinkage sub-degree bilateral eye rotation tracking across both soft-focus low-contrast eyes and crisp high-magnification eyes.
  - Strict non-interpolation (`NaN`) of synchronization flashes and severe struggle/motion-blur frames.

## 2. Development Videos & Companion Files
- **Folder path:** `zfish_adult/`
- **Raw input rule (CRITICAL):** Work strictly from the raw `.avi` files in each folder. Ignore all companion `.mp4` files, `*_rendered.mp4` overlays, `.tif` stacks, DeepLabCut (`*DLC*`) outputs, and `*predictions*` / `*.analysis.csv` files (some `.mp4` videos contain baked-in tracking dots or prior tracking overlays).
- **Development videos & edge cases covered:**
  - `zfish_adult/Example1 could not tracked/Fish1_2026-09-24_0000.avi`: `1112×858`, `10.0 fps`, `1000` frames (`100.0 s`), `ffv1` monochrome (`BGR_diff = 0`). High/medium magnification (`IOD ≈ 400–430 px`, initial heading `≈ +90°`), soft optical focus, strong left-to-right illumination gradient (dark left `~85` vs. bright right `~225`), thin horizontal left shadow streak near `y ≈ 540`, prominent snout barbels, 3 white sync flashes (`frames 144–146`, `545–547`, `947–949`) plus a rolling-shutter partial flash on `frame 143` (bottom `~12%` saturated white), 2 violent struggle/blur episodes (`~556–568`, `~962–972`), and large post-struggle head translation (`~130+ px` right) + yaw shift.
  - `zfish_adult/Example2 tracked/Fish1_2026-10-15_0000.avi`: `1260×937`, `10.0 fps`, `1000` frames (`100.0 s`), `MJPG` monochrome. Medium magnification (`IOD ≈ 300–330 px`, initial heading `≈ +78°`, tilted `~12°` CW), dark vignette/wall on the far left (`x < 200`), bright white agarose specular glare along the bottom edge, rhythmic opercular/gill breathing behind the eyes, 3 white sync flashes (`frames 106–108`, `508–510`, `910–912`), and 1 violent struggle/blur episode (`~516–536`) followed by a `~120+ px` shift and `~15°` CW head tilt.
  - `zfish_adult/Example3 tracked/Fish1_2026-10-21_0000.avi`: `1625×1692`, `10.0 fps`, `1000` frames (`100.0 s`), `MJPG` monochrome. High magnification (`IOD ≈ 480–520 px`, initial heading `≈ +74°`), crisp dark eyecups with bright curved dorsal scleral/corneal arcs and lateral protruding translucent lenses, bright agarose glare at bottom-left, 3 white sync flashes (`frames 135–137`, `537–539`, `939–941`), and 2 struggle/blur episodes (`~355–358`, `~384–408`) followed by a `~25°` CW head tilt that gradually relaxes.
- **What varies across future recordings (must auto-adapt):** Camera magnification (`IOD` varying by `2×+`), fish/head position and orientation within the frame, optical focus sharpness, asymmetric background illumination gradients and edge vignettes, bottom agarose glare, and transient or sustained post-struggle head translations/rotations.

## 3. Target(s) to Track
- **Anatomical head frame:**
  - `head` inter-ocular midpoint `(head_x_px, head_y_px)`, forward anatomical axis `head_angle_deg` pointing from the embedded trunk through the inter-ocular midpoint toward the snout, and calibrated inter-ocular distance `iod_px` (`IOD`) serving as an automatic magnification-invariant ruler.
- **Bilateral eyes (`left_eye`, `right_eye`):**
  - Anatomically defined in dorsal view relative to the per-frame symmetry-refined forward heading vector `(cos θ, sin θ)` in `(+X right, +Y up)` dorsal world coordinates: `left_eye` has positive projection onto `(-sin θ, cos θ)` (the left side of the fish when looking forward along its snout, i.e., image-left when facing up); `right_eye` is on the opposite side.
  - For each asymmetric eye (`semi_major_px = a` along `A — P`, `semi_minor_px = b_rpe ≈ 0.62 * a` for medial RPE, lateral cornea dome `b_cor ≈ 0.36 * a`), track iris-chord center `(cx, cy)`, anterior (nasal) RPE corner `(ant_x, ant_y)`, posterior (temporal) RPE corner `(post_x, post_y)` along the rotating iris/pupil plane, eyeball radii `(semi_major_px, semi_minor_px)`, anatomical optical-axis / iris-plane angle relative to the per-frame `head_angle_deg` (`0°` = iris plane parallel to head axis / gaze straight lateral; `+` = CCW / leftward gaze in dorsal world view, `-` = CW / rightward gaze), baseline-centered relative angle (`*_rel_deg`), angular velocity (`*_vel_deg_s`), and polar-sector rotational correlation score (`*_corr`).
- **Derived binocular readouts:**
  - `conjugate_eye_angle_deg = 0.5 * (left_eye_rel_deg + right_eye_rel_deg)`
  - `eye_vergence_deg = right_eye_rel_deg - left_eye_rel_deg` (positive = nasal convergence)
- **Motion constraints:**
  - Trunk is restrained in agarose so the fish cannot swim out of the chamber, but the unembedded head can drift smoothly or jump abruptly in translation and yaw during/after struggles.
  - Eyes rotate smoothly around their socket pivots during optokinetic pursuit and jump rapidly during fast reset saccades (`<= 46°` from baseline).
  - No tail tracking is required (only the head and anterior trunk are within the camera field of view).

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Overhead brightfield/transilluminated macro camera (`10 fps` in development set) with negligible distortion; no arena walls or fixed spatial calibration ruler across rigs because camera position and magnification vary between sessions.
- **Spatial calibration & scale:** Report spatial coordinates in raw image pixels (`px`) alongside per-video calibrated `iod_px`.
- **Coordinate system:**
  - Image pixel coordinates: origin `(0, 0)` at top-left, `+X` right, `+Y` down.
  - Angular / kinematic convention (dorsal world view, `+X` right, `+Y` up): `0°` = `+X`, `+90°` = `+Y` (CCW). Both `head_angle_deg` and eye rotation angles follow this right-handed dorsal world convention (`+` = CCW / leftward, `-` = CW / rightward), with eye angles expressed relative to the per-frame `head_angle_deg`.

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Transilluminated monochrome grayscale (`10 fps`), often exhibiting strong lateral or radial spotlight illumination gradients and dark edge vignettes.
- **Expected lighting / stimulus events:**
  - Periodic full-frame white synchronization flashes (`mean_gray > max(230, med + 60)` or `>= 65%` pixels `>= 245`), typically 3 flashes per `100 s` session (~40 s apart), plus occasional rolling-shutter partial flashes on an immediately adjacent frame (`±1` frame with top or bottom `1/12` band saturated white), segmenting `PRE_FLASH`, `EPOCH_1`, `EPOCH_2`, ..., `POST_FLASH`, and `FLASH` epochs.
- **Known distractors to ignore ("do NOT track"):**
  - Dark left/corner vignetting or holder shadows (e.g., `x < 200` in Example 2; thin horizontal left shadow streak near `y ≈ 540` in Example 1).
  - Bright white agarose specular glare along the bottom edge (Examples 2 & 3).
  - Snout barbels/whiskers extending anteriorly in front of the mouth.
  - Rhythmic opercular/gill breathing flares posterior to the eyes.
  - Wider pectoral fins / anterior trunk shoulders near the bottom edge.

## 6. Absence, Occlusion & Edge Cases
- **White synchronization flashes (`flash`):** Do NOT interpolate across full or adjacent rolling-shutter partial flashes — detect automatically (`sync_flash = ON`), flag `head_tracking_state = flash`, `eye_tracking_state = flash`, and `tracking_state = flash`, and output `NaN` for all pose, coordinate, angle, and velocity columns.
- **Violent thrashing / motion blur (`struggle`):** Automatically detect severe struggle/motion-blur frames via low rigid head ECC correlation (`head_corr < 0.56`) or combined high frame-diff spike + head pose instability, flag as `struggle`, output `NaN` (no interpolation), and trigger global multi-angle FFT head re-locking on the immediately following settled frame.
- **Low-confidence / occluded eyes:** Output `NaN` and `eye_tracking_state = occluded` if rotational match correlation drops below `0.55`; mark `low_conf` if `min(left_eye_corr, right_eye_corr)` is between `0.55` and `0.75`; otherwise `visible`.

## 7. Required Outputs
All outputs are written alongside each input `.avi` (or to `--output-dir`), never modifying raw `.avi` files:

1. **Data CSV (`<stem>_tracked.csv`):**
   - One row per video frame with columns:
     - `frame`, `time_s`, `sync_flash` (`OFF` / `ON`), `stim_epoch` (`PRE_FLASH` / `FLASH` / `EPOCH_1` / `EPOCH_2` / ... / `POST_FLASH` / `SESSION`)
     - `iod_px`, `head_x_px`, `head_y_px`, `head_angle_deg`, `head_dx_px`, `head_dy_px`, `head_dtheta_deg`, `head_corr`
     - `left_eye_x_px`, `left_eye_y_px`, `left_eye_ant_x_px`, `left_eye_ant_y_px`, `left_eye_post_x_px`, `left_eye_post_y_px`, `left_eye_semi_major_px`, `left_eye_semi_minor_px`, `left_eye_angle_deg`, `left_eye_rel_deg`, `left_eye_vel_deg_s`, `left_eye_corr`
     - `right_eye_x_px`, `right_eye_y_px`, `right_eye_ant_x_px`, `right_eye_ant_y_px`, `right_eye_post_x_px`, `right_eye_post_y_px`, `right_eye_semi_major_px`, `right_eye_semi_minor_px`, `right_eye_angle_deg`, `right_eye_rel_deg`, `right_eye_vel_deg_s`, `right_eye_corr`
     - `conjugate_eye_angle_deg`, `eye_vergence_deg`
     - `head_tracking_state` (`visible` / `struggle` / `flash`), `eye_tracking_state` (`visible` / `low_conf` / `occluded` / `struggle` / `flash`), `tracking_state` (`visible` / `low_conf` / `occluded` / `struggle` / `flash`)
2. **Verification Movie (`<stem>_tracked.mp4`):**
   - Dual side-by-side layout:
     - **Left panel:** Raw video frame with head-centered ROI box, symmetry-refined forward head-axis arrow, `left_eye` (cyan) and `right_eye` (magenta) thick medial dark-RPE half-ellipses, thin lateral transparent cornea domes, rotating iris/pupil chords (`A — P`) with anterior dot, outward green lens/cornea optical gaze arrows, and head-motion trail.
     - **Right panel:** Head-stabilized zoomed eye-pair view (aligned upright to the per-frame head axis) showing the thin lateral cornea dome (`b_cor ≈ 0.36a`), thick medial dark-RPE half-ellipse (`b_rpe ≈ 0.62a`), rotating iris/pupil chord (`A — P`) with anterior RPE corner (filled white-core dot) and posterior RPE corner (open circle), outward green optical/gaze arrow pointing through the spherical lens and transparent cornea, and live relative angle annotations.
     - **Bottom HUD bar:** Frame, `time_s`, `sync_flash`/`stim_epoch`, `head_dtheta_deg`/`head_corr`, `L_eye` & `R_eye` relative angles, `conjugate`/`vergence`, `IOD`, and `tracking_state`.
3. **Lightweight QC Outputs (in `<output-dir>/_tracking_cache/`):**
   - `<stem>_cal_overlay.png`: Quiet reference frame with segmented silhouette, symmetry-refined head axis, oriented resting iris chords, medial dark-RPE half-ellipses, lateral cornea domes, and IOD ruler alongside the head-stabilized median image and head-stabilized eye-motion (`p95 - p05`) heatmap.
   - `<stem>_spotcheck.png`: `4×3` diagnostic grid (raw view + head-stabilized eye inset) sampling start, pre-flash, sync flash, struggle/blur, post-struggle re-lock, peak CCW/CW eye rotations, max saccade, max head tilt, mid-session, late OKR, and end.
   - `<stem>_trace_qc.png`: Multi-panel session QC trace plotting `left_eye_rel_deg` & `right_eye_rel_deg`, `conjugate_eye_angle_deg` & `eye_vergence_deg`, head pose `(head_dx_px, head_dy_px, head_dtheta_deg)`, and `head_corr` / `left_eye_corr` / `right_eye_corr` (with gold flash bands and red struggle bands).

## 8. Development Process & Technical Constraints
- **Inspect first:** Visually inspect sample frames across start, middle, flash events, struggle episodes, peak eye rotations, and end of all 3 `.avi` development videos before finalizing thresholds.
- **Self-verify before handing back:** Run the script on all 3 development `.avi` files, visually inspect all generated `_cal_overlay.png`, `_spotcheck.png`, and `_trace_qc.png` outputs, and verify quantitative QC metrics (flash/struggle detection accuracy, head ECC correlation and post-struggle recovery, eye correlation stability, zero shrinkage on peak CCW/CW rotations, conjugate correlation, and quiet jitter). Fix any failure in general logic and re-run all 3 videos to confirm zero regressions.
- **Runtime requirements:** Standalone local CPU Python script (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`) with **no LLM or API calls at runtime**. Support CLI flags `--gui`, `--no-gui`, `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, and `--video-fps`. Save outputs alongside inputs (or to `--output-dir`), prefer `.avi` when scanning folders, ignore companion `.mp4`/`*_rendered.*`/`*DLC*`/`*predictions*` files, and never modify or delete raw input videos.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI (`ZfishAdultTrackerGUI`, lazily imported so headless `--no-gui` CLI runs and worker processes never load Tk). Launch the GUI automatically when invoked with no input paths or with `--gui`. Provide `Add Videos...`, `Add Folder...` (preferring `.avi` and skipping `*_tracked.*`, `*_rendered.*`, `*DLC*`, `*predictions*`, and `_tracking_cache/`), `Remove Selected`, `Clear`, output/cache folder selectors, option toggles (`Verification video`, `Skip existing`, `Calibrate only`, `Re-render from CSV`, `Workers`, `Video stride`), and subprocess execution with live streamed logs, progress bar, and a `Stop` button.
- **Summary for my review:** Report per-video quantitative QC metrics, clickable `file://` links to all outputs, and specific timestamps/frames (including struggle recoveries and peak rotations) for visual inspection.
