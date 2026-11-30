# Spec2Track Assay Specification: Larval Zebrafish Rheotaxis

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** Free-swimming larval zebrafish rheotaxis in a rectangular flow chamber (static baseline followed by unidirectional top-to-bottom laminar water flow).
- **Primary downstream measurement:**
  - **Rheotactic orientation:** Body heading relative to the oncoming upstream flow direction (`heading_rel_flow_deg`, where `0°` is directly upstream facing `+Y`, top of arena) across static vs. flow epochs.
  - **Locomotor & bout kinematics:** Head position `(head_x_mm, head_y_mm)` and instantaneous swim speed (`head_speed_mm_s`), capturing discrete `500 fps` burst-and-glide swim bouts and station-holding / drift during flow.
  - **Tail beat kinematics:** Bilaterally symmetric eye coordinates (`left_eye`, `right_eye`), head midpoint (`head`), and 9 equal-arclength midline points along the tail (`tail_0..tail_8`) sufficient to quantify tail beat frequency, tail-tip bend amplitude (`tail_tip_angle_deg`), and signed body/tail curvature (`tail_mean_curvature_rad_mm`, `tail_max_curvature_rad_mm`).
- **Where accuracy matters most:**
  - Uninterrupted high-frequency (`500 fps`) eye-pair + head tracking through the flow-onset meniscus wave (`~10.1–11.2 s`), vertical depth-of-field defocus, and swimming close to the acrylic side walls and woven front/back mesh screens.
  - Accurate eye handedness (`left_eye` vs `right_eye` consistency) and clean distal tail midline curvature even when tail contrast fades at high bend angles or near the mesh.

## 2. Development Videos & Companion Files
- **Folder path:** `zfish_rheotaxis/`
- **Companion description file:** `Video_description.docx` ("These videos are of larval zebrafish (~3-4 mm long) in an open arena for 20 sec. The first 10 sec are static water, and in the next 10 sec, water flow occurs from top to bottom of screen. The keypoints that should be tracked are the eyes, the head, and enough points along the tail to ensure analysis of tail movement frequency, amplitude, and curvature (probably 6-10 points). Key parameters: Frame rate = 500 fps; Image dimensions: 0.0313253 mm/pixel").
- **Development vs. Held-Out Split (CRITICAL):**
  - `HuC_Hoxcre_1xHaloBlank__260930_f3_1.avi` *(Development 1)*: `1280×1024`, `500.0 fps`, `9998` frames (`~20.0 s`); tests swimming along the bottom mesh (`y ~ 920–970 px`), left/right wall proximity (`x ~ 135–970 px`), corner resting, and strong wall meniscus transients at flow onset (`~10.1–11.0 s`).
  - `HuC_Hoxcre_1xHaloBlank__260930_f12_2.avi` *(Development 2)*: `1280×1024`, `500.0 fps`, `9998` frames (`~20.0 s`); tests open-arena spontaneous and rheotactic bouts, rapid C-start turns, vertical depth-of-field defocus (mild eye-pair blurring), and bottom-mesh contact near end of trial.
  - `HuC_Hoxcre_1xHaloDART__260930_f8_3.avi` *(Development 3)*: `1280×1024`, `500.0 fps`, `9998` frames (`~20.0 s`); tests dwelling/swimming tightly against top mesh (`y ~ 17–70 px`), left wall during strong meniscus stripe artifacts (`~10.2–10.8 s`), right wall (`x ~ 988 px`), bottom mesh (`y ~ 972 px`), and a small floating circular bubble/debris distractor (`~16 s`).
  - `HuC_Hoxcre_1xHaloDART__260930_f18_4.avi`, `HuC_Hoxcre_1xHaloBlank__260930_f10_2.avi`, `HuC_Hoxcre_1xHaloBlank__260930_f11_1.avi`, `HuC_Hoxcre_1xHaloBlank__260930_f2_4.avi` *(Additional evaluation cohort `zfish_rheotaxis_4..7`)*: Test shifted chamber wall positions, prolonged bottom-mesh corner resting (`>50%` of an epoch), tight top-mesh wall hugging, and partial/complete top- and bottom-border FOV exits.
- **What varies across future recordings (must auto-adapt):** Small lateral/vertical shifts in chamber wall and mesh positions within the `1280×1024` frame, vignette/background brightness differences, water-flow meniscus timing/intensity around `t = 10 s`, prolonged stationary resting during a `10 s` epoch, top/bottom woven-mesh flutter under flow, partial/complete top- or bottom-edge FOV exits, larval size (`~3–4 mm`) and vertical Z focus sharpness, and stationary background specks/debris.

## 3. Target(s) to Track
- **Target definition:** Single larval zebrafish (`~3–4 mm` total length, `~95–130 px` long at `0.0313253 mm/px`).
  - **`left_eye`, `right_eye`:** Dark, densely pigmented oval eyes separated by `~10–14 px` (`~0.31–0.44 mm`) center-to-center. Handedness is defined anatomically in dorsal view relative to the forward heading unit vector `(cos θ, sin θ)` in `(+X right, +Y up)` world coordinates: the eye with positive projection onto `(-sin θ, cos θ)` is `left_eye`; the opposite is `right_eye`.
  - **`head`:** Inter-ocular midpoint `(head_x_mm, head_y_mm)` with forward anatomical `heading_deg` oriented from swim bladder/trunk through the inter-ocular midpoint.
  - **9 equal-arclength tail keypoints (`tail_0 .. tail_8`):** Starting at `tail_0` (anterior trunk / tail base just posterior to the swim bladder, `~0.44 mm` behind `head`) and ending at `tail_8` (distal tail tip), uniformly spaced by arclength along the traced midline.
- **Appearance & contrast:** Dark eyes and semi-translucent dark midline against a lighter gray transilluminated chamber floor (`bg ~ 105–145` gray levels inside interior, tapering near dark side walls and over textured woven mesh at top/bottom). Contrast attenuates smoothly toward the thin distal tail tip.
- **Motion constraints:** Continuous `500 fps` (`2 ms/frame`) kinematics inside the physical flow chamber; head displacement between consecutive frames stays well below `1.0 mm/frame` (`~32 px/frame`) even during peak escape bursts, and the larva cannot teleport across acrylic walls or snap to mirror reflections.

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** Overhead high-speed monochrome camera (`1280×1024`, `500.0 fps`), rectilinear macro optics (negligible lens barrel distortion).
- **Spatial calibration & scale:** Fixed known scale **`0.0313253 mm/pixel`** (`31.9231 px/mm`). Full sensor spans `40.096 × 32.077 mm`.
- **Flow chamber geometry:** Rectangular microfluidic/behavioral chamber (`~29 mm` wide interior between vertical left/right acrylic walls, bounded top and bottom by horizontal woven mesh screens). Exact `chamber_x_left` and `chamber_x_right` inner acrylic walls (detected from the outer acrylic wall edge and the static-vs-flow refraction boundary, with a soft wall-margin and reflection filter for locked wall-hugging fish) and `mesh_y_top` / `mesh_y_bot` screens are automatically calibrated per video and verified in `_cal_overlay.png`.
- **Coordinate system:** World origin `(0, 0) mm` at bottom-left of image frame with `+X` right and `+Y` up:
  - `x_mm = x_px * 0.0313253`
  - `y_mm = (height_px - 1 - y_px) * 0.0313253`
  - Angles: `0°` = `+X` (right), `+90°` = `+Y` (up, directly upstream against flow), `-90°` = `-Y` (downstream with flow). `heading_rel_flow_deg = wrap_pm180(heading_deg - 90.0)`.

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** Transilluminated monochrome (`BGR_diff = 0`). Mild horizontal and corner vignetting across the chamber floor.
- **Stimulus / flow timing:**
  - `t < 10.0 s` (`frame < 5000`): Static water (`water_flow = OFF`).
  - `t >= 10.0 s` (`frame >= 5000`): Laminar water flow from top to bottom (`+Y` to `-Y`, `water_flow = ON`), accompanied at `~10.1–11.2 s` by a transient optical meniscus wave shifting illumination along the left and right acrylic walls.
- **Known distractors to ignore ("do NOT track"):**
  - Mirror reflections of the larva visible outside the inner faces of the left/right acrylic walls (`x < chamber_x_left` or `x > chamber_x_right`).
  - Vertical optical meniscus stripes appearing along the inner acrylic walls during flow onset (`~10.1–11.2 s`).
  - Stationary dust specks/spots on the chamber floor (removed by dual static/flow percentile background subtraction).
  - Transient floating bubbles or particulate debris in the water (e.g., `~16 s` in `f8_3`) lacking bilateral eye-pair + trunk structure and trajectory continuity.
  - Top/bottom woven mesh grid texture—including vibrating/fluttering mesh knots under water flow—when the larva swims near, onto, or exits across the mesh border; repair compact fish-sized dark depressions absorbed into static or flow percentile backgrounds when a larva remains motionless for `> 50%` of an epoch.

## 6. Absence, Occlusion & Edge Cases
- **Boundary exit (`not_present`):** When flow or upstream/downstream swimming carries the larva past the top (`y < mesh_y_top` / `y <= 0`) or bottom (`y >= height`) woven-mesh / camera-frame borders so the fish leaves the field of view, transition cleanly to `not_present` across `head_tracking_state`, `tail_tracking_state`, and `tracking_state` with `NaN` coordinates and omitted video overlays—never flipping body heading 180° on partial border disappearance, never pinning markers to empty vibrating mesh knots, and re-acquiring cleanly when the larva re-enters the chamber.
- **Head/eye occlusion & defocus:** When vertical defocus briefly blurs the two eyes together or dark corner/mesh overlap obscures one or both eyes *inside* the chamber, smoothly infer head and symmetric eye positions from neighboring frames and local dark trunk cues without jumping to reflections, walls, or bubbles, and label `head_tracking_state = occluded` (otherwise `visible`).
- **Temporal continuity & level-plane containment (500 fps):** At 500 Hz (2 ms per frame), heading and tail posture cannot flip instantaneously between consecutive frames. Furthermore, the larva swims in a shallow horizontal focal plane above the top/bottom woven netting, so tail tracing must stay inside the inner acrylic walls and respect temporal ego-centric continuity rather than climbing vertically onto wall meniscus stripes or deep netting weave.
- **Tail edge disappearance, shadows & estimation:** Inside the chamber, an in-frame tail cannot vanish due to occlusion (it can only exit at the camera image border). Only label `tail_tracking_state = not_present` when the entire larva is out of view or when ray-to-edge geometry places the tail `< 16 px` inside the frame edge. When the distal tail blends into wall/mesh shadows (`22–72%` traced) or briefly loses ridge signal inside the imaged frame, keep `partial` (completing distal wall/net shadows from the heading-aligned body frame when `< 65%` and cleanly inside the frame) or estimate the posture relative to the head in heading-aligned body coordinates (`tail_tracking_state = estimated`, with lateral-bend decay on long uncertain intervals and clean camera-edge clipping).

## 7. Required Outputs
All outputs are written alongside the input video (or to `--output-dir`), never modifying raw `.avi` files:

1. **Full-Rate Trajectory & Kinematics CSV (`<stem>_tracked.csv`):**
   - Contains **every frame** (`500 Hz`, `9,998` rows) with columns:
     - `frame`, `time_s`, `water_flow` (`OFF` / `ON`)
     - `head_x_mm`, `head_y_mm`, `head_speed_mm_s`, `heading_deg`, `heading_rel_flow_deg`
     - `left_eye_x_mm`, `left_eye_y_mm`, `right_eye_x_mm`, `right_eye_y_mm`, `inter_eye_dist_mm`
     - `tail_0_x_mm`, `tail_0_y_mm`, ..., `tail_8_x_mm`, `tail_8_y_mm` (9 equal-arclength midline keypoints, `tail_0` at tail base to `tail_8` at tail tip)
     - `tail_length_mm`, `tail_tip_angle_deg`, `tail_mean_curvature_rad_mm`, `tail_max_curvature_rad_mm`
     - `head_tracking_state` (`visible` / `occluded` / `not_present`), `tail_tracking_state` (`visible` / `partial` / `estimated` / `not_present`), `tracking_state` (`visible` / `partial` / `estimated` / `occluded` / `not_present`)
2. **Verification Movie (`<stem>_tracked.mp4`):**
   - Side-by-side layout:
     - **Left panel:** Full arena with calibrated inner acrylic walls (`green`), mesh lines (`cyan`), `0.75 s` fading head trail (amber during `water_flow = OFF`, cyan/blue during `water_flow = ON`), heading arrow, and tracked zoom crop rectangle.
     - **Right panel:** `2.0×` zoomed body-centered view (`270×270 px` = `8.46×8.46 mm` crop capturing head through complete tail tip) showing `left_eye` (cyan), `right_eye` (magenta), `head` (green), yellow forward heading arrow, smooth midline tail curve, and the 9 color-graded tail keypoints `tail_0..tail_8`.
     - **Bottom HUD bar:** Frame index, `time_s`, `water_flow`, head position/speed, `heading_rel_flow_deg`, `inter_eye_dist_mm`, `tail_tip_angle_deg`, `tail_max_curvature_rad_mm`, and tracking state.
   - Default rendering stride `--video-stride 4` (`125 Hz` sampled played at `50 fps` = `2.5×` slow motion, `2,500` output frames), configurable down to `--video-stride 1` (all `9,998` frames).
3. **Lightweight QC Outputs (in `<output-dir>/_tracking_cache/`):**
   - `<stem>_cal_overlay.png`: Static background with detected inner chamber walls and mesh lines plus `|bg_static - bg_flow|` meniscus heatmap.
   - `<stem>_spotcheck.png`: `4×3` zoomed larva spot-check grid covering start, static swim, flow-onset meniscus (`~10.3 s`), peak left/right tail bends, peak head speed, near-mesh/wall frames, largest frame-to-frame step, mid/late flow, and end.
   - `<stem>_trace_qc.png`: Multi-panel session trace summarizing `(head_x_mm, head_y_mm)`, `head_speed_mm_s` & `inter_eye_dist_mm`, `heading_rel_flow_deg`, and `tail_tip_angle_deg` / `tail_max_curvature_rad_mm` across the `0–20 s` static-to-flow transition.

## 8. Development Process & Technical Constraints
- **Inspect first:** Visually inspect sample frames across start, middle, flow onset (`~10.0–11.2 s`), swim bouts, and end of the 3 development videos (`f3_1`, `f12_2`, `f8_3`) before finalizing thresholds; never touch `f18_4` until development is complete.
- **Self-verify before handing back:** Run the finalized tracker on all 3 development videos, visually inspect all generated `_cal_overlay.png`, `_spotcheck.png`, `_trace_qc.png` images and rendered video frames, and audit full-session metrics (wall alignment, 100% left/right eye handedness invariance, max head step `< 1.5 mm`, inter-eye distance stability, tail length & curvature plausibility). Fix any failure mode in general logic and re-run all 3 development videos to confirm zero regressions.
- **Runtime requirements:** Standalone local CPU Python script (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`) with **no LLM or external API calls at runtime**. Support CLI flags `--gui`, `--no-gui`, `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, and `--video-fps`. Never modify or delete raw `.avi` files.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI (`ZfishRheotaxisTrackerGUI`, lazily imported so headless `--no-gui` CLI and worker processes never load Tk). Launch the GUI when invoked with no input paths or with `--gui`. Provide `Add Videos...`, `Add Folder...` (skipping `*_tracked.*` and `_tracking_cache/`), `Remove Selected`, `Clear`, output-dir selector, option toggles (`Verification video`, `Skip existing`, `Workers`, `Video stride`), and subprocess execution with live streamed logs, progress bar, and a `Stop` button.
- **Summary for review:** Report per-video quantitative QC metrics, clickable `file://` links to all outputs, and specific timestamps/frames (especially borderline near-wall, defocus, and flow-onset meniscus intervals) for visual inspection, confirming `HuC_Hoxcre_1xHaloDART__260930_f18_4.avi` remained untouched.
