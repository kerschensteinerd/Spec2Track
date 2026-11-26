# Spec2Track Assay Specification Scaffold

Copy the template below into a new assay folder (e.g., `assays/<species>/<your_assay>/spec.md`), fill in the `[bracketed]` fields, and remove any `(Optional)` bullets that do not apply. It works for either a single representative video or a multi-video development set spanning different animals, lighting conditions, or camera rigs (e.g., H-box, open field, pupil tracking, pole descent, or looming assays).

---

## Specification Template (Copy & Fill)

````markdown
# Spec2Track Assay Specification

## 1. Goal & Primary Biological Readout
- **Assay / behavior:** [e.g., H-box dark/light foraging | Open-field spotlight avoidance | Head-fixed pupil tracking | Pole descent visual cliff | Looming escape]
- **Primary downstream measurement:** [e.g., Time spent in refuge/corridor/feeding zone during Light ON vs. OFF; pupil diameter over time aligned to stimuli; depth-indexed angular choice relative to shallow quadrant]
- **Where accuracy matters most:** [e.g., Zone/doorway/spotlight boundaries and light-transition timing; accurate blink rejection and unbiased pupil diameter across dim/bright states]

## 2. Development Videos & Companion Files
- **Folder / file paths:** [Path(s) to 1 or more development videos]
- **What each video covers (conditions / edge cases):**
  - `[video_1]`: [e.g., standard session with Dark/Light cycles, animal A]
  - `[video_2]`: [e.g., strong wall glare / different animal / slightly shifted camera / all-dark control]
  - *(Add more as needed, or note "single video")*
- **Preprocessing / sidecar files (Optional):** [e.g., "Videos are consecutive chunks—concatenate first"; "Use `FrameTimestamps.csv` / `LightEventLog.csv` if present"; "Ignore `cropped/` subfolders"]
- **What varies across future recordings (must auto-adapt):** [e.g., camera shifts up to ±30 px, spotlight position, lighting drift, animal size/coat, frame rate; or "fixed crop and rig"]

## 3. Target(s) to Track
- **Target definition(s):** [e.g., Single mouse—report torso center (midpoint of trunk, excluding head/tail) | Predator mouse (torso + head/nose) + cricket prey | Pupil ellipse (center, major/minor axes, equivalent diameter, area)]
- **Appearance & approximate size:** [e.g., Dark mouse (~8 × 3 cm) on light gray floor; dark pupil (~0.4–2.5 mm) inside ~3 mm eye]
- **Motion constraints:** [e.g., Continuous motion, cannot teleport across walls, stays within arena interior]

## 4. Arena / Scene Geometry & Camera
- **Camera viewpoint & lens:** [e.g., Overhead wide-angle lens (barrel distortion present) | Side/close-up macro camera (minimal distortion)]
- **Spatial calibration & scale:**
  - *If arena:* [Dimensions of floor and all zones in cm, wall height in cm, approximate target height above floor (e.g., 1.5 cm), and any fixed landmarks (e.g., feeder on right wall, shelter location)]
  - *If no arena (e.g., pupil):* [Known scale (`mm/px` or approximate reference feature size like eye diameter ~3 mm), OR specify "report in pixels / normalized units"]
- **Coordinate system (if positional):** [Origin `(0, 0)` and axis directions, e.g., lower-left interior floor corner = `(0, 0)` cm, `+X` right, `+Y` up]

## 5. Lighting, Stimuli & Known Artifacts
- **Base illumination:** [e.g., Infrared (IR) grayscale | Ambient room light (RGB) | Red room light (RGB)]
- **Expected lighting / stimulus changes during video:** [e.g., Visible light turns ON in corridor/feeding zone or lower-right spotlight for ~20 min blocks; gradual brightness drift; brief visual flashes; or "constant illumination"]
- **Known distractors to ignore ("do NOT track"):** [e.g., Glossy wall reflections, specular glare, corneal IR glint inside pupil, whiskers/eyelids, tether/cable, shadows, experimenter's hand at start/end]

## 6. Absence, Occlusion & Edge Cases
- **Animal absence (Optional):** [e.g., Mouse is introduced ~1–2 min after video starts; mark `not_present` with blank/`NaN` coordinates]
- **Occlusion / blinks:** [Choose one: "Smoothly infer position using surrounding frames and arena geometry, and label `occluded`" OR "Do NOT interpolate—flag as `blink`/`occluded` and output `NaN`"]

## 7. Required Outputs
1. **Verification movie (`<stem>_tracked.mp4`):**
   - Layout: [Side-by-side (raw left, schematic right) | Above-below (raw top, schematic bottom) | Direct overlay on raw video (e.g., fitted pupil ellipse + excluded glint)]
   - Visuals: [e.g., Distortion-corrected schematic with zone boundaries, target marker (green dot / ellipse), ~2–3 s fading trail, HUD showing frame, time, coordinates/metric, stimulus state, and tracking state]
2. **Data CSV (`<stem>_tracked.csv`):**
   - Required columns: `frame`, `time_s`, [e.g., `x_cm`, `y_cm` OR `pupil_x_px`, `pupil_y_px`, `pupil_diam_px`], `tracking_state` (`visible` / `occluded` / `blink` / `not_present`), [e.g., `zone`, `visible_light` (`ON`/`OFF`)]
3. **Lightweight QC outputs (in `_tracking_cache/`):**
   - Calibration/ROI overlay image (`_cal_overlay.png`)
   - Multi-frame spot-check grid (`_spotcheck.png`) sampling normal frames, lighting transitions, edge/boundary frames, occlusions/blinks, and the largest frame-to-frame jumps

## 8. Development Process & Technical Constraints
- **Inspect first:** Before finalizing the design, extract and visually inspect sample frames from **all** provided development videos (across start/middle/end and every lighting state). Report any discrepancies with the description above.
- **Self-verify before handing back:** Run the script on all development videos, inspect the generated `_cal_overlay.png` and `_spotcheck.png` images with your vision capability, and check full-session quantitative metrics (calibration RMSE, missing/occluded fraction, step-size jump counts, detected light/stimulus block durations). Fix clear failures and verify fixes do not regress other development videos.
- **Runtime requirements:** Produce a standalone, reproducible local CPU Python script (e.g., OpenCV, NumPy, SciPy, Pandas) with **no LLM or API calls at runtime**. Support running on either a single video or a folder of videos via CLI (include `--no-video`, `--calibrate-only`, `--skip-existing`, `--workers`, `--gui`, and `--no-gui` flags where appropriate), save outputs alongside inputs (or to `--output-dir`), and never modify or delete raw input videos.
- **Graphical user interface (GUI):** Include a self-contained, cross-platform `tkinter`/`ttk` GUI embedded in the script (using lazy `tkinter` imports so headless `--no-gui` CLI runs and worker processes never load Tk). Launch the GUI automatically when invoked with no input arguments or with `--gui` (while passing paths runs directly in CLI mode and `--no-gui` disables GUI launch). Provide multi-file (`Add Videos...` / `Add Files...`) and folder (`Add Folder...`, skipping `*_tracked.*` and `_tracking_cache/`) selectors with deduplicated queue management (`Remove Selected`, `Clear`), controls for key options (output folder, verification video toggle, `--skip-existing`, `--workers`), and subprocess execution with live streamed logs, a progress bar, and a `Stop` button that cleanly terminates the run.
- **Summary for my review:** Report the quantitative QC metrics per video and point me to specific timestamps/frames (including any borderline or uncertain cases) that I should visually inspect.
````

---

## Follow-Up Feedback Mini-Template (For Iteration Turns)

When reviewing rendered overlays or `_spotcheck.png` grids, timestamped feedback helps avoid regressions while fixing edge cases:

```markdown
In `[video_name]` around `[MM:SS–MM:SS]` (or frame `[N]`), the tracker [describe failure, e.g., jumps to a reflection on the right wall / misses a blink / misplaces the spotlight edge]. Please inspect those frames, fix the underlying logic (not a frame-specific hack), re-run on all development videos, and show me before/after spot-checks of the failing frames plus `[MM:SS–MM:SS]` in `[regression_video]` to confirm nothing regressed.
```

---

## Key Details That Improve Generalization

- **Multi-video condition manifest:** Labeling what each development video tests (e.g., wall glare, different coat color, shifted camera, all-dark control) prevents overfitting thresholds to a single clip.
- **Fixed vs. auto-calibrating parameters:** Separating rigid constants (arena dimensions, target height above floor) from session-varying parameters (camera crop/shift, spotlight location, brightness drift) lets the script adapt automatically to new recordings.
- **Explicit distractors:** Calling out reflections, specular glare, corneal IR glints, whiskers, or tethers up front guides masking and outlier rejection before the first implementation.
- **Occlusion vs. blink policy:** Explicitly stating whether unseen targets should be smoothly inferred (`occluded`) or flagged as missing (`blink` / `not_present` with `NaN`) prevents inappropriate interpolation.
- **Built-in self-QC & regression checks:** Requiring `_cal_overlay.png`, `_spotcheck.png`, full-session jump/RMSE metrics, and cross-video regression testing catches subtle calibration and boundary bugs before handoff.
