# Head-Fixed IR Pupil Tracking (`assays/mice/pupil/`)

Standalone CPU ellipse tracker, blink detector, and stimulus brightness extractor (`track_pupil.py`) for close-up infrared (IR) head-fixed rodent pupil recordings across varying camera angles, left/right eyes, and contrast levels.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_pupil.py`](track_pupil.py)

---

## Example Outputs

### Fitted Pupil Ellipse & Excluded Corneal Glint Overlay
![Pupil Tracking Frame](../../../docs/images/pupil_example.png)

### Full-Session Pupil Diameter, Blink Flags & Stimulus Trace
![Pupil Trace QC](../../../docs/images/pupil_trace_qc.png)

### Automated 16-Frame Spot-Check Grid (`_spotcheck.png`)
![Pupil Spotcheck Grid](../../../docs/images/pupil_spotcheck.png)

---

## Technical Mechanisms

- **Auto-adapting eye ROI & viewpoint invariance:** Automatically localizes the eye opening across left/right eyes and shifting macro camera angles without hardcoded pixel boxes.
- **Glint-excluded ellipse fitting:** Detects and masks bright corneal IR reflections inside the pupil so glints do not bias ellipse geometry or equivalent pupil diameter (`2 * sqrt(major * minor / 4)`).
- **Strict non-interpolated blink rejection:** Blinks and eyelid closures are explicitly classified as `blink` with `NaN` in all geometric columns—preventing artificial interpolation across unobservable intervals.
- **Brightness-based stimulus extraction:** Samples background patch intensity (`bg_brightness`, `stim_brightness_delta`) to reconstruct `visible_light` (`ON`/`OFF`) steps directly from the video.
- **Rich QC bundle:** Writes `_cal_overlay.png`, `_spotcheck.png` (normal frames, light transitions, min/max diameter, blinks, top frame-to-frame jumps), and `_trace_qc.png` into `_tracking_cache/`.

---

## Usage

### Interactive GUI
```bash
python assays/mice/pupil/track_pupil.py
```

### Headless CLI
```bash
# Track a single pupil video
python assays/mice/pupil/track_pupil.py path/to/pupil_video.mp4

# Batch-process a folder with 2 workers, skipping completed videos
python assays/mice/pupil/track_pupil.py path/to/pupil_folder --workers 2 --skip-existing

# Export CSV + QC plots only (skip _tracked.mp4 rendering)
python assays/mice/pupil/track_pupil.py path/to/pupil_folder --no-video --workers 2
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds |
| `pupil_x_px`, `pupil_y_px` | Fitted pupil center in pixels (`NaN` during `blink`) |
| `pupil_diam_px` | Equivalent pupil diameter in pixels (`NaN` during `blink`) |
| `tracking_state` | `"visible"` or `"blink"` |
| `visible_light` | `"ON"` or `"OFF"` |
| `pupil_major_px`, `pupil_minor_px` | Ellipse major and minor axis lengths in pixels |
| `pupil_angle_deg` | Ellipse orientation in degrees |
| `pupil_area_px` | Fitted ellipse area in pixels² |
| `fit_rmse_px` | Boundary fit residual RMSE in pixels |
| `bg_brightness`, `stim_brightness_delta` | Background patch intensity and baseline-subtracted stimulus trace |
