# Mouse-Cricket Predation (`assays/mice/predation/`)

Standalone CPU tracker (`track_predation_mouse.py`) for overhead recordings of mouse-cricket predation in a `45 × 38 cm` arena across varying camera positions, crops, lens distortions, and reflective Perspex walls.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_predation_mouse.py`](track_predation_mouse.py)

---

## Example Outputs

### Side-by-Side Verification Frame (Raw Overlay + Rectified `45 × 38 cm` Schematic)
![Predation Verification Frame](../../../docs/images/predation_example.png)

### Perspective Floor Calibration & Rectified Warp (`_cal_overlay.png`)
![Predation Calibration Overlay](../../../docs/images/predation_cal_overlay.png)

---

## Arena & Technical Mechanisms

- **Physical geometry:** `45 cm` (`X`, left → right) × `38 cm` (`Y`, bottom → top) rectangular floor with origin `(0, 0) cm` at the lower-left interior floor corner (`Z = 1.5 cm` unprojection plane for mouse torso/head, `Z = 0.0 cm` for cricket).
- **`p95` background & auto-calibration:** Uses a 95th-percentile grayscale background (immune to stationary mice in short clips), masks out black-padded borders, locates all four floor seams via Sobel + 1D blackhat crease scoring and mouse occupancy bounds, and fits an 11-parameter 3D pinhole + radial distortion camera model (`scale ≈ 5.7–8.9 px/cm`, `RMSE ≈ 0.33–0.67 px` across crops).
- **Scale-invariant detection & reflection rejection:** Scales all morphological kernels, area bounds, and distance gates by calibrated `px/cm`; restricts cricket detection strictly inside `valid_floor_mask` with near-wall reflection filtering to ignore mirror images on glossy Perspex walls; combines background subtraction with 2-frame motion difference to capture fast aerial cricket jumps.
- **4-cue circular heading & head/nose tracking:** Solves continuous mouse torso trajectory via Viterbi DP, resolves 360° heading with a 72-bin circular Viterbi solver (combining PCA axis, protruding tail-root direction, pale-ear + taper cues, and velocity), and tracks forward snout/nose coordinates (`mouse_nose_x_cm`, `mouse_nose_y_cm`).
- **Jump-tolerant cricket Viterbi & occlusion semantics:** Uses a Huber-saturated jump transition model with `ABSENT` hysteresis and post-capture island pruning. When the cricket disappears near the mouse and reappears nearby (or remains captured), it is labeled `occluded_by_mouse` and assigned the mouse head/nose position (`mouse_nose_x_cm`, `mouse_nose_y_cm`); non-mouse-occluded gaps (e.g., mid-air / out-of-frame jumps) are linearly `interpolated`; leading absence or far exits are labeled `not_present`.

---

## Usage

### Interactive GUI
```bash
python assays/mice/predation/track_predation_mouse.py
```

### Headless CLI
```bash
# Track a single video or folder of videos
python assays/mice/predation/track_predation_mouse.py path/to/predation_videos --workers 3 --skip-existing

# Fast CSV + QC export without full _tracked.mp4 rendering
python assays/mice/predation/track_predation_mouse.py path/to/video.mp4 --no-video
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds |
| `mouse_x_cm`, `mouse_y_cm` | Distortion-corrected mouse torso center in cm (`Z = 1.5 cm`) |
| `mouse_nose_x_cm`, `mouse_nose_y_cm` | Mouse head/nose position in cm |
| `mouse_speed_cm_s` | Instantaneous mouse torso speed in cm/s |
| `mouse_heading_deg` | Mouse head-pointing direction in degrees `(-180, 180]` |
| `mouse_tracking_state` | `"visible"` or `"occluded"` |
| `cricket_x_cm`, `cricket_y_cm` | Cricket position in cm (`Z = 0 cm`; equals mouse head/nose during `occluded_by_mouse`) |
| `cricket_speed_cm_s` | Instantaneous cricket speed in cm/s |
| `cricket_tracking_state` | `"visible"`, `"occluded_by_mouse"`, `"interpolated"`, or `"not_present"` |
| `mouse_cricket_dist_cm` | Euclidean distance from mouse torso center to cricket in cm |
| `nose_cricket_dist_cm` | Euclidean distance from mouse head/nose to cricket in cm (`0.0` during `occluded_by_mouse`) |
| `heading_rel_cricket_deg` | Mouse heading relative to cricket bearing in degrees `(-180, 180]` (`NaN` when `< 0.2 cm` or `not_present`) |
| `tracking_state` | Combined availability summary (`"visible"`, `"occluded"`, or `"not_present"`) |
