# Pole Descent Visual Cliff Task (`assays/mice/pole_descent/`)

Standalone 3D CPU tracker (`track_pole_descent.py`) for the Pole Descent Visual Cliff Task (PDCT), recovering metric `(x, y, z)` coordinates, depth-indexed angular choice relative to the shallow quadrant, and quadrant assignment directly from each video's static checkerboard geometry.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_pole_descent.py`](track_pole_descent.py)

---

## Example Outputs

### Raw View & Depth-Coded Top-Down Schematic
![Pole Descent Verification Frame](../../../docs/images/pole_descent_example.png)

### Automatic Checkerboard 3D Calibration & Glare Mask (`_cal_overlay.png`)
![Pole Descent Calibration Overlay](../../../docs/images/pole_descent_cal_overlay.png)

---

## Arena & Technical Mechanisms

- **Physical geometry (exact inch-to-cm conversion):** `32 × 32 in` (`81.28 × 81.28 cm`) outer checkerboard box with origin `(0, 0, 0)` at the lower-left corner of the glass surface (`+X` right, `+Y` up, `+Z` up along the pole); pole + cone top height `18 1/8 in` (`46.04 cm`); pole length above cone `15 1/4 in` (`38.74 cm`) with cone height `2 7/8 in` (`7.30 cm`); deep floor `10 1/2 in` (`26.67 cm`) below the glass surface.
- **Automatic 3D checkerboard calibration & shallow-quadrant identification:** Detects hundreds of checkerboard corners automatically (`CB_RMSE < 0.5 px`), solves camera intrinsics, radial distortion, 3D pose, pole axis, and cone rim, and identifies which quadrant holds the elevated shallow platform (`NE`/`NW`/`SE`/`SW`)—adapting automatically to camera shifts across recordings.
- **Specular glare rejection:** Detects static overhead light reflections on the glass surface (magenta outlines in `_cal_overlay.png`) and excludes them from foreground scoring.
- **Absent / experimenter-handling handling:** Outputs `NaN` with `tracking_state == "absent"` before the mouse is placed on the pole and after pickup, while tracking continuous 3D descent across `pole`, `cone`, and `surface` regions.

---

## Usage

### Interactive GUI
```bash
python assays/mice/pole_descent/track_pole_descent.py
```

### Headless CLI
```bash
# Track a single video or folder of videos
python assays/mice/pole_descent/track_pole_descent.py path/to/pole_descent_videos --workers 2 --skip-existing

# Run calibration & _cal_overlay.png check only
python assays/mice/pole_descent/track_pole_descent.py path/to/video.mp4 --calibrate-only
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds |
| `x_cm`, `y_cm`, `z_cm` | 3D mouse position in cm (`z_cm = 0` at glass surface; `NaN` when `absent`) |
| `angle_to_shallow_deg`, `abs_angle_to_shallow_deg` | Signed and absolute angular deviation relative to the shallow quadrant center |
| `pole_angle_deg`, `radial_cm` | Polar angle and radial distance from the pole axis |
| `region` | `"absent"`, `"pole"`, `"cone"`, or `"surface"` |
| `quadrant`, `zone` | Quadrant / shallow-vs-deep zone assignment |
| `tracking_state` | `"absent"`, `"visible"`, or `"occluded"` |
| `shallow_quadrant` | Auto-detected shallow quadrant (`"NE"`, `"NW"`, `"SE"`, or `"SW"`) |
| `u_px`, `v_px` | Image pixel coordinates of the tracked mouse |
