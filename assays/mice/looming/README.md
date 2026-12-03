# Looming-Evoked Escape (`assays/mice/looming/`)

Standalone CPU tracker (`track_looming.py`) for overhead off-axis recordings of mice escaping looming visual stimuli in a `60 × 20 cm` Perspex arena under red room illumination.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_looming.py`](track_looming.py)

---

## Example Outputs

### Above-Below Verification Frame (Raw View + Rectified Schematic)
![Looming Verification Frame](../../../docs/images/looming_example.png)

### Perspective Floor Calibration, Shelter & Mirror Detection (`_cal_overlay.png`)
![Looming Calibration Overlay](../../../docs/images/looming_cal_overlay.png)

---

## Arena & Technical Mechanisms

- **Physical geometry:** `60 cm` (`X`, left → right) × `20 cm` (`Y`, bottom → top) rectangular Perspex arena with origin `(0, 0) cm` at the lower-left interior floor corner, left threat zone (`X ≤ 25 cm`), and a movable translucent red dome shelter on the right.
- **Auto-calibrating perspective & landmarks:** Fits 3D camera pose and lens distortion directly from the arena edges in each video (`RMSE ~ 1 px`) and automatically localizes both the translucent shelter dome and the small stimulus-monitoring mirror outside the lower border—adapting across camera shifts and relocated shelters.
- **Wall-reflection rejection:** Floor-bounded 3D masking ensures the tracker follows the mouse on the floor while ignoring its prominent mirror image on the glossy Perspex back wall (visible in the upper half of the raw frame above).
- **Kinematics & stimulus synchronization:** Extracts torso center `(x_cm, y_cm)`, heading direction (`heading_deg`, yellow arrow), instantaneous speed (`speed_cm_s`), Euclidean distance to shelter (`distance_to_shelter_cm`), shelter occupancy (`in_shelter`), and looming stimulus state (`ON`/`OFF`) from the monitoring mirror.

---

## Usage

### Interactive GUI
```bash
python assays/mice/looming/track_looming.py
```

### Headless CLI
```bash
# Track a single video or folder of videos
python assays/mice/looming/track_looming.py path/to/looming_videos --workers 2 --skip-existing

# Fast CSV + QC export without full _tracked.mp4 rendering
python assays/mice/looming/track_looming.py path/to/video.mp4 --no-video
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds |
| `x_cm`, `y_cm` | Distortion-corrected torso center in cm |
| `distance_to_shelter_cm` | Distance from mouse torso to detected shelter center in cm |
| `heading_deg` | Head-pointing direction in degrees |
| `speed_cm_s` | Instantaneous speed in cm/s |
| `stimulus` | Looming stimulus state (`"ON"` or `"OFF"`) |
| `in_shelter` | Boolean indicating whether the mouse is inside the shelter footprint |
| `tracking_state` | `"visible"` or `"occluded"` |
