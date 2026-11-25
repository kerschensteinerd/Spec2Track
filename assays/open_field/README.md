# Open-Field Spotlight Avoidance (`assays/open_field/`)

Standalone chunk concatenator (`concat_openfield_chunks.py`), distortion-corrected tracker (`track_openfield.py`), and light-cone avoidance analyzer (`analyze_openfield.py`) for `50 × 50 cm` open-field recordings under IR illumination with an intermittent visible-light spotlight.

- **Specification:** [`spec.md`](spec.md)
- **Scripts:** [`concat_openfield_chunks.py`](concat_openfield_chunks.py) · [`track_openfield.py`](track_openfield.py) · [`analyze_openfield.py`](analyze_openfield.py)

---

## Example Outputs

### Synchronized Dual-Panel Verification Frame
![Open-Field Verification Frame](../../docs/images/open_field_example.png)

### Dark vs. Light Spatial Occupancy & Light-Cone Avoidance
![Open-Field Occupancy Analysis](../../docs/images/open_field_analysis.png)

---

## Arena & Technical Mechanisms

- **Physical geometry:** `50 × 50 cm` floor, `50 cm` wall height throughout, origin `(0, 0) cm` at the lower-left interior floor corner (`X ∈ [0, 50]`, `Y ∈ [0, 50]`), circular visible-light spotlight in the lower-right corner.
- **Glare-robust Sobel distortion calibration:** Detects sub-pixel parabolic gradient peaks along all four curved floor-wall boundaries using normalized `soft_l1` quadratic outlier rejection (`scipy.optimize.least_squares`) and a 2-pass `3.0 px` inlier trim/refit—preventing specular wall glare from corrupting calibration (`RMSE < 1.5 px`) while masking out glossy wall reflections.
- **Automatic spotlight circle fitting:** Fits the session-specific spotlight center `(cx, cy)` and radius `r` in cm directly from `(bg_light_R - bg_light_B) - (bg_dark_R - bg_dark_B)`.
- **Epoch-aware temporal background bank:** Separates `DARK` and `LIGHT` keyframes across multi-hour recordings with per-frame inner-floor `p85` LUT gain scaling to handle gradual illumination drift and step changes.
- **Acquisition clock & stutter handling:** Reads `FrameTimestamps.csv` (and verifies switches against `LightEventLog.csv` when present) so Viterbi step limits scale accurately across camera stutters and trail lines break cleanly across dropped-frame gaps.

---

## Usage

### Interactive GUI
```bash
python assays/open_field/concat_openfield_chunks.py
python assays/open_field/track_openfield.py
python assays/open_field/analyze_openfield.py
```

### Headless CLI
```bash
# 1. Concatenate sequential chunk AVIs (ignores cropped/ subfolders)
python assays/open_field/concat_openfield_chunks.py path/to/session_folder

# 2. Track the concatenated video (pass --no-video to skip _tracked.mp4)
python assays/open_field/track_openfield.py path/to/session_folder/OpenField_concatenated.mp4

# 3. Analyze occupancy & light-cone avoidance (pass fitted spotlight coordinates if different from default)
python assays/open_field/analyze_openfield.py path/to/session_folder/OpenField_concatenated_tracked.csv --no-gui
```

Key `track_openfield.py` flags: `--no-video`, `--from-csv`, `--calibrate-only`, `--skip-existing`, `--workers`, `--spotcheck-dir`, `--gui`, `--no-gui`.  
Key `analyze_openfield.py` flags: `--output-dir`, `--bin-size` (default `1.0` cm), `--sigma` (default `1.5` cm), `--spot-cx`, `--spot-cy`, `--spot-r`, `--exclude-occluded`, `--dpi` (default `300`), `--show`, `--gui`, `--no-gui`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds |
| `x_cm`, `y_cm` | Distortion-corrected torso position in cm |
| `visible_light` | `"ON"` or `"OFF"` |
| `tracking_state` | `"visible"` or `"occluded"` |
