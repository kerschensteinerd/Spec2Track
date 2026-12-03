# Fat-Tailed Dunnart-Cricket Predation (`assays/dunnart/predation/`)

Standalone CPU tracker (`track_predation_dunnart.py`) for overhead recordings of fat-tailed dunnart-cricket predation in a `45 × 38 cm` arena across varying camera positions, crops, lens distortions, and wall reflections.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_predation_dunnart.py`](track_predation_dunnart.py)

---

## Example Outputs

### Side-by-Side Verification Frame (Raw Overlay + Rectified `45 × 38 cm` Schematic)
![Dunnart-Cricket Predation Verification Frame](../../../docs/images/predation_dunnart_example.png)

### Perspective Floor Calibration & Rectified Warp (`_cal_overlay.png`)
![Dunnart-Cricket Predation Calibration Overlay](../../../docs/images/predation_dunnart_cal_overlay.png)

---

## Arena & Technical Mechanisms

- **Physical geometry:** `45 cm` (`X`, left → right) × `38 cm` (`Y`, bottom → top) rectangular floor with origin `(0, 0) cm` at the lower-left interior floor corner (`Z = 1.5 cm` unprojection plane for dunnart torso/head, `Z = 0.0 cm` for cricket).
- **`p95` background & auto-calibration:** Uses a 95th-percentile grayscale background, locates all four floor seams via Sobel + blackhat crease scoring and foreground occupancy bounds, and fits an 11-parameter 3D pinhole + radial distortion camera model across varying camera crops.
- **Scale-invariant detection & reflection rejection:** Scales morphological kernels, area bounds, and distance gates by calibrated `px/cm`; restricts cricket detection strictly inside `valid_floor_mask` with wall-reflection filtering and combines background subtraction with frame-difference cues to follow fast cricket jumps.
- **Heading & head/nose tracking:** Solves continuous dunnart torso trajectories via Viterbi DP, resolves `360°` heading with a circular Viterbi solver tailored to fat-tailed dunnart morphology (large pale ears, tapered fleshy tail), and tracks the forward snout/nose coordinates (`dunnart_nose_x_cm`, `dunnart_nose_y_cm`).
- **Jump-tolerant cricket Viterbi & occlusion semantics:** Assigns captured/occluded intervals near the dunnart head/nose to `occluded_by_dunnart`, linearly interpolates mid-jump gaps away from the predator (`interpolated`), and masks pre-entry/post-consumption absence (`not_present`).

---

## Usage

### Interactive GUI
```bash
python assays/dunnart/predation/track_predation_dunnart.py
```

### Headless CLI
```bash
# Track a single video or folder of videos
python assays/dunnart/predation/track_predation_dunnart.py path/to/dunnart_videos --workers 3 --skip-existing

# Fast CSV + QC export without full _tracked.mp4 rendering
python assays/dunnart/predation/track_predation_dunnart.py path/to/video.mp4 --no-video
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds |
| `dunnart_x_cm`, `dunnart_y_cm` | Distortion-corrected dunnart torso center in cm (`Z = 1.5 cm`) |
| `dunnart_nose_x_cm`, `dunnart_nose_y_cm` | Dunnart head/nose position in cm |
| `dunnart_speed_cm_s` | Instantaneous dunnart torso speed in cm/s |
| `dunnart_heading_deg` | Dunnart head-pointing direction in degrees `(-180, 180]` |
| `dunnart_tracking_state` | `"visible"` or `"occluded"` |
| `cricket_x_cm`, `cricket_y_cm` | Cricket position in cm (`Z = 0 cm`; equals dunnart head/nose during `occluded_by_dunnart`) |
| `cricket_speed_cm_s` | Instantaneous cricket speed in cm/s |
| `cricket_tracking_state` | `"visible"`, `"occluded_by_dunnart"`, `"interpolated"`, or `"not_present"` |
| `dunnart_cricket_dist_cm` | Euclidean distance from dunnart torso center to cricket in cm |
| `nose_cricket_dist_cm` | Euclidean distance from dunnart head/nose to cricket in cm |
| `heading_rel_cricket_deg` | Dunnart heading relative to cricket bearing in degrees `(-180, 180]` |
| `tracking_state` | Combined availability summary (`"visible"`, `"occluded"`, or `"not_present"`) |
