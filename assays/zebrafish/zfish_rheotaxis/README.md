# Larval Zebrafish Rheotaxis (`assays/zebrafish/zfish_rheotaxis/`)

Standalone CPU tracker (`track_zfish_rheotaxis.py`) for `500 fps` overhead monochrome recordings (`0.0313253 mm/px`) of free-swimming larval zebrafish (`~3–4 mm`) in a rectangular flow chamber (`0–10 s` static baseline, `10–20 s` unidirectional top-to-bottom laminar water flow).

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_zfish_rheotaxis.py`](track_zfish_rheotaxis.py)

---

## Example Outputs

### Side-by-Side Verification Frame (Arena Overview + `2.0×` Zoomed Head/Eyes/Tail)
![Zebrafish Rheotaxis Verification Frame](../../../docs/images/zfish_rheotaxis_example.png)

### Chamber Wall, Woven Mesh & Static-vs-Flow Meniscus Calibration (`_cal_overlay.png`)
![Zebrafish Rheotaxis Calibration Overlay](../../../docs/images/zfish_rheotaxis_cal_overlay.png)

---

## Arena & Technical Mechanisms

- **Physical geometry & fixed scale:** Calibrated at `0.0313253 mm/px` (`31.9231 px/mm`) with world origin `(0, 0) mm` at the bottom-left corner (`+X` right, `+Y` up; `0° = +X`, `+90° = +Y` upstream, `-90° = -Y` downstream). Automatically detects the inner left/right acrylic wall boundaries (`~29.2–29.3 mm` interior width, using the outer dark-to-bright acrylic edge and static-vs-flow refraction boundary) and top/bottom woven mesh borders per video.
- **Dual static/flow background, motionless-fish repair & meniscus suppression:** Builds separate `p90` static (`t < 10 s`) and flow (`t > 10.9 s`) backgrounds (repairing compact fish-sized dark depressions when a larva rests motionless `> 50%` of an epoch), computes a per-pixel flow mesh-jitter map (`p90 - p10`) across the vibrating top/bottom woven-mesh bands, blends smoothly across the flow-onset meniscus wave, applies phase-correlation subpixel net alignment on mesh flex, and removes vertical meniscus stripes (`1×85` px opening) within `±60 px` of the wall meniscus lines.
- **Wave-invariant thin-ridge tail map:** Fuses background-subtracted foreground with multi-scale background-corrected local ridge contrast (`sigma = 4.0`) so thin distal tail segments remain trackable through flow-onset illumination ripples and near walls.
- **Pass 1 Viterbi + Pass 2A bilateral eye-pair tracking with soft wall margin:** Solves a 20-frame-strided Pass 1 Viterbi guide across the arena, then tracks frame-by-frame bilateral eye pairs (`left_eye`, `right_eye`, `head`) at full `500 fps` preserving `±24 px` soft wall margins during recovery for wall-hugging larvae, with pigmented-eye darkness gating (`_eye_pair_gray_extrema`), vibrating empty-mesh-knot suppression, mesh-deadlock escape, and rejection of lower-contrast outside-wall mirror reflections.
- **72-state circular Global Heading Viterbi & boundary-masked polarity:** Resolves global `360°` body heading via dynamic programming over 72 angular bins combining eye-bisector orientation, trunk-vs-snout foreground polarity (`_measure_trunk_polarity` respecting `SOFT_WALL_MARGIN_PX` and masking out top/bottom woven-mesh boundaries), and high-speed velocity cues, enforcing deterministic anatomical eye handedness.
- **Pass 2B 9-point tail midline & explicit state semantics:** Traces the tail midline from `~11.5 px` behind the head with soft temporal regularization, resamples 9 equal-arclength keypoints (`tail_0..tail_8`), computes tail length, tip bend angle, and mean/max curvature, and assigns explicit `visible`, `partial`, `estimated`, `occluded`, or top/bottom boundary-exit `not_present` (`NaN`) states.

---

## Usage

### Interactive GUI
```bash
python assays/zebrafish/zfish_rheotaxis/track_zfish_rheotaxis.py
```

### Headless CLI
```bash
# Track a single video or folder of videos in parallel
python assays/zebrafish/zfish_rheotaxis/track_zfish_rheotaxis.py path/to/rheotaxis_videos --workers 3 --skip-existing

# Render at full 500 Hz stride (or customize verification stride/fps)
python assays/zebrafish/zfish_rheotaxis/track_zfish_rheotaxis.py path/to/video.avi --video-stride 1 --video-fps 50

# Re-render MP4 + QC plots directly from an edited CSV without re-tracking
python assays/zebrafish/zfish_rheotaxis/track_zfish_rheotaxis.py path/to/video.avi --from-csv
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride` (default `4`), `--video-fps` (default `50`), `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index (`500 Hz`) |
| `time_s` | Timestamp in seconds |
| `water_flow` | Flow epoch (`"OFF"` for `time_s < 10.0`, `"ON"` for `time_s >= 10.0`) |
| `head_x_mm`, `head_y_mm` | Inter-ocular head midpoint in mm (`+X` right, `+Y` up; `NaN` when `not_present`) |
| `head_speed_mm_s` | Instantaneous head speed in mm/s |
| `heading_deg` | Anatomical body heading in degrees `(-180, 180]` (`+90` = upstream `+Y`) |
| `heading_rel_flow_deg` | Heading relative to oncoming upstream flow (`wrap_pm180(heading_deg - 90)`) |
| `left_eye_x_mm`, `left_eye_y_mm` | Left eye center in mm (anatomical dorsal view) |
| `right_eye_x_mm`, `right_eye_y_mm` | Right eye center in mm (anatomical dorsal view) |
| `inter_eye_dist_mm` | Euclidean eye-to-eye separation in mm |
| `tail_0_x_mm`, `tail_0_y_mm` ... `tail_8_x_mm`, `tail_8_y_mm` | 9 equal-arclength midline tail keypoints (`tail_0` base → `tail_8` distal tip) |
| `tail_length_mm` | Total traced tail midline arclength in mm |
| `tail_tip_angle_deg` | Unwrapped distal tail bend angle relative to posterior body axis in degrees |
| `tail_mean_curvature_rad_mm` | Mean signed midline curvature along traced tail segments (rad/mm) |
| `tail_max_curvature_rad_mm` | Peak absolute segment curvature along traced tail (rad/mm) |
| `head_tracking_state` | `"visible"`, `"occluded"`, or `"not_present"` |
| `tail_tracking_state` | `"visible"`, `"partial"`, `"estimated"`, `"occluded"`, or `"not_present"` |
| `tracking_state` | Combined availability summary (`"visible"`, `"partial"`, `"estimated"`, `"occluded"`, or `"not_present"`) |
