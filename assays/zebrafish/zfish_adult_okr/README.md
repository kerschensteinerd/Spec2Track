# Agarose-Embedded Adult Zebrafish OKR Tracking (`assays/zebrafish/zfish_adult_okr/`)

Standalone CPU tracker (`track_zfish_adult_okr.py`) for overhead dorsal-view brightfield recordings (`.avi`) of agarose-embedded adult zebrafish with head and eyes free across varying magnifications, head orientations, asymmetric illumination gradients, bottom agarose glare, white sync flashes, and violent struggle/blur episodes.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_zfish_adult_okr.py`](track_zfish_adult_okr.py)

---

## Example Outputs

### Side-by-Side Verification Frame (Raw View + Head-Stabilized Asymmetric RPE/Cornea Eye Inset)
![Adult Zebrafish OKR Verification Frame](../../../docs/images/zfish_adult_okr_example.png)

### Calibration Overlay (`_cal_overlay.png`)
![Adult Zebrafish OKR Calibration Overlay](../../../docs/images/zfish_adult_okr_cal_overlay.png)

---

## Assay & Technical Mechanisms

- **3-DOF rigid head tracking with zero-DC DoG & central cranium mask (`head_dx_px`, `head_dy_px`, `head_dtheta_deg`):** Tracks head translation and yaw independently of eye motion (preserving the central forehead bridge while excluding protruding eyeballs, barbels, and opercular gills), using zero-DC DoG features (`sigma = 1.2` minus `18.0`) and strictly monotonic ZNCC acceptance so illumination ramps after struggles do not bias head pose.
- **Sync-flash & struggle gating + non-destructive FFT global re-locking:** Detects full white sync flashes and rolling-shutter partial adjacent flashes (`sync_flash = ON` -> `NaN`), detects violent struggle/motion-blur bouts via drops in rigid head ECC correlation (`head_corr < 0.56`) paired with frame-difference spikes (`struggle` -> `NaN`), and tries ECC from the prior settled pose before accepting multi-angle FFT global re-locking—handling `300+ px` head shifts and `25°+` yaw tilts cleanly.
- **Oriented iris-chord calibration & asymmetric dorsal-eye polar tracking:** Fits the straight resting iris/pupil chord (`A — P`) and dark-to-bright directional gradient across the medial dark-RPE half-ellipse (`b_rpe ≈ 0.62a`) and slimmer lateral transparent cornea/lens dome (`b_cor ≈ 0.36a`), then tracks bilateral rotation in polar coordinates (`|theta| <= 135°`) around the eye socket while rigidly updating the iris-chord midpoint and landmarks (`left_eye_rel_deg`, `right_eye_rel_deg`, `conjugate_eye_angle_deg`, `eye_vergence_deg`).

---

## Usage

### Interactive GUI
```bash
python assays/zebrafish/zfish_adult_okr/track_zfish_adult_okr.py
```

### Headless CLI
```bash
# Process raw .avi files across multiple workers (automatically ignores companion .mp4 / *DLC* / *predictions* files)
python assays/zebrafish/zfish_adult_okr/track_zfish_adult_okr.py path/to/zfish_adult_videos --workers 3 --skip-existing

# Re-render MP4 + QC plots directly from an edited CSV without re-tracking
python assays/zebrafish/zfish_adult_okr/track_zfish_adult_okr.py path/to/video.avi --from-csv
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, `--video-fps`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame`, `time_s` | 0-based video frame index and timestamp in seconds |
| `sync_flash`, `stim_epoch` | White sync flash flag (`OFF` / `ON`) and epoch label (`PRE_FLASH`, `FLASH`, `EPOCH_1`, ..., `POST_FLASH`) |
| `iod_px` | Calibrated inter-ocular distance in pixels |
| `head_x_px`, `head_y_px`, `head_angle_deg` | Per-frame 3-DOF head midpoint and forward heading in raw image coordinates / dorsal world degrees |
| `head_dx_px`, `head_dy_px`, `head_dtheta_deg`, `head_corr` | Head shift/tilt relative to session baseline and rigid ECC registration correlation |
| `left_eye_*`, `right_eye_*` | Eye center `(x, y)`, anterior/posterior poles, semi-axes, head-referenced angle (`*_rel_deg`), velocity (`*_vel_deg_s`), and ZNCC correlation (`*_corr`) |
| `conjugate_eye_angle_deg`, `eye_vergence_deg` | Binocular mean eye rotation and convergence (`right - left`) in degrees |
| `head_tracking_state` | `"visible"`, `"struggle"`, or `"flash"` |
| `eye_tracking_state` | `"visible"`, `"low_conf"`, `"occluded"`, `"struggle"`, or `"flash"` |
| `tracking_state` | Combined state summary (`"visible"`, `"low_conf"`, `"occluded"`, `"struggle"`, or `"flash"`) |
