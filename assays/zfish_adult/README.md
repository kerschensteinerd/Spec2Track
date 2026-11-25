# Agarose-Embedded Adult Zebrafish Head & Eye Tracking (`assays/zfish_adult/`)

Standalone CPU tracker (`track_zfish_adult.py`) for overhead dorsal-view brightfield recordings (`.avi`) of agarose-embedded adult zebrafish with head and eyes free across varying magnifications, head orientations, asymmetric illumination gradients, bottom agarose glare, white sync flashes, and violent struggle/blur episodes.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_zfish_adult.py`](track_zfish_adult.py)

---

## Example Outputs

### Side-by-Side Verification Frame (Raw View + Head-Stabilized Eye Inset)
![Adult Zebrafish Verification Frame](../../docs/images/zfish_adult_example.png)

### Calibration Overlay (`_cal_overlay.png`)
![Adult Zebrafish Calibration Overlay](../../docs/images/zfish_adult_cal_overlay.png)

---

## Assay & Technical Mechanisms

- **3-DOF rigid head tracking with eye sockets masked (`head_dx_px`, `head_dy_px`, `head_dtheta_deg`):** Tracks head translation and yaw independently of eye motion (masking both rotating eyecups out of the ECC registration patch), isolating static cranial landmarks from gill breathing, barbels, and bottom agarose glare.
- **Sync-flash & struggle gating + FFT global re-locking:** Detects full white sync flashes and rolling-shutter partial adjacent flashes (`sync_flash = ON` -> `NaN`), detects violent struggle/motion-blur bouts via drops in rigid head ECC correlation (`head_corr < 0.56`) paired with frame-difference spikes (`struggle` -> `NaN`), and performs multi-angle FFT global re-locking immediately after struggles settle—even across `120+ px` head shifts and `25°` yaw tilts.
- **Head-referenced bilateral eye rotation:** Transforms each frame into a head-stabilized canonical frame, locates anatomical `left_eye` and `right_eye` (irrespective of starting orientation), and tracks 3 landmarks per eye (`center`, `anterior` nasal pole, `posterior` temporal pole) via masked rotational ZNCC matching, outputting un-shrunk `left_eye_rel_deg`, `right_eye_rel_deg`, `conjugate_eye_angle_deg`, and `eye_vergence_deg`.

---

## Usage

### Interactive GUI
```bash
python assays/zfish_adult/track_zfish_adult.py
```

### Headless CLI
```bash
# Process raw .avi files across multiple workers (automatically ignores companion .mp4 / *DLC* / *predictions* files)
python assays/zfish_adult/track_zfish_adult.py path/to/zfish_adult_videos --workers 3 --skip-existing

# Re-render MP4 + QC plots directly from an edited CSV without re-tracking
python assays/zfish_adult/track_zfish_adult.py path/to/video.avi --from-csv
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, `--video-fps`, `--gui`, `--no-gui`.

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
