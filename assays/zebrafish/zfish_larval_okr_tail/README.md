# Agarose-Embedded Larval Zebrafish OKR & Tail Tracking (`assays/zebrafish/zfish_larval_okr_tail/`)

Standalone CPU tracker (`track_zfish_larval_okr_tail.py`) for overhead monochrome brightfield recordings (`.avi`) of agarose-embedded larval zebrafish with head/eyes free and stationary overall body position across varying camera magnifications, orientations, optical focus, stage/holder flex, striations, and partial tail shadows.

- **Specification:** [`spec.md`](spec.md)
- **Script:** [`track_zfish_larval_okr_tail.py`](track_zfish_larval_okr_tail.py)

---

## Example Outputs

### Side-by-Side Verification Frame (Full View + Zoomed Eye Ellipses/Poles)
![Larval Zebrafish Verification Frame](../../../docs/images/zfish_larval_okr_tail_example.png)

### Calibration Overlay (`_cal_overlay.png`)
![Larval Zebrafish Calibration Overlay](../../../docs/images/zfish_larval_okr_tail_cal_overlay.png)

---

## Assay & Technical Mechanisms

- **Scale-invariant head, eye & flash calibration:** Automatically detects full-frame white synchronization flashes (`sync_flash = ON` -> `NaN` with no interpolation), compensates rigid stage/holder translation via high-pass phase correlation, determines cardinal head orientation (`0°`, `90°`, `180°`, `-90°`), and calibrates inter-ocular distance (`IOD`, `iod_px`) as a magnification-invariant ruler (`~55–117 px` across development rigs).
- **Masked ZNCC bilateral eye rotation:** Fits each eye's elliptical geometry and tracks 3 landmarks (`center`, anterior `nasal` pole, posterior `temporal` pole) via two-stage sharp-template eye-only masked zero-mean normalized cross-correlation (ZNCC) rotation tracking, capturing both smooth pursuit and fast reset saccades without neck-texture bias.
- **Hybrid proximal-cantilever + distal arclength-angle beam tail tracking:** Anchors 9 equal-arclength midline points (`tail_0..tail_8`) behind the head (`~1.40 IOD`), solving the embedded proximal ~48% via temporally stabilized tapered-width cantilever DP (resisting horizontal agarose striations and stage flex up to `11+ px`), pooling quiet plateaus via median fusion, and solving active distal flicks in constant-arclength `(x, y, θ)` beam-search DP over an orientation-isotropic blackhat + foreground map with outer-holder noise-floor subtraction. Automatically stops before dark shadow/meniscus boundaries (`partial`).

---

## Usage

### Interactive GUI
```bash
python assays/zebrafish/zfish_larval_okr_tail/track_zfish_larval_okr_tail.py
```

### Headless CLI
```bash
# Process raw .avi files across multiple workers (automatically ignores companion .mp4 / *DLC* files)
python assays/zebrafish/zfish_larval_okr_tail/track_zfish_larval_okr_tail.py path/to/zfish_larva_videos --workers 3 --skip-existing

# Re-render MP4 + QC plots directly from an edited CSV without re-tracking
python assays/zebrafish/zfish_larval_okr_tail/track_zfish_larval_okr_tail.py path/to/video.avi --from-csv
```

Key flags: `--output-dir`, `--cache-dir`, `--no-video`, `--calibrate-only`, `--from-csv`, `--skip-existing`, `--workers`, `--video-stride`, `--video-fps`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame`, `time_s` | 0-based video frame index and timestamp in seconds |
| `sync_flash`, `stim_epoch` | White sync flash status (`OFF` / `ON`) and epoch (`PRE_FLASH`, `FLASH`, `BETWEEN_FLASHES`, `POST_FLASH`, `SESSION`) |
| `stage_dx_px`, `stage_dy_px` | Estimated rigid stage/holder translation shift in pixels |
| `iod_px`, `head_x_px`, `head_y_px`, `head_angle_deg` | Calibrated inter-ocular distance, head midpoint, and forward head axis |
| `left_eye_*`, `right_eye_*` | Eye center `(x, y)`, anterior/posterior poles, semi-axes, world & baseline-relative angle (`*_rel_deg`), velocity (`*_vel_deg_s`), and ZNCC correlation (`*_corr`) |
| `conjugate_eye_angle_deg`, `eye_vergence_deg` | Binocular mean eye angle and convergence (`right - left`) in degrees |
| `tail_0_x_px`, `tail_0_y_px` ... `tail_8_x_px`, `tail_8_y_px` | 9 equal-arclength tail midline keypoints in raw image pixels |
| `tail_length_px`, `tail_length_iod` | Traced tail midline arclength in pixels and normalized by `IOD` |
| `tail_tip_angle_deg`, `tail_bend_sum_deg`, `tail_tip_disp_iod` | Distal tip orientation, signed segment bend sum, and lateral tip displacement (`IOD`) |
| `tail_mean_curvature_rad_iod`, `tail_max_curvature_rad_iod` | Mean and peak tail midline curvature (rad/IOD) |
| `eye_tracking_state`, `tail_tracking_state`, `tracking_state` | State flags (`visible`, `low_conf`, `partial`, `occluded`, `flash`) |
