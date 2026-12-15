# H-Box Dark/Light Foraging & Avoidance (`assays/mice/h_box/`)

Standalone CPU tracker (`track_hbox.py`) for mice navigating a three-compartment H-Box arena under infrared (IR) illumination with intermittent visible light in the corridor and feeding zone.

- **Specification:** [`spec.md`](spec.md)
- **Files:** [`track_hbox.py`](track_hbox.py) · [`hbox_reference_bg.png`](hbox_reference_bg.png) *(keep `hbox_reference_bg.png` in the same folder as `track_hbox.py`)*

---

## Example Output

### Synchronized Dual-Panel Verification Frame
![H-Box Verification Frame](../../../docs/images/h_box_example.png)

---

## Arena & Technical Mechanisms

- **Physical geometry:** Refuge (`20 × 20 cm`, `X ∈ [0, 20]`, `Y ∈ [0, 20]`), transition corridor (`35 × 5 cm`, `X ∈ [20, 55]`, `Y ∈ [7.5, 12.5]`), feeding zone (`15 × 15 cm`, `X ∈ [55, 70]`, `Y ∈ [2.5, 17.5]`, `FED3` integrated at `X = 70 cm`), uniform `35 cm` wall height, origin `(0, 0) cm` at the lower-left corner of the refuge floor.
- **3D wide-angle calibration & pose alignment:** 21 structural correspondences fit camera intrinsics, pose, and radial distortion, mapping body detections onto `Z = 1.5 cm`. `hbox_reference_bg.png` enables automatic 3D pose + crop-shift alignment across camera movements (up to `±75 px` shift and several degrees of camera roll/tilt via 11 structural landmarks, with wide-margin template fallback).
- **Adaptive lighting & dynamic background:** Per-session adaptive warm-hue (`R-B` / `G-B`) and brightness classification handles varying IR/visible-light intensity and dark-only sessions, while mouse-excluded far-field background updates absorb permanently moved doorway flaps or cables without erasing stationary animals.
- **Wall-occlusion bridging:** When the mouse hugs the `35 cm` walls or passes behind overhangs, a Viterbi dynamic-programming solver bridges unobservable intervals continuously without wall teleportation and labels inferred frames as `occluded`.
- **Presence & lighting detection:** Automatically detects animal introduction (`not_present` prior to entry with `NaN` coordinates) and `visible_light` (`ON`/`OFF`) blocks.

---

## Usage

### Interactive GUI
```bash
python assays/mice/h_box/track_hbox.py
```

### Headless CLI
```bash
# Track a folder of H-Box videos across 2 CPU workers
python assays/mice/h_box/track_hbox.py path/to/hbox_videos --workers 2 --skip-existing

# Fast CSV + QC export only (skip _tracked.mp4 rendering)
python assays/mice/h_box/track_hbox.py path/to/recording.avi --no-video
```

Key `track_hbox.py` flags: `--output-dir`, `--cache-dir`, `--ref-bg`, `--no-align`, `--no-video`, `--workers`, `--skip-existing`, `--extract-only`, `--solve-only`, `--render-only`, `--verify-cal`, `--gui`, `--no-gui`, `--inspect-stages`.

---

## CSV Output Schema (`<stem>_tracked.csv`)

| Column | Description |
|---|---|
| `frame` | 0-based video frame index |
| `time_s` | Timestamp in seconds (`frame / fps`) |
| `x_cm`, `y_cm` | Distortion-corrected torso position in cm (`NaN` when `not_present`) |
| `visible_light` | `"ON"` or `"OFF"` |
| `zone` | `"not_present"`, `"refuge"`, `"corridor"`, or `"feeding_zone"` |
| `tracking_state` | `"not_present"`, `"visible"`, or `"occluded"` |

## Quick QC Checklist
1. Confirm `jumps>3.5cm=0` and expected Light/Dark block durations in the terminal log.
2. Inspect `_tracking_cache/<stem>_cal_overlay.png` to verify the 3D wireframe aligns with the arena walls.
3. Inspect `_tracking_cache/<stem>_spotcheck.png` across refuge, doorways, corridor, feeding zone, and light transitions.
