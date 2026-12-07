# Utilities (`utils/`)

Standalone GUI/CLI helper tools that support video preparation, iterative visual QC review, and post-hoc manual refinement across all **Spec2Track** assays.

---

## 1. [`convert_avi_to_mp4.py`](convert_avi_to_mp4.py) — Verified Batch AVI → H.264 MP4 Converter
Converts raw `.avi` recordings into compact, seekable H.264 `.mp4` movies without modifying or deleting the original `.avi` files.
- **Features:** Recursive folder or multi-file selection, embedded `tkinter` GUI + headless CLI (`--no-gui`), `ffmpeg` (`libx264`, configurable `--crf`/`--preset`) with OpenCV fallback, parallel conversion (`--workers`), `--skip-existing`, and post-encode frame-count/pixel-fidelity verification.

```bash
# Interactive GUI
python utils/convert_avi_to_mp4.py

# Batch convert a folder using 2 workers
python utils/convert_avi_to_mp4.py path/to/recordings --workers 2 --skip-existing
```

---

## 2. [`review_tracked_video.py`](review_tracked_video.py) — Tracked-Video & Pipeline Stage QC Reviewer
Interactive `tkinter` viewer for inspecting both final `*_tracked.mp4` overlays (`Video Review` tab) and sequential intermediate computer-vision stages (`Pipeline Stages` tab) during Phase 1 assay development or routine cohort checks, automatically adapting to any behavioral assay (`zfish_larval_okr_tail`, `zfish_adult_okr`, `zfish_rheotaxis`, `pupil`, `predation` [mouse/dunnart], `looming`, `pole_descent`, `h_box`, `open_field`, or custom schemas).
- **Features:**
  - **Video Review Tab:** Auto-detects assay preset, tracked structures, dynamic quick tags (with custom `+` tags), prioritized telemetry readouts, and assay-specific event jump lists (`Sync Flash`, `Struggle / Blur`, `Tail Flick`, `Water Flow Change`, `Blink`, `Close Approach`, `Stimulus Onset`, `Zone Change`, etc.), alongside manual preset override and frame-accurate scrubbing (`Space`, `Left`/`Right`, `Shift+Arrow`, `M`).
  - **Pipeline Stages Tab:** Reads any optional schema-driven `<stem>_stages.json` bundle generated via `--inspect-stages` (natively supported as `none` / `auto` / frame list across all 10 canonical trackers in `assays/`, and supporting arbitrary user-defined stages and orderings) or automatically falls back to existing `_tracking_cache/` artifacts (`_cal_overlay.png`, backgrounds, `_spotcheck.png`, `_trace_qc.png`) plus synchronized raw/tracked frames for older or custom third-party scripts. Includes an adaptive numbered stepper, `Single Stage` / `Prev → Current` / clickable `All Stages Grid` views, `100%`–`300%` pan/zoom, live stage metrics, stage-targeted feedback tags/notes, and optional in-app `Run --inspect-stages…` capture.
  - **Unified Export & Reload:** Exports marked video frames and stage-targeted notes together into a single agent-ready `<stem>_feedback.md` report + `<stem>_feedback_frames/` PNGs and contact sheets (`contact_sheet.png`, `stage_contact_sheet.png`), reloadable directly via `Load Feedback…`.

```bash
# Optional: generate a sequential stage bundle for any canonical tracker (or click Run --inspect-stages… in the GUI)
python assays/mice/h_box/track_hbox.py path/to/session.avi --no-video --inspect-stages auto

# Launch file picker GUI or open a tracked video / stage bundle / feedback report directly
python utils/review_tracked_video.py
python utils/review_tracked_video.py path/to/session_tracked.mp4
python utils/review_tracked_video.py path/to/_tracking_cache/session_stages.json
```

---

## 3. [`edit_tracked_video.py`](edit_tracked_video.py) — Universal Behavior-Adaptive Trajectory & Video Editor
Interactive manual editor that adapts automatically to 8 behavioral assay schemas across 7 specialized adapters (`h_box`, `open_field`, `pupil`, `pole_descent`, `looming`, `predation` [mouse/dunnart], and `zfish_rheotaxis`) plus a generic `*_x_cm` / `*_px` / `*_mm` table fallback.
- **Features:**
  - Auto-pairs `<stem>_tracked.mp4`, `<stem>_tracked.csv`, and raw source footage, detecting assay keypoints, units, state columns, and stride mapping (`video_frame ↔ csv_row`).
  - Interactive editing on the zoomed/full canvas: single-point clicking (head, eyes, nose, cricket, centroid), freehand drag or multi-click polyline tracing with automatic equal-arclength resampling (`tail_0..tail_8`), 5+-point least-squares ellipse fitting (`pupil`), heading updates, and state toggling (`visible` / `occluded` / `not_present` / `blink`), with linear interpolation across frame ranges and full `Undo` / `Redo`.
  - Exports corrections safely to a separate `<stem>_edited.csv` (recomputing derived speed, heading, distances, tail length, tip bend, and curvature) and atomically overwrites `<stem>_tracked.mp4` via native `--from-csv` re-rendering when available or fast synchronized overlay patching.

```bash
# Launch interactive editor GUI or pre-load a tracked video + CSV
python utils/edit_tracked_video.py
python utils/edit_tracked_video.py path/to/session_tracked.mp4 path/to/session_tracked.csv
```
