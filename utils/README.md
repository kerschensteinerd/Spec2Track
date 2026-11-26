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

## 2. [`review_tracked_video.py`](review_tracked_video.py) — Tracked-Video QC Reviewer & Feedback Exporter
Interactive `tkinter` viewer for inspecting any `*_tracked.mp4` verification video during Phase 1 assay development or routine cohort checks, automatically adapting its UI options to the detected behavioral assay and tracked structures (`zfish_larval_okr_tail`, `zfish_adult_okr`, `zfish_rheotaxis`, `pupil`, `predation` [mouse/dunnart], `looming`, `pole_descent`, `h_box`, `open_field`, or auto-detected custom schemas).
- **Features:** Auto-detects assay preset, tracked structures, dynamic quick tags (with custom `+` tags), prioritized telemetry readouts, and assay-specific event jump lists (`Sync Flash`, `Struggle / Blur`, `Tail Flick`, `Water Flow Change`, `Blink`, `Close Approach`, `Stimulus Onset`, `Zone Change`, etc.), alongside manual assay-preset override, frame-accurate scrubbing (`Space`, `Left`/`Right`, `Shift+Arrow`, `M`), per-frame/session notes, and structured `<stem>_feedback.md` + `<stem>_feedback_frames/` PNG/contact-sheet export.

```bash
# Launch file picker GUI or open a tracked video directly
python utils/review_tracked_video.py
python utils/review_tracked_video.py path/to/session_tracked.mp4
```

---

## 3. [`edit_tracked_video.py`](edit_tracked_video.py) — Universal Behavior-Adaptive Trajectory & Video Editor
Interactive manual editor that adapts automatically to any Spec2Track assay schema (`h_box`, `open_field`, `pupil`, `pole_descent`, `looming`, `predation`, `zfish_rheotaxis`, or generic `*_x_cm` / `*_px` / `*_mm` tables).
- **Features:**
  - Auto-pairs `<stem>_tracked.mp4`, `<stem>_tracked.csv`, and raw source footage, detecting assay keypoints, units, state columns, and stride mapping (`video_frame ↔ csv_row`).
  - Interactive editing on the zoomed/full canvas: single-point clicking (head, eyes, nose, cricket, centroid), freehand drag or multi-click polyline tracing with automatic equal-arclength resampling (`tail_0..tail_8`), 5+-point least-squares ellipse fitting (`pupil`), heading updates, and state toggling (`visible` / `occluded` / `not_present` / `blink`), with linear interpolation across frame ranges and full `Undo` / `Redo`.
  - Exports corrections safely to a separate `<stem>_edited.csv` (recomputing derived speed, heading, distances, tail length, tip bend, and curvature) and atomically overwrites `<stem>_tracked.mp4` via native `--from-csv` re-rendering when available or fast synchronized overlay patching.

```bash
# Launch interactive editor GUI or pre-load a tracked video + CSV
python utils/edit_tracked_video.py
python utils/edit_tracked_video.py path/to/session_tracked.mp4 path/to/session_tracked.csv
```
