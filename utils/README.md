# Video Conversion Utility (`utils/`)

[`convert_avi_to_mp4.py`](convert_avi_to_mp4.py) converts raw `.avi` behavioral recordings into compact, seekable H.264 `.mp4` movies without modifying or deleting the original `.avi` files.

## Features
- Recursive folder scanning or explicit multi-file selection.
- Embedded `tkinter` GUI (launched when run with no arguments or `--gui`) plus headless CLI (`--no-gui`).
- Prefers `ffmpeg` (`libx264`, configurable `--crf` and `--preset`) with automatic OpenCV fallback.
- Parallel batch conversion (`--workers N`) and `--skip-existing`.
- Post-conversion metadata and pixel-fidelity verification (disable with `--no-verify`).

## Usage

```bash
# Interactive GUI
python utils/convert_avi_to_mp4.py

# Convert a folder tree in parallel using 2 workers
python utils/convert_avi_to_mp4.py path/to/recordings --workers 2 --skip-existing

# Write converted MP4s to a separate directory
python utils/convert_avi_to_mp4.py path/to/recordings -o path/to/mp4_out --crf 18
```
