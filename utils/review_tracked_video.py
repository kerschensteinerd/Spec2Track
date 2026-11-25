#!/usr/bin/env python3
"""Interactive GUI and agent-ready exporter for inspecting tracked behavioral videos.

Supports tracked videos across all repository assays (e.g. ``*_tracked.mp4``) with
automatic companion CSV and raw-video discovery, stride-aware frame mapping, timeline
scrubbing, per-frame error marking with quick tags/notes, overall session feedback,
and single-file Markdown + PNG frame/contact-sheet export that can be reloaded or
passed directly to an AI agent for debugging.

Usage:
    python review_tracked_video.py
    python review_tracked_video.py path/to/video_tracked.mp4
    python review_tracked_video.py path/to/video_tracked_feedback.md
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk


QUICK_TAGS = [
    "Heading",
    "Tail",
    "Lost/Jump",
    "Boundary",
    "Not Present",
    "Occlusion",
]

RAW_VIDEO_EXTS = [".avi", ".mp4", ".mov", ".mkv"]

STATE_COL_TOKENS = (
    "tracking_state",
    "state",
    "water_flow",
    "stimulus",
    "visible_light",
    "region",
    "quadrant",
    "compartment",
)

PREFERRED_NUMERIC_COLS = (
    "head_x_mm",
    "head_y_mm",
    "head_speed_mm_s",
    "heading_deg",
    "heading_rel_flow_deg",
    "tail_length_mm",
    "mouse_x_cm",
    "mouse_y_cm",
    "cricket_x_cm",
    "cricket_y_cm",
    "pupil_diam_px",
    "x_cm",
    "y_cm",
    "z_cm",
    "speed_cm_s",
    "distance_to_shelter_cm",
)

SKIP_NUMERIC_COLS = {"frame", "time_s"}

DARK_BG = "#181b20"
PANEL_BG = "#20242c"
CTRL_BG = "#2b313c"
FIELD_BG = "#14171c"
TEXT_FG = "#e8ecf2"
MUTED_FG = "#9aa5b5"
CYAN_ACCENT = "#38bdf8"
RED_MARK = "#ef4444"
GREEN_EXPORT = "#22c55e"
AMBER_WARN = "#f59e0b"


@dataclass
class CompanionInfo:
    """Metadata describing a tracked video and its auto-discovered companion files."""

    tracked_video: Path
    csv_path: Optional[Path]
    raw_video: Optional[Path]
    video_fps: float
    video_frame_count: int
    video_width: int
    video_height: int
    csv_frame_count: Optional[int]
    frame_stride: int
    csv_columns: List[str] = field(default_factory=list)


@dataclass
class MarkedFrame:
    """Annotation record for a single flagged video frame."""

    video_frame: int
    source_frame: int
    time_s: Optional[float]
    tags: List[str] = field(default_factory=list)
    note: str = ""
    csv_snapshot: Dict[str, Any] = field(default_factory=dict)


def _derive_base_stem(video_path: Path) -> str:
    stem = video_path.stem
    return stem[:-8] if stem.endswith("_tracked") else stem


def discover_companion_files(video_path: Path) -> CompanionInfo:
    """Open ``video_path`` to inspect geometry/FPS and locate sibling CSV and raw video."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video with OpenCV: {vpath}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_count <= 0 or width <= 0 or height <= 0:
            ok, probe = cap.read()
            if ok and probe is not None:
                height, width = probe.shape[:2]
                frame_count = max(1, frame_count)
    finally:
        cap.release()

    parent = vpath.parent
    base = _derive_base_stem(vpath)

    csv_path: Optional[Path] = None
    for cand_name in (f"{base}_tracked.csv", f"{vpath.stem}.csv", f"{base}.csv"):
        cand = parent / cand_name
        if cand.is_file():
            csv_path = cand.resolve()
            break

    raw_video: Optional[Path] = None
    for ext in RAW_VIDEO_EXTS:
        cand = parent / f"{base}{ext}"
        if cand.is_file() and cand.resolve() != vpath:
            raw_video = cand.resolve()
            break

    csv_frame_count: Optional[int] = None
    csv_columns: List[str] = []
    frame_stride = 1
    if csv_path is not None:
        df_head = pd.read_csv(csv_path, nrows=1)
        csv_columns = [str(c) for c in df_head.columns]
        # Fast exact line count minus header, falling back to pandas if needed
        try:
            with csv_path.open("rb") as fh:
                n_lines = sum(1 for _ in fh)
            csv_frame_count = max(0, n_lines - 1)
        except Exception:
            csv_frame_count = int(len(pd.read_csv(csv_path, usecols=[0])))

        if frame_count > 0 and csv_frame_count > 0:
            if abs(csv_frame_count - frame_count) <= 2:
                frame_stride = 1
            else:
                frame_stride = max(1, int(round(csv_frame_count / max(1, frame_count))))

    return CompanionInfo(
        tracked_video=vpath,
        csv_path=csv_path,
        raw_video=raw_video,
        video_fps=fps,
        video_frame_count=frame_count,
        video_width=width,
        video_height=height,
        csv_frame_count=csv_frame_count,
        frame_stride=frame_stride,
        csv_columns=csv_columns,
    )


def compute_source_frame(video_frame: int, info: CompanionInfo) -> int:
    """Map displayed video frame index to raw-video / CSV source frame index."""
    vf = max(0, int(video_frame))
    if info.csv_frame_count is not None and info.csv_frame_count > 0:
        return min(info.csv_frame_count - 1, vf * max(1, info.frame_stride))
    return vf * max(1, info.frame_stride)


def compute_video_frame_from_source(source_frame: int, info: CompanionInfo) -> int:
    """Map a source frame index to the nearest displayed video frame index."""
    stride = max(1, info.frame_stride)
    vf = int(round(max(0, int(source_frame)) / stride))
    if info.video_frame_count > 0:
        vf = min(info.video_frame_count - 1, vf)
    return max(0, vf)


class VideoReader:
    """Random-access OpenCV video reader with sequential-read fast path and 64-frame LRU cache."""

    def __init__(self, video_path: Path, max_cache: int = 64) -> None:
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")
        self.frame_count = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self.max_cache = max(4, int(max_cache))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._next_pos = 0

    def get_frame_rgb(self, idx: int) -> Tuple[int, np.ndarray]:
        """Return ``(clamped_index, rgb_ndarray)`` for requested frame index."""
        target = max(0, min(self.frame_count - 1, int(idx)))
        if target in self._cache:
            self._cache.move_to_end(target)
            return target, self._cache[target]

        frame_bgr = self._read_raw(target)
        actual_idx = target
        if frame_bgr is None and target > 0:
            for back in range(1, min(6, target + 1)):
                frame_bgr = self._read_raw(target - back)
                if frame_bgr is not None:
                    actual_idx = target - back
                    break
        if frame_bgr is None:
            raise RuntimeError(f"Failed to decode frame {target} from {self.video_path.name}")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._cache[actual_idx] = rgb
        self._cache.move_to_end(actual_idx)
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return actual_idx, rgb

    def _read_raw(self, target: int) -> Optional[np.ndarray]:
        if target != self._next_pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            self._next_pos = -1
            return None
        self._next_pos = target + 1
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._cache.clear()


def _clean_json_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return None if not math.isfinite(fval) else round(fval, 4)
    if pd.isna(val):
        return None
    return str(val)


def extract_csv_snapshot(
    df: Optional[pd.DataFrame],
    source_frame: int,
    fps: float,
    video_frame: int,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Extract frame timestamp and key state/kinematic fields from companion CSV row."""
    fallback_t = round(float(video_frame) / max(fps, 1e-6), 4)
    if df is None or len(df) == 0:
        return fallback_t, {}

    row_idx = max(0, min(len(df) - 1, int(source_frame)))
    row = df.iloc[row_idx]

    time_s = fallback_t
    if "time_s" in df.columns:
        t_raw = row["time_s"]
        if pd.notna(t_raw) and math.isfinite(float(t_raw)):
            time_s = round(float(t_raw), 4)

    snap: Dict[str, Any] = {}
    for col in df.columns:
        cl = str(col).lower()
        if any(tok in cl for tok in STATE_COL_TOKENS):
            snap[str(col)] = _clean_json_value(row[col])

    num_count = 0
    for col in PREFERRED_NUMERIC_COLS:
        if col in df.columns:
            snap[col] = _clean_json_value(row[col])
            num_count += 1
            if num_count >= 8:
                break

    if num_count == 0:
        for col in df.columns:
            sname = str(col)
            if sname in snap or sname.lower() in SKIP_NUMERIC_COLS:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                snap[sname] = _clean_json_value(row[col])
                num_count += 1
                if num_count >= 6:
                    break

    return time_s, snap


def _build_contact_sheet_tile(
    rgb: np.ndarray,
    video_frame: int,
    source_frame: int,
    time_s: Optional[float],
    tags: List[str],
    note: str,
    tile_w: int = 640,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = tile_w / float(max(1, w))
    tile_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    header_h = 46
    canvas = np.full((tile_h + header_h, tile_w, 3), (24, 27, 34), dtype=np.uint8)
    canvas[header_h:, :] = resized

    t_str = f"{time_s:.3f}s" if time_s is not None else "N/A"
    tag_str = ", ".join(tags) if tags else "marked"
    line1 = f"v={video_frame} | s={source_frame} | t={t_str} | [{tag_str}]"
    line2 = (note.strip()[:88] + "...") if len(note.strip()) > 91 else note.strip()

    cv2.putText(canvas, line1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 110, 110), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(canvas, line2, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 240), 1, cv2.LINE_AA)
    return canvas


def _summarize_snapshot(snap: Dict[str, Any]) -> str:
    if not snap:
        return "—"
    parts: List[str] = []
    for k, v in list(snap.items())[:5]:
        if v is None:
            parts.append(f"{k}=NaN")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def export_feedback_report(
    info: CompanionInfo,
    reader: VideoReader,
    df: Optional[pd.DataFrame],
    marked: Dict[int, MarkedFrame],
    overall_feedback: str,
    output_md_path: Path,
) -> Path:
    """Save lossless error-frame PNGs, a labeled contact sheet, and an agent-ready Markdown report."""
    out_md = Path(output_md_path).expanduser().resolve()
    out_md.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out_md.parent / f"{out_md.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    sorted_frames = [marked[k] for k in sorted(marked.keys())]
    tiles: List[np.ndarray] = []
    frame_records: List[Dict[str, Any]] = []

    for mf in sorted_frames:
        actual_vf, rgb = reader.get_frame_rgb(mf.video_frame)
        src_f = compute_source_frame(actual_vf, info)
        time_s, snap = extract_csv_snapshot(df, src_f, info.video_fps, actual_vf)
        if mf.csv_snapshot and not snap:
            snap = dict(mf.csv_snapshot)
        if time_s is None:
            time_s = mf.time_s

        img_name = f"frame_v{actual_vf:06d}_s{src_f:06d}.png"
        img_path = (frames_dir / img_name).resolve()
        cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        tiles.append(
            _build_contact_sheet_tile(
                rgb=rgb,
                video_frame=actual_vf,
                source_frame=src_f,
                time_s=time_s,
                tags=list(mf.tags),
                note=mf.note,
            )
        )
        frame_records.append(
            {
                "video_frame": actual_vf,
                "source_frame": src_f,
                "time_s": time_s,
                "tags": list(mf.tags),
                "note": mf.note,
                "image_path": str(img_path),
                "csv_snapshot": snap,
            }
        )

    contact_sheet_path: Optional[Path] = None
    if tiles:
        ncols = min(3, len(tiles))
        nrows = math.ceil(len(tiles) / ncols)
        th, tw = tiles[0].shape[:2]
        grid = np.full((nrows * th, ncols * tw, 3), (20, 22, 28), dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, ncols)
            if tile.shape[:2] != (th, tw):
                tile = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
            grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
        contact_sheet_path = (frames_dir / "contact_sheet.png").resolve()
        cv2.imwrite(str(contact_sheet_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    exported_at = datetime.now().isoformat(timespec="seconds")
    payload = {
        "schema_version": "1.0",
        "exported_at": exported_at,
        "tracked_video": str(info.tracked_video),
        "csv_path": str(info.csv_path) if info.csv_path else None,
        "raw_video": str(info.raw_video) if info.raw_video else None,
        "video_fps": round(info.video_fps, 4),
        "video_frame_count": info.video_frame_count,
        "video_width": info.video_width,
        "video_height": info.video_height,
        "csv_frame_count": info.csv_frame_count,
        "frame_stride": info.frame_stride,
        "overall_feedback": overall_feedback,
        "contact_sheet_path": str(contact_sheet_path) if contact_sheet_path else None,
        "marked_frames": frame_records,
    }

    lines: List[str] = [
        f"# Tracking Review Feedback: {info.tracked_video.name}",
        "",
        "## Session Metadata",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Tracked Video | [{info.tracked_video.name}](file://{info.tracked_video}) |",
        f"| Companion CSV | {f'[{info.csv_path.name}](file://{info.csv_path})' if info.csv_path else '_None detected_'} |",
        f"| Raw Video | {f'[{info.raw_video.name}](file://{info.raw_video})' if info.raw_video else '_None detected_'} |",
        f"| Video Geometry | `{info.video_width}×{info.video_height}` · `{info.video_frame_count}` frames @ `{info.video_fps:.2f} fps` |",
        f"| Source / CSV Mapping | `{info.csv_frame_count if info.csv_frame_count is not None else 'N/A'}` rows · stride `{info.frame_stride}` (`source_frame = video_frame * {info.frame_stride}`) |",
        f"| Exported At | `{exported_at}` |",
        f"| Contact Sheet | {f'[contact_sheet.png](file://{contact_sheet_path})' if contact_sheet_path else '_No marked frames_'} |",
        "",
        "## Overall Feedback",
        "",
        overall_feedback.strip() if overall_feedback.strip() else "_None provided._",
        "",
        f"## Marked Error Frames ({len(frame_records)})",
        "",
    ]

    if frame_records:
        lines.extend(
            [
                "| Video Frame | Source Frame | Time (s) | Tags | Note | State / Summary | Frame Image |",
                "|---:|---:|---:|---|---|---|---|",
            ]
        )
        for rec in frame_records:
            t_str = f"{rec['time_s']:.3f}" if rec["time_s"] is not None else "N/A"
            tags_str = _escape_md_cell(", ".join(rec["tags"])) if rec["tags"] else "—"
            note_str = _escape_md_cell(rec["note"]) if rec["note"].strip() else "—"
            summary_str = _escape_md_cell(_summarize_snapshot(rec["csv_snapshot"]))
            img_p = Path(rec["image_path"])
            lines.append(
                f"| {rec['video_frame']} | {rec['source_frame']} | {t_str} | {tags_str} | {note_str} | `{summary_str}` | [{img_p.name}](file://{img_p}) |"
            )
    else:
        lines.append("_No individual frames were marked._")

    lines.extend(
        [
            "",
            "## Machine-Readable Payload",
            "",
            "```json",
            json.dumps(payload, indent=2),
            "```",
            "",
        ]
    )

    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def load_feedback_report(md_path: Path) -> Dict[str, Any]:
    """Parse the embedded machine-readable JSON payload from a ``*_feedback.md`` report."""
    p = Path(md_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Feedback file not found: {p}")
    text = p.read_text(encoding="utf-8")
    matches = re.findall(r"```json\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if not matches:
        raise ValueError(f"No fenced ```json payload block found in {p}")
    data = json.loads(matches[-1])
    for req_key in ("tracked_video", "overall_feedback", "marked_frames"):
        if req_key not in data:
            raise ValueError(f"Feedback JSON payload missing required key '{req_key}' in {p}")
    return data


class ReviewApp:
    """Tkinter desktop application for tracked behavioral video inspection & feedback export."""

    def __init__(self, root: tk.Tk, initial_path: Optional[Path] = None) -> None:
        self.root = root
        self.root.title("Spec2Track — Tracked Video Review & Error Marker")
        self.root.geometry("1380x880")
        self.root.minsize(1040, 680)
        self.root.configure(bg=DARK_BG)

        self.info: Optional[CompanionInfo] = None
        self.reader: Optional[VideoReader] = None
        self.df: Optional[pd.DataFrame] = None
        self.marked: Dict[int, MarkedFrame] = {}

        self.current_vf = 0
        self._current_rgb: Optional[np.ndarray] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._last_dir = Path.cwd()
        self._last_exported_md: Optional[Path] = None

        self.playing = False
        self._play_after_id: Optional[str] = None
        self._suppress_tag_callback = False

        self.speed_var = tk.StringVar(value="1x")
        self.jump_mode_var = tk.StringVar(value="Video")
        self.jump_entry_var = tk.StringVar()
        self.note_var = tk.StringVar()
        self.header_info_var = tk.StringVar(value="Open a tracked video (*_tracked.mp4) or feedback report (*_feedback.md) to begin.")
        self.pos_readout_var = tk.StringVar(value="Vid: — | Src: — | t = —")
        self.telemetry_var = tk.StringVar(value="CSV Telemetry: —")
        self.status_var = tk.StringVar(value="Ready.")
        self.tag_vars: Dict[str, tk.BooleanVar] = {t: tk.BooleanVar(value=False) for t in QUICK_TAGS}

        self._configure_styles()
        self._build_ui()
        self._bind_events()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if initial_path is not None:
            p = Path(initial_path).expanduser()
            if p.suffix.lower() == ".md":
                self.load_feedback_file(p)
            else:
                self.open_video(p)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=DARK_BG, foreground=TEXT_FG, font=("Helvetica", 11))
        style.configure("TFrame", background=DARK_BG)
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("TLabel", background=DARK_BG, foreground=TEXT_FG)
        style.configure("Panel.TLabel", background=PANEL_BG, foreground=TEXT_FG)
        style.configure("Muted.TLabel", background=PANEL_BG, foreground=MUTED_FG, font=("Helvetica", 10))
        style.configure("TopMuted.TLabel", background=DARK_BG, foreground=MUTED_FG, font=("Helvetica", 10))
        style.configure("Telemetry.TLabel", background=FIELD_BG, foreground=CYAN_ACCENT, font=("Courier", 10), padding=(8, 5))

        style.configure("TButton", background=CTRL_BG, foreground=TEXT_FG, borderwidth=1, padding=(8, 4))
        style.map("TButton", background=[("active", "#3b4352"), ("pressed", "#495365")])

        style.configure("Accent.TButton", background="#0284c7", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 5))
        style.map("Accent.TButton", background=[("active", "#0369a1")])

        style.configure("Mark.TButton", background="#991b1b", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 4))
        style.map("Mark.TButton", background=[("active", "#dc2626")])

        style.configure("Export.TButton", background="#15803d", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 5))
        style.map("Export.TButton", background=[("active", "#16a34a")])

        style.configure("TCheckbutton", background=PANEL_BG, foreground=TEXT_FG)
        style.map("TCheckbutton", background=[("active", CTRL_BG)])

        style.configure("TEntry", fieldbackground=FIELD_BG, foreground=TEXT_FG, insertcolor=TEXT_FG)
        style.configure("TCombobox", fieldbackground=FIELD_BG, background=CTRL_BG, foreground=TEXT_FG)

        style.configure(
            "Treeview",
            background=FIELD_BG,
            fieldbackground=FIELD_BG,
            foreground=TEXT_FG,
            rowheight=24,
            borderwidth=0,
        )
        style.configure("Treeview.Heading", background=CTRL_BG, foreground=TEXT_FG, font=("Helvetica", 10, "bold"))
        style.map("Treeview", background=[("selected", "#1d4ed8")], foreground=[("selected", "#ffffff")])

    def _build_ui(self) -> None:
        # Top toolbar
        top_bar = ttk.Frame(self.root, padding=(10, 8))
        top_bar.pack(fill=tk.X)

        ttk.Button(top_bar, text="Open Tracked Video…", style="Accent.TButton", command=self._on_open_video_dialog).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top_bar, text="Load Feedback…", command=self._on_load_feedback_dialog).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(top_bar, textvariable=self.header_info_var, style="TopMuted.TLabel").pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Main horizontal paned window
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#0f1115", sashwidth=6, relief=tk.FLAT)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))

        left_pane = ttk.Frame(paned, style="Panel.TFrame", padding=8)
        right_pane = ttk.Frame(paned, style="Panel.TFrame", padding=8)
        paned.add(left_pane, stretch="always", minsize=640)
        paned.add(right_pane, stretch="never", minsize=350)

        # Left Pane: Video canvas
        self.video_canvas = tk.Canvas(left_pane, bg="#0e1014", highlightthickness=1, highlightbackground="#303642")
        self.video_canvas.pack(fill=tk.BOTH, expand=True)

        # Custom timeline canvas with mark ticks
        self.timeline_canvas = tk.Canvas(left_pane, height=36, bg=FIELD_BG, highlightthickness=1, highlightbackground="#303642", cursor="hand2")
        self.timeline_canvas.pack(fill=tk.X, pady=(8, 6))

        # Transport & marking row
        ctrl_row = ttk.Frame(left_pane, style="Panel.TFrame")
        ctrl_row.pack(fill=tk.X, pady=(0, 6))

        for lbl, cmd in (
            ("|<", lambda: self.goto_frame(0)),
            ("-10", lambda: self.step_frames(-10)),
            ("-1", lambda: self.step_frames(-1)),
        ):
            ttk.Button(ctrl_row, text=lbl, width=4, command=cmd).pack(side=tk.LEFT, padx=2)

        self.play_btn = ttk.Button(ctrl_row, text="Play", width=6, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=4)

        for lbl, cmd in (
            ("+1", lambda: self.step_frames(1)),
            ("+10", lambda: self.step_frames(10)),
            (">|", self._goto_end),
        ):
            ttk.Button(ctrl_row, text=lbl, width=4, command=cmd).pack(side=tk.LEFT, padx=2)

        ttk.Combobox(ctrl_row, textvariable=self.speed_var, values=("0.25x", "0.5x", "1x", "2x"), width=5, state="readonly").pack(side=tk.LEFT, padx=(6, 10))

        ttk.Label(ctrl_row, text="Go to:", style="Panel.TLabel").pack(side=tk.LEFT)
        self.jump_entry = ttk.Entry(ctrl_row, textvariable=self.jump_entry_var, width=8)
        self.jump_entry.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Combobox(ctrl_row, textvariable=self.jump_mode_var, values=("Video", "Source"), width=6, state="readonly").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(ctrl_row, text="Go", width=3, command=self._on_jump).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(ctrl_row, textvariable=self.pos_readout_var, style="Panel.TLabel", font=("Courier", 10)).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(ctrl_row, text="Prev [", width=6, command=lambda: self._jump_mark(-1)).pack(side=tk.RIGHT, padx=(2, 0))
        ttk.Button(ctrl_row, text="Next ]", width=6, command=lambda: self._jump_mark(1)).pack(side=tk.RIGHT, padx=(4, 2))
        self.mark_btn = ttk.Button(ctrl_row, text="Mark Frame (M)", style="Mark.TButton", command=self.toggle_mark_current)
        self.mark_btn.pack(side=tk.RIGHT, padx=(6, 2))

        # Tags & Note row
        tag_row = ttk.Frame(left_pane, style="Panel.TFrame")
        tag_row.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(tag_row, text="Tags:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        for tag in QUICK_TAGS:
            ttk.Checkbutton(
                tag_row,
                text=tag,
                variable=self.tag_vars[tag],
                command=lambda t=tag: self._on_tag_toggled(t),
            ).pack(side=tk.LEFT, padx=3)

        ttk.Label(tag_row, text="Note:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(10, 4))
        self.note_entry = ttk.Entry(tag_row, textvariable=self.note_var)
        self.note_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(tag_row, text="Save Note", command=self._save_current_note).pack(side=tk.LEFT)

        # Telemetry bar
        ttk.Label(left_pane, textvariable=self.telemetry_var, style="Telemetry.TLabel", anchor="w").pack(fill=tk.X)

        # Right Pane: Marked error frames table + Overall feedback box
        ttk.Label(right_pane, text="Marked Error Frames", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        ttk.Label(right_pane, text="Click any row to jump to that frame. Double-click or press M to unmark.", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))

        tree_frame = ttk.Frame(right_pane, style="Panel.TFrame")
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        cols = ("vid", "src", "time", "desc")
        self.marks_tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=10)
        self.marks_tree.heading("vid", text="Vid #")
        self.marks_tree.heading("src", text="Src #")
        self.marks_tree.heading("time", text="Time")
        self.marks_tree.heading("desc", text="Tags / Note")
        self.marks_tree.column("vid", width=58, anchor="e", stretch=False)
        self.marks_tree.column("src", width=62, anchor="e", stretch=False)
        self.marks_tree.column("time", width=64, anchor="e", stretch=False)
        self.marks_tree.column("desc", width=180, anchor="w", stretch=True)

        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.marks_tree.yview)
        self.marks_tree.configure(yscrollcommand=tree_scroll.set)
        self.marks_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        tree_btns = ttk.Frame(right_pane, style="Panel.TFrame")
        tree_btns.pack(fill=tk.X, pady=(0, 10))
        ttk.Button(tree_btns, text="Remove Selected", command=self._remove_selected_mark).pack(side=tk.LEFT)
        ttk.Button(tree_btns, text="Clear All", command=self._clear_all_marks).pack(side=tk.LEFT, padx=6)

        ttk.Label(right_pane, text="Overall Description of Problems", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        ttk.Label(
            right_pane,
            text="Describe general issues across the video. Export saves a single .md file + PNG error frames & contact sheet.",
            style="Muted.TLabel",
            wraplength=340,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 4))

        fb_frame = ttk.Frame(right_pane, style="Panel.TFrame")
        fb_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.overall_text = tk.Text(
            fb_frame,
            wrap="word",
            height=9,
            bg=FIELD_BG,
            fg=TEXT_FG,
            insertbackground=TEXT_FG,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#303642",
            font=("Helvetica", 11),
            padx=8,
            pady=6,
        )
        fb_scroll = ttk.Scrollbar(fb_frame, orient=tk.VERTICAL, command=self.overall_text.yview)
        self.overall_text.configure(yscrollcommand=fb_scroll.set)
        self.overall_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        fb_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        export_row = ttk.Frame(right_pane, style="Panel.TFrame")
        export_row.pack(fill=tk.X)
        ttk.Button(export_row, text="Export Feedback (.md)", style="Export.TButton", command=self._on_export_dialog).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(export_row, text="Copy Path", command=self._copy_last_export_path).pack(side=tk.LEFT, padx=(6, 0))

        # Status bar
        status_bar = ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4), foreground=MUTED_FG)
        status_bar.pack(fill=tk.X)

    def _bind_events(self) -> None:
        self.video_canvas.bind("<Configure>", lambda _e: self._redraw_canvas())
        self.timeline_canvas.bind("<Configure>", lambda _e: self._redraw_timeline())
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_drag)
        self.timeline_canvas.bind("<B1-Motion>", self._on_timeline_drag)

        for widget in (self.video_canvas, self.timeline_canvas):
            widget.bind("<MouseWheel>", self._on_mousewheel)
            widget.bind("<Button-4>", lambda e: self._on_linux_wheel(e, 1))
            widget.bind("<Button-5>", lambda e: self._on_linux_wheel(e, -1))

        self.marks_tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.jump_entry.bind("<Return>", lambda _e: (self._on_jump(), self.root.focus_set()))
        self.note_entry.bind("<Return>", lambda _e: (self._save_current_note(), self.root.focus_set()))

        for w in (self.jump_entry, self.note_entry, self.overall_text):
            w.bind("<Escape>", lambda _e: self.root.focus_set())

        self.root.bind("<space>", self._guard_shortcut(self.toggle_play))
        self.root.bind("<Left>", self._guard_shortcut(lambda: self.step_frames(-1)))
        self.root.bind("<Right>", self._guard_shortcut(lambda: self.step_frames(1)))
        self.root.bind("<Shift-Left>", self._guard_shortcut(lambda: self.step_frames(-10)))
        self.root.bind("<Shift-Right>", self._guard_shortcut(lambda: self.step_frames(10)))
        self.root.bind("<Up>", self._guard_shortcut(lambda: self.step_frames(-10)))
        self.root.bind("<Down>", self._guard_shortcut(lambda: self.step_frames(10)))
        self.root.bind("<m>", self._guard_shortcut(self.toggle_mark_current))
        self.root.bind("<M>", self._guard_shortcut(self.toggle_mark_current))
        self.root.bind("<bracketleft>", self._guard_shortcut(lambda: self._jump_mark(-1)))
        self.root.bind("<bracketright>", self._guard_shortcut(lambda: self._jump_mark(1)))

        for seq in ("<Control-s>", "<Command-s>"):
            self.root.bind(seq, lambda _e: self._on_export_dialog())
        for seq in ("<Control-o>", "<Command-o>"):
            self.root.bind(seq, lambda _e: self._on_open_video_dialog())

    def _guard_shortcut(self, fn):
        def _handler(event):
            if isinstance(event.widget, (tk.Text, tk.Entry, ttk.Entry, ttk.Combobox)):
                return None
            fn()
            return "break"

        return _handler

    def _on_mousewheel(self, event) -> None:
        if self.reader is None:
            return
        delta = 1 if event.delta > 0 else -1
        shift = bool(getattr(event, "state", 0) & 0x1)
        step = 10 if shift else 1
        # Scrolling up/away advances or steps backward cleanly (-delta steps intuitive timeline scrub)
        self.step_frames(delta * step)

    def _on_linux_wheel(self, event, direction: int) -> None:
        if self.reader is None:
            return
        shift = bool(getattr(event, "state", 0) & 0x1)
        step = 10 if shift else 1
        self.step_frames(direction * step)

    def _on_open_video_dialog(self) -> None:
        path_str = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Select Tracked Video",
            filetypes=[
                ("Tracked & video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*"),
            ],
        )
        if path_str:
            self.open_video(Path(path_str))

    def _on_load_feedback_dialog(self) -> None:
        path_str = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Load Feedback Report",
            filetypes=[("Feedback Markdown", "*.md"), ("All files", "*.*")],
        )
        if path_str:
            self.load_feedback_file(Path(path_str))

    def open_video(self, video_path: Path, clear_annotations: bool = True) -> bool:
        """Open a tracked video and auto-discover its companion CSV and raw video."""
        self.pause()
        try:
            info = discover_companion_files(video_path)
            new_reader = VideoReader(info.tracked_video)
            df = pd.read_csv(info.csv_path) if info.csv_path is not None else None
        except Exception as exc:
            messagebox.showerror("Open Video Error", str(exc), parent=self.root)
            return False

        if self.reader is not None:
            self.reader.close()

        self.info = info
        self.reader = new_reader
        self.df = df
        self._last_dir = info.tracked_video.parent

        if clear_annotations:
            self.marked.clear()
            self.overall_text.delete("1.0", tk.END)
            self._last_exported_md = None

        csv_tag = info.csv_path.name if info.csv_path else "none"
        self.header_info_var.set(
            f"{info.tracked_video.name} | {info.video_frame_count} frames @ {info.video_fps:.1f} fps | stride={info.frame_stride} | CSV: {csv_tag}"
        )
        self._refresh_marks_tree()
        self.goto_frame(0)
        self.status_var.set(f"Loaded {info.tracked_video}")
        return True

    def load_feedback_file(self, md_path: Path) -> None:
        """Load an exported ``*_feedback.md`` report, opening its video and restoring marks."""
        try:
            payload = load_feedback_report(md_path)
        except Exception as exc:
            messagebox.showerror("Load Feedback Error", str(exc), parent=self.root)
            return

        vpath = Path(payload["tracked_video"])
        if not vpath.is_file():
            # Fallback to sibling video matching base name near md_path if files moved
            candidate = Path(md_path).parent / vpath.name
            if candidate.is_file():
                vpath = candidate

        if not self.open_video(vpath, clear_annotations=True):
            return

        assert self.info is not None
        self.overall_text.delete("1.0", tk.END)
        self.overall_text.insert("1.0", str(payload.get("overall_feedback", "")))

        for item in payload.get("marked_frames", []):
            vf = int(item.get("video_frame", 0))
            vf = max(0, min(self.info.video_frame_count - 1, vf))
            src_f = int(item.get("source_frame", compute_source_frame(vf, self.info)))
            time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, vf)
            if item.get("csv_snapshot") and not snap:
                snap = dict(item["csv_snapshot"])
            self.marked[vf] = MarkedFrame(
                video_frame=vf,
                source_frame=src_f,
                time_s=item.get("time_s", time_s),
                tags=list(item.get("tags", [])),
                note=str(item.get("note", "")),
                csv_snapshot=snap,
            )

        self._last_exported_md = Path(md_path).resolve()
        self._refresh_marks_tree()
        if self.marked:
            self.goto_frame(min(self.marked.keys()))
        else:
            self.goto_frame(0)
        self.status_var.set(f"Loaded feedback report: {self._last_exported_md} ({len(self.marked)} marked frames)")

    def goto_frame(self, vf: int) -> None:
        """Decode and display tracked video frame ``vf`` and update timeline & telemetry."""
        if self.reader is None or self.info is None:
            return
        actual_vf, rgb = self.reader.get_frame_rgb(vf)
        self.current_vf = actual_vf
        self._current_rgb = rgb

        src_f = compute_source_frame(actual_vf, self.info)
        time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, actual_vf)
        t_txt = f"{time_s:.2f} s" if time_s is not None else "N/A"
        self.pos_readout_var.set(f"Vid: {actual_vf} / {max(0, self.info.video_frame_count - 1)} | Src: {src_f} | t = {t_txt}")
        self.telemetry_var.set(f"CSV Telemetry: {_summarize_snapshot(snap)}" if snap else "CSV Telemetry: (no companion CSV)")

        self._sync_frame_annotation_widgets()
        self._redraw_canvas()
        self._redraw_timeline()

    def step_frames(self, delta: int) -> None:
        if self.reader is None:
            return
        self.goto_frame(self.current_vf + int(delta))

    def _goto_end(self) -> None:
        if self.info is None:
            return
        self.goto_frame(max(0, self.info.video_frame_count - 1))

    def _on_jump(self) -> None:
        if self.info is None:
            return
        raw = self.jump_entry_var.get().strip()
        if not raw:
            return
        mode = self.jump_mode_var.get()
        if raw[0] in ("v", "V"):
            mode = "Video"
            raw = raw[1:].strip()
        elif raw[0] in ("s", "S"):
            mode = "Source"
            raw = raw[1:].strip()
        try:
            num = int(raw)
        except ValueError:
            self.status_var.set(f"Invalid frame number: {raw}")
            return
        self.pause()
        vf = num if mode == "Video" else compute_video_frame_from_source(num, self.info)
        self.goto_frame(vf)

    def toggle_play(self) -> None:
        if self.reader is None:
            return
        if self.playing:
            self.pause()
        else:
            if self.info is not None and self.current_vf >= self.info.video_frame_count - 1:
                self.goto_frame(0)
            self.playing = True
            self.play_btn.configure(text="Pause")
            self._schedule_next_play_tick()

    def pause(self) -> None:
        self.playing = False
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except tk.TclError:
                pass
            self._play_after_id = None
        if hasattr(self, "play_btn"):
            self.play_btn.configure(text="Play")

    def _schedule_next_play_tick(self) -> None:
        if not self.playing or self.info is None or self.reader is None:
            return
        speed_txt = self.speed_var.get().rstrip("x")
        try:
            mult = float(speed_txt)
        except ValueError:
            mult = 1.0
        base_fps = min(60.0, max(5.0, self.info.video_fps))
        delay_ms = max(12, int(round(1000.0 / (base_fps * mult))))
        self._play_after_id = self.root.after(delay_ms, self._play_tick)

    def _play_tick(self) -> None:
        self._play_after_id = None
        if not self.playing or self.info is None:
            return
        if self.current_vf >= self.info.video_frame_count - 1:
            self.pause()
            return
        self.goto_frame(self.current_vf + 1)
        self._schedule_next_play_tick()

    def _on_timeline_drag(self, event) -> None:
        if self.info is None or self.info.video_frame_count <= 1:
            return
        w = max(1, self.timeline_canvas.winfo_width())
        pad = 10
        frac = min(1.0, max(0.0, (event.x - pad) / float(max(1, w - 2 * pad))))
        target = int(round(frac * (self.info.video_frame_count - 1)))
        self.pause()
        self.goto_frame(target)

    def _ensure_current_marked(self) -> MarkedFrame:
        assert self.info is not None
        vf = self.current_vf
        if vf not in self.marked:
            src_f = compute_source_frame(vf, self.info)
            time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, vf)
            self.marked[vf] = MarkedFrame(
                video_frame=vf,
                source_frame=src_f,
                time_s=time_s,
                tags=[],
                note=self.note_var.get().strip(),
                csv_snapshot=snap,
            )
        return self.marked[vf]

    def toggle_mark_current(self) -> None:
        if self.info is None:
            return
        vf = self.current_vf
        if vf in self.marked:
            del self.marked[vf]
            self.status_var.set(f"Unmarked video frame {vf}.")
        else:
            mf = self._ensure_current_marked()
            mf.tags = [t for t in QUICK_TAGS if self.tag_vars[t].get()]
            mf.note = self.note_var.get().strip()
            self.status_var.set(f"Marked video frame {vf} (source {mf.source_frame}).")
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _on_tag_toggled(self, _tag: str) -> None:
        if self._suppress_tag_callback or self.info is None:
            return
        mf = self._ensure_current_marked()
        mf.tags = [t for t in QUICK_TAGS if self.tag_vars[t].get()]
        mf.note = self.note_var.get().strip()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _save_current_note(self) -> None:
        if self.info is None:
            return
        mf = self._ensure_current_marked()
        mf.tags = [t for t in QUICK_TAGS if self.tag_vars[t].get()]
        mf.note = self.note_var.get().strip()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()
        self.status_var.set(f"Saved note on video frame {self.current_vf}.")

    def _sync_frame_annotation_widgets(self) -> None:
        self._suppress_tag_callback = True
        try:
            mf = self.marked.get(self.current_vf)
            if mf is not None:
                self.mark_btn.configure(text="Unmark Frame (M)")
                for t, var in self.tag_vars.items():
                    var.set(t in mf.tags)
                self.note_var.set(mf.note)
            else:
                self.mark_btn.configure(text="Mark Frame (M)")
                for var in self.tag_vars.values():
                    var.set(False)
                self.note_var.set("")
        finally:
            self._suppress_tag_callback = False

    def _jump_mark(self, direction: int) -> None:
        if not self.marked:
            return
        keys = sorted(self.marked.keys())
        if direction > 0:
            nxt = [k for k in keys if k > self.current_vf]
            self.goto_frame(nxt[0] if nxt else keys[0])
        else:
            prv = [k for k in keys if k < self.current_vf]
            self.goto_frame(prv[-1] if prv else keys[-1])

    def _refresh_marks_tree(self) -> None:
        for item in self.marks_tree.get_children():
            self.marks_tree.delete(item)
        for vf in sorted(self.marked.keys()):
            mf = self.marked[vf]
            t_str = f"{mf.time_s:.2f}s" if mf.time_s is not None else "N/A"
            parts = []
            if mf.tags:
                parts.append(f"[{', '.join(mf.tags)}]")
            if mf.note.strip():
                parts.append(mf.note.strip())
            desc = " ".join(parts) if parts else "Marked error"
            self.marks_tree.insert("", tk.END, iid=str(vf), values=(mf.video_frame, mf.source_frame, t_str, desc))

    def _on_tree_select(self, _event) -> None:
        sel = self.marks_tree.selection()
        if not sel:
            return
        vf = int(sel[0])
        if vf != self.current_vf:
            self.pause()
            self.goto_frame(vf)

    def _remove_selected_mark(self) -> None:
        sel = self.marks_tree.selection()
        if not sel:
            return
        for iid in sel:
            self.marked.pop(int(iid), None)
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _clear_all_marks(self) -> None:
        if not self.marked:
            return
        self.marked.clear()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _redraw_canvas(self) -> None:
        c = self.video_canvas
        c.delete("all")
        cw = max(1, c.winfo_width())
        ch = max(1, c.winfo_height())

        if self._current_rgb is None:
            c.create_text(
                cw // 2,
                ch // 2,
                text="Open a tracked video (*_tracked.mp4) to inspect frames and mark problems.",
                fill=MUTED_FG,
                font=("Helvetica", 13),
            )
            return

        ih, iw = self._current_rgb.shape[:2]
        scale = min((cw - 8) / float(max(1, iw)), (ch - 8) / float(max(1, ih)))
        scale = max(0.05, scale)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))

        pil_img = Image.fromarray(self._current_rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        c.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor=tk.CENTER)

        mf = self.marked.get(self.current_vf)
        if mf is not None:
            ox = (cw - nw) // 2 + 10
            oy = (ch - nh) // 2 + 10
            badge_parts = ["MARKED ERROR"]
            if mf.tags:
                badge_parts.append(f"[{', '.join(mf.tags)}]")
            if mf.note.strip():
                badge_parts.append(mf.note.strip()[:60])
            txt = "  ".join(badge_parts)
            bw = min(nw - 20, max(160, len(txt) * 8 + 18))
            c.create_rectangle(ox, oy, ox + bw, oy + 28, fill="#991b1b", outline=RED_MARK, width=2)
            c.create_text(ox + 10, oy + 14, text=txt, fill="#ffffff", anchor=tk.W, font=("Helvetica", 10, "bold"))

    def _redraw_timeline(self) -> None:
        tc = self.timeline_canvas
        tc.delete("all")
        w = max(40, tc.winfo_width())
        h = max(20, tc.winfo_height())
        pad = 10
        usable = max(1, w - 2 * pad)
        cy = h // 2

        # Track bar
        tc.create_rectangle(pad, cy - 3, w - pad, cy + 3, fill="#2f3644", outline="")
        if self.info is None or self.info.video_frame_count <= 1:
            return
        denom = float(self.info.video_frame_count - 1)

        # Progress fill
        cur_x = pad + usable * (self.current_vf / denom)
        tc.create_rectangle(pad, cy - 3, cur_x, cy + 3, fill=CYAN_ACCENT, outline="")

        # Marked frame ticks
        for vf in self.marked:
            mx = pad + usable * (vf / denom)
            tc.create_line(mx, 4, mx, h - 4, fill=RED_MARK, width=2)

        # Playhead knob
        tc.create_oval(cur_x - 6, cy - 6, cur_x + 6, cy + 6, fill="#ffffff", outline=CYAN_ACCENT, width=2)

    def _on_export_dialog(self) -> None:
        if self.info is None or self.reader is None:
            messagebox.showinfo("Export Feedback", "Open a video first before exporting feedback.", parent=self.root)
            return

        # Include any unsubmitted note text if current frame is already marked
        if self.current_vf in self.marked:
            self.marked[self.current_vf].note = self.note_var.get().strip()
            self.marked[self.current_vf].tags = [t for t in QUICK_TAGS if self.tag_vars[t].get()]
            self._refresh_marks_tree()

        default_name = f"{self.info.tracked_video.stem}_feedback.md"
        path_str = filedialog.asksaveasfilename(
            parent=self.root,
            initialdir=str(self.info.tracked_video.parent),
            initialfile=default_name,
            defaultextension=".md",
            title="Export Agent-Ready Feedback Report",
            filetypes=[("Markdown feedback report", "*.md")],
        )
        if not path_str:
            return

        overall = self.overall_text.get("1.0", tk.END).strip()
        try:
            out_md = export_feedback_report(
                info=self.info,
                reader=self.reader,
                df=self.df,
                marked=self.marked,
                overall_feedback=overall,
                output_md_path=Path(path_str),
            )
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc), parent=self.root)
            return

        self._last_exported_md = out_md
        self._copy_path_to_clipboard(out_md)
        self.status_var.set(f"Exported {len(self.marked)} frame(s) -> {out_md} (path copied to clipboard)")
        messagebox.showinfo(
            "Feedback Exported",
            f"Saved agent-ready report and error frames:\n{out_md}\n\n(Path copied to clipboard — paste it to Antigravity.)",
            parent=self.root,
        )

    def _copy_last_export_path(self) -> None:
        if self._last_exported_md is None:
            self.status_var.set("No exported feedback report yet.")
            return
        self._copy_path_to_clipboard(self._last_exported_md)
        self.status_var.set(f"Copied path: {self._last_exported_md}")

    def _copy_path_to_clipboard(self, path: Path) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(str(path))
            self.root.update_idletasks()
        except tk.TclError:
            pass

    def close(self) -> None:
        self.pause()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect tracked behavioral videos and export agent-ready error feedback.")
    parser.add_argument("path", nargs="?", type=Path, help="Optional tracked video (*_tracked.mp4) or exported feedback report (*_feedback.md)")
    args = parser.parse_args()

    root = tk.Tk()
    app = ReviewApp(root, initial_path=args.path)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
