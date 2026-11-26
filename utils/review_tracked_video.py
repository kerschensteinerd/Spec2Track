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
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    "zone",
    "in_shelter",
    "sync_flash",
    "stim_epoch",
    "blink",
    "region",
    "quadrant",
    "compartment",
)

PREFERRED_NUMERIC_COLS = (
    "left_eye_rel_deg",
    "right_eye_rel_deg",
    "conjugate_eye_angle_deg",
    "tail_bend_sum_deg",
    "tail_tip_angle_deg",
    "tail_length_iod",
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
    "fit_rmse_px",
    "x_cm",
    "y_cm",
    "z_cm",
    "speed_cm_s",
    "distance_to_shelter_cm",
)

SKIP_NUMERIC_COLS = {"frame", "time_s"}


@dataclass
class AssayProfile:
    """Adaptive reviewer configuration tailored to an assay and its tracked structures."""

    assay_id: str
    label: str
    tracked_structures: List[str]
    quick_tags: List[str]
    state_cols: Tuple[str, ...]
    numeric_cols: Tuple[str, ...]
    is_auto_generic: bool = False


ASSAY_PRESETS: "OrderedDict[str, AssayProfile]" = OrderedDict(
    [
        (
            "zfish_larva",
            AssayProfile(
                assay_id="zfish_larva",
                label="Zebrafish Larval OKR & Tail",
                tracked_structures=["Left Eye", "Right Eye", "Head", "Tail (9 pts)"],
                quick_tags=[
                    "Left Eye",
                    "Right Eye",
                    "Tail Base/Mid",
                    "Tail Tip/Flick",
                    "Sync Flash",
                    "Stage Shift",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=(
                    "tracking_state",
                    "eye_tracking_state",
                    "tail_tracking_state",
                    "sync_flash",
                    "stim_epoch",
                ),
                numeric_cols=(
                    "left_eye_rel_deg",
                    "right_eye_rel_deg",
                    "conjugate_eye_angle_deg",
                    "tail_tip_angle_deg",
                    "tail_bend_sum_deg",
                    "tail_length_iod",
                    "left_eye_corr",
                    "right_eye_corr",
                ),
            ),
        ),
        (
            "zfish_adult",
            AssayProfile(
                assay_id="zfish_adult",
                label="Zebrafish Adult OKR (Head & Eyes)",
                tracked_structures=["Head (3-DOF)", "Left Eye", "Right Eye"],
                quick_tags=[
                    "Head Pose",
                    "Left Eye",
                    "Right Eye",
                    "Struggle/Blur",
                    "Sync Flash",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=(
                    "tracking_state",
                    "head_tracking_state",
                    "eye_tracking_state",
                    "sync_flash",
                    "stim_epoch",
                ),
                numeric_cols=(
                    "head_dtheta_deg",
                    "head_corr",
                    "left_eye_rel_deg",
                    "right_eye_rel_deg",
                    "conjugate_eye_angle_deg",
                    "eye_vergence_deg",
                    "left_eye_corr",
                    "right_eye_corr",
                ),
            ),
        ),
        (
            "zfish_rheotaxis",
            AssayProfile(
                assay_id="zfish_rheotaxis",
                label="Zebrafish Rheotaxis",
                tracked_structures=["Head", "Eyes", "Heading", "Tail (9 pts)"],
                quick_tags=[
                    "Head/Eyes",
                    "Heading",
                    "Tail",
                    "Water Flow",
                    "Boundary",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "head_tracking_state", "tail_tracking_state", "water_flow"),
                numeric_cols=(
                    "head_x_mm",
                    "head_y_mm",
                    "head_speed_mm_s",
                    "heading_deg",
                    "heading_rel_flow_deg",
                    "tail_length_mm",
                    "tail_tip_angle_deg",
                    "tail_max_curvature_rad_mm",
                ),
            ),
        ),
        (
            "pupil",
            AssayProfile(
                assay_id="pupil",
                label="Pupil Tracking",
                tracked_structures=["Pupil Center", "Pupil Ellipse"],
                quick_tags=[
                    "Pupil Center",
                    "Pupil Size/Fit",
                    "Blink/Eyelid",
                    "Glint/Reflection",
                    "Lighting/Stimulus",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "visible_light"),
                numeric_cols=(
                    "pupil_diam_px",
                    "pupil_x_px",
                    "pupil_y_px",
                    "pupil_major_px",
                    "pupil_minor_px",
                    "fit_rmse_px",
                    "stim_brightness_delta",
                ),
            ),
        ),
        (
            "predation",
            AssayProfile(
                assay_id="predation",
                label="Mouse-Cricket Predation",
                tracked_structures=["Mouse Body", "Mouse Nose", "Cricket"],
                quick_tags=[
                    "Mouse Body",
                    "Mouse Nose/Heading",
                    "Cricket",
                    "ID Swap",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "mouse_tracking_state", "cricket_tracking_state"),
                numeric_cols=(
                    "mouse_x_cm",
                    "mouse_y_cm",
                    "mouse_heading_deg",
                    "cricket_x_cm",
                    "cricket_y_cm",
                    "nose_cricket_dist_cm",
                    "mouse_cricket_dist_cm",
                    "heading_rel_cricket_deg",
                ),
            ),
        ),
        (
            "looming",
            AssayProfile(
                assay_id="looming",
                label="Visual Looming & Shelter",
                tracked_structures=["Mouse Body", "Heading"],
                quick_tags=[
                    "Mouse Position",
                    "Heading",
                    "Shelter",
                    "Stimulus",
                    "Boundary",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "stimulus", "in_shelter"),
                numeric_cols=("x_cm", "y_cm", "heading_deg", "speed_cm_s", "distance_to_shelter_cm"),
            ),
        ),
        (
            "pole_descent",
            AssayProfile(
                assay_id="pole_descent",
                label="Pole Descent (3D)",
                tracked_structures=["Mouse (3D)", "Pole Angle", "Zone/Quadrant"],
                quick_tags=[
                    "Mouse Position",
                    "3D / Height (Z)",
                    "Pole Angle",
                    "Zone/Quadrant",
                    "Boundary",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "region", "quadrant", "zone"),
                numeric_cols=("z_cm", "pole_angle_deg", "angle_to_shallow_deg", "x_cm", "y_cm", "radial_cm"),
            ),
        ),
        (
            "h_box",
            AssayProfile(
                assay_id="h_box",
                label="H-Box Place Preference",
                tracked_structures=["Mouse Body", "Zone"],
                quick_tags=[
                    "Mouse Position",
                    "Zone/Compartment",
                    "Lighting",
                    "Boundary",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "zone", "visible_light"),
                numeric_cols=("x_cm", "y_cm"),
            ),
        ),
        (
            "open_field",
            AssayProfile(
                assay_id="open_field",
                label="Open Field",
                tracked_structures=["Mouse Body"],
                quick_tags=[
                    "Mouse Position",
                    "Lighting",
                    "Boundary",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "visible_light"),
                numeric_cols=("x_cm", "y_cm"),
            ),
        ),
        (
            "generic",
            AssayProfile(
                assay_id="generic",
                label="Generic / Custom",
                tracked_structures=["Tracked Target"],
                quick_tags=list(QUICK_TAGS),
                state_cols=("tracking_state",),
                numeric_cols=(),
            ),
        ),
    ]
)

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


def _dedup_preserve(items: Sequence[str], max_items: Optional[int] = None) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        s = str(item).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def _synthesize_generic_profile(csv_columns: Sequence[str]) -> AssayProfile:
    """Infer tracked structures, quick tags, and telemetry columns from an unknown CSV schema."""
    cols = [str(c) for c in csv_columns]
    col_set = set(cols)
    cols_l = {c.lower(): c for c in cols}

    # Find indexed multi-point chains (e.g. tail_0_x_px..tail_8_x_px, spine_0_x_mm..spine_5_x_mm)
    chains: "OrderedDict[str, Tuple[str, set[int]]]" = OrderedDict()
    single_xy: "OrderedDict[str, str]" = OrderedDict()

    for c in cols:
        m_idx = re.match(r"^([A-Za-z][A-Za-z0-9_]*)_(\d+)_x_(px|mm|cm)$", c)
        if m_idx:
            prefix, idx_s, unit = m_idx.groups()
            y_col = f"{prefix}_{idx_s}_y_{unit}"
            if y_col in col_set:
                if prefix not in chains:
                    chains[prefix] = (unit, set())
                chains[prefix][1].add(int(idx_s))
            continue

        m_xy = re.match(r"^(.+?)_x_(px|mm|cm)$", c)
        if m_xy:
            prefix, unit = m_xy.groups()
            y_col = f"{prefix}_y_{unit}"
            if y_col in col_set:
                single_xy[prefix] = unit

    if "x_cm" in col_set and "y_cm" in col_set and "target" not in single_xy:
        single_xy["target"] = "cm"
    if "x_px" in col_set and "y_px" in col_set and "target" not in single_xy:
        single_xy["target"] = "px"

    structures: List[str] = []
    tags: List[str] = []
    for prefix in single_xy:
        pretty = "Target" if prefix == "target" else prefix.replace("_", " ").title()
        structures.append(pretty)
        tags.append(pretty if len(pretty) <= 18 else pretty.split()[0])

    for prefix, (_unit, idxs) in chains.items():
        pretty = prefix.replace("_", " ").title()
        structures.append(f"{pretty} ({len(idxs)} pts)")
        tags.append(pretty)

    if any("heading" in c.lower() or "angle" in c.lower() or "yaw" in c.lower() for c in cols):
        structures.append("Heading / Angle")
        tags.append("Heading/Angle")

    if any("major" in c.lower() or "minor" in c.lower() or "diam" in c.lower() or "radius" in c.lower() for c in cols):
        structures.append("Size / Ellipse")
        tags.append("Size/Fit")

    if any(k in c.lower() for c in cols for k in ("zone", "region", "quadrant", "compartment", "shelter")):
        structures.append("Zone / ROI")
        tags.append("Zone/ROI")

    if any(k in c.lower() for c in cols for k in ("stimulus", "stim_", "sync_flash", "visible_light")):
        tags.append("Stimulus/Light")

    if "z_cm" in cols_l or "z_mm" in cols_l:
        structures.append("3D Height (Z)")
        tags.append("Height (Z)")

    if not structures:
        structures = ["Tracked Target"]

    tags.extend(["Lost/Jump", "Not Present", "Occlusion"])
    quick_tags = _dedup_preserve(tags, max_items=8)

    state_cols = tuple(
        c for c in cols if any(tok in c.lower() for tok in STATE_COL_TOKENS)
    )
    skip_coords = {
        c
        for c in cols
        if re.match(r"^[A-Za-z][A-Za-z0-9_]*_\d+_[xy]_(px|mm|cm)$", c)
    }
    numeric_cols: List[str] = []
    for c in cols:
        cl = c.lower()
        if c in state_cols or c in skip_coords or cl in SKIP_NUMERIC_COLS:
            continue
        if cl.endswith(("_x_px", "_y_px", "_x_mm", "_y_mm", "_x_cm", "_y_cm", "_deg", "_cm_s", "_mm_s", "_rad", "_iod", "_px", "_mm", "_cm", "_rmse")):
            numeric_cols.append(c)
            if len(numeric_cols) >= 8:
                break

    return AssayProfile(
        assay_id="generic",
        label="Custom / Auto Schema",
        tracked_structures=_dedup_preserve(structures),
        quick_tags=quick_tags,
        state_cols=state_cols,
        numeric_cols=tuple(numeric_cols),
        is_auto_generic=True,
    )


def _count_chain_points(col_set: set[str], prefix: str = "tail") -> int:
    idxs = set()
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)_x_(px|mm|cm)$")
    for c in col_set:
        m = pat.match(c)
        if m:
            idx_s, unit = m.groups()
            if f"{prefix}_{idx_s}_y_{unit}" in col_set:
                idxs.add(int(idx_s))
    return len(idxs)


def detect_assay_profile(
    csv_columns: Sequence[str],
    video_path: Optional[Path] = None,
) -> AssayProfile:
    """Detect behavioral assay & tracked structures from CSV schema (or filename fallback)."""
    cols = [str(c) for c in csv_columns if str(c).strip()]
    col_set = set(cols)

    matched_id: Optional[str] = None
    if col_set:
        if "head_dtheta_deg" in col_set or "head_corr" in col_set:
            matched_id = "zfish_adult"
        elif (
            "left_eye_angle_deg" in col_set
            or "left_eye_rel_deg" in col_set
            or "eye_vergence_deg" in col_set
            or ("left_eye_x_px" in col_set and "right_eye_x_px" in col_set)
        ):
            matched_id = "zfish_larva"
        elif ("head_x_mm" in col_set and "tail_0_x_mm" in col_set) or "water_flow" in col_set:
            matched_id = "zfish_rheotaxis"
        elif "cricket_x_cm" in col_set and ("mouse_x_cm" in col_set or "dunnart_x_cm" in col_set):
            matched_id = "predation"
        elif "distance_to_shelter_cm" in col_set or ("stimulus" in col_set and "in_shelter" in col_set):
            matched_id = "looming"
        elif ("u_px" in col_set and "v_px" in col_set and "z_cm" in col_set) or "pole_angle_deg" in col_set:
            matched_id = "pole_descent"
        elif ("pupil_x_px" in col_set and "pupil_y_px" in col_set) or "pupil_diam_px" in col_set:
            matched_id = "pupil"
        elif "x_cm" in col_set and "y_cm" in col_set and "zone" in col_set:
            matched_id = "h_box"
        elif "x_cm" in col_set and "y_cm" in col_set and "visible_light" in col_set:
            matched_id = "open_field"
        else:
            return _synthesize_generic_profile(cols)
    elif video_path is not None:
        tok = str(video_path).lower()
        if "zfish_adult" in tok or "adult" in tok:
            matched_id = "zfish_adult"
        elif "zfish_larva" in tok or "larva" in tok:
            matched_id = "zfish_larva"
        elif "rheotaxis" in tok:
            matched_id = "zfish_rheotaxis"
        elif "pupil" in tok:
            matched_id = "pupil"
        elif "predation" in tok or "cricket" in tok:
            matched_id = "predation"
        elif "looming" in tok:
            matched_id = "looming"
        elif "pole_descent" in tok or "pole" in tok:
            matched_id = "pole_descent"
        elif "h_box" in tok or "hbox" in tok:
            matched_id = "h_box"
        elif "open_field" in tok or "openfield" in tok:
            matched_id = "open_field"
        else:
            matched_id = "generic"
    else:
        matched_id = "generic"

    base = ASSAY_PRESETS[matched_id]
    prof = replace(
        base,
        tracked_structures=list(base.tracked_structures),
        quick_tags=list(base.quick_tags),
    )
    if not col_set:
        return prof

    # Dynamically refine known presets to match exact tracked structures in CSV
    if matched_id == "zfish_larva":
        has_le = "left_eye_x_px" in col_set or "left_eye_angle_deg" in col_set
        has_re = "right_eye_x_px" in col_set or "right_eye_angle_deg" in col_set
        has_head = "head_x_px" in col_set or "head_angle_deg" in col_set
        n_tail = _count_chain_points(col_set, "tail")
        structs: List[str] = []
        if has_le:
            structs.append("Left Eye")
        if has_re:
            structs.append("Right Eye")
        if has_head:
            structs.append("Head")
        if n_tail > 0:
            structs.append(f"Tail ({n_tail} pts)")
        if structs:
            prof.tracked_structures = structs

        tags = list(prof.quick_tags)
        if not has_le and "Left Eye" in tags:
            tags.remove("Left Eye")
        if not has_re and "Right Eye" in tags:
            tags.remove("Right Eye")
        if n_tail == 0:
            tags = [t for t in tags if t not in ("Tail Base/Mid", "Tail Tip/Flick")]
        if "sync_flash" not in col_set and "Sync Flash" in tags:
            tags.remove("Sync Flash")
        if "stage_dx_px" not in col_set and "Stage Shift" in tags:
            tags.remove("Stage Shift")
        prof.quick_tags = tags

    elif matched_id == "zfish_rheotaxis":
        n_tail = _count_chain_points(col_set, "tail")
        structs = ["Head"]
        if "left_eye_x_mm" in col_set or "right_eye_x_mm" in col_set:
            structs.append("Eyes")
        if "heading_deg" in col_set:
            structs.append("Heading")
        if n_tail > 0:
            structs.append(f"Tail ({n_tail} pts)")
        prof.tracked_structures = structs

        tags = list(prof.quick_tags)
        if n_tail == 0 and "Tail" in tags:
            tags.remove("Tail")
        if "water_flow" not in col_set and "Water Flow" in tags:
            tags.remove("Water Flow")
        prof.quick_tags = tags

    elif matched_id == "predation" and "dunnart_x_cm" in col_set and "mouse_x_cm" not in col_set:
        prof.label = "Dunnart-Cricket Predation"
        prof.tracked_structures = [s.replace("Mouse", "Dunnart") for s in prof.tracked_structures]
        prof.quick_tags = [t.replace("Mouse", "Dunnart") for t in prof.quick_tags]
        prof.state_cols = tuple(c.replace("mouse_", "dunnart_") for c in prof.state_cols)
        prof.numeric_cols = tuple(c.replace("mouse_", "dunnart_") for c in prof.numeric_cols)

    elif matched_id == "pupil":
        if "visible_light" not in col_set and "stim_brightness_delta" not in col_set:
            prof.quick_tags = [t for t in prof.quick_tags if t != "Lighting/Stimulus"]

    return prof


def _coalesce_video_frames(source_indices: Sequence[int], info: CompanionInfo, min_gap: int = 2) -> List[int]:
    vfs = sorted({compute_video_frame_from_source(int(idx), info) for idx in source_indices})
    if min_gap <= 1 or len(vfs) <= 1:
        return vfs
    out = [vfs[0]]
    for vf in vfs[1:]:
        if vf - out[-1] >= min_gap:
            out.append(vf)
    return out


def _find_transitions(series: pd.Series, info: CompanionInfo) -> List[int]:
    vals = series.fillna("<NA>").astype(str).to_numpy()
    if len(vals) < 2:
        return []
    chg = np.where(vals[1:] != vals[:-1])[0] + 1
    return _coalesce_video_frames(chg.tolist(), info, min_gap=2)


def _find_peak_frames(values: np.ndarray, threshold: float, info: CompanionInfo, min_gap: int = 4) -> List[int]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0 or not np.isfinite(threshold):
        return []
    above = np.isfinite(arr) & (arr >= threshold)
    if not above.any():
        return []
    # Local peaks within the thresholded mask (or isolated spikes)
    peaks: List[int] = []
    n = len(arr)
    for i in np.where(above)[0]:
        left_ok = (i == 0) or (not np.isfinite(arr[i - 1])) or (arr[i] >= arr[i - 1])
        right_ok = (i == n - 1) or (not np.isfinite(arr[i + 1])) or (arr[i] >= arr[i + 1])
        if left_ok and right_ok:
            peaks.append(int(i))
    if not peaks:
        peaks = [int(i) for i in np.where(above)[0]]
    return _coalesce_video_frames(peaks, info, min_gap=min_gap)


def _find_flagged_rows(
    df: pd.DataFrame,
    cols: Sequence[str],
    ignore_vals: set[str] | None = None,
) -> List[int]:
    ok_vals = {"visible", "ok", "tracked", "present", ""}
    ign = set(ignore_vals or ())
    mask = np.zeros(len(df), dtype=bool)
    for col in cols:
        if col not in df.columns:
            continue
        ser = df[col]
        is_na = ser.isna().to_numpy()
        vals = ser.fillna("").astype(str).str.strip().str.lower().to_numpy()
        bad = (~is_na) & (~np.isin(vals, list(ok_vals | ign)))
        mask |= bad
    return np.where(mask)[0].tolist()


def compute_assay_events(
    df: Optional[pd.DataFrame],
    info: CompanionInfo,
    profile: AssayProfile,
) -> "OrderedDict[str, List[int]]":
    """Compute sorted video-frame jump lists for assay-specific events and potential errors."""
    events: "OrderedDict[str, List[int]]" = OrderedDict()
    if df is None or len(df) == 0:
        return events

    aid = profile.assay_id
    cols = set(df.columns)

    if aid == "zfish_larva":
        if "sync_flash" in cols:
            flash_idx = np.where(df["sync_flash"].fillna("").astype(str).str.upper().eq("ON").to_numpy())[0]
            events["Sync Flash"] = _coalesce_video_frames(flash_idx.tolist(), info, min_gap=3)

        eye_flag_cols = [c for c in ("eye_tracking_state",) if c in cols]
        if eye_flag_cols:
            events["Eye Low-Conf / Occluded"] = _coalesce_video_frames(
                _find_flagged_rows(df, eye_flag_cols, ignore_vals={"flash"}), info, min_gap=2
            )

        tail_flag_cols = [c for c in ("tail_tracking_state",) if c in cols]
        if tail_flag_cols:
            events["Tail Partial / Occluded"] = _coalesce_video_frames(
                _find_flagged_rows(df, tail_flag_cols, ignore_vals={"flash"}), info, min_gap=3
            )

        if "tail_bend_sum_deg" in cols or "tail_tip_angle_deg" in cols:
            sig = np.abs(
                pd.to_numeric(
                    df["tail_bend_sum_deg"] if "tail_bend_sum_deg" in cols else df["tail_tip_angle_deg"],
                    errors="coerce",
                ).to_numpy()
            )
            fin = sig[np.isfinite(sig)]
            if len(fin) > 10:
                thr = max(float(np.percentile(fin, 95)), 8.0)
                events["Tail Flick (Top 5%)"] = _find_peak_frames(sig, thr, info, min_gap=3)

        if "left_eye_vel_deg_s" in cols and "right_eye_vel_deg_s" in cols:
            vl = np.abs(pd.to_numeric(df["left_eye_vel_deg_s"], errors="coerce").to_numpy())
            vr = np.abs(pd.to_numeric(df["right_eye_vel_deg_s"], errors="coerce").to_numpy())
            spd = np.fmax(np.nan_to_num(vl, nan=-1.0), np.nan_to_num(vr, nan=-1.0))
            spd = np.where(spd >= 0.0, spd, np.nan)
            fin = spd[np.isfinite(spd)]
            if len(fin) > 10:
                thr = max(float(np.percentile(fin, 98)), 15.0)
                events["Eye Saccade (Top 2%)"] = _find_peak_frames(spd, thr, info, min_gap=3)

        if "stage_dx_px" in cols and "stage_dy_px" in cols:
            sd = np.hypot(
                pd.to_numeric(df["stage_dx_px"], errors="coerce").to_numpy(),
                pd.to_numeric(df["stage_dy_px"], errors="coerce").to_numpy(),
            )
            events["Large Stage Shift"] = _find_peak_frames(sd, 2.5, info, min_gap=3)

    elif aid == "zfish_adult":
        if "sync_flash" in cols:
            flash_idx = np.where(df["sync_flash"].fillna("").astype(str).str.upper().eq("ON").to_numpy())[0]
            events["Sync Flash"] = _coalesce_video_frames(flash_idx.tolist(), info, min_gap=3)

        st_col = "head_tracking_state" if "head_tracking_state" in cols else ("tracking_state" if "tracking_state" in cols else "")
        if st_col:
            str_idx = np.where(df[st_col].fillna("").astype(str).str.strip().str.lower().eq("struggle").to_numpy())[0]
            events["Struggle / Blur"] = _coalesce_video_frames(str_idx.tolist(), info, min_gap=3)

        if "eye_tracking_state" in cols:
            events["Eye Low-Conf / Occluded"] = _coalesce_video_frames(
                _find_flagged_rows(df, ["eye_tracking_state"], ignore_vals={"flash", "struggle"}), info, min_gap=2
            )

        if "left_eye_vel_deg_s" in cols and "right_eye_vel_deg_s" in cols:
            vl = np.abs(pd.to_numeric(df["left_eye_vel_deg_s"], errors="coerce").to_numpy())
            vr = np.abs(pd.to_numeric(df["right_eye_vel_deg_s"], errors="coerce").to_numpy())
            spd = np.fmax(np.nan_to_num(vl, nan=-1.0), np.nan_to_num(vr, nan=-1.0))
            spd = np.where(spd >= 0.0, spd, np.nan)
            fin = spd[np.isfinite(spd)]
            if len(fin) > 10:
                thr = max(float(np.percentile(fin, 98)), 15.0)
                events["Eye Saccade (Top 2%)"] = _find_peak_frames(spd, thr, info, min_gap=3)

        if "head_dtheta_deg" in cols or ("head_dx_px" in cols and "head_dy_px" in cols):
            dt = (
                np.abs(pd.to_numeric(df["head_dtheta_deg"], errors="coerce").to_numpy())
                if "head_dtheta_deg" in cols
                else np.zeros(len(df), dtype=np.float64)
            )
            hd = (
                np.hypot(
                    pd.to_numeric(df["head_dx_px"], errors="coerce").to_numpy(),
                    pd.to_numeric(df["head_dy_px"], errors="coerce").to_numpy(),
                )
                if ("head_dx_px" in cols and "head_dy_px" in cols)
                else np.zeros(len(df), dtype=np.float64)
            )
            bad_h = np.where((np.isfinite(dt) & (dt >= 5.0)) | (np.isfinite(hd) & (hd >= 15.0)))[0]
            events["Large Head Shift / Tilt"] = _coalesce_video_frames(bad_h.tolist(), info, min_gap=5)

    elif aid == "zfish_rheotaxis":
        if "water_flow" in cols:
            events["Water Flow Change"] = _find_transitions(df["water_flow"], info)
        flag_cols = [c for c in ("head_tracking_state", "tail_tracking_state", "tracking_state") if c in cols]
        if flag_cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, flag_cols), info, min_gap=2)
        if "tail_tip_angle_deg" in cols:
            sig = np.abs(pd.to_numeric(df["tail_tip_angle_deg"], errors="coerce").to_numpy())
            fin = sig[np.isfinite(sig)]
            if len(fin) > 10:
                events["Large Tail Bend (Top 5%)"] = _find_peak_frames(sig, max(float(np.percentile(fin, 95)), 12.0), info, min_gap=3)

    elif aid == "pupil":
        flag_cols = [c for c in ("tracking_state",) if c in cols]
        if flag_cols:
            events["Blink / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, flag_cols), info, min_gap=2)
        if "fit_rmse_px" in cols:
            rmse = pd.to_numeric(df["fit_rmse_px"], errors="coerce").to_numpy()
            fin = rmse[np.isfinite(rmse)]
            if len(fin) > 10:
                events["High Fit RMSE (Top 5%)"] = _find_peak_frames(rmse, float(np.percentile(fin, 95)), info, min_gap=3)
        if "visible_light" in cols:
            events["Light Change"] = _find_transitions(df["visible_light"], info)

    elif aid == "predation":
        m_col = "dunnart_tracking_state" if "dunnart_tracking_state" in cols else "mouse_tracking_state"
        if m_col in cols:
            lbl = "Dunnart Flagged" if m_col.startswith("dunnart") else "Mouse Flagged"
            events[lbl] = _coalesce_video_frames(_find_flagged_rows(df, [m_col]), info, min_gap=2)
        if "cricket_tracking_state" in cols:
            events["Cricket Flagged"] = _coalesce_video_frames(_find_flagged_rows(df, ["cricket_tracking_state"]), info, min_gap=2)
        dist_col = "nose_cricket_dist_cm" if "nose_cricket_dist_cm" in cols else ("mouse_cricket_dist_cm" if "mouse_cricket_dist_cm" in cols else "")
        if dist_col:
            d = pd.to_numeric(df[dist_col], errors="coerce").to_numpy()
            inv = np.where(np.isfinite(d) & (d <= 5.0), 5.0 - d, np.nan)
            events["Close Approach (<5 cm)"] = _find_peak_frames(inv, 0.01, info, min_gap=5)

    elif aid == "looming":
        if "stimulus" in cols:
            vals = df["stimulus"].fillna("").astype(str).str.strip().str.lower().to_numpy()
            if len(vals) >= 2:
                active_on = (~np.isin(vals, ["off", "none", "0", "false", ""]))
                onsets = np.where(active_on[1:] & (~active_on[:-1]))[0] + 1
                if len(onsets) == 0:
                    events["Stimulus Change"] = _find_transitions(df["stimulus"], info)
                else:
                    events["Stimulus Onset"] = _coalesce_video_frames(onsets.tolist(), info, min_gap=3)
        if "in_shelter" in cols:
            events["Shelter Entry / Exit"] = _find_transitions(df["in_shelter"], info)
        if "tracking_state" in cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, ["tracking_state"]), info, min_gap=2)

    elif aid == "pole_descent":
        for col, lbl in (("region", "Region Change"), ("zone", "Zone Change"), ("quadrant", "Quadrant Change")):
            if col in cols:
                events[lbl] = _find_transitions(df[col], info)
        if "tracking_state" in cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, ["tracking_state"]), info, min_gap=2)

    elif aid in ("h_box", "open_field"):
        if "zone" in cols:
            events["Zone Change"] = _find_transitions(df["zone"], info)
        if "visible_light" in cols:
            events["Light Change"] = _find_transitions(df["visible_light"], info)
        if "tracking_state" in cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, ["tracking_state"]), info, min_gap=2)

    else:
        state_flag_cols = [c for c in profile.state_cols if "tracking_state" in c.lower() or c.lower().endswith("_state")]
        if state_flag_cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, state_flag_cols), info, min_gap=2)
        for col in profile.state_cols:
            if col not in state_flag_cols and col in cols:
                pretty = col.replace("_", " ").title()
                events[f"{pretty} Change"] = _find_transitions(df[col], info)

    return OrderedDict((k, v) for k, v in events.items() if v)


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
    profile: Optional[AssayProfile] = None,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Extract frame timestamp and key state/kinematic fields adapted to ``profile``."""
    fallback_t = round(float(video_frame) / max(fps, 1e-6), 4)
    if df is None or len(df) == 0:
        return fallback_t, {}

    if profile is None:
        profile = detect_assay_profile([str(c) for c in df.columns])

    row_idx = max(0, min(len(df) - 1, int(source_frame)))
    row = df.iloc[row_idx]

    time_s = fallback_t
    if "time_s" in df.columns:
        t_raw = row["time_s"]
        if pd.notna(t_raw) and math.isfinite(float(t_raw)):
            time_s = round(float(t_raw), 4)

    snap: Dict[str, Any] = {}
    for col in profile.state_cols:
        if col in df.columns:
            snap[col] = _clean_json_value(row[col])
    for col in df.columns:
        sname = str(col)
        if sname in snap:
            continue
        if any(tok in sname.lower() for tok in STATE_COL_TOKENS):
            snap[sname] = _clean_json_value(row[col])

    num_count = 0
    num_candidates = list(profile.numeric_cols) + [c for c in PREFERRED_NUMERIC_COLS if c not in profile.numeric_cols]
    for col in num_candidates:
        if col in df.columns and col not in snap:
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


def _fmt_snap_val(val: Any) -> str:
    if val is None:
        return "NaN"
    if isinstance(val, float):
        s = f"{val:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return str(val)


def _summarize_snapshot(snap: Dict[str, Any], max_items: int = 7) -> str:
    if not snap:
        return "—"
    return ", ".join(f"{k}={_fmt_snap_val(v)}" for k, v in list(snap.items())[:max_items])


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def export_feedback_report(
    info: CompanionInfo,
    reader: VideoReader,
    df: Optional[pd.DataFrame],
    marked: Dict[int, MarkedFrame],
    overall_feedback: str,
    output_md_path: Path,
    profile: Optional[AssayProfile] = None,
) -> Path:
    """Save lossless error-frame PNGs, a labeled contact sheet, and an agent-ready Markdown report."""
    if profile is None:
        profile = detect_assay_profile(info.csv_columns, info.tracked_video)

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
        time_s, snap = extract_csv_snapshot(df, src_f, info.video_fps, actual_vf, profile=profile)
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
        "schema_version": "1.1",
        "exported_at": exported_at,
        "assay_id": profile.assay_id,
        "assay_label": profile.label,
        "tracked_structures": list(profile.tracked_structures),
        "available_tags": list(profile.quick_tags),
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

    structs_txt = ", ".join(profile.tracked_structures) if profile.tracked_structures else "—"
    lines: List[str] = [
        f"# Tracking Review Feedback: {info.tracked_video.name}",
        "",
        "## Session Metadata",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Tracked Video | [{info.tracked_video.name}](file://{info.tracked_video}) |",
        f"| Assay | {profile.label} (`{profile.assay_id}`) |",
        f"| Tracked Structures | {structs_txt} |",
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

        self.profile: AssayProfile = ASSAY_PRESETS["generic"]
        self.auto_profile: AssayProfile = ASSAY_PRESETS["generic"]
        self.active_tags: List[str] = list(self.profile.quick_tags)
        self.assay_events: "OrderedDict[str, List[int]]" = OrderedDict()

        self.speed_var = tk.StringVar(value="1x")
        self.jump_mode_var = tk.StringVar(value="Video")
        self.jump_entry_var = tk.StringVar()
        self.assay_var = tk.StringVar(value=f"Auto: {self.profile.label}")
        self.event_var = tk.StringVar(value="No CSV events")
        self.note_var = tk.StringVar()
        self.header_info_var = tk.StringVar(value="Open a tracked video (*_tracked.mp4) or feedback report (*_feedback.md) to begin.")
        self.pos_readout_var = tk.StringVar(value="Vid: — | Src: — | t = —")
        self.telemetry_var = tk.StringVar(value="CSV Telemetry: —")
        self.status_var = tk.StringVar(value="Ready.")
        self.tag_vars: Dict[str, tk.BooleanVar] = {}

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
        ttk.Label(top_bar, text="Assay:", style="TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.assay_combo = ttk.Combobox(
            top_bar,
            textvariable=self.assay_var,
            values=[f"Auto: {self.auto_profile.label}"] + [p.label for p in ASSAY_PRESETS.values()],
            width=28,
            state="readonly",
        )
        self.assay_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.assay_combo.bind("<<ComboboxSelected>>", self._on_assay_selected)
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

        # Row 1: Dynamic assay/structure quick tags + custom tag button
        tag_row = ttk.Frame(left_pane, style="Panel.TFrame")
        tag_row.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(tag_row, text="Tags:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.tags_frame = ttk.Frame(tag_row, style="Panel.TFrame")
        self.tags_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(tag_row, text="+", width=2, command=self._on_add_custom_tag).pack(side=tk.RIGHT, padx=(4, 0))
        self._rebuild_tag_widgets()

        # Row 2: Per-frame note + assay event jumper
        note_row = ttk.Frame(left_pane, style="Panel.TFrame")
        note_row.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(note_row, text="Note:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.note_entry = ttk.Entry(note_row, textvariable=self.note_var)
        self.note_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(note_row, text="Save Note", command=self._save_current_note).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(note_row, text="Event:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.event_combo = ttk.Combobox(
            note_row,
            textvariable=self.event_var,
            values=["No CSV events"],
            width=24,
            state="readonly",
        )
        self.event_combo.pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(note_row, text="<", width=3, command=lambda: self._jump_event(-1)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(note_row, text=">", width=3, command=lambda: self._jump_event(1)).pack(side=tk.LEFT)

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

    def _rebuild_tag_widgets(self, extra_tags: Optional[Sequence[str]] = None) -> None:
        base_tags = list(self.profile.quick_tags)
        merged = _dedup_preserve(base_tags + list(extra_tags or []))
        self.active_tags = merged
        for child in self.tags_frame.winfo_children():
            child.destroy()
        self.tag_vars = {}
        for tag in self.active_tags:
            var = tk.BooleanVar(value=False)
            self.tag_vars[tag] = var
            ttk.Checkbutton(
                self.tags_frame,
                text=tag,
                variable=var,
                command=lambda t=tag: self._on_tag_toggled(t),
            ).pack(side=tk.LEFT, padx=3)
        self._sync_frame_annotation_widgets()

    def _collect_checked_tags(self, existing: Sequence[str] = ()) -> List[str]:
        checked = [t for t in self.active_tags if t in self.tag_vars and self.tag_vars[t].get()]
        extra_kept = [t for t in existing if t not in self.active_tags]
        return _dedup_preserve(checked + extra_kept)

    def _refresh_event_combo(self) -> None:
        if self.info is None:
            self.assay_events = OrderedDict()
            self.event_combo.configure(values=["No CSV events"])
            self.event_var.set("No CSV events")
            return
        self.assay_events = compute_assay_events(self.df, self.info, self.profile)
        if not self.assay_events:
            self.event_combo.configure(values=["No CSV events"])
            self.event_var.set("No CSV events")
            return
        opts = [f"{name} ({len(frames)})" for name, frames in self.assay_events.items()]
        self.event_combo.configure(values=opts)
        if self.event_var.get() not in opts:
            self.event_var.set(opts[0])

    def _selected_event_frames(self) -> Tuple[str, List[int]]:
        sel = self.event_var.get()
        for name, frames in self.assay_events.items():
            if sel == f"{name} ({len(frames)})":
                return name, frames
        return "", []

    def _jump_event(self, direction: int) -> None:
        name, frames = self._selected_event_frames()
        if not frames:
            self.status_var.set("No events available for the selected filter.")
            return
        if direction > 0:
            nxt = [f for f in frames if f > self.current_vf]
            target = nxt[0] if nxt else frames[0]
        else:
            prv = [f for f in frames if f < self.current_vf]
            target = prv[-1] if prv else frames[-1]
        self.pause()
        self.goto_frame(target)
        idx = frames.index(target) + 1 if target in frames else 0
        self.status_var.set(f"{name} ({idx}/{len(frames)}): video frame {target}")

    def _on_add_custom_tag(self) -> None:
        tag = simpledialog.askstring("Add Custom Tag", "Enter quick tag label:", parent=self.root)
        if not tag or not tag.strip():
            return
        clean = tag.strip()
        if clean not in self.active_tags:
            existing_extra = [t for t in self.active_tags if t not in self.profile.quick_tags]
            self._rebuild_tag_widgets(extra_tags=existing_extra + [clean])
        if clean in self.tag_vars and self.info is not None:
            self._suppress_tag_callback = True
            try:
                self.tag_vars[clean].set(True)
            finally:
                self._suppress_tag_callback = False
            self._on_tag_toggled(clean)

    def _update_header_info(self) -> None:
        if self.info is None:
            return
        csv_tag = self.info.csv_path.name if self.info.csv_path else "none"
        structs = ", ".join(self.profile.tracked_structures) if self.profile.tracked_structures else "—"
        self.header_info_var.set(
            f"{self.info.tracked_video.name} | {self.info.video_frame_count}f @ {self.info.video_fps:.1f}fps | stride={self.info.frame_stride} | CSV: {csv_tag} | Tracked: {structs}"
        )

    def _apply_assay_profile(self, prof: AssayProfile, extra_tags: Optional[Sequence[str]] = None) -> None:
        self.profile = prof
        self._rebuild_tag_widgets(extra_tags=extra_tags)
        self._refresh_event_combo()
        self._update_header_info()
        if self.info is not None and self.reader is not None:
            src_f = compute_source_frame(self.current_vf, self.info)
            _, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, self.current_vf, profile=self.profile)
            self.telemetry_var.set(f"CSV Telemetry: {_summarize_snapshot(snap)}" if snap else "CSV Telemetry: (no companion CSV)")

    def _on_assay_selected(self, _event=None) -> None:
        choice = self.assay_var.get()
        auto_label = f"Auto: {self.auto_profile.label}"
        if choice == auto_label or choice.startswith("Auto:"):
            target_prof = self.auto_profile
        else:
            target_prof = next((p for p in ASSAY_PRESETS.values() if p.label == choice), self.auto_profile)
        existing_custom = [t for mf in self.marked.values() for t in mf.tags if t not in target_prof.quick_tags]
        self._apply_assay_profile(target_prof, extra_tags=existing_custom)
        self.status_var.set(f"Assay options set to {self.profile.label}.")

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

        self.auto_profile = detect_assay_profile(info.csv_columns, info.tracked_video)
        auto_lbl = f"Auto: {self.auto_profile.label}"
        self.assay_combo.configure(values=[auto_lbl] + [p.label for p in ASSAY_PRESETS.values()])
        self.assay_var.set(auto_lbl)
        self._apply_assay_profile(self.auto_profile)

        self._refresh_marks_tree()
        self.goto_frame(0)
        self.status_var.set(f"Loaded {info.tracked_video} ({self.profile.label})")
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
        saved_aid = payload.get("assay_id")
        if saved_aid in ASSAY_PRESETS and (not self.info.csv_columns or saved_aid != self.auto_profile.assay_id):
            if not (saved_aid == "generic" and self.auto_profile.assay_id != "generic"):
                chosen = ASSAY_PRESETS[saved_aid]
                self.assay_var.set(chosen.label)
                self.profile = chosen

        self.overall_text.delete("1.0", tk.END)
        self.overall_text.insert("1.0", str(payload.get("overall_feedback", "")))

        loaded_tags: List[str] = []
        for item in payload.get("marked_frames", []):
            vf = int(item.get("video_frame", 0))
            vf = max(0, min(self.info.video_frame_count - 1, vf))
            src_f = int(item.get("source_frame", compute_source_frame(vf, self.info)))
            time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, vf, profile=self.profile)
            if item.get("csv_snapshot") and not snap:
                snap = dict(item["csv_snapshot"])
            tags = list(item.get("tags", []))
            loaded_tags.extend(tags)
            self.marked[vf] = MarkedFrame(
                video_frame=vf,
                source_frame=src_f,
                time_s=item.get("time_s", time_s),
                tags=tags,
                note=str(item.get("note", "")),
                csv_snapshot=snap,
            )

        extra = list(payload.get("available_tags", [])) + loaded_tags
        self._apply_assay_profile(self.profile, extra_tags=extra)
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
        time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, actual_vf, profile=self.profile)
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
            time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, vf, profile=self.profile)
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
            mf.tags = self._collect_checked_tags(mf.tags)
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
        mf.tags = self._collect_checked_tags(mf.tags)
        mf.note = self.note_var.get().strip()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _save_current_note(self) -> None:
        if self.info is None:
            return
        mf = self._ensure_current_marked()
        mf.tags = self._collect_checked_tags(mf.tags)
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
            self.marked[self.current_vf].tags = self._collect_checked_tags(self.marked[self.current_vf].tags)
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
                profile=self.profile,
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
