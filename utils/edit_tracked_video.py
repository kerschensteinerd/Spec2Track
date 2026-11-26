#!/usr/bin/env python3
"""Universal, behavior-adaptive tracked-video & CSV manual editor GUI.

Allows scrolling through any tracked verification movie alongside its CSV,
selecting specific tracked features (single points, heading vectors, multi-point
polylines such as zebrafish tails traced freehand or by clicks, or ellipses such
as pupils), editing frames manually with stride-aware propagation, interpolating
spans cleanly, saving an updated CSV as a separate document, and updating the
tracked movie in-place (via native ``--from-csv`` re-render or fast vector
overlay patch).

Usage:
    python edit_tracked_video.py
    python edit_tracked_video.py path/to/video_tracked.mp4
    python edit_tracked_video.py path/to/video_tracked.mp4 --csv path/to/video_tracked.csv
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from scipy.signal import savgol_filter


RAW_VIDEO_EXTS = [".avi", ".mp4", ".mov", ".mkv"]

DARK_BG = "#181b20"
PANEL_BG = "#20242c"
CTRL_BG = "#2b313c"
FIELD_BG = "#14171c"
TEXT_FG = "#e8ecf2"
MUTED_FG = "#9aa5b5"
CYAN_ACCENT = "#38bdf8"
EMERALD_EDIT = "#10b981"
GREEN_SAVE = "#16a34a"
AMBER_WARN = "#f59e0b"
RED_MARK = "#ef4444"


def _wrap_deg_pm180(deg: np.ndarray | float) -> np.ndarray | float:
    return ((deg + 180.0) % 360.0) - 180.0


def _wrap_rad_pm_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def resample_polyline_arclength(pts_xy: np.ndarray, n_out: int) -> np.ndarray:
    """Resample an arbitrary 2D stroke/polyline into ``n_out`` equal-arclength keypoints."""
    arr = np.asarray(pts_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
        raise ValueError("Expected non-empty (M, 2) polyline coordinates")
    if len(arr) == 1:
        return np.repeat(arr, n_out, axis=0)

    # Deduplicate consecutive near-identical samples while keeping final endpoint
    dedup = [arr[0]]
    for i in range(1, len(arr)):
        if math.hypot(float(arr[i, 0] - dedup[-1][0]), float(arr[i, 1] - dedup[-1][1])) >= 1e-4:
            dedup.append(arr[i])
    if len(dedup) == 1:
        return np.repeat(arr[:1], n_out, axis=0)
    clean = np.asarray(dedup, dtype=np.float64)

    # Gentle interior 3-point smoothing while pinning start and end points
    if len(clean) >= 5:
        sm = clean.copy()
        sm[1:-1] = 0.25 * clean[:-2] + 0.50 * clean[1:-1] + 0.25 * clean[2:]
        clean = sm

    diffs = np.diff(clean, axis=0)
    segs = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.r_[0.0, np.cumsum(segs)]
    total = float(s[-1])
    if total <= 1e-6:
        return np.repeat(clean[:1], n_out, axis=0)

    qs = np.linspace(0.0, total, n_out)
    rx = np.interp(qs, s, clean[:, 0])
    ry = np.interp(qs, s, clean[:, 1])
    return np.column_stack([rx, ry])


def fit_ellipse_from_trace(pts_xy: np.ndarray) -> Tuple[float, float, float, float, float, float, float]:
    """Fit an ellipse to >=5 traced boundary points.

    Returns ``(cx, cy, major, minor, angle_deg, diam_eq, area)``.
    """
    arr = np.asarray(pts_xy, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 5:
        raise ValueError("At least 5 points are required to fit an ellipse")
    (cx, cy), (w_ax, h_ax), ang = cv2.fitEllipse(arr.reshape(-1, 1, 2))
    if w_ax >= h_ax:
        major, minor = float(w_ax), float(h_ax)
        angle_deg = float(ang)
    else:
        major, minor = float(h_ax), float(w_ax)
        angle_deg = float((ang + 90.0) % 180.0)
    diam = math.sqrt(max(0.0, major * minor))
    area = 0.25 * math.pi * major * minor
    return float(cx), float(cy), major, minor, angle_deg, diam, area


def hex_to_bgr(hx: str) -> Tuple[int, int, int]:
    hx = hx.lstrip("#")
    r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
    return (b, g, r)


@dataclass
class CompanionMedia:
    """Discovered video/CSV/raw media properties for an editing session."""

    tracked_video: Path
    csv_path: Path
    raw_video: Optional[Path]
    video_fps: float
    video_frame_count: int
    video_width: int
    video_height: int
    raw_width: Optional[int]
    raw_height: Optional[int]
    raw_fps: Optional[float]
    csv_frame_count: int
    frame_stride: int


def _derive_base_stem(video_path: Path) -> str:
    stem = video_path.stem
    return stem[:-8] if stem.endswith("_tracked") else stem


def discover_companion_for_edit(video_path: Path, explicit_csv: Optional[Path] = None) -> CompanionMedia:
    """Inspect ``video_path`` and resolve companion CSV + optional raw video."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {vpath}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        v_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        v_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        v_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if v_frames <= 0 or v_w <= 0 or v_h <= 0:
            ok, probe = cap.read()
            if ok and probe is not None:
                v_h, v_w = probe.shape[:2]
                v_frames = max(1, v_frames)
    finally:
        cap.release()

    parent = vpath.parent
    base = _derive_base_stem(vpath)

    csv_path: Optional[Path] = None
    if explicit_csv is not None:
        cand = Path(explicit_csv).expanduser().resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"CSV file not found: {cand}")
        csv_path = cand
    else:
        for name in (f"{base}_tracked.csv", f"{vpath.stem}.csv", f"{base}.csv"):
            cand = parent / name
            if cand.is_file():
                csv_path = cand.resolve()
                break
        if csv_path is None:
            raise FileNotFoundError(f"Could not auto-locate companion CSV next to {vpath.name}; please select CSV manually.")

    raw_video: Optional[Path] = None
    raw_w: Optional[int] = None
    raw_h: Optional[int] = None
    raw_fps: Optional[float] = None
    for ext in RAW_VIDEO_EXTS:
        cand = parent / f"{base}{ext}"
        if cand.is_file() and cand.resolve() != vpath:
            raw_video = cand.resolve()
            rcap = cv2.VideoCapture(str(raw_video))
            if rcap.isOpened():
                raw_w = int(rcap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
                raw_h = int(rcap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
                rf = float(rcap.get(cv2.CAP_PROP_FPS) or 0.0)
                raw_fps = rf if (math.isfinite(rf) and rf > 0.0) else None
                rcap.release()
            break

    try:
        with csv_path.open("rb") as fh:
            n_lines = sum(1 for _ in fh)
        csv_rows = max(0, n_lines - 1)
    except Exception:
        csv_rows = int(len(pd.read_csv(csv_path, usecols=[0])))

    if v_frames > 0 and csv_rows > 0:
        if abs(csv_rows - v_frames) <= 2:
            stride = 1
        else:
            stride = max(1, int(round(csv_rows / max(1, v_frames))))
    else:
        stride = 1

    return CompanionMedia(
        tracked_video=vpath,
        csv_path=csv_path,
        raw_video=raw_video,
        video_fps=fps,
        video_frame_count=v_frames,
        video_width=v_w,
        video_height=v_h,
        raw_width=raw_w,
        raw_height=raw_h,
        raw_fps=raw_fps,
        csv_frame_count=csv_rows,
        frame_stride=stride,
    )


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
        target = max(0, min(self.frame_count - 1, int(idx)))
        if target in self._cache:
            self._cache.move_to_end(target)
            return target, self._cache[target]

        bgr = self._read_raw(target)
        actual = target
        if bgr is None and target > 0:
            for back in range(1, min(6, target + 1)):
                bgr = self._read_raw(target - back)
                if bgr is not None:
                    actual = target - back
                    break
        if bgr is None:
            raise RuntimeError(f"Failed to read frame {target} from {self.video_path.name}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._cache[actual] = rgb
        self._cache.move_to_end(actual)
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return actual, rgb

    def _read_raw(self, target: int) -> Optional[np.ndarray]:
        if target != self._next_pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, fr = self.cap.read()
        if not ok or fr is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, fr = self.cap.read()
        if not ok or fr is None:
            self._next_pos = -1
            return None
        self._next_pos = target + 1
        return fr

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._cache.clear()


@dataclass
class FeatureSpec:
    """Description of one manually editable tracked feature in an assay."""

    key: str
    label: str
    kind: str  # "point" | "vector" | "polyline" | "ellipse"
    columns: List[str]
    unit: str
    color_hex: str
    n_points: int = 1
    anchor_feature: Optional[str] = None
    state_col: Optional[str] = None
    hint: str = ""

    @property
    def color_bgr(self) -> Tuple[int, int, int]:
        return hex_to_bgr(self.color_hex)


class BehaviorAdapter:
    """Base interface adapting a specific assay's CSV schema and video layout."""

    name: str = "Base"
    active_panel_hint: str = ""

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        self.vw = int(vw)
        self.vh = int(vh)
        self.raw_w = int(raw_w) if raw_w else int(vw)
        self.raw_h = int(raw_h) if raw_h else int(vh)
        self.fps = float(fps)
        self.features: List[FeatureSpec] = []
        self.state_columns: List[str] = []
        self.calibration_supported = False

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        return (0, 0, self.vw, self.vh)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        raise NotImplementedError

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        raise NotImplementedError

    def _is_feature_hidden(self, row: pd.Series, feature: FeatureSpec) -> bool:
        if "tracking_state" in row.index and pd.notna(row["tracking_state"]):
            gst = str(row["tracking_state"])
            if gst in ("not_present", "absent", "blink"):
                return True
        if feature.state_col and feature.state_col in row.index and pd.notna(row[feature.state_col]):
            fst = str(row[feature.state_col])
            if fst in ("not_present", "absent", "blink", "cricket_not_present"):
                return True
            if feature.key == "tail" and fst == "occluded":
                return True
        return False

    def get_feature_overlay(self, df: pd.DataFrame, sf: int, vf: int, feature: FeatureSpec) -> Dict[str, Any]:
        """Return screen-space overlay geometry for ``feature`` at source frame ``sf``."""
        row = df.iloc[sf]
        if self._is_feature_hidden(row, feature):
            return {"kind": feature.kind, "pts": []}
        if feature.kind == "point":
            x_c, y_c = feature.columns[0], feature.columns[1]
            vx, vy = row[x_c], row[y_c]
            if pd.isna(vx) or pd.isna(vy):
                return {"kind": "point", "pts": []}
            px = self.world_to_video_px(float(vx), float(vy), vf, feature)
            return {"kind": "point", "pts": [px] if px is not None else []}

        if feature.kind == "polyline":
            pts: List[Tuple[float, float]] = []
            for k in range(feature.n_points):
                vx, vy = row[feature.columns[2 * k]], row[feature.columns[2 * k + 1]]
                if pd.isna(vx) or pd.isna(vy):
                    continue
                px = self.world_to_video_px(float(vx), float(vy), vf, feature)
                if px is not None:
                    pts.append(px)
            return {"kind": "polyline", "pts": pts}

        if feature.kind == "vector":
            # World heading vector anchored on anchor_feature
            ang = row[feature.columns[0]]
            if pd.isna(ang):
                return {"kind": "vector", "pts": []}
            anchor = self.get_feature_by_key(feature.anchor_feature) if feature.anchor_feature else None
            if anchor is None or self._is_feature_hidden(row, anchor):
                return {"kind": "vector", "pts": []}
            ax_v, ay_v = row[anchor.columns[0]], row[anchor.columns[1]]
            if pd.isna(ax_v) or pd.isna(ay_v):
                return {"kind": "vector", "pts": []}
            rad = math.radians(float(ang))
            step_w = self._vector_display_len_world(feature)
            p0 = self.world_to_video_px(float(ax_v), float(ay_v), vf, anchor)
            p1 = self.world_to_video_px(float(ax_v) + step_w * math.cos(rad), float(ay_v) + step_w * math.sin(rad), vf, anchor)
            if p0 is None or p1 is None:
                return {"kind": "vector", "pts": []}
            return {"kind": "vector", "pts": [p0, p1]}

        if feature.kind == "ellipse":
            cx, cy, maj, min_ax, ang = [row[c] for c in feature.columns[:5]]
            if any(pd.isna(z) for z in (cx, cy, maj, min_ax, ang)):
                return {"kind": "ellipse", "pts": []}
            p0 = self.world_to_video_px(float(cx), float(cy), vf, feature)
            if p0 is None:
                return {"kind": "ellipse", "pts": []}
            return {
                "kind": "ellipse",
                "center": p0,
                "axes": (0.5 * float(maj), 0.5 * float(min_ax)),
                "angle_deg": float(ang),
                "pts": [p0],
            }
        return {"kind": feature.kind, "pts": []}

    def _vector_display_len_world(self, feature: FeatureSpec) -> float:
        return 1.2 if feature.unit == "mm" else (3.5 if feature.unit == "cm" else 28.0)

    def get_feature_by_key(self, key: Optional[str]) -> Optional[FeatureSpec]:
        if key is None:
            return None
        for f in self.features:
            if f.key == key:
                return f
        return None

    def state_choices(self, col: str) -> List[str]:
        return ["visible", "occluded", "not_present"]

    def apply_point_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, wx: float, wy: float) -> None:
        df.loc[sf, feature.columns[0]] = round(float(wx), 4)
        df.loc[sf, feature.columns[1]] = round(float(wy), 4)
        if feature.state_col and feature.state_col in df.columns:
            df.loc[sf, feature.state_col] = "visible"

    def apply_vector_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, wx: float, wy: float) -> None:
        anchor = self.get_feature_by_key(feature.anchor_feature) if feature.anchor_feature else None
        if anchor is None:
            return
        ax = df.loc[sf, anchor.columns[0]]
        ay = df.loc[sf, anchor.columns[1]]
        if pd.isna(ax) or pd.isna(ay):
            return
        dx, dy = float(wx) - float(ax), float(wy) - float(ay)
        if math.hypot(dx, dy) < 1e-6:
            return
        deg = float(_wrap_deg_pm180(math.degrees(math.atan2(dy, dx))))
        df.loc[sf, feature.columns[0]] = round(deg, 2)

    def apply_polyline_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, world_pts: np.ndarray) -> None:
        res = resample_polyline_arclength(world_pts, feature.n_points)
        for k in range(feature.n_points):
            df.loc[sf, feature.columns[2 * k]] = round(float(res[k, 0]), 4)
            df.loc[sf, feature.columns[2 * k + 1]] = round(float(res[k, 1]), 4)
        if feature.state_col and feature.state_col in df.columns:
            df.loc[sf, feature.state_col] = "visible"

    def apply_ellipse_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, world_pts: np.ndarray) -> None:
        cx, cy, maj, min_ax, ang, diam, area = fit_ellipse_from_trace(world_pts)
        vals = [cx, cy, maj, min_ax, ang, diam, area]
        for col, v in zip(feature.columns, vals):
            df.loc[sf, col] = round(float(v), 3)
        if feature.state_col and feature.state_col in df.columns:
            df.loc[sf, feature.state_col] = "visible"

    def mark_frame_absent(self, df: pd.DataFrame, sf: int) -> None:
        for f in self.features:
            for col in f.columns:
                if col in df.columns:
                    df.loc[sf, col] = np.nan
        for scol in self.state_columns:
            if scol in df.columns and "tracking_state" in scol:
                df.loc[sf, scol] = "not_present"

    def clear_feature(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, state_val: str = "not_present") -> List[str]:
        """Clear ``feature`` coordinates at ``sf`` and update its state column."""
        cleared: List[str] = []
        for col in feature.columns:
            if col in df.columns:
                df.loc[sf, col] = np.nan
                cleared.append(col)
        if feature.state_col and feature.state_col in df.columns:
            df.loc[sf, feature.state_col] = state_val
        return cleared

    def clear_state_group(self, df: pd.DataFrame, sf: int, col: str, value: str) -> List[str]:
        """Clear coordinates belonging to state column ``col`` when set to an absent/hidden value."""
        if col in ("tracking_state", "head_tracking_state") and value in ("not_present", "absent", "blink"):
            self.mark_frame_absent(df, sf)
            if col in df.columns:
                df.loc[sf, col] = value
            return [c for f in self.features for c in f.columns if c in df.columns]
        if value in ("not_present", "absent", "blink", "cricket_not_present"):
            cleared: List[str] = []
            for f in self.features:
                if f.state_col == col:
                    cleared.extend(self.clear_feature(df, sf, f, state_val=value))
            return cleared
        return []

    def _inpaint_old_overlays_rgb(
        self,
        img_rgb: np.ndarray,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
        region_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Erase previously baked-in overlays from ``img_rgb`` when raw source video is unavailable."""
        out = img_rgb.copy()
        h, w = out.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for feat in self.features:
            ov = self.get_feature_overlay(orig_df, sf, vf, feat)
            pts = ov.get("pts", [])
            if feat.kind == "point" and len(pts) == 1:
                px = (int(round(pts[0][0])), int(round(pts[0][1])))
                cv2.circle(mask, px, 11, 255, -1)
            elif feat.kind == "vector" and len(pts) == 2:
                p0 = (int(round(pts[0][0])), int(round(pts[0][1])))
                p1 = (int(round(pts[1][0])), int(round(pts[1][1])))
                cv2.line(mask, p0, p1, 255, 11)
                cv2.circle(mask, p1, 9, 255, -1)
            elif feat.kind == "polyline" and len(pts) >= 2:
                poly = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
                cv2.polylines(mask, [poly], False, 255, 11)
                for p in poly:
                    cv2.circle(mask, tuple(p), 7, 255, -1)
            elif feat.kind == "ellipse" and "axes" in ov:
                c = ov["center"]
                ax = ov["axes"]
                cv2.ellipse(
                    mask,
                    (int(round(c[0])), int(round(c[1]))),
                    (max(1, int(round(ax[0]))), max(1, int(round(ax[1])))),
                    float(ov["angle_deg"]),
                    0.0,
                    360.0,
                    255,
                    11,
                )
        if region_box is not None:
            rx0, ry0, rx1, ry1 = region_box
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            roi_mask[max(0, ry0) : min(h, ry1), max(0, rx0) : min(w, rx1)] = 255
            mask = cv2.bitwise_and(mask, roi_mask)
        if np.any(mask):
            out = cv2.inpaint(out, mask, 5, cv2.INPAINT_TELEA)
        return out

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        """Return a clean RGB canvas free of stale baked-in markers/traces before drawing updated overlays."""
        if raw_rgb is not None:
            if raw_rgb.shape[:2] != (self.vh, self.vw):
                return cv2.resize(raw_rgb, (self.vw, self.vh), interpolation=cv2.INTER_AREA)
            return raw_rgb.copy()
        return self._inpaint_old_overlays_rgb(tracked_rgb, orig_df, sf, vf)

    def recompute_derived(self, df: pd.DataFrame, touched_sfs: Optional[Set[int]] = None) -> None:
        pass


class ZfishRheotaxisAdapter(BehaviorAdapter):
    """Adapter for larval zebrafish rheotaxis (`*_tracked.mp4` 1216x602, 500 Hz CSV)."""

    name = "Zebrafish Rheotaxis"
    active_panel_hint = "Click or trace on Right zoom panel (x >= 676) OR Left overview panel (y < 540)."
    MM_PER_PX = 26.0 / 830.0
    PX_PER_MM = 830.0 / 26.0
    LEFT_W = 676
    RIGHT_W = 540
    PAN_H = 540
    CROP_HALF = 135

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float, stride: int = 4) -> None:
        super().__init__(df, vw, vh, raw_w or 1280, raw_h or 1024, fps)
        self.stride = max(1, int(stride))
        self.raw_fps = (len(df) / max(float(df["time_s"].iloc[-1]), 1e-3)) if ("time_s" in df.columns and len(df) > 1) else 500.0
        self.features = [
            FeatureSpec("head", "Head", "point", ["head_x_mm", "head_y_mm"], "mm", "#22c55e", state_col="head_tracking_state", hint="Click head midpoint (eyes auto-shift preserving offset)"),
            FeatureSpec("left_eye", "Left Eye", "point", ["left_eye_x_mm", "left_eye_y_mm"], "mm", "#38bdf8", state_col="head_tracking_state", hint="Click left eye center (updates head, eye sep & heading)"),
            FeatureSpec("right_eye", "Right Eye", "point", ["right_eye_x_mm", "right_eye_y_mm"], "mm", "#ec4899", state_col="head_tracking_state", hint="Click right eye center (updates head, eye sep & heading)"),
            FeatureSpec("heading", "Heading", "vector", ["heading_deg"], "mm", "#facc15", anchor_feature="head", state_col="head_tracking_state", hint="Click/drag nose direction from head (rotates eyes symmetrically)"),
            FeatureSpec(
                "tail",
                "Tail (9 pts)",
                "polyline",
                [c for k in range(9) for c in (f"tail_{k}_x_mm", f"tail_{k}_y_mm")],
                "mm",
                "#fb923c",
                n_points=9,
                state_col="tail_tracking_state",
                hint="Trace from tail base (tail_0) to distal tip (tail_8); resamples to 9 points",
            ),
        ]
        self.state_columns = [c for c in ("head_tracking_state", "tail_tracking_state", "tracking_state", "water_flow") if c in df.columns]
        self._zoom_cx, self._zoom_cy = self._compute_zoom_centers(df)

    def _compute_zoom_centers(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        n = len(df)
        h, w = self.raw_h, self.raw_w
        hx_px = df["head_x_mm"].to_numpy(dtype=np.float64) * self.PX_PER_MM
        hy_px = float(h - 1) - df["head_y_mm"].to_numpy(dtype=np.float64) * self.PX_PER_MM
        t4_x = df["tail_4_x_mm"].to_numpy(dtype=np.float64) * self.PX_PER_MM
        t4_y = float(h - 1) - df["tail_4_y_mm"].to_numpy(dtype=np.float64) * self.PX_PER_MM
        hdg = df["heading_deg"].to_numpy(dtype=np.float64)
        h_st = df["head_tracking_state"].astype(str).to_numpy()
        t_st = df["tail_tracking_state"].astype(str).to_numpy()

        pres_m = (h_st != "not_present") & np.isfinite(hx_px) & np.isfinite(hy_px)
        hrad = np.radians(np.where(np.isfinite(hdg), hdg, 0.0))
        has_mid = pres_m & (t_st != "occluded") & (t_st != "not_present") & np.isfinite(t4_x) & np.isfinite(t4_y)
        zcx_raw = np.where(has_mid, hx_px + 0.45 * (t4_x - hx_px), hx_px - 34.0 * np.cos(hrad))
        zcy_raw = np.where(has_mid, hy_px + 0.45 * (t4_y - hy_px), hy_px + 34.0 * np.sin(hrad))
        if np.any(pres_m):
            idx = np.arange(n, dtype=np.float64)
            zcx = np.interp(idx, idx[pres_m], zcx_raw[pres_m])
            zcy = np.interp(idx, idx[pres_m], zcy_raw[pres_m])
        else:
            zcx = np.full(n, 0.5 * w, dtype=np.float64)
            zcy = np.full(n, 0.5 * h, dtype=np.float64)
        if n >= 25:
            zcx = savgol_filter(zcx, 25, 2, mode="interp")
            zcy = savgol_filter(zcy, 25, 2, mode="interp")
        return zcx, zcy

    def _zoom_origin(self, vf: int) -> Tuple[int, int]:
        sf = max(0, min(len(self._zoom_cx) - 1, vf * self.stride))
        cx_i = int(round(float(self._zoom_cx[sf])))
        cy_i = int(round(float(self._zoom_cy[sf])))
        zx0 = max(0, min(self.raw_w - 2 * self.CROP_HALF, cx_i - self.CROP_HALF))
        zy0 = max(0, min(self.raw_h - 2 * self.CROP_HALF, cy_i - self.CROP_HALF))
        return zx0, zy0

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        return (self.LEFT_W, 0, self.LEFT_W + self.RIGHT_W, self.PAN_H)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if v < 0 or v > self.PAN_H or u < 0 or u > self.LEFT_W + self.RIGHT_W:
            return None
        if u >= self.LEFT_W:
            zx0, zy0 = self._zoom_origin(vf)
            scale = self.RIGHT_W / float(2 * self.CROP_HALF)
            rx = zx0 + (u - self.LEFT_W) / scale
            ry = zy0 + v / scale
        else:
            rx = u * (self.raw_w / float(self.LEFT_W))
            ry = v * (self.raw_h / float(self.PAN_H))
        wx = rx * self.MM_PER_PX
        wy = (float(self.raw_h - 1) - ry) * self.MM_PER_PX
        return wx, wy

    def _vector_display_len_world(self, feature: FeatureSpec) -> float:
        return 0.8

    def _world_to_right_px(self, wx: float, wy: float, vf: int) -> Tuple[float, float]:
        rx = float(wx) * self.PX_PER_MM
        ry = float(self.raw_h - 1) - float(wy) * self.PX_PER_MM
        zx0, zy0 = self._zoom_origin(vf)
        scale = self.RIGHT_W / float(2 * self.CROP_HALF)
        return self.LEFT_W + (rx - zx0) * scale, (ry - zy0) * scale

    def _world_to_left_px(self, wx: float, wy: float) -> Tuple[float, float]:
        rx = float(wx) * self.PX_PER_MM
        ry = float(self.raw_h - 1) - float(wy) * self.PX_PER_MM
        return rx * (self.LEFT_W / float(self.raw_w)), ry * (self.PAN_H / float(self.raw_h))

    def _in_right_panel(self, x: float, y: float) -> bool:
        return self.LEFT_W <= x <= self.LEFT_W + self.RIGHT_W and 0.0 <= y <= self.PAN_H

    @staticmethod
    def _clip_segment_to_box(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        xlo: float,
        ylo: float,
        xhi: float,
        yhi: float,
    ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Parametrically clip segment p0->p1 to [xlo, xhi] x [ylo, yhi] preserving orientation."""
        x0, y0 = p0
        dx = p1[0] - x0
        dy = p1[1] - y0
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, x0 - xlo), (dx, xhi - x0), (-dy, y0 - ylo), (dy, yhi - y0)):
            if abs(p) < 1e-12:
                if q < 0.0:
                    return None
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r
        return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        ux, vy = self._world_to_right_px(wx, wy, vf)
        if self._in_right_panel(ux, vy):
            return ux, vy
        # Fallback to left overview panel if outside right crop
        return self._world_to_left_px(wx, wy)

    def get_feature_overlay(self, df: pd.DataFrame, sf: int, vf: int, feature: FeatureSpec) -> Dict[str, Any]:
        row = df.iloc[sf]
        if self._is_feature_hidden(row, feature):
            return {"kind": feature.kind, "pts": []}

        if feature.kind == "vector":
            ang = row[feature.columns[0]]
            if pd.isna(ang):
                return {"kind": "vector", "pts": []}
            anchor = self.get_feature_by_key(feature.anchor_feature) if feature.anchor_feature else None
            if anchor is None or self._is_feature_hidden(row, anchor):
                return {"kind": "vector", "pts": []}
            ax_v, ay_v = row[anchor.columns[0]], row[anchor.columns[1]]
            if pd.isna(ax_v) or pd.isna(ay_v):
                return {"kind": "vector", "pts": []}
            rad = math.radians(float(ang))
            step_w = self._vector_display_len_world(feature)
            wx0, wy0 = float(ax_v), float(ay_v)
            wx1, wy1 = wx0 + step_w * math.cos(rad), wy0 + step_w * math.sin(rad)

            p0_r = self._world_to_right_px(wx0, wy0, vf)
            p1_r = self._world_to_right_px(wx1, wy1, vf)
            if self._in_right_panel(*p0_r):
                clipped = self._clip_segment_to_box(
                    p0_r, p1_r, float(self.LEFT_W) + 1.0, 1.0, float(self.LEFT_W + self.RIGHT_W) - 1.0, float(self.PAN_H) - 1.0
                )
            else:
                p0_l = self._world_to_left_px(wx0, wy0)
                p1_l = self._world_to_left_px(wx1, wy1)
                clipped = self._clip_segment_to_box(
                    p0_l, p1_l, 1.0, 1.0, float(self.LEFT_W) - 1.0, float(self.PAN_H) - 1.0
                )
            if clipped is None:
                return {"kind": "vector", "pts": []}
            cp0, cp1 = clipped
            if math.hypot(cp1[0] - cp0[0], cp1[1] - cp0[1]) < 2.0:
                return {"kind": "vector", "pts": []}
            return {"kind": "vector", "pts": [cp0, cp1]}

        if feature.kind == "polyline":
            raw_world: List[Tuple[float, float]] = []
            for k in range(feature.n_points):
                vx, vy = row[feature.columns[2 * k]], row[feature.columns[2 * k + 1]]
                if pd.isna(vx) or pd.isna(vy):
                    continue
                raw_world.append((float(vx), float(vy)))
            if not raw_world:
                return {"kind": "polyline", "pts": []}
            right_pts = [self._world_to_right_px(wx, wy, vf) for wx, wy in raw_world]
            if any(self._in_right_panel(ux, vy) for ux, vy in right_pts):
                pts = [
                    (
                        float(min(max(ux, self.LEFT_W + 1.0), self.LEFT_W + self.RIGHT_W - 1.0)),
                        float(min(max(vy, 1.0), self.PAN_H - 1.0)),
                    )
                    for ux, vy in right_pts
                ]
            else:
                pts = [self._world_to_left_px(wx, wy) for wx, wy in raw_world]
            return {"kind": "polyline", "pts": pts}

        return super().get_feature_overlay(df, sf, vf, feature)

    def state_choices(self, col: str) -> List[str]:
        if col == "water_flow":
            return ["OFF", "ON"]
        if col == "tail_tracking_state":
            return ["visible", "partial", "estimated", "not_present"]
        if col == "tracking_state":
            return ["visible", "partial", "estimated", "occluded", "not_present"]
        return ["visible", "occluded", "not_present"]

    def apply_point_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, wx: float, wy: float) -> None:
        if feature.key == "head":
            old_hx, old_hy = df.loc[sf, "head_x_mm"], df.loc[sf, "head_y_mm"]
            dx = (float(wx) - float(old_hx)) if pd.notna(old_hx) else 0.0
            dy = (float(wy) - float(old_hy)) if pd.notna(old_hy) else 0.0
            df.loc[sf, "head_x_mm"] = round(float(wx), 4)
            df.loc[sf, "head_y_mm"] = round(float(wy), 4)
            if pd.notna(df.loc[sf, "left_eye_x_mm"]) and pd.notna(df.loc[sf, "right_eye_x_mm"]) and pd.notna(old_hx):
                df.loc[sf, "left_eye_x_mm"] = round(float(df.loc[sf, "left_eye_x_mm"]) + dx, 4)
                df.loc[sf, "left_eye_y_mm"] = round(float(df.loc[sf, "left_eye_y_mm"]) + dy, 4)
                df.loc[sf, "right_eye_x_mm"] = round(float(df.loc[sf, "right_eye_x_mm"]) + dx, 4)
                df.loc[sf, "right_eye_y_mm"] = round(float(df.loc[sf, "right_eye_y_mm"]) + dy, 4)
            else:
                # Reconstruct symmetric eyes perpendicular to heading (~0.33mm sep)
                hdg = float(df.loc[sf, "heading_deg"]) if pd.notna(df.loc[sf, "heading_deg"]) else 90.0
                hr = math.radians(hdg)
                hs = 0.165
                ux, uy = -math.sin(hr), math.cos(hr)
                df.loc[sf, "left_eye_x_mm"] = round(float(wx) + hs * ux, 4)
                df.loc[sf, "left_eye_y_mm"] = round(float(wy) + hs * uy, 4)
                df.loc[sf, "right_eye_x_mm"] = round(float(wx) - hs * ux, 4)
                df.loc[sf, "right_eye_y_mm"] = round(float(wy) - hs * uy, 4)
            df.loc[sf, "head_tracking_state"] = "visible"
        elif feature.key in ("left_eye", "right_eye"):
            super().apply_point_edit(df, sf, feature, wx, wy)
            lx, ly = df.loc[sf, "left_eye_x_mm"], df.loc[sf, "left_eye_y_mm"]
            rx, ry = df.loc[sf, "right_eye_x_mm"], df.loc[sf, "right_eye_y_mm"]
            if pd.notna(lx) and pd.notna(ly) and pd.notna(rx) and pd.notna(ry):
                df.loc[sf, "head_x_mm"] = round(0.5 * (float(lx) + float(rx)), 4)
                df.loc[sf, "head_y_mm"] = round(0.5 * (float(ly) + float(ry)), 4)
                df.loc[sf, "inter_eye_dist_mm"] = round(math.hypot(float(lx) - float(rx), float(ly) - float(ry)), 4)
                # Left eye -> head perpendicular gives forward direction:
                # u_left = (-sin(hdg), cos(hdg)) -> forward = (u_left_y, -u_left_x)
                ulx = float(lx) - 0.5 * (float(lx) + float(rx))
                uly = float(ly) - 0.5 * (float(ly) + float(ry))
                if math.hypot(ulx, uly) > 1e-6:
                    hdg = math.degrees(math.atan2(-ulx, uly))
                    df.loc[sf, "heading_deg"] = round(float(_wrap_deg_pm180(hdg)), 2)
                    df.loc[sf, "heading_rel_flow_deg"] = round(float(_wrap_deg_pm180(hdg - 90.0)), 2)
            df.loc[sf, "head_tracking_state"] = "visible"

    def apply_vector_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, wx: float, wy: float) -> None:
        super().apply_vector_edit(df, sf, feature, wx, wy)
        hdg = df.loc[sf, "heading_deg"]
        if pd.notna(hdg):
            df.loc[sf, "heading_rel_flow_deg"] = round(float(_wrap_deg_pm180(float(hdg) - 90.0)), 2)
            hx, hy = df.loc[sf, "head_x_mm"], df.loc[sf, "head_y_mm"]
            if pd.notna(hx) and pd.notna(hy):
                sep = float(df.loc[sf, "inter_eye_dist_mm"]) if pd.notna(df.loc[sf, "inter_eye_dist_mm"]) else 0.33
                hs = 0.5 * max(0.18, min(0.60, sep))
                hr = math.radians(float(hdg))
                ux, uy = -math.sin(hr), math.cos(hr)
                df.loc[sf, "left_eye_x_mm"] = round(float(hx) + hs * ux, 4)
                df.loc[sf, "left_eye_y_mm"] = round(float(hy) + hs * uy, 4)
                df.loc[sf, "right_eye_x_mm"] = round(float(hx) - hs * ux, 4)
                df.loc[sf, "right_eye_y_mm"] = round(float(hy) - hs * uy, 4)
            df.loc[sf, "head_tracking_state"] = "visible"

    def clear_feature(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, state_val: str = "not_present") -> List[str]:
        if feature.key in ("head", "left_eye", "right_eye", "heading"):
            self.mark_frame_absent(df, sf)
            return [c for f in self.features for c in f.columns if c in df.columns]
        cleared = super().clear_feature(df, sf, feature, state_val=state_val)
        if feature.key == "tail":
            for c in ("tail_length_mm", "tail_tip_angle_deg", "tail_mean_curvature_rad_mm", "tail_max_curvature_rad_mm"):
                if c in df.columns:
                    df.loc[sf, c] = np.nan
                    cleared.append(c)
        return cleared

    def clear_state_group(self, df: pd.DataFrame, sf: int, col: str, value: str) -> List[str]:
        if col in ("tracking_state", "head_tracking_state") and value in ("not_present", "absent"):
            self.mark_frame_absent(df, sf)
            return [c for f in self.features for c in f.columns if c in df.columns]
        if col == "tail_tracking_state" and value in ("not_present", "occluded", "absent"):
            tail_f = self.get_feature_by_key("tail")
            if tail_f is not None:
                return self.clear_feature(df, sf, tail_f, state_val=value)
        return []

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        row = df.iloc[sf]
        h_st = str(row["head_tracking_state"]) if "head_tracking_state" in row.index and pd.notna(row["head_tracking_state"]) else "visible"
        t_st = str(row["tail_tracking_state"]) if "tail_tracking_state" in row.index and pd.notna(row["tail_tracking_state"]) else "visible"
        hx_mm = row["head_x_mm"] if "head_x_mm" in row.index else np.nan
        hy_mm = row["head_y_mm"] if "head_y_mm" in row.index else np.nan
        head_ok = (h_st != "not_present") and pd.notna(hx_mm) and pd.notna(hy_mm)

        zx0, zy0 = self._zoom_origin(vf)
        sx_l = self.LEFT_W / float(self.raw_w)
        sy_l = self.PAN_H / float(self.raw_h)

        if raw_rgb is not None:
            left_p = cv2.resize(raw_rgb, (self.LEFT_W, self.PAN_H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(
                left_p,
                (int(round(zx0 * sx_l)), int(round(zy0 * sy_l))),
                (int(round((zx0 + 2 * self.CROP_HALF) * sx_l)), int(round((zy0 + 2 * self.CROP_HALF) * sy_l))),
                (180, 255, 0),
                1,
            )
            if head_ok:
                hx_px = float(hx_mm) * self.PX_PER_MM
                hy_px = float(self.raw_h - 1) - float(hy_mm) * self.PX_PER_MM
                cv2.circle(left_p, (int(round(hx_px * sx_l)), int(round(hy_px * sy_l))), 4, (80, 255, 50), -1, cv2.LINE_AA)
            if "water_flow" in row.index and str(row["water_flow"]) == "ON":
                cv2.arrowedLine(left_p, (self.LEFT_W - 30, 18), (self.LEFT_W - 30, 56), (40, 180, 255), 2, cv2.LINE_AA, tipLength=0.35)
                cv2.putText(left_p, "FLOW", (self.LEFT_W - 58, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 200, 255), 1, cv2.LINE_AA)

            crop = raw_rgb[zy0 : zy0 + 2 * self.CROP_HALF, zx0 : zx0 + 2 * self.CROP_HALF]
            right_p = cv2.resize(crop, (self.RIGHT_W, self.PAN_H), interpolation=cv2.INTER_LINEAR)
            if head_ok:
                cv2.putText(right_p, "L-eye (cyan) | R-eye (mag) | Head (grn) | Tail0..8", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 240, 240), 1, cv2.LINE_AA)
            else:
                cv2.putText(right_p, "NOT PRESENT (out of view)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 140, 90), 2, cv2.LINE_AA)

            out[: self.PAN_H, : self.LEFT_W] = left_p
            out[: self.PAN_H, self.LEFT_W : self.LEFT_W + self.RIGHT_W] = right_p
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, self.LEFT_W + self.RIGHT_W, self.PAN_H))
            if head_ok:
                hx_px = float(hx_mm) * self.PX_PER_MM
                hy_px = float(self.raw_h - 1) - float(hy_mm) * self.PX_PER_MM
                # Also erase any previous green head dot in left panel if old head differed
                ohx, ohy = orig_df.iloc[sf].get("head_x_mm", np.nan), orig_df.iloc[sf].get("head_y_mm", np.nan)
                if pd.notna(ohx) and pd.notna(ohy):
                    ohp = (int(round(float(ohx) * self.PX_PER_MM * sx_l)), int(round((float(self.raw_h - 1) - float(ohy) * self.PX_PER_MM) * sy_l)))
                    lmask = np.zeros(out.shape[:2], dtype=np.uint8)
                    cv2.circle(lmask, ohp, 7, 255, -1)
                    out = cv2.inpaint(out, lmask, 4, cv2.INPAINT_TELEA)
                cv2.circle(out, (int(round(hx_px * sx_l)), int(round(hy_px * sy_l))), 4, (80, 255, 50), -1, cv2.LINE_AA)

        # Repaint clean bottom HUD with updated CSV metrics
        if self.vh > self.PAN_H:
            out[self.PAN_H :, :] = np.array([30, 24, 22], dtype=np.uint8)
            t_s = float(row["time_s"]) if "time_s" in row.index and pd.notna(row["time_s"]) else sf / max(self.raw_fps, 1.0)
            wflow = str(row["water_flow"]) if "water_flow" in row.index and pd.notna(row["water_flow"]) else "N/A"
            h_str = f"({float(hx_mm):.2f},{float(hy_mm):.2f})mm" if head_ok else "N/A"
            spd_v = row.get("head_speed_mm_s", np.nan)
            spd_str = f"{float(spd_v):.1f}mm/s" if (head_ok and pd.notna(spd_v)) else "N/A"
            rel_v = row.get("heading_rel_flow_deg", np.nan)
            rel_str = f"{float(rel_v):+.1f}deg" if (head_ok and pd.notna(rel_v)) else "N/A"
            eye_v = row.get("inter_eye_dist_mm", np.nan)
            eye_str = f"{float(eye_v):.3f}mm" if (head_ok and pd.notna(eye_v)) else "N/A"
            tl_v = row.get("tail_length_mm", np.nan)
            tl_str = f"{float(tl_v):.2f}mm" if (head_ok and pd.notna(tl_v)) else "N/A"
            tip_v = row.get("tail_tip_angle_deg", np.nan)
            tip_str = f"{float(tip_v):+.1f}deg" if pd.notna(tip_v) else "N/A"
            mc_v = row.get("tail_max_curvature_rad_mm", np.nan)
            mc_str = f"{float(mc_v):.2f}" if pd.notna(mc_v) else "N/A"
            cv2.putText(out, f"t={t_s:5.2f}s (f={sf}) | Flow: {wflow} | Head={h_str} spd={spd_str} hdg_rel={rel_str}", (14, self.PAN_H + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (250, 245, 240), 1, cv2.LINE_AA)
            cv2.putText(out, f"EyeSep={eye_str} | TailLen={tl_str} | TipBend={tip_str} | MaxCurv={mc_str}rad/mm | State: H={h_st} T={t_st}", (14, self.PAN_H + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 225, 130), 1, cv2.LINE_AA)
        return out

    def mark_frame_absent(self, df: pd.DataFrame, sf: int) -> None:
        super().mark_frame_absent(df, sf)
        for c in (
            "head_speed_mm_s",
            "heading_rel_flow_deg",
            "inter_eye_dist_mm",
            "tail_length_mm",
            "tail_tip_angle_deg",
            "tail_mean_curvature_rad_mm",
            "tail_max_curvature_rad_mm",
        ):
            if c in df.columns:
                df.loc[sf, c] = np.nan

    def recompute_derived(self, df: pd.DataFrame, touched_sfs: Optional[Set[int]] = None) -> None:
        n = len(df)
        h_st = df["head_tracking_state"].astype(str).to_numpy()
        t_st = df["tail_tracking_state"].astype(str).to_numpy()
        present = h_st != "not_present"

        # Eye separation & relative heading
        lx = df["left_eye_x_mm"].to_numpy(dtype=np.float64)
        ly = df["left_eye_y_mm"].to_numpy(dtype=np.float64)
        rx = df["right_eye_x_mm"].to_numpy(dtype=np.float64)
        ry = df["right_eye_y_mm"].to_numpy(dtype=np.float64)
        eye_valid = np.isfinite(lx) & np.isfinite(ly) & np.isfinite(rx) & np.isfinite(ry)
        ed = np.where(eye_valid, np.hypot(lx - rx, ly - ry), np.nan)
        df["inter_eye_dist_mm"] = np.round(ed, 4)

        hdg = df["heading_deg"].to_numpy(dtype=np.float64)
        hdg_rel = np.where(np.isfinite(hdg), _wrap_deg_pm180(hdg - 90.0), np.nan)
        df["heading_deg"] = np.round(hdg, 2)
        df["heading_rel_flow_deg"] = np.round(hdg_rel, 2)

        # Speed over contiguous present spans
        hx = df["head_x_mm"].to_numpy(dtype=np.float64)
        hy = df["head_y_mm"].to_numpy(dtype=np.float64)
        spd = np.full(n, np.nan, dtype=np.float64)
        pres_m = present & np.isfinite(hx) & np.isfinite(hy)
        edges = np.diff(np.r_[False, pres_m, False].astype(int))
        for sa, sb in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            sa_i, sb_i = int(sa), int(sb)
            if sb_i - sa_i == 1:
                spd[sa_i] = 0.0
            else:
                spd[sa_i:sb_i] = np.hypot(np.gradient(hx[sa_i:sb_i]) * self.raw_fps, np.gradient(hy[sa_i:sb_i]) * self.raw_fps)
        df["head_speed_mm_s"] = np.round(spd, 3)

        # Tail metrics on touched or finite rows
        tx_cols = [f"tail_{k}_x_mm" for k in range(9)]
        ty_cols = [f"tail_{k}_y_mm" for k in range(9)]
        tx_m = df[tx_cols].to_numpy(dtype=np.float64)
        ty_m = df[ty_cols].to_numpy(dtype=np.float64)
        tl = df["tail_length_mm"].to_numpy(dtype=np.float64).copy()
        ta = df["tail_tip_angle_deg"].to_numpy(dtype=np.float64).copy()
        tmc = df["tail_mean_curvature_rad_mm"].to_numpy(dtype=np.float64).copy()
        txc = df["tail_max_curvature_rad_mm"].to_numpy(dtype=np.float64).copy()

        indices = sorted(touched_sfs) if touched_sfs is not None else range(n)
        for t in indices:
            if not (0 <= t < n):
                continue
            if not present[t] or np.any(~np.isfinite(tx_m[t])) or np.any(~np.isfinite(ty_m[t])):
                if not present[t]:
                    tl[t] = ta[t] = tmc[t] = txc[t] = np.nan
                continue
            dx_s = np.diff(tx_m[t])
            dy_s = np.diff(ty_m[t])
            seg_l = np.hypot(dx_s, dy_s)
            tot_l = float(seg_l.sum())
            tl[t] = tot_l
            if tot_l >= 0.3 and np.isfinite(hdg[t]):
                seg_ang = np.arctan2(dy_s, dx_s)
                back_rad = math.radians(float(_wrap_deg_pm180(hdg[t] + 180.0)))
                a0 = _wrap_rad_pm_pi(float(seg_ang[0]) - back_rad)
                d_angs = np.array([_wrap_rad_pm_pi(float(seg_ang[k] - seg_ang[k - 1])) for k in range(1, len(seg_ang))], dtype=np.float64)
                ta[t] = math.degrees(a0 + float(d_angs.sum()))
                mean_ds = tot_l / 8.0
                if mean_ds > 1e-4:
                    curvs = d_angs / mean_ds
                    tmc[t] = float(curvs.mean())
                    txc[t] = float(np.max(np.abs(curvs)))

        df["tail_length_mm"] = np.round(tl, 4)
        df["tail_tip_angle_deg"] = np.round(ta, 2)
        df["tail_mean_curvature_rad_mm"] = np.round(tmc, 4)
        df["tail_max_curvature_rad_mm"] = np.round(txc, 4)

        df["tracking_state"] = np.where(
            h_st == "not_present",
            "not_present",
            np.where(
                h_st != "visible",
                "occluded",
                np.where(
                    t_st == "estimated",
                    "estimated",
                    np.where((t_st == "partial") | (t_st == "not_present"), "partial", "visible"),
                ),
            ),
        )


class PredationAdapter(BehaviorAdapter):
    """Adapter for Mouse/Dunnart Cricket Predation (1200x524, Right schematic 45x38 cm)."""

    ARENA_W_CM = 45.0
    ARENA_H_CM = 38.0
    LEFT_W = 640
    PAN_H = 460
    RIGHT_W = 560
    PX_PER_CM = 10.0

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w, raw_h, fps)
        self.pred = "dunnart" if "dunnart_x_cm" in df.columns else "mouse"
        self.name = f"Predation ({self.pred.title()} + Cricket)"
        self.active_panel_hint = "Click on the Right arena schematic (top-down 45x38 cm floor)."
        self.ox = self.LEFT_W + (self.RIGHT_W - int(round(self.ARENA_W_CM * self.PX_PER_CM))) // 2 + 12  # 707
        self.oy = (self.PAN_H - int(round(self.ARENA_H_CM * self.PX_PER_CM))) // 2 - 4  # 36

        p_lbl = self.pred.title()
        self.features = [
            FeatureSpec("pred_body", f"{p_lbl} Body", "point", [f"{self.pred}_x_cm", f"{self.pred}_y_cm"], "cm", "#22c55e", state_col=f"{self.pred}_tracking_state", hint=f"Click {self.pred} body center on right arena schematic"),
            FeatureSpec("pred_nose", f"{p_lbl} Nose", "point", [f"{self.pred}_nose_x_cm", f"{self.pred}_nose_y_cm"], "cm", "#38bdf8", state_col=f"{self.pred}_tracking_state", hint=f"Click {self.pred} nose on right schematic (updates heading)"),
            FeatureSpec("pred_heading", f"{p_lbl} Heading", "vector", [f"{self.pred}_heading_deg"], "cm", "#facc15", anchor_feature="pred_body", state_col=f"{self.pred}_tracking_state", hint=f"Click nose direction from {self.pred} body center"),
            FeatureSpec("cricket", "Cricket", "point", ["cricket_x_cm", "cricket_y_cm"], "cm", "#ef4444", state_col="cricket_tracking_state", hint="Click cricket position on right arena schematic"),
        ]
        self.state_columns = [c for c in (f"{self.pred}_tracking_state", "cricket_tracking_state", "tracking_state") if c in df.columns]

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        w_px = int(round(self.ARENA_W_CM * self.PX_PER_CM))
        h_px = int(round(self.ARENA_H_CM * self.PX_PER_CM))
        return (self.ox, self.oy, self.ox + w_px, self.oy + h_px)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if u < self.LEFT_W or v > self.PAN_H:
            return None
        wx = float(np.clip((u - self.ox) / self.PX_PER_CM, 0.0, self.ARENA_W_CM))
        wy = float(np.clip(self.ARENA_H_CM - (v - self.oy) / self.PX_PER_CM, 0.0, self.ARENA_H_CM))
        return wx, wy

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        return (
            self.ox + float(wx) * self.PX_PER_CM,
            self.oy + (self.ARENA_H_CM - float(wy)) * self.PX_PER_CM,
        )

    def state_choices(self, col: str) -> List[str]:
        if col == "cricket_tracking_state":
            return ["visible", "occluded", "not_present"]
        return ["visible", "occluded", "not_present"]

    def apply_point_edit(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, wx: float, wy: float) -> None:
        super().apply_point_edit(df, sf, feature, wx, wy)
        if feature.key == "pred_nose":
            bx, by = df.loc[sf, f"{self.pred}_x_cm"], df.loc[sf, f"{self.pred}_y_cm"]
            if pd.notna(bx) and pd.notna(by):
                deg = _wrap_deg_pm180(math.degrees(math.atan2(float(wy) - float(by), float(wx) - float(bx))))
                df.loc[sf, f"{self.pred}_heading_deg"] = round(float(deg), 2)

    def clear_feature(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, state_val: str = "not_present") -> List[str]:
        cleared: List[str] = []
        if feature.key == "cricket":
            for c in ("cricket_x_cm", "cricket_y_cm", "cricket_speed_cm_s", "nose_cricket_dist_cm", "heading_rel_cricket_deg", f"{self.pred}_cricket_dist_cm"):
                if c in df.columns:
                    df.loc[sf, c] = np.nan
                    cleared.append(c)
            if "cricket_tracking_state" in df.columns:
                df.loc[sf, "cricket_tracking_state"] = state_val
            return cleared
        for f in self.features:
            if f.key != "cricket":
                cleared.extend(super().clear_feature(df, sf, f, state_val=state_val))
        for c in (f"{self.pred}_speed_cm_s", "nose_cricket_dist_cm", "heading_rel_cricket_deg", f"{self.pred}_cricket_dist_cm"):
            if c in df.columns:
                df.loc[sf, c] = np.nan
                cleared.append(c)
        return cleared

    def clear_state_group(self, df: pd.DataFrame, sf: int, col: str, value: str) -> List[str]:
        if col == "cricket_tracking_state" and value in ("not_present", "absent"):
            cr_f = self.get_feature_by_key("cricket")
            return self.clear_feature(df, sf, cr_f, state_val=value) if cr_f else []
        if col == f"{self.pred}_tracking_state" and value in ("not_present", "absent"):
            pb_f = self.get_feature_by_key("pred_body")
            return self.clear_feature(df, sf, pb_f, state_val=value) if pb_f else []
        if col == "tracking_state" and value in ("not_present", "absent"):
            self.mark_frame_absent(df, sf)
            return [c for f in self.features for c in f.columns if c in df.columns]
        return []

    def mark_frame_absent(self, df: pd.DataFrame, sf: int) -> None:
        super().mark_frame_absent(df, sf)
        for c in (f"{self.pred}_speed_cm_s", "cricket_speed_cm_s", "nose_cricket_dist_cm", "heading_rel_cricket_deg", f"{self.pred}_cricket_dist_cm"):
            if c in df.columns:
                df.loc[sf, c] = np.nan

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        if raw_rgb is not None:
            out[: self.PAN_H, : self.LEFT_W] = cv2.resize(raw_rgb, (self.LEFT_W, self.PAN_H), interpolation=cv2.INTER_AREA)
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, self.LEFT_W, self.PAN_H))
        # Clean right schematic panel
        out[: self.PAN_H, self.LEFT_W :] = np.array([28, 32, 38], dtype=np.uint8)
        w_px = int(round(self.ARENA_W_CM * self.PX_PER_CM))
        h_px = int(round(self.ARENA_H_CM * self.PX_PER_CM))
        cv2.rectangle(out, (self.ox, self.oy), (self.ox + w_px, self.oy + h_px), (235, 240, 246), -1)
        for gx_cm in range(5, 45, 5):
            px = int(round(self.ox + gx_cm * self.PX_PER_CM))
            cv2.line(out, (px, self.oy), (px, self.oy + h_px), (210, 218, 228), 1)
        for gy_cm in range(5, 38, 5):
            py = int(round(self.oy + (self.ARENA_H_CM - gy_cm) * self.PX_PER_CM))
            cv2.line(out, (self.ox, py), (self.ox + w_px, py), (210, 218, 228), 1)
        cv2.rectangle(out, (self.ox, self.oy), (self.ox + w_px, self.oy + h_px), (90, 105, 125), 2)
        cv2.putText(out, f"Rectified Arena ({int(self.ARENA_W_CM)} x {int(self.ARENA_H_CM)} cm)", (self.ox, max(20, self.oy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1, cv2.LINE_AA)
        return out

    def recompute_derived(self, df: pd.DataFrame, touched_sfs: Optional[Set[int]] = None) -> None:
        p = self.pred
        mx = df[f"{p}_x_cm"].to_numpy(dtype=np.float64)
        my = df[f"{p}_y_cm"].to_numpy(dtype=np.float64)
        mnx = df[f"{p}_nose_x_cm"].to_numpy(dtype=np.float64)
        mny = df[f"{p}_nose_y_cm"].to_numpy(dtype=np.float64)
        cx = df["cricket_x_cm"].to_numpy(dtype=np.float64)
        cy = df["cricket_y_cm"].to_numpy(dtype=np.float64)
        mhdg = df[f"{p}_heading_deg"].to_numpy(dtype=np.float64)

        df[f"{p}_speed_cm_s"] = np.round(np.hypot(np.gradient(mx) * self.fps, np.gradient(my) * self.fps), 3)
        df["cricket_speed_cm_s"] = np.round(np.hypot(np.gradient(cx) * self.fps, np.gradient(cy) * self.fps), 3)

        dist_mc = np.hypot(cx - mx, cy - my)
        dist_nc = np.hypot(cx - mnx, cy - mny)
        bearing = np.degrees(np.arctan2(cy - my, cx - mx))
        rel_h = _wrap_deg_pm180(bearing - mhdg)

        df[f"{p}_cricket_dist_cm"] = np.round(dist_mc, 4)
        df["nose_cricket_dist_cm"] = np.round(dist_nc, 4)
        df["heading_rel_cricket_deg"] = np.round(rel_h, 2)

        ps = df[f"{p}_tracking_state"].astype(str)
        cs = df["cricket_tracking_state"].astype(str)
        if "tracking_state" in df.columns:
            df["tracking_state"] = np.where((ps == "visible") & (cs == "visible"), "visible", np.where(cs == "not_present", "cricket_not_present", "occluded"))


class LoomingAdapter(BehaviorAdapter):
    """Adapter for Looming Escape (`960x860` stacked, bottom schematic 60x20 cm)."""

    name = "Looming Escape"
    active_panel_hint = "Click on Bottom 60x20 cm arena schematic (y >= 570)."
    ARENA_W_CM = 60.0
    ARENA_H_CM = 20.0
    PX_PER_CM = 13.5
    OX = 78
    OY = 570

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w, raw_h, fps)
        self.features = [
            FeatureSpec("pos", "Mouse Position", "point", ["x_cm", "y_cm"], "cm", "#22c55e", state_col="tracking_state", hint="Click mouse position on bottom schematic"),
            FeatureSpec("heading", "Heading", "vector", ["heading_deg"], "cm", "#facc15", anchor_feature="pos", state_col="tracking_state", hint="Click facing direction from mouse position"),
        ]
        self.state_columns = [c for c in ("tracking_state", "stimulus") if c in df.columns]

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        return (self.OX, self.OY, self.OX + int(round(self.ARENA_W_CM * self.PX_PER_CM)), self.OY + int(round(self.ARENA_H_CM * self.PX_PER_CM)))

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if v < 540:
            return None
        wx = float(np.clip((u - self.OX) / self.PX_PER_CM, 0.0, self.ARENA_W_CM))
        wy = float(np.clip(self.ARENA_H_CM - (v - self.OY) / self.PX_PER_CM, 0.0, self.ARENA_H_CM))
        return wx, wy

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        return (self.OX + float(wx) * self.PX_PER_CM, self.OY + (self.ARENA_H_CM - float(wy)) * self.PX_PER_CM)

    def state_choices(self, col: str) -> List[str]:
        return ["OFF", "ON"] if col == "stimulus" else ["visible", "occluded", "not_present"]

    def recompute_derived(self, df: pd.DataFrame, touched_sfs: Optional[Set[int]] = None) -> None:
        x = df["x_cm"].to_numpy(dtype=np.float64)
        y = df["y_cm"].to_numpy(dtype=np.float64)
        df["speed_cm_s"] = np.round(np.hypot(np.gradient(x) * self.fps, np.gradient(y) * self.fps), 3)
        df["distance_to_shelter_cm"] = np.round(np.maximum(0.0, 50.0 - x), 4)
        if "in_shelter" in df.columns:
            df["in_shelter"] = x >= 50.0

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        if raw_rgb is not None:
            out[:540, :] = cv2.resize(raw_rgb, (self.vw, 540), interpolation=cv2.INTER_AREA)
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, self.vw, 540))
        out[540:, :] = np.array([28, 32, 38], dtype=np.uint8)
        w_px = int(round(self.ARENA_W_CM * self.PX_PER_CM))
        h_px = int(round(self.ARENA_H_CM * self.PX_PER_CM))
        cv2.rectangle(out, (self.OX, self.OY), (self.OX + w_px, self.OY + h_px), (235, 240, 246), -1)
        sh_x = int(round(self.OX + 50.0 * self.PX_PER_CM))
        cv2.rectangle(out, (sh_x, self.OY), (self.OX + w_px, self.OY + h_px), (246, 224, 220), -1)
        cv2.rectangle(out, (self.OX, self.OY), (self.OX + w_px, self.OY + h_px), (90, 105, 125), 2)
        return out


class OpenFieldAdapter(BehaviorAdapter):
    """Adapter for Open-Field Spotlight (`1200x480`, right 50x50 cm schematic)."""

    name = "Open-Field Spotlight"
    active_panel_hint = "Click on Right 50x50 cm floor schematic (x >= 744)."
    ARENA_W_CM = 50.0
    ARENA_H_CM = 50.0
    OX = 744
    OY = 46
    PX_PER_CM = 356.0 / 50.0

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w, raw_h, fps)
        self.features = [FeatureSpec("pos", "Mouse Position", "point", ["x_cm", "y_cm"], "cm", "#22c55e", state_col="tracking_state", hint="Click mouse position on right 50x50 cm schematic")]
        self.state_columns = [c for c in ("tracking_state",) if c in df.columns]

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        return (self.OX, self.OY, self.OX + 356, self.OY + 356)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if u < 640:
            return None
        return (
            float(np.clip((u - self.OX) / self.PX_PER_CM, 0.0, self.ARENA_W_CM)),
            float(np.clip(self.ARENA_H_CM - (v - self.OY) / self.PX_PER_CM, 0.0, self.ARENA_H_CM)),
        )

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        return (self.OX + float(wx) * self.PX_PER_CM, self.OY + (self.ARENA_H_CM - float(wy)) * self.PX_PER_CM)

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        if raw_rgb is not None:
            out[:, :640] = cv2.resize(raw_rgb, (640, self.vh), interpolation=cv2.INTER_AREA)
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, 640, self.vh))
        out[:, 640:] = np.array([28, 32, 38], dtype=np.uint8)
        cv2.rectangle(out, (self.OX, self.OY), (self.OX + 356, self.OY + 356), (235, 240, 246), -1)
        for step_cm in range(10, 50, 10):
            px = int(round(self.OX + step_cm * self.PX_PER_CM))
            py = int(round(self.OY + step_cm * self.PX_PER_CM))
            cv2.line(out, (px, self.OY), (px, self.OY + 356), (210, 218, 228), 1)
            cv2.line(out, (self.OX, py), (self.OX + 356, py), (210, 218, 228), 1)
        cv2.rectangle(out, (self.OX, self.OY), (self.OX + 356, self.OY + 356), (90, 105, 125), 2)
        return out


class HBoxAdapter(BehaviorAdapter):
    """Adapter for H-Box Foraging (`1000x640` stacked, bottom schematic)."""

    name = "H-Box Foraging"
    active_panel_hint = "Click on Bottom 3-zone schematic (y >= 328)."
    OX = 90
    Y_BOT = 604
    PX_PER_CM = 12.0

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w, raw_h, fps)
        self.features = [FeatureSpec("pos", "Mouse Position", "point", ["x_cm", "y_cm"], "cm", "#22c55e", state_col="tracking_state", hint="Click mouse position on bottom H-box schematic")]
        self.state_columns = [c for c in ("tracking_state", "zone") if c in df.columns]

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        return (self.OX, self.Y_BOT - 240, self.OX + int(round(70.0 * self.PX_PER_CM)), self.Y_BOT)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if v < 328:
            return None
        return (
            float(np.clip((u - self.OX) / self.PX_PER_CM, 0.0, 70.0)),
            float(np.clip((self.Y_BOT - v) / self.PX_PER_CM, 0.0, 20.0)),
        )

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        return (self.OX + float(wx) * self.PX_PER_CM, self.Y_BOT - float(wy) * self.PX_PER_CM)

    def state_choices(self, col: str) -> List[str]:
        return ["refuge", "corridor", "feeding_zone"] if col == "zone" else ["visible", "occluded", "not_present"]

    def recompute_derived(self, df: pd.DataFrame, touched_sfs: Optional[Set[int]] = None) -> None:
        x = df["x_cm"].to_numpy(dtype=np.float64)
        st = df["tracking_state"].astype(str).to_numpy()
        df["zone"] = np.where(st == "not_present", "not_present", np.where(x < 20.0, "refuge", np.where(x <= 55.0, "corridor", "feeding_zone")))

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        if raw_rgb is not None:
            out[:328, :] = cv2.resize(raw_rgb, (self.vw, 328), interpolation=cv2.INTER_AREA)
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, self.vw, 328))
        out[328:, :] = np.array([28, 32, 38], dtype=np.uint8)
        x0, y0, x1, y1 = self.editable_rect_px(vf)
        cv2.rectangle(out, (x0, y0), (x1, y1), (235, 240, 246), -1)
        x_r = int(round(self.OX + 20.0 * self.PX_PER_CM))
        x_f = int(round(self.OX + 55.0 * self.PX_PER_CM))
        cv2.line(out, (x_r, y0), (x_r, y1), (160, 170, 185), 1)
        cv2.line(out, (x_f, y0), (x_f, y1), (160, 170, 185), 1)
        cv2.rectangle(out, (x0, y0), (x1, y1), (90, 105, 125), 2)
        return out


class PoleDescentAdapter(BehaviorAdapter):
    """Adapter for Pole Descent Visual Cliff (`1216x480`: left raw 696x392 + right schematic)."""

    name = "Pole Descent Visual Cliff"
    active_panel_hint = "Edit Image Position on Left raw video, OR Floor Position on Right schematic (x >= 744)."
    ARENA_SIZE_CM = 81.28

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w or 696, raw_h or 392, fps)
        self.pw = 520
        self.left_w = max(1, self.vw - self.pw)
        self.ax0 = self.left_w + 48
        arena_box = min(self.pw - 48 - 104, self.vh - 34 - 58)
        self.arena_px = arena_box
        self.ay0 = 34 + max(0, (self.vh - 34 - 58 - arena_box) // 2)
        self.scale = float(arena_box) / self.ARENA_SIZE_CM

        self.features = [
            FeatureSpec("floor_pos", "Floor Position (cm)", "point", ["x_cm", "y_cm"], "cm", "#22c55e", state_col="tracking_state", hint="Click calibrated floor position on right schematic"),
            FeatureSpec("img_pos", "Image Position (px)", "point", ["u_px", "v_px"], "px", "#38bdf8", state_col="tracking_state", hint="Click raw pixel position on left camera panel"),
        ]
        self.state_columns = [c for c in ("tracking_state", "region", "quadrant") if c in df.columns]

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        if feature is not None and feature.key == "img_pos":
            return (0, 0, self.raw_w, self.raw_h)
        return (self.ax0, self.ay0, self.ax0 + self.arena_px, self.ay0 + self.arena_px)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if feature.key == "img_pos":
            if u > self.left_w or v > self.raw_h:
                return None
            return float(np.clip(u, 0.0, self.raw_w - 1)), float(np.clip(v, 0.0, self.raw_h - 1))
        if u < self.left_w:
            return None
        wx = float(np.clip((u - self.ax0) / self.scale, 0.0, self.ARENA_SIZE_CM))
        wy = float(np.clip(self.ARENA_SIZE_CM - (v - self.ay0) / self.scale, 0.0, self.ARENA_SIZE_CM))
        return wx, wy

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if feature.key == "img_pos":
            return float(wx), float(wy)
        return (self.ax0 + float(wx) * self.scale, self.ay0 + (self.ARENA_SIZE_CM - float(wy)) * self.scale)

    def state_choices(self, col: str) -> List[str]:
        if col == "region":
            return ["pole", "cone", "surface"]
        if col == "quadrant":
            return ["NE", "NW", "SW", "SE"]
        return ["visible", "occluded", "not_present"]

    def recompute_derived(self, df: pd.DataFrame, touched_sfs: Optional[Set[int]] = None) -> None:
        x = df["x_cm"].to_numpy(dtype=np.float64)
        y = df["y_cm"].to_numpy(dtype=np.float64)
        half = 0.5 * self.ARENA_SIZE_CM
        df["radial_cm"] = np.round(np.hypot(x - half, y - half), 4)
        if "quadrant" in df.columns:
            df["quadrant"] = np.where(
                x >= half,
                np.where(y >= half, "NE", "SE"),
                np.where(y >= half, "NW", "SW"),
            )

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        if raw_rgb is not None:
            out[: self.raw_h, : self.left_w] = cv2.resize(raw_rgb, (self.left_w, self.raw_h), interpolation=cv2.INTER_AREA)
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, self.left_w, self.raw_h))
        out[:, self.left_w :] = np.array([28, 32, 38], dtype=np.uint8)
        cv2.rectangle(out, (self.ax0, self.ay0), (self.ax0 + self.arena_px, self.ay0 + self.arena_px), (235, 240, 246), -1)
        mid_x = self.ax0 + self.arena_px // 2
        mid_y = self.ay0 + self.arena_px // 2
        cv2.line(out, (mid_x, self.ay0), (mid_x, self.ay0 + self.arena_px), (190, 198, 210), 1)
        cv2.line(out, (self.ax0, mid_y), (self.ax0 + self.arena_px, mid_y), (190, 198, 210), 1)
        cv2.rectangle(out, (self.ax0, self.ay0), (self.ax0 + self.arena_px, self.ay0 + self.arena_px), (90, 105, 125), 2)
        return out


class PupilAdapter(BehaviorAdapter):
    """Adapter for Head-Fixed Pupil (`raw_w x (raw_h + 80)`, direct 1:1 eye video)."""

    name = "Head-Fixed Pupil"
    active_panel_hint = "Click pupil center or trace pupil rim directly on top eye video."

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w or vw, raw_h or max(1, vh - 80), fps)
        self.features = [
            FeatureSpec("center", "Pupil Center", "point", ["pupil_x_px", "pupil_y_px"], "px", "#22c55e", state_col="tracking_state", hint="Click pupil center on eye panel"),
            FeatureSpec(
                "ellipse",
                "Pupil Ellipse (trace rim)",
                "ellipse",
                ["pupil_x_px", "pupil_y_px", "pupil_major_px", "pupil_minor_px", "pupil_angle_deg", "pupil_diam_px", "pupil_area_px"],
                "px",
                "#38bdf8",
                n_points=5,
                state_col="tracking_state",
                hint="Trace around the pupil boundary (or click >=5 rim points)",
            ),
        ]
        self.state_columns = [c for c in ("tracking_state",) if c in df.columns]

    def editable_rect_px(self, vf: int, feature: Optional[FeatureSpec] = None) -> Tuple[int, int, int, int]:
        return (0, 0, self.raw_w, self.raw_h)

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if u < 0 or u > self.raw_w or v < 0 or v > self.raw_h:
            return None
        return float(u), float(v)

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        return float(wx), float(wy)

    def state_choices(self, col: str) -> List[str]:
        return ["visible", "blink", "occluded"]

    def mark_frame_absent(self, df: pd.DataFrame, sf: int) -> None:
        for f in self.features:
            for col in f.columns:
                if col in df.columns:
                    df.loc[sf, col] = np.nan
        if "tracking_state" in df.columns:
            df.loc[sf, "tracking_state"] = "blink"

    def clear_feature(self, df: pd.DataFrame, sf: int, feature: FeatureSpec, state_val: str = "blink") -> List[str]:
        self.mark_frame_absent(df, sf)
        return [c for f in self.features for c in f.columns if c in df.columns]

    def build_clean_base_rgb(
        self,
        tracked_rgb: np.ndarray,
        raw_rgb: Optional[np.ndarray],
        df: pd.DataFrame,
        orig_df: pd.DataFrame,
        sf: int,
        vf: int,
    ) -> np.ndarray:
        out = tracked_rgb.copy()
        if raw_rgb is not None:
            out[: self.raw_h, : self.raw_w] = cv2.resize(raw_rgb, (self.raw_w, self.raw_h), interpolation=cv2.INTER_AREA)
        else:
            out = self._inpaint_old_overlays_rgb(out, orig_df, sf, vf, region_box=(0, 0, self.raw_w, self.raw_h))
        if self.vh > self.raw_h:
            out[self.raw_h :, :] = np.array([28, 30, 34], dtype=np.uint8)
            row = df.iloc[sf]
            st = str(row.get("tracking_state", "visible"))
            diam = row.get("pupil_diam_px", np.nan)
            d_str = f"{float(diam):.1f}px" if pd.notna(diam) else "N/A"
            cv2.putText(out, f"f={sf} | D={d_str} | State: {st}", (12, self.raw_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1, cv2.LINE_AA)
        return out


class GenericSchemaAdapter(BehaviorAdapter):
    """Fallback adapter discovering arbitrary point, vector, polyline, and state columns via regex."""

    name = "Generic Schema"
    active_panel_hint = "Direct video click mapping (use Calibrate Area for custom metric floors)."
    PALETTE = ["#22c55e", "#38bdf8", "#fb923c", "#ec4899", "#facc15", "#a855f7"]

    def __init__(self, df: pd.DataFrame, vw: int, vh: int, raw_w: Optional[int], raw_h: Optional[int], fps: float) -> None:
        super().__init__(df, vw, vh, raw_w, raw_h, fps)
        cols = list(df.columns)
        col_set = set(cols)
        used: Set[str] = set()
        color_i = 0

        # 1. Discover multi-point polylines: <base>_<idx>_x(_<unit>)? paired with _y
        poly_groups: Dict[Tuple[str, str], Dict[int, Tuple[str, str]]] = {}
        for c in cols:
            m = re.match(r"^(.+)_(\d+)_x(?:_([a-zA-Z]+))?$", c)
            if not m:
                continue
            base, idx_s, unit = m.group(1), m.group(2), m.group(3) or "px"
            yc = f"{base}_{idx_s}_y_{unit}" if m.group(3) else f"{base}_{idx_s}_y"
            if yc in col_set:
                poly_groups.setdefault((base, unit), {})[int(idx_s)] = (c, yc)

        for (base, unit), pts_map in poly_groups.items():
            if len(pts_map) >= 3:
                ordered = sorted(pts_map.keys())
                pcols: List[str] = []
                for idx in ordered:
                    xc, yc = pts_map[idx]
                    pcols.extend([xc, yc])
                    used.update([xc, yc])
                col_hex = self.PALETTE[color_i % len(self.PALETTE)]
                color_i += 1
                self.features.append(
                    FeatureSpec(
                        key=f"poly_{base}",
                        label=f"{base.replace('_', ' ').title()} ({len(ordered)} pts)",
                        kind="polyline",
                        columns=pcols,
                        unit=unit,
                        color_hex=col_hex,
                        n_points=len(ordered),
                        hint=f"Trace {base} across frame; resamples to {len(ordered)} equal-arclength points",
                    )
                )

        # 2. Discover ellipses: <base>_major_px + <base>_minor_px + <base>_x_px
        for c in cols:
            m = re.match(r"^(.+)_major_([a-zA-Z]+)$", c)
            if not m:
                continue
            base, unit = m.group(1), m.group(2)
            req = [f"{base}_x_{unit}", f"{base}_y_{unit}", c, f"{base}_minor_{unit}", f"{base}_angle_deg"]
            if all(r in col_set for r in req):
                extra = [r for r in (f"{base}_diam_{unit}", f"{base}_area_{unit}") if r in col_set]
                used.update(req + extra)
                col_hex = self.PALETTE[color_i % len(self.PALETTE)]
                color_i += 1
                self.features.append(
                    FeatureSpec(
                        key=f"ellipse_{base}",
                        label=f"{base.replace('_', ' ').title()} Ellipse",
                        kind="ellipse",
                        columns=req + extra,
                        unit=unit,
                        color_hex=col_hex,
                        n_points=5,
                        hint=f"Trace {base} rim (>=5 points)",
                    )
                )

        # 3. Discover single point pairs
        first_point_key: Optional[str] = None
        for c in cols:
            if c in used:
                continue
            m = re.match(r"^(?:(.+)_)?x(?:_([a-zA-Z]+))?$", c)
            if not m:
                continue
            prefix, unit = m.group(1), m.group(2) or "px"
            yc = f"{prefix}_y_{unit}" if (prefix and m.group(2)) else (f"{prefix}_y" if prefix else (f"y_{unit}" if m.group(2) else "y"))
            if yc in col_set and yc not in used:
                used.update([c, yc])
                col_hex = self.PALETTE[color_i % len(self.PALETTE)]
                color_i += 1
                key = f"pt_{prefix or 'pos'}"
                if first_point_key is None:
                    first_point_key = key
                lbl = (prefix.replace("_", " ").title() if prefix else "Position") + f" ({unit})"
                self.features.append(FeatureSpec(key=key, label=lbl, kind="point", columns=[c, yc], unit=unit, color_hex=col_hex, hint=f"Click to set {lbl}"))

        # 4. Discover heading angles
        for c in cols:
            if "heading" in c.lower() and c.endswith("_deg") and first_point_key is not None:
                self.features.append(
                    FeatureSpec(
                        key=f"vec_{c}",
                        label=c.replace("_", " ").title(),
                        kind="vector",
                        columns=[c],
                        unit=self.features[0].unit if self.features else "px",
                        color_hex="#facc15",
                        anchor_feature=first_point_key,
                        hint=f"Click direction to set {c}",
                    )
                )

        # 5. State columns & metric calibration bounds
        self.state_columns = [c for c in cols if any(tok in c.lower() for tok in ("tracking_state", "state", "zone", "region", "quadrant"))][:5]
        self._unit_bounds: Dict[str, Tuple[float, float, float, float]] = {}
        self.custom_cal: Optional[Tuple[float, float, float, float, float, float, float, float]] = None
        has_metric = any(f.unit != "px" for f in self.features)
        self.calibration_supported = has_metric

        for f in self.features:
            if f.unit != "px" and f.unit not in self._unit_bounds:
                xs = df[f.columns[0]].to_numpy(dtype=np.float64)
                ys = df[f.columns[1]].to_numpy(dtype=np.float64)
                fx, fy = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
                xlo, xhi = (float(fx.min()), float(fx.max())) if len(fx) else (0.0, 50.0)
                ylo, yhi = (float(fy.min()), float(fy.max())) if len(fy) else (0.0, 50.0)
                if abs(xhi - xlo) < 1e-3:
                    xlo, xhi = 0.0, 50.0
                if abs(yhi - ylo) < 1e-3:
                    ylo, yhi = 0.0, 50.0
                self._unit_bounds[f.unit] = (xlo, xhi, ylo, yhi)

    def set_two_point_calibration(self, u0: float, v0: float, x0: float, y0: float, u1: float, v1: float, x1: float, y1: float) -> None:
        self.custom_cal = (float(u0), float(v0), float(x0), float(y0), float(u1), float(v1), float(x1), float(y1))

    def video_px_to_world(self, u: float, v: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if feature.unit == "px":
            return float(np.clip(u, 0.0, self.vw - 1)), float(np.clip(v, 0.0, self.vh - 1))
        if self.custom_cal is not None:
            u0, v0, x0, y0, u1, v1, x1, y1 = self.custom_cal
            du = u1 - u0 if abs(u1 - u0) > 1e-6 else 1.0
            dv = v1 - v0 if abs(v1 - v0) > 1e-6 else 1.0
            return x0 + (u - u0) * (x1 - x0) / du, y0 + (v - v0) * (y1 - y0) / dv
        xlo, xhi, ylo, yhi = self._unit_bounds.get(feature.unit, (0.0, 50.0, 0.0, 50.0))
        wx = xlo + (u / float(max(1, self.vw))) * (xhi - xlo)
        wy = yhi - (v / float(max(1, self.vh))) * (yhi - ylo)
        return float(wx), float(wy)

    def world_to_video_px(self, wx: float, wy: float, vf: int, feature: FeatureSpec) -> Optional[Tuple[float, float]]:
        if feature.unit == "px":
            return float(wx), float(wy)
        if self.custom_cal is not None:
            u0, v0, x0, y0, u1, v1, x1, y1 = self.custom_cal
            dx = x1 - x0 if abs(x1 - x0) > 1e-6 else 1.0
            dy = y1 - y0 if abs(y1 - y0) > 1e-6 else 1.0
            return u0 + (float(wx) - x0) * (u1 - u0) / dx, v0 + (float(wy) - y0) * (v1 - v0) / dy
        xlo, xhi, ylo, yhi = self._unit_bounds.get(feature.unit, (0.0, 50.0, 0.0, 50.0))
        u = ((float(wx) - xlo) / max(1e-6, xhi - xlo)) * float(self.vw)
        v = ((yhi - float(wy)) / max(1e-6, yhi - ylo)) * float(self.vh)
        return u, v


def detect_behavior_adapter(
    df: pd.DataFrame,
    video_w: int,
    video_h: int,
    raw_w: Optional[int],
    raw_h: Optional[int],
    fps: float,
    stride: int = 1,
) -> BehaviorAdapter:
    """Inspect CSV columns and video geometry to instantiate the matching BehaviorAdapter."""
    cols = set(df.columns)
    if "head_x_mm" in cols and "tail_0_x_mm" in cols:
        return ZfishRheotaxisAdapter(df, video_w, video_h, raw_w, raw_h, fps, stride=stride)
    if "cricket_x_cm" in cols and ("mouse_x_cm" in cols or "dunnart_x_cm" in cols):
        return PredationAdapter(df, video_w, video_h, raw_w, raw_h, fps)
    if "x_cm" in cols and "y_cm" in cols and "distance_to_shelter_cm" in cols:
        return LoomingAdapter(df, video_w, video_h, raw_w, raw_h, fps)
    if "u_px" in cols and "v_px" in cols and "z_cm" in cols:
        return PoleDescentAdapter(df, video_w, video_h, raw_w, raw_h, fps)
    if "pupil_x_px" in cols and "pupil_y_px" in cols:
        return PupilAdapter(df, video_w, video_h, raw_w, raw_h, fps)
    if "x_cm" in cols and "y_cm" in cols and "zone" in cols:
        return HBoxAdapter(df, video_w, video_h, raw_w, raw_h, fps)
    if "x_cm" in cols and "y_cm" in cols and "visible_light" in cols:
        return OpenFieldAdapter(df, video_w, video_h, raw_w, raw_h, fps)
    return GenericSchemaAdapter(df, video_w, video_h, raw_w, raw_h, fps)


class EditSession:
    """Manages editable DataFrame state, stride propagation, Undo/Redo, and interpolation."""

    def __init__(self, media: CompanionMedia) -> None:
        self.media = media
        self.orig_df = pd.read_csv(media.csv_path)
        self.df = self.orig_df.copy()
        self.adapter = detect_behavior_adapter(
            self.df,
            media.video_width,
            media.video_height,
            media.raw_width,
            media.raw_height,
            media.raw_fps or media.video_fps,
            stride=media.frame_stride,
        )
        self.edited_video_frames: Dict[int, Set[str]] = {}
        self._undo_stack: List[Tuple[int, int, pd.DataFrame, Dict[int, Set[str]]]] = []
        self._redo_stack: List[Tuple[int, int, pd.DataFrame, Dict[int, Set[str]]]] = []

    def source_frame(self, vf: int) -> int:
        n = len(self.df)
        if n == 0:
            return 0
        return max(0, min(n - 1, int(vf) * max(1, self.media.frame_stride)))

    def video_frame_for_source(self, sf: int) -> int:
        vf = int(round(max(0, int(sf)) / float(max(1, self.media.frame_stride))))
        return max(0, min(max(0, self.media.video_frame_count - 1), vf))

    def _copy_edited_map(self) -> Dict[int, Set[str]]:
        return {k: set(v) for k, v in self.edited_video_frames.items()}

    def _push_undo(self, lo: int, hi: int) -> None:
        snap = self.df.iloc[lo : hi + 1].copy()
        self._undo_stack.append((lo, hi, snap, self._copy_edited_map()))
        if len(self._undo_stack) > 60:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _apply_undo_redo(self, src_stack: List[Any], dst_stack: List[Any]) -> Optional[int]:
        if not src_stack:
            return None
        lo, hi, snap, ed_map = src_stack.pop()
        cur_snap = self.df.iloc[lo : hi + 1].copy()
        dst_stack.append((lo, hi, cur_snap, self._copy_edited_map()))
        self.df.iloc[lo : hi + 1] = snap
        self.edited_video_frames = ed_map
        return lo

    def undo(self) -> Optional[int]:
        return self._apply_undo_redo(self._undo_stack, self._redo_stack)

    def redo(self) -> Optional[int]:
        return self._apply_undo_redo(self._redo_stack, self._undo_stack)

    def _blend_stride_neighbors(
        self,
        vf: int,
        prop_cols: Optional[List[str]] = None,
        prop_states: Optional[List[str]] = None,
        force_propagate: bool = False,
    ) -> Set[int]:
        """Smoothly blend edits at video frame ``vf`` across surrounding sub-stride source frames."""
        stride = max(1, self.media.frame_stride)
        sf = self.source_frame(vf)
        touched = {sf}
        if stride <= 1:
            return touched

        n = len(self.df)
        if prop_cols is None:
            num_cols = [c for f in self.adapter.features for c in f.columns if f.kind != "vector" and c in self.df.columns]
            ang_cols = [f.columns[0] for f in self.adapter.features if f.kind == "vector" and f.columns[0] in self.df.columns]
        else:
            vec_set = {f.columns[0] for f in self.adapter.features if f.kind == "vector"}
            num_cols = [c for c in prop_cols if c in self.df.columns and c not in vec_set]
            ang_cols = [c for c in prop_cols if c in self.df.columns and c in vec_set]
        state_cols = [sc for sc in (prop_states if prop_states is not None else self.adapter.state_columns) if sc in self.df.columns]

        for direction, nb_vf in ((-1, vf - 1), (1, vf + 1)):
            if nb_vf < 0 or nb_vf >= self.media.video_frame_count:
                continue
            nb_sf = self.source_frame(nb_vf)
            if nb_sf == sf:
                continue
            if (not force_propagate) and (nb_vf in self.edited_video_frames):
                lo_s, hi_s = (nb_sf, sf) if direction < 0 else (sf, nb_sf)
                self._interpolate_source_range(lo_s, hi_s, num_cols, ang_cols)
                touched.update(range(lo_s, hi_s + 1))
            else:
                half = stride // 2
                for k in range(1, half + 1):
                    idx = sf + direction * k
                    if 0 <= idx < n:
                        for c in num_cols:
                            self.df.loc[idx, c] = self.df.loc[sf, c]
                        for ac in ang_cols:
                            self.df.loc[idx, ac] = self.df.loc[sf, ac]
                        for sc in state_cols:
                            self.df.loc[idx, sc] = self.df.loc[sf, sc]
                        touched.add(idx)
        return touched

    def _interpolate_source_range(self, s0: int, s1: int, num_cols: List[str], ang_cols: List[str]) -> None:
        if s1 - s0 <= 1:
            return
        steps = s1 - s0
        for step in range(1, steps):
            a = step / float(steps)
            r = s0 + step
            for c in num_cols:
                v0, v1 = self.df.loc[s0, c], self.df.loc[s1, c]
                if pd.notna(v0) and pd.notna(v1):
                    self.df.loc[r, c] = round((1.0 - a) * float(v0) + a * float(v1), 4)
            for ac in ang_cols:
                v0, v1 = self.df.loc[s0, ac], self.df.loc[s1, ac]
                if pd.notna(v0) and pd.notna(v1):
                    d = float(_wrap_deg_pm180(float(v1) - float(v0)))
                    self.df.loc[r, ac] = round(float(_wrap_deg_pm180(float(v0) + a * d)), 2)

    def apply_edit(self, vf: int, feature: FeatureSpec, world_pts: np.ndarray) -> None:
        sf = self.source_frame(vf)
        stride = max(1, self.media.frame_stride)
        lo = max(0, sf - stride)
        hi = min(len(self.df) - 1, sf + stride)
        self._push_undo(lo, hi)

        if feature.kind == "point":
            self.adapter.apply_point_edit(self.df, sf, feature, float(world_pts[0, 0]), float(world_pts[0, 1]))
        elif feature.kind == "vector":
            self.adapter.apply_vector_edit(self.df, sf, feature, float(world_pts[0, 0]), float(world_pts[0, 1]))
        elif feature.kind == "polyline":
            self.adapter.apply_polyline_edit(self.df, sf, feature, world_pts)
        elif feature.kind == "ellipse":
            self.adapter.apply_ellipse_edit(self.df, sf, feature, world_pts)

        # Ensure whole-frame tracking_state is no longer stuck in absent/not_present when editing
        if "tracking_state" in self.df.columns and str(self.df.loc[sf, "tracking_state"]) in ("not_present", "absent", "blink"):
            self.df.loc[sf, "tracking_state"] = "visible"

        prop_states = [feature.state_col] if feature.state_col else []
        if "tracking_state" in self.df.columns and "tracking_state" not in prop_states:
            prop_states.append("tracking_state")
        touched = self._blend_stride_neighbors(vf, prop_cols=list(feature.columns), prop_states=prop_states)
        self.edited_video_frames.setdefault(vf, set()).add(feature.key)
        self.adapter.recompute_derived(self.df, touched)

    def set_state_value(self, vf: int, col: str, value: str) -> None:
        sf = self.source_frame(vf)
        stride = max(1, self.media.frame_stride)
        lo = max(0, sf - stride)
        hi = min(len(self.df) - 1, sf + stride)
        self._push_undo(lo, hi)
        cleared_cols: List[str] = []
        if col in self.df.columns:
            self.df.loc[sf, col] = value
            cleared_cols = self.adapter.clear_state_group(self.df, sf, col, value)
        prop_states = [col] + (["tracking_state"] if "tracking_state" in self.df.columns and col != "tracking_state" else [])
        touched = self._blend_stride_neighbors(
            vf,
            prop_cols=cleared_cols if cleared_cols else None,
            prop_states=prop_states,
            force_propagate=bool(cleared_cols),
        )
        self.edited_video_frames.setdefault(vf, set()).add(f"state:{col}")
        self.adapter.recompute_derived(self.df, touched)

    def mark_absent(self, vf: int) -> None:
        sf = self.source_frame(vf)
        stride = max(1, self.media.frame_stride)
        lo = max(0, sf - stride)
        hi = min(len(self.df) - 1, sf + stride)
        self._push_undo(lo, hi)
        self.adapter.mark_frame_absent(self.df, sf)
        touched = self._blend_stride_neighbors(vf, force_propagate=True)
        self.edited_video_frames.setdefault(vf, set()).add("absent")
        self.adapter.recompute_derived(self.df, touched)

    def mark_feature_absent(self, vf: int, feature: FeatureSpec) -> None:
        sf = self.source_frame(vf)
        stride = max(1, self.media.frame_stride)
        lo = max(0, sf - stride)
        hi = min(len(self.df) - 1, sf + stride)
        self._push_undo(lo, hi)
        default_st = "blink" if isinstance(self.adapter, PupilAdapter) else "not_present"
        cleared_cols = self.adapter.clear_feature(self.df, sf, feature, state_val=default_st)
        prop_states = [feature.state_col] if feature.state_col else []
        if "tracking_state" in self.df.columns and "tracking_state" not in prop_states:
            prop_states.append("tracking_state")
        touched = self._blend_stride_neighbors(vf, prop_cols=cleared_cols, prop_states=prop_states, force_propagate=True)
        self.edited_video_frames.setdefault(vf, set()).add(f"{feature.key}:absent")
        self.adapter.recompute_derived(self.df, touched)

    def interpolate_span(self, vf_a: int, vf_b: int, feature_key: Optional[str] = None) -> int:
        """Interpolate coordinates smoothly between video frames ``vf_a`` and ``vf_b``."""
        va, vb = min(int(vf_a), int(vf_b)), max(int(vf_a), int(vf_b))
        if vb - va < 1:
            return 0
        s0, s1 = self.source_frame(va), self.source_frame(vb)
        self._push_undo(s0, s1)

        target_feats = [self.adapter.get_feature_by_key(feature_key)] if feature_key else list(self.adapter.features)
        target_feats = [f for f in target_feats if f is not None]
        num_cols = [c for f in target_feats for c in f.columns if f.kind != "vector" and c in self.df.columns]
        ang_cols = [f.columns[0] for f in target_feats if f.kind == "vector" and f.columns[0] in self.df.columns]

        self._interpolate_source_range(s0, s1, num_cols, ang_cols)
        for f in target_feats:
            if f.state_col and f.state_col in self.df.columns:
                self.df.loc[s0 : s1, f.state_col] = "visible"
        for vf_k in range(va + 1, vb):
            self.edited_video_frames.setdefault(vf_k, set()).add(feature_key or "interpolated")
        self.adapter.recompute_derived(self.df, set(range(s0, s1 + 1)))
        return vb - va

    def revert_frame(self, vf: int) -> bool:
        if vf not in self.edited_video_frames:
            return False
        sf = self.source_frame(vf)
        stride = max(1, self.media.frame_stride)
        lo = max(0, sf - stride // 2)
        hi = min(len(self.df) - 1, sf + stride // 2)
        self._push_undo(lo, hi)
        self.df.iloc[lo : hi + 1] = self.orig_df.iloc[lo : hi + 1]
        self.edited_video_frames.pop(vf, None)
        self.adapter.recompute_derived(self.df, set(range(lo, hi + 1)))
        return True


def find_native_tracker(csv_path: Path, raw_video: Optional[Path], adapter: BehaviorAdapter) -> Optional[Path]:
    """Locate a repository tracking script with ``--from-csv`` matching ``adapter``."""
    search_dirs: List[Path] = []
    for base in (
        csv_path.resolve().parent,
        csv_path.resolve().parent.parent,
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
    ):
        if base.is_dir() and len(base.parts) >= 3 and base not in search_dirs:
            search_dirs.append(base)
    if isinstance(adapter, PredationAdapter):
        preferred = [f"track_predation_{adapter.pred}.py"]
    elif isinstance(adapter, ZfishRheotaxisAdapter):
        preferred = ["track_zfish_rheotaxis.py"]
    elif isinstance(adapter, LoomingAdapter):
        preferred = ["track_looming.py"]
    elif isinstance(adapter, OpenFieldAdapter):
        preferred = ["track_openfield.py"]
    elif isinstance(adapter, PupilAdapter):
        preferred = ["track_pupil.py"]
    elif isinstance(adapter, PoleDescentAdapter):
        preferred = ["track_pole_descent.py"]
    else:
        preferred = []

    candidates: List[Path] = []
    for d in search_dirs:
        for name in preferred:
            for pat in (name, f"*/{name}", f"assays/*/{name}", f"assays/*/*/{name}"):
                for p_sub in sorted(d.glob(pat)):
                    if p_sub.is_file() and p_sub not in candidates:
                        candidates.append(p_sub)
    if not candidates:
        for d in search_dirs:
            for pat in ("track_*.py", "*/track_*.py", "assays/*/track_*.py", "assays/*/*/track_*.py"):
                for p in sorted(d.glob(pat)):
                    if p.is_file() and p not in candidates:
                        candidates.append(p)

    for cand in candidates:
        try:
            txt = cand.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "--from-csv" in txt:
            return cand.resolve()
    return None


def _draw_updated_overlays_on_frame(
    frame_bgr: np.ndarray,
    session: EditSession,
    vf: int,
    raw_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rebuild clean base imagery for edited frame ``vf`` and draw updated CSV overlays (fast_overlay)."""
    sf = session.source_frame(vf)
    ad = session.adapter
    tracked_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    clean_rgb = ad.build_clean_base_rgb(tracked_rgb, raw_rgb, session.df, session.orig_df, sf, vf)
    out = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)

    for feat in ad.features:
        ov = ad.get_feature_overlay(session.df, sf, vf, feat)
        col = feat.color_bgr
        pts = ov.get("pts", [])
        if feat.kind == "point" and len(pts) == 1:
            px = (int(round(pts[0][0])), int(round(pts[0][1])))
            cv2.circle(out, px, 7, (15, 15, 20), -1, cv2.LINE_AA)
            cv2.circle(out, px, 5, col, -1, cv2.LINE_AA)
        elif feat.kind == "vector" and len(pts) == 2:
            p0 = (int(round(pts[0][0])), int(round(pts[0][1])))
            p1 = (int(round(pts[1][0])), int(round(pts[1][1])))
            cv2.arrowedLine(out, p0, p1, col, 2, cv2.LINE_AA, tipLength=0.35)
        elif feat.kind == "polyline" and len(pts) >= 2:
            poly = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
            cv2.polylines(out, [poly], False, (40, 175, 255), 2, cv2.LINE_AA)
            for k_i, p in enumerate(poly):
                frac = k_i / float(max(1, len(poly) - 1))
                p_col = (int(round(20 + 210 * frac)), int(round(210 * (1.0 - 0.7 * frac))), 255) if isinstance(ad, ZfishRheotaxisAdapter) else col
                cv2.circle(out, tuple(p), 4 if k_i in (0, len(poly) - 1) else 3, p_col, -1, cv2.LINE_AA)
        elif feat.kind == "ellipse" and "axes" in ov:
            c = ov["center"]
            ax = ov["axes"]
            cv2.ellipse(
                out,
                (int(round(c[0])), int(round(c[1]))),
                (max(1, int(round(ax[0]))), max(1, int(round(ax[1])))),
                float(ov["angle_deg"]),
                0.0,
                360.0,
                col,
                2,
                cv2.LINE_AA,
            )

    w = out.shape[1]
    cv2.rectangle(out, (w - 134, 8), (w - 8, 32), (16, 85, 55), -1)
    cv2.putText(out, "MANUAL EDIT", (w - 124, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 255, 240), 1, cv2.LINE_AA)
    return out


def _render_via_native_tracker(
    session: EditSession,
    output_csv: Path,
    tracker_script: Path,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Re-render tracked MP4 using the assay's frozen ``--from-csv`` pipeline in an isolated temp dir."""
    raw_vid = session.media.raw_video
    if raw_vid is None or not raw_vid.is_file():
        raise FileNotFoundError("Native re-render requires the raw source video")

    with tempfile.TemporaryDirectory(prefix="s2t_rerender_") as tmp_s:
        tmp_dir = Path(tmp_s)
        tmp_csv = tmp_dir / f"{raw_vid.stem}_tracked.csv"
        shutil.copy2(output_csv, tmp_csv)

        cmd = [
            sys.executable,
            str(tracker_script),
            str(raw_vid),
            "--no-gui",
            "--from-csv",
            "--output-dir",
            str(tmp_dir),
        ]
        txt = tracker_script.read_text(encoding="utf-8", errors="ignore")
        if "--video-stride" in txt:
            cmd.extend(["--video-stride", str(session.media.frame_stride)])
        if "--video-fps" in txt:
            cmd.extend(["--video-fps", f"{session.media.video_fps:.2f}"])

        if progress_cb:
            progress_cb(f"Running native re-render: {tracker_script.name} --from-csv...")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        tail_logs: List[str] = []
        for line in proc.stdout:
            s = line.rstrip()
            tail_logs.append(s)
            if len(tail_logs) > 25:
                tail_logs.pop(0)
            if progress_cb and s:
                progress_cb(s)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Native tracker exited with code {rc}:\n" + "\n".join(tail_logs))

        tmp_mp4 = tmp_dir / f"{raw_vid.stem}_tracked.mp4"
        if not tmp_mp4.is_file():
            raise RuntimeError(f"Native tracker did not produce expected MP4: {tmp_mp4}")

        vcap = cv2.VideoCapture(str(tmp_mp4))
        ok = vcap.isOpened() and int(vcap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 0
        vcap.release()
        if not ok:
            raise RuntimeError(f"Generated MP4 failed validation: {tmp_mp4}")

        target_mp4 = session.media.tracked_video
        swap_mp4 = target_mp4.with_name(f".{target_mp4.stem}.tmp_swap.mp4")
        shutil.copy2(tmp_mp4, swap_mp4)
        os.replace(swap_mp4, target_mp4)
        return target_mp4


def _render_via_fast_overlay(
    session: EditSession,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Fast atomic overwrite of tracked MP4 painting updated overlays onto edited frames."""
    target_mp4 = session.media.tracked_video
    swap_mp4 = target_mp4.with_name(f".{target_mp4.stem}.tmp_swap.mp4")

    cap = cv2.VideoCapture(str(target_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open tracked video for update: {target_mp4}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or session.media.video_width)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or session.media.video_height)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or session.media.video_fps)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or session.media.video_frame_count)

    writer = cv2.VideoWriter(str(swap_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create temp VideoWriter: {swap_mp4}")

    edited_set = set(session.edited_video_frames.keys())
    raw_reader = VideoReader(session.media.raw_video) if (session.media.raw_video is not None and session.media.raw_video.is_file()) else None
    written = 0
    try:
        vf = 0
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if vf in edited_set:
                raw_rgb: Optional[np.ndarray] = None
                if raw_reader is not None:
                    try:
                        _, raw_rgb = raw_reader.get_frame_rgb(session.source_frame(vf))
                    except Exception:
                        raw_rgb = None
                fr = _draw_updated_overlays_on_frame(fr, session, vf, raw_rgb=raw_rgb)
            writer.write(fr)
            written += 1
            vf += 1
            if progress_cb and (vf % 500 == 0 or vf == total):
                progress_cb(f"Fast overlay update: {vf}/{max(total, vf)} frames...")
    finally:
        cap.release()
        writer.release()
        if raw_reader is not None:
            raw_reader.close()

    if written == 0:
        if swap_mp4.exists():
            swap_mp4.unlink()
        raise RuntimeError("Fast overlay update wrote 0 frames.")

    os.replace(swap_mp4, target_mp4)
    return target_mp4


def save_edited_outputs(
    session: EditSession,
    output_csv_path: Path,
    overwrite_video: bool = True,
    render_mode: str = "auto",
    allow_same_csv: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, Optional[Path], str]:
    """Finalize derived kinematics, write separate CSV, and optionally overwrite tracked MP4."""
    out_csv = Path(output_csv_path).expanduser().resolve()
    if (not allow_same_csv) and out_csv == session.media.csv_path.resolve():
        raise ValueError("Output CSV must be saved as a separate file from the original CSV.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    session.adapter.recompute_derived(session.df)
    session.df.to_csv(out_csv, index=False)
    if progress_cb:
        progress_cb(f"Saved edited CSV -> {out_csv.name}")

    if not overwrite_video:
        return out_csv, None, "csv_only"

    mode = render_mode.lower().strip()
    native_script = find_native_tracker(session.media.csv_path, session.media.raw_video, session.adapter)
    can_native = (native_script is not None) and (session.media.raw_video is not None) and session.media.raw_video.is_file()

    if mode == "auto":
        use_native = can_native and len(session.df) <= 30000
        chosen = "native" if use_native else "fast_overlay"
    elif mode == "native":
        if not can_native:
            raise RuntimeError("Native --from-csv re-render selected, but native tracker script or raw video was not found.")
        chosen = "native"
    elif mode == "fast_overlay":
        chosen = "fast_overlay"
    else:
        raise ValueError(f"Unknown render_mode: {render_mode}")

    if chosen == "native":
        assert native_script is not None
        out_mp4 = _render_via_native_tracker(session, out_csv, native_script, progress_cb=progress_cb)
    else:
        out_mp4 = _render_via_fast_overlay(session, progress_cb=progress_cb)

    return out_csv, out_mp4, chosen


class EditApp:
    """Cross-platform Tkinter GUI for manual CSV & tracked-video inspection and editing."""

    def __init__(self, root: tk.Tk, initial_video: Optional[Path] = None, initial_csv: Optional[Path] = None) -> None:
        self.root = root
        self.root.title("Spec2Track — Universal Tracked Video & CSV Editor")
        self.root.geometry("1440x910")
        self.root.minsize(1100, 720)
        self.root.configure(bg=DARK_BG)

        self.session: Optional[EditSession] = None
        self.reader: Optional[VideoReader] = None
        self.raw_reader: Optional[VideoReader] = None
        self.current_vf = 0
        self._current_rgb: Optional[np.ndarray] = None
        self._current_raw_rgb: Optional[np.ndarray] = None
        self._current_raw_sf: Optional[int] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._disp_geom: Tuple[float, float, float] = (0.0, 0.0, 1.0)  # ox, oy, scale
        self._last_dir = Path.cwd()
        self._pending_video_path: Optional[Path] = initial_video
        self._pending_csv_path: Optional[Path] = initial_csv

        self.playing = False
        self._play_after_id: Optional[str] = None
        self._saving = False
        self._save_queue: queue.Queue = queue.Queue()
        self._suppress_state_cb = False

        self.active_feature_var = tk.StringVar(value="none")
        self.trace_mode_var = tk.StringVar(value="Freehand Trace")
        self.speed_var = tk.StringVar(value="1x")
        self.jump_mode_var = tk.StringVar(value="Video")
        self.jump_entry_var = tk.StringVar()
        self.overwrite_video_var = tk.BooleanVar(value=True)
        self.render_mode_var = tk.StringVar(value="Auto (Native if available)")

        self.header_var = tk.StringVar(value="Select a tracked video and CSV to begin manual inspection and editing.")
        self.assay_var = tk.StringVar(value="Assay: —")
        self.pos_var = tk.StringVar(value="Vid: — | Src: — | t = —")
        self.hint_var = tk.StringVar(value="Select a feature on the right panel to edit it by clicking or tracing on the video.")
        self.interp_var = tk.StringVar(value="A: —   |   B: —")
        self.status_var = tk.StringVar(value="Ready.")

        self._draft_pts_vid: List[Tuple[float, float]] = []
        self._is_dragging = False
        self._interp_a: Optional[int] = None
        self._interp_b: Optional[int] = None
        self._cal_clicks: List[Tuple[float, float]] = []
        self._cal_active = False

        self._state_vars: Dict[str, tk.StringVar] = {}
        self._state_combos: Dict[str, ttk.Combobox] = {}

        self._configure_styles()
        self._build_ui()
        self._bind_events()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if initial_video is not None:
            self.load_pair(initial_video, initial_csv)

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
        style.configure("Badge.TLabel", background="#0c4a6e", foreground="#e0f2fe", font=("Helvetica", 10, "bold"), padding=(8, 3))
        style.configure("Hint.TLabel", background=FIELD_BG, foreground=CYAN_ACCENT, font=("Helvetica", 10), padding=(8, 5))

        style.configure("TButton", background=CTRL_BG, foreground=TEXT_FG, padding=(8, 4))
        style.map("TButton", background=[("active", "#3b4352")])
        style.configure("Accent.TButton", background="#0284c7", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 5))
        style.map("Accent.TButton", background=[("active", "#0369a1")])
        style.configure("Save.TButton", background=GREEN_SAVE, foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 6))
        style.map("Save.TButton", background=[("active", "#15803d")])
        style.configure("Warn.TButton", background="#b45309", foreground="#ffffff", font=("Helvetica", 10, "bold"), padding=(8, 4))
        style.map("Warn.TButton", background=[("active", "#d97706")])

        style.configure("TRadiobutton", background=PANEL_BG, foreground=TEXT_FG)
        style.configure("TCheckbutton", background=PANEL_BG, foreground=TEXT_FG)
        style.configure("TEntry", fieldbackground=FIELD_BG, foreground=TEXT_FG, insertcolor=TEXT_FG)
        style.configure("TCombobox", fieldbackground=FIELD_BG, background=CTRL_BG, foreground=TEXT_FG)
        style.configure("Treeview", background=FIELD_BG, fieldbackground=FIELD_BG, foreground=TEXT_FG, rowheight=23)
        style.configure("Treeview.Heading", background=CTRL_BG, foreground=TEXT_FG, font=("Helvetica", 10, "bold"))
        style.map("Treeview", background=[("selected", "#1d4ed8")], foreground=[("selected", "#ffffff")])

    def _build_ui(self) -> None:
        # Top toolbar
        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill=tk.X)

        ttk.Button(top, text="Open Tracked Video…", style="Accent.TButton", command=self._on_open_video).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top, text="Select CSV…", command=self._on_select_csv).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(top, textvariable=self.assay_var, style="Badge.TLabel").pack(side=tk.LEFT, padx=(0, 10))
        self.cal_btn = ttk.Button(top, text="Calibrate Area", command=self._start_generic_calibration, state=tk.DISABLED)
        self.cal_btn.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(top, textvariable=self.header_var, style="TopMuted.TLabel").pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Paned main area
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#0f1115", sashwidth=6, relief=tk.FLAT)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))

        left = ttk.Frame(paned, style="Panel.TFrame", padding=8)
        right = ttk.Frame(paned, style="Panel.TFrame", padding=8)
        paned.add(left, stretch="always", minsize=680)
        paned.add(right, stretch="never", minsize=380)

        # Video canvas
        self.video_canvas = tk.Canvas(left, bg="#0e1014", highlightthickness=1, highlightbackground="#303642", cursor="crosshair")
        self.video_canvas.pack(fill=tk.BOTH, expand=True)

        # Timeline scrub bar with green edited-frame ticks
        self.timeline_canvas = tk.Canvas(left, height=34, bg=FIELD_BG, highlightthickness=1, highlightbackground="#303642", cursor="hand2")
        self.timeline_canvas.pack(fill=tk.X, pady=(8, 6))

        # Transport row
        ctrl = ttk.Frame(left, style="Panel.TFrame")
        ctrl.pack(fill=tk.X, pady=(0, 6))
        for lbl, cmd in (("|<", lambda: self.goto_frame(0)), ("-10", lambda: self.step_frames(-10)), ("-1", lambda: self.step_frames(-1))):
            ttk.Button(ctrl, text=lbl, width=4, command=cmd).pack(side=tk.LEFT, padx=2)
        self.play_btn = ttk.Button(ctrl, text="Play", width=6, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=4)
        for lbl, cmd in (("+1", lambda: self.step_frames(1)), ("+10", lambda: self.step_frames(10)), (">|", self._goto_end)):
            ttk.Button(ctrl, text=lbl, width=4, command=cmd).pack(side=tk.LEFT, padx=2)

        ttk.Combobox(ctrl, textvariable=self.speed_var, values=("0.25x", "0.5x", "1x", "2x"), width=5, state="readonly").pack(side=tk.LEFT, padx=(6, 10))
        ttk.Label(ctrl, text="Go to:", style="Panel.TLabel").pack(side=tk.LEFT)
        self.jump_entry = ttk.Entry(ctrl, textvariable=self.jump_entry_var, width=8)
        self.jump_entry.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Combobox(ctrl, textvariable=self.jump_mode_var, values=("Video", "Source"), width=6, state="readonly").pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(ctrl, text="Go", width=3, command=self._on_jump).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(ctrl, textvariable=self.pos_var, style="Panel.TLabel", font=("Courier", 10)).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(ctrl, text="Next ]", width=6, command=lambda: self._jump_edit(1)).pack(side=tk.RIGHT, padx=(2, 0))
        ttk.Button(ctrl, text="Prev [", width=6, command=lambda: self._jump_edit(-1)).pack(side=tk.RIGHT, padx=(4, 2))

        ttk.Label(left, textvariable=self.hint_var, style="Hint.TLabel", anchor="w").pack(fill=tk.X)

        # Right Pane: 1) Dynamic What to Edit
        ttk.Label(right, text="What to Edit", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.features_frame = ttk.Frame(right, style="Panel.TFrame")
        self.features_frame.pack(fill=tk.X, pady=(4, 6))
        self._rebuild_feature_radios([])

        trace_row = ttk.Frame(right, style="Panel.TFrame")
        trace_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(trace_row, text="Multi-pt:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(trace_row, textvariable=self.trace_mode_var, values=("Freehand Trace", "Multi-Click (Enter/RightClick)"), width=24, state="readonly").pack(side=tk.LEFT)
        ttk.Button(trace_row, text="Cancel (Esc)", command=self._cancel_draft).pack(side=tk.RIGHT)

        # 2) Dynamic Frame States + Mark Not Present
        ttk.Label(right, text="Frame States & Absence", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.states_frame = ttk.Frame(right, style="Panel.TFrame")
        self.states_frame.pack(fill=tk.X, pady=(4, 4))
        abs_row = ttk.Frame(right, style="Panel.TFrame")
        abs_row.pack(fill=tk.X, pady=(2, 8))
        ttk.Button(abs_row, text="Mark Selected Absent", style="Warn.TButton", command=self._on_mark_selected_absent).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(abs_row, text="Mark Frame Absent", style="Warn.TButton", command=self._on_mark_absent).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))

        # 3) Temporal Interpolation
        ttk.Label(right, text="Temporal Interpolation", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        interp_row = ttk.Frame(right, style="Panel.TFrame")
        interp_row.pack(fill=tk.X, pady=(4, 2))
        ttk.Button(interp_row, text="Set A", width=6, command=self._set_interp_a).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(interp_row, text="Set B", width=6, command=self._set_interp_b).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(interp_row, text="Interpolate A -> B", command=self._on_interpolate).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(right, textvariable=self.interp_var, style="Muted.TLabel").pack(anchor="w", pady=(0, 8))

        # 4) Edited Frames Table
        ttk.Label(right, text="Edited Frames", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        tree_wrap = ttk.Frame(right, style="Panel.TFrame")
        tree_wrap.pack(fill=tk.BOTH, expand=True, pady=(4, 4))
        self.edits_tree = ttk.Treeview(tree_wrap, columns=("vid", "src", "feats"), show="headings", height=7)
        self.edits_tree.heading("vid", text="Vid #")
        self.edits_tree.heading("src", text="Src #")
        self.edits_tree.heading("feats", text="Edited Features")
        self.edits_tree.column("vid", width=60, anchor="e", stretch=False)
        self.edits_tree.column("src", width=64, anchor="e", stretch=False)
        self.edits_tree.column("feats", width=210, anchor="w", stretch=True)
        sc = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.edits_tree.yview)
        self.edits_tree.configure(yscrollcommand=sc.set)
        self.edits_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sc.pack(side=tk.RIGHT, fill=tk.Y)

        edit_btns = ttk.Frame(right, style="Panel.TFrame")
        edit_btns.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(edit_btns, text="Undo", command=self._on_undo).pack(side=tk.LEFT)
        ttk.Button(edit_btns, text="Redo", command=self._on_redo).pack(side=tk.LEFT, padx=4)
        ttk.Button(edit_btns, text="Revert Frame", command=self._on_revert_frame).pack(side=tk.RIGHT)

        # 5) Save Section
        ttk.Label(right, text="Save Outputs", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        save_opts = ttk.Frame(right, style="Panel.TFrame")
        save_opts.pack(fill=tk.X, pady=(4, 6))
        ttk.Checkbutton(save_opts, text="Overwrite tracked video", variable=self.overwrite_video_var).pack(side=tk.LEFT)
        ttk.Combobox(
            save_opts,
            textvariable=self.render_mode_var,
            values=("Auto (Native if available)", "Native (--from-csv)", "Fast Overlay Patch"),
            width=22,
            state="readonly",
        ).pack(side=tk.RIGHT)

        self.save_btn = ttk.Button(right, text="Save Edited CSV & Update Video", style="Save.TButton", command=self._on_save)
        self.save_btn.pack(fill=tk.X)

        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4), foreground=MUTED_FG).pack(fill=tk.X)

    def _bind_events(self) -> None:
        self.video_canvas.bind("<Configure>", lambda _e: self._redraw_canvas())
        self.timeline_canvas.bind("<Configure>", lambda _e: self._redraw_timeline())
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_drag)
        self.timeline_canvas.bind("<B1-Motion>", self._on_timeline_drag)

        self.video_canvas.bind("<Button-1>", self._on_canvas_press)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.video_canvas.bind("<Motion>", self._on_canvas_motion)
        self.video_canvas.bind("<Button-2>", lambda _e: self._commit_multiclick_draft())
        self.video_canvas.bind("<Button-3>", lambda _e: self._commit_multiclick_draft())

        for w in (self.video_canvas, self.timeline_canvas):
            w.bind("<MouseWheel>", self._on_mousewheel)
            w.bind("<Button-4>", lambda e: self._on_linux_wheel(e, 1))
            w.bind("<Button-5>", lambda e: self._on_linux_wheel(e, -1))

        self.edits_tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.jump_entry.bind("<Return>", lambda _e: (self._on_jump(), self.root.focus_set()))
        self.jump_entry.bind("<Escape>", lambda _e: self.root.focus_set())

        self.root.bind("<space>", self._guard_key(self.toggle_play))
        self.root.bind("<Left>", self._guard_key(lambda: self.step_frames(-1)))
        self.root.bind("<Right>", self._guard_key(lambda: self.step_frames(1)))
        self.root.bind("<Shift-Left>", self._guard_key(lambda: self.step_frames(-10)))
        self.root.bind("<Shift-Right>", self._guard_key(lambda: self.step_frames(10)))
        self.root.bind("<Up>", self._guard_key(lambda: self.step_frames(-10)))
        self.root.bind("<Down>", self._guard_key(lambda: self.step_frames(10)))
        self.root.bind("<bracketleft>", self._guard_key(lambda: self._jump_edit(-1)))
        self.root.bind("<bracketright>", self._guard_key(lambda: self._jump_edit(1)))
        self.root.bind("<Return>", self._guard_key(self._commit_multiclick_draft))
        self.root.bind("<Escape>", self._guard_key(self._cancel_draft))

        for seq in ("<Control-z>", "<Command-z>"):
            self.root.bind(seq, self._guard_key(self._on_undo))
        for seq in ("<Control-Shift-Z>", "<Command-Shift-Z>", "<Control-y>"):
            self.root.bind(seq, self._guard_key(self._on_redo))
        for seq in ("<Control-s>", "<Command-s>"):
            self.root.bind(seq, lambda _e: self._on_save())

    def _guard_key(self, fn):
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
        self.step_frames(delta * (10 if shift else 1))

    def _on_linux_wheel(self, event, direction: int) -> None:
        if self.reader is None:
            return
        shift = bool(getattr(event, "state", 0) & 0x1)
        self.step_frames(direction * (10 if shift else 1))

    def _on_open_video(self) -> None:
        p = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Select Tracked Video",
            filetypes=[("Tracked / Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if not p:
            return
        vpath = Path(p)
        self._last_dir = vpath.parent
        # Auto-discover CSV; if missing, prompt for CSV cleanly
        try:
            self.load_pair(vpath, None)
        except FileNotFoundError:
            c = filedialog.askopenfilename(
                parent=self.root,
                initialdir=str(vpath.parent),
                title="Select Companion CSV",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if c:
                self.load_pair(vpath, Path(c))

    def _on_select_csv(self) -> None:
        p = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Select Tracking CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not p:
            return
        cpath = Path(p)
        self._last_dir = cpath.parent
        if self.session is not None:
            self.load_pair(self.session.media.tracked_video, cpath)
        else:
            self._pending_csv_path = cpath
            self.status_var.set(f"CSV staged ({cpath.name}). Now open its tracked video.")

    def load_pair(self, video_path: Path, csv_path: Optional[Path] = None) -> None:
        """Load a tracked video + CSV pair, adapt UI dynamically, and jump to frame 0."""
        self.pause()
        try:
            media = discover_companion_for_edit(video_path, explicit_csv=csv_path)
            session = EditSession(media)
            new_reader = VideoReader(media.tracked_video)
        except FileNotFoundError:
            raise
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc), parent=self.root)
            return

        if self.reader is not None:
            self.reader.close()
        if self.raw_reader is not None:
            self.raw_reader.close()
            self.raw_reader = None
        if media.raw_video is not None and media.raw_video.is_file():
            try:
                self.raw_reader = VideoReader(media.raw_video)
            except Exception:
                self.raw_reader = None

        self.session = session
        self.reader = new_reader
        self._current_raw_rgb = None
        self._current_raw_sf = None
        self._last_dir = media.tracked_video.parent
        self._draft_pts_vid.clear()
        self._interp_a = None
        self._interp_b = None
        self.interp_var.set("A: —   |   B: —")

        ad = session.adapter
        self.assay_var.set(f"Assay: {ad.name}")
        self.header_var.set(
            f"{media.tracked_video.name} + {media.csv_path.name} ({media.video_frame_count}v / {media.csv_frame_count}c, stride={media.frame_stride})"
        )
        self.cal_btn.configure(state=(tk.NORMAL if ad.calibration_supported else tk.DISABLED))

        self._rebuild_feature_radios(ad.features)
        self._rebuild_state_widgets(ad)
        self._refresh_edits_tree()
        self.goto_frame(0)
        self.status_var.set(f"Loaded {media.tracked_video.name} ({ad.name})")

    def _rebuild_feature_radios(self, features: List[FeatureSpec]) -> None:
        for ch in self.features_frame.winfo_children():
            ch.destroy()
        self.active_feature_var.set("none")
        ttk.Radiobutton(
            self.features_frame,
            text="None (Browse / Scroll)",
            value="none",
            variable=self.active_feature_var,
            command=self._on_feature_changed,
        ).pack(anchor="w", pady=1)

        for feat in features:
            row = ttk.Frame(self.features_frame, style="Panel.TFrame")
            row.pack(fill=tk.X, pady=1)
            sw = tk.Canvas(row, width=12, height=12, bg=feat.color_hex, highlightthickness=1, highlightbackground="#ffffff")
            sw.pack(side=tk.LEFT, padx=(4, 6))
            ttk.Radiobutton(
                row,
                text=f"{feat.label} [{feat.kind}]",
                value=feat.key,
                variable=self.active_feature_var,
                command=self._on_feature_changed,
            ).pack(side=tk.LEFT)

    def _rebuild_state_widgets(self, adapter: BehaviorAdapter) -> None:
        for ch in self.states_frame.winfo_children():
            ch.destroy()
        self._state_vars.clear()
        self._state_combos.clear()
        for scol in adapter.state_columns:
            row = ttk.Frame(self.states_frame, style="Panel.TFrame")
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=scol, style="Panel.TLabel", width=20).pack(side=tk.LEFT)
            var = tk.StringVar()
            cb = ttk.Combobox(row, textvariable=var, values=adapter.state_choices(scol), state="readonly", width=16)
            cb.pack(side=tk.RIGHT, fill=tk.X, expand=True)
            cb.bind("<<ComboboxSelected>>", lambda _e, c=scol: self._on_state_selected(c))
            self._state_vars[scol] = var
            self._state_combos[scol] = cb

    def _on_feature_changed(self) -> None:
        self._draft_pts_vid.clear()
        self._cal_active = False
        feat = self._current_feature()
        if feat is None:
            self.hint_var.set("Browse mode. Select a feature on the right panel to mark or trace it.")
        else:
            self.hint_var.set(f"{feat.label}: {feat.hint}")
        self._redraw_canvas()

    def _current_feature(self) -> Optional[FeatureSpec]:
        if self.session is None:
            return None
        key = self.active_feature_var.get()
        return None if key == "none" else self.session.adapter.get_feature_by_key(key)

    def _on_state_selected(self, col: str) -> None:
        if self._suppress_state_cb or self.session is None:
            return
        val = self._state_vars[col].get()
        if not val:
            return
        self.session.set_state_value(self.current_vf, col, val)
        self._refresh_edits_tree()
        self._sync_state_readout()
        self._redraw_canvas()
        self._redraw_timeline()

    def _on_mark_selected_absent(self) -> None:
        if self.session is None:
            return
        self.pause()
        feat = self._current_feature()
        if feat is None:
            self._on_mark_absent()
            return
        self.session.mark_feature_absent(self.current_vf, feat)
        self._refresh_edits_tree()
        self._sync_state_readout()
        self._redraw_canvas()
        self._redraw_timeline()
        self.status_var.set(f"Marked {feat.label} absent on v={self.current_vf}.")

    def _on_mark_absent(self) -> None:
        if self.session is None:
            return
        self.pause()
        self.session.mark_absent(self.current_vf)
        self._refresh_edits_tree()
        self._sync_state_readout()
        self._redraw_canvas()
        self._redraw_timeline()
        self.status_var.set(f"Marked video frame {self.current_vf} absent (NaN).")

    def goto_frame(self, vf: int) -> None:
        if self.reader is None or self.session is None:
            return
        self._draft_pts_vid.clear()
        actual_vf, rgb = self.reader.get_frame_rgb(vf)
        self.current_vf = actual_vf
        self._current_rgb = rgb
        self._current_raw_rgb = None
        self._current_raw_sf = None

        sf = self.session.source_frame(actual_vf)
        t_val = self.session.df["time_s"].iat[sf] if "time_s" in self.session.df.columns else actual_vf / max(self.session.media.video_fps, 1e-6)
        t_str = f"{float(t_val):.2f} s" if pd.notna(t_val) else "N/A"
        self.pos_var.set(f"Vid: {actual_vf} / {max(0, self.session.media.video_frame_count - 1)} | Src: {sf} | t = {t_str}")

        self._sync_state_readout()
        self._redraw_canvas()
        self._redraw_timeline()

    def _sync_state_readout(self) -> None:
        if self.session is None:
            return
        sf = self.session.source_frame(self.current_vf)
        self._suppress_state_cb = True
        try:
            for scol, var in self._state_vars.items():
                if scol in self.session.df.columns:
                    val = self.session.df[scol].iat[sf]
                    var.set("" if pd.isna(val) else str(val))
        finally:
            self._suppress_state_cb = False

    def step_frames(self, delta: int) -> None:
        if self.reader is not None:
            self.goto_frame(self.current_vf + int(delta))

    def _goto_end(self) -> None:
        if self.session is not None:
            self.goto_frame(max(0, self.session.media.video_frame_count - 1))

    def _on_jump(self) -> None:
        if self.session is None:
            return
        raw = self.jump_entry_var.get().strip()
        if not raw:
            return
        mode = self.jump_mode_var.get()
        if raw[0] in ("v", "V"):
            mode, raw = "Video", raw[1:].strip()
        elif raw[0] in ("s", "S"):
            mode, raw = "Source", raw[1:].strip()
        try:
            idx = int(raw)
        except ValueError:
            return
        self.pause()
        vf = idx if mode == "Video" else self.session.video_frame_for_source(idx)
        self.goto_frame(vf)

    def toggle_play(self) -> None:
        if self.reader is None:
            return
        if self.playing:
            self.pause()
        else:
            if self.session is not None and self.current_vf >= self.session.media.video_frame_count - 1:
                self.goto_frame(0)
            self.playing = True
            self.play_btn.configure(text="Pause")
            self._schedule_play()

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

    def _schedule_play(self) -> None:
        if not self.playing or self.session is None:
            return
        mult = float(self.speed_var.get().rstrip("x") or 1.0)
        fps = min(60.0, max(5.0, self.session.media.video_fps))
        self._play_after_id = self.root.after(max(12, int(round(1000.0 / (fps * mult)))), self._play_tick)

    def _play_tick(self) -> None:
        self._play_after_id = None
        if not self.playing or self.session is None:
            return
        if self.current_vf >= self.session.media.video_frame_count - 1:
            self.pause()
            return
        self.goto_frame(self.current_vf + 1)
        self._schedule_play()

    def _on_timeline_drag(self, event) -> None:
        if self.session is None or self.session.media.video_frame_count <= 1:
            return
        w = max(40, self.timeline_canvas.winfo_width())
        pad = 10
        frac = min(1.0, max(0.0, (event.x - pad) / float(max(1, w - 2 * pad))))
        self.pause()
        self.goto_frame(int(round(frac * (self.session.media.video_frame_count - 1))))

    def _canvas_to_video_px(self, cx: float, cy: float) -> Optional[Tuple[float, float]]:
        if self._current_rgb is None:
            return None
        ox, oy, scale = self._disp_geom
        ih, iw = self._current_rgb.shape[:2]
        vx = (cx - ox) / max(scale, 1e-6)
        vy = (cy - oy) / max(scale, 1e-6)
        if 0.0 <= vx <= iw and 0.0 <= vy <= ih:
            return vx, vy
        return None

    def _video_to_canvas_px(self, vx: float, vy: float) -> Tuple[float, float]:
        ox, oy, scale = self._disp_geom
        return ox + vx * scale, oy + vy * scale

    def _start_generic_calibration(self) -> None:
        if self.session is None or not isinstance(self.session.adapter, GenericSchemaAdapter):
            return
        self._cal_active = True
        self._cal_clicks.clear()
        self.hint_var.set("Calibration Step 1/2: Click reference Point 1 on the video.")

    def _on_canvas_press(self, event) -> None:
        if self.session is None:
            return
        vxy = self._canvas_to_video_px(event.x, event.y)
        if vxy is None:
            return
        self.pause()

        if self._cal_active and isinstance(self.session.adapter, GenericSchemaAdapter):
            self._cal_clicks.append(vxy)
            if len(self._cal_clicks) == 1:
                self.hint_var.set("Calibration Step 2/2: Click diagonal opposite reference Point 2.")
                return
            (u0, v0), (u1, v1) = self._cal_clicks[:2]
            self._cal_active = False
            s_in = simpledialog.askstring(
                "Calibrate Area",
                "Enter world coordinates for P1 & P2 as 'x0,y0,x1,y1' (e.g. 0,0,50,50):",
                parent=self.root,
            )
            if s_in:
                try:
                    x0, y0, x1, y1 = [float(z.strip()) for z in s_in.split(",")]
                    self.session.adapter.set_two_point_calibration(u0, v0, x0, y0, u1, v1, x1, y1)
                    self._redraw_canvas()
                    self.status_var.set("Applied 2-point custom floor calibration.")
                except Exception as exc:
                    messagebox.showerror("Calibration Error", str(exc), parent=self.root)
            self._on_feature_changed()
            return

        feat = self._current_feature()
        if feat is None:
            return

        if feat.kind in ("point", "vector"):
            wxy = self.session.adapter.video_px_to_world(vxy[0], vxy[1], self.current_vf, feat)
            if wxy is None:
                self.status_var.set("Click inside the highlighted editable panel for this feature.")
                return
            self.session.apply_edit(self.current_vf, feat, np.array([[wxy[0], wxy[1]]], dtype=np.float64))
            self._after_edit_applied(feat)
            return

        # Polyline or ellipse
        wxy = self.session.adapter.video_px_to_world(vxy[0], vxy[1], self.current_vf, feat)
        if wxy is None:
            self.status_var.set("Start inside the highlighted editable panel for this feature.")
            return
        if self.trace_mode_var.get().startswith("Freehand"):
            self._draft_pts_vid = [vxy]
            self._is_dragging = True
        else:
            self._draft_pts_vid.append(vxy)
        self._redraw_canvas()

    def _on_canvas_drag(self, event) -> None:
        if not self._is_dragging or self.session is None:
            return
        vxy = self._canvas_to_video_px(event.x, event.y)
        if vxy is None:
            return
        if not self._draft_pts_vid or math.hypot(vxy[0] - self._draft_pts_vid[-1][0], vxy[1] - self._draft_pts_vid[-1][1]) >= 2.0:
            self._draft_pts_vid.append(vxy)
            self._redraw_canvas()

    def _on_canvas_motion(self, event) -> None:
        if self._is_dragging or not self._draft_pts_vid:
            return
        feat = self._current_feature()
        if feat is not None and feat.kind in ("polyline", "ellipse"):
            self._redraw_canvas(hover_px=(event.x, event.y))

    def _on_canvas_release(self, event) -> None:
        if not self._is_dragging:
            return
        self._is_dragging = False
        self._commit_draft()

    def _commit_multiclick_draft(self) -> None:
        if self._draft_pts_vid:
            self._commit_draft()

    def _cancel_draft(self) -> None:
        self._is_dragging = False
        self._draft_pts_vid.clear()
        self._cal_active = False
        self._redraw_canvas()

    def _commit_draft(self) -> None:
        if self.session is None or not self._draft_pts_vid:
            return
        feat = self._current_feature()
        if feat is None:
            self._draft_pts_vid.clear()
            return
        world_pts: List[Tuple[float, float]] = []
        for ux, uy in self._draft_pts_vid:
            wxy = self.session.adapter.video_px_to_world(ux, uy, self.current_vf, feat)
            if wxy is not None:
                world_pts.append(wxy)
        self._draft_pts_vid.clear()

        min_pts = 5 if feat.kind == "ellipse" else 2
        if len(world_pts) < min_pts:
            self.status_var.set(f"Need at least {min_pts} points for {feat.label}; try tracing a longer stroke.")
            self._redraw_canvas()
            return

        self.session.apply_edit(self.current_vf, feat, np.asarray(world_pts, dtype=np.float64))
        self._after_edit_applied(feat)

    def _after_edit_applied(self, feat: FeatureSpec) -> None:
        assert self.session is not None
        self._refresh_edits_tree()
        self._sync_state_readout()
        self._redraw_canvas()
        self._redraw_timeline()
        sf = self.session.source_frame(self.current_vf)
        self.status_var.set(f"Updated {feat.label} on v={self.current_vf} (s={sf}).")

    def _set_interp_a(self) -> None:
        if self.session is None:
            return
        self._interp_a = self.current_vf
        self._update_interp_label()

    def _set_interp_b(self) -> None:
        if self.session is None:
            return
        self._interp_b = self.current_vf
        self._update_interp_label()

    def _update_interp_label(self) -> None:
        a = str(self._interp_a) if self._interp_a is not None else "—"
        b = str(self._interp_b) if self._interp_b is not None else "—"
        self.interp_var.set(f"A: {a}   |   B: {b}")

    def _on_interpolate(self) -> None:
        if self.session is None or self._interp_a is None or self._interp_b is None:
            self.status_var.set("Set both A and B frames first.")
            return
        feat = self._current_feature()
        n_filled = self.session.interpolate_span(self._interp_a, self._interp_b, feat.key if feat else None)
        self._refresh_edits_tree()
        self._sync_state_readout()
        self._redraw_canvas()
        self._redraw_timeline()
        self.status_var.set(f"Interpolated {n_filled} video frames ({min(self._interp_a, self._interp_b)}..{max(self._interp_a, self._interp_b)}).")

    def _on_undo(self) -> None:
        if self.session is None:
            return
        res = self.session.undo()
        if res is not None:
            self._refresh_edits_tree()
            self._sync_state_readout()
            self._redraw_canvas()
            self._redraw_timeline()
            self.status_var.set("Undid last edit.")

    def _on_redo(self) -> None:
        if self.session is None:
            return
        res = self.session.redo()
        if res is not None:
            self._refresh_edits_tree()
            self._sync_state_readout()
            self._redraw_canvas()
            self._redraw_timeline()
            self.status_var.set("Redid edit.")

    def _on_revert_frame(self) -> None:
        if self.session is None:
            return
        if self.session.revert_frame(self.current_vf):
            self._refresh_edits_tree()
            self._sync_state_readout()
            self._redraw_canvas()
            self._redraw_timeline()
            self.status_var.set(f"Reverted frame {self.current_vf} to original CSV values.")

    def _jump_edit(self, direction: int) -> None:
        if self.session is None or not self.session.edited_video_frames:
            return
        keys = sorted(self.session.edited_video_frames.keys())
        if direction > 0:
            nxt = [k for k in keys if k > self.current_vf]
            self.goto_frame(nxt[0] if nxt else keys[0])
        else:
            prv = [k for k in keys if k < self.current_vf]
            self.goto_frame(prv[-1] if prv else keys[-1])

    def _refresh_edits_tree(self) -> None:
        for iid in self.edits_tree.get_children():
            self.edits_tree.delete(iid)
        if self.session is None:
            return
        for vf in sorted(self.session.edited_video_frames.keys()):
            sf = self.session.source_frame(vf)
            feats = ", ".join(sorted(self.session.edited_video_frames[vf]))
            self.edits_tree.insert("", tk.END, iid=str(vf), values=(vf, sf, feats))

    def _on_tree_select(self, _event) -> None:
        sel = self.edits_tree.selection()
        if not sel:
            return
        vf = int(sel[0])
        if vf != self.current_vf:
            self.pause()
            self.goto_frame(vf)

    def _get_current_raw_rgb(self, sf: int) -> Optional[np.ndarray]:
        if self.raw_reader is None:
            return None
        if self._current_raw_sf == sf and self._current_raw_rgb is not None:
            return self._current_raw_rgb
        try:
            _, raw_rgb = self.raw_reader.get_frame_rgb(sf)
            self._current_raw_rgb = raw_rgb
            self._current_raw_sf = sf
            return raw_rgb
        except Exception:
            return None

    def _redraw_canvas(self, hover_px: Optional[Tuple[float, float]] = None) -> None:
        c = self.video_canvas
        c.delete("all")
        cw = max(1, c.winfo_width())
        ch = max(1, c.winfo_height())

        if self._current_rgb is None or self.session is None:
            c.create_text(cw // 2, ch // 2, text="Open a tracked video and CSV to inspect and edit tracks.", fill=MUTED_FG, font=("Helvetica", 13))
            return

        sf = self.session.source_frame(self.current_vf)
        is_edited = self.current_vf in self.session.edited_video_frames
        if is_edited:
            raw_rgb = self._get_current_raw_rgb(sf)
            disp_rgb = self.session.adapter.build_clean_base_rgb(
                self._current_rgb, raw_rgb, self.session.df, self.session.orig_df, sf, self.current_vf
            )
        else:
            disp_rgb = self._current_rgb

        ih, iw = disp_rgb.shape[:2]
        scale = max(0.05, min((cw - 8) / float(max(1, iw)), (ch - 8) / float(max(1, ih))))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        ox, oy = (cw - nw) / 2.0, (ch - nh) / 2.0
        self._disp_geom = (ox, oy, scale)

        pil_img = Image.fromarray(disp_rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        c.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor=tk.CENTER)

        # Highlight editable panel when a feature is selected
        feat_sel = self._current_feature()
        if feat_sel is not None:
            rx0, ry0, rx1, ry1 = self.session.adapter.editable_rect_px(self.current_vf, feat_sel)
            cx0, cy0 = self._video_to_canvas_px(rx0, ry0)
            cx1, cy1 = self._video_to_canvas_px(rx1, ry1)
            c.create_rectangle(cx0, cy0, cx1, cy1, outline=CYAN_ACCENT, width=2, dash=(6, 4))

        # Draw live overlays from working DataFrame (hidden automatically when absent/occluded)
        for feat in self.session.adapter.features:
            ov = self.session.adapter.get_feature_overlay(self.session.df, sf, self.current_vf, feat)
            pts = ov.get("pts", [])
            w_mult = 2 if (feat_sel and feat_sel.key == feat.key) else 1
            if feat.kind == "point" and len(pts) == 1:
                px, py = self._video_to_canvas_px(*pts[0])
                r = 5 if w_mult == 2 else 4
                c.create_oval(px - r, py - r, px + r, py + r, fill=feat.color_hex, outline="#0b0d12", width=2)
            elif feat.kind == "vector" and len(pts) == 2:
                x0, y0 = self._video_to_canvas_px(*pts[0])
                x1, y1 = self._video_to_canvas_px(*pts[1])
                c.create_line(x0, y0, x1, y1, fill=feat.color_hex, width=2 * w_mult, arrow=tk.LAST)
            elif feat.kind == "polyline" and len(pts) >= 2:
                flat: List[float] = []
                for p in pts:
                    gx, gy = self._video_to_canvas_px(*p)
                    flat.extend([gx, gy])
                c.create_line(*flat, fill=feat.color_hex, width=2 + w_mult, smooth=False)
                for idx_p, p in enumerate(pts):
                    gx, gy = self._video_to_canvas_px(*p)
                    pr = 4 if idx_p == 0 or idx_p == len(pts) - 1 else 3
                    c.create_oval(gx - pr, gy - pr, gx + pr, gy + pr, fill=feat.color_hex, outline="#0b0d12")
            elif feat.kind == "ellipse" and "axes" in ov:
                gx, gy = self._video_to_canvas_px(*ov["center"])
                ax0, ax1 = ov["axes"][0] * scale, ov["axes"][1] * scale
                ang_r = math.radians(ov["angle_deg"])
                th = np.linspace(0.0, 2.0 * math.pi, 36)
                ex = gx + ax0 * np.cos(th) * math.cos(ang_r) - ax1 * np.sin(th) * math.sin(ang_r)
                ey = gy + ax0 * np.cos(th) * math.sin(ang_r) + ax1 * np.sin(th) * math.cos(ang_r)
                eflat = [float(val) for pair in zip(ex, ey) for val in pair]
                c.create_polygon(*eflat, outline=feat.color_hex, fill="", width=2)

        # Draft stroke preview
        if self._draft_pts_vid:
            dflat: List[float] = []
            for vx, vy in self._draft_pts_vid:
                gx, gy = self._video_to_canvas_px(vx, vy)
                dflat.extend([gx, gy])
                c.create_oval(gx - 3, gy - 3, gx + 3, gy + 3, fill="#ffffff", outline=CYAN_ACCENT)
            if hover_px is not None:
                dflat.extend([hover_px[0], hover_px[1]])
            if len(dflat) >= 4:
                c.create_line(*dflat, fill="#ffffff", width=2, dash=(4, 3))

        if is_edited:
            c.create_rectangle(ox + 10, oy + 10, ox + 135, oy + 36, fill="#065f46", outline=EMERALD_EDIT, width=2)
            c.create_text(ox + 72, oy + 23, text="EDITED FRAME", fill="#ecfdf5", font=("Helvetica", 10, "bold"))

    def _redraw_timeline(self) -> None:
        tc = self.timeline_canvas
        tc.delete("all")
        w = max(40, tc.winfo_width())
        h = max(20, tc.winfo_height())
        pad = 10
        usable = max(1, w - 2 * pad)
        cy = h // 2
        tc.create_rectangle(pad, cy - 3, w - pad, cy + 3, fill="#2f3644", outline="")
        if self.session is None or self.session.media.video_frame_count <= 1:
            return
        denom = float(self.session.media.video_frame_count - 1)
        cur_x = pad + usable * (self.current_vf / denom)
        tc.create_rectangle(pad, cy - 3, cur_x, cy + 3, fill=CYAN_ACCENT, outline="")
        for vf in self.session.edited_video_frames:
            ex = pad + usable * (vf / denom)
            tc.create_line(ex, 4, ex, h - 4, fill=EMERALD_EDIT, width=2)
        tc.create_oval(cur_x - 6, cy - 6, cur_x + 6, cy + 6, fill="#ffffff", outline=CYAN_ACCENT, width=2)

    def _on_save(self) -> None:
        if self.session is None or self._saving:
            return
        self.pause()
        orig_csv = self.session.media.csv_path
        default_name = f"{orig_csv.stem}_edited.csv"
        out_str = filedialog.asksaveasfilename(
            parent=self.root,
            initialdir=str(orig_csv.parent),
            initialfile=default_name,
            defaultextension=".csv",
            title="Save Edited CSV As Separate File",
            filetypes=[("CSV files", "*.csv")],
        )
        if not out_str:
            return
        out_csv = Path(out_str).expanduser().resolve()
        if out_csv == orig_csv.resolve():
            messagebox.showerror("Save Error", "Please choose a separate filename so the original CSV is preserved.", parent=self.root)
            return

        rmap = {
            "Auto (Native if available)": "auto",
            "Native (--from-csv)": "native",
            "Fast Overlay Patch": "fast_overlay",
        }
        rmode = rmap.get(self.render_mode_var.get(), "auto")
        over_v = bool(self.overwrite_video_var.get())

        self._saving = True
        self.save_btn.configure(state=tk.DISABLED)
        self.status_var.set("Saving edited CSV and updating tracked video...")

        def _worker() -> None:
            try:
                res = save_edited_outputs(
                    session=self.session,  # type: ignore[arg-type]
                    output_csv_path=out_csv,
                    overwrite_video=over_v,
                    render_mode=rmode,
                    progress_cb=lambda msg: self._save_queue.put(("msg", msg)),
                )
                self._save_queue.put(("done", res))
            except Exception as exc:
                self._save_queue.put(("err", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()
        self.root.after(100, self._poll_save_queue)

    def _poll_save_queue(self) -> None:
        while True:
            try:
                kind, payload = self._save_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "msg":
                self.status_var.set(str(payload))
            elif kind == "err":
                self._saving = False
                self.save_btn.configure(state=tk.NORMAL)
                self.status_var.set("Save failed.")
                messagebox.showerror("Save Error", str(payload), parent=self.root)
                return
            elif kind == "done":
                out_csv, out_mp4, used_mode = payload
                self._saving = False
                self.save_btn.configure(state=tk.NORMAL)
                # Reopen VideoReader if MP4 was overwritten so newly saved pixels show immediately
                if out_mp4 is not None and self.session is not None:
                    if self.reader is not None:
                        self.reader.close()
                    self.reader = VideoReader(self.session.media.tracked_video)
                    self.session.orig_df = self.session.df.copy()
                    self.session.edited_video_frames.clear()
                    self._refresh_edits_tree()
                    self._redraw_timeline()
                    self.goto_frame(self.current_vf)
                self.status_var.set(f"Saved CSV ({out_csv.name}) | Video mode: {used_mode}")
                messagebox.showinfo(
                    "Save Complete",
                    f"Saved updated CSV:\n{out_csv}\n\n"
                    + (f"Updated tracked video ({used_mode}):\n{out_mp4}" if out_mp4 else "Tracked video overwrite disabled."),
                    parent=self.root,
                )
                return
        if self._saving:
            self.root.after(100, self._poll_save_queue)

    def close(self) -> None:
        self.pause()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if self.raw_reader is not None:
            self.raw_reader.close()
            self.raw_reader = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Universal behavior-adaptive tracked video & CSV editor GUI.")
    parser.add_argument("video", nargs="?", type=Path, help="Optional path to tracked video (*_tracked.mp4)")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to companion tracking CSV")
    args = parser.parse_args()

    root = tk.Tk()
    app = EditApp(root, initial_video=args.video, initial_csv=args.csv)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
