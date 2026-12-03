#!/usr/bin/env python3
"""Automated larval zebrafish rheotaxis tracker (eyes, head & 9-point tail kinematics).

Designed for 500 fps overhead monochrome recordings (~3-4 mm larvae at 0.0313253 mm/px)
in a rectangular flow chamber (static baseline 0-10 s, top-to-bottom laminar flow 10-20 s).
Outputs full-rate 500 Hz CSV kinematics, side-by-side zoomed verification MP4, QC plots,
and embeds a cross-platform Tkinter/ttk GUI when invoked without input arguments or with --gui.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ---------------------------------------------------------------------------
# Physical & Assay Constants
# ---------------------------------------------------------------------------
MM_PER_PX = 0.0313253
PX_PER_MM = 1.0 / MM_PER_PX  # ~31.9231 px/mm
FLOW_ONSET_S = 10.0
N_TAIL_PTS = 9  # tail_0 (tail base / swim bladder) .. tail_8 (distal tip)

PASS1_STRIDE = 20
TOP_K_HEAD = 8
ROI_HALF_PX = 150  # 300x300 local patch for Pass 2
SEARCH_RAD_PX = 22
SOFT_WALL_MARGIN_PX = 24  # Soft margin beyond nominal inner walls for locked wall-hugging fish

VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")


def _ell_kernel(k: int) -> np.ndarray:
    k_odd = max(3, int(k) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_odd, k_odd))


K_BLACKHAT = _ell_kernel(19)
K_VERT_MEN = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 85))
K_VERT_DIL = np.ones((3, 1), dtype=np.uint8)
K_3_ELL = _ell_kernel(3)


def wrap_deg_pm180(deg: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def wrap_rad_pm_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def img_to_world_mm(x_px: np.ndarray | float, y_px: np.ndarray | float, height: int) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Convert image coordinates (+X right, +Y down) to world mm (+X right, +Y up from bottom-left)."""
    return x_px * MM_PER_PX, (float(height - 1) - y_px) * MM_PER_PX


def frame_to_gray(frame: np.ndarray, is_mono: bool) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if is_mono:
        return frame[:, :, 1]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def crop_to_gray(frame: np.ndarray, y0: int, y1: int, x0: int, x1: int, is_mono: bool) -> np.ndarray:
    if frame.ndim == 2:
        return frame[y0:y1, x0:x1]
    if is_mono:
        return frame[y0:y1, x0:x1, 1]
    return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)


class ChamberCalibration:
    """Per-video chamber wall, woven mesh, and dual static/flow background calibration."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        n_frames: int,
        is_mono: bool,
        bg_static: np.ndarray,
        bg_flow: np.ndarray,
        bg_min: np.ndarray,
        chamber_x_left: int,
        chamber_x_right: int,
        men_x_left: int,
        men_x_right: int,
        mesh_y_top: int,
        mesh_y_bot: int,
        flow_onset_frame: int,
        meniscus_end_frame: int,
        flow_mesh_jitter: Optional[np.ndarray] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.n_frames = n_frames
        self.is_mono = is_mono
        self.bg_static = bg_static
        self.bg_flow = bg_flow
        self.bg_min = bg_min
        self.chamber_x_left = chamber_x_left
        self.chamber_x_right = chamber_x_right
        self.men_x_left = men_x_left
        self.men_x_right = men_x_right
        self.mesh_y_top = mesh_y_top
        self.mesh_y_bot = mesh_y_bot
        self.flow_onset_frame = flow_onset_frame
        self.meniscus_end_frame = meniscus_end_frame
        self.flow_mesh_jitter = (
            flow_mesh_jitter if flow_mesh_jitter is not None else np.zeros((height, width), dtype=np.float32)
        )

    @property
    def valid_y_top(self) -> int:
        return 4

    @property
    def valid_y_bot(self) -> int:
        return self.height - 5

    def select_bg_patch(self, frame_idx: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Select clean background patch with smooth static->flow blend across meniscus onset."""
        if frame_idx < self.flow_onset_frame:
            return self.bg_static[y0:y1, x0:x1]
        if frame_idx <= self.meniscus_end_frame:
            span = max(1, self.meniscus_end_frame - self.flow_onset_frame)
            alpha = float(np.clip((frame_idx - self.flow_onset_frame) / float(span), 0.0, 1.0))
            return cv2.addWeighted(self.bg_static[y0:y1, x0:x1], 1.0 - alpha, self.bg_flow[y0:y1, x0:x1], alpha, 0.0)
        return self.bg_flow[y0:y1, x0:x1]


def _detect_chamber_bounds(
    bg_static: np.ndarray, bg_flow: Optional[np.ndarray] = None
) -> Tuple[int, int, int, int, int, int]:
    """Locate inner acrylic wall meniscus lines, outer wall swim limits, and top/bottom mesh edges."""
    h, w = bg_static.shape
    prof_x = np.median(bg_static[int(0.22 * h) : int(0.78 * h), :], axis=0).astype(np.float64)

    # Inner dark meniscus refraction lines just inside the clear chamber
    men_l_search = (int(0.09 * w), int(0.23 * w))
    men_r_search = (int(0.70 * w), int(0.84 * w))
    men_x_left = men_l_search[0] + int(np.argmin(prof_x[men_l_search[0] : men_l_search[1]]))
    men_x_right = men_r_search[0] + int(np.argmin(prof_x[men_r_search[0] : men_r_search[1]]))

    sm_x = cv2.GaussianBlur(prof_x.reshape(1, -1).astype(np.float32), (1, 5), 0).ravel().astype(np.float64)
    gx = np.gradient(sm_x)

    # Left wall: search outward of the meniscus for the sharpest dark-to-bright outer acrylic wall transition
    ls0 = max(20, men_x_left - 125)
    ls1 = max(ls0 + 15, men_x_left - 65)
    l_rise = ls0 + int(np.argmax(gx[ls0:ls1]))
    if gx[l_rise] > 2.5 and float(np.max(sm_x[l_rise : min(men_x_left - 30, l_rise + 40)])) >= 105.0:
        chamber_x_left = int(np.clip(l_rise + 14, max(30, men_x_left - 105), men_x_left - 65))
    else:
        chamber_x_left = max(30, men_x_left - 85)

    # Right wall: use flow/static refraction drop-off where solid dry acrylic outside water is invariant
    chamber_x_right: Optional[int] = None
    if bg_flow is not None:
        diff_sf = np.mean(
            np.abs(
                bg_static[int(0.15 * h) : int(0.85 * h), :].astype(np.float32)
                - bg_flow[int(0.15 * h) : int(0.85 * h), :].astype(np.float32)
            ),
            axis=0,
        )
        if float(np.max(diff_sf[max(0, men_x_right - 10) : min(w, men_x_right + 25)])) > 3.0:
            for x in range(min(w - 40, men_x_right + 15), min(w - 26, men_x_right + 95)):
                if float(np.max(diff_sf[x : x + 6])) < 1.6:
                    chamber_x_right = x
                    break
    if chamber_x_right is None:
        rt0 = min(w - 40, men_x_right + 25)
        rt1 = min(w - 20, men_x_right + 75)
        chamber_x_right = rt0 + int(np.argmin(sm_x[rt0:rt1]))
    chamber_x_right = int(np.clip(chamber_x_right, men_x_right + 42, min(w - 24, men_x_right + 75)))

    # Ensure sensible minimum width (~22 mm)
    if chamber_x_right - chamber_x_left < int(22.0 * PX_PER_MM):
        chamber_x_left = max(40, int(0.072 * w))
        chamber_x_right = min(w - 40, int(0.805 * w))

    # Detect top and bottom woven mesh inner borders via high-pass horizontal texture energy
    ix0 = men_x_left + 30
    ix1 = max(ix0 + 50, men_x_right - 30)
    interior = bg_static[:, ix0:ix1].astype(np.float32)
    gx_abs = np.abs(np.diff(interior, axis=1)).mean(axis=1)
    y_prof = np.median(interior, axis=1)

    # Woven mesh has higher high-frequency vertical/horizontal contrast and lower mean brightness
    top_candidates = np.where((y_prof[: int(0.15 * h)] > 100.0) & (gx_abs[: int(0.15 * h)] < 2.8))[0]
    mesh_y_top = int(top_candidates[0]) if len(top_candidates) > 0 else int(0.045 * h)
    bot_slice = np.where((y_prof[int(0.75 * h) :] > 98.0) & (gx_abs[int(0.75 * h) :] < 3.0))[0]
    mesh_y_bot = int(0.75 * h) + int(bot_slice[-1]) if len(bot_slice) > 0 else int(0.905 * h)

    return chamber_x_left, chamber_x_right, men_x_left, men_x_right, mesh_y_top, mesh_y_bot


def _repair_stationary_fish_in_bg(bg_cur: np.ndarray, bg_other: np.ndarray) -> np.ndarray:
    """Repair compact fish-sized dark depressions absorbed into bg_cur when parked for >50% of an epoch."""
    diff = cv2.subtract(bg_other, bg_cur)
    mask = (diff >= 12).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = bg_cur.copy()
    k_dil = np.ones((9, 9), dtype=np.uint8)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if 15 <= area <= 3500 and bw <= 160 and bh <= 160:
            comp = lbl == i
            if int(bg_cur[comp].min()) <= 36 and int(diff[comp].max()) >= 16:
                comp_u8 = cv2.dilate(comp.astype(np.uint8), k_dil)
                out = np.where(comp_u8 > 0, np.maximum(out, bg_other), out)
    return out


def calibrate_chamber_and_backgrounds(video_path: Path, cache_dir: Path, save_overlay: bool = True) -> ChamberCalibration:
    """Extract static/flow backgrounds, auto-detect chamber walls/mesh, and save _cal_overlay.png."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 500.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames <= 0:
        cap.release()
        raise RuntimeError(f"Empty video: {video_path}")

    ok0, fr0 = cap.read()
    if not ok0 or fr0 is None:
        cap.release()
        raise RuntimeError(f"Failed to read frame 0 of {video_path}")
    is_mono = bool(fr0.ndim == 2 or np.array_equal(fr0[:, :, 0], fr0[:, :, 2]))

    flow_onset = min(n_frames - 1, int(round(FLOW_ONSET_S * fps)))
    men_end = min(n_frames - 1, int(round((FLOW_ONSET_S + 0.55) * fps)))

    stat_end = max(10, min(flow_onset - int(0.15 * fps), n_frames - 1))
    # Start flow sampling after post-onset net recoil pulse (~1.4 s) for steady-state background & jitter map
    flow_start = min(n_frames - 2, max(men_end, int(round((FLOW_ONSET_S + 1.40) * fps))))

    stat_idx = np.linspace(0, stat_end, 32, dtype=int)
    flow_idx = np.linspace(flow_start, n_frames - 1, 36, dtype=int)

    stat_frames: List[np.ndarray] = []
    for fi in stat_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok and fr is not None:
            stat_frames.append(frame_to_gray(fr, is_mono))

    flow_frames: List[np.ndarray] = []
    for fi in flow_idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok and fr is not None:
            flow_frames.append(frame_to_gray(fr, is_mono))
    cap.release()

    if not stat_frames:
        raise RuntimeError(f"Could not decode static background frames from {video_path}")
    if not flow_frames:
        flow_frames = stat_frames

    stat_stack = np.stack(stat_frames, axis=0)
    flow_stack = np.stack(flow_frames, axis=0)
    bg_static_raw = np.percentile(stat_stack, 85, axis=0).astype(np.uint8)
    bg_flow_p85 = np.percentile(flow_stack, 85, axis=0).astype(np.uint8)
    bg_flow_p50 = np.percentile(flow_stack, 50, axis=0).astype(np.uint8)
    flow_p90 = np.percentile(flow_stack, 90, axis=0).astype(np.float32)
    flow_p10 = np.percentile(flow_stack, 10, axis=0).astype(np.float32)

    xl, xr, ml, mr, yt, yb = _detect_chamber_bounds(bg_static_raw, bg_flow_p85)

    # Use median (p50) flow background on top/bottom fluttering woven-mesh strips so bright mesh envelope
    # does not create false dark residuals, and p85 inside the clean open chamber interior.
    ys_col = np.arange(height, dtype=np.int32)[:, None]
    mesh_band = (ys_col < (yt + 15)) | (ys_col > (yb - 15))
    bg_flow_base = np.where(mesh_band, bg_flow_p50, bg_flow_p85)

    bg_flow = _repair_stationary_fish_in_bg(bg_flow_base, bg_static_raw)
    bg_static = _repair_stationary_fish_in_bg(bg_static_raw, bg_flow)
    bg_min = np.minimum(bg_static, bg_flow)

    flow_mesh_jitter = np.where(mesh_band, np.maximum(0.0, flow_p90 - flow_p10), 0.0).astype(np.float32)

    calib = ChamberCalibration(
        width=width,
        height=height,
        fps=fps,
        n_frames=n_frames,
        is_mono=is_mono,
        bg_static=bg_static,
        bg_flow=bg_flow,
        bg_min=bg_min,
        chamber_x_left=xl,
        chamber_x_right=xr,
        men_x_left=ml,
        men_x_right=mr,
        mesh_y_top=yt,
        mesh_y_bot=yb,
        flow_onset_frame=flow_onset,
        meniscus_end_frame=men_end,
        flow_mesh_jitter=flow_mesh_jitter,
    )

    if save_overlay:
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_img = cache_dir / f"{video_path.stem}_cal_overlay.png"
        vis_top = cv2.cvtColor(bg_static, cv2.COLOR_GRAY2BGR)
        cv2.line(vis_top, (xl, 0), (xl, height - 1), (40, 235, 90), 2)
        cv2.line(vis_top, (xr, 0), (xr, height - 1), (40, 235, 90), 2)
        cv2.line(vis_top, (ml, 0), (ml, height - 1), (0, 200, 255), 1, cv2.LINE_AA)
        cv2.line(vis_top, (mr, 0), (mr, height - 1), (0, 200, 255), 1, cv2.LINE_AA)
        cv2.line(vis_top, (xl, yt), (xr, yt), (255, 210, 40), 2)
        cv2.line(vis_top, (xl, yb), (xr, yb), (255, 210, 40), 2)

        w_mm = (xr - xl) * MM_PER_PX
        h_mm = (yb - yt) * MM_PER_PX
        cv2.putText(
            vis_top,
            f"Chamber x=[{xl},{xr}] ({w_mm:.2f}mm) | Meniscus=[{ml},{mr}] | Mesh y=[{yt},{yb}] ({h_mm:.2f}mm) | Scale={PX_PER_MM:.2f}px/mm",
            (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 160),
            2,
            cv2.LINE_AA,
        )

        shift = cv2.absdiff(bg_static, bg_flow)
        shift_cm = cv2.applyColorMap(np.clip(shift.astype(np.float32) * 4.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.putText(shift_cm, "Static vs Flow |bg_static - bg_flow| x4", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        canvas = np.vstack([cv2.resize(vis_top, (768, 614)), cv2.resize(shift_cm, (768, 614))])
        cv2.imwrite(str(out_img), canvas)
        print(f"[Calib] {video_path.name}: x=[{xl},{xr}] ({w_mm:.2f}mm), mesh_y=[{yt},{yb}] ({h_mm:.2f}mm) -> {out_img}")

    return calib


def _suppress_vertical_meniscus(diff_patch: np.ndarray, abs_x0: int, men_xl: int, men_xr: int) -> np.ndarray:
    """Remove continuous long (>=85 px) vertical optical meniscus stripes within ~60 px of the acrylic walls."""
    h, w = diff_patch.shape
    xs = abs_x0 + np.arange(w)
    wall_zone = (np.abs(xs - men_xl) <= 60) | (np.abs(xs - men_xr) <= 60)
    if not np.any(wall_zone):
        return diff_patch
    v_open = cv2.dilate(cv2.morphologyEx(diff_patch, cv2.MORPH_OPEN, K_VERT_MEN), K_VERT_DIL)
    clean_cols = cv2.subtract(diff_patch, v_open)
    return np.where(wall_zone[None, :], clean_cols, diff_patch)


def _net_aligned_diff(
    bg_roi: np.ndarray,
    g_roi: np.ndarray,
    abs_y0: int,
    calib: ChamberCalibration,
    frame_idx: int,
    pred_roi_xy: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract background while compensating subpixel flow-induced flex on top/bottom woven net strips."""
    rh, rw = g_roi.shape
    bg_aligned = bg_roi.copy()
    if frame_idx < calib.flow_onset_frame or rh < 32 or rw < 64:
        return cv2.subtract(bg_aligned, g_roi), bg_aligned

    top_end_r = (calib.mesh_y_top + 25) - abs_y0
    bot_start_r = (calib.mesh_y_bot - 25) - abs_y0
    px_r, py_r = pred_roi_xy

    def _align_strip(r0: int, r1: int) -> None:
        if r1 - r0 < 24:
            return
        bg_s = bg_roi[r0:r1, :].astype(np.float32)
        g_s = g_roi[r0:r1, :].astype(np.float32).copy()
        mx0 = max(0, int(round(px_r)) - 18)
        mx1 = min(rw, int(round(px_r)) + 19)
        my0 = max(0, int(round(py_r)) - r0 - 18)
        my1 = min(r1 - r0, int(round(py_r)) - r0 + 19)
        if mx1 > mx0 and my1 > my0:
            g_s[my0:my1, mx0:mx1] = bg_s[my0:my1, mx0:mx1]
        (dx, dy), resp = cv2.phaseCorrelate(bg_s, g_s)
        if resp < 0.08 or abs(dx) > 4.0 or abs(dy) > 4.0 or math.hypot(dx, dy) < 0.25:
            return
        m_aff = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        warped_bg = cv2.warpAffine(bg_roi[r0:r1, :], m_aff, (rw, r1 - r0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bg_aligned[r0:r1, :] = warped_bg

    if top_end_r >= 24:
        _align_strip(0, min(rh, top_end_r))
    if bot_start_r <= rh - 24:
        _align_strip(max(0, bot_start_r), rh)
    return cv2.subtract(bg_aligned, g_roi), bg_aligned


def _build_wave_invariant_tail_map(
    g_roi: np.ndarray,
    bg_aligned: np.ndarray,
    diff_aligned: np.ndarray,
    abs_x0: int,
    abs_y0: int,
    calib: ChamberCalibration,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (diff_clean, tail_map) combining clean background subtraction & illumination-wave-invariant thin ridge."""
    diff_clean = _suppress_vertical_meniscus(diff_aligned, abs_x0, calib.men_x_left, calib.men_x_right)
    gf = g_roi.astype(np.float32)
    bf = bg_aligned.astype(np.float32)
    rg = cv2.GaussianBlur(gf, (0, 0), sigmaX=4.0) - gf
    rbg = cv2.GaussianBlur(bf, (0, 0), sigmaX=4.0) - bf
    delta_r = np.maximum(rg - rbg, 0.0)

    xs = abs_x0 + np.arange(g_roi.shape[1])
    wall_zone = (
        (np.abs(xs - calib.men_x_left) <= 60)
        | (np.abs(xs - calib.men_x_right) <= 60)
        | (np.abs(xs - calib.chamber_x_left) <= 35)
        | (np.abs(xs - calib.chamber_x_right) <= 35)
    )
    if np.any(wall_zone):
        if g_roi.shape[0] >= 220:
            men_dc = wall_zone & ((diff_clean > 2).mean(axis=0) >= 0.48)
            if np.any(men_dc):
                col_dc = np.where(men_dc, np.percentile(diff_clean, 70, axis=0).astype(np.float32), 0.0)
                diff_clean = np.clip(diff_clean.astype(np.float32) - col_dc[None, :], 0.0, 255.0).astype(np.uint8)
        dr_u8 = np.clip(delta_r, 0.0, 255.0).astype(np.uint8)
        v_dr = cv2.dilate(cv2.morphologyEx(dr_u8, cv2.MORPH_OPEN, K_VERT_MEN), K_VERT_DIL).astype(np.float32)
        delta_r = np.where(wall_zone[None, :], np.maximum(delta_r - v_dr, 0.0), delta_r)
        if g_roi.shape[0] >= 220:
            men_dr = wall_zone & ((delta_r > 1.5).mean(axis=0) >= 0.48)
            if np.any(men_dr):
                col_dr = np.where(men_dr, np.percentile(delta_r, 70, axis=0).astype(np.float32), 0.0)
                delta_r = np.maximum(delta_r - col_dr[None, :], 0.0)

    ys = abs_y0 + np.arange(g_roi.shape[0])
    net_zone = (ys <= calib.mesh_y_top + 22) | (ys >= calib.mesh_y_bot - 22)
    if np.any(net_zone):
        delta_r = np.where(net_zone[:, None], np.minimum(delta_r, 1.25 * diff_clean.astype(np.float32)), delta_r)

    comb = 0.55 * diff_clean.astype(np.float32) + 0.85 * delta_r
    tail_map = cv2.GaussianBlur(comb, (0, 0), sigmaX=0.65)
    return diff_clean, tail_map


def _score_head_patch(
    eye_map: np.ndarray,
    gray_patch: np.ndarray,
    cx: int,
    cy: int,
    search_r: int,
    valid_x_lo: int,
    valid_x_hi: int,
    prev_xy: Optional[Tuple[float, float]] = None,
    prev_hdg: Optional[float] = None,
    target_eye_sep: float = 12.2,
    anchor_xy: Optional[Tuple[float, float]] = None,
    strict_eye_sep: bool = False,
    fg_patch: Optional[np.ndarray] = None,
    soft_x_lo: Optional[float] = None,
    soft_x_hi: Optional[float] = None,
) -> Tuple[float, Tuple[float, float], Tuple[float, float], Tuple[float, float], float, bool]:
    """Locate bilaterally symmetric eyes, head midpoint, and heading angle inside a local patch.

    Returns (score, head_xy_patch, eye_a_xy, eye_b_xy, heading_img_rad, used_pair_bool).
    Note: heading_img_rad is in image coordinates (+X right, +Y down).
    """
    ph, pw = eye_map.shape
    x0 = max(valid_x_lo, cx - search_r)
    x1 = min(valid_x_hi, cx + search_r + 1)
    y0 = max(3, cy - search_r)
    y1 = min(ph - 3, cy + search_r + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return -1e9, (float(cx), float(cy)), (float(cx), float(cy)), (float(cx), float(cy)), 0.0, False

    sub = eye_map[y0:y1, x0:x1]
    sub_g = gray_patch[y0:y1, x0:x1]

    # Fast 5x5 non-maximum suppression to find candidate eye peaks
    dil = cv2.dilate(sub, np.ones((5, 5), dtype=np.uint8))
    max_val = float(sub.max())
    if max_val < 12.0:
        return -1e9, (float(cx), float(cy)), (float(cx), float(cy)), (float(cx), float(cy)), 0.0, False

    peak_thresh = max(12.0, 0.28 * max_val)
    ys_p, xs_p = np.where((sub >= dil - 1e-4) & (sub >= peak_thresh))

    # Keep top 20 peaks by eye_map response, verifying real eye darkness above local floor
    local_bg_ref = float(np.percentile(sub_g, 75)) if sub_g.size else 120.0
    if len(ys_p) > 20:
        vals_p = sub[ys_p, xs_p]
        top_idx = np.argsort(vals_p)[-20:]
        ys_p = ys_p[top_idx]
        xs_p = xs_p[top_idx]

    # Subpixel refinement around each peak in 5x5 neighborhood
    peaks: List[Tuple[float, float, float, float, float]] = []
    for py, px in zip(ys_p, xs_p):
        gy0, gy1 = max(0, int(py) - 2), min(sub.shape[0], int(py) + 3)
        gx0, gx1 = max(0, int(px) - 2), min(sub.shape[1], int(px) + 3)
        w_mat = np.maximum(sub[gy0:gy1, gx0:gx1] - 0.35 * float(sub[py, px]), 0.0)
        ws = float(w_mat.sum())
        if ws > 1e-4:
            yy, xx = np.mgrid[gy0:gy1, gx0:gx1]
            rx = x0 + float((xx * w_mat).sum() / ws)
            ry = y0 + float((yy * w_mat).sum() / ws)
        else:
            rx, ry = float(x0 + px), float(y0 + py)
        if math.hypot(rx - cx, ry - cy) > search_r + 2:
            continue
        dark_g = float(np.min(sub_g[max(0, int(py) - 1) : min(sub_g.shape[0], int(py) + 2), max(0, int(px) - 1) : min(sub_g.shape[1], int(px) + 2)]))
        if (local_bg_ref - dark_g) < 12.0 and float(sub[py, px]) < 24.0:
            continue
        if fg_patch is not None:
            fg_val = float(np.max(fg_patch[y0 + gy0 : y0 + gy1, x0 + gx0 : x0 + gx1]))
            if fg_val < 20.0:
                continue
        else:
            fg_val = 50.0
        peaks.append((rx, ry, float(sub[py, px]), dark_g, fg_val))

    def _sample_eye_bilinear(arr: np.ndarray, sx: float, sy: float) -> float:
        sx_c = float(np.clip(sx, 0.0, pw - 1.001))
        sy_c = float(np.clip(sy, 0.0, ph - 1.001))
        ix, iy = int(sx_c), int(sy_c)
        fx, fy = sx_c - ix, sy_c - iy
        return (
            (1.0 - fx) * (1.0 - fy) * float(arr[iy, ix])
            + fx * (1.0 - fy) * float(arr[iy, ix + 1])
            + (1.0 - fx) * fy * float(arr[iy + 1, ix])
            + fx * fy * float(arr[iy + 1, ix + 1])
        )

    def _pick_heading_from_eye_bisector(hx: float, hy: float, dx_e: float, dy_e: float) -> Tuple[float, float, float]:
        """Given eye vector (dx_e, dy_e), return (best_hdg, c_back, c_front) testing trunk vs clear water ahead."""
        elen = max(math.hypot(dx_e, dy_e), 1e-6)
        nx, ny = -dy_e / elen, dx_e / elen
        c_neg = sum(_sample_eye_bilinear(eye_map, hx - d * nx, hy - d * ny) for d in (12.0, 17.0, 22.0)) / 3.0
        c_pos = sum(_sample_eye_bilinear(eye_map, hx + d * nx, hy + d * ny) for d in (12.0, 17.0, 22.0)) / 3.0
        f_neg = sum(_sample_eye_bilinear(eye_map, hx - d * nx, hy - d * ny) for d in (10.0, 15.0, 20.0)) / 3.0
        f_pos = sum(_sample_eye_bilinear(eye_map, hx + d * nx, hy + d * ny) for d in (10.0, 15.0, 20.0)) / 3.0
        a_pos = math.atan2(ny, nx)
        a_neg = wrap_rad_pm_pi(a_pos + math.pi)
        s_pos = c_neg - c_pos
        s_neg = c_pos - c_neg
        if prev_hdg is not None:
            ang_pen_pos = abs(wrap_rad_pm_pi(a_pos - prev_hdg))
            ang_pen_neg = abs(wrap_rad_pm_pi(a_neg - prev_hdg))
            s_pos -= 24.0 * (ang_pen_pos / math.pi)
            s_neg -= 24.0 * (ang_pen_neg / math.pi)
        if s_pos >= s_neg:
            return a_pos, float(c_neg), float(f_pos)
        return a_neg, float(c_pos), float(f_neg)

    best_score = -1e9
    best_res: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], float, bool]] = None

    for i in range(len(peaks)):
        x1p, y1p, v1, g1, fg1 = peaks[i]
        for j in range(i + 1, len(peaks)):
            x2p, y2p, v2, g2, fg2 = peaks[j]
            if fg_patch is not None and max(fg1, fg2) < 28.0:
                continue
            sep = math.hypot(x2p - x1p, y2p - y1p)
            if sep < 6.0 or sep > 21.0:
                continue
            if strict_eye_sep and abs(sep - target_eye_sep) > 6.4:
                continue
            hx = 0.5 * (x1p + x2p)
            hy = 0.5 * (y1p + y2p)
            if hx < valid_x_lo or hx > valid_x_hi:
                continue
            d_out = 0.0
            if soft_x_lo is not None and hx < soft_x_lo:
                d_out = max(d_out, soft_x_lo - hx)
            if soft_x_hi is not None and hx > soft_x_hi:
                d_out = max(d_out, hx - soft_x_hi)
            wall_dist = min(
                (hx - soft_x_lo) if soft_x_lo is not None else 1e9,
                (soft_x_hi - hx) if soft_x_hi is not None else 1e9,
            )
            if d_out > 0.0:
                # Beyond nominal wall: accept only crisp, pitch-black real eye pairs (reject fainter mirror reflections)
                if max(g1, g2) > 42.0 or min(g1, g2) > 32.0:
                    continue
                if fg_patch is not None and (min(fg1, fg2) < 22.0 or max(fg1, fg2) < 32.0):
                    continue
            wall_out_pen = (2.5 * d_out + 0.12 * (d_out ** 2)) if d_out > 0.0 else 0.0
            refl_pen = 1.8 * max(0.0, max(g1, g2) - 42.0) if wall_dist < 38.0 else 0.0

            # Eye contrast & symmetry score
            eye_sum = v1 + v2 - 0.5 * abs(v1 - v2)
            sep_pen = (3.2 if strict_eye_sep else 2.4) * abs(sep - target_eye_sep)
            hdg, c_back, c_front = _pick_heading_from_eye_bisector(hx, hy, x2p - x1p, y2p - y1p)
            hdg_pen = 0.0
            if prev_hdg is not None:
                d_ang = abs(wrap_rad_pm_pi(hdg - prev_hdg))
                hdg_pen = 8.0 * min(1.0, (d_ang / math.radians(45.0)) ** 2)

            # Eyes are pitch dark in raw gray; penalize eye+swim-bladder mispairing where snout front is dark
            raw_dark = max(0.0, 125.0 - max(g1, g2)) * 0.95

            mot_pen = 0.0
            if prev_xy is not None:
                d_prev = math.hypot(hx - prev_xy[0], hy - prev_xy[1])
                mot_pen = 0.55 * min(d_prev, 36.0) + 0.85 * max(0.0, d_prev - 36.0)
            anch_pen = 0.0
            if anchor_xy is not None:
                d_anc = math.hypot(hx - anchor_xy[0], hy - anchor_xy[1])
                if d_anc > 22.0:
                    anch_pen = 0.5 * (d_anc - 22.0)

            sc = eye_sum + 0.70 * (c_back - 1.15 * c_front) + raw_dark - sep_pen - mot_pen - anch_pen - hdg_pen - wall_out_pen - refl_pen
            if sc > best_score:
                best_score = sc
                best_res = ((hx, hy), (x1p, y1p), (x2p, y2p), hdg, True)

    if best_res is not None:
        return best_score, best_res[0], best_res[1], best_res[2], best_res[3], best_res[4]

    # Single-lobe defocus fallback: locate strongest eye-region peak and place eyes symmetrically
    fg_peaks = [
        p
        for p in peaks
        if (fg_patch is None or p[4] >= 28.0)
        and (soft_x_lo is None or p[0] >= soft_x_lo)
        and (soft_x_hi is None or p[0] <= soft_x_hi)
    ]
    if fg_peaks:
        bx, by, bv, bg_v, _fgv = max(fg_peaks, key=lambda p: p[2] - (1.1 * math.hypot(p[0] - prev_xy[0], p[1] - prev_xy[1]) if prev_xy else 0.0))
        # Estimate heading radially using darkest trunk direction at r=16 px
        if prev_hdg is not None:
            hdg = prev_hdg
        else:
            angs = np.linspace(-math.pi, math.pi, 24, endpoint=False)
            cvals = [_sample_eye_bilinear(eye_map, bx - 16.0 * math.cos(a), by - 16.0 * math.sin(a)) for a in angs]
            hdg = float(angs[int(np.argmax(cvals))])
        # Place eyes +- target_eye_sep/2 perpendicular to hdg
        lx = -math.sin(hdg) * (0.5 * target_eye_sep)
        ly = math.cos(hdg) * (0.5 * target_eye_sep)
        sc_single = bv * 1.1 - 12.0 - (0.85 * math.hypot(bx - prev_xy[0], by - prev_xy[1]) if prev_xy else 0.0)
        return sc_single, (bx, by), (bx + lx, by + ly), (bx - lx, by - ly), hdg, False

    return -1e9, (float(cx), float(cy)), (float(cx), float(cy)), (float(cx), float(cy)), 0.0, False


def pass1_coarse_head_viterbi(video_path: Path, calib: ChamberCalibration) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scan strided keyframes, verify head-eye-trunk candidates, and solve Viterbi global trajectory."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Pass 1: {video_path}")

    n_frames = calib.n_frames
    kf_idx = np.arange(0, n_frames, PASS1_STRIDE, dtype=int)
    if kf_idx[-1] != n_frames - 1:
        kf_idx = np.append(kf_idx, n_frames - 1)
    m = len(kf_idx)

    xl, xr = calib.chamber_x_left, calib.chamber_x_right
    xl_ext = max(4, xl - SOFT_WALL_MARGIN_PX)
    xr_ext = min(calib.width - 5, xr + SOFT_WALL_MARGIN_PX)
    yt, yb = calib.valid_y_top, calib.valid_y_bot
    roi_w = xr_ext - xl_ext + 1
    jitter_roi = calib.flow_mesh_jitter[yt : yb + 1, xl_ext : xr_ext + 1]

    cand_x = np.full((m, TOP_K_HEAD), np.nan, dtype=np.float64)
    cand_y = np.full((m, TOP_K_HEAD), np.nan, dtype=np.float64)
    cand_q = np.full((m, TOP_K_HEAD), -1e9, dtype=np.float64)
    cand_n = np.zeros(m, dtype=np.int32)

    for ki, fi in enumerate(kf_idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        g_roi = crop_to_gray(fr, yt, yb + 1, xl_ext, xr_ext + 1, calib.is_mono)
        bg_roi = calib.select_bg_patch(int(fi), yt, yb + 1, xl_ext, xr_ext + 1)

        if int(fi) >= calib.flow_onset_frame:
            diff, _ = _net_aligned_diff(bg_roi, g_roi, yt, calib, int(fi), (-1000.0, -1000.0))
        else:
            diff = cv2.subtract(bg_roi, g_roi)
        diff_clean = _suppress_vertical_meniscus(diff, xl_ext, calib.men_x_left, calib.men_x_right)
        if int(fi) >= calib.flow_onset_frame and np.any(jitter_roi > 12.0):
            j_thr = np.where(g_roi <= 28, 0.72 * jitter_roi, 1.10 * jitter_roi)
            diff_clean = np.where((jitter_roi > 12.0) & (diff_clean.astype(np.float32) < j_thr), 0, diff_clean).astype(np.uint8)
        bh = cv2.morphologyEx(g_roi, cv2.MORPH_BLACKHAT, K_BLACKHAT)
        # Gate black-hat by local foreground subtraction so static mesh knots & dust never score high
        fg_gate = cv2.dilate(diff_clean, K_BLACKHAT)
        bh_fg = np.minimum(bh, cv2.addWeighted(fg_gate, 1.4, np.zeros_like(fg_gate), 0.0, 10.0))

        comb = cv2.addWeighted(diff_clean, 0.70, bh_fg, 0.50, 0.0)
        head_resp = cv2.GaussianBlur(comb.astype(np.float32), (0, 0), sigmaX=4.0)

        # NMS radius ~30 px via 45x45 dilation
        dil = cv2.dilate(head_resp, np.ones((45, 45), dtype=np.uint8))
        max_r = float(head_resp.max())
        if max_r < 8.0:
            continue
        ys_p, xs_p = np.where((head_resp >= dil - 1e-4) & (head_resp >= max(10.0, 0.25 * max_r)))
        if len(ys_p) == 0:
            continue

        order = np.argsort(head_resp[ys_p, xs_p])[::-1][:16]
        eye_map_full = cv2.GaussianBlur(cv2.addWeighted(diff_clean, 0.65, bh_fg, 0.55, 0.0).astype(np.float32), (0, 0), sigmaX=1.4)

        scored: List[Tuple[float, float, float]] = []
        for idx_p in order:
            px_r = int(xs_p[idx_p])
            py_r = int(ys_p[idx_p])
            # Reject peaks with negligible background-subtracted change (stationary specs/mesh)
            if float(diff_clean[max(0, py_r - 12) : min(diff_clean.shape[0], py_r + 13), max(0, px_r - 12) : min(diff_clean.shape[1], px_r + 13)].max()) < 22.0:
                continue
            # Extract local 72x72 patch to check bilateral eye-pair + trunk signature
            px0 = max(0, px_r - 36)
            px1 = min(roi_w, px_r + 37)
            py0 = max(0, py_r - 36)
            py1 = min(yb - yt + 1, py_r + 37)
            em_p = eye_map_full[py0:py1, px0:px1]
            gp_p = g_roi[py0:py1, px0:px1]
            fg_p = diff_clean[py0:py1, px0:px1]
            sc, h_xy, _, _, _, used_pair = _score_head_patch(
                em_p,
                gp_p,
                px_r - px0,
                py_r - py0,
                search_r=22,
                valid_x_lo=0,
                valid_x_hi=px1 - px0 - 1,
                fg_patch=fg_p,
                soft_x_lo=float((xl - xl_ext) - px0),
                soft_x_hi=float((xr - xl_ext) - px0),
            )
            if sc > 18.0:
                abs_hx = float(xl_ext + px0 + h_xy[0])
                abs_hy = float(yt + py0 + h_xy[1])
                pair_bonus = 18.0 if used_pair else 0.0
                # Soft wall-margin regularization against residual meniscus
                wall_dist = min(abs_hx - xl, xr - abs_hx)
                wall_pen = 14.0 if wall_dist < 10.0 else 0.0
                scored.append((sc + pair_bonus - wall_pen, abs_hx, abs_hy))

        scored.sort(key=lambda t: t[0], reverse=True)
        k_keep = min(len(scored), TOP_K_HEAD)
        cand_n[ki] = k_keep
        for k in range(k_keep):
            cand_q[ki, k], cand_x[ki, k], cand_y[ki, k] = scored[k]

    cap.release()

    # Viterbi DP across m keyframes (states 0..TOP_K_HEAD-1 visible, state TOP_K_HEAD missing)
    n_st = TOP_K_HEAD + 1
    st_miss = TOP_K_HEAD
    dp = np.full((m, n_st), np.inf, dtype=np.float64)
    back = np.full((m, n_st), -1, dtype=np.int32)
    q_base = 22.0

    for k in range(int(cand_n[0])):
        dp[0, k] = -(cand_q[0, k] - q_base)
    dp[0, st_miss] = 0.0

    for t in range(1, m):
        nk = int(cand_n[t])
        pk = int(cand_n[t - 1])
        # Max realistic speed in 20 frames (40 ms): ~2.5 mm/40ms = 80 px normal, burst up to 240 px
        for j in range(nk):
            xj, yj = cand_x[t, j], cand_y[t, j]
            net_em = cand_q[t, j] - q_base
            best_c = 1e18
            best_p = -1
            for i in range(pk):
                pc = dp[t - 1, i]
                if pc >= 1e17:
                    continue
                d = math.hypot(xj - cand_x[t - 1, i], yj - cand_y[t - 1, i])
                if d <= 90.0:
                    tc = 0.12 * d
                elif d <= 240.0:
                    tc = 10.8 + 0.45 * (d - 90.0)
                else:
                    tc = 78.3 + 1.8 * (d - 240.0)
                if pc + tc < best_c:
                    best_c = pc + tc
                    best_p = i
            if dp[t - 1, st_miss] < 1e17:
                c_m = dp[t - 1, st_miss] + 40.0
                if c_m < best_c:
                    best_c = c_m
                    best_p = st_miss
            if best_p >= 0:
                dp[t, j] = best_c - net_em
                back[t, j] = best_p

        best_mc = dp[t - 1, st_miss] + 2.0
        best_mp = st_miss
        for i in range(pk):
            pc = dp[t - 1, i]
            if pc + 30.0 < best_mc:
                best_mc = pc + 30.0
                best_mp = i
        dp[t, st_miss] = best_mc
        back[t, st_miss] = best_mp

    states = np.empty(m, dtype=np.int32)
    cur = int(np.argmin(dp[m - 1]))
    states[m - 1] = cur
    for t in range(m - 1, 0, -1):
        cur = int(back[t, cur])
        states[t - 1] = cur if cur >= 0 else st_miss

    kf_x = np.full(m, np.nan, dtype=np.float64)
    kf_y = np.full(m, np.nan, dtype=np.float64)
    kf_vis = states < st_miss
    for t in np.where(kf_vis)[0]:
        k = int(states[t])
        kf_x[t] = cand_x[t, k]
        kf_y[t] = cand_y[t, k]

    # Prune isolated teleporting islands: short/medium runs jumping > 250 px away and returning near baseline
    for _pass_prune in range(3):
        edges = np.diff(np.r_[False, kf_vis, False].astype(int))
        rs = np.where(edges == 1)[0]
        re = np.where(edges == -1)[0] - 1
        if len(rs) < 2:
            break
        # Group sub-runs separated by large jumps (> 220 px)
        segs: List[Tuple[int, int]] = []
        cur_a, cur_b = int(rs[0]), int(re[0])
        for a, b in zip(rs[1:], re[1:]):
            a_i, b_i = int(a), int(b)
            d_link = math.hypot(kf_x[a_i] - kf_x[cur_b], kf_y[a_i] - kf_y[cur_b])
            if d_link <= 220.0 and (a_i - cur_b) <= 8:
                cur_b = b_i
            else:
                segs.append((cur_a, cur_b))
                cur_a, cur_b = a_i, b_i
        segs.append((cur_a, cur_b))
        # Also split any continuous run that had an internal large jump (> 220 px in 1 keyframe)
        split_segs: List[Tuple[int, int]] = []
        for sa, sb in segs:
            pts_in = np.where(kf_vis[sa : sb + 1])[0] + sa
            sub_a = int(pts_in[0])
            for k in range(1, len(pts_in)):
                p_prev, p_cur = int(pts_in[k - 1]), int(pts_in[k])
                if math.hypot(kf_x[p_cur] - kf_x[p_prev], kf_y[p_cur] - kf_y[p_prev]) > 220.0:
                    split_segs.append((sub_a, p_prev))
                    sub_a = p_cur
            split_segs.append((sub_a, int(pts_in[-1])))

        pruned_any = False
        for si in range(len(split_segs)):
            sa, sb = split_segs[si]
            slen = sb - sa + 1
            if slen > 85:
                continue
            d_pre = math.hypot(kf_x[sa] - kf_x[split_segs[si - 1][1]], kf_y[sa] - kf_y[split_segs[si - 1][1]]) if si > 0 else 0.0
            d_nxt = math.hypot(kf_x[split_segs[si + 1][0]] - kf_x[sb], kf_y[split_segs[si + 1][0]] - kf_y[sb]) if si + 1 < len(split_segs) else 0.0
            if si > 0 and si + 1 < len(split_segs):
                pre_end = split_segs[si - 1][1]
                nxt_start = split_segs[si + 1][0]
                d_bridge = math.hypot(kf_x[nxt_start] - kf_x[pre_end], kf_y[nxt_start] - kf_y[pre_end])
                if d_pre > 240.0 and d_nxt > 240.0 and d_bridge < 0.65 * min(d_pre, d_nxt):
                    kf_vis[sa : sb + 1] = False
                    kf_x[sa : sb + 1] = np.nan
                    kf_y[sa : sb + 1] = np.nan
                    pruned_any = True
            elif (si == 0 and d_nxt > 300.0 and slen <= 15) or (si + 1 == len(split_segs) and d_pre > 300.0 and slen <= 15):
                kf_vis[sa : sb + 1] = False
                kf_x[sa : sb + 1] = np.nan
                kf_y[sa : sb + 1] = np.nan
                pruned_any = True
        if not pruned_any:
            break

    # Interpolate any missing keyframes across full frame timeline
    valid_k = np.where(np.isfinite(kf_x))[0]
    if len(valid_k) == 0:
        raise RuntimeError(f"Pass 1 failed to localize zebrafish larva in {video_path}")
    all_f = np.arange(n_frames, dtype=np.float64)
    guide_x = np.interp(all_f, kf_idx[valid_k], kf_x[valid_k])
    guide_y = np.interp(all_f, kf_idx[valid_k], kf_y[valid_k])
    vis_dense = np.interp(all_f, kf_idx, kf_vis.astype(np.float64)) > 0.5
    return guide_x, guide_y, vis_dense


def _sample_vec(arr: np.ndarray, sx: np.ndarray, sy: np.ndarray, valid_x_lo: int, valid_x_hi: int) -> np.ndarray:
    """Vectorized bilinear interpolation returning -50.0 outside valid chamber/patch bounds."""
    ph, pw = arr.shape
    inb = (sx >= valid_x_lo) & (sx <= valid_x_hi) & (sy >= 1.0) & (sy <= ph - 2.0)
    sx_c = np.clip(sx, 0.0, pw - 1.001)
    sy_c = np.clip(sy, 0.0, ph - 1.001)
    ix = sx_c.astype(np.int32)
    iy = sy_c.astype(np.int32)
    fx = sx_c - ix
    fy = sy_c - iy
    v = (
        (1.0 - fx) * (1.0 - fy) * arr[iy, ix]
        + fx * (1.0 - fy) * arr[iy, ix + 1]
        + (1.0 - fx) * fy * arr[iy + 1, ix]
        + fx * fy * arr[iy + 1, ix + 1]
    )
    return np.where(inb, v, -50.0)


def _trace_tail_centerline(
    tail_map: np.ndarray,
    head_xy: Tuple[float, float],
    eye_a_xy: Tuple[float, float],
    eye_b_xy: Tuple[float, float],
    hdg_rad: float,
    valid_x_lo: int,
    valid_x_hi: int,
    prev_tail_len_px: float,
    roi_y0: int,
    calib: ChamberCalibration,
    prev_step_alphas: Optional[List[float]] = None,
    roi_x0: int = 0,
    prev_tail_ego_xy: Optional[np.ndarray] = None,
    tail_age: int = 999,
    open_tail_px: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, List[float]]:
    """Trace larval midline from eye-anchored tail base (~11.5 px behind head) to distal tip."""
    ph, pw = tail_map.shape
    hx, hy = head_xy
    eax, eay = eye_a_xy
    ebx, eby = eye_b_xy
    bx = -math.cos(hdg_rad)
    by = -math.sin(hdg_rad)
    px_perp = -by
    py_perp = bx

    # 1. Tight anatomical anchor ~11.5 px behind eyes midpoint (across +/- 2.5 px lateral to center on swim bladder)
    base_d = 11.5
    lat_offsets = np.linspace(-2.5, 2.5, 11)
    bs_x = hx + base_d * bx + lat_offsets * px_perp
    bs_y = hy + base_d * by + lat_offsets * py_perp
    base_vals = _sample_vec(tail_map, bs_x, bs_y, valid_x_lo, valid_x_hi) - 0.55 * np.abs(lat_offsets)
    best_lo_i = int(np.argmax(base_vals))
    cur_x = float(bs_x[best_lo_i])
    cur_y = float(bs_y[best_lo_i])
    # Constrain initial base tangent within +/- 20 deg of posterior body axis
    raw_base_ang = math.atan2(cur_y - hy, cur_x - hx)
    ang_back = math.atan2(by, bx)
    base_dev = wrap_rad_pm_pi(raw_base_ang - ang_back)
    cur_ang = wrap_rad_pm_pi(ang_back + float(np.clip(base_dev, -math.radians(20.0), math.radians(20.0))))

    pts_x: List[float] = [cur_x]
    pts_y: List[float] = [cur_y]
    pts_c_mid: List[float] = [float(base_vals[best_lo_i])]
    pts_in_net: List[bool] = [(roi_y0 + cur_y <= calib.mesh_y_top + 20.0) or (roi_y0 + cur_y >= calib.mesh_y_bot - 20.0)]
    step_alphas: List[float] = []

    step_ds = 4.0
    max_steps = 34  # up to 136 px (~4.26 mm) from tail base
    seg_fracs = np.array([0.35, 0.70, 1.00], dtype=np.float64)[:, None]  # (3, 1)
    low_streak = 0
    cum_bend = 0.0

    if open_tail_px is not None:
        open_max_px = min(134.0, 1.08 * open_tail_px)
        net_max_px = min(open_max_px, 1.00 * open_tail_px)
        if tail_age <= 5 and prev_tail_len_px >= 0.55 * open_tail_px:
            net_max_px = min(net_max_px, prev_tail_len_px + 12.0)
        distal_thresh_px = 0.72 * open_tail_px
    else:
        open_max_px = 134.0
        net_max_px = 134.0
        distal_thresh_px = 80.0

    for s_idx in range(max_steps):
        cur_len = (len(pts_x) - 1) * step_ds
        abs_cur_y = roi_y0 + cur_y
        abs_cur_x = roi_x0 + cur_x
        in_net = (abs_cur_y <= calib.mesh_y_top + 20.0) or (abs_cur_y >= calib.mesh_y_bot - 20.0)
        near_wall = (abs_cur_x <= calib.chamber_x_left + 32.0) or (abs_cur_x >= calib.chamber_x_right - 32.0)

        max_allowed = net_max_px if in_net else open_max_px
        if cur_len + step_ds > max_allowed + 1e-6:
            break

        distal_in_net = in_net and (cur_len >= distal_thresh_px)
        if distal_in_net:
            max_bend_deg = 16.0
        elif in_net or near_wall:
            max_bend_deg = 24.0 if s_idx < 4 else 28.0
        else:
            max_bend_deg = 32.0 if s_idx < 3 else 42.0
        alphas = np.linspace(-math.radians(max_bend_deg), math.radians(max_bend_deg), 21)

        angs = cur_ang + alphas  # (21,)
        cos_a = np.cos(angs)[None, :]  # (1, 21)
        sin_a = np.sin(angs)[None, :]
        perp_x = -sin_a
        perp_y = cos_a

        # Segment-integrated midline & +/-3.5 px transverse flank sampling (shape: 3 x 21)
        mid_x = cur_x + (step_ds * seg_fracs) * cos_a
        mid_y = cur_y + (step_ds * seg_fracs) * sin_a
        flank_px = mid_x + 3.5 * perp_x
        flank_py = mid_y + 3.5 * perp_y
        flank_mx = mid_x - 3.5 * perp_x
        flank_my = mid_y - 3.5 * perp_y

        c_mid = _sample_vec(tail_map, mid_x.ravel(), mid_y.ravel(), valid_x_lo, valid_x_hi).reshape(3, 21).mean(axis=0)
        c_fp = _sample_vec(tail_map, flank_px.ravel(), flank_py.ravel(), valid_x_lo, valid_x_hi).reshape(3, 21).mean(axis=0)
        c_fm = _sample_vec(tail_map, flank_mx.ravel(), flank_my.ravel(), valid_x_lo, valid_x_hi).reshape(3, 21).mean(axis=0)
        c_flank = 0.5 * (np.maximum(c_fp, 0.0) + np.maximum(c_fm, 0.0))
        ridge_val = (c_mid - 0.55 * c_flank) + 0.45 * c_mid

        nxt_x_all = mid_x[-1]
        nxt_y_all = mid_y[-1]
        # Head/eye exclusion & cumulative bend bound
        valid_cand = (
            (np.abs(cum_bend + alphas) <= math.radians(175.0))
            & (np.hypot(nxt_x_all - hx, nxt_y_all - hy) >= 11.5)
            & (np.hypot(nxt_x_all - eax, nxt_y_all - eay) >= 9.5)
            & (np.hypot(nxt_x_all - ebx, nxt_y_all - eby) >= 9.5)
            & (c_mid > -20.0)
        )
        if len(pts_x) >= 3:
            px_arr = np.asarray(pts_x[:-2], dtype=np.float64)[:, None]
            py_arr = np.asarray(pts_y[:-2], dtype=np.float64)[:, None]
            min_self = np.min(np.hypot(nxt_x_all[None, :] - px_arr, nxt_y_all[None, :] - py_arr), axis=0)
            valid_cand &= min_self >= 7.5

        if not np.any(valid_cand):
            break

        bend_lam = 12.0 if distal_in_net else (5.5 if (in_net or near_wall) else 2.6)
        curv_pen = bend_lam * (alphas / math.radians(45.0)) ** 2

        temp_pen = np.zeros_like(alphas)
        if prev_step_alphas is not None and tail_age <= 3 and s_idx < len(prev_step_alphas):
            d_alpha = np.abs(alphas - prev_step_alphas[s_idx])
            w_ang = (3.5 if (in_net or near_wall) else 1.5) / float(tail_age + 1)
            temp_pen = w_ang * np.minimum(4.0, (d_alpha / math.radians(24.0)) ** 2)

        ego_pen = np.zeros_like(alphas)
        if prev_tail_ego_xy is not None and tail_age <= 2 and (s_idx + 1) < len(prev_tail_ego_xy):
            px_rel, py_rel = float(prev_tail_ego_xy[s_idx + 1, 0]), float(prev_tail_ego_xy[s_idx + 1, 1])
            d_ego = np.hypot((nxt_x_all - hx) - px_rel, (nxt_y_all - hy) - py_rel)
            w_ego = (0.08 if (in_net or near_wall) else 0.03) / float(tail_age + 1)
            ego_pen = w_ego * (np.minimum(np.maximum(d_ego - 8.0, 0.0), 28.0) ** 2)

        scores = np.where(valid_cand, ridge_val - curv_pen - temp_pen - ego_pen, -1e9)
        best_i = int(np.argmax(scores))
        if scores[best_i] < -1e6:
            break

        best_ridge = float(ridge_val[best_i])
        best_mid = float(c_mid[best_i])

        mid_thr = 5.0 if distal_in_net else 2.5
        ridge_thr = 4.0 if distal_in_net else 2.2
        max_low = 2 if distal_in_net else 3
        if best_ridge < ridge_thr or best_mid < mid_thr:
            low_streak += 1
            if low_streak >= max_low:
                break
        else:
            low_streak = 0

        # Smooth local angular peak refinement (+- 2 samples)
        lo_i = max(0, best_i - 2)
        hi_i = min(len(alphas), best_i + 3)
        sub_mask = valid_cand[lo_i:hi_i]
        sub_s = np.where(sub_mask, np.maximum(ridge_val[lo_i:hi_i] - 0.5 * max(best_ridge, 0.0), 0.0), 0.0)
        if float(sub_s.sum()) > 1e-4:
            mean_alpha = float((alphas[lo_i:hi_i] * sub_s).sum() / float(sub_s.sum()))
        else:
            mean_alpha = float(alphas[best_i])

        if abs(cum_bend + mean_alpha) > math.radians(175.0):
            break
        cum_bend += mean_alpha
        cur_ang = wrap_rad_pm_pi(cur_ang + mean_alpha)
        nxt_x = cur_x + step_ds * math.cos(cur_ang)
        nxt_y = cur_y + step_ds * math.sin(cur_ang)
        if nxt_x < valid_x_lo or nxt_x > valid_x_hi or nxt_y < 1.0 or nxt_y > ph - 2.0:
            break
        if abs(cum_bend) > math.radians(105.0) and math.hypot(nxt_x - hx, nxt_y - hy) < math.hypot(cur_x - hx, cur_y - hy) - 2.0:
            break

        cur_x, cur_y = nxt_x, nxt_y
        pts_x.append(cur_x)
        pts_y.append(cur_y)
        pts_c_mid.append(best_mid)
        pts_in_net.append((roi_y0 + cur_y <= calib.mesh_y_top + 20.0) or (roi_y0 + cur_y >= calib.mesh_y_bot - 20.0))
        step_alphas.append(mean_alpha)

    # Trim trailing bridge steps that never saw tail signal again (stricter on distal net crossings)
    while len(pts_x) > 2:
        trim_thr = 5.0 if (pts_in_net[-1] and ((len(pts_x) - 1) * step_ds >= distal_thresh_px)) else 2.5
        if pts_c_mid[-1] < trim_thr:
            pts_x.pop()
            pts_y.pop()
            pts_c_mid.pop()
            pts_in_net.pop()
            if step_alphas:
                step_alphas.pop()
        else:
            break

    raw_x = np.asarray(pts_x, dtype=np.float64)
    raw_y = np.asarray(pts_y, dtype=np.float64)
    if len(raw_x) >= 2:
        arclen = float(np.hypot(np.diff(raw_x), np.diff(raw_y)).sum())
    else:
        arclen = 0.0
    return raw_x, raw_y, arclen, step_alphas


def _resample_polyline(px: np.ndarray, py: np.ndarray, n_out: int, target_len: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly resample a polyline by arclength into n_out keypoints."""
    if len(px) < 2:
        return np.full(n_out, float(px[0]), dtype=np.float64), np.full(n_out, float(py[0]), dtype=np.float64)
    segs = np.hypot(np.diff(px), np.diff(py))
    s = np.r_[0.0, np.cumsum(segs)]
    total = float(s[-1])
    if total < 1e-4:
        return np.full(n_out, float(px[0]), dtype=np.float64), np.full(n_out, float(py[0]), dtype=np.float64)
    s_max = min(total, float(target_len)) if target_len is not None else total
    qs = np.linspace(0.0, s_max, n_out)
    rx = np.interp(qs, s, px)
    ry = np.interp(qs, s, py)
    return rx, ry


def _eye_pair_gray_extrema(gray_patch: np.ndarray, pt_a: Tuple[float, float], pt_b: Tuple[float, float]) -> Tuple[float, float]:
    """Return (min_eye_gray, max_eye_gray) over 3x3 patches around both eye candidates."""
    ph, pw = gray_patch.shape[:2]
    vals = []
    for x, y in (pt_a, pt_b):
        xi = int(np.clip(round(float(x)), 0, pw - 1))
        yi = int(np.clip(round(float(y)), 0, ph - 1))
        vals.append(float(gray_patch[max(0, yi - 1) : min(ph, yi + 2), max(0, xi - 1) : min(pw, xi + 2)].min()))
    return min(vals), max(vals)


def _recover_head_in_chamber(
    frame: np.ndarray,
    frame_idx: int,
    calib: ChamberCalibration,
    target_eye_sep: float,
    last_xy: Optional[Tuple[float, float]],
) -> Optional[Tuple[float, float, float, float, float, float, bool]]:
    """Full-chamber recovery scan used only if sequential head lock is lost > 25 frames."""
    xl, xr = calib.chamber_x_left, calib.chamber_x_right
    xl_ext = max(4, xl - SOFT_WALL_MARGIN_PX)
    xr_ext = min(calib.width - 5, xr + SOFT_WALL_MARGIN_PX)
    yt, yb = calib.valid_y_top, calib.valid_y_bot
    g_roi = crop_to_gray(frame, yt, yb + 1, xl_ext, xr_ext + 1, calib.is_mono)
    bg_roi = calib.select_bg_patch(frame_idx, yt, yb + 1, xl_ext, xr_ext + 1)
    if frame_idx >= calib.flow_onset_frame:
        diff, _ = _net_aligned_diff(bg_roi, g_roi, yt, calib, frame_idx, (-1000.0, -1000.0))
    else:
        diff = cv2.subtract(bg_roi, g_roi)
    diff_clean = _suppress_vertical_meniscus(diff, xl_ext, calib.men_x_left, calib.men_x_right)
    jitter_roi = calib.flow_mesh_jitter[yt : yb + 1, xl_ext : xr_ext + 1]
    if frame_idx >= calib.flow_onset_frame and np.any(jitter_roi > 12.0):
        j_thr = np.where(g_roi <= 28, 0.72 * jitter_roi, 1.10 * jitter_roi)
        diff_clean = np.where((jitter_roi > 12.0) & (diff_clean.astype(np.float32) < j_thr), 0, diff_clean).astype(np.uint8)
    bh = cv2.morphologyEx(g_roi, cv2.MORPH_BLACKHAT, K_BLACKHAT)
    fg_gate = cv2.dilate(diff_clean, K_BLACKHAT)
    bh_fg = np.minimum(bh, cv2.addWeighted(fg_gate, 1.4, np.zeros_like(fg_gate), 0.0, 10.0))
    resp = cv2.GaussianBlur(cv2.addWeighted(diff_clean, 0.70, bh_fg, 0.50, 0.0).astype(np.float32), (0, 0), sigmaX=4.0)
    dil = cv2.dilate(resp, np.ones((45, 45), dtype=np.uint8))
    max_r = float(resp.max())
    if max_r < 8.0:
        return None
    ys_p, xs_p = np.where((resp >= dil - 1e-4) & (resp >= max(10.0, 0.25 * max_r)))
    if len(ys_p) == 0:
        return None
    order = np.argsort(resp[ys_p, xs_p])[::-1][:10]
    eye_map_full = cv2.GaussianBlur(cv2.addWeighted(diff_clean, 0.65, bh_fg, 0.55, 0.0).astype(np.float32), (0, 0), sigmaX=1.4)
    roi_w = xr_ext - xl_ext + 1
    best_tot = -1e9
    best_out: Optional[Tuple[float, float, float, float, float, float, bool]] = None
    for idx_p in order:
        px_r, py_r = int(xs_p[idx_p]), int(ys_p[idx_p])
        if float(diff_clean[max(0, py_r - 12) : min(diff_clean.shape[0], py_r + 13), max(0, px_r - 12) : min(diff_clean.shape[1], px_r + 13)].max()) < 22.0:
            continue
        px0, px1 = max(0, px_r - 36), min(roi_w, px_r + 37)
        py0, py1 = max(0, py_r - 36), min(yb - yt + 1, py_r + 37)
        sc, h_xy, ea_xy, eb_xy, hdg, used_pair = _score_head_patch(
            eye_map_full[py0:py1, px0:px1],
            g_roi[py0:py1, px0:px1],
            px_r - px0,
            py_r - py0,
            search_r=22,
            valid_x_lo=0,
            valid_x_hi=px1 - px0 - 1,
            target_eye_sep=target_eye_sep,
            strict_eye_sep=True,
            fg_patch=diff_clean[py0:py1, px0:px1],
            soft_x_lo=float((xl - xl_ext) - px0),
            soft_x_hi=float((xr - xl_ext) - px0),
        )
        if sc > 22.0 and used_pair:
            g_min_e, g_max_e = _eye_pair_gray_extrema(g_roi[py0:py1, px0:px1], ea_xy, eb_xy)
            if g_min_e > 36.0 or g_max_e > 44.0:
                continue
            ax, ay = float(xl_ext + px0 + h_xy[0]), float(yt + py0 + h_xy[1])
            d_pen = 0.08 * math.hypot(ax - last_xy[0], ay - last_xy[1]) if last_xy is not None else 0.0
            if sc - d_pen > best_tot:
                best_tot = sc - d_pen
                best_out = (ax, ay, float(xl_ext + px0 + ea_xy[0]), float(yt + py0 + ea_xy[1]), float(xl_ext + px0 + eb_xy[0]), float(yt + py0 + eb_xy[1]), hdg)
    return best_out


def _measure_trunk_polarity(
    diff_clean: np.ndarray,
    hx: float,
    hy: float,
    a_pos: float,
    valid_x_lo: float = 0.0,
    valid_x_hi: Optional[float] = None,
) -> Tuple[float, float]:
    """Measure trunk+tail foreground evidence behind candidate heading a_pos vs a_pos+pi in diff_clean."""
    ph, pw = diff_clean.shape

    def _samp(sx: float, sy: float) -> float:
        if sx < valid_x_lo or (valid_x_hi is not None and sx > valid_x_hi):
            return 0.0
        sx_c = float(np.clip(sx, 0.0, pw - 1.001))
        sy_c = float(np.clip(sy, 0.0, ph - 1.001))
        ix, iy = int(sx_c), int(sy_c)
        fx, fy = sx_c - ix, sy_c - iy
        return (
            (1.0 - fx) * (1.0 - fy) * float(diff_clean[iy, ix])
            + fx * (1.0 - fy) * float(diff_clean[iy, ix + 1])
            + (1.0 - fx) * fy * float(diff_clean[iy + 1, ix])
            + fx * fy * float(diff_clean[iy + 1, ix + 1])
        )

    def _ev(ang: float) -> float:
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa, ca
        back_vals = []
        for r in (12.0, 18.0, 25.0, 34.0):
            bx, by = hx - r * ca, hy - r * sa
            back_vals.append(max(_samp(bx + lat * px, by + lat * py) for lat in (-3.0, 0.0, 3.0)))
        back_mean = 0.25 * sum(back_vals)
        front_mean = sum(_samp(hx + r * ca, hy + r * sa) for r in (10.0, 16.0, 22.0)) / 3.0
        return back_mean - 0.85 * front_mean

    return _ev(a_pos), _ev(wrap_rad_pm_pi(a_pos + math.pi))


def _solve_global_heading(
    hx_px: np.ndarray,
    hy_px: np.ndarray,
    head_vis: np.ndarray,
    pair_vis: np.ndarray,
    cand_a_rad: np.ndarray,
    ev_pos: np.ndarray,
    ev_neg: np.ndarray,
    pair_sc: np.ndarray,
    calib: ChamberCalibration,
) -> np.ndarray:
    """Solve globally smooth 72-state circular Viterbi heading (image radians) with sub-degree refinement."""
    n = len(hx_px)
    h = calib.height
    hdg_out = np.full(n, np.nan, dtype=np.float64)
    good_h = np.where(head_vis & np.isfinite(hx_px) & np.isfinite(hy_px))[0]
    if len(good_h) == 0:
        return hdg_out

    # Identify contiguous present spans matching build_final_dataframe boundary-exit rule
    not_pres = np.zeros(n, dtype=bool)
    miss_edges = np.diff(np.r_[False, ~head_vis, False].astype(int))
    for ma, mb in zip(np.where(miss_edges == 1)[0], np.where(miss_edges == -1)[0] - 1):
        a_i, b_i = int(ma), int(mb)
        gap_len = b_i - a_i + 1
        y_pre = float(hy_px[a_i - 1]) if a_i > 0 and head_vis[a_i - 1] else np.nan
        y_post = float(hy_px[b_i + 1]) if b_i < n - 1 and head_vis[b_i + 1] else np.nan
        near_pre = np.isfinite(y_pre) and (y_pre >= h - 24.0 or y_pre <= 24.0)
        near_post = np.isfinite(y_post) and (y_post >= h - 24.0 or y_post <= 24.0)
        if (near_pre or near_post) and gap_len >= 4:
            not_pres[a_i : b_i + 1] = True

    k_bins = 72
    bins_rad = np.linspace(-math.pi, math.pi, k_bins, endpoint=False)
    bins_idx = np.arange(k_bins, dtype=np.int32)
    offsets = np.arange(-10, 11, dtype=np.int32)
    d_deg = np.abs(offsets.astype(np.float64)) * 5.0
    trans_cost = np.where(d_deg <= 25.0, 0.045 * (d_deg ** 2), 28.125 + 1.2 * ((d_deg - 25.0) ** 2))
    prev_idx_mat = (bins_idx[:, None] - offsets[None, :]) % k_bins  # (72, 21)

    pres = ~not_pres
    pres_edges = np.diff(np.r_[False, pres, False].astype(int))
    sig_em = math.radians(10.0)

    for sa, sb in zip(np.where(pres_edges == 1)[0], np.where(pres_edges == -1)[0]):
        sa_i, sb_i = int(sa), int(sb)
        loc_good = good_h[(good_h >= sa_i) & (good_h < sb_i)]
        if len(loc_good) == 0:
            continue
        seg_len = sb_i - sa_i
        sub_idx = np.arange(sa_i, sb_i, dtype=np.float64)
        hx_seg = np.interp(sub_idx, loc_good, hx_px[loc_good])
        hy_seg = np.interp(sub_idx, loc_good, hy_px[loc_good])
        if seg_len >= 9:
            hx_sm = savgol_filter(hx_seg, 9, 2, mode="interp")
            hy_sm = savgol_filter(hy_seg, 9, 2, mode="interp")
        else:
            hx_sm, hy_sm = hx_seg, hy_seg

        if seg_len >= 2:
            vx = np.gradient(hx_sm)
            vy = np.gradient(hy_sm)
        else:
            vx = np.zeros(seg_len, dtype=np.float64)
            vy = np.zeros(seg_len, dtype=np.float64)
        spd_mm_s = np.hypot(vx, vy) * MM_PER_PX * calib.fps

        def _frame_em(idx_abs: int, idx_loc: int) -> np.ndarray:
            if head_vis[idx_abs] and np.isfinite(cand_a_rad[idx_abs]):
                ca = float(cand_a_rad[idx_abs])
                q = float(np.clip(pair_sc[idx_abs] / 25.0, 2.0, 14.0)) if pair_vis[idx_abs] else 1.5
                pol = float(np.clip((ev_pos[idx_abs] - ev_neg[idx_abs]) * 0.45, -10.0, 10.0))
                w_p = q + max(pol, -0.45 * q)
                w_n = q + max(-pol, -0.45 * q)
                d_p = np.abs(((bins_rad - ca + math.pi) % (2.0 * math.pi)) - math.pi)
                d_n = np.abs(((bins_rad - (ca + math.pi) + math.pi) % (2.0 * math.pi)) - math.pi)
                em = w_p * np.exp(-0.5 * (d_p / sig_em) ** 2) + w_n * np.exp(-0.5 * (d_n / sig_em) ** 2)
            else:
                em = np.zeros(k_bins, dtype=np.float64)
            spd_thresh = 18.0 if idx_abs < calib.flow_onset_frame else 70.0
            if spd_mm_s[idx_loc] > spd_thresh:
                em = em + 4.0 * np.cos(bins_rad - math.atan2(vy[idx_loc], vx[idx_loc]))
            return em

        back = np.empty((seg_len, k_bins), dtype=np.int32)
        dp_prev = -_frame_em(sa_i, 0)
        dp_prev -= float(dp_prev.min())
        back[0] = 0

        for k in range(1, seg_len):
            cand_costs = dp_prev[prev_idx_mat] + trans_cost[None, :]
            k_best = np.argmin(cand_costs, axis=1)
            back[k] = (bins_idx - offsets[k_best]) % k_bins
            dp_cur = cand_costs[bins_idx, k_best] - _frame_em(sa_i + k, k)
            dp_cur -= float(dp_cur.min())
            dp_prev = dp_cur

        best_bins = np.empty(seg_len, dtype=np.int32)
        cur_b = int(np.argmin(dp_prev))
        best_bins[seg_len - 1] = cur_b
        for k in range(seg_len - 1, 0, -1):
            cur_b = int(back[k, cur_b])
            best_bins[k - 1] = cur_b

        theta_v = bins_rad[best_bins]
        for k in range(seg_len):
            t = sa_i + k
            th = float(theta_v[k])
            if pair_vis[t] and np.isfinite(cand_a_rad[t]):
                ca = float(cand_a_rad[t])
                ca_neg = wrap_rad_pm_pi(ca + math.pi)
                dp_a = abs(wrap_rad_pm_pi(ca - th))
                dp_b = abs(wrap_rad_pm_pi(ca_neg - th))
                if min(dp_a, dp_b) <= math.radians(22.0):
                    hdg_out[t] = ca if dp_a <= dp_b else ca_neg
                else:
                    hdg_out[t] = th
            elif head_vis[t]:
                hdg_out[t] = th

    return hdg_out


def _calibrate_open_tail_length(
    video_path: Path,
    calib: ChamberCalibration,
    head_x_px: np.ndarray,
    head_y_px: np.ndarray,
    head_vis: np.ndarray,
    hdg_img_rad: np.ndarray,
    left_eye_x_px: np.ndarray,
    left_eye_y_px: np.ndarray,
    right_eye_x_px: np.ndarray,
    right_eye_y_px: np.ndarray,
) -> float:
    """Calibrate larval tail length per video from interior frames away from walls and nets."""
    w, h = calib.width, calib.height
    valid = head_vis & np.isfinite(hdg_img_rad)
    c_strict = np.where(
        valid
        & (head_x_px > calib.chamber_x_left + 100)
        & (head_x_px < calib.chamber_x_right - 100)
        & (head_y_px > calib.mesh_y_top + 130)
        & (head_y_px < calib.mesh_y_bot - 130)
    )[0]
    c_relax = np.where(
        valid
        & (head_x_px > calib.chamber_x_left + 40)
        & (head_x_px < calib.chamber_x_right - 40)
        & (head_y_px > calib.mesh_y_top + 65)
        & (head_y_px < calib.mesh_y_bot - 65)
    )[0]
    cands = c_strict if len(c_strict) >= 40 else c_relax
    if len(cands) == 0:
        print(f"[Calib-Tail] {video_path.name}: no interior frames; fallback open_tail_px=108.0px (3.38mm)")
        return 108.0

    pick = cands[np.linspace(0, len(cands) - 1, min(70, len(cands)), dtype=int)]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 108.0

    strict_lens: List[float] = []
    relax_lens: List[float] = []
    try:
        for fidx_i in pick:
            t = int(fidx_i)
            cap.set(cv2.CAP_PROP_POS_FRAMES, t)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            hx_abs = float(head_x_px[t])
            hy_abs = float(head_y_px[t])
            hg = float(hdg_img_rad[t])
            x0 = max(0, int(round(hx_abs)) - ROI_HALF_PX)
            x1 = min(w, int(round(hx_abs)) + ROI_HALF_PX)
            y0 = max(0, int(round(hy_abs)) - ROI_HALF_PX)
            y1 = min(h, int(round(hy_abs)) + ROI_HALF_PX)

            g_roi = crop_to_gray(frame, y0, y1, x0, x1, calib.is_mono)
            bg_roi = calib.select_bg_patch(t, y0, y1, x0, x1)
            diff, bg_aligned = _net_aligned_diff(bg_roi, g_roi, y0, calib, t, (hx_abs - x0, hy_abs - y0))
            diff_clean, tail_map = _build_wave_invariant_tail_map(g_roi, bg_aligned, diff, x0, y0, calib)

            vlo = max(1, min(calib.chamber_x_left, int(math.floor(hx_abs)) - 14) - x0)
            vhi = min((x1 - x0) - 2, max(calib.chamber_x_right, int(math.ceil(hx_abs)) + 14) - x0)
            tx, ty, _, _ = _trace_tail_centerline(
                tail_map,
                (hx_abs - x0, hy_abs - y0),
                (float(left_eye_x_px[t]) - x0, float(left_eye_y_px[t]) - y0),
                (float(right_eye_x_px[t]) - x0, float(right_eye_y_px[t]) - y0),
                hg,
                valid_x_lo=vlo,
                valid_x_hi=vhi,
                prev_tail_len_px=110.0,
                roi_y0=y0,
                calib=calib,
                roi_x0=x0,
                open_tail_px=None,
            )

            th, tw = tail_map.shape
            k = len(tx)
            while k > 2:
                xi = int(np.clip(round(tx[k - 1]), 0, tw - 1))
                yi = int(np.clip(round(ty[k - 1]), 0, th - 1))
                if tail_map[yi, xi] < 4.0 or diff_clean[yi, xi] < 4:
                    k -= 1
                else:
                    break
            if k < 3:
                continue

            tx_trim = tx[:k]
            ty_trim = ty[:k]
            slen = float(np.hypot(np.diff(tx_trim), np.diff(ty_trim)).sum())
            if slen < 60.0:
                continue

            abs_tx = x0 + tx_trim
            abs_ty = y0 + ty_trim
            clear_y = bool(np.all((abs_ty > calib.mesh_y_top + 25.0) & (abs_ty < calib.mesh_y_bot - 25.0)))
            if not clear_y:
                continue
            if np.all((abs_tx > calib.chamber_x_left + 45.0) & (abs_tx < calib.chamber_x_right - 45.0)):
                strict_lens.append(slen)
            if np.all((abs_tx > calib.chamber_x_left + 32.0) & (abs_tx < calib.chamber_x_right - 32.0)):
                relax_lens.append(slen)
    finally:
        cap.release()

    lens = strict_lens if len(strict_lens) >= 12 else relax_lens
    open_tail_px = float(np.clip(np.median(lens), 76.0, 128.0)) if len(lens) >= 8 else 108.0
    print(f"[Calib-Tail] {video_path.name}: open_tail_px={open_tail_px:.1f}px ({open_tail_px / PX_PER_MM:.2f}mm) from {len(lens)} open-arena frames")
    return open_tail_px


def pass2_fine_track(
    video_path: Path,
    calib: ChamberCalibration,
    guide_x: np.ndarray,
    guide_y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Two-subpass full-rate 500 fps tracker: Pass 2A head + Global Heading Viterbi -> Pass 2B tail."""
    n = calib.n_frames
    w, h = calib.width, calib.height
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Pass 2A: {video_path}")

    head_x_px = np.full(n, np.nan, dtype=np.float64)
    head_y_px = np.full(n, np.nan, dtype=np.float64)
    left_eye_x_px = np.full(n, np.nan, dtype=np.float64)
    left_eye_y_px = np.full(n, np.nan, dtype=np.float64)
    right_eye_x_px = np.full(n, np.nan, dtype=np.float64)
    right_eye_y_px = np.full(n, np.nan, dtype=np.float64)
    eye_a_x_px = np.full(n, np.nan, dtype=np.float64)
    eye_a_y_px = np.full(n, np.nan, dtype=np.float64)
    eye_b_x_px = np.full(n, np.nan, dtype=np.float64)
    eye_b_y_px = np.full(n, np.nan, dtype=np.float64)
    cand_a_rad = np.full(n, np.nan, dtype=np.float64)
    pair_sc = np.zeros(n, dtype=np.float64)
    ev_pos = np.zeros(n, dtype=np.float64)
    ev_neg = np.zeros(n, dtype=np.float64)
    head_vis = np.zeros(n, dtype=bool)
    pair_vis = np.zeros(n, dtype=bool)

    raw_tail_px: List[Optional[Tuple[np.ndarray, np.ndarray, float]]] = [None] * n
    raw_tail_lens = np.zeros(n, dtype=np.float64)

    prev_hx: Optional[float] = None
    prev_hy: Optional[float] = None
    prev_vx = 0.0
    prev_vy = 0.0
    prev_hdg: Optional[float] = None
    frames_since_vis = 999
    eye_sep_buf: List[float] = []
    target_eye_sep = 12.2

    def _eval_center(
        frame: np.ndarray,
        t: int,
        px: float,
        py: float,
        search_r: int,
        pxy: Optional[Tuple[float, float]],
        phdg: Optional[float],
        allow_soft_wall: bool = False,
        suppress_mesh_jitter: bool = False,
    ) -> Tuple[float, int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float], Tuple[float, float], Tuple[float, float], float, bool]:
        x0 = max(0, int(round(px)) - ROI_HALF_PX)
        x1 = min(w, int(round(px)) + ROI_HALF_PX)
        y0 = max(0, int(round(py)) - ROI_HALF_PX)
        y1 = min(h, int(round(py)) + ROI_HALF_PX)
        g_roi = crop_to_gray(frame, y0, y1, x0, x1, calib.is_mono)
        bg_roi = calib.select_bg_patch(t, y0, y1, x0, x1)
        diff, bg_aligned = _net_aligned_diff(bg_roi, g_roi, y0, calib, t, (px - x0, py - y0))
        diff_clean = _suppress_vertical_meniscus(diff, x0, calib.men_x_left, calib.men_x_right)
        if t >= calib.flow_onset_frame:
            j_p = calib.flow_mesh_jitter[y0:y1, x0:x1]
            if suppress_mesh_jitter:
                if np.any(j_p > 12.0):
                    j_thr = np.where(g_roi <= 28, 0.72 * j_p, 1.10 * j_p)
                    diff_clean = np.where((j_p > 12.0) & (diff_clean.astype(np.float32) < j_thr), 0, diff_clean).astype(np.uint8)
            elif np.any(j_p > 18.0):
                # In locked mode, keep pitch-dark larval eyes (g<=32) untouched while attenuating empty fluttering mesh knots
                diff_clean = np.where(
                    (j_p > 18.0) & (g_roi > 32) & (diff_clean.astype(np.float32) < 0.90 * j_p),
                    0,
                    diff_clean,
                ).astype(np.uint8)
        bh = cv2.morphologyEx(g_roi, cv2.MORPH_BLACKHAT, K_BLACKHAT)
        fg_gate = cv2.dilate(diff_clean, np.ones((5, 5), dtype=np.uint8))
        bh_fg = np.minimum(bh, np.clip(fg_gate.astype(np.float32) * 1.6 + 6.0, 0.0, 255.0).astype(np.uint8))
        near_net_or_wall = (py < calib.mesh_y_top + 28) or (py > calib.mesh_y_bot - 28) or (px < calib.chamber_x_left + 28) or (px > calib.chamber_x_right - 28)
        w_d, w_b = (0.55, 0.70) if near_net_or_wall else (0.60, 0.60)
        eye_map = cv2.GaussianBlur(cv2.addWeighted(diff_clean, w_d, bh_fg, w_b, 0.0).astype(np.float32), (0, 0), sigmaX=1.4)
        pad = SOFT_WALL_MARGIN_PX if allow_soft_wall else 0
        vx_lo = max(2, (calib.chamber_x_left - pad) - x0)
        vx_hi = min((x1 - x0) - 3, (calib.chamber_x_right + pad) - x0)
        sx_lo = float(calib.chamber_x_left - x0)
        sx_hi = float(calib.chamber_x_right - x0)
        pxy_r = (pxy[0] - x0, pxy[1] - y0) if pxy is not None else None
        sc, h_p, ea_p, eb_p, hdg, used_pair = _score_head_patch(
            eye_map,
            g_roi,
            int(round(px - x0)),
            int(round(py - y0)),
            search_r=search_r,
            valid_x_lo=vx_lo,
            valid_x_hi=vx_hi,
            prev_xy=pxy_r,
            prev_hdg=phdg,
            target_eye_sep=target_eye_sep,
            anchor_xy=None,
            strict_eye_sep=(len(eye_sep_buf) >= 25),
            fg_patch=(diff_clean if suppress_mesh_jitter else diff),
            soft_x_lo=sx_lo,
            soft_x_hi=sx_hi,
        )
        return sc, x0, x1, y0, y1, g_roi, bg_aligned, diff, diff_clean, h_p, ea_p, eb_p, hdg, used_pair

    t0_clock = time.time()
    for t in range(n):
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        gx, gy = float(guide_x[t]), float(guide_y[t])
        max_lock_miss = 24 if math.hypot(prev_vx, prev_vy) < 3.0 else 12
        locked = (prev_hx is not None) and (frames_since_vis <= max_lock_miss)
        if locked:
            pred_x = float(np.clip(prev_hx + 0.65 * prev_vx, calib.chamber_x_left - SOFT_WALL_MARGIN_PX + 2, calib.chamber_x_right + SOFT_WALL_MARGIN_PX - 2))
            pred_y = float(np.clip(prev_hy + 0.65 * prev_vy, 4.0, h - 5.0))
            edge_lock_pad = 10 if (prev_hy >= h - 30.0 or prev_hy <= 30.0) else 2
            spd_px = math.hypot(prev_vx, prev_vy)
            lock_r = min(56, int(round(28 + edge_lock_pad + 2.0 * spd_px)))
            res = _eval_center(frame, t, pred_x, pred_y, lock_r, (prev_hx, prev_hy), prev_hdg, allow_soft_wall=True)
            sc, x0, x1, y0, y1, g_roi, bg_aligned, diff, diff_clean, h_p, ea_p, eb_p, hdg, used_pair = res
            if (not used_pair) or sc < 165.0:
                res_w = _eval_center(frame, t, pred_x, pred_y, 58, (prev_hx, prev_hy), prev_hdg, allow_soft_wall=True)
                if res_w[13] and res_w[0] > sc + 35.0:
                    sc, x0, x1, y0, y1, g_roi, bg_aligned, diff, diff_clean, h_p, ea_p, eb_p, hdg, used_pair = res_w
            min_sc = 12.0
        else:
            # Priority 2 recovery: preserve soft-wall margin around last known corner/wall position and guard Pass 1 guide against mesh flutter
            best_res = _eval_center(frame, t, gx, gy, SEARCH_RAD_PX + 22, None, None, allow_soft_wall=True, suppress_mesh_jitter=True)
            if prev_hx is not None:
                res_p = _eval_center(frame, t, prev_hx, prev_hy, 60, (prev_hx, prev_hy), prev_hdg, allow_soft_wall=True)
                if res_p[0] > 28.0 and (res_p[13] or res_p[0] > best_res[0] - 10.0):
                    best_res = res_p
            sc, x0, x1, y0, y1, g_roi, bg_aligned, diff, diff_clean, h_p, ea_p, eb_p, hdg, used_pair = best_res
            min_sc = 18.0

        accepted = sc > min_sc
        if accepted:
            hx_abs = x0 + h_p[0]
            hy_abs = y0 + h_p[1]
            ea_x, ea_y = x0 + ea_p[0], y0 + ea_p[1]
            eb_x, eb_y = x0 + eb_p[0], y0 + eb_p[1]
            # Strict top/bottom frame-boundary check: allow strong single-lobe/pair detections inside [8, h-9] on mesh, reject empty/border-clipped halos
            near_tb_edge = (hy_abs >= h - 22.0) or (hy_abs <= 22.0)
            if near_tb_edge:
                hy_i, hx_i = int(round(h_p[1])), int(round(h_p[0]))
                loc_d = float(diff[max(0, hy_i - 10) : min(diff.shape[0], hy_i + 11), max(0, hx_i - 10) : min(diff.shape[1], hx_i + 11)].max())
                if hy_abs < 6.0 or hy_abs > h - 7.0:
                    accepted = False
                elif used_pair:
                    if sc <= 24.0 or loc_d < 32.0:
                        accepted = False
                else:
                    if hy_abs < 8.0 or hy_abs > h - 9.0 or sc <= 30.0 or loc_d < 40.0:
                        accepted = False
            max_lock_step = min(60.0, (44.0 if (used_pair and sc >= 200.0) else 34.0) + 12.0 * frames_since_vis)
            if accepted and locked and math.hypot(hx_abs - prev_hx, hy_abs - prev_hy) > max_lock_step:
                accepted = False
            if accepted and (not locked) and prev_hx is not None:
                d_rec = math.hypot(hx_abs - prev_hx, hy_abs - prev_hy)
                if d_rec > 110.0:
                    on_mesh_strip = (hy_abs < calib.mesh_y_top + 15) or (hy_abs > calib.mesh_y_bot - 15)
                    eye_g_max = max(
                        float(g_roi[int(np.clip(round(ea_p[1]), 0, g_roi.shape[0] - 1)), int(np.clip(round(ea_p[0]), 0, g_roi.shape[1] - 1))]),
                        float(g_roi[int(np.clip(round(eb_p[1]), 0, g_roi.shape[0] - 1)), int(np.clip(round(eb_p[0]), 0, g_roi.shape[1] - 1))]),
                    )
                    if on_mesh_strip and ((not used_pair) or eye_g_max > 28.0 or sc <= 170.0):
                        accepted = False
                    elif (not used_pair) or sc <= 130.0:
                        accepted = False

        if (not accepted) and (not locked) and frames_since_vis >= 25 and (frames_since_vis % 5 == 0):
            rec = _recover_head_in_chamber(frame, t, calib, target_eye_sep, (prev_hx, prev_hy) if prev_hx is not None else None)
            if rec is not None:
                rx_rec, ry_rec, _, _, _, _, _ = rec
                res_r = _eval_center(frame, t, rx_rec, ry_rec, SEARCH_RAD_PX + 4, None, None, allow_soft_wall=True, suppress_mesh_jitter=True)
                sc, x0, x1, y0, y1, g_roi, bg_aligned, diff, diff_clean, h_p, ea_p, eb_p, hdg, used_pair = res_r
                near_men = (abs(rx_rec - calib.men_x_left) <= 28.0) or (abs(rx_rec - calib.men_x_right) <= 28.0)
                far_boundary_jump = (
                    prev_hx is not None
                    and ((prev_hy <= 24.0) or (prev_hy >= h - 24.0))
                    and math.hypot((x0 + h_p[0]) - prev_hx, (y0 + h_p[1]) - prev_hy) > 150.0
                )
                rec_min_sc = max(150.0 if far_boundary_jump else 95.0, 140.0 if near_men else 95.0)
                g_min_r, g_max_r = _eye_pair_gray_extrema(g_roi, ea_p, eb_p)
                if sc > rec_min_sc and used_pair and g_min_r <= 36.0 and g_max_r <= 44.0:
                    hx_abs, hy_abs = x0 + h_p[0], y0 + h_p[1]
                    ea_x, ea_y = x0 + ea_p[0], y0 + ea_p[1]
                    eb_x, eb_y = x0 + eb_p[0], y0 + eb_p[1]
                    if 6.0 <= hy_abs <= h - 7.0:
                        accepted = True

        # Escape mesh deadlock if currently stuck on top/bottom mesh edge while Pass 1 shows a strong crisp larva in open interior
        if (
            accepted
            and locked
            and (hy_abs < calib.mesh_y_top + 14 or hy_abs > calib.mesh_y_bot - 14)
            and (t % 20 == 0)
            and (calib.mesh_y_top + 25 < gy < calib.mesh_y_bot - 25)
            and math.hypot(gx - hx_abs, gy - hy_abs) > 120.0
        ):
            res_g = _eval_center(frame, t, gx, gy, SEARCH_RAD_PX + 10, None, None, allow_soft_wall=True, suppress_mesh_jitter=True)
            if res_g[13] and res_g[0] > max(165.0, sc + 75.0):
                sc, x0, x1, y0, y1, g_roi, bg_aligned, diff, diff_clean, h_p, ea_p, eb_p, hdg, used_pair = res_g
                hx_abs, hy_abs = x0 + h_p[0], y0 + h_p[1]
                ea_x, ea_y = x0 + ea_p[0], y0 + ea_p[1]
                eb_x, eb_y = x0 + eb_p[0], y0 + eb_p[1]

        if accepted:
            head_vis[t] = True
            pair_vis[t] = used_pair
            if prev_hx is not None and frames_since_vis == 0:
                prev_vx = 0.45 * prev_vx + 0.55 * float(np.clip(hx_abs - prev_hx, -28.0, 28.0))
                prev_vy = 0.45 * prev_vy + 0.55 * float(np.clip(hy_abs - prev_hy, -28.0, 28.0))
            else:
                prev_vx, prev_vy = 0.0, 0.0
            frames_since_vis = 0

            head_x_px[t] = hx_abs
            head_y_px[t] = hy_abs
            eye_a_x_px[t], eye_a_y_px[t] = ea_x, ea_y
            eye_b_x_px[t], eye_b_y_px[t] = eb_x, eb_y
            cand_a_rad[t] = hdg
            pair_sc[t] = sc
            ys_pol = y0 + np.arange(diff_clean.shape[0])
            pol_bad = (ys_pol < 6) | (ys_pol > h - 7)
            if calib.mesh_y_top <= hy_abs <= calib.mesh_y_bot:
                pol_bad = pol_bad | (ys_pol < calib.mesh_y_top) | (ys_pol > calib.mesh_y_bot)
            pol_diff = np.where(pol_bad[:, None], 0, diff_clean)
            ev_p, ev_n = _measure_trunk_polarity(
                pol_diff,
                hx_abs - x0,
                hy_abs - y0,
                hdg,
                valid_x_lo=float(calib.chamber_x_left - SOFT_WALL_MARGIN_PX - x0),
                valid_x_hi=float(calib.chamber_x_right + SOFT_WALL_MARGIN_PX - x0),
            )
            ev_pos[t], ev_neg[t] = ev_p, ev_n

            if used_pair and len(eye_sep_buf) < 400 and (len(eye_sep_buf) < 25 or t % 5 == 0):
                sep = math.hypot(ea_x - eb_x, ea_y - eb_y)
                if 7.5 <= sep <= 19.0:
                    eye_sep_buf.append(sep)
                    if len(eye_sep_buf) >= 20:
                        target_eye_sep = float(np.clip(np.percentile(eye_sep_buf, 75), 9.5, 14.5))

            prev_hx, prev_hy, prev_hdg = hx_abs, hy_abs, hdg
        else:
            frames_since_vis += 1
            prev_vx *= 0.5
            prev_vy *= 0.5

        if (t + 1) % 5000 == 0 or t == n - 1:
            dt = max(time.time() - t0_clock, 1e-6)
            print(f"[Pass 2A] {t + 1}/{n} ({100.0 * (t + 1) / n:.1f}%) @ {(t + 1) / dt:.0f} fps")

    cap.release()

    # Global 72-state circular Viterbi heading solve across full present segments
    hdg_img_rad = _solve_global_heading(head_x_px, head_y_px, head_vis, pair_vis, cand_a_rad, ev_pos, ev_neg, pair_sc, calib)

    for t in np.where(head_vis)[0]:
        hg = float(hdg_img_rad[t])
        hx_abs, hy_abs = float(head_x_px[t]), float(head_y_px[t])
        ea_x, ea_y = float(eye_a_x_px[t]), float(eye_a_y_px[t])
        eb_x, eb_y = float(eye_b_x_px[t]), float(eye_b_y_px[t])
        agree = False
        if pair_vis[t] and np.isfinite(cand_a_rad[t]):
            ca = float(cand_a_rad[t])
            if min(abs(wrap_rad_pm_pi(ca - hg)), abs(wrap_rad_pm_pi(ca + math.pi - hg))) <= math.radians(22.0):
                agree = True
        if agree:
            u_left_img_x = math.sin(hg)
            u_left_img_y = -math.cos(hg)
            proj_a = (ea_x - hx_abs) * u_left_img_x + (ea_y - hy_abs) * u_left_img_y
            if proj_a >= 0.0:
                left_eye_x_px[t], left_eye_y_px[t] = ea_x, ea_y
                right_eye_x_px[t], right_eye_y_px[t] = eb_x, eb_y
            else:
                left_eye_x_px[t], left_eye_y_px[t] = eb_x, eb_y
                right_eye_x_px[t], right_eye_y_px[t] = ea_x, ea_y
        else:
            half_sep = 0.5 * target_eye_sep
            u_left_img_x = math.sin(hg)
            u_left_img_y = -math.cos(hg)
            left_eye_x_px[t] = hx_abs + half_sep * u_left_img_x
            left_eye_y_px[t] = hy_abs + half_sep * u_left_img_y
            right_eye_x_px[t] = hx_abs - half_sep * u_left_img_x
            right_eye_y_px[t] = hy_abs - half_sep * u_left_img_y

    # Pre-Pass 2B: Calibrate per-video larval tail length from open-arena frames away from boundaries
    open_tail_px = _calibrate_open_tail_length(
        video_path,
        calib,
        head_x_px,
        head_y_px,
        head_vis,
        hdg_img_rad,
        left_eye_x_px,
        left_eye_y_px,
        right_eye_x_px,
        right_eye_y_px,
    )

    # Pass 2B: Trace tail midline using globally smooth heading
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Pass 2B: {video_path}")

    prev_step_alphas: Optional[List[float]] = None
    prev_tail_ego_xy: Optional[np.ndarray] = None
    prev_tail_hdg: Optional[float] = None
    tail_age = 999
    running_tail_len = open_tail_px
    last_tail_len = open_tail_px
    t0_b = time.time()

    for t in range(n):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if (not head_vis[t]) or (not np.isfinite(hdg_img_rad[t])):
            tail_age += 1
            if tail_age > 5:
                prev_tail_ego_xy = None
                prev_tail_hdg = None
                last_tail_len = running_tail_len
            continue

        hx_abs = float(head_x_px[t])
        hy_abs = float(head_y_px[t])
        hg = float(hdg_img_rad[t])
        x0 = max(0, int(round(hx_abs)) - ROI_HALF_PX)
        x1 = min(w, int(round(hx_abs)) + ROI_HALF_PX)
        y0 = max(0, int(round(hy_abs)) - ROI_HALF_PX)
        y1 = min(h, int(round(hy_abs)) + ROI_HALF_PX)

        g_roi = crop_to_gray(frame, y0, y1, x0, x1, calib.is_mono)
        bg_roi = calib.select_bg_patch(t, y0, y1, x0, x1)
        diff, bg_aligned = _net_aligned_diff(bg_roi, g_roi, y0, calib, t, (hx_abs - x0, hy_abs - y0))
        _, tail_map = _build_wave_invariant_tail_map(g_roi, bg_aligned, diff, x0, y0, calib)

        rot_prev_ego: Optional[np.ndarray] = None
        if prev_tail_ego_xy is not None and prev_tail_hdg is not None and tail_age <= 2:
            dh = wrap_rad_pm_pi(hg - prev_tail_hdg)
            c_dh, s_dh = math.cos(dh), math.sin(dh)
            rot_prev_ego = np.column_stack(
                [
                    prev_tail_ego_xy[:, 0] * c_dh - prev_tail_ego_xy[:, 1] * s_dh,
                    prev_tail_ego_xy[:, 0] * s_dh + prev_tail_ego_xy[:, 1] * c_dh,
                ]
            )

        rx_p, ry_p, rlen, s_alphas = _trace_tail_centerline(
            tail_map,
            (hx_abs - x0, hy_abs - y0),
            (float(left_eye_x_px[t]) - x0, float(left_eye_y_px[t]) - y0),
            (float(right_eye_x_px[t]) - x0, float(right_eye_y_px[t]) - y0),
            hg,
            valid_x_lo=max(1, min(calib.chamber_x_left, int(math.floor(hx_abs)) - 14) - x0),
            valid_x_hi=min((x1 - x0) - 2, max(calib.chamber_x_right, int(math.ceil(hx_abs)) + 14) - x0),
            prev_tail_len_px=(last_tail_len if tail_age <= 5 else running_tail_len),
            roi_y0=y0,
            calib=calib,
            prev_step_alphas=(prev_step_alphas if tail_age <= 3 else None),
            roi_x0=x0,
            prev_tail_ego_xy=rot_prev_ego,
            tail_age=tail_age,
            open_tail_px=open_tail_px,
        )
        raw_tail_px[t] = (x0 + rx_p, y0 + ry_p, rlen)
        raw_tail_lens[t] = rlen
        if rlen >= 0.45 * open_tail_px and len(s_alphas) >= 5:
            prev_step_alphas = s_alphas
            prev_tail_ego_xy = np.column_stack([rx_p - (hx_abs - x0), ry_p - (hy_abs - y0)])
            prev_tail_hdg = hg
            tail_age = 0
        else:
            tail_age += 1
            if tail_age > 5:
                last_tail_len = running_tail_len

        if rlen >= 0.55 * open_tail_px:
            last_tail_len = float(np.clip(rlen, 0.55 * open_tail_px, 1.08 * open_tail_px))

        abs_tx = x0 + rx_p
        abs_ty = y0 + ry_p
        tail_clear = (
            len(abs_tx) >= 3
            and (calib.chamber_x_left + 32.0 < hx_abs < calib.chamber_x_right - 32.0)
            and (calib.mesh_y_top + 22.0 < hy_abs < calib.mesh_y_bot - 22.0)
            and bool(np.all((abs_tx > calib.chamber_x_left + 32.0) & (abs_tx < calib.chamber_x_right - 32.0)))
            and bool(np.all((abs_ty > calib.mesh_y_top + 22.0) & (abs_ty < calib.mesh_y_bot - 22.0)))
        )
        if tail_clear and (0.78 * open_tail_px <= rlen <= 1.08 * open_tail_px):
            running_tail_len = float(
                np.clip(0.96 * running_tail_len + 0.04 * rlen, 0.88 * open_tail_px, 1.06 * open_tail_px)
            )

        if (t + 1) % 2500 == 0 or t == n - 1:
            dt = max(time.time() - t0_b, 1e-6)
            print(f"[Pass 2] {t + 1}/{n} ({100.0 * (t + 1) / n:.1f}%) @ {(t + 1) / dt:.0f} fps")

    cap.release()
    return {
        "head_x_px": head_x_px,
        "head_y_px": head_y_px,
        "left_eye_x_px": left_eye_x_px,
        "left_eye_y_px": left_eye_y_px,
        "right_eye_x_px": right_eye_x_px,
        "right_eye_y_px": right_eye_y_px,
        "hdg_img_rad": hdg_img_rad,
        "head_vis": head_vis,
        "pair_vis": pair_vis,
        "raw_tail_px": raw_tail_px,
        "raw_tail_lens": raw_tail_lens,
        "open_tail_px": open_tail_px,
        "guide_x": guide_x,
        "guide_y": guide_y,
    }


def _ray_to_img_edge(hx: float, hy: float, bx: float, by: float, w: int, h: int) -> float:
    """Return ray distance (px) from tail base along posterior axis to image boundary."""
    sx = hx + 11.5 * bx
    sy = hy + 11.5 * by
    if sx < 1.0 or sx > float(w - 2) or sy < 1.0 or sy > float(h - 2):
        return 0.0
    ts: List[float] = []
    if bx > 1e-6:
        ts.append((float(w - 2) - sx) / bx)
    elif bx < -1e-6:
        ts.append((1.0 - sx) / bx)
    if by > 1e-6:
        ts.append((float(h - 2) - sy) / by)
    elif by < -1e-6:
        ts.append((1.0 - sy) / by)
    pos = [t for t in ts if t >= 0.0]
    return float(min(pos)) if pos else 0.0


def _clip_polyline_to_img(px: np.ndarray, py: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Clip a polyline cleanly where it first exits [1, w-2] x [1, h-2]."""
    xlo, xhi = 1.0, float(w - 2)
    ylo, yhi = 1.0, float(h - 2)
    if len(px) == 0:
        return px.copy(), py.copy()

    def _inside(x: float, y: float) -> bool:
        return xlo <= x <= xhi and ylo <= y <= yhi

    ox: List[float] = []
    oy: List[float] = []
    x0, y0 = float(px[0]), float(py[0])
    if not _inside(x0, y0):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ox.append(x0)
    oy.append(y0)
    for k in range(1, len(px)):
        x1, y1 = float(px[k]), float(py[k])
        if _inside(x1, y1):
            ox.append(x1)
            oy.append(y1)
            continue
        dx = x1 - ox[-1]
        dy = y1 - oy[-1]
        t_exit = 1.0
        if dx < -1e-9:
            t_exit = min(t_exit, (xlo - ox[-1]) / dx)
        elif dx > 1e-9:
            t_exit = min(t_exit, (xhi - ox[-1]) / dx)
        if dy < -1e-9:
            t_exit = min(t_exit, (ylo - oy[-1]) / dy)
        elif dy > 1e-9:
            t_exit = min(t_exit, (yhi - oy[-1]) / dy)
        t_exit = max(0.0, min(1.0, t_exit))
        ix = float(np.clip(ox[-1] + t_exit * dx, xlo, xhi))
        iy = float(np.clip(oy[-1] + t_exit * dy, ylo, yhi))
        if math.hypot(ix - ox[-1], iy - oy[-1]) > 0.25:
            ox.append(ix)
            oy.append(iy)
        break
    if len(ox) == 1:
        ox.append(ox[0])
        oy.append(oy[0])
    return np.asarray(ox, dtype=np.float64), np.asarray(oy, dtype=np.float64)


def build_final_dataframe(calib: ChamberCalibration, track: Dict[str, Any]) -> pd.DataFrame:
    """Smooth 500 Hz eye/head/tail kinematics, enforce handedness & equal-arclength tail, export DataFrame."""
    n = calib.n_frames
    fps = calib.fps
    w, h = calib.width, calib.height

    hx_px = track["head_x_px"].copy()
    hy_px = track["head_y_px"].copy()
    lx_px = track["left_eye_x_px"].copy()
    ly_px = track["left_eye_y_px"].copy()
    rx_px = track["right_eye_x_px"].copy()
    ry_px = track["right_eye_y_px"].copy()
    hdg_img = track["hdg_img_rad"].copy()
    head_vis = track["head_vis"].copy()
    raw_tail_px = track["raw_tail_px"]
    raw_tail_lens = track["raw_tail_lens"]

    # Classify ~head_vis gaps: top/bottom frame-boundary exits -> not_present (NaN), interior -> occluded
    good_h = np.where(head_vis & np.isfinite(hx_px) & np.isfinite(hy_px))[0]
    frames = np.arange(n, dtype=np.float64)
    head_not_present = np.zeros(n, dtype=bool)
    if len(good_h) == 0:
        head_not_present[:] = True
    else:
        miss_edges = np.diff(np.r_[False, ~head_vis, False].astype(int))
        pair_vis_arr = track.get("pair_vis", np.ones(n, dtype=bool))
        for ma, mb in zip(np.where(miss_edges == 1)[0], np.where(miss_edges == -1)[0] - 1):
            a_i, b_i = int(ma), int(mb)
            gap_len = b_i - a_i + 1
            y_pre = float(hy_px[a_i - 1]) if a_i > 0 and head_vis[a_i - 1] else np.nan
            y_post = float(hy_px[b_i + 1]) if b_i < n - 1 and head_vis[b_i + 1] else np.nan
            near_pre = np.isfinite(y_pre) and (y_pre >= h - 24.0 or y_pre <= 24.0)
            near_post = np.isfinite(y_post) and (y_post >= h - 24.0 or y_post <= 24.0)
            # Only true >=4-frame boundary exits become not_present; brief 1-3 frame blinks stay occluded & get bridged cleanly
            if (near_pre or near_post) and gap_len >= 4:
                ext_a, ext_b = a_i, b_i
                # Expand adjacent half-cut / single-lobe border frames right at the exit/re-entry edge
                while ext_a > 0 and ext_a > a_i - 6 and np.isfinite(hy_px[ext_a - 1]) and (
                    (hy_px[ext_a - 1] >= h - 14.0 or hy_px[ext_a - 1] <= 14.0)
                    or ((hy_px[ext_a - 1] >= h - 20.0 or hy_px[ext_a - 1] <= 20.0) and not pair_vis_arr[ext_a - 1])
                ):
                    ext_a -= 1
                while ext_b < n - 1 and ext_b < b_i + 6 and np.isfinite(hy_px[ext_b + 1]) and (
                    (hy_px[ext_b + 1] >= h - 14.0 or hy_px[ext_b + 1] <= 14.0)
                    or ((hy_px[ext_b + 1] >= h - 20.0 or hy_px[ext_b + 1] <= 20.0) and not pair_vis_arr[ext_b + 1])
                ):
                    ext_b += 1
                head_not_present[ext_a : ext_b + 1] = True

    present = ~head_not_present
    if np.any(present) and len(good_h) > 0:
        # Interpolate ONLY in-frame occluded gaps inside contiguous present segments
        pres_edges = np.diff(np.r_[False, present, False].astype(int))
        for sa, sb in zip(np.where(pres_edges == 1)[0], np.where(pres_edges == -1)[0]):
            sa_i, sb_i = int(sa), int(sb)
            sub_idx = np.arange(sa_i, sb_i, dtype=np.float64)
            loc_good = good_h[(good_h >= sa_i) & (good_h < sb_i)]
            if len(loc_good) == 0:
                continue
            if len(loc_good) < (sb_i - sa_i):
                hx_px[sa_i:sb_i] = np.interp(sub_idx, loc_good, hx_px[loc_good])
                hy_px[sa_i:sb_i] = np.interp(sub_idx, loc_good, hy_px[loc_good])
                lx_px[sa_i:sb_i] = np.interp(sub_idx, loc_good, lx_px[loc_good])
                ly_px[sa_i:sb_i] = np.interp(sub_idx, loc_good, ly_px[loc_good])
                rx_px[sa_i:sb_i] = np.interp(sub_idx, loc_good, rx_px[loc_good])
                ry_px[sa_i:sb_i] = np.interp(sub_idx, loc_good, ry_px[loc_good])
                ux_h = np.interp(sub_idx, loc_good, np.cos(hdg_img[loc_good]))
                uy_h = np.interp(sub_idx, loc_good, np.sin(hdg_img[loc_good]))
                hdg_img[sa_i:sb_i] = np.arctan2(uy_h, ux_h)
            if sb_i - sa_i >= 7:
                hx_px[sa_i:sb_i] = savgol_filter(hx_px[sa_i:sb_i], 7, 2, mode="interp")
                hy_px[sa_i:sb_i] = savgol_filter(hy_px[sa_i:sb_i], 7, 2, mode="interp")
                lx_px[sa_i:sb_i] = savgol_filter(lx_px[sa_i:sb_i], 7, 2, mode="interp")
                ly_px[sa_i:sb_i] = savgol_filter(ly_px[sa_i:sb_i], 7, 2, mode="interp")
                rx_px[sa_i:sb_i] = savgol_filter(rx_px[sa_i:sb_i], 7, 2, mode="interp")
                ry_px[sa_i:sb_i] = savgol_filter(ry_px[sa_i:sb_i], 7, 2, mode="interp")
                ux_h = savgol_filter(np.cos(hdg_img[sa_i:sb_i]), 7, 2, mode="interp")
                uy_h = savgol_filter(np.sin(hdg_img[sa_i:sb_i]), 7, 2, mode="interp")
                hdg_img[sa_i:sb_i] = np.arctan2(uy_h, ux_h)

    hx_px[head_not_present] = np.nan
    hy_px[head_not_present] = np.nan
    lx_px[head_not_present] = np.nan
    ly_px[head_not_present] = np.nan
    rx_px[head_not_present] = np.nan
    ry_px[head_not_present] = np.nan
    hdg_img[head_not_present] = np.nan

    # Convert head, eyes, and heading to metric world coords (+X right, +Y up from bottom-left)
    hx_mm, hy_mm = img_to_world_mm(hx_px, hy_px, h)
    lx_mm, ly_mm = img_to_world_mm(lx_px, ly_px, h)
    rx_mm, ry_mm = img_to_world_mm(rx_px, ry_px, h)
    heading_deg = np.full(n, np.nan, dtype=np.float64)
    heading_rel_flow_deg = np.full(n, np.nan, dtype=np.float64)
    if np.any(present):
        hdg_p = np.degrees(np.arctan2(-np.sin(hdg_img[present]), np.cos(hdg_img[present])))
        heading_deg[present] = wrap_deg_pm180(hdg_p)
        heading_rel_flow_deg[present] = wrap_deg_pm180(heading_deg[present] - 90.0)

    # Enforce deterministic anatomical eye handedness on present frames
    hdg_world_rad = np.radians(np.nan_to_num(heading_deg, nan=0.0))
    u_left_wx = -np.sin(hdg_world_rad)
    u_left_wy = np.cos(hdg_world_rad)
    swap_m = present & (((lx_mm - hx_mm) * u_left_wx + (ly_mm - hy_mm) * u_left_wy) < 0.0)
    if np.any(swap_m):
        lx_tmp, ly_tmp = lx_mm[swap_m].copy(), ly_mm[swap_m].copy()
        lx_mm[swap_m], ly_mm[swap_m] = rx_mm[swap_m], ry_mm[swap_m]
        rx_mm[swap_m], ry_mm[swap_m] = lx_tmp, ly_tmp
        lx_px_t, ly_px_t = lx_px[swap_m].copy(), ly_px[swap_m].copy()
        lx_px[swap_m], ly_px[swap_m] = rx_px[swap_m], ry_px[swap_m]
        rx_px[swap_m], ry_px[swap_m] = lx_px_t, ly_px_t

    inter_eye_mm = np.hypot(lx_mm - rx_mm, ly_mm - ry_mm)
    head_speed_mm_s = np.full(n, np.nan, dtype=np.float64)
    pres_edges = np.diff(np.r_[False, present, False].astype(int))
    for sa, sb in zip(np.where(pres_edges == 1)[0], np.where(pres_edges == -1)[0]):
        sa_i, sb_i = int(sa), int(sb)
        if sb_i - sa_i == 1:
            head_speed_mm_s[sa_i] = 0.0
        else:
            head_speed_mm_s[sa_i:sb_i] = np.hypot(np.gradient(hx_mm[sa_i:sb_i]) * fps, np.gradient(hy_mm[sa_i:sb_i]) * fps)

    # Reference larval tail length calibrated per video from open-arena frames away from boundaries
    ref_tail_px = float(track.get("open_tail_px", 108.0))

    edge_dist_px = np.zeros(n, dtype=np.float64)
    for t in np.where(present)[0]:
        hg_t = float(hdg_img[t]) if np.isfinite(hdg_img[t]) else 0.0
        edge_dist_px[t] = _ray_to_img_edge(float(hx_px[t]), float(hy_px[t]), -math.cos(hg_t), -math.sin(hg_t), w, h)

    tail_px_all = np.full((n, N_TAIL_PTS, 2), np.nan, dtype=np.float64)
    tail_state = np.full(n, "estimated", dtype=object)
    partial_raw: List[Optional[Tuple[np.ndarray, np.ndarray, float]]] = [None] * n

    for t in range(n):
        if head_not_present[t]:
            tail_state[t] = "not_present"
            continue
        item = raw_tail_px[t]
        min_usable = min(0.22 * ref_tail_px, max(12.0, 0.55 * edge_dist_px[t]))
        if item is not None:
            tx_raw, ty_raw, tlen = item
            if len(tx_raw) >= 3 and tlen >= min_usable:
                distal_ty = ty_raw[len(ty_raw) // 2 :]
                distal_in_net = bool(np.any((distal_ty <= calib.mesh_y_top + 20.0) | (distal_ty >= calib.mesh_y_bot - 20.0)))
                frame_max_len = 1.00 * ref_tail_px if distal_in_net else min(134.0, 1.07 * ref_tail_px)
                if tlen >= 0.72 * ref_tail_px:
                    use_len = min(tlen, frame_max_len)
                    tail_state[t] = "visible"
                else:
                    use_len = tlen
                    tail_state[t] = "partial"
                    partial_raw[t] = (tx_raw, ty_raw, tlen)
                rx_t, ry_t = _resample_polyline(tx_raw, ty_raw, N_TAIL_PTS, target_len=use_len)
                tail_px_all[t, :, 0] = rx_t
                tail_px_all[t, :, 1] = ry_t
                continue
        if edge_dist_px[t] < 16.0:
            tail_state[t] = "not_present"
        else:
            tail_state[t] = "estimated"

    # Repair brief 1-4 frame tail-tip glitch islands before body-frame estimation & smoothing
    for sa, sb in zip(np.where(pres_edges == 1)[0], np.where(pres_edges == -1)[0]):
        sa_i, sb_i = int(sa), int(sb)
        vis_idx = np.where((tail_state[sa_i:sb_i] == "visible") | (tail_state[sa_i:sb_i] == "partial"))[0] + sa_i
        if len(vis_idx) < 5:
            continue
        tip_x = tail_px_all[vis_idx, -1, 0] - hx_px[vis_idx]
        tip_y = tail_px_all[vis_idx, -1, 1] - hy_px[vis_idx]
        k = 1
        while k < len(vis_idx):
            if math.hypot(float(tip_x[k] - tip_x[k - 1]), float(tip_y[k] - tip_y[k - 1])) > 36.0:
                repaired = False
                for m in (1, 2, 3, 4):
                    if k + m < len(vis_idx) and math.hypot(float(tip_x[k + m] - tip_x[k - 1]), float(tip_y[k + m] - tip_y[k - 1])) <= 26.0:
                        for idx_r in vis_idx[k : k + m]:
                            tail_state[idx_r] = "not_present" if edge_dist_px[idx_r] < 16.0 else "estimated"
                            tail_px_all[idx_r] = np.nan
                            partial_raw[idx_r] = None
                        k += m + 1
                        repaired = True
                        break
                if repaired:
                    continue
            k += 1

    # Estimate missing in-frame tail postures & complete shadowed distal segments in heading-aligned body coordinates
    for sa, sb in zip(np.where(pres_edges == 1)[0], np.where(pres_edges == -1)[0]):
        sa_i, sb_i = int(sa), int(sb)
        span_len = sb_i - sa_i
        sub_idx = np.arange(sa_i, sb_i, dtype=np.float64)
        c_h = np.cos(hdg_img[sa_i:sb_i])
        s_h = np.sin(hdg_img[sa_i:sb_i])

        direct_good = (tail_state[sa_i:sb_i] == "visible") | (tail_state[sa_i:sb_i] == "partial")
        full_good = tail_state[sa_i:sb_i] == "visible"
        loc_direct = np.where(direct_good)[0] + sa_i
        loc_full = np.where(full_good)[0] + sa_i
        if len(loc_full) == 0:
            loc_full = loc_direct

        dx_t = tail_px_all[sa_i:sb_i, :, 0] - hx_px[sa_i:sb_i, None]
        dy_t = tail_px_all[sa_i:sb_i, :, 1] - hy_px[sa_i:sb_i, None]
        body_s = dx_t * c_h[:, None] + dy_t * s_h[:, None]
        body_l = -dx_t * s_h[:, None] + dy_t * c_h[:, None]

        # Build interpolated reference shape from visible traces (preferring full_good for full length)
        full_s = np.zeros((span_len, N_TAIL_PTS), dtype=np.float64)
        full_l = np.zeros((span_len, N_TAIL_PTS), dtype=np.float64)
        if len(loc_full) > 0:
            for k in range(N_TAIL_PTS):
                full_s[:, k] = np.interp(sub_idx, loc_full, body_s[loc_full - sa_i, k])
                full_l[:, k] = np.interp(sub_idx, loc_full, body_l[loc_full - sa_i, k])
        else:
            for k in range(N_TAIL_PTS):
                full_s[:, k] = -(11.5 + (float(k) / float(N_TAIL_PTS - 1)) * ref_tail_px)
                full_l[:, k] = 0.0

        dir_s = np.zeros((span_len, N_TAIL_PTS), dtype=np.float64)
        dir_l = np.zeros((span_len, N_TAIL_PTS), dtype=np.float64)
        if len(loc_direct) > 0:
            for k in range(N_TAIL_PTS):
                dir_s[:, k] = np.interp(sub_idx, loc_direct, body_s[loc_direct - sa_i, k])
                dir_l[:, k] = np.interp(sub_idx, loc_direct, body_l[loc_direct - sa_i, k])
        else:
            dir_s[:, :] = full_s
            dir_l[:, :] = full_l

        # 1. Fill in-frame "estimated" frames from heading-aligned reference + temporal lateral decay
        for i in range(span_len):
            t = sa_i + i
            if tail_state[t] != "estimated":
                continue
            dt_near = float(np.min(np.abs(loc_direct - t))) if len(loc_direct) > 0 else 1e6
            decay = math.exp(-max(0.0, dt_near - 15.0) / 35.0)
            # Use local dir_s/dir_l for brief <=5 frame gaps when neighbor is >=0.72*ref, else full_s/full_l
            use_full = (dt_near > 5.0) or (len(loc_full) > 0 and float(np.hypot(np.diff(dir_s[i]), np.diff(dir_l[i])).sum()) < 0.72 * ref_tail_px)
            bs = full_s[i] if use_full else dir_s[i]
            bl = (full_l[i] if use_full else dir_l[i]) * decay
            ex = hx_px[t] + bs * c_h[i] - bl * s_h[i]
            ey = hy_px[t] + bs * s_h[i] + bl * c_h[i]
            cx_e, cy_e = _clip_polyline_to_img(ex, ey, w, h)
            clen = float(np.hypot(np.diff(cx_e), np.diff(cy_e)).sum()) if len(cx_e) >= 2 else 0.0
            if clen < 10.0:
                tail_state[t] = "not_present"
                tail_px_all[t] = np.nan
            else:
                rx_e, ry_e = _resample_polyline(cx_e, cy_e, N_TAIL_PTS)
                tail_px_all[t, :, 0] = rx_e
                tail_px_all[t, :, 1] = ry_e

        # 2. Hybrid proximal-traced + distal-estimated completion for short wall/net-shadowed partial frames
        for i in range(span_len):
            t = sa_i + i
            if tail_state[t] != "partial" or partial_raw[t] is None:
                continue
            tx_r, ty_r, tlen_r = partial_raw[t]
            if tlen_r >= 0.65 * ref_tail_px or edge_dist_px[t] < 0.85 * ref_tail_px:
                continue
            tip_x_r, tip_y_r = float(tx_r[-1]), float(ty_r[-1])
            in_shadow = (
                tip_x_r <= calib.chamber_x_left + 40.0
                or tip_x_r >= calib.chamber_x_right - 40.0
                or tip_y_r <= calib.mesh_y_top + 25.0
                or tip_y_r >= calib.mesh_y_bot - 25.0
            )
            if not in_shadow:
                continue
            dt_full = float(np.min(np.abs(loc_full - t))) if len(loc_full) > 0 else 1e6
            decay_f = math.exp(-max(0.0, dt_full - 15.0) / 35.0)
            ref_x = hx_px[t] + full_s[i] * c_h[i] - (full_l[i] * decay_f) * s_h[i]
            ref_y = hy_px[t] + full_s[i] * s_h[i] + (full_l[i] * decay_f) * c_h[i]
            ref_segs = np.hypot(np.diff(ref_x), np.diff(ref_y))
            ref_s_arc = np.r_[0.0, np.cumsum(ref_segs)]
            est_len = float(ref_s_arc[-1])
            if est_len <= tlen_r + 8.0:
                continue
            qs_dist = np.linspace(tlen_r, min(ref_tail_px, est_len), 9)[1:]
            dist_rx = np.interp(qs_dist, ref_s_arc, ref_x)
            dist_ry = np.interp(qs_dist, ref_s_arc, ref_y)
            # Align distal increments smoothly with local traced tip direction near the junction
            tan_tr = math.atan2(float(ty_r[-1] - ty_r[max(0, len(ty_r) - 3)]), float(tx_r[-1] - tx_r[max(0, len(tx_r) - 3)]))
            k_ref0 = int(np.searchsorted(ref_s_arc, tlen_r))
            k_a = max(0, min(len(ref_x) - 2, k_ref0 - 1))
            tan_rf = math.atan2(float(ref_y[k_a + 1] - ref_y[k_a]), float(ref_x[k_a + 1] - ref_x[k_a]))
            d_rot = wrap_rad_pm_pi(tan_tr - tan_rf)
            # Shift reference distal continuation to tip, decaying tip-tangent blend along distal half
            sx_cur, sy_cur = tip_x_r, tip_y_r
            prev_rx, prev_ry = float(np.interp(tlen_r, ref_s_arc, ref_x)), float(np.interp(tlen_r, ref_s_arc, ref_y))
            add_x: List[float] = []
            add_y: List[float] = []
            for j_d in range(len(dist_rx)):
                dvx = float(dist_rx[j_d] - prev_rx)
                dvy = float(dist_ry[j_d] - prev_ry)
                prev_rx, prev_ry = float(dist_rx[j_d]), float(dist_ry[j_d])
                w_rot = max(0.0, 1.0 - (j_d / max(1.0, 0.7 * len(dist_rx)))) * d_rot
                cr, sr = math.cos(w_rot), math.sin(w_rot)
                sx_cur += dvx * cr - dvy * sr
                sy_cur += dvx * sr + dvy * cr
                add_x.append(sx_cur)
                add_y.append(sy_cur)
            comb_x = np.r_[tx_r, np.asarray(add_x, dtype=np.float64)]
            comb_y = np.r_[ty_r, np.asarray(add_y, dtype=np.float64)]
            cx_c, cy_c = _clip_polyline_to_img(comb_x, comb_y, w, h)
            rx_c, ry_c = _resample_polyline(cx_c, cy_c, N_TAIL_PTS, target_len=min(ref_tail_px, est_len))
            tail_px_all[t, :, 0] = rx_c
            tail_px_all[t, :, 1] = ry_c

        # Recompute body coordinates across all non-absent frames & smooth lightly
        dx_t = tail_px_all[sa_i:sb_i, :, 0] - hx_px[sa_i:sb_i, None]
        dy_t = tail_px_all[sa_i:sb_i, :, 1] - hy_px[sa_i:sb_i, None]
        body_s = dx_t * c_h[:, None] + dy_t * s_h[:, None]
        body_l = -dx_t * s_h[:, None] + dy_t * c_h[:, None]
        has_tail = tail_state[sa_i:sb_i] != "not_present"
        ht_edges = np.diff(np.r_[False, has_tail, False].astype(int))
        for va, vb in zip(np.where(ht_edges == 1)[0], np.where(ht_edges == -1)[0]):
            if vb - va >= 5:
                for k in range(N_TAIL_PTS):
                    bs_sm = savgol_filter(body_s[va:vb, k], 5, 2, mode="interp")
                    bl_sm = savgol_filter(body_l[va:vb, k], 5, 2, mode="interp")
                    tail_px_all[sa_i + va : sa_i + vb, k, 0] = hx_px[sa_i + va : sa_i + vb] + bs_sm * c_h[va:vb] - bl_sm * s_h[va:vb]
                    tail_px_all[sa_i + va : sa_i + vb, k, 1] = hy_px[sa_i + va : sa_i + vb] + bs_sm * s_h[va:vb] + bl_sm * c_h[va:vb]

    tail_px_all[head_not_present] = np.nan
    tail_px_all[tail_state == "not_present"] = np.nan

    # Convert tail keypoints to metric world coords & compute tail length / tip bend / curvature
    tail_wx = tail_px_all[:, :, 0] * MM_PER_PX
    tail_wy = (float(h - 1) - tail_px_all[:, :, 1]) * MM_PER_PX

    tail_len_mm = np.full(n, np.nan, dtype=np.float64)
    tail_tip_ang_deg = np.full(n, np.nan, dtype=np.float64)
    tail_mean_curv = np.full(n, np.nan, dtype=np.float64)
    tail_max_curv = np.full(n, np.nan, dtype=np.float64)

    body_back_rad = np.radians(wrap_deg_pm180(np.nan_to_num(heading_deg, nan=0.0) + 180.0))

    for t in range(n):
        if head_not_present[t] or np.any(~np.isfinite(tail_wx[t])):
            continue
        dx_s = np.diff(tail_wx[t])
        dy_s = np.diff(tail_wy[t])
        seg_l = np.hypot(dx_s, dy_s)
        tot_l = float(seg_l.sum())
        tail_len_mm[t] = tot_l
        if tot_l < 0.3:
            continue
        seg_ang = np.arctan2(dy_s, dx_s)
        a0 = wrap_rad_pm_pi(float(seg_ang[0]) - float(body_back_rad[t]))
        d_angs = np.array([wrap_rad_pm_pi(float(seg_ang[k] - seg_ang[k - 1])) for k in range(1, len(seg_ang))], dtype=np.float64)
        unwrapped_rel = a0 + np.r_[0.0, np.cumsum(d_angs)]
        tail_tip_ang_deg[t] = math.degrees(float(unwrapped_rel[-1]))

        mean_ds = tot_l / float(N_TAIL_PTS - 1)
        if mean_ds > 1e-4:
            curvs = d_angs / mean_ds
            tail_mean_curv[t] = float(curvs.mean())
            tail_max_curv[t] = float(np.max(np.abs(curvs)))

    water_flow = np.where((frames / fps) >= FLOW_ONSET_S, "ON", "OFF")
    h_state = np.where(head_not_present, "not_present", np.where(head_vis, "visible", "occluded"))
    overall_state = np.where(
        head_not_present,
        "not_present",
        np.where(
            ~head_vis,
            "occluded",
            np.where(
                tail_state == "estimated",
                "estimated",
                np.where((tail_state == "partial") | (tail_state == "not_present"), "partial", "visible"),
            ),
        ),
    )

    data: Dict[str, Any] = {
        "frame": np.arange(n, dtype=np.int64),
        "time_s": np.round(frames / fps, 4),
        "water_flow": water_flow,
        "head_x_mm": np.round(hx_mm, 4),
        "head_y_mm": np.round(hy_mm, 4),
        "head_speed_mm_s": np.round(head_speed_mm_s, 3),
        "heading_deg": np.round(heading_deg, 2),
        "heading_rel_flow_deg": np.round(heading_rel_flow_deg, 2),
        "left_eye_x_mm": np.round(lx_mm, 4),
        "left_eye_y_mm": np.round(ly_mm, 4),
        "right_eye_x_mm": np.round(rx_mm, 4),
        "right_eye_y_mm": np.round(ry_mm, 4),
        "inter_eye_dist_mm": np.round(inter_eye_mm, 4),
    }
    for k in range(N_TAIL_PTS):
        data[f"tail_{k}_x_mm"] = np.round(tail_wx[:, k], 4)
        data[f"tail_{k}_y_mm"] = np.round(tail_wy[:, k], 4)

    data.update(
        {
            "tail_length_mm": np.round(tail_len_mm, 4),
            "tail_tip_angle_deg": np.round(tail_tip_ang_deg, 2),
            "tail_mean_curvature_rad_mm": np.round(tail_mean_curv, 3),
            "tail_max_curvature_rad_mm": np.round(tail_max_curv, 3),
            "head_tracking_state": h_state,
            "tail_tracking_state": tail_state,
            "tracking_state": overall_state,
        }
    )
    return pd.DataFrame(data)


def _draw_tail_and_head_on_crop(
    patch_bgr: np.ndarray,
    x0: int,
    y0: int,
    scale: float,
    hx: float,
    hy: float,
    lx: float,
    ly: float,
    rx: float,
    ry: float,
    hdg_deg: float,
    tx: np.ndarray,
    ty: np.ndarray,
    draw_tail: bool,
    is_estimated: bool = False,
) -> None:
    """Draw head midpoint, heading arrow, left/right eyes, and 9 tail keypoints onto a zoomed BGR crop."""
    def _pt(ax: float, ay: float) -> Tuple[int, int]:
        return (int(round((ax - x0) * scale)), int(round((ay - y0) * scale)))

    if draw_tail and np.all(np.isfinite(tx)) and np.all(np.isfinite(ty)):
        t_pts = np.array([_pt(float(tx[k]), float(ty[k])) for k in range(N_TAIL_PTS)], dtype=np.int32)
        if is_estimated:
            cv2.polylines(patch_bgr, [t_pts], False, (90, 200, 255), 1, cv2.LINE_AA)
            for k in range(N_TAIL_PTS):
                frac = k / float(N_TAIL_PTS - 1)
                col = (int(round(60 + 180 * frac)), int(round(215 * (1.0 - 0.55 * frac))), 255)
                cv2.circle(patch_bgr, tuple(t_pts[k]), 4 if k in (0, N_TAIL_PTS - 1) else 3, col, 1, cv2.LINE_AA)
        else:
            cv2.polylines(patch_bgr, [t_pts], False, (40, 175, 255), 2, cv2.LINE_AA)
            for k in range(N_TAIL_PTS):
                # Color gradient from orange at tail base (k=0) to red/magenta at distal tip (k=8)
                frac = k / float(N_TAIL_PTS - 1)
                col = (int(round(20 + 210 * frac)), int(round(210 * (1.0 - 0.7 * frac))), 255)
                cv2.circle(patch_bgr, tuple(t_pts[k]), 4 if k in (0, N_TAIL_PTS - 1) else 3, col, -1, cv2.LINE_AA)

    # Heading arrow (+X right, +Y up -> image -sin)
    hrad = math.radians(hdg_deg)
    hp = _pt(hx, hy)
    htip = _pt(hx + 22.0 * math.cos(hrad), hy - 22.0 * math.sin(hrad))
    cv2.arrowedLine(patch_bgr, hp, htip, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.32)
    cv2.circle(patch_bgr, _pt(lx, ly), 5, (255, 210, 40), 2, cv2.LINE_AA)  # Left eye: cyan
    cv2.circle(patch_bgr, _pt(rx, ry), 5, (220, 70, 240), 2, cv2.LINE_AA)  # Right eye: magenta
    cv2.circle(patch_bgr, hp, 4, (50, 255, 80), -1, cv2.LINE_AA)  # Head: green


def save_spotcheck_grid(video_path: Path, out_path: Path, calib: ChamberCalibration, df: pd.DataFrame) -> None:
    """Save 4x3 zoomed larva spotcheck grid across start, static, meniscus, peak bends, near-wall/mesh & end."""
    n = len(df)
    h = calib.height
    hx_px = df["head_x_px" if "head_x_px" in df else "head_x_mm"].to_numpy(dtype=np.float64) * (1.0 if "head_x_px" in df else PX_PER_MM)
    hy_px = (float(h - 1) - df["head_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM)
    lx_px = df["left_eye_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    ly_px = float(h - 1) - df["left_eye_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    rx_px = df["right_eye_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    ry_px = float(h - 1) - df["right_eye_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM

    tx_px = np.column_stack([df[f"tail_{k}_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM for k in range(N_TAIL_PTS)])
    ty_px = np.column_stack([float(h - 1) - df[f"tail_{k}_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM for k in range(N_TAIL_PTS)])

    hdg = df["heading_deg"].to_numpy(dtype=np.float64)
    hspd = df["head_speed_mm_s"].to_numpy(dtype=np.float64)
    tip_ang = df["tail_tip_angle_deg"].to_numpy(dtype=np.float64)
    max_curv = df["tail_max_curvature_rad_mm"].to_numpy(dtype=np.float64)
    h_st = df["head_tracking_state"].to_numpy()
    t_st = df["tail_tracking_state"].to_numpy()
    wflow = df["water_flow"].to_numpy()

    picks: List[Tuple[int, str]] = [(0, "Start")]
    if n > 2500:
        picks.append((2500, "Static mid"))
    men_f = min(n - 1, calib.flow_onset_frame + int(round(0.30 * calib.fps)))
    picks.append((men_f, "Flow meniscus"))

    valid_tip = np.where(np.isfinite(tip_ang) & (t_st == "visible"))[0]
    if len(valid_tip) > 0:
        picks.append((int(valid_tip[int(np.argmax(tip_ang[valid_tip]))]), "Max +bend"))
        picks.append((int(valid_tip[int(np.argmin(tip_ang[valid_tip]))]), "Max -bend"))
        picks.append((int(valid_tip[int(np.argmax(max_curv[valid_tip]))]), "Peak curv"))

    pres_h = (h_st != "not_present") & np.isfinite(hx_px) & np.isfinite(hy_px)
    spd_safe = np.where(pres_h & np.isfinite(hspd), hspd, -1.0)
    if np.any(pres_h):
        picks.append((int(np.argmax(spd_safe)), "Peak speed"))
    hx_mm = df["head_x_mm"].to_numpy(dtype=np.float64)
    hy_mm = df["head_y_mm"].to_numpy(dtype=np.float64)
    steps_mm = np.hypot(np.diff(hx_mm), np.diff(hy_mm))
    step_pres = pres_h[:-1] & pres_h[1:] & np.isfinite(steps_mm)
    if np.any(step_pres):
        steps_safe = np.where(step_pres, steps_mm, -1.0)
        jf = int(np.argmax(steps_safe)) + 1
        picks.append((jf, f"Max step ({steps_mm[jf - 1]:.2f}mm)"))

    # Near wall / near mesh / not_present extreme positions
    if np.any(pres_h):
        wall_d = np.where(pres_h, np.minimum(hx_px - calib.chamber_x_left, calib.chamber_x_right - hx_px), 1e9)
        picks.append((int(np.argmin(wall_d)), "Nearest wall"))
        mesh_d = np.where(pres_h, np.minimum(np.abs(hy_px - calib.mesh_y_top), np.abs(hy_px - calib.mesh_y_bot)), 1e9)
        picks.append((int(np.argmin(mesh_d)), "Near mesh"))

    np_h = np.where(h_st == "not_present")[0]
    if len(np_h) > 0:
        picks.append((int(np_h[len(np_h) // 2]), "Not present"))

    occ_h = np.where(h_st == "occluded")[0]
    if len(occ_h) > 0:
        picks.append((int(occ_h[len(occ_h) // 2]), "Head occ"))
    part_t = np.where(t_st == "partial")[0]
    if len(part_t) > 0:
        picks.append((int(part_t[len(part_t) // 2]), "Tail partial"))

    if n > 7500:
        picks.append((7500, "Flow mid"))
    picks.append((n - 1, "End"))

    selected: List[Tuple[int, str]] = []
    used = set()
    for fi, tag in picks:
        fi_c = int(np.clip(fi, 0, n - 1))
        if fi_c not in used:
            used.add(fi_c)
            selected.append((fi_c, tag))
        if len(selected) == 12:
            break
    for fi_c in np.linspace(0, n - 1, 30, dtype=int):
        fi_i = int(fi_c)
        if fi_i not in used:
            used.add(fi_i)
            selected.append((fi_i, "Sample"))
        if len(selected) >= 12:
            break
    if len(selected) < 12:
        for fi_i in range(n):
            if fi_i not in used:
                used.add(fi_i)
                selected.append((fi_i, "Sample"))
            if len(selected) >= 12:
                break

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    tw, img_h, strip_h = 360, 262, 56
    crop_half_x, crop_half_y = 140, 102  # 280x204 px (~8.77x6.39 mm) captures head + full tail
    scale = tw / float(2 * crop_half_x)

    for fi, tag in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or fr is None:
            fr = np.zeros((h, calib.width, 3), dtype=np.uint8)
        elif fr.ndim == 2:
            fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)

        if h_st[fi] == "not_present" or not (np.isfinite(hx_px[fi]) and np.isfinite(hy_px[fi])):
            valid_f = np.where((h_st != "not_present") & np.isfinite(hx_px) & np.isfinite(hy_px))[0]
            if len(valid_f) > 0:
                nf = int(valid_f[np.argmin(np.abs(valid_f - fi))])
                mid_x, mid_y = float(hx_px[nf]), float(hy_px[nf])
            else:
                mid_x, mid_y = 0.5 * calib.width, 0.5 * h
        elif t_st[fi] != "not_present" and np.isfinite(tx_px[fi, 4]) and np.isfinite(ty_px[fi, 4]):
            mid_x = hx_px[fi] + 0.45 * (tx_px[fi, 4] - hx_px[fi])
            mid_y = hy_px[fi] + 0.45 * (ty_px[fi, 4] - hy_px[fi])
        else:
            hrad_i = math.radians(hdg[fi]) if np.isfinite(hdg[fi]) else 0.0
            mid_x = hx_px[fi] - 34.0 * math.cos(hrad_i)
            mid_y = hy_px[fi] + 34.0 * math.sin(hrad_i)

        cx_i = int(round(mid_x))
        cy_i = int(round(mid_y))
        x0 = max(0, min(calib.width - 2 * crop_half_x, cx_i - crop_half_x))
        y0 = max(0, min(h - 2 * crop_half_y, cy_i - crop_half_y))
        patch = fr[y0 : y0 + 2 * crop_half_y, x0 : x0 + 2 * crop_half_x]
        zoom = cv2.resize(patch, (tw, img_h), interpolation=cv2.INTER_LINEAR)

        if h_st[fi] != "not_present" and np.isfinite(hx_px[fi]) and np.isfinite(hy_px[fi]):
            _draw_tail_and_head_on_crop(
                zoom,
                x0,
                y0,
                scale,
                hx_px[fi],
                hy_px[fi],
                lx_px[fi],
                ly_px[fi],
                rx_px[fi],
                ry_px[fi],
                hdg[fi],
                tx_px[fi],
                ty_px[fi],
                draw_tail=(t_st[fi] != "not_present"),
                is_estimated=(t_st[fi] == "estimated"),
            )
        else:
            cv2.putText(zoom, "NOT PRESENT (out of view)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 140, 255), 1, cv2.LINE_AA)

        strip = np.full((strip_h, tw, 3), (24, 26, 32), dtype=np.uint8)
        t_s = tip_ang[fi]
        t_str = f"{t_s:+.0f}deg" if np.isfinite(t_s) else "N/A"
        spd_str = f"{hspd[fi]:.0f}mm/s" if np.isfinite(hspd[fi]) else "N/A"
        hdg_str = f"{hdg[fi]:+.0f}" if np.isfinite(hdg[fi]) else "N/A"
        cv2.putText(strip, f"{tag} | f={fi} ({fi / calib.fps:.2f}s) Flow:{wflow[fi]}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(
            strip,
            f"spd={spd_str} h={hdg_str} tip={t_str} st={h_st[fi]}/{t_st[fi]}",
            (8, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (130, 225, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(np.vstack([zoom, strip]))

    cap.release()
    rows = [np.hstack(tiles[r * 3 : (r + 1) * 3]) for r in range(4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))
    print(f"[QC] Saved spotcheck grid -> {out_path}")


def save_trace_qc(out_path: Path, stem: str, calib: ChamberCalibration, df: pd.DataFrame) -> None:
    """Save 4-panel session trace QC plot summarizing head, eyes, heading & tail kinematics."""
    t = df["time_s"].to_numpy(dtype=np.float64)
    hx = df["head_x_mm"].to_numpy(dtype=np.float64)
    hy = df["head_y_mm"].to_numpy(dtype=np.float64)
    hspd = df["head_speed_mm_s"].to_numpy(dtype=np.float64)
    eyed = df["inter_eye_dist_mm"].to_numpy(dtype=np.float64)
    rel_h = df["heading_rel_flow_deg"].to_numpy(dtype=np.float64)
    tip_a = df["tail_tip_angle_deg"].to_numpy(dtype=np.float64)
    curv = df["tail_max_curvature_rad_mm"].to_numpy(dtype=np.float64)
    flow_on = df["water_flow"].to_numpy() == "ON"

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    t_flow = float(t[flow_on][0]) if np.any(flow_on) else FLOW_ONSET_S
    for ax in axes:
        ax.axvspan(t_flow, float(t[-1]), color="#4499ff", alpha=0.11, label="Water flow ON" if ax is axes[0] else None)
        ax.axvline(t_flow, color="#2266cc", lw=1.0, ls="--", alpha=0.8)
        ax.grid(True, alpha=0.25)

    axes[0].plot(t, hx, label="Head X (mm)", color="#1a9641", lw=1.1)
    axes[0].plot(t, hy, label="Head Y (mm)", color="#a6bd00", lw=1.1)
    axes[0].set_ylabel("Pos (mm)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].set_title(f"{stem} — Chamber x=[{calib.chamber_x_left},{calib.chamber_x_right}] ({(calib.chamber_x_right - calib.chamber_x_left) * MM_PER_PX:.2f} mm)")

    axes[1].plot(t, hspd, label="Head speed (mm/s)", color="#1b9e77", lw=0.9)
    ax1b = axes[1].twinx()
    ax1b.plot(t, eyed, label="Inter-eye dist (mm)", color="#7570b3", lw=0.9, alpha=0.85)
    ax1b.set_ylim(0.15, 0.70)
    ax1b.set_ylabel("Eye sep (mm)", color="#7570b3")
    axes[1].set_ylabel("Speed (mm/s)")
    axes[1].legend(loc="upper left", fontsize=8)

    axes[2].plot(t, rel_h, ".", markersize=1.4, color="#8e24aa", label="Heading rel flow (deg)")
    axes[2].axhline(0.0, color="k", lw=0.7, ls="--", alpha=0.5)
    axes[2].set_ylim(-185, 185)
    axes[2].set_ylabel("Rel heading (deg)")

    axes[3].plot(t, tip_a, color="#e66101", lw=0.8, label="Tail tip angle (deg)")
    ax3b = axes[3].twinx()
    ax3b.plot(t, curv, color="#5e3c99", lw=0.7, alpha=0.7, label="Max curv (rad/mm)")
    ax3b.set_ylabel("Max curv (rad/mm)", color="#5e3c99")
    axes[3].set_ylabel("Tail tip (deg)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)
    print(f"[QC] Saved trace plot -> {out_path}")


def render_verification_video(
    video_path: Path,
    out_mp4: Path,
    calib: ChamberCalibration,
    df: pd.DataFrame,
    video_stride: int = 4,
    video_fps: float = 50.0,
) -> None:
    """Render side-by-side arena overview + 3.5x zoomed head/eye/tail verification movie."""
    n = len(df)
    h, w = calib.height, calib.width
    hx_px = df["head_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    hy_px = float(h - 1) - df["head_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    lx_px = df["left_eye_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    ly_px = float(h - 1) - df["left_eye_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    rx_px = df["right_eye_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    ry_px = float(h - 1) - df["right_eye_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    tx_px = np.column_stack([df[f"tail_{k}_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM for k in range(N_TAIL_PTS)])
    ty_px = np.column_stack([float(h - 1) - df[f"tail_{k}_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM for k in range(N_TAIL_PTS)])

    hdg = df["heading_deg"].to_numpy(dtype=np.float64)
    rel_h = df["heading_rel_flow_deg"].to_numpy(dtype=np.float64)
    hspd = df["head_speed_mm_s"].to_numpy(dtype=np.float64)
    eyed = df["inter_eye_dist_mm"].to_numpy(dtype=np.float64)
    tip_a = df["tail_tip_angle_deg"].to_numpy(dtype=np.float64)
    max_c = df["tail_max_curvature_rad_mm"].to_numpy(dtype=np.float64)
    wflow = df["water_flow"].to_numpy()
    h_st = df["head_tracking_state"].to_numpy()
    t_st = df["tail_tracking_state"].to_numpy()

    left_w, pan_h = 676, 540
    right_w = 540
    hud_h = 62
    out_w = left_w + right_w
    out_h = pan_h + hud_h

    crop_half = 135  # 270x270 px (8.46x8.46 mm) zoomed 2.0x into 540x540 panel captures full tail
    zoom_scale = right_w / float(2 * crop_half)
    sx_l = left_w / float(w)
    sy_l = pan_h / float(h)
    trail_frames = int(round(0.75 * calib.fps))

    # Smooth body midpoint for steady zoom framing enclosing head + complete tail
    pres_m = (h_st != "not_present") & np.isfinite(hx_px) & np.isfinite(hy_px)
    hrad_arr = np.radians(np.where(np.isfinite(hdg), hdg, 0.0))
    has_mid = pres_m & (t_st != "not_present") & np.isfinite(tx_px[:, 4]) & np.isfinite(ty_px[:, 4])
    zoom_cx_raw = np.where(has_mid, hx_px + 0.45 * (tx_px[:, 4] - hx_px), hx_px - 34.0 * np.cos(hrad_arr))
    zoom_cy_raw = np.where(has_mid, hy_px + 0.45 * (ty_px[:, 4] - hy_px), hy_px + 34.0 * np.sin(hrad_arr))
    if np.any(pres_m):
        idx_all = np.arange(n, dtype=np.float64)
        zoom_cx = np.interp(idx_all, idx_all[pres_m], zoom_cx_raw[pres_m])
        zoom_cy = np.interp(idx_all, idx_all[pres_m], zoom_cy_raw[pres_m])
    else:
        zoom_cx = np.full(n, 0.5 * w, dtype=np.float64)
        zoom_cy = np.full(n, 0.5 * h, dtype=np.float64)
    if n >= 25:
        zoom_cx = savgol_filter(zoom_cx, 25, 2, mode="interp")
        zoom_cy = savgol_filter(zoom_cy, 25, 2, mode="interp")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video for rendering: {video_path}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(video_fps), (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter: {out_mp4}")

    t0_clock = time.time()
    n_written = 0
    total_to_write = (n + video_stride - 1) // video_stride
    for fi in range(n):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if fi % video_stride != 0:
            continue
        if fr.ndim == 2:
            fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)

        # Left panel: full arena with chamber boundary, 0.75s fading trail, zoom box
        left_p = cv2.resize(fr, (left_w, pan_h), interpolation=cv2.INTER_AREA)
        xl_d, xr_d = int(round(calib.chamber_x_left * sx_l)), int(round(calib.chamber_x_right * sx_l))
        yt_d, yb_d = int(round(calib.mesh_y_top * sy_l)), int(round(calib.mesh_y_bot * sy_l))
        cv2.line(left_p, (xl_d, 0), (xl_d, pan_h - 1), (0, 210, 90), 1)
        cv2.line(left_p, (xr_d, 0), (xr_d, pan_h - 1), (0, 210, 90), 1)
        cv2.line(left_p, (xl_d, yt_d), (xr_d, yt_d), (240, 200, 40), 1)
        cv2.line(left_p, (xl_d, yb_d), (xr_d, yb_d), (240, 200, 40), 1)

        t_lo = max(0, fi - trail_frames)
        if fi - t_lo >= 4:
            sub_i = np.arange(t_lo, fi + 1, max(1, (fi - t_lo) // 40))
            n_seg = max(1, len(sub_i) - 1)
            for k in range(1, len(sub_i)):
                a_i, b_i = int(sub_i[k - 1]), int(sub_i[k])
                if not (
                    h_st[a_i] != "not_present"
                    and h_st[b_i] != "not_present"
                    and np.isfinite(hx_px[a_i])
                    and np.isfinite(hy_px[a_i])
                    and np.isfinite(hx_px[b_i])
                    and np.isfinite(hy_px[b_i])
                ):
                    continue
                age_w = 0.30 + 0.70 * (k / float(n_seg))
                base_col = (255, 175, 40) if wflow[b_i] == "ON" else (40, 195, 255)
                col = (int(base_col[0] * age_w), int(base_col[1] * age_w), int(base_col[2] * age_w))
                cv2.line(
                    left_p,
                    (int(round(hx_px[a_i] * sx_l)), int(round(hy_px[a_i] * sy_l))),
                    (int(round(hx_px[b_i] * sx_l)), int(round(hy_px[b_i] * sy_l))),
                    col,
                    2 if age_w > 0.65 else 1,
                    cv2.LINE_AA,
                )

        cx_i = int(round(zoom_cx[fi]))
        cy_i = int(round(zoom_cy[fi]))
        zx0 = max(0, min(w - 2 * crop_half, cx_i - crop_half))
        zy0 = max(0, min(h - 2 * crop_half, cy_i - crop_half))
        cv2.rectangle(
            left_p,
            (int(round(zx0 * sx_l)), int(round(zy0 * sy_l))),
            (int(round((zx0 + 2 * crop_half) * sx_l)), int(round((zy0 + 2 * crop_half) * sy_l))),
            (0, 255, 180),
            1,
        )
        head_ok = h_st[fi] != "not_present" and np.isfinite(hx_px[fi]) and np.isfinite(hy_px[fi])
        if head_ok:
            cv2.circle(left_p, (int(round(hx_px[fi] * sx_l)), int(round(hy_px[fi] * sy_l))), 4, (50, 255, 80), -1, cv2.LINE_AA)
        if wflow[fi] == "ON":
            cv2.arrowedLine(left_p, (left_w - 30, 18), (left_w - 30, 56), (255, 180, 40), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.putText(left_p, "FLOW", (left_w - 58, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 200, 80), 1, cv2.LINE_AA)

        # Right panel: 3x zoomed crop centered on larva
        crop = fr[zy0 : zy0 + 2 * crop_half, zx0 : zx0 + 2 * crop_half]
        right_p = cv2.resize(crop, (right_w, pan_h), interpolation=cv2.INTER_LINEAR)
        if head_ok:
            _draw_tail_and_head_on_crop(
                right_p,
                zx0,
                zy0,
                zoom_scale,
                hx_px[fi],
                hy_px[fi],
                lx_px[fi],
                ly_px[fi],
                rx_px[fi],
                ry_px[fi],
                hdg[fi],
                tx_px[fi],
                ty_px[fi],
                draw_tail=(t_st[fi] != "not_present"),
                is_estimated=(t_st[fi] == "estimated"),
            )
            cv2.putText(right_p, "L-eye (cyan) | R-eye (mag) | Head (grn) | Tail0..8", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 245), 1, cv2.LINE_AA)
        else:
            cv2.putText(right_p, "NOT PRESENT (out of view)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (90, 140, 255), 2, cv2.LINE_AA)

        hud = np.full((hud_h, out_w, 3), (22, 24, 30), dtype=np.uint8)
        hx_mm_v = float(df["head_x_mm"].iloc[fi])
        hy_mm_v = float(df["head_y_mm"].iloc[fi])
        tl_mm_v = float(df["tail_length_mm"].iloc[fi])
        head_str = f"({hx_mm_v:.2f},{hy_mm_v:.2f})mm" if (head_ok and np.isfinite(hx_mm_v) and np.isfinite(hy_mm_v)) else "N/A"
        spd_str = f"{hspd[fi]:.1f}mm/s" if (head_ok and np.isfinite(hspd[fi])) else "N/A"
        rel_str = f"{rel_h[fi]:+.1f}deg" if (head_ok and np.isfinite(rel_h[fi])) else "N/A"
        eye_str = f"{eyed[fi]:.3f}mm" if (head_ok and np.isfinite(eyed[fi])) else "N/A"
        tl_str = f"{tl_mm_v:.2f}mm" if (head_ok and np.isfinite(tl_mm_v)) else "N/A"
        tip_str = f"{tip_a[fi]:+.1f}deg" if np.isfinite(tip_a[fi]) else "N/A"
        curv_str = f"{max_c[fi]:.2f}" if np.isfinite(max_c[fi]) else "N/A"
        cv2.putText(
            hud,
            f"t={fi / calib.fps:5.2f}s (f={fi}) | Flow: {wflow[fi]} | Head={head_str} spd={spd_str} hdg_rel={rel_str}",
            (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            hud,
            f"EyeSep={eye_str} | TailLen={tl_str} | TipBend={tip_str} | MaxCurv={curv_str}rad/mm | State: H={h_st[fi]} T={t_st[fi]}",
            (14, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (130, 225, 255),
            1,
            cv2.LINE_AA,
        )

        canvas = np.vstack([np.hstack([left_p, right_p]), hud])
        writer.write(canvas)
        n_written += 1
        if n_written % 600 == 0 or n_written == total_to_write:
            dt = max(time.time() - t0_clock, 1e-6)
            print(f"[Render] {n_written}/{total_to_write} ({100.0 * n_written / total_to_write:.1f}%) @ {n_written / dt:.0f} fps")

    cap.release()
    writer.release()
    print(f"[Video] Saved verification movie ({n_written} frames @ {video_fps:.0f}fps, stride={video_stride}) -> {out_mp4}")


def run_audit(video_path: Path, calib: ChamberCalibration, df: pd.DataFrame) -> None:
    """Print quantitative session QC metrics to stdout."""
    n = len(df)
    hx = df["head_x_mm"].to_numpy(dtype=np.float64)
    hy = df["head_y_mm"].to_numpy(dtype=np.float64)
    steps = np.hypot(np.diff(hx), np.diff(hy))
    steps_f = steps[np.isfinite(steps)]
    max_step = float(np.max(steps_f)) if len(steps_f) else 0.0
    n_gt_1mm = int(np.sum(steps_f > 1.0))

    hv = int((df["head_tracking_state"] == "visible").sum())
    hnp = int((df["head_tracking_state"] == "not_present").sum())
    pv = int((df["tail_tracking_state"] == "visible").sum())
    pp = int((df["tail_tracking_state"] == "partial").sum())
    pe = int((df["tail_tracking_state"] == "estimated").sum())
    po = int((df["tail_tracking_state"] == "occluded").sum())
    pnp = int((df["tail_tracking_state"] == "not_present").sum())

    eye_med = float(np.nanmedian(df["inter_eye_dist_mm"].to_numpy(dtype=np.float64)))
    eye_std = float(np.nanstd(df["inter_eye_dist_mm"].to_numpy(dtype=np.float64)))
    tl_med = float(np.nanmedian(df["tail_length_mm"].to_numpy(dtype=np.float64)))
    spd = df["head_speed_mm_s"].to_numpy(dtype=np.float64)
    spd_f = spd[np.isfinite(spd)]
    p95_spd = float(np.percentile(spd_f, 95)) if len(spd_f) else 0.0
    max_spd = float(np.max(spd_f)) if len(spd_f) else 0.0

    print("\n=== ZEBRAFISH RHEOTAXIS TRACKING AUDIT ===")
    print(f"Video: {video_path.name} | Frames: {n} ({n / calib.fps:.2f}s @ {calib.fps:.1f}fps) | Scale: {MM_PER_PX:.7f}mm/px")
    print(f"Chamber: x=[{calib.chamber_x_left},{calib.chamber_x_right}] ({(calib.chamber_x_right - calib.chamber_x_left) * MM_PER_PX:.2f}mm), mesh_y=[{calib.mesh_y_top},{calib.mesh_y_bot}]")
    print(f"Head: vis={hv}/{n} ({100.0 * hv / n:.2f}%) not_present={hnp} | max_step={max_step:.3f}mm (>1mm: {n_gt_1mm}) | p95_spd={p95_spd:.1f}mm/s max={max_spd:.1f}mm/s")
    print(f"Eyes: inter_eye_med={eye_med:.3f}mm (sd={eye_std:.3f}mm)")
    print(f"Tail: vis={pv} ({100.0 * pv / n:.1f}%) partial={pp} ({100.0 * pp / n:.1f}%) est={pe} ({100.0 * pe / n:.1f}%) occ={po} ({100.0 * po / n:.1f}%) not_present={pnp} | med_len={tl_med:.2f}mm")
    print("==========================================\n")


def _parse_inspect_stage_frames(
    spec: Optional[str], n_frames: int, auto_candidates: Sequence[int], default_count: int = 8
) -> List[int]:
    if n_frames <= 0:
        return []
    s = (spec or "auto").strip().lower()
    if s == "auto" or s.startswith("auto:") or s.startswith("count:"):
        target_n = default_count
        if ":" in s:
            try:
                target_n = max(1, int(s.split(":", 1)[1]))
            except ValueError:
                target_n = default_count
        target_n = min(target_n, n_frames)
        picked: List[int] = []
        seen: set[int] = set()
        for c in auto_candidates:
            ci = max(0, min(n_frames - 1, int(c)))
            if ci not in seen:
                seen.add(ci)
                picked.append(ci)
                if len(picked) >= target_n:
                    break
        if len(picked) < target_n:
            for g in np.linspace(0, n_frames - 1, min(n_frames, target_n * 2)).round().astype(int):
                gi = int(g)
                if gi not in seen:
                    seen.add(gi)
                    picked.append(gi)
                    if len(picked) >= target_n:
                        break
        return sorted(picked)
    out: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(max(0, min(n_frames - 1, int(tok))))
        except ValueError:
            continue
    return sorted(set(out)) if out else [0]


def _stage_banner(img_bgr: np.ndarray, title: str, subtitle: str = "", max_w: int = 960) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        img_bgr = cv2.resize(img_bgr, (max_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        h, w = img_bgr.shape[:2]
    bar = np.full((42, w, 3), (20, 24, 30), dtype=np.uint8)
    cv2.putText(bar, title[:85], (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 242, 250), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(bar, subtitle[:105], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 200, 225), 1, cv2.LINE_AA)
    return np.vstack([bar, img_bgr])


def export_stage_bundle(
    vid: Path,
    c_root: Path,
    mp4_path: Path,
    csv_path: Path,
    calib: ChamberCalibration,
    df: pd.DataFrame,
    cal_path: Path,
    spot_path: Path,
    trace_path: Path,
    inspect_spec: str,
) -> Path:
    """Export sequential pipeline stage visualizations and <stem>_stages.json manifest."""
    stem = vid.stem
    c_root.mkdir(parents=True, exist_ok=True)
    st_dir = c_root / f"{stem}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)

    n = len(df)
    h, w = calib.height, calib.width
    hx_px = df["head_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    hy_px = (h - 1) - df["head_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    lx_px = df["left_eye_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    ly_px = (h - 1) - df["left_eye_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    rx_px = df["right_eye_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    ry_px = (h - 1) - df["right_eye_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM
    hdg = df["heading_deg"].to_numpy(dtype=np.float64)
    spd = df["head_speed_mm_s"].to_numpy(dtype=np.float64)
    t_tip = df["tail_tip_angle_deg"].to_numpy(dtype=np.float64)
    st_arr = df["tracking_state"].astype(str).to_numpy()
    tst_arr = df["tail_tracking_state"].astype(str).to_numpy()
    flow_arr = df["water_flow"].astype(str).to_numpy()

    tx_px = np.column_stack([df[f"tail_{k}_x_mm"].to_numpy(dtype=np.float64) * PX_PER_MM for k in range(N_TAIL_PTS)])
    ty_px = np.column_stack([(h - 1) - df[f"tail_{k}_y_mm"].to_numpy(dtype=np.float64) * PX_PER_MM for k in range(N_TAIL_PTS)])

    auto_cands: List[int] = [0]
    if 0 < calib.flow_onset_frame < n:
        auto_cands.append(max(0, calib.flow_onset_frame - 25))
        auto_cands.append(min(n - 1, (calib.flow_onset_frame + calib.meniscus_end_frame) // 2))
    vis_idx = np.where((st_arr == "visible") & np.isfinite(hx_px) & np.isfinite(t_tip))[0]
    if len(vis_idx) > 0:
        auto_cands.append(int(vis_idx[int(np.nanargmax(np.where(np.isfinite(spd[vis_idx]), spd[vis_idx], -1.0)))]))
        auto_cands.append(int(vis_idx[int(np.argmax(np.abs(t_tip[vis_idx])))]))
    for sp in ("partial", "estimated", "occluded"):
        s_idx = np.where((st_arr == sp) | (tst_arr == sp))[0]
        if len(s_idx) > 0:
            auto_cands.append(int(s_idx[len(s_idx) // 2]))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    bg_st_vis = cv2.cvtColor(calib.bg_static, cv2.COLOR_GRAY2BGR)
    bg_fl_vis = cv2.cvtColor(calib.bg_flow, cv2.COLOR_GRAY2BGR)
    for bv in (bg_st_vis, bg_fl_vis):
        cv2.line(bv, (calib.chamber_x_left, 0), (calib.chamber_x_left, h - 1), (0, 220, 100), 2)
        cv2.line(bv, (calib.chamber_x_right, 0), (calib.chamber_x_right, h - 1), (0, 220, 100), 2)
        cv2.line(bv, (calib.chamber_x_left, calib.mesh_y_top), (calib.chamber_x_right, calib.mesh_y_top), (240, 200, 40), 2)
        cv2.line(bv, (calib.chamber_x_left, calib.mesh_y_bot), (calib.chamber_x_right, calib.mesh_y_bot), (240, 200, 40), 2)

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "dual_background": {},
        "meniscus_net_diff": {},
        "head_eye_polarity": {},
        "wave_tail_centerline": {},
        "tracked_overlay": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    cap = cv2.VideoCapture(str(vid))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            if fr.ndim == 2:
                fr = cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR)
            fk = str(t)
            is_flow = t >= calib.flow_onset_frame
            st_lbl = st_arr[t]

            # 1. Raw input
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(fr, f"1. Raw 500 fps Chamber Frame | f={t}", f"t={df['time_s'].iat[t]:.3f}s | flow={flow_arr[t]} | state={st_lbl}"))
            stage_imgs["raw_input"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(float(df["time_s"].iat[t]), 3), "water_flow": flow_arr[t], "state": st_lbl}

            # 3. Dual background (static vs flow)
            bg_p = st_dir / f"dual_background_s{t:06d}.png"
            cv2.imwrite(str(bg_p), _stage_banner(bg_fl_vis if is_flow else bg_st_vis, f"3. Dual {'FLOW' if is_flow else 'STATIC'} Background | f={t}", f"green=chamber_walls | cyan=woven_mesh_bounds | flow_onset={calib.flow_onset_frame}"))
            stage_imgs["dual_background"][fk] = f"{stem}_stages/{bg_p.name}"
            stage_metrics["dual_background"][fk] = {"epoch": "FLOW" if is_flow else "STATIC"}

            # Crop ROI centered on head (fallback chamber center)
            cx_r = float(hx_px[t]) if np.isfinite(hx_px[t]) else 0.5 * (calib.chamber_x_left + calib.chamber_x_right)
            cy_r = float(hy_px[t]) if np.isfinite(hy_px[t]) else 0.5 * (calib.mesh_y_top + calib.mesh_y_bot)
            x0 = max(0, int(round(cx_r)) - ROI_HALF_PX)
            y0 = max(0, int(round(cy_r)) - ROI_HALF_PX)
            x1 = min(w, x0 + 2 * ROI_HALF_PX)
            y1 = min(h, y0 + 2 * ROI_HALF_PX)
            x0 = max(0, x1 - 2 * ROI_HALF_PX)
            y0 = max(0, y1 - 2 * ROI_HALF_PX)

            g_roi = crop_to_gray(fr, y0, y1, x0, x1, calib.is_mono)
            bg_src = calib.bg_flow if is_flow else calib.bg_static
            bg_roi = bg_src[y0:y1, x0:x1]
            diff_raw = cv2.subtract(bg_roi, g_roi)
            diff_aligned, bg_aligned = _net_aligned_diff(bg_roi, g_roi, y0, calib, t, (cx_r - x0, cy_r - y0))
            diff_clean, tail_map = _build_wave_invariant_tail_map(g_roi, bg_aligned, diff_aligned, x0, y0, calib)

            # 4. Raw diff vs net-aligned & meniscus-suppressed diff (side-by-side ROI)
            h_raw = cv2.applyColorMap(np.clip(diff_raw.astype(np.float32) * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            h_cln = cv2.applyColorMap(np.clip(diff_clean.astype(np.float32) * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            cv2.putText(h_raw, "Raw BG Diff", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(h_cln, "Net-Aligned + Meniscus Suppressed", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
            mn_p = st_dir / f"meniscus_net_diff_s{t:06d}.png"
            cv2.imwrite(str(mn_p), _stage_banner(np.hstack([h_raw, h_cln]), f"4. Woven-Net Phase Alignment & Meniscus Suppression | f={t}", f"raw_max={int(diff_raw.max())} | clean_max={int(diff_clean.max())}"))
            stage_imgs["meniscus_net_diff"][fk] = f"{stem}_stages/{mn_p.name}"
            stage_metrics["meniscus_net_diff"][fk] = {"clean_diff_max": int(diff_clean.max())}

            has_hd_eyes = (
                np.isfinite(hx_px[t]) and np.isfinite(hy_px[t])
                and np.isfinite(lx_px[t]) and np.isfinite(ly_px[t])
                and np.isfinite(rx_px[t]) and np.isfinite(ry_px[t])
                and np.isfinite(hdg[t])
            )

            # 5. Head & Eye Polarity Crop (zoomed 3x around head)
            h_half = 55
            hx0, hx1 = max(0, int(round(cx_r)) - h_half), min(w, int(round(cx_r)) + h_half)
            hy0, hy1 = max(0, int(round(cy_r)) - h_half), min(h, int(round(cy_r)) + h_half)
            h_crop = cv2.resize(fr[hy0:hy1, hx0:hx1].copy(), (330, 330), interpolation=cv2.INTER_NEAREST)
            sc_h = 330.0 / float(max(1, hx1 - hx0))
            if has_hd_eyes:
                _draw_tail_and_head_on_crop(
                    h_crop, hx0, hy0, sc_h, float(hx_px[t]), float(hy_px[t]),
                    float(lx_px[t]), float(ly_px[t]), float(rx_px[t]), float(ry_px[t]),
                    float(hdg[t]), tx_px[t], ty_px[t], draw_tail=False,
                )
            he_p = st_dir / f"head_eye_polarity_s{t:06d}.png"
            cv2.imwrite(str(he_p), _stage_banner(h_crop, f"5. Eyes, Swim Bladder & Dorsal Heading Polarity | f={t}", f"hdg={hdg[t]:+.1f}deg | iod={df['inter_eye_dist_mm'].iat[t]:.2f}mm", max_w=720))
            stage_imgs["head_eye_polarity"][fk] = f"{stem}_stages/{he_p.name}"
            stage_metrics["head_eye_polarity"][fk] = {"heading_deg": None if not np.isfinite(hdg[t]) else round(float(hdg[t]), 2)}

            # 6. Wave-Invariant Tail Map + 9-pt Centerline
            tm_u8 = np.clip(tail_map * 3.0, 0, 255).astype(np.uint8)
            t_heat = cv2.resize(cv2.applyColorMap(tm_u8, cv2.COLORMAP_INFERNO), (460, 460), interpolation=cv2.INTER_NEAREST)
            sc_t = 460.0 / float(max(1, x1 - x0))
            if has_hd_eyes:
                _draw_tail_and_head_on_crop(
                    t_heat, x0, y0, sc_t, float(hx_px[t]), float(hy_px[t]),
                    float(lx_px[t]), float(ly_px[t]), float(rx_px[t]), float(ry_px[t]),
                    float(hdg[t]), tx_px[t], ty_px[t], draw_tail=True, is_estimated=(tst_arr[t] == "estimated"),
                )
            wt_p = st_dir / f"wave_tail_centerline_s{t:06d}.png"
            cv2.imwrite(str(wt_p), _stage_banner(t_heat, f"6. Wave-Invariant Tail Map & 9-pt Centerline | f={t}", f"tail_state={tst_arr[t]} | tip_ang={t_tip[t]:+.1f}deg | len={df['tail_length_mm'].iat[t]:.2f}mm", max_w=720))
            stage_imgs["wave_tail_centerline"][fk] = f"{stem}_stages/{wt_p.name}"
            stage_metrics["wave_tail_centerline"][fk] = {"tail_state": tst_arr[t], "tail_tip_angle_deg": None if not np.isfinite(t_tip[t]) else round(float(t_tip[t]), 2)}

            # 7. Final Tracked Overlay (Full frame left + 2x zoomed fish right + HUD)
            left_p = cv2.resize(fr, (600, 480), interpolation=cv2.INTER_AREA)
            sx_l, sy_l = 600.0 / float(w), 480.0 / float(h)
            cv2.line(left_p, (int(round(calib.chamber_x_left * sx_l)), 0), (int(round(calib.chamber_x_left * sx_l)), 479), (0, 210, 90), 1)
            cv2.line(left_p, (int(round(calib.chamber_x_right * sx_l)), 0), (int(round(calib.chamber_x_right * sx_l)), 479), (0, 210, 90), 1)
            if np.isfinite(hx_px[t]) and np.isfinite(hy_px[t]):
                cv2.circle(left_p, (int(round(hx_px[t] * sx_l)), int(round(hy_px[t] * sy_l))), 5, (0, 240, 255), 2)
            right_z = cv2.resize(fr[y0:y1, x0:x1].copy(), (480, 480), interpolation=cv2.INTER_NEAREST)
            sc_z = 480.0 / float(max(1, x1 - x0))
            if has_hd_eyes:
                _draw_tail_and_head_on_crop(
                    right_z, x0, y0, sc_z, float(hx_px[t]), float(hy_px[t]),
                    float(lx_px[t]), float(ly_px[t]), float(rx_px[t]), float(ry_px[t]),
                    float(hdg[t]), tx_px[t], ty_px[t], draw_tail=(tst_arr[t] not in ("occluded", "not_present")), is_estimated=(tst_arr[t] == "estimated"),
                )
            ov_p = st_dir / f"tracked_overlay_s{t:06d}.png"
            cv2.imwrite(str(ov_p), _stage_banner(np.hstack([left_p, right_z]), f"7. Full Chamber & Zoomed Eyes/Head/Tail Output | f={t}", f"spd={spd[t]:.1f}mm/s | flow={flow_arr[t]} | state={st_lbl}"))
            stage_imgs["tracked_overlay"][fk] = f"{stem}_stages/{ov_p.name}"
            stage_metrics["tracked_overlay"][fk] = {"head_speed_mm_s": None if not np.isfinite(spd[t]) else round(float(spd[t]), 2), "tracking_state": st_lbl}
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "zfish_rheotaxis",
        "script": str(Path(__file__).resolve()),
        "video": str(vid.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw 500 fps Chamber Frame", "category": "input_sync", "description": "Raw monochrome 500 fps chamber image and static/flow protocol state.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "chamber_calibration", "title": "Chamber & Mesh Calibration", "category": "calibration", "description": "Inner acrylic chamber walls, meniscus zone, woven flow nets, and flow onset.", "scope": "session", "image": cal_path.name, "metrics": {"flow_onset_frame": int(calib.flow_onset_frame), "chamber_x": [int(calib.chamber_x_left), int(calib.chamber_x_right)]}},
            {"id": "dual_background", "title": "Dual Static / Flow BG", "category": "background", "description": "Separated hole-repaired static vs. flow background reference.", "scope": "frame", "images": stage_imgs["dual_background"], "metrics": stage_metrics["dual_background"]},
            {"id": "meniscus_net_diff", "title": "Net Align & Meniscus Suppress", "category": "detection", "description": "Phase-correlated woven-net alignment + vertical wall meniscus stripe suppression.", "scope": "frame", "images": stage_imgs["meniscus_net_diff"], "metrics": stage_metrics["meniscus_net_diff"]},
            {"id": "head_eye_polarity", "title": "Eyes & Heading Polarity", "category": "anatomy", "description": "Zoomed head patch resolving left/right eye extrema and 360-deg dorsal heading.", "scope": "frame", "images": stage_imgs["head_eye_polarity"], "metrics": stage_metrics["head_eye_polarity"]},
            {"id": "wave_tail_centerline", "title": "Wave-Invariant Tail Centerline", "category": "anatomy", "description": "High-pass illumination-wave-invariant tail map + 9-point equal-arclength centerline.", "scope": "frame", "images": stage_imgs["wave_tail_centerline"], "metrics": stage_metrics["wave_tail_centerline"]},
            {"id": "tracked_overlay", "title": "Final Tracked Overlay", "category": "temporal", "description": "Chamber view + 2x stabilized zoom overlay of head, eyes, and 9-point tail.", "scope": "frame", "images": stage_imgs["tracked_overlay"], "metrics": stage_metrics["tracked_overlay"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "Multi-frame montage spanning static baseline, meniscus transition, and swim bouts.", "scope": "session", "image": spot_path.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Head speed, heading relative to flow, tail tip bend angle, and curvature.", "scope": "session", "image": trace_path.name},
        ],
    }
    manifest_path = c_root / f"{stem}_stages.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stages] Wrote {manifest_path} ({len(manifest['stages'])} stages, {len(sel_frames)} frames)")
    return manifest_path


def process_single_video(
    video_path: Path,
    output_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    no_video: bool = False,
    calibrate_only: bool = False,
    from_csv: bool = False,
    skip_existing: bool = False,
    video_stride: int = 4,
    video_fps: float = 50.0,
    inspect_stages: Optional[str] = None,
) -> Path:
    """Process one larval zebrafish rheotaxis video end-to-end."""
    vid = video_path.resolve()
    out_root = output_dir.resolve() if output_dir is not None else vid.parent
    c_root = cache_dir.resolve() if cache_dir is not None else (out_root / "_tracking_cache")

    csv_path = out_root / f"{vid.stem}_tracked.csv"
    mp4_path = out_root / f"{vid.stem}_tracked.mp4"
    cal_path = c_root / f"{vid.stem}_cal_overlay.png"
    spot_path = c_root / f"{vid.stem}_spotcheck.png"
    trace_path = c_root / f"{vid.stem}_trace_qc.png"
    stages_json = c_root / f"{vid.stem}_stages.json"

    if skip_existing and csv_path.exists() and (no_video or mp4_path.exists()) and ((inspect_stages is None) or stages_json.exists()):
        print(f"[Skip] Outputs already exist for {vid.name}")
        return csv_path

    if calibrate_only:
        calibrate_chamber_and_backgrounds(vid, c_root, save_overlay=True)
        return cal_path

    calib = calibrate_chamber_and_backgrounds(vid, c_root, save_overlay=True)

    if from_csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"--from-csv requested, but CSV missing: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        gx, gy, _ = pass1_coarse_head_viterbi(vid, calib)
        track = pass2_fine_track(vid, calib, gx, gy)
        df = build_final_dataframe(calib, track)
        out_root.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"[CSV] Wrote {len(df)} rows -> {csv_path}")

    run_audit(vid, calib, df)
    save_spotcheck_grid(vid, spot_path, calib, df)
    save_trace_qc(trace_path, vid.stem, calib, df)

    if not no_video:
        render_verification_video(vid, mp4_path, calib, df, video_stride=video_stride, video_fps=video_fps)

    if inspect_stages is not None:
        export_stage_bundle(
            vid=vid,
            c_root=c_root,
            mp4_path=mp4_path,
            csv_path=csv_path,
            calib=calib,
            df=df,
            cal_path=cal_path,
            spot_path=spot_path,
            trace_path=trace_path,
            inspect_spec=inspect_stages,
        )

    return csv_path


def discover_videos(inputs: Sequence[str | Path]) -> List[Path]:
    """Discover raw input videos from files or folders, skipping generated *_tracked.* & _tracking_cache/."""
    found: List[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            if p.suffix.lower() in VIDEO_EXTS and not p.stem.endswith("_tracked") and "_tracking_cache" not in p.parts:
                if p not in seen:
                    seen.add(p)
                    found.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and child.suffix.lower() in VIDEO_EXTS
                    and not child.stem.endswith("_tracked")
                    and "_tracking_cache" not in child.parts
                ):
                    rc = child.resolve()
                    if rc not in seen:
                        seen.add(rc)
                        found.append(rc)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")
    return found


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated 500 fps larval zebrafish rheotaxis tracker (eyes, head & 9-point tail).")
    parser.add_argument("inputs", nargs="*", help="Input video file(s) or folder(s). Omit to launch the interactive GUI.")
    parser.add_argument("--gui", action="store_true", help="Launch interactive Tkinter GUI.")
    parser.add_argument("--no-gui", action="store_true", help="Disable GUI launch (headless CLI mode).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for *_tracked.csv and *_tracked.mp4.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for QC outputs (default: <output-dir>/_tracking_cache).")
    parser.add_argument("--no-video", action="store_true", help="Skip rendering *_tracked.mp4 (CSV + QC only).")
    parser.add_argument("--calibrate-only", action="store_true", help="Run chamber calibration & _cal_overlay.png only.")
    parser.add_argument("--from-csv", action="store_true", help="Reload existing *_tracked.csv and render MP4 + QC.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos whose CSV (and MP4) already exist.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across multiple videos.")
    parser.add_argument("--video-stride", type=int, default=4, help="Frame stride when rendering *_tracked.mp4 (default: 4 = 125 Hz sampled).")
    parser.add_argument("--video-fps", type=float, default=50.0, help="Playback FPS for *_tracked.mp4 (default: 50.0).")
    parser.add_argument(
        "--inspect-stages",
        nargs="?",
        const="auto",
        default=None,
        help="Export sequential intermediate stage PNGs and <stem>_stages.json to cache dir ('auto', 'auto:N', or comma-separated source frames).",
    )
    return parser


def _parse_splitlist(root: Any, picked: Any) -> List[str]:
    if not picked:
        return []
    if isinstance(picked, str):
        return [str(p) for p in root.tk.splitlist(picked)]
    return [str(p) for p in picked]


def _install_sigterm_handler() -> None:
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit(143)
        signal.signal(signal.SIGTERM, _handle_sigterm)


class ZfishRheotaxisTrackerGUI:
    """Tkinter/ttk GUI for selecting zebrafish rheotaxis videos, configuring options, and running tracking."""

    def __init__(self, root: Any, initial_args: Optional[argparse.Namespace] = None) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self.root = root

        self.video_paths: List[Path] = []
        self._seen_paths: set[Path] = set()
        self.last_dir: Path = Path.cwd()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._queue: queue.Queue[Tuple[str, Any]] = queue.Queue()
        self._poll_job: Optional[str] = None
        self._user_stopped = False
        self._closing = False
        self._lockable_widgets: List[Any] = []

        out_init = str(initial_args.output_dir) if initial_args is not None and initial_args.output_dir is not None else ""
        cache_init = str(initial_args.cache_dir) if initial_args is not None and initial_args.cache_dir is not None else ""
        render_mp4_init = not bool(initial_args.no_video) if initial_args is not None else True
        skip_init = bool(initial_args.skip_existing) if initial_args is not None else False
        cal_only_init = bool(initial_args.calibrate_only) if initial_args is not None else False
        from_csv_init = bool(initial_args.from_csv) if initial_args is not None else False
        workers_init = str(initial_args.workers) if initial_args is not None else "1"
        stride_init = str(initial_args.video_stride) if initial_args is not None else "4"

        self.output_dir_var = tk.StringVar(value=out_init)
        self.cache_dir_var = tk.StringVar(value=cache_init)
        self.render_video_var = tk.BooleanVar(value=render_mp4_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.calibrate_only_var = tk.BooleanVar(value=cal_only_init)
        self.from_csv_var = tk.BooleanVar(value=from_csv_init)
        self.workers_var = tk.StringVar(value=workers_init)
        self.stride_var = tk.StringVar(value=stride_init)
        self.count_var = tk.StringVar(value="0 video(s) selected")
        self.status_var = tk.StringVar(value="Ready — select zebrafish rheotaxis video(s) or a folder.")

        self._build_widgets()

        if initial_args is not None and getattr(initial_args, "inputs", None):
            try:
                discovered = discover_videos(initial_args.inputs)
                added = self.add_paths(discovered)
                if added:
                    self.status_var.set(f"Loaded {added} video(s) from CLI arguments.")
            except Exception as exc:
                self._append_log(f"[warning] Failed to load initial inputs: {exc}\n")

    def _build_widgets(self) -> None:
        tk = self._tk
        ttk = self._ttk

        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill=tk.BOTH, expand=True)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=2)
        main_frame.rowconfigure(2, weight=3)

        in_frame = ttk.LabelFrame(main_frame, text="Input Zebrafish Rheotaxis Videos", padding=8)
        in_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        in_frame.columnconfigure(0, weight=1)
        in_frame.rowconfigure(1, weight=1)

        btn_bar = ttk.Frame(in_frame)
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        btn_add_files = ttk.Button(btn_bar, text="Add Videos...", command=self._on_add_files)
        btn_add_folder = ttk.Button(btn_bar, text="Add Folder...", command=self._on_add_folder)
        btn_remove = ttk.Button(btn_bar, text="Remove Selected", command=self.remove_selected)
        btn_clear = ttk.Button(btn_bar, text="Clear", command=self.clear_videos)
        btn_add_files.pack(side=tk.LEFT, padx=(0, 6))
        btn_add_folder.pack(side=tk.LEFT, padx=(0, 6))
        btn_remove.pack(side=tk.LEFT, padx=(0, 6))
        btn_clear.pack(side=tk.LEFT)
        ttk.Label(btn_bar, textvariable=self.count_var).pack(side=tk.RIGHT)

        list_wrap = ttk.Frame(in_frame)
        list_wrap.grid(row=1, column=0, sticky="nsew")
        list_wrap.columnconfigure(0, weight=1)
        list_wrap.rowconfigure(0, weight=1)

        self.listbox = tk.Listbox(list_wrap, selectmode=tk.EXTENDED, height=6, activestyle="none")
        list_scroll_y = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.listbox.yview)
        list_scroll_x = ttk.Scrollbar(list_wrap, orient=tk.HORIZONTAL, command=self.listbox.xview)
        self.listbox.configure(yscrollcommand=list_scroll_y.set, xscrollcommand=list_scroll_x.set)
        self.listbox.grid(row=0, column=0, sticky="nsew")
        list_scroll_y.grid(row=0, column=1, sticky="ns")
        list_scroll_x.grid(row=1, column=0, sticky="ew")

        opt_frame = ttk.LabelFrame(main_frame, text="Tracking Options", padding=8)
        opt_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        opt_frame.columnconfigure(1, weight=1)

        ttk.Label(opt_frame, text="Output folder (blank = alongside input):").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        out_entry = ttk.Entry(opt_frame, textvariable=self.output_dir_var)
        out_entry.grid(row=0, column=1, sticky="ew", pady=3)
        btn_out = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_output)
        btn_out.grid(row=0, column=2, padx=(6, 4), pady=3)
        btn_out_clr = ttk.Button(opt_frame, text="Reset", command=lambda: self.output_dir_var.set(""))
        btn_out_clr.grid(row=0, column=3, pady=3)

        ttk.Label(opt_frame, text="QC cache folder (blank = _tracking_cache):").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=3)
        cache_entry = ttk.Entry(opt_frame, textvariable=self.cache_dir_var)
        cache_entry.grid(row=1, column=1, sticky="ew", pady=3)
        btn_cache = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_cache)
        btn_cache.grid(row=1, column=2, padx=(6, 4), pady=3)
        btn_cache_clr = ttk.Button(opt_frame, text="Reset", command=lambda: self.cache_dir_var.set(""))
        btn_cache_clr.grid(row=1, column=3, pady=3)

        chk_row = ttk.Frame(opt_frame)
        chk_row.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(6, 2))
        chk_video = ttk.Checkbutton(chk_row, text="Render verification video (*_tracked.mp4)", variable=self.render_video_var)
        chk_skip = ttk.Checkbutton(chk_row, text="Skip existing", variable=self.skip_existing_var)
        chk_cal = ttk.Checkbutton(chk_row, text="Calibrate only", variable=self.calibrate_only_var)
        chk_csv = ttk.Checkbutton(chk_row, text="Re-render from CSV", variable=self.from_csv_var)
        chk_video.pack(side=tk.LEFT, padx=(0, 12))
        chk_skip.pack(side=tk.LEFT, padx=(0, 12))
        chk_cal.pack(side=tk.LEFT, padx=(0, 12))
        chk_csv.pack(side=tk.LEFT)

        num_row = ttk.Frame(opt_frame)
        num_row.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 2))
        ttk.Label(num_row, text="Workers:").pack(side=tk.LEFT, padx=(0, 4))
        sp_workers = ttk.Spinbox(num_row, from_=1, to=max(2, os.cpu_count() or 8), textvariable=self.workers_var, width=5)
        sp_workers.pack(side=tk.LEFT, padx=(0, 16))
        ttk.Label(num_row, text="Video stride (4 = 125 Hz @ 50 fps):").pack(side=tk.LEFT, padx=(0, 4))
        sp_stride = ttk.Spinbox(num_row, from_=1, to=20, textvariable=self.stride_var, width=5)
        sp_stride.pack(side=tk.LEFT)

        log_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        log_frame.grid(row=2, column=0, sticky="nsew", pady=(0, 8))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, height=11, wrap=tk.WORD, state=tk.DISABLED, font=("Menlo", 10))
        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

        ctrl_frame = ttk.Frame(main_frame)
        ctrl_frame.grid(row=3, column=0, sticky="ew")
        ctrl_frame.columnconfigure(0, weight=1)

        self.progress = ttk.Progressbar(ctrl_frame, mode="indeterminate")
        self.progress.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 6))

        ttk.Label(ctrl_frame, textvariable=self.status_var).grid(row=1, column=0, sticky="w")
        self.run_btn = ttk.Button(ctrl_frame, text="Run Tracking", command=self.start_run)
        self.run_btn.grid(row=1, column=1, padx=(8, 6))
        self.stop_btn = ttk.Button(ctrl_frame, text="Stop", command=self.stop_run, state=tk.DISABLED)
        self.stop_btn.grid(row=1, column=2)

        self._lockable_widgets = [
            btn_add_files,
            btn_add_folder,
            btn_remove,
            btn_clear,
            out_entry,
            btn_out,
            btn_out_clr,
            cache_entry,
            btn_cache,
            btn_cache_clr,
            chk_video,
            chk_skip,
            chk_cal,
            chk_csv,
            sp_workers,
            sp_stride,
            self.run_btn,
        ]

    def _on_add_files(self) -> None:
        picked = self._filedialog.askopenfilenames(
            parent=self.root,
            title="Select zebrafish rheotaxis video(s)",
            initialdir=str(self.last_dir),
            filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv *.m4v"), ("All files", "*.*")],
        )
        paths = [Path(s) for s in _parse_splitlist(self.root, picked)]
        if paths:
            self.last_dir = paths[0].parent
            self.add_paths(discover_videos(paths))

    def _on_add_folder(self) -> None:
        picked = self._filedialog.askdirectory(parent=self.root, title="Select folder containing videos", initialdir=str(self.last_dir))
        if picked:
            p = Path(picked)
            self.last_dir = p
            self.add_paths(discover_videos([p]))

    def _on_browse_output(self) -> None:
        picked = self._filedialog.askdirectory(parent=self.root, title="Select output folder", initialdir=str(self.last_dir))
        if picked:
            self.output_dir_var.set(str(Path(picked)))

    def _on_browse_cache(self) -> None:
        picked = self._filedialog.askdirectory(parent=self.root, title="Select QC cache folder", initialdir=str(self.last_dir))
        if picked:
            self.cache_dir_var.set(str(Path(picked)))

    def add_paths(self, paths: Sequence[Path]) -> int:
        added = 0
        for p in paths:
            rp = p.resolve()
            if rp not in self._seen_paths:
                self._seen_paths.add(rp)
                self.video_paths.append(rp)
                self.listbox.insert(self._tk.END, str(rp))
                added += 1
        self.count_var.set(f"{len(self.video_paths)} video(s) selected")
        return added

    def remove_selected(self) -> None:
        sel = list(self.listbox.curselection())
        for idx in reversed(sel):
            rp = self.video_paths.pop(idx)
            self._seen_paths.discard(rp)
            self.listbox.delete(idx)
        self.count_var.set(f"{len(self.video_paths)} video(s) selected")

    def clear_videos(self) -> None:
        self.video_paths.clear()
        self._seen_paths.clear()
        self.listbox.delete(0, self._tk.END)
        self.count_var.set("0 video(s) selected")

    def build_command(self) -> List[str]:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--no-gui"]
        for vp in self.video_paths:
            cmd.append(str(vp))
        out_dir = self.output_dir_var.get().strip()
        if out_dir:
            cmd.extend(["--output-dir", out_dir])
        cache_dir = self.cache_dir_var.get().strip()
        if cache_dir:
            cmd.extend(["--cache-dir", cache_dir])
        if not self.render_video_var.get():
            cmd.append("--no-video")
        if self.skip_existing_var.get():
            cmd.append("--skip-existing")
        if self.calibrate_only_var.get():
            cmd.append("--calibrate-only")
        if self.from_csv_var.get():
            cmd.append("--from-csv")
        workers = max(1, int(self.workers_var.get() or "1"))
        cmd.extend(["--workers", str(workers)])
        stride = max(1, int(self.stride_var.get() or "4"))
        cmd.extend(["--video-stride", str(stride)])
        return cmd

    def _set_running_state(self, running: bool) -> None:
        state = self._tk.DISABLED if running else self._tk.NORMAL
        for w in self._lockable_widgets:
            w.configure(state=state)
        self.stop_btn.configure(state=self._tk.NORMAL if running else self._tk.DISABLED)
        if running:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state=self._tk.NORMAL)
        self.log_text.insert(self._tk.END, msg)
        self.log_text.see(self._tk.END)
        self.log_text.configure(state=self._tk.DISABLED)

    def start_run(self) -> None:
        if not self.video_paths:
            self._messagebox.showwarning("No videos", "Please add at least one video or folder.", parent=self.root)
            return
        cmd = self.build_command()
        self._user_stopped = False
        self._set_running_state(True)
        self.status_var.set("Running tracking...")
        self._append_log(f"$ {' '.join(cmd)}\n")

        def _worker() -> None:
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert self._proc.stdout is not None
                for line in self._proc.stdout:
                    self._queue.put(("log", line))
                rc = self._proc.wait()
                self._queue.put(("done", rc))
            except Exception as exc:
                self._queue.put(("log", f"[error] {exc}\n"))
                self._queue.put(("done", 1))

        threading.Thread(target=_worker, daemon=True).start()
        self._poll_job = self.root.after(100, self._poll_queue)

    def _poll_queue(self) -> None:
        while not self._queue.empty():
            kind, payload = self._queue.get_nowait()
            if kind == "log":
                self._append_log(str(payload))
            elif kind == "done":
                self._proc = None
                self._set_running_state(False)
                if self._user_stopped:
                    self.status_var.set("Stopped by user.")
                elif payload == 0:
                    self.status_var.set("Completed successfully.")
                else:
                    self.status_var.set(f"Finished with exit code {payload}.")
                return
        if not self._closing:
            self._poll_job = self.root.after(100, self._poll_queue)

    def stop_run(self) -> None:
        self._user_stopped = True
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self.status_var.set("Stopping...")

    def on_close(self) -> None:
        self._closing = True
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except Exception:
                pass
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self.root.destroy()


def launch_gui(initial_args: Optional[argparse.Namespace] = None) -> int:
    import tkinter as tk

    root = tk.Tk()
    root.title("Zebrafish Rheotaxis Tracker")
    root.geometry("880x640")
    gui = ZfishRheotaxisTrackerGUI(root, initial_args)
    root.protocol("WM_DELETE_WINDOW", gui.on_close)
    root.mainloop()
    return 0


def _worker_entry(kwargs: Dict[str, Any]) -> Tuple[str, Optional[str], Optional[str]]:
    _install_sigterm_handler()
    vp = Path(kwargs["video_path"])
    try:
        out_p = process_single_video(**kwargs)
        return str(vp), str(out_p), None
    except Exception as exc:
        import traceback
        return str(vp), None, f"{exc}\n{traceback.format_exc()}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    _install_sigterm_handler()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.gui or (not args.inputs and not args.no_gui):
        return launch_gui(args)

    if not args.inputs:
        parser.print_help()
        return 1

    videos = discover_videos(args.inputs)
    if not videos:
        print("No matching videos found.", file=sys.stderr)
        return 1

    print(f"Discovered {len(videos)} video(s):")
    for v in videos:
        print(f"  - {v}")

    workers = max(1, min(int(args.workers), len(videos)))
    if workers == 1:
        for v in videos:
            print(f"\n>>> Processing: {v}")
            process_single_video(
                video_path=v,
                output_dir=args.output_dir,
                cache_dir=args.cache_dir,
                no_video=args.no_video,
                calibrate_only=args.calibrate_only,
                from_csv=args.from_csv,
                skip_existing=args.skip_existing,
                video_stride=max(1, int(args.video_stride)),
                video_fps=float(args.video_fps),
                inspect_stages=args.inspect_stages,
            )
    else:
        print(f"Processing {len(videos)} videos across {workers} workers...")
        jobs = [
            {
                "video_path": v,
                "output_dir": args.output_dir,
                "cache_dir": args.cache_dir,
                "no_video": args.no_video,
                "calibrate_only": args.calibrate_only,
                "from_csv": args.from_csv,
                "skip_existing": args.skip_existing,
                "video_stride": max(1, int(args.video_stride)),
                "video_fps": float(args.video_fps),
                "inspect_stages": args.inspect_stages,
            }
            for v in videos
        ]
        ctx = mp.get_context("spawn")
        errors: List[str] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            fut_map = {ex.submit(_worker_entry, j): j["video_path"] for j in jobs}
            for fut in as_completed(fut_map):
                vp_s, out_s, err_s = fut.result()
                if err_s:
                    errors.append(f"{vp_s}: {err_s}")
                    print(f"[ERROR] {vp_s}:\n{err_s}", file=sys.stderr)
                else:
                    print(f"[{Path(vp_s).stem}] Worker finished -> {out_s}")
        if errors:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
