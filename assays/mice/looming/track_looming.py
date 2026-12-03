"""Standalone local CPU tracker for the Looming-Evoked Escape assay.

Auto-calibrates 3D camera intrinsics, radial distortion, 3D pose, translucent
shelter dome, and stimulus-monitoring mirror directly from each video (no
hardcoded pixel coordinates, no LLM/API calls at runtime).

Physical arena defaults:
- Rectangular Perspex arena: 60 cm (X, left->right) x 20 cm (Y, bottom->top),
  origin (0, 0) at the lower-left interior floor corner.
- Left threat zone (X in [0, 25] cm).
- Right safe zone with translucent red dome shelter.
- Overhead monitor looming stimulus reflected in a small mirror outside the
  lower arena border.

Usage:
  python track_looming.py                          # opens GUI video selector
  python track_looming.py --gui                    # explicitly opens GUI
  python track_looming.py path/to/video.mp4
  python track_looming.py path/to/folder --workers 3 --skip-existing

Outputs (beside each input video, or inside --output-dir):
  - <stem>_tracked.csv            Per-frame position, shelter distance, heading, speed, stimulus
  - <stem>_tracked.mp4            Above-below raw video + distortion-corrected schematic & HUD
  - _tracking_cache/
      <stem>_cal_overlay.png      Auto-calibrated floor grid, shelter & mirror overlay
      <stem>_spotcheck.png        4x3 dual-panel visual audit grid (phases, walls, shelter, jumps)
      <stem>_trace_qc.png         Full-session position, speed, shelter distance, heading & mirror trace
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import savgol_filter


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

ARENA_W_CM = 60.0
ARENA_H_CM = 20.0
MOUSE_Z_CM = 1.5
THREAT_X_MAX_CM = 25.0
TOP_K = 4
ST_OCC = TOP_K

# Reusable morphological kernels
K_3_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K_5_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K_7_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K_11_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
K_15_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


@dataclass
class CalibrationData:
    """Auto-calibrated 3D camera, floor LUTs, shelter, and mirror ROI."""

    width: int
    height: int
    fps: float
    n_frames: int
    params: np.ndarray                 # [f, cx, cy, k1, k2, pitch_x, tilt_y, roll_z, cam_x, cam_y, cam_z]
    lut_floor: np.ndarray              # (H, W, 2) world cm at Z=0
    lut_mouse: np.ndarray              # (H, W, 2) world cm at Z=MOUSE_Z_CM
    valid_floor_mask: np.ndarray       # bool (H, W)
    inner_floor_mask: np.ndarray       # bool (H, W)
    shelter_img_mask: np.ndarray       # bool (H, W)
    mirror_bbox: Tuple[int, int, int, int]  # (mx0, my0, mx1, my1)
    mirror_roi: Tuple[int, int, int, int]   # (ix0, iy0, ix1, iy1)
    shelter_x_cm: float
    shelter_y_cm: float
    shelter_r_cm: float
    rmse_px: float
    left_pts: np.ndarray
    right_pts: np.ndarray
    top_pts: np.ndarray
    bot_pts: np.ndarray


@dataclass
class Pass1Data:
    """Per-frame extracted mouse candidates, heading cues, and mirror Blue trace."""

    n_frames: int
    mirror_b: np.ndarray         # (N,) float32
    cand_x: np.ndarray           # (N, TOP_K) float32
    cand_y: np.ndarray           # (N, TOP_K) float32
    cand_q: np.ndarray           # (N, TOP_K) float32
    cand_axis: np.ndarray        # (N, TOP_K) float32 in [0, pi)
    cand_ecc: np.ndarray         # (N, TOP_K) float32 in [0, 1]
    cand_tail_rad: np.ndarray    # (N, TOP_K) float32
    cand_tail_conf: np.ndarray   # (N, TOP_K) float32 in [0, 1]
    cand_head_rad: np.ndarray    # (N, TOP_K) float32
    cand_head_conf: np.ndarray   # (N, TOP_K) float32 in [0, 1]
    cand_in_shelter: np.ndarray  # (N, TOP_K) bool
    cand_n: np.ndarray           # (N,) int16


# =============================================================================
# File Discovery & Geometry Helpers
# =============================================================================

def _is_raw_video(p: Path) -> bool:
    if not p.is_file():
        return False
    if p.name.startswith(".") or p.name.startswith("._"):
        return False
    if p.suffix.lower() not in VIDEO_EXTS:
        return False
    if "_tracked" in p.stem.lower():
        return False
    if any(part == "_tracking_cache" for part in p.parts):
        return False
    return True


def discover_videos(inputs: Sequence[str]) -> List[Path]:
    """Discover raw input videos from files or folders, skipping tracked outputs and caches."""
    found: List[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp in seen or not _is_raw_video(rp):
            return
        seen.add(rp)
        found.append(rp)

    for raw in inputs:
        p = Path(raw).expanduser()
        if p.is_file():
            _add(p)
        elif p.is_dir():
            direct = sorted(c for c in p.iterdir() if _is_raw_video(c))
            if direct:
                for c in direct:
                    _add(c)
            else:
                for root, dirnames, filenames in os.walk(p):
                    dirnames[:] = sorted(
                        d for d in dirnames if not d.startswith(".") and d != "_tracking_cache"
                    )
                    for fname in sorted(filenames):
                        _add(Path(root) / fname)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")

    if not found:
        raise FileNotFoundError(f"No valid input videos found in: {list(inputs)}")
    return found


def wrap_rad_pm_pi(angle_rad: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians into (-pi, pi]."""
    res = (np.asarray(angle_rad, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi
    if np.ndim(res) == 0:
        val = float(res)
        return np.pi if val <= -np.pi else val
    res[res <= -np.pi] = np.pi
    return res


def wrap_deg_pm180(angle_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in degrees into (-180, 180]."""
    res = (np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0
    if np.ndim(res) == 0:
        val = float(res)
        return 180.0 if val <= -180.0 else val
    res[res <= -180.0] = 180.0
    return res


def euler_to_R(pitch_x: float, tilt_y: float, roll_z: float) -> np.ndarray:
    """Build world-to-camera rotation matrix R = Rz(roll_z) @ Ry(tilt_y) @ Rx(pi + pitch_x)."""
    cx, sx = math.cos(math.pi + pitch_x), math.sin(math.pi + pitch_x)
    cy, sy = math.cos(tilt_y), math.sin(tilt_y)
    cz, sz = math.cos(roll_z), math.sin(roll_z)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def project_world_to_img(world_xy: np.ndarray, p: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
    """Project (N, 2) world coordinates at height z_plane (cm) into distorted image pixels."""
    f, cx, cy, k1, k2, pitch_x, tilt_y, roll_z, cam_x, cam_y, cam_z = p
    k_mat = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    r_mat = euler_to_R(float(pitch_x), float(tilt_y), float(roll_z))
    rvec, _ = cv2.Rodrigues(r_mat)
    tvec = -r_mat @ np.array([cam_x, cam_y, cam_z], dtype=np.float64)
    obj = np.column_stack([world_xy, np.full(len(world_xy), z_plane, dtype=np.float64)])
    img, _ = cv2.projectPoints(obj, rvec, tvec, k_mat, dist)
    return img.reshape(-1, 2)


def unproject_img_to_world(pts: np.ndarray, p: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
    """Unproject (N, 2) distorted image pixels onto horizontal plane Z = z_plane (cm)."""
    f, cx, cy, k1, k2, pitch_x, tilt_y, roll_z, cam_x, cam_y, cam_z = p
    k_mat = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    r_mat = euler_to_R(float(pitch_x), float(tilt_y), float(roll_z))
    t = -r_mat @ np.array([cam_x, cam_y, cam_z], dtype=np.float64)
    und = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), k_mat, dist).reshape(-1, 2)
    rays = np.column_stack([und, np.ones(len(und), dtype=np.float64)])
    h_w2c = np.column_stack([r_mat[:, 0], r_mat[:, 1], t + z_plane * r_mat[:, 2]])
    h_c2w = np.linalg.inv(h_w2c)
    w = (h_c2w @ rays.T).T
    return w[:, :2] / w[:, 2:3]


def lookup_world_bilinear(lut: np.ndarray, cx: float, cy: float) -> Tuple[float, float]:
    """Bilinearly sample (H, W, 2) world coordinate LUT at sub-pixel image location."""
    h, w = lut.shape[:2]
    x = float(np.clip(cx, 0.0, w - 1.001))
    y = float(np.clip(cy, 0.0, h - 1.001))
    x0, y0 = int(x), int(y)
    dx, dy = x - x0, y - y0
    p00 = lut[y0, x0]
    p10 = lut[y0, x0 + 1]
    p01 = lut[y0 + 1, x0]
    p11 = lut[y0 + 1, x0 + 1]
    xy = (1.0 - dx) * (1.0 - dy) * p00 + dx * (1.0 - dy) * p10 + (1.0 - dx) * dy * p01 + dx * dy * p11
    return (
        float(np.clip(xy[0], 0.0, ARENA_W_CM)),
        float(np.clip(xy[1], 0.0, ARENA_H_CM)),
    )


# =============================================================================
# Step 1: p95 Background, Mirror Detection & 3D Arena Calibration
# =============================================================================

def extract_background_and_mirror(
    video_path: Path,
) -> Tuple[np.ndarray, int, int, float, int, Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Sample frames for clean p95 background and auto-detect the stimulus mirror ROI."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    n_sample = min(120, max(12, n_frames))
    sample_idxs = np.unique(np.linspace(0, max(0, n_frames - 1), n_sample, dtype=int))
    sampled: List[np.ndarray] = []
    for fi in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok and fr is not None:
            sampled.append(fr)
    cap.release()
    if len(sampled) < 8:
        raise RuntimeError(f"Too few readable frames ({len(sampled)}) in {video_path}")

    stack = np.stack(sampled, axis=0)
    bg_p95 = np.percentile(stack, 95, axis=0).astype(np.uint8)

    # Auto-detect mirror in bottom 25% of frame from Blue channel (broadband monitor vs red LEDs)
    bot_y0 = int(0.75 * height)
    bot_b = bg_p95[bot_y0:, :, 0].astype(np.float32)
    b_med = float(np.median(bot_b))
    b_p995 = float(np.percentile(bot_b, 99.5))
    thresh = b_med + 0.45 * max(b_p995 - b_med, 12.0)
    m_mask = (bot_b > thresh).astype(np.uint8) * 255
    m_mask = cv2.morphologyEx(m_mask, cv2.MORPH_CLOSE, K_5_ELL)
    m_mask = cv2.morphologyEx(m_mask, cv2.MORPH_OPEN, K_5_ELL)

    n_lab, _, stats, _ = cv2.connectedComponentsWithStats(m_mask)
    best_lab = -1
    best_area = 0
    for lab in range(1, n_lab):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= 1500 and area > best_area:
            best_area = area
            best_lab = lab
    if best_lab < 0:
        raise RuntimeError(f"Could not locate stimulus mirror in lower frame region of {video_path}")

    mx = int(stats[best_lab, cv2.CC_STAT_LEFT])
    my = bot_y0 + int(stats[best_lab, cv2.CC_STAT_TOP])
    mw = int(stats[best_lab, cv2.CC_STAT_WIDTH])
    mh = int(stats[best_lab, cv2.CC_STAT_HEIGHT])
    mirror_bbox = (mx, my, mx + mw, my + mh)

    ins_x = max(4, mw // 10)
    ins_y = max(4, mh // 10)
    ix0 = max(mx + 2, mx + ins_x)
    ix1 = min(mx + mw - 2, mx + mw - ins_x)
    iy0 = max(my + 2, my + ins_y)
    iy1 = min(my + mh - 2, my + mh - ins_y)
    if ix1 <= ix0 or iy1 <= iy0:
        ix0, iy0, ix1, iy1 = mx, my, mx + mw, my + mh
    mirror_roi = (ix0, iy0, ix1, iy1)

    return bg_p95, width, height, fps, n_frames, mirror_bbox, mirror_roi


def _refine_grad_peak(arr: np.ndarray, lo: int, hi: int, sign: int) -> Tuple[float, float]:
    """Parabolic sub-pixel peak localization along a 1D derivative profile."""
    lo_c = max(0, int(lo))
    hi_c = min(len(arr), int(hi))
    if hi_c <= lo_c + 2:
        return float(lo_c), 0.0
    sub = arr[lo_c:hi_c] * sign
    k = int(np.argmax(sub))
    idx = float(lo_c + k)
    val = float(sub[k])
    if 0 < k < len(sub) - 1:
        y0, y1, y2 = float(sub[k - 1]), float(sub[k]), float(sub[k + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-6:
            idx += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return idx, val


def _reject_quad_outliers(pts: np.ndarray, dep_axis: int) -> np.ndarray:
    """Reject boundary points deviating > 3 * MAD from a robust soft_l1 quadratic fit."""
    if len(pts) < 8:
        return pts
    indep = pts[:, 1 - dep_axis]
    dep = pts[:, dep_axis]
    mid = 0.5 * (float(indep.min()) + float(indep.max()))
    half_span = max(1.0, 0.5 * (float(indep.max()) - float(indep.min())))
    u = (indep - mid) / half_span
    c_init = np.polyfit(u, dep, 2)
    fit = least_squares(
        lambda c: c[0] * u ** 2 + c[1] * u + c[2] - dep,
        c_init,
        loss="soft_l1",
        f_scale=1.0,
    )
    pred = fit.x[0] * u ** 2 + fit.x[1] * u + fit.x[2]
    resid = np.abs(dep - pred)
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med))) * 1.4826
    thresh = max(2.2, 3.0 * max(mad, 0.25))
    keep = resid <= thresh
    return pts[keep] if keep.sum() >= 8 else pts


def calibrate_arena(
    bg_p95: np.ndarray,
    width: int,
    height: int,
    fps: float,
    n_frames: int,
    mirror_bbox: Tuple[int, int, int, int],
    mirror_roi: Tuple[int, int, int, int],
) -> CalibrationData:
    """Calibrate 3D pinhole + radial distortion, interior floor mask, shelter, and Petri dish."""
    r_img = bg_p95[:, :, 2].astype(np.float32)
    gx = cv2.Sobel(r_img, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(r_img, cv2.CV_32F, 0, 1, ksize=5)

    mx0, _, mx1, _ = mirror_bbox
    x_skip0, x_skip1 = mx0 - 15, mx1 + 15

    top_raw, bot_raw = [], []
    y_t_lo, y_t_hi = int(0.08 * height), int(0.36 * height)
    y_b_lo, y_b_hi = int(0.74 * height), height - 8
    x_lo = max(20, int(0.045 * width))
    x_hi = min(width - 20, int(0.955 * width))

    for x in range(x_lo, x_hi, 8):
        ty, tv = _refine_grad_peak(gy[:, x], y_t_lo, y_t_hi, +1)
        if tv > 60.0:
            top_raw.append((float(x), ty))
        if not (x_skip0 <= x <= x_skip1):
            by, bv = _refine_grad_peak(gy[:, x], y_b_lo, y_b_hi, -1)
            if bv > 60.0:
                bot_raw.append((float(x), by))

    top_pts_all = _reject_quad_outliers(np.array(top_raw, dtype=np.float64), dep_axis=1)
    bot_pts_all = _reject_quad_outliers(np.array(bot_raw, dtype=np.float64), dep_axis=1)

    # Left boundary
    top_left_sel = top_pts_all[top_pts_all[:, 0] < 0.18 * width]
    bot_left_sel = bot_pts_all[bot_pts_all[:, 0] < 0.18 * width]
    y_l_lo = int(np.percentile(top_left_sel[:, 1], 80)) + 25 if len(top_left_sel) else int(0.30 * height)
    y_l_hi = int(np.percentile(bot_left_sel[:, 1], 20)) - 25 if len(bot_left_sel) else int(0.78 * height)
    left_raw = []
    for y in range(y_l_lo, y_l_hi, 6):
        lx, lv = _refine_grad_peak(gx[y, :], 3, int(0.12 * width), +1)
        if lv > 60.0:
            left_raw.append((lx, float(y)))
    left_pts = _reject_quad_outliers(np.array(left_raw, dtype=np.float64), dep_axis=0)

    # Right boundary (clear floor rows avoiding shelter)
    floor_p90 = float(np.percentile(r_img[int(0.25 * height):int(0.80 * height), int(0.25 * width):int(0.75 * width)], 90))
    top_right_sel = top_pts_all[top_pts_all[:, 0] > 0.80 * width]
    bot_right_sel = bot_pts_all[bot_pts_all[:, 0] > 0.80 * width]
    y_r_lo = int(np.percentile(top_right_sel[:, 1], 20)) + 15 if len(top_right_sel) else int(0.20 * height)
    y_r_hi = int(np.percentile(bot_right_sel[:, 1], 80)) - 15 if len(bot_right_sel) else int(0.92 * height)

    rx_probe0, rx_probe1 = max(0, width - 95), max(1, width - 60)
    r_rows = [y for y in range(y_r_lo, y_r_hi, 6) if r_img[y, rx_probe0:rx_probe1].mean() > 0.50 * floor_p90]
    if len(r_rows) < 12:
        r_rows = [y for y in range(y_r_lo, y_r_hi, 6) if r_img[y, rx_probe0:rx_probe1].mean() > 0.40 * floor_p90]
    right_raw = []
    for y in r_rows:
        rx_y, rv_y = _refine_grad_peak(gx[y, :], max(0, width - 48), width - 3, -1)
        if rv_y > 15.0:
            right_raw.append((rx_y, float(y)))
    if len(right_raw) < 12:
        right_raw = []
        for y in r_rows:
            rx_y, rv_y = _refine_grad_peak(gx[y, :], int(0.85 * width), width - 3, -1)
            if rv_y > 12.0:
                right_raw.append((rx_y, float(y)))
    right_pts = _reject_quad_outliers(np.array(right_raw, dtype=np.float64), dep_axis=0)

    if min(len(left_pts), len(right_pts), len(top_pts_all), len(bot_pts_all)) < 10:
        raise RuntimeError(
            f"Insufficient arena boundary points: L={len(left_pts)}, R={len(right_pts)}, "
            f"T={len(top_pts_all)}, B={len(bot_pts_all)}"
        )

    def eval_residuals(
        p: np.ndarray, l_pts: np.ndarray, r_pts: np.ndarray, t_pts: np.ndarray, b_pts: np.ndarray
    ) -> np.ndarray:
        w_l = unproject_img_to_world(l_pts, p, 0.0)
        w_r = unproject_img_to_world(r_pts, p, 0.0)
        w_t = unproject_img_to_world(t_pts, p, 0.0)
        w_b = unproject_img_to_world(b_pts, p, 0.0)
        p_l = project_world_to_img(np.column_stack([np.zeros(len(w_l)), w_l[:, 1]]), p) - l_pts
        p_r = project_world_to_img(np.column_stack([np.full(len(w_r), ARENA_W_CM), w_r[:, 1]]), p) - r_pts
        p_t = project_world_to_img(np.column_stack([w_t[:, 0], np.full(len(w_t), ARENA_H_CM)]), p) - t_pts
        p_b = project_world_to_img(np.column_stack([w_b[:, 0], np.zeros(len(w_b))]), p) - b_pts
        return np.concatenate([p_l.ravel(), p_r.ravel(), p_t.ravel(), p_b.ravel()])

    lo = np.array([650.0, width * 0.5 - 120.0, height * 0.5 - 100.0, -0.45, -0.25, -0.45, -1.1, -0.25, -30.0, -20.0, 25.0])
    hi = np.array([1650.0, width * 0.5 + 120.0, height * 0.5 + 100.0, 0.25, 0.25, 0.45, 1.1, 0.25, 95.0, 40.0, 95.0])

    best_res = None
    for tilt0, camx0 in ((-0.45, 55.0), (0.0, 30.0), (0.45, 5.0)):
        p0 = np.array([980.0, width * 0.5, height * 0.5, -0.05, 0.0, 0.0, tilt0, 0.0, camx0, 10.0, 48.0])
        res = least_squares(
            eval_residuals, p0, args=(left_pts, right_pts, top_pts_all, bot_pts_all),
            method="trf", bounds=(lo, hi), loss="soft_l1", f_scale=1.5,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    p = best_res.x
    err1 = eval_residuals(p, left_pts, right_pts, top_pts_all, bot_pts_all).reshape(-1, 2)
    d1 = np.linalg.norm(err1, axis=1)
    n_l, n_r, n_t = len(left_pts), len(right_pts), len(top_pts_all)
    k_l = d1[:n_l] <= 3.5
    k_r = d1[n_l : n_l + n_r] <= 3.5
    k_t = d1[n_l + n_r : n_l + n_r + n_t] <= 3.5
    k_b = d1[n_l + n_r + n_t :] <= 3.5

    top_pts = top_pts_all
    bot_pts = bot_pts_all
    if k_l.sum() >= 15 and k_r.sum() >= 8 and k_t.sum() >= 40 and k_b.sum() >= 40:
        left_pts = left_pts[k_l]
        right_pts = right_pts[k_r]
        top_pts = top_pts_all[k_t]
        bot_pts = bot_pts_all[k_b]
        res2 = least_squares(
            eval_residuals, p, args=(left_pts, right_pts, top_pts, bot_pts),
            method="trf", bounds=(lo, hi), loss="soft_l1", f_scale=1.0,
        )
        p = res2.x

    err2 = eval_residuals(p, left_pts, right_pts, top_pts, bot_pts).reshape(-1, 2)
    dists = np.linalg.norm(err2, axis=1)
    rmse_px = float(np.sqrt(np.mean(dists ** 2)))
    print(
        f"[Calib/Geom] L={len(left_pts)}, R={len(right_pts)}, T={len(top_pts)}/{len(top_pts_all)}, "
        f"B={len(bot_pts)}/{len(bot_pts_all)} | f={p[0]:.1f} k1={p[3]:+.3f} tilt={math.degrees(p[6]):+.1f}deg "
        f"cam=({p[8]:.1f},{p[9]:.1f},{p[10]:.1f})cm | RMSE={rmse_px:.3f}px (med={np.median(dists):.3f}px)"
    )
    if rmse_px >= 2.5:
        raise RuntimeError(f"Calibration RMSE too high: {rmse_px:.3f} px >= 2.5 px")

    yy, xx = np.mgrid[0:height, 0:width]
    pix = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
    lut_floor = unproject_img_to_world(pix, p, z_plane=0.0).reshape(height, width, 2).astype(np.float32)
    lut_mouse = unproject_img_to_world(pix, p, z_plane=MOUSE_Z_CM).reshape(height, width, 2).astype(np.float32)

    valid_floor = (
        (lut_floor[:, :, 0] >= 0.0)
        & (lut_floor[:, :, 0] <= ARENA_W_CM)
        & (lut_floor[:, :, 1] >= 0.0)
        & (lut_floor[:, :, 1] <= ARENA_H_CM)
    )

    # Intersect with smooth empirical top/bottom seam envelope to prevent reflections across any physical wall bow
    x_cols = np.arange(width, dtype=np.float64)
    proj_top = project_world_to_img(np.column_stack([np.linspace(0.0, ARENA_W_CM, 240), np.full(240, ARENA_H_CM)]), p, 0.0)
    proj_bot = project_world_to_img(np.column_stack([np.linspace(0.0, ARENA_W_CM, 240), np.zeros(240)]), p, 0.0)
    top_proj_y = np.interp(x_cols, proj_top[:, 0], proj_top[:, 1])
    bot_proj_y = np.interp(x_cols, proj_bot[:, 0], proj_bot[:, 1])

    top_ord = top_pts_all[np.argsort(top_pts_all[:, 0])]
    bot_ord = bot_pts_all[np.argsort(bot_pts_all[:, 0])]
    # Median filter raw seams across 5-pt windows to preserve real gentle wall bow while rejecting outliers
    t_med_y = pd.Series(top_ord[:, 1]).rolling(5, center=True, min_periods=1).median().to_numpy()
    b_med_y = pd.Series(bot_ord[:, 1]).rolling(5, center=True, min_periods=1).median().to_numpy()
    top_emp_y = np.interp(x_cols, top_ord[:, 0], t_med_y)
    bot_emp_y = np.interp(x_cols, bot_ord[:, 0], b_med_y)
    top_env = np.clip(top_emp_y, top_proj_y - 14.0, top_proj_y + 14.0)
    bot_env = np.clip(bot_emp_y, bot_proj_y - 14.0, bot_proj_y + 14.0)
    valid_floor &= (yy >= (top_env[None, :] + 2.0)) & (yy <= (bot_env[None, :] - 2.0))

    inner_floor = (
        valid_floor
        & (lut_floor[:, :, 0] >= 2.0)
        & (lut_floor[:, :, 0] <= ARENA_W_CM - 2.0)
        & (lut_floor[:, :, 1] >= 1.5)
        & (lut_floor[:, :, 1] <= ARENA_H_CM - 1.5)
    )

    # Undistorted 600x200 floor warp (10 px/cm) for shelter & Petri dish auto-detection
    uw, uh = 600, 200
    gx_w, gy_w = np.meshgrid(np.linspace(0.0, ARENA_W_CM, uw), np.linspace(ARENA_H_CM, 0.0, uh))
    src_px = project_world_to_img(np.column_stack([gx_w.ravel(), gy_w.ravel()]), p, 0.0).reshape(uh, uw, 2).astype(np.float32)
    warped = cv2.remap(bg_p95, src_px[:, :, 0], src_px[:, :, 1], cv2.INTER_LINEAR)
    w_r = warped[:, :, 2].astype(np.float32)

    col_p92 = np.percentile(w_r, 92, axis=0)
    col_p92 = cv2.GaussianBlur(col_p92.reshape(1, -1), (51, 1), 0).ravel()
    sh_diff = col_p92[None, :] - w_r
    sh_mask = (sh_diff > 22.0).astype(np.uint8) * 255
    sh_mask[:4, :] = 0
    sh_mask[-4:, :] = 0
    sh_mask[:, :4] = 0
    sh_mask[:, -4:] = 0
    sh_mask = cv2.morphologyEx(sh_mask, cv2.MORPH_CLOSE, K_15_ELL)
    sh_mask = cv2.morphologyEx(sh_mask, cv2.MORPH_OPEN, K_15_ELL)
    n_sl, _, sl_st, sl_cen = cv2.connectedComponentsWithStats(sh_mask)
    best_sh = -1
    best_area = 0
    for lab in range(1, n_sl):
        area = int(sl_st[lab, cv2.CC_STAT_AREA])
        if 4000 <= area <= 26000 and area > best_area:
            best_area = area
            best_sh = lab

    if best_sh > 0:
        shelter_x_cm = float(sl_cen[best_sh][0]) / 10.0
        shelter_y_cm = ARENA_H_CM - float(sl_cen[best_sh][1]) / 10.0
        shelter_r_cm = float(np.sqrt(best_area / np.pi)) / 10.0
    else:
        shelter_x_cm, shelter_y_cm, shelter_r_cm = 52.0, 10.0, 6.0

    shelter_img_mask = valid_floor & (
        np.hypot(lut_floor[:, :, 0] - shelter_x_cm, lut_floor[:, :, 1] - shelter_y_cm) <= (shelter_r_cm + 2.0)
    )

    print(
        f"[Calib/Arena] Shelter=({shelter_x_cm:.1f}, {shelter_y_cm:.1f}) r={shelter_r_cm:.1f}cm | "
        f"MirrorROI={mirror_roi}"
    )

    return CalibrationData(
        width=width,
        height=height,
        fps=fps,
        n_frames=n_frames,
        params=p,
        lut_floor=lut_floor,
        lut_mouse=lut_mouse,
        valid_floor_mask=valid_floor,
        inner_floor_mask=inner_floor,
        shelter_img_mask=shelter_img_mask,
        mirror_bbox=mirror_bbox,
        mirror_roi=mirror_roi,
        shelter_x_cm=shelter_x_cm,
        shelter_y_cm=shelter_y_cm,
        shelter_r_cm=shelter_r_cm,
        rmse_px=rmse_px,
        left_pts=left_pts,
        right_pts=right_pts,
        top_pts=top_pts,
        bot_pts=bot_pts,
    )


def save_calib_overlay(bg_p95: np.ndarray, calib: CalibrationData, out_path: Path) -> None:
    """Save calibration overlay (top: distorted grid + landmarks, bottom: undistorted 60x20 cm warp)."""
    overlay = bg_p95.copy()
    for val in range(0, int(ARENA_W_CM) + 1, 5):
        s = np.linspace(0.0, ARENA_H_CM, 40)
        c = np.full_like(s, float(val))
        col = (0, 255, 0) if val in (0, 60) else ((255, 180, 0) if val == 25 else (0, 210, 255))
        th = 2 if val in (0, 25, 60) else 1
        pts_v = project_world_to_img(np.column_stack([c, s]), calib.params).astype(np.int32)
        cv2.polylines(overlay, [pts_v], False, col, th, cv2.LINE_AA)
    for val in range(0, int(ARENA_H_CM) + 1, 5):
        s = np.linspace(0.0, ARENA_W_CM, 80)
        c = np.full_like(s, float(val))
        col = (0, 255, 0) if val in (0, 20) else (0, 210, 255)
        th = 2 if val in (0, 20) else 1
        pts_h = project_world_to_img(np.column_stack([s, c]), calib.params).astype(np.int32)
        cv2.polylines(overlay, [pts_h], False, col, th, cv2.LINE_AA)

    for arr in (calib.left_pts, calib.right_pts, calib.top_pts, calib.bot_pts):
        for x, y in arr[::2]:
            cv2.circle(overlay, (int(round(x)), int(round(y))), 2, (255, 0, 255), -1)

    th_a = np.linspace(0.0, 2.0 * np.pi, 100)
    sh_xy = np.column_stack([
        np.clip(calib.shelter_x_cm + calib.shelter_r_cm * np.cos(th_a), 0.0, ARENA_W_CM),
        np.clip(calib.shelter_y_cm + calib.shelter_r_cm * np.sin(th_a), 0.0, ARENA_H_CM),
    ])
    sh_img = project_world_to_img(sh_xy, calib.params).astype(np.int32)
    cv2.polylines(overlay, [sh_img], True, (255, 255, 0), 2, cv2.LINE_AA)

    mx0, my0, mx1, my1 = calib.mirror_bbox
    ix0, iy0, ix1, iy1 = calib.mirror_roi
    cv2.rectangle(overlay, (mx0, my0), (mx1, my1), (255, 200, 0), 2)
    cv2.rectangle(overlay, (ix0, iy0), (ix1, iy1), (0, 255, 255), 1)

    # Bottom panel: undistorted 900x300 warp (15 px/cm), padded to match overlay width (1280)
    uw, uh = 900, 300
    gx, gy = np.meshgrid(np.linspace(0.0, ARENA_W_CM, uw), np.linspace(ARENA_H_CM, 0.0, uh))
    src_px = project_world_to_img(np.column_stack([gx.ravel(), gy.ravel()]), calib.params, 0.0).reshape(uh, uw, 2).astype(np.float32)
    warped = cv2.remap(bg_p95, src_px[:, :, 0], src_px[:, :, 1], cv2.INTER_LINEAR)
    px_per_cm = uw / ARENA_W_CM
    for cm in range(10, int(ARENA_W_CM), 10):
        px = int(round(cm * px_per_cm))
        cv2.line(warped, (px, 0), (px, uh - 1), (0, 210, 255), 1)
    for cm in range(5, int(ARENA_H_CM), 5):
        py = int(round((ARENA_H_CM - cm) * px_per_cm))
        cv2.line(warped, (0, py), (uw - 1, py), (0, 210, 255), 1)
    tx_px = int(round(THREAT_X_MAX_CM * px_per_cm))
    cv2.line(warped, (tx_px, 0), (tx_px, uh - 1), (255, 180, 0), 2)
    cv2.circle(
        warped,
        (int(round(calib.shelter_x_cm * px_per_cm)), int(round((ARENA_H_CM - calib.shelter_y_cm) * px_per_cm))),
        int(round(calib.shelter_r_cm * px_per_cm)),
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    bot_band = np.full((340, calib.width, 3), (22, 24, 28), dtype=np.uint8)
    x_off = (calib.width - uw) // 2
    bot_band[28 : 28 + uh, x_off : x_off + uw] = warped
    cv2.putText(
        overlay,
        f"RMSE={calib.rmse_px:.3f}px  f={calib.params[0]:.0f}px  cam=({calib.params[8]:.1f},{calib.params[9]:.1f},{calib.params[10]:.1f})cm",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        bot_band,
        f"Undistorted 60x20 cm Floor (Z=0) | Threat X<=25cm | Shelter=({calib.shelter_x_cm:.1f},{calib.shelter_y_cm:.1f})cm r={calib.shelter_r_cm:.1f}cm",
        (x_off, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 140),
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([overlay, bot_band]))
    print(f"[Calib] Saved verification overlay: {out_path}")


# =============================================================================
# Step 2: Pass 1 Candidate Extraction + Heading Features + Mirror Readout
# =============================================================================

def pass1_extract(video_path: Path, bg_p95: np.ndarray, calib: CalibrationData) -> Pass1Data:
    """Sequential single-pass extraction of mirror Blue signal, torso blobs, and heading cues."""
    t0 = time.perf_counter()
    h, w = calib.height, calib.width
    n_frames = calib.n_frames

    ys_f, xs_f = np.where(calib.valid_floor_mask)
    y0 = max(0, int(ys_f.min()) - 2)
    y1 = min(h, int(ys_f.max()) + 3)
    x0 = max(0, int(xs_f.min()) - 2)
    x1 = min(w, int(xs_f.max()) + 3)

    valid_roi = calib.valid_floor_mask[y0:y1, x0:x1]
    shelter_roi = calib.shelter_img_mask[y0:y1, x0:x1]
    bg_r_roi = bg_p95[y0:y1, x0:x1, 2]

    # Strided clear-floor samples (outside shelter) for fast per-frame illumination gain
    clear_mask = calib.inner_floor_mask & (~calib.shelter_img_mask)
    sub_mask = clear_mask[y0:y1:4, x0:x1:4]
    in_ys_s, in_xs_s = np.where(sub_mask)
    in_ys = in_ys_s * 4 + y0
    in_xs = in_xs_s * 4 + x0
    ref_vals = bg_p95[in_ys, in_xs, 2]
    ref_p85 = float(np.percentile(ref_vals, 85)) if len(ref_vals) > 20 else 220.0
    p85_rank = 0.85 * len(in_ys)
    ramp = np.arange(256, dtype=np.float32)

    ix0, iy0, ix1, iy1 = calib.mirror_roi

    mirror_b = np.zeros(n_frames, dtype=np.float32)
    cand_x = np.full((n_frames, TOP_K), np.nan, dtype=np.float32)
    cand_y = np.full((n_frames, TOP_K), np.nan, dtype=np.float32)
    cand_q = np.full((n_frames, TOP_K), -1e9, dtype=np.float32)
    cand_axis = np.zeros((n_frames, TOP_K), dtype=np.float32)
    cand_ecc = np.zeros((n_frames, TOP_K), dtype=np.float32)
    cand_tail_rad = np.zeros((n_frames, TOP_K), dtype=np.float32)
    cand_tail_conf = np.zeros((n_frames, TOP_K), dtype=np.float32)
    cand_head_rad = np.zeros((n_frames, TOP_K), dtype=np.float32)
    cand_head_conf = np.zeros((n_frames, TOP_K), dtype=np.float32)
    cand_in_shelter = np.zeros((n_frames, TOP_K), dtype=bool)
    cand_n = np.zeros(n_frames, dtype=np.int16)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Pass 1: {video_path}")

    scaled_bg_roi = bg_r_roi.copy()
    prev_mean = -100.0
    actual_frames = 0

    for t in range(n_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        actual_frames = t + 1

        mirror_b[t] = float(cv2.mean(frame[iy0:iy1, ix0:ix1])[0])
        cur_r = frame[:, :, 2]

        vals = cur_r[in_ys, in_xs]
        cur_mean = float(vals.mean()) if len(vals) else ref_p85
        if t == 0 or t % 15 == 0 or abs(cur_mean - prev_mean) > 4.0:
            if len(vals) >= 20:
                hist = np.bincount(vals, minlength=256)
                cdf = np.cumsum(hist)
                cur_p85 = float(np.searchsorted(cdf, p85_rank))
                gain = float(np.clip(cur_p85 / max(ref_p85, 1.0), 0.70, 1.35))
                lut = np.clip(ramp * gain + 0.5, 0.0, 255.0).astype(np.uint8)
                scaled_bg_roi = cv2.LUT(bg_r_roi, lut)
            prev_mean = cur_mean

        cur_r_roi = cur_r[y0:y1, x0:x1]
        diff_r = cv2.subtract(scaled_bg_roi, cur_r_roi)

        # Dual threshold: 42 on open floor (rejects faint Petri rim/shadows), 35 inside translucent dome shelter
        body_mask = np.zeros_like(diff_r, dtype=np.uint8)
        body_mask[valid_roi & (~shelter_roi) & (diff_r > 42)] = 255
        body_mask[valid_roi & shelter_roi & (diff_r > 35)] = 255
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, K_5_ELL)
        # Bridge narrow specular highlights on the shelter dome rim, then strip thin tail stubs
        sh_closed = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, K_11_ELL)
        body_mask[shelter_roi] = sh_closed[shelter_roi]
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, K_11_ELL)

        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(body_mask, connectivity=8)
        if nlab <= 1:
            continue

        blobs: List[Tuple[float, float, float, float, float, float, float, float, float, bool]] = []
        for lab in range(1, nlab):
            area = int(stats[lab, cv2.CC_STAT_AREA])
            if area < 450 or area > 34000:
                continue
            bx = int(stats[lab, cv2.CC_STAT_LEFT])
            by = int(stats[lab, cv2.CC_STAT_TOP])
            bw = int(stats[lab, cv2.CC_STAT_WIDTH])
            bh = int(stats[lab, cv2.CC_STAT_HEIGHT])

            bmask = (labels[by : by + bh, bx : bx + bw] == lab).astype(np.uint8) * 255

            # Torso center: distance transform isolates thick trunk midpoint, excluding head/tail protrusions
            dt = cv2.distanceTransform(bmask, cv2.DIST_L2, 5)
            dt_max = float(dt.max())
            if dt_max < 8.0:
                continue
            core = dt >= (0.45 * dt_max)
            if int(np.count_nonzero(core)) < 50:
                core = bmask > 0

            dpatch = diff_r[by : by + bh, bx : bx + bw]
            weights = dpatch[core].astype(np.float64) * dt[core].astype(np.float64)
            wsum = float(weights.sum())
            if wsum <= 0.0:
                continue
            pys, pxs = np.where(core)
            cx_px = x0 + bx + float((pxs * weights).sum() / wsum)
            cy_px = y0 + by + float((pys * weights).sum() / wsum)
            x_cm, y_cm = lookup_world_bilinear(calib.lut_mouse, cx_px, cy_px)
            in_sh = math.hypot(x_cm - calib.shelter_x_cm, y_cm - calib.shelter_y_cm) <= (calib.shelter_r_cm + 0.8)

            # World-space PCA on trunk+body pixels (dt >= 0.22 * dt_max, step 2)
            body_sub = dt >= (0.22 * dt_max)
            bys, bxs = np.where(body_sub)
            if len(bys) > 12:
                bys_s = bys[::2]
                bxs_s = bxs[::2]
                bw_pts = calib.lut_mouse[y0 + by + bys_s, x0 + bx + bxs_s].astype(np.float64)
                bw_w = dpatch[bys_s, bxs_s].astype(np.float64)
                w_tot = float(bw_w.sum()) + 1e-6
                mx_w = float((bw_pts[:, 0] * bw_w).sum() / w_tot)
                my_w = float((bw_pts[:, 1] * bw_w).sum() / w_tot)
                dx_w = bw_pts[:, 0] - mx_w
                dy_w = bw_pts[:, 1] - my_w
                cxx = float((bw_w * dx_w * dx_w).sum() / w_tot)
                cyy = float((bw_w * dy_w * dy_w).sum() / w_tot)
                cxy = float((bw_w * dx_w * dy_w).sum() / w_tot)
                eigvals, eigvecs = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64))
                lam_min = max(float(eigvals[0]), 1e-6)
                lam_max = max(float(eigvals[1]), 1e-6)
                ecc = float(np.clip(1.0 - math.sqrt(lam_min / lam_max), 0.0, 1.0))
                maj = eigvecs[:, 1]
                axis_rad = float(math.atan2(maj[1], maj[0]) % math.pi)
            else:
                ecc = 0.0
                axis_rad = 0.0
                bw_pts = np.empty((0, 2), dtype=np.float64)
                dx_w = np.empty(0, dtype=np.float64)
                dy_w = np.empty(0, dtype=np.float64)

            # Protruding thin-tail-root detector in local +-220 px patch around body blob
            tail_rad = 0.0
            tail_conf = 0.0
            sy0 = max(0, by - 220)
            sy1 = min(diff_r.shape[0], by + bh + 220)
            sx0 = max(0, bx - 220)
            sx1 = min(diff_r.shape[1], bx + bw + 220)
            d_win = diff_r[sy0:sy1, sx0:sx1]
            v_win = valid_roi[sy0:sy1, sx0:sx1]
            fm_loc = ((d_win > 22) & v_win).astype(np.uint8) * 255
            body_loc = np.zeros_like(fm_loc)
            body_loc[by - sy0 : by + bh - sy0, bx - sx0 : bx + bw - sx0] = bmask
            inv_body = np.where(body_loc > 0, 0, 255).astype(np.uint8)
            body_dist = cv2.distanceTransform(inv_body, cv2.DIST_L2, 5)
            thick_loc = cv2.morphologyEx(fm_loc, cv2.MORPH_OPEN, K_15_ELL)
            thick_dil = cv2.dilate(thick_loc, K_5_ELL) > 0
            fm_dt = cv2.distanceTransform(fm_loc, cv2.DIST_L2, 5)
            tail_cand = ((fm_loc > 0) & (~thick_dil) & (body_dist > 12.0)).astype(np.uint8) * 255
            tn, tlab, tstats, _ = cv2.connectedComponentsWithStats(tail_cand, connectivity=8)
            best_tl = -1
            best_ta = 0
            max_min_bd = 55.0 if in_sh else 24.0
            for tl_i in range(1, tn):
                ta = int(tstats[tl_i, cv2.CC_STAT_AREA])
                if ta < 35:
                    continue
                comp_m = tlab == tl_i
                bd_vals = body_dist[comp_m]
                min_bd = float(bd_vals.min())
                max_bd = float(bd_vals.max())
                if min_bd > max_min_bd or max_bd < 38.0 or (max_bd - min_bd) < 24.0:
                    continue
                if float(fm_dt[comp_m].mean()) > 5.0 or float(d_win[comp_m].mean()) < 34.0:
                    continue
                if ta > best_ta:
                    best_ta = ta
                    best_tl = tl_i

            if best_tl > 0:
                comp_m = tlab == best_tl
                tys, txs = np.where(comp_m)
                bd_vals = body_dist[tys, txs]
                min_bd = float(bd_vals.min())
                max_bd = float(bd_vals.max())
                prox_m = bd_vals <= (min_bd + 30.0)
                tys_p = tys[prox_m] if int(np.count_nonzero(prox_m)) >= 10 else tys
                txs_p = txs[prox_m] if int(np.count_nonzero(prox_m)) >= 10 else txs
                tw_pts = calib.lut_mouse[y0 + sy0 + tys_p, x0 + sx0 + txs_p].astype(np.float64)
                tdx = tw_pts[:, 0] - x_cm
                tdy = tw_pts[:, 1] - y_cm
                tdist = np.hypot(tdx, tdy)
                ux_u = float((tdx / np.maximum(tdist, 0.5)).mean())
                uy_u = float((tdy / np.maximum(tdist, 0.5)).mean())
                coh = math.hypot(ux_u, uy_u)
                if coh > 1e-4:
                    tail_rad = float(math.atan2(-uy_u, -ux_u))
                    span_f = float(np.clip((max_bd - min_bd) / 60.0, 0.35, 1.0))
                    area_f = float(np.clip(len(tys_p) / 35.0, 0.35, 1.0))
                    tail_conf = float(np.clip(coh * span_f * area_f, 0.0, 1.0))

            # Dark-fur-embedded ears + nose-ahead detector (open floor only)
            head_rad = 0.0
            head_conf = 0.0
            if not in_sh:
                d_f = dpatch.astype(np.float32)
                r_patch = cur_r_roi[by : by + bh, bx : bx + bw].astype(np.float32)
                bg_patch = scaled_bg_roi[by : by + bh, bx : bx + bw].astype(np.float32)
                fur_diff_p85 = float(np.percentile(d_f[bmask > 0], 85))
                dark_thr = max(90.0, 0.58 * fur_diff_p85)
                dark_m = cv2.morphologyEx(((bmask > 0) & (d_f >= dark_thr)).astype(np.uint8) * 255, cv2.MORPH_OPEN, K_7_ELL)
                cnts_dk, _ = cv2.findContours(dark_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts_dk:
                    dark_fill = np.zeros_like(dark_m)
                    cv2.drawContours(dark_fill, [max(cnts_dk, key=cv2.contourArea)], -1, 255, -1)
                    dt_dk = cv2.distanceTransform(dark_fill, cv2.DIST_L2, 5)
                    if float(dt_dk.max()) >= 10.0:
                        fur_r = float(np.percentile(r_patch[dark_fill > 0], 20))
                        floor_r = float(np.percentile(bg_patch[dark_fill > 0], 50))
                        norm_r = (r_patch - fur_r) / max(floor_r - fur_r, 1.0)
                        ear_mask = (
                            (dt_dk >= 6.0)
                            & (norm_r >= 0.14)
                            & (norm_r <= 0.60)
                            & ((r_patch - fur_r) >= 16.0)
                            & (d_f >= 75.0)
                        )
                        en, elab, estats, _ = cv2.connectedComponentsWithStats(ear_mask.astype(np.uint8) * 255, connectivity=8)
                        ax_ux, ax_uy = math.cos(axis_rad), math.sin(axis_rad)
                        ecands: List[Tuple[float, int, float, float, float, float]] = []
                        for ei in range(1, en):
                            ea = int(estats[ei, cv2.CC_STAT_AREA])
                            if ea < 12 or ea > 550:
                                continue
                            em = elab == ei
                            if float(dt_dk[em].mean()) < 8.0 or float(norm_r[em].max()) < 0.18:
                                continue
                            ebw = int(estats[ei, cv2.CC_STAT_WIDTH])
                            ebh = int(estats[ei, cv2.CC_STAT_HEIGHT])
                            if max(ebw, ebh) / max(min(ebw, ebh), 1) > 3.5:
                                continue
                            ring = (cv2.dilate(em.astype(np.uint8) * 255, K_11_ELL) > 0) & (~em)
                            if not np.any(ring):
                                continue
                            ear_r_mean = float(r_patch[em].mean())
                            if (ear_r_mean - float(np.median(r_patch[ring]))) < 8.0 or float(np.percentile(r_patch[ring], 80)) > (ear_r_mean + 25.0):
                                continue
                            eys, exs = np.where(em)
                            ew = calib.lut_mouse[y0 + by + eys, x0 + bx + exs].astype(np.float64)
                            ecx, ecy = float(ew[:, 0].mean()), float(ew[:, 1].mean())
                            edist = math.hypot(ecx - x_cm, ecy - y_cm)
                            if 0.8 <= edist <= 4.2:
                                es = (ecx - x_cm) * ax_ux + (ecy - y_cm) * ax_uy
                                et = -(ecx - x_cm) * ax_uy + (ecy - y_cm) * ax_ux
                                ecands.append((ea * float(norm_r[em].mean()), ea, ecx, ecy, es, et))

                        if ecands:
                            fys, fxs = np.where(dt_dk >= 3.0)
                            bw_all = calib.lut_mouse[y0 + by + fys[::2], x0 + bx + fxs[::2]].astype(np.float64)
                            if len(bw_all) >= 6:
                                def _nose_ahead(mx_e: float, my_e: float) -> Tuple[float, float]:
                                    vx_e, vy_e = mx_e - x_cm, my_e - y_cm
                                    dn_e = math.hypot(vx_e, vy_e)
                                    if dn_e < 0.5:
                                        return 0.0, 0.0
                                    ux_e, uy_e = vx_e / dn_e, vy_e / dn_e
                                    rx_e = bw_all[:, 0] - mx_e
                                    ry_e = bw_all[:, 1] - my_e
                                    proj_s = rx_e * ux_e + ry_e * uy_e
                                    proj_t = np.abs(-rx_e * uy_e + ry_e * ux_e)
                                    ahead = (proj_s > 0.15) & (proj_t <= 1.5)
                                    if int(np.count_nonzero(ahead)) < 6:
                                        return 0.0, 0.0
                                    nose_ext = float(np.percentile(proj_s[ahead], 95))
                                    tip_m = ahead & (proj_s >= 0.75 * nose_ext)
                                    nx_e = float(bw_all[tip_m, 0].mean())
                                    ny_e = float(bw_all[tip_m, 1].mean())
                                    return nose_ext, float(math.atan2(ny_e - y_cm, nx_e - x_cm))

                                best_pair_sc = 0.0
                                best_pair_ang = 0.0
                                for i_e in range(len(ecands)):
                                    for j_e in range(i_e + 1, len(ecands)):
                                        c1, c2 = ecands[i_e], ecands[j_e]
                                        if c1[5] * c2[5] < 0.05 and abs(c1[4] - c2[4]) <= 1.2:
                                            sep_e = math.hypot(c1[2] - c2[2], c1[3] - c2[3])
                                            if 0.6 <= sep_e <= 2.6:
                                                mx_e, my_e = 0.5 * (c1[2] + c2[2]), 0.5 * (c1[3] + c2[3])
                                                pair_es = (mx_e - x_cm) * ax_ux + (my_e - y_cm) * ax_uy
                                                if ecc > 0.30 and abs(pair_es) < 0.75:
                                                    continue
                                                if math.hypot(mx_e - x_cm, my_e - y_cm) >= 0.7:
                                                    nose_ext, nose_ang = _nose_ahead(mx_e, my_e)
                                                    if nose_ext >= 0.7:
                                                        sc_p = c1[0] + c2[0]
                                                        if sc_p > best_pair_sc:
                                                            best_pair_sc = sc_p
                                                            best_pair_ang = nose_ang
                                if best_pair_sc > 0.0:
                                    head_rad = best_pair_ang
                                    head_conf = float(np.clip(0.55 + 0.45 * min(best_pair_sc / 80.0, 1.0), 0.55, 1.0))
                                else:
                                    ecands.sort(reverse=True)
                                    for idx_e in range(min(3, len(ecands))):
                                        top1 = ecands[idx_e]
                                        chosen = [top1]
                                        for g_e in ecands:
                                            if g_e is not top1 and math.hypot(g_e[2] - top1[2], g_e[3] - top1[3]) <= 2.6:
                                                chosen.append(g_e)
                                                break
                                        wt_e = sum(c[0] for c in chosen)
                                        if wt_e < 18.0:
                                            continue
                                        ecx_c = sum(c[0] * c[2] for c in chosen) / wt_e
                                        ecy_c = sum(c[0] * c[3] for c in chosen) / wt_e
                                        cluster_es = (ecx_c - x_cm) * ax_ux + (ecy_c - y_cm) * ax_uy
                                        if ecc > 0.30 and abs(cluster_es) < 0.75:
                                            continue
                                        nose_ext, nose_ang = _nose_ahead(ecx_c, ecy_c)
                                        if nose_ext >= 0.80:
                                            head_rad = nose_ang
                                            head_conf = float(np.clip(0.25 + 0.40 * min(wt_e / 80.0, 1.0), 0.25, 0.65))
                                            break

            mean_diff = float(dpatch[bmask > 0].mean())
            thick_score = min(dt_max, 65.0) / 10.0
            if 5000 <= area <= 26000:
                area_score = 3.5
            elif area > 26000:
                area_score = max(0.0, 3.5 - (area - 26000) / 8000.0)
            else:
                area_score = 3.5 * (area - 450) / 4550.0
            dark_score = min(mean_diff, 140.0) / 45.0
            q = thick_score + area_score + dark_score + (0.35 if in_sh and area >= 5000 else 0.0)
            blobs.append((q, x_cm, y_cm, axis_rad, ecc, tail_rad, tail_conf, head_rad, head_conf, in_sh))

        if blobs:
            blobs.sort(key=lambda b: b[0], reverse=True)
            k_keep = min(len(blobs), TOP_K)
            cand_n[t] = k_keep
            for k in range(k_keep):
                (
                    cand_q[t, k],
                    cand_x[t, k],
                    cand_y[t, k],
                    cand_axis[t, k],
                    cand_ecc[t, k],
                    cand_tail_rad[t, k],
                    cand_tail_conf[t, k],
                    cand_head_rad[t, k],
                    cand_head_conf[t, k],
                    cand_in_shelter[t, k],
                ) = blobs[k]

        if (t + 1) % 1500 == 0 or t == n_frames - 1:
            dt_s = time.perf_counter() - t0
            print(f"[Pass 1] {t + 1}/{n_frames} ({100.0 * (t + 1) / n_frames:.1f}%) @ {(t + 1) / max(dt_s, 1e-6):.0f} fps")

    cap.release()
    if actual_frames < n_frames:
        mirror_b = mirror_b[:actual_frames]
        cand_x = cand_x[:actual_frames]
        cand_y = cand_y[:actual_frames]
        cand_q = cand_q[:actual_frames]
        cand_axis = cand_axis[:actual_frames]
        cand_ecc = cand_ecc[:actual_frames]
        cand_tail_rad = cand_tail_rad[:actual_frames]
        cand_tail_conf = cand_tail_conf[:actual_frames]
        cand_head_rad = cand_head_rad[:actual_frames]
        cand_head_conf = cand_head_conf[:actual_frames]
        cand_in_shelter = cand_in_shelter[:actual_frames]
        cand_n = cand_n[:actual_frames]

    return Pass1Data(
        n_frames=actual_frames,
        mirror_b=mirror_b,
        cand_x=cand_x,
        cand_y=cand_y,
        cand_q=cand_q,
        cand_axis=cand_axis,
        cand_ecc=cand_ecc,
        cand_tail_rad=cand_tail_rad,
        cand_tail_conf=cand_tail_conf,
        cand_head_rad=cand_head_rad,
        cand_head_conf=cand_head_conf,
        cand_in_shelter=cand_in_shelter,
        cand_n=cand_n,
    )


# =============================================================================
# Step 3: Looming Stimulus Detection from Mirror Blue Channel
# =============================================================================

def detect_looming_stimulus(
    mirror_b: np.ndarray, fps: float
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Detect 5-pulse looming stimulus trains from the monitor-mirror Blue trace."""
    n = len(mirror_b)
    stim_on = np.zeros(n, dtype=bool)
    pulse_id = np.zeros(n, dtype=np.int32)
    pulses_all: List[Tuple[int, int]] = []

    period = 0.80 * fps
    on_len = 0.32 * fps
    alt_len = int(round(4.0 * period))
    if n < alt_len + int(round(1.2 * fps)):
        return stim_on, pulse_id, pulses_all

    # Zero-mean 4-cycle alternating matched filter cancels single-step screen blackouts
    alt = np.ones(alt_len, dtype=np.float64)
    for k in range(4):
        a = int(round(k * period))
        b = int(round(k * period + on_len))
        alt[a:b] = -1.0
    alt -= alt.mean()
    corr = np.correlate(mirror_b.astype(np.float64), alt, mode="valid") / (np.sum(np.abs(alt)) / 2.0)

    # Allow detecting up to 2 non-overlapping trains if present
    blocked = np.zeros(len(corr), dtype=bool)
    pad = int(round(5.0 * fps))
    for _ in range(2):
        scores = np.where(blocked, -1e9, corr)
        best_i = int(np.argmax(scores))
        if float(scores[best_i]) < 6.0:
            break

        pre_a = max(0, best_i - int(round(1.0 * fps)))
        pre_b = max(pre_a + 1, best_i - 2)
        pre_seg = mirror_b[pre_a:pre_b]
        b0 = float(np.median(pre_seg))
        mad = float(np.median(np.abs(pre_seg - b0))) * 1.4826

        win_end = min(n, best_i + int(round(4.2 * fps)))
        b_low = float(np.percentile(mirror_b[best_i:win_end], 10))
        amp = b0 - b_low
        snr = amp / max(mad, 0.5)
        if amp < 8.0 or snr < 8.0 or float(scores[best_i]) < 0.28 * amp:
            blocked[max(0, best_i - pad) : min(len(blocked), best_i + pad)] = True
            continue

        # Refine each of the 5 pulses around best_i + k * period
        onset_drop = max(2.5, 0.08 * amp)
        thresh_on = b0 - onset_drop
        thresh_off = b0 - 0.35 * amp

        train_pulses: List[Tuple[int, int]] = []
        for k in range(5):
            est = best_i + int(round(k * period))
            s_lo = max(0, est - 6)
            s_hi = min(n, est + int(round(0.45 * fps)))
            if s_hi <= s_lo:
                continue
            trough_rel = int(np.argmin(mirror_b[s_lo:s_hi]))
            trough_f = s_lo + trough_rel

            # Walk backward from trough to exact onset (just before drop exceeds onset_drop)
            on_f = trough_f
            while on_f > max(0, trough_f - int(round(0.40 * fps))) and mirror_b[on_f - 1] < thresh_on:
                on_f -= 1

            if k < 4:
                off_f = trough_f
                lim_hi = min(n - 1, trough_f + int(round(0.35 * fps)))
                while off_f < lim_hi and mirror_b[off_f + 1] < thresh_off:
                    off_f += 1
            else:
                med_dur = int(round(np.median([b - a for a, b in train_pulses]))) if train_pulses else int(round(0.28 * fps))
                off_f = min(n - 1, on_f + med_dur)

            train_pulses.append((on_f, off_f))

        # Verify pulse durations, inter-pulse intervals (~0.80 s), and baseline recovery between pulses
        if len(train_pulses) == 5:
            valid_train = True
            for a, b in train_pulses:
                dur_s = (b - a + 1) / fps
                if not (0.12 <= dur_s <= 0.44):
                    valid_train = False
                    break
            if valid_train:
                for k in range(4):
                    per_s = (train_pulses[k + 1][0] - train_pulses[k][0]) / fps
                    if not (0.65 <= per_s <= 0.96):
                        valid_train = False
                        break
                    g0, g1 = train_pulses[k][1] + 2, train_pulses[k + 1][0] - 1
                    if g1 > g0:
                        rec = float(np.max(mirror_b[g0:g1]))
                        if rec < b0 - 0.30 * amp:
                            valid_train = False
                            break
            if valid_train:
                for k, (a, b) in enumerate(train_pulses, start=1):
                    stim_on[a : b + 1] = True
                    pulse_id[a : b + 1] = k
                    pulses_all.append((a, b))

        blocked[max(0, best_i - pad) : min(len(blocked), best_i + pad)] = True

    return stim_on, pulse_id, pulses_all


# =============================================================================
# Step 4: Trajectory Viterbi + Circular 72-Bin Heading Viterbi
# =============================================================================

def solve_trajectory_and_heading(
    p1: Pass1Data,
    calib: CalibrationData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve continuous non-teleporting torso trajectory and circular heading."""
    t0 = time.perf_counter()
    n = p1.n_frames
    fps = calib.fps
    n_states = TOP_K + 1

    dp = np.full((n, n_states), np.inf, dtype=np.float64)
    back = np.full((n, n_states), -1, dtype=np.int8)
    occ_x = np.full(n, calib.shelter_x_cm, dtype=np.float64)
    occ_y = np.full(n, calib.shelter_y_cm, dtype=np.float64)
    occ_len = np.zeros(n, dtype=np.int32)

    if p1.cand_n[0] > 0:
        for k in range(int(p1.cand_n[0])):
            dp[0, k] = -float(p1.cand_q[0, k])
        occ_x[0], occ_y[0] = float(p1.cand_x[0, 0]), float(p1.cand_y[0, 0])
        dp[0, ST_OCC] = 10.0
    else:
        dp[0, ST_OCC] = 2.5
    occ_len[0] = 1

    max_step = 6.0  # cm/frame (~180 cm/s at 30 fps)
    inf_val = 1e18

    for t in range(1, n):
        nk = int(p1.cand_n[t])
        pk = int(p1.cand_n[t - 1])
        p_occ_cost = float(dp[t - 1, ST_OCC])
        p_ox, p_oy = float(occ_x[t - 1]), float(occ_y[t - 1])
        p_olen = int(occ_len[t - 1])
        occ_reach = min(25.0, 2.5 * p_olen + max_step)

        for j in range(nk):
            xj = float(p1.cand_x[t, j])
            yj = float(p1.cand_y[t, j])
            qj = float(p1.cand_q[t, j])
            best_c = inf_val
            best_p = -1

            for i in range(pk):
                pc = float(dp[t - 1, i])
                if pc >= inf_val * 0.5:
                    continue
                d = math.hypot(xj - float(p1.cand_x[t - 1, i]), yj - float(p1.cand_y[t - 1, i]))
                if d <= max_step:
                    c = pc + 0.25 * (d * d)
                    if c < best_c:
                        best_c = c
                        best_p = i

            if p_occ_cost < inf_val * 0.5:
                d_occ = math.hypot(xj - p_ox, yj - p_oy)
                if d_occ <= occ_reach:
                    c = p_occ_cost + 0.15 * d_occ
                    if c < best_c:
                        best_c = c
                        best_p = ST_OCC
                elif p_olen >= 20 and qj > 3.5:
                    c = p_occ_cost + 5.0 + 0.05 * d_occ
                    if c < best_c:
                        best_c = c
                        best_p = ST_OCC

            if best_p >= 0:
                dp[t, j] = best_c - qj
                back[t, j] = best_p

        best_oc = inf_val
        best_op = -1
        best_ox, best_oy, best_ol = p_ox, p_oy, min(p_olen + 1, 1000)

        for i in range(pk):
            pc = float(dp[t - 1, i])
            if pc >= inf_val * 0.5:
                continue
            c = pc + 2.0
            if c < best_oc:
                best_oc = c
                best_op = i
                best_ox = float(p1.cand_x[t - 1, i])
                best_oy = float(p1.cand_y[t - 1, i])
                best_ol = 1

        if p_occ_cost < inf_val * 0.5:
            c = p_occ_cost + 0.3
            if c < best_oc:
                best_oc = c
                best_op = ST_OCC
                best_ox, best_oy = p_ox, p_oy
                best_ol = min(p_olen + 1, 1000)

        dp[t, ST_OCC] = best_oc + 2.5
        back[t, ST_OCC] = best_op
        occ_x[t], occ_y[t], occ_len[t] = best_ox, best_oy, best_ol

    # Backtrack trajectory
    states = np.empty(n, dtype=np.int8)
    cur = int(np.argmin(dp[n - 1]))
    states[n - 1] = cur
    for t in range(n - 1, 0, -1):
        cur = int(back[t, cur])
        if cur < 0:
            cur = ST_OCC
        states[t - 1] = cur

    is_vis = states < ST_OCC
    vis_idx = np.where(is_vis)[0]
    if len(vis_idx) == 0:
        raise RuntimeError("Tracker found zero visible mouse detections across video.")

    raw_x = np.full(n, np.nan, dtype=np.float64)
    raw_y = np.full(n, np.nan, dtype=np.float64)
    axis_arr = np.zeros(n, dtype=np.float64)
    ecc_arr = np.zeros(n, dtype=np.float64)
    tail_rad_arr = np.zeros(n, dtype=np.float64)
    tail_conf_arr = np.zeros(n, dtype=np.float64)
    head_rad_arr = np.zeros(n, dtype=np.float64)
    head_conf_arr = np.zeros(n, dtype=np.float64)
    in_sh_arr = np.zeros(n, dtype=bool)

    for t in vis_idx:
        k = int(states[t])
        raw_x[t] = float(p1.cand_x[t, k])
        raw_y[t] = float(p1.cand_y[t, k])
        axis_arr[t] = float(p1.cand_axis[t, k])
        ecc_arr[t] = float(p1.cand_ecc[t, k])
        tail_rad_arr[t] = float(p1.cand_tail_rad[t, k])
        tail_conf_arr[t] = float(p1.cand_tail_conf[t, k])
        head_rad_arr[t] = float(p1.cand_head_rad[t, k])
        head_conf_arr[t] = float(p1.cand_head_conf[t, k])
        in_sh_arr[t] = bool(p1.cand_in_shelter[t, k])

    # Minimum-jerk interpolation across any occluded frames
    x_filled = raw_x.copy()
    y_filled = raw_y.copy()
    first_v, last_v = int(vis_idx[0]), int(vis_idx[-1])
    if first_v > 0:
        x_filled[:first_v] = x_filled[first_v]
        y_filled[:first_v] = y_filled[first_v]
    if last_v < n - 1:
        x_filled[last_v + 1 :] = x_filled[last_v]
        y_filled[last_v + 1 :] = y_filled[last_v]

    for idx_pos in range(len(vis_idx) - 1):
        a = int(vis_idx[idx_pos])
        b = int(vis_idx[idx_pos + 1])
        gap = b - a
        if gap > 1:
            s = np.arange(1, gap, dtype=np.float64) / float(gap)
            h = 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5
            x_filled[a + 1 : b] = x_filled[a] + (x_filled[b] - x_filled[a]) * h
            y_filled[a + 1 : b] = y_filled[a] + (y_filled[b] - y_filled[a]) * h

    # Savitzky-Golay smoothing (window=7 ~ 0.23 s)
    if n >= 7:
        x_cm = savgol_filter(x_filled, window_length=7, polyorder=2, mode="interp")
        y_cm = savgol_filter(y_filled, window_length=7, polyorder=2, mode="interp")
    else:
        x_cm = x_filled.copy()
        y_cm = y_filled.copy()
    np.clip(x_cm, 0.0, ARENA_W_CM, out=x_cm)
    np.clip(y_cm, 0.0, ARENA_H_CM, out=y_cm)

    vx = np.gradient(x_cm) * fps
    vy = np.gradient(y_cm) * fps
    speed_cm_s = np.hypot(vx, vy)
    vel_rad = np.arctan2(vy, vx)
    dist_shelter_cm = np.hypot(x_cm - calib.shelter_x_cm, y_cm - calib.shelter_y_cm)
    in_shelter = dist_shelter_cm <= (calib.shelter_r_cm + 0.8)

    # 72-bin circular Viterbi for heading direction (5 deg resolution)
    n_bins = 72
    bins = np.linspace(-np.pi, np.pi, n_bins, endpoint=False)
    dtheta = wrap_rad_pm_pi(bins[:, None] - bins[None, :])
    trans_cost = 4.0 * (dtheta ** 2) + np.where(np.abs(dtheta) > (0.5 * np.pi), 3.0, 0.0)

    # Precompute emission scores (N, 72)
    w_ax = 2.2 * np.clip((ecc_arr - 0.15) / 0.45, 0.0, 1.0) * np.where(in_sh_arr, 0.5, 1.0)
    w_vel = 5.5 * np.clip((speed_cm_s - 5.0) / 14.0, 0.0, 1.0)
    w_tail = 4.2 * tail_conf_arr
    w_head = 4.5 * head_conf_arr

    em = (
        w_ax[:, None] * np.cos(2.0 * (bins[None, :] - axis_arr[:, None]))
        + w_vel[:, None] * np.cos(bins[None, :] - vel_rad[:, None])
        + w_tail[:, None] * np.cos(bins[None, :] - tail_rad_arr[:, None])
        + w_head[:, None] * np.cos(bins[None, :] - head_rad_arr[:, None])
    )
    em[~is_vis, :] = 0.0

    h_dp = np.zeros((n, n_bins), dtype=np.float64)
    h_back = np.zeros((n, n_bins), dtype=np.int16)
    h_dp[0] = -em[0]
    for t in range(1, n):
        # Cost matrix (prev, cur)
        cand_mat = h_dp[t - 1][:, None] + trans_cost
        best_prev = np.argmin(cand_mat, axis=0)
        h_dp[t] = cand_mat[best_prev, np.arange(n_bins)] - em[t]
        h_back[t] = best_prev

    h_idx = np.empty(n, dtype=np.int16)
    cur_b = int(np.argmin(h_dp[n - 1]))
    h_idx[n - 1] = cur_b
    for t in range(n - 1, 0, -1):
        cur_b = int(h_back[t, cur_b])
        h_idx[t - 1] = cur_b

    theta_dp = bins[h_idx]
    # Continuous refinement: snap to chosen branch of body axis or velocity when crisp
    theta_ref = theta_dp.copy()
    for t in range(n):
        if not is_vis[t]:
            continue
        if speed_cm_s[t] > 18.0:
            delta = float(wrap_rad_pm_pi(vel_rad[t] - theta_dp[t]))
            if abs(delta) < 0.75:
                theta_ref[t] = theta_dp[t] + 0.65 * delta
        elif ecc_arr[t] > 0.30 and not in_sh_arr[t]:
            a0 = axis_arr[t]
            a1 = float(wrap_rad_pm_pi(axis_arr[t] + np.pi))
            cand_a = a0 if abs(float(wrap_rad_pm_pi(a0 - theta_dp[t]))) < abs(float(wrap_rad_pm_pi(a1 - theta_dp[t]))) else a1
            delta = float(wrap_rad_pm_pi(cand_a - theta_dp[t]))
            if abs(delta) < 0.50:
                theta_ref[t] = theta_dp[t] + 0.75 * delta

    cos_t = np.cos(theta_ref)
    sin_t = np.sin(theta_ref)
    if n >= 7:
        cos_s = savgol_filter(cos_t, window_length=7, polyorder=2, mode="interp")
        sin_s = savgol_filter(sin_t, window_length=7, polyorder=2, mode="interp")
    else:
        cos_s, sin_s = cos_t, sin_t
    heading_deg = wrap_deg_pm180(np.degrees(np.arctan2(sin_s, cos_s)))

    print(f"[Pass 2/Viterbi] Solved {n} frames (pos + heading) in {time.perf_counter() - t0:.2f}s")
    return x_cm, y_cm, dist_shelter_cm, heading_deg, speed_cm_s, is_vis, in_shelter


# =============================================================================
# Step 5: CSV Output, Verification Movie & QC Grids
# =============================================================================

def write_csv(
    csv_path: Path,
    fps: float,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    dist_shelter_cm: np.ndarray,
    heading_deg: np.ndarray,
    speed_cm_s: np.ndarray,
    stim_on: np.ndarray,
    is_vis: np.ndarray,
    in_shelter: np.ndarray,
) -> pd.DataFrame:
    """Write tracked output CSV with required columns."""
    n = len(x_cm)
    frames = np.arange(n, dtype=np.int64)
    df = pd.DataFrame(
        {
            "frame": frames,
            "time_s": np.round(frames / fps, 4),
            "x_cm": np.round(x_cm, 4),
            "y_cm": np.round(y_cm, 4),
            "distance_to_shelter_cm": np.round(dist_shelter_cm, 4),
            "heading_deg": np.round(heading_deg, 2),
            "speed_cm_s": np.round(speed_cm_s, 3),
            "stimulus": np.where(stim_on, "ON", "OFF"),
            "in_shelter": in_shelter.astype(bool),
            "tracking_state": np.where(is_vis, "visible", "occluded"),
        }
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"[CSV] Wrote {len(df)} rows -> {csv_path}")
    return df


class SchematicRenderer:
    """Above-below verification frame compositor (960x860: raw 960x540 top, schematic 960x320 bottom)."""

    def __init__(self, calib: CalibrationData) -> None:
        self.calib = calib
        self.out_w = 960
        self.top_h = 540
        self.bot_h = 320
        self.out_h = self.top_h + self.bot_h  # 860

        self.arena_w_px = 810
        self.arena_h_px = 270
        self.px_per_cm = self.arena_w_px / ARENA_W_CM  # 13.5 px/cm
        self.ox = 78
        self.oy = 30

        self.template_off = self._build_template(stim_on=False)
        self.template_on = self._build_template(stim_on=True)

    def cm_to_px(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        px = int(round(self.ox + x_cm * self.px_per_cm))
        py = int(round(self.oy + (ARENA_H_CM - y_cm) * self.px_per_cm))
        return px, py

    def _build_template(self, stim_on: bool) -> np.ndarray:
        canvas = np.full((self.bot_h, self.out_w, 3), (24, 26, 32), dtype=np.uint8)
        ax0, ay0 = self.ox, self.oy
        ax1, ay1 = ax0 + self.arena_w_px, ay0 + self.arena_h_px

        # Floor background + subtle left threat zone tint
        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (235, 236, 238), -1)
        tx1 = int(round(ax0 + THREAT_X_MAX_CM * self.px_per_cm))
        cv2.rectangle(canvas, (ax0, ay0), (tx1, ay1), (228, 224, 238), -1)

        # 10 cm grid lines
        for cm in range(10, int(ARENA_W_CM), 10):
            gx = int(round(ax0 + cm * self.px_per_cm))
            cv2.line(canvas, (gx, ay0), (gx, ay1), (205, 208, 214), 1)
        for cm in range(5, int(ARENA_H_CM), 5):
            gy = int(round(ay0 + (ARENA_H_CM - cm) * self.px_per_cm))
            cv2.line(canvas, (ax0, gy), (ax1, gy), (205, 208, 214), 1)

        # Threat zone boundary at X=25 cm
        for y in range(ay0, ay1, 10):
            cv2.line(canvas, (tx1, y), (tx1, min(ay1, y + 5)), (175, 110, 80), 2)

        # Translucent red dome shelter
        scx, scy = self.cm_to_px(self.calib.shelter_x_cm, self.calib.shelter_y_cm)
        srad = max(6, int(round(self.calib.shelter_r_cm * self.px_per_cm)))
        sh_ov = canvas.copy()
        cv2.circle(sh_ov, (scx, scy), srad, (70, 75, 215), -1, cv2.LINE_AA)
        cv2.addWeighted(sh_ov, 0.35, canvas, 0.65, 0.0, canvas)
        cv2.circle(canvas, (scx, scy), srad, (55, 60, 190), 2, cv2.LINE_AA)
        cv2.putText(canvas, "SHELTER", (scx - 28, scy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 130), 1, cv2.LINE_AA)

        # Threat zone looming overlay when stimulus ON
        if stim_on:
            lx = int(round(ax0 + 12.5 * self.px_per_cm))
            ly = int(round(ay0 + 10.0 * self.px_per_cm))
            cv2.circle(canvas, (lx, ly), 68, (60, 60, 180), 2, cv2.LINE_AA)
            cv2.putText(canvas, "LOOM", (lx - 20, ly - 74), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (50, 50, 190), 1, cv2.LINE_AA)

        # Border & axis ticks
        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (95, 100, 110), 2)
        for cm in range(0, int(ARENA_W_CM) + 1, 10):
            gx = int(round(ax0 + cm * self.px_per_cm))
            cv2.line(canvas, (gx, ay1), (gx, ay1 + 4), (180, 185, 195), 1)
            cv2.putText(canvas, f"{cm}", (gx - (4 if cm == 0 else 9), ay1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 195, 205), 1, cv2.LINE_AA)
        for cm in (0, 10, 20):
            gy = int(round(ay0 + (ARENA_H_CM - cm) * self.px_per_cm))
            cv2.line(canvas, (ax0 - 4, gy), (ax0, gy), (180, 185, 195), 1)
            cv2.putText(canvas, f"{cm}", (ax0 - (18 if cm == 0 else 26), gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 195, 205), 1, cv2.LINE_AA)

        cv2.putText(canvas, "Y (cm)", (14, ay0 + self.arena_h_px // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 210, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, "(0,0)", (ax0 + 4, ay1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (110, 115, 125), 1, cv2.LINE_AA)
        cv2.putText(canvas, "THREAT ZONE", (ax0 + 8, ay0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 80, 60), 1, cv2.LINE_AA)

        # Stimulus status pill
        if stim_on:
            cv2.rectangle(canvas, (815, 4), (946, 25), (45, 75, 235), -1)
            cv2.putText(canvas, "STIMULUS: ON", (823, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (815, 4), (946, 25), (50, 54, 64), -1)
            cv2.putText(canvas, "STIMULUS: OFF", (821, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 210, 220), 1, cv2.LINE_AA)

        return canvas

    def render_frame(
        self,
        raw_frame: np.ndarray,
        t: int,
        x_cm: np.ndarray,
        y_cm: np.ndarray,
        dist_sh: np.ndarray,
        heading_deg: np.ndarray,
        speed: np.ndarray,
        stim_on: np.ndarray,
        pulse_id: np.ndarray,
        is_vis: np.ndarray,
        trail_len: int = 75,
    ) -> np.ndarray:
        """Compose 960x860 frame with annotated raw video on top and schematic on bottom."""
        top = cv2.resize(raw_frame, (self.out_w, self.top_h), interpolation=cv2.INTER_AREA)
        sx = self.out_w / float(self.calib.width)
        sy = self.top_h / float(self.calib.height)

        # Mirror ROI box highlight when looming ON
        if stim_on[t]:
            ix0, iy0, ix1, iy1 = self.calib.mirror_bbox
            cv2.rectangle(
                top,
                (int(round(ix0 * sx)), int(round(iy0 * sy))),
                (int(round(ix1 * sx)), int(round(iy1 * sy))),
                (0, 255, 255),
                2,
            )

        # Project torso + heading arrow onto top raw panel
        xt, yt = float(x_cm[t]), float(y_cm[t])
        hrad = math.radians(float(heading_deg[t]))
        pt_world = np.array([
            [xt, yt],
            [np.clip(xt + 3.0 * math.cos(hrad), 0.0, ARENA_W_CM), np.clip(yt + 3.0 * math.sin(hrad), 0.0, ARENA_H_CM)],
        ])
        pt_img = project_world_to_img(pt_world, self.calib.params, z_plane=MOUSE_Z_CM)
        p0_top = (int(round(pt_img[0, 0] * sx)), int(round(pt_img[0, 1] * sy)))
        p1_top = (int(round(pt_img[1, 0] * sx)), int(round(pt_img[1, 1] * sy)))
        dot_col = (50, 245, 70) if is_vis[t] else (80, 200, 150)
        cv2.arrowedLine(top, p0_top, p1_top, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(top, p0_top, 5, (10, 40, 10), -1, cv2.LINE_AA)
        cv2.circle(top, p0_top, 3, dot_col, -1, cv2.LINE_AA)

        # Bottom schematic panel
        bot = (self.template_on if stim_on[t] else self.template_off).copy()
        t_start = max(0, t - trail_len + 1)
        span = max(1, t - t_start)
        for k in range(t_start, t):
            age = (k + 1 - t_start) / float(span)
            col = (
                int(round(150 * (1.0 - age) + 30 * age)),
                int(round(195 * (1.0 - age) + 230 * age)),
                int(round(150 * (1.0 - age) + 40 * age)),
            )
            thick = 1 if age < 0.4 else (2 if age < 0.8 else 3)
            q0 = self.cm_to_px(float(x_cm[k]), float(y_cm[k]))
            q1 = self.cm_to_px(float(x_cm[k + 1]), float(y_cm[k + 1]))
            cv2.line(bot, q0, q1, col, thick, cv2.LINE_AA)

        c0 = self.cm_to_px(xt, yt)
        c1 = self.cm_to_px(
            float(np.clip(xt + 2.8 * math.cos(hrad), 0.0, ARENA_W_CM)),
            float(np.clip(yt + 2.8 * math.sin(hrad), 0.0, ARENA_H_CM)),
        )
        cv2.circle(bot, c0, 7, (15, 50, 15), -1, cv2.LINE_AA)
        cv2.circle(bot, c0, 5, dot_col, -1, cv2.LINE_AA)
        cv2.arrowedLine(bot, c0, c1, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.38)

        # HUD header text on bottom panel
        sec = t / self.calib.fps
        pstr = f" (P{int(pulse_id[t])}/5)" if stim_on[t] and pulse_id[t] > 0 else ""
        st_str = "vis" if is_vis[t] else "occ"
        hud = (
            f"t={sec:6.2f}s  f={t:4d}  pos=({xt:4.1f},{yt:4.1f})cm  "
            f"spd={speed[t]:5.1f}cm/s  d_sh={dist_sh[t]:4.1f}cm  hdg={heading_deg[t]:+6.1f}deg  [{st_str}]{pstr}"
        )
        cv2.putText(bot, hud, (14, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 238, 242), 1, cv2.LINE_AA)
        return np.vstack([top, bot])


def render_verification_video(
    video_path: Path,
    mp4_path: Path,
    calib: CalibrationData,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    dist_sh: np.ndarray,
    heading_deg: np.ndarray,
    speed: np.ndarray,
    stim_on: np.ndarray,
    pulse_id: np.ndarray,
    is_vis: np.ndarray,
) -> None:
    """Render full verification movie (<stem>_tracked.mp4)."""
    t0 = time.perf_counter()
    renderer = SchematicRenderer(calib)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, calib.fps, (renderer.out_w, renderer.out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {mp4_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Could not reopen video for rendering: {video_path}")

    n = len(x_cm)
    for t in range(n):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        pair = renderer.render_frame(
            fr, t, x_cm, y_cm, dist_sh, heading_deg, speed, stim_on, pulse_id, is_vis
        )
        writer.write(pair)
        if (t + 1) % 1500 == 0 or t == n - 1:
            dt_s = time.perf_counter() - t0
            print(f"[Render] {t + 1}/{n} ({100.0 * (t + 1) / n:.1f}%) @ {(t + 1) / max(dt_s, 1e-6):.0f} fps")

    cap.release()
    writer.release()
    print(f"[Video] Saved verification movie -> {mp4_path}")


def save_spotcheck_grid(
    video_path: Path,
    out_path: Path,
    calib: CalibrationData,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    dist_sh: np.ndarray,
    heading_deg: np.ndarray,
    speed: np.ndarray,
    stim_on: np.ndarray,
    is_vis: np.ndarray,
    pulses: List[Tuple[int, int]],
) -> None:
    """Save 4x3 multi-frame visual spotcheck grid sampling key events, walls, shelter, and jumps."""
    n = len(x_cm)
    steps = np.hypot(np.diff(x_cm), np.diff(y_cm))
    top_jumps = [int(i + 1) for i in np.argsort(steps)[::-1][:3]]

    picks: List[Tuple[int, str]] = [(0, "Start f=0")]
    if pulses:
        p1_on = pulses[0][0]
        picks.append((max(0, p1_on - 10), "Pre-loom"))
        picks.append((min(n - 1, p1_on + 3), "Pulse 1 ON"))
        if len(pulses) >= 3:
            picks.append((min(n - 1, pulses[2][0] + 3), "Pulse 3 ON"))
        w_end = min(n, p1_on + int(round(8.0 * calib.fps)))
        pk_esc = p1_on + int(np.argmax(speed[p1_on:w_end])) if w_end > p1_on else int(np.argmax(speed))
        picks.append((pk_esc, "Peak post-loom"))
    else:
        picks.append((n // 3, "Mid-1"))
        picks.append((int(np.argmax(speed)), "Peak speed"))

    # Near walls & inside shelter
    picks.append((int(np.argmax(y_cm)), "Top wall"))
    picks.append((int(np.argmin(y_cm)), "Bottom wall"))
    picks.append((int(np.argmin(x_cm)), "Left wall"))
    picks.append((int(np.argmin(dist_sh)), "Near/in shelter"))
    picks.append((n - 1, f"End f={n - 1}"))
    for jf in top_jumps:
        picks.append((jf, f"Jump ({steps[jf - 1]:.2f}cm)"))

    # Deduplicate to 12 frames keeping diverse coverage
    selected: List[Tuple[int, str]] = []
    used = set()
    for fi, tag in picks:
        fi_c = int(np.clip(fi, 0, n - 1))
        if fi_c not in used:
            used.add(fi_c)
            selected.append((fi_c, tag))
        if len(selected) == 12:
            break
    while len(selected) < 12:
        fi_c = int(np.linspace(0, n - 1, 14, dtype=int)[len(selected)])
        if fi_c not in used:
            used.add(fi_c)
            selected.append((fi_c, "Sample"))

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    tw, th = 420, 290
    for fi, tag in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or fr is None:
            fr = np.zeros((calib.height, calib.width, 3), dtype=np.uint8)

        # Zoomed crop around projected mouse (480x270) + full-width mini schematic strip underneath
        xt, yt = float(x_cm[fi]), float(y_cm[fi])
        hrad = math.radians(float(heading_deg[fi]))
        pts_w = np.array([
            [xt, yt],
            [np.clip(xt + 3.2 * math.cos(hrad), 0.0, ARENA_W_CM), np.clip(yt + 3.2 * math.sin(hrad), 0.0, ARENA_H_CM)],
        ])
        pts_px = project_world_to_img(pts_w, calib.params, z_plane=MOUSE_Z_CM)
        mx, my = float(pts_px[0, 0]), float(pts_px[0, 1])

        # Draw projected floor corners/border on frame before cropping
        for wline in (
            np.column_stack([np.linspace(0, ARENA_W_CM, 40), np.zeros(40)]),
            np.column_stack([np.linspace(0, ARENA_W_CM, 40), np.full(40, ARENA_H_CM)]),
            np.column_stack([np.zeros(20), np.linspace(0, ARENA_H_CM, 20)]),
            np.column_stack([np.full(20, ARENA_W_CM), np.linspace(0, ARENA_H_CM, 20)]),
        ):
            cv2.polylines(fr, [project_world_to_img(wline, calib.params, 0.0).astype(np.int32)], False, (0, 200, 120), 1, cv2.LINE_AA)

        p0 = (int(round(mx)), int(round(my)))
        p1 = (int(round(pts_px[1, 0])), int(round(pts_px[1, 1])))
        cv2.arrowedLine(fr, p0, p1, (0, 235, 255), 3, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(fr, p0, 5, (0, 255, 70), -1, cv2.LINE_AA)

        cw, ch = 480, 260
        cx0 = int(np.clip(round(mx - cw * 0.5), 0, max(0, calib.width - cw)))
        cy0 = int(np.clip(round(my - ch * 0.5), 0, max(0, calib.height - ch)))
        crop = cv2.resize(fr[cy0 : cy0 + ch, cx0 : cx0 + cw], (tw, 215), interpolation=cv2.INTER_AREA)

        # Mini schematic strip below crop (420x75)
        strip = np.full((th - 215, tw, 3), (26, 28, 34), dtype=np.uint8)
        sx0, sy0, sw, sh = 14, 24, 240, 44
        cv2.rectangle(strip, (sx0, sy0), (sx0 + sw, sy0 + sh), (230, 232, 236), -1)
        px_cm = sw / ARENA_W_CM
        shx = int(round(sx0 + calib.shelter_x_cm * px_cm))
        shy = int(round(sy0 + (ARENA_H_CM - calib.shelter_y_cm) * px_cm))
        cv2.circle(strip, (shx, shy), max(3, int(round(calib.shelter_r_cm * px_cm))), (65, 70, 200), 1)
        mpx = int(round(sx0 + xt * px_cm))
        mpy = int(round(sy0 + (ARENA_H_CM - yt) * px_cm))
        cv2.circle(strip, (mpx, mpy), 4, (40, 230, 70) if is_vis[fi] else (90, 200, 150), -1)
        cv2.putText(
            strip,
            f"{tag} | f={fi} ({fi / calib.fps:.1f}s) {'ON' if stim_on[fi] else 'OFF'}",
            (10, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            strip,
            f"pos=({xt:.1f},{yt:.1f})",
            (265, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (215, 220, 230),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            strip,
            f"spd={speed[fi]:.1f} h={heading_deg[fi]:+.0f}",
            (265, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (130, 235, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(np.vstack([crop, strip]))

    cap.release()
    rows = [np.hstack(tiles[r * 3 : (r + 1) * 3]) for r in range(4)]
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"[QC] Saved spotcheck grid -> {out_path}")


def save_trace_qc(
    out_path: Path,
    stem: str,
    calib: CalibrationData,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    dist_sh: np.ndarray,
    heading_deg: np.ndarray,
    speed: np.ndarray,
    mirror_b: np.ndarray,
    stim_on: np.ndarray,
    pulses: List[Tuple[int, int]],
) -> None:
    """Save 4-panel full-session quantitative trace QC figure."""
    n = len(x_cm)
    t_s = np.arange(n, dtype=np.float64) / calib.fps

    fig, axes = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True)
    for a, b in pulses:
        for ax in axes:
            ax.axvspan(a / calib.fps, b / calib.fps, color="orange", alpha=0.22)

    axes[0].plot(t_s, x_cm, lw=1.2, label="X (cm)")
    axes[0].plot(t_s, y_cm, lw=1.0, label="Y (cm)")
    axes[0].axhline(THREAT_X_MAX_CM, color="purple", ls="--", lw=0.8, label="Threat X=25cm")
    axes[0].set_ylabel("Pos (cm)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    axes[0].set_title(f"{stem} — RMSE={calib.rmse_px:.2f}px, pulses={len(pulses)}, max_spd={speed.max():.1f}cm/s")

    axes[1].plot(t_s, speed, color="tab:red", lw=1.1, label="Speed (cm/s)")
    axes[1].axhline(35.0, color="k", ls="--", lw=0.9, label="Escape thresh (35 cm/s)")
    axes[1].set_ylabel("Speed (cm/s)")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t_s, dist_sh, color="tab:green", lw=1.1, label="Dist to shelter (cm)")
    ax2_r = axes[2].twinx()
    ax2_r.plot(t_s, heading_deg, ".", ms=1.6, color="tab:blue", alpha=0.65, label="Heading (deg)")
    ax2_r.set_ylim(-190, 190)
    ax2_r.set_ylabel("Heading (deg)", color="tab:blue")
    axes[2].set_ylabel("Shelter dist (cm)", color="tab:green")

    axes[3].plot(t_s, mirror_b, color="navy", lw=1.0, label="Mirror B mean")
    axes[3].set_ylabel("Mirror B (0-255)")
    axes[3].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=130)
    plt.close(fig)
    print(f"[QC] Saved trace plot -> {out_path}")


def run_audit(
    df: pd.DataFrame,
    calib: CalibrationData,
    pulses: List[Tuple[int, int]],
) -> None:
    """Print full-session quantitative QC metrics for one tracked video."""
    n = len(df)
    x = df["x_cm"].to_numpy(dtype=np.float64)
    y = df["y_cm"].to_numpy(dtype=np.float64)
    spd = df["speed_cm_s"].to_numpy(dtype=np.float64)
    is_vis = (df["tracking_state"] == "visible").to_numpy()
    occ_n = int((~is_vis).sum())
    occ_pct = 100.0 * occ_n / max(n, 1)
    steps = np.hypot(np.diff(x), np.diff(y))
    jumps_45 = int((steps > 4.5).sum())
    jumps_60 = int((steps > 6.0).sum())

    post_info = "none"
    if pulses:
        p0 = pulses[0][0]
        w_end = min(n, p0 + int(round(8.0 * calib.fps)))
        max_post_spd = float(spd[p0:w_end].max()) if w_end > p0 else 0.0
        durs = [round((b - a + 1) / calib.fps, 3) for a, b in pulses]
        gaps = [round((pulses[k + 1][0] - pulses[k][0]) / calib.fps, 3) for k in range(len(pulses) - 1)]
        post_info = f"p1={p0} ({p0 / calib.fps:.2f}s), durs_s={durs}, periods_s={gaps}, post8s_max_spd={max_post_spd:.1f}cm/s"

    print("\n=== LOOMING TRACKING AUDIT ===")
    print(f"Frames: {n} ({n / calib.fps:.2f}s @ {calib.fps:.3f} fps) | Visible: {is_vis.sum()} | Occluded: {occ_n} ({occ_pct:.2f}%)")
    print(f"Bounds: x=[{x.min():.2f}, {x.max():.2f}] cm, y=[{y.min():.2f}, {y.max():.2f}] cm | RMSE={calib.rmse_px:.3f} px")
    print(f"Steps: med={np.median(steps):.3f}cm, p99={np.percentile(steps, 99):.3f}cm, max={steps.max():.3f}cm | >4.5cm={jumps_45}, >6.0cm={jumps_60}")
    print(f"Stimulus pulses ({len(pulses)}): {post_info}")
    print("==============================\n")


# =============================================================================
# Step 6: Per-Video Pipeline Driver
# =============================================================================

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
    video_path: Path,
    c_base: Path,
    mp4_path: Path,
    csv_path: Path,
    calib: CalibrationData,
    bg_p95: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    dist_sh: np.ndarray,
    heading_deg: np.ndarray,
    speed: np.ndarray,
    stim_on: np.ndarray,
    pulse_id: np.ndarray,
    is_vis: np.ndarray,
    cal_png: Path,
    spot_png: Path,
    trace_png: Path,
    p1: Optional[Pass1Data],
    inspect_spec: str,
) -> Path:
    """Export sequential pipeline stage visualizations and <stem>_stages.json manifest."""
    stem = video_path.stem
    c_base.mkdir(parents=True, exist_ok=True)
    st_dir = c_base / f"{stem}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)

    n = len(x_cm)
    auto_cands: List[int] = []
    off_idx = np.where(~stim_on)[0]
    if len(off_idx) > 0:
        auto_cands.append(int(off_idx[min(len(off_idx) - 1, max(0, len(off_idx) // 4))]))
    on_idx = np.where(stim_on)[0]
    if len(on_idx) > 0:
        auto_cands.append(int(on_idx[0]))
        auto_cands.append(int(on_idx[len(on_idx) // 2]))
    if float(np.nanmax(speed)) > 0:
        auto_cands.append(int(np.nanargmax(speed)))
    occ_idx = np.where(~is_vis)[0]
    if len(occ_idx) > 0:
        auto_cands.append(int(occ_idx[len(occ_idx) // 2]))
    d_hdg = np.abs(np.diff(heading_deg, prepend=heading_deg[0]))
    d_hdg = np.minimum(d_hdg, 360.0 - d_hdg)
    auto_cands.append(int(np.argmax(d_hdg)))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    # 3. Session background + floor & shelter masks
    bg_vis = bg_p95.copy()
    c_fl, _ = cv2.findContours(calib.valid_floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_sh, _ = cv2.findContours(calib.shelter_img_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(bg_vis, c_fl, -1, (60, 230, 120), 2)
    cv2.drawContours(bg_vis, c_sh, -1, (220, 80, 240), 2)
    mx0, my0, mx1, my1 = calib.mirror_bbox
    cv2.rectangle(bg_vis, (mx0, my0), (mx1, my1), (0, 230, 255), 2)
    bg_path = st_dir / "background_p95.png"
    cv2.imwrite(str(bg_path), _stage_banner(bg_vis, "3. Reference Background (p95) & Floor/Shelter Masks", "green=valid_floor_mask | magenta=shelter_img_mask | yellow=mirror_bbox"))

    ys_f, xs_f = np.where(calib.valid_floor_mask)
    y0, y1 = max(0, int(ys_f.min()) - 2), min(calib.height, int(ys_f.max()) + 3)
    x0, x1 = max(0, int(xs_f.min()) - 2), min(calib.width, int(xs_f.max()) + 3)
    valid_roi = calib.valid_floor_mask[y0:y1, x0:x1]
    shelter_roi = calib.shelter_img_mask[y0:y1, x0:x1]
    bg_r_roi = bg_p95[y0:y1, x0:x1, 2]

    clear_mask = calib.inner_floor_mask & (~calib.shelter_img_mask)
    sub_mask = clear_mask[y0:y1:4, x0:x1:4]
    in_ys_s, in_xs_s = np.where(sub_mask)
    in_ys, in_xs = in_ys_s * 4 + y0, in_xs_s * 4 + x0
    ref_vals = bg_p95[in_ys, in_xs, 2]
    ref_p85 = float(np.percentile(ref_vals, 85)) if len(ref_vals) > 20 else 220.0
    p85_rank = 0.85 * len(in_ys)
    ramp = np.arange(256, dtype=np.float32)

    renderer = SchematicRenderer(calib)
    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "floor_diff_mask": {},
        "anatomy_heading_cues": {},
        "viterbi_schematic": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {
        "raw_input": {},
        "floor_diff_mask": {},
        "anatomy_heading_cues": {},
        "viterbi_schematic": {},
    }

    cap = cv2.VideoCapture(str(video_path))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fk = str(t)

            # 1. Raw input + mirror ROI
            raw_vis = frame.copy()
            cv2.rectangle(raw_vis, (mx0, my0), (mx1, my1), (0, 255, 255) if stim_on[t] else (160, 180, 90), 2)
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(raw_vis, f"1. Raw Input Frame & Mirror Sync | f={t}", f"t={t/calib.fps:.2f}s | stim={'ON' if stim_on[t] else 'OFF'} | state={'visible' if is_vis[t] else 'occluded'}"))
            stage_imgs["raw_input"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(t / calib.fps, 3), "stimulus": "ON" if stim_on[t] else "OFF"}

            # 4. Floor diff & foreground mask
            cur_r = frame[:, :, 2]
            vals = cur_r[in_ys, in_xs]
            if len(vals) >= 20:
                cdf = np.cumsum(np.bincount(vals, minlength=256))
                cur_p85 = float(np.searchsorted(cdf, p85_rank))
                gain = float(np.clip(cur_p85 / max(ref_p85, 1.0), 0.70, 1.35))
                scaled_bg = cv2.LUT(bg_r_roi, np.clip(ramp * gain + 0.5, 0.0, 255.0).astype(np.uint8))
            else:
                scaled_bg = bg_r_roi
            diff_r = cv2.subtract(scaled_bg, cur_r[y0:y1, x0:x1])
            body_mask = np.zeros_like(diff_r, dtype=np.uint8)
            body_mask[valid_roi & (~shelter_roi) & (diff_r > 42)] = 255
            body_mask[valid_roi & shelter_roi & (diff_r > 35)] = 255
            body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, K_5_ELL)
            sh_closed = cv2.morphologyEx(body_mask, cv2.MORPH_CLOSE, K_11_ELL)
            body_mask[shelter_roi] = sh_closed[shelter_roi]
            body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, K_11_ELL)

            diff_masked = np.where(valid_roi, diff_r, 0).astype(np.uint8)
            heat_roi = cv2.applyColorMap(np.clip(diff_masked.astype(np.float32) * 2.2, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            full_heat = frame.copy()
            full_heat[y0:y1, x0:x1] = cv2.addWeighted(frame[y0:y1, x0:x1], 0.35, heat_roi, 0.65, 0.0)
            c_bm, _ = cv2.findContours(body_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(full_heat[y0:y1, x0:x1], c_bm, -1, (0, 255, 160), 2)
            diff_p = st_dir / f"floor_diff_mask_s{t:06d}.png"
            fg_area = int((body_mask > 0).sum())
            cv2.imwrite(str(diff_p), _stage_banner(full_heat, f"4. Floor-Masked Diff & Body Mask | f={t}", f"fg_area={fg_area}px | max_diff={int(diff_masked.max())}"))
            stage_imgs["floor_diff_mask"][fk] = f"{stem}_stages/{diff_p.name}"
            stage_metrics["floor_diff_mask"][fk] = {"fg_area_px": fg_area, "max_diff": int(diff_masked.max())}

            # 5. Zoomed Anatomy & Heading Cues
            pt_m = project_world_to_img(np.array([[float(x_cm[t]), float(y_cm[t])]]), calib.params, z_plane=MOUSE_Z_CM)[0]
            ux, uy = int(round(pt_m[0])), int(round(pt_m[1]))
            half_crop = 110
            cx0, cx1 = max(0, ux - half_crop), min(calib.width, ux + half_crop)
            cy0, cy1 = max(0, uy - half_crop), min(calib.height, uy + half_crop)
            crop = frame[cy0:cy1, cx0:cx1].copy()
            if cx1 > cx0 and cy1 > cy0:
                if (y1 > cy0 and y0 < cy1) and (x1 > cx0 and x0 < cx1):
                    oy0, oy1 = max(cy0, y0), min(cy1, y1)
                    ox0, ox1 = max(cx0, x0), min(cx1, x1)
                    sub_bm = body_mask[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0]
                    c_sub, _ = cv2.findContours(sub_bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(crop[oy0 - cy0 : oy1 - cy0, ox0 - cx0 : ox1 - cx0], c_sub, -1, (0, 230, 140), 2)
                hrad = math.radians(float(heading_deg[t]))
                pt_h = project_world_to_img(np.array([[float(x_cm[t]) + 4.5 * math.cos(hrad), float(y_cm[t]) + 4.5 * math.sin(hrad)]]), calib.params, z_plane=MOUSE_Z_CM)[0]
                p0_c = (ux - cx0, uy - cy0)
                p1_c = (int(round(pt_h[0])) - cx0, int(round(pt_h[1])) - cy0)
                cv2.circle(crop, p0_c, 5, (0, 255, 120), -1, cv2.LINE_AA)
                cv2.arrowedLine(crop, p0_c, p1_c, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.32)
                crop = cv2.resize(crop, (520, int(round(520 * crop.shape[0] / max(1, crop.shape[1])))), interpolation=cv2.INTER_NEAREST)
            ana_p = st_dir / f"anatomy_heading_cues_s{t:06d}.png"
            cue_info = f"hdg={heading_deg[t]:+.1f}deg"
            if p1 is not None and t < p1.n_frames and p1.cand_n[t] > 0:
                cue_info += f" | tail_conf={float(p1.cand_tail_conf[t, 0]):.2f} | head_conf={float(p1.cand_head_conf[t, 0]):.2f} | ecc={float(p1.cand_ecc[t, 0]):.2f}"
            cv2.imwrite(str(ana_p), _stage_banner(crop, f"5. Torso & 360-deg Heading Cues | f={t}", cue_info, max_w=720))
            stage_imgs["anatomy_heading_cues"][fk] = f"{stem}_stages/{ana_p.name}"
            stage_metrics["anatomy_heading_cues"][fk] = {"heading_deg": round(float(heading_deg[t]), 2)}

            # 6. Final Viterbi & Schematic Output
            out_vis = renderer.render_frame(frame, t, x_cm, y_cm, dist_sh, heading_deg, speed, stim_on, pulse_id, is_vis)
            v_p = st_dir / f"viterbi_schematic_s{t:06d}.png"
            cv2.imwrite(str(v_p), _stage_banner(out_vis, f"6. Viterbi Trajectory & Schematic Output | f={t}", f"x={x_cm[t]:.1f}cm, y={y_cm[t]:.1f}cm, dist_sh={dist_sh[t]:.1f}cm, spd={speed[t]:.1f}cm/s"))
            stage_imgs["viterbi_schematic"][fk] = f"{stem}_stages/{v_p.name}"
            stage_metrics["viterbi_schematic"][fk] = {
                "x_cm": round(float(x_cm[t]), 2),
                "y_cm": round(float(y_cm[t]), 2),
                "speed_cm_s": round(float(speed[t]), 2),
                "distance_to_shelter_cm": round(float(dist_sh[t]), 2),
                "tracking_state": "visible" if is_vis[t] else "occluded",
            }
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "looming",
        "script": str(Path(__file__).resolve()),
        "video": str(video_path.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw Frame & Mirror Sync", "category": "input_sync", "description": "Raw RGB frame overlaid with stimulus mirror ROI.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "arena_calibration", "title": "3D Arena Calibration", "category": "calibration", "description": "Perspective floor wireframe, shelter dome circle, and mirror monitor fit.", "scope": "session", "image": cal_png.name, "metrics": {"rmse_px": round(float(calib.rmse_px), 3), "shelter_xy_cm": f"({calib.shelter_x_cm:.1f}, {calib.shelter_y_cm:.1f})"}},
            {"id": "background_p95", "title": "Background & Floor/Shelter Masks", "category": "background", "description": "p95 session background with valid floor, shelter, and mirror ROI contours.", "scope": "session", "image": f"{stem}_stages/{bg_path.name}"},
            {"id": "floor_diff_mask", "title": "Floor-Masked Diff & Body Mask", "category": "detection", "description": "Gain-normalized floor difference heatmap (reflectivity outside floor excluded).", "scope": "frame", "images": stage_imgs["floor_diff_mask"], "metrics": stage_metrics["floor_diff_mask"]},
            {"id": "anatomy_heading_cues", "title": "Torso & Heading Cues", "category": "anatomy", "description": "Zoomed mouse contour, PCA torso axis, tail/snout cues, and 360-deg heading arrow.", "scope": "frame", "images": stage_imgs["anatomy_heading_cues"], "metrics": stage_metrics["anatomy_heading_cues"]},
            {"id": "viterbi_schematic", "title": "Viterbi Trajectory & Schematic", "category": "temporal", "description": "Smoothed DP trajectory, circular heading output, and rectified arena schematic.", "scope": "frame", "images": stage_imgs["viterbi_schematic"], "metrics": stage_metrics["viterbi_schematic"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "12-panel stratified audit grid across baseline, stimulus, shelter, and max jumps.", "scope": "session", "image": spot_png.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Position, speed, shelter distance, heading, and mirror Blue trace.", "scope": "session", "image": trace_png.name},
        ],
    }
    manifest_path = c_base / f"{stem}_stages.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stages] Wrote {manifest_path} ({len(manifest['stages'])} stages, {len(sel_frames)} frames)")
    return manifest_path


def process_one_video(
    video_path: Path,
    output_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    calibrate_only: bool = False,
    no_video: bool = False,
    from_csv: bool = False,
    skip_existing: bool = False,
    inspect_stages: Optional[str] = None,
) -> str:
    """Run full calibration, tracking, CSV export, verification MP4, and QC plots for one video."""
    out_base = output_dir.resolve() if output_dir is not None else video_path.parent
    c_base = cache_dir.resolve() if cache_dir is not None else (out_base / "_tracking_cache")
    stem = video_path.stem

    csv_path = out_base / f"{stem}_tracked.csv"
    mp4_path = out_base / f"{stem}_tracked.mp4"
    cal_png = c_base / f"{stem}_cal_overlay.png"
    spot_png = c_base / f"{stem}_spotcheck.png"
    trace_png = c_base / f"{stem}_trace_qc.png"
    stages_json = c_base / f"{stem}_stages.json"

    if skip_existing and not calibrate_only:
        st_ok = (inspect_stages is None) or stages_json.is_file()
        if csv_path.is_file() and (no_video or mp4_path.is_file()) and st_ok:
            print(f"[Skip] Outputs already exist for {video_path.name}")
            return stem

    print(f"\n>>> Processing: {video_path}")
    bg_p95, width, height, fps, n_frames, mirror_bbox, mirror_roi = extract_background_and_mirror(video_path)
    calib = calibrate_arena(bg_p95, width, height, fps, n_frames, mirror_bbox, mirror_roi)
    save_calib_overlay(bg_p95, calib, cal_png)

    if calibrate_only:
        return stem

    p1: Optional[Pass1Data] = None
    if from_csv and csv_path.is_file():
        df = pd.read_csv(csv_path)
        x_cm = df["x_cm"].to_numpy(dtype=np.float64)
        y_cm = df["y_cm"].to_numpy(dtype=np.float64)
        dist_sh = df["distance_to_shelter_cm"].to_numpy(dtype=np.float64)
        heading_deg = df["heading_deg"].to_numpy(dtype=np.float64)
        speed = df["speed_cm_s"].to_numpy(dtype=np.float64)
        stim_on = (df["stimulus"] == "ON").to_numpy()
        is_vis = (df["tracking_state"] == "visible").to_numpy()
        # Recompute pulses from stimulus transitions
        on_edges = np.where(stim_on & (~np.r_[False, stim_on[:-1]]))[0]
        off_edges = np.where(stim_on & (~np.r_[stim_on[1:], False]))[0]
        pulses = [(int(a), int(b)) for a, b in zip(on_edges, off_edges)]
        pulse_id = np.zeros(len(x_cm), dtype=np.int32)
        for k, (a, b) in enumerate(pulses, start=1):
            pulse_id[a : b + 1] = ((k - 1) % 5) + 1
        mirror_b = np.zeros(len(x_cm), dtype=np.float32)
    else:
        p1 = pass1_extract(video_path, bg_p95, calib)
        stim_on, pulse_id, pulses = detect_looming_stimulus(p1.mirror_b, calib.fps)
        x_cm, y_cm, dist_sh, heading_deg, speed, is_vis, in_shelter = solve_trajectory_and_heading(p1, calib)
        df = write_csv(csv_path, calib.fps, x_cm, y_cm, dist_sh, heading_deg, speed, stim_on, is_vis, in_shelter)
        mirror_b = p1.mirror_b

    run_audit(df, calib, pulses)
    save_spotcheck_grid(video_path, spot_png, calib, x_cm, y_cm, dist_sh, heading_deg, speed, stim_on, is_vis, pulses)
    save_trace_qc(trace_png, stem, calib, x_cm, y_cm, dist_sh, heading_deg, speed, mirror_b, stim_on, pulses)

    if not no_video:
        render_verification_video(video_path, mp4_path, calib, x_cm, y_cm, dist_sh, heading_deg, speed, stim_on, pulse_id, is_vis)

    if inspect_stages is not None:
        export_stage_bundle(
            video_path=video_path,
            c_base=c_base,
            mp4_path=mp4_path,
            csv_path=csv_path,
            calib=calib,
            bg_p95=bg_p95,
            x_cm=x_cm,
            y_cm=y_cm,
            dist_sh=dist_sh,
            heading_deg=heading_deg,
            speed=speed,
            stim_on=stim_on,
            pulse_id=pulse_id,
            is_vis=is_vis,
            cal_png=cal_png,
            spot_png=spot_png,
            trace_png=trace_png,
            p1=p1,
            inspect_spec=inspect_stages,
        )

    return stem


# =============================================================================
# Step 7: CLI & Lazy-Import Tkinter GUI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distortion-corrected automated looming-escape mouse tracker."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Input video file(s) or folder(s). Omit to launch the interactive GUI.",
    )
    parser.add_argument("--gui", action="store_true", help="Launch interactive Tkinter GUI.")
    parser.add_argument("--no-gui", action="store_true", help="Disable GUI launch (headless CLI mode).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for *_tracked.csv and *_tracked.mp4.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for QC outputs (default: <output-dir>/_tracking_cache).")
    parser.add_argument("--no-video", action="store_true", help="Skip rendering *_tracked.mp4 (CSV + QC only).")
    parser.add_argument("--calibrate-only", action="store_true", help="Run auto-calibration & _cal_overlay.png only.")
    parser.add_argument("--from-csv", action="store_true", help="Reload existing *_tracked.csv and render MP4 + QC.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos whose CSV (and MP4) already exist.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across multiple videos.")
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


class LoomingTrackerGUI:
    """Tkinter/ttk GUI for selecting looming videos, configuring options, and running tracking."""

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

        self.output_dir_var = tk.StringVar(value=out_init)
        self.cache_dir_var = tk.StringVar(value=cache_init)
        self.render_video_var = tk.BooleanVar(value=render_mp4_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.calibrate_only_var = tk.BooleanVar(value=cal_only_init)
        self.from_csv_var = tk.BooleanVar(value=from_csv_init)
        self.workers_var = tk.StringVar(value=workers_init)
        self.count_var = tk.StringVar(value="0 video(s) selected")
        self.status_var = tk.StringVar(value="Ready — select looming video(s) or a folder.")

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

        in_frame = ttk.LabelFrame(main_frame, text="Input Looming Videos", padding=8)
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

        self._lockable_widgets.extend([btn_add_files, btn_add_folder, btn_remove, btn_clear])

        list_container = ttk.Frame(in_frame)
        list_container.grid(row=1, column=0, sticky="nsew")
        list_container.columnconfigure(0, weight=1)
        list_container.rowconfigure(0, weight=1)

        self.listbox = tk.Listbox(list_container, selectmode=tk.EXTENDED, height=7)
        y_scroll = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=self.listbox.yview)
        x_scroll = ttk.Scrollbar(list_container, orient=tk.HORIZONTAL, command=self.listbox.xview)
        self.listbox.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.listbox.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.listbox.bind("<Delete>", self.remove_selected)
        self.listbox.bind("<BackSpace>", self.remove_selected)

        opt_frame = ttk.LabelFrame(main_frame, text="Output & Tracking Options", padding=8)
        opt_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        opt_frame.columnconfigure(1, weight=1)

        ttk.Label(opt_frame, text="Output Folder:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        out_entry = ttk.Entry(opt_frame, textvariable=self.output_dir_var)
        out_entry.grid(row=0, column=1, sticky="ew", pady=3)
        btn_out_browse = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_output_dir)
        btn_out_reset = ttk.Button(opt_frame, text="Alongside Input", command=self._on_reset_output_dir)
        btn_out_browse.grid(row=0, column=2, padx=(6, 4), pady=3)
        btn_out_reset.grid(row=0, column=3, pady=3)

        ttk.Label(opt_frame, text="Cache Folder:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=3)
        cache_entry = ttk.Entry(opt_frame, textvariable=self.cache_dir_var)
        cache_entry.grid(row=1, column=1, sticky="ew", pady=3)
        btn_cache_browse = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_cache_dir)
        btn_cache_reset = ttk.Button(opt_frame, text="Default", command=self._on_reset_cache_dir)
        btn_cache_browse.grid(row=1, column=2, padx=(6, 4), pady=3)
        btn_cache_reset.grid(row=1, column=3, pady=3)

        ttk.Label(
            opt_frame,
            text="(leave Output blank for alongside input; leave Cache blank for <output-dir>/_tracking_cache)",
        ).grid(row=2, column=1, columnspan=3, sticky="w", pady=(0, 6))

        opts_grid = ttk.Frame(opt_frame)
        opts_grid.grid(row=3, column=0, columnspan=4, sticky="ew")

        chk_render = ttk.Checkbutton(opts_grid, text="Render verification MP4", variable=self.render_video_var)
        chk_skip = ttk.Checkbutton(opts_grid, text="Skip existing outputs (--skip-existing)", variable=self.skip_existing_var)
        chk_cal = ttk.Checkbutton(opts_grid, text="Calibrate only (overlay preview)", variable=self.calibrate_only_var)
        chk_from_csv = ttk.Checkbutton(opts_grid, text="Reload existing CSV (--from-csv)", variable=self.from_csv_var)

        chk_render.grid(row=0, column=0, sticky="w", padx=(0, 18), pady=2)
        chk_skip.grid(row=0, column=1, sticky="w", padx=(0, 18), pady=2)
        chk_cal.grid(row=1, column=0, sticky="w", padx=(0, 18), pady=2)
        chk_from_csv.grid(row=1, column=1, sticky="w", padx=(0, 18), pady=2)

        worker_frame = ttk.Frame(opts_grid)
        worker_frame.grid(row=0, column=2, rowspan=2, sticky="e", padx=(12, 0))
        ttk.Label(worker_frame, text="Workers:").pack(side=tk.LEFT, padx=(0, 6))
        max_workers = max(1, os.cpu_count() or 4)
        workers_spin = ttk.Spinbox(worker_frame, from_=1, to=max_workers, textvariable=self.workers_var, width=5)
        workers_spin.pack(side=tk.LEFT)

        self._lockable_widgets.extend(
            [
                out_entry,
                btn_out_browse,
                btn_out_reset,
                cache_entry,
                btn_cache_browse,
                btn_cache_reset,
                chk_render,
                chk_skip,
                chk_cal,
                chk_from_csv,
                workers_spin,
            ]
        )

        run_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        run_frame.grid(row=2, column=0, sticky="nsew")
        run_frame.columnconfigure(0, weight=1)
        run_frame.rowconfigure(2, weight=1)

        ctrl_bar = ttk.Frame(run_frame)
        ctrl_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.btn_run = ttk.Button(ctrl_bar, text="Run Looming Tracking", command=self.start_run)
        self.btn_stop = ttk.Button(ctrl_bar, text="Stop", command=self.stop_run, state=tk.DISABLED)
        self.btn_clear_log = ttk.Button(ctrl_bar, text="Clear Log", command=self._clear_log)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_clear_log.pack(side=tk.LEFT)
        ttk.Label(ctrl_bar, textvariable=self.status_var).pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(run_frame, mode="determinate", maximum=100, value=0)
        self.progress.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        log_box = ttk.Frame(run_frame)
        log_box.grid(row=2, column=0, sticky="nsew")
        log_box.columnconfigure(0, weight=1)
        log_box.rowconfigure(0, weight=1)

        self.log_text = tk.Text(log_box, height=12, wrap=tk.WORD, state=tk.DISABLED, font=("TkFixedFont", 10))
        log_scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

    def _update_count(self) -> None:
        self.count_var.set(f"{len(self.video_paths)} video(s) selected")

    def add_paths(self, paths: List[Path]) -> int:
        added = 0
        for raw_path in paths:
            rp = Path(raw_path).expanduser().resolve()
            if not _is_raw_video(rp) or rp in self._seen_paths:
                continue
            self._seen_paths.add(rp)
            self.video_paths.append(rp)
            self.listbox.insert(self._tk.END, str(rp))
            self.last_dir = rp.parent
            added += 1
        self._update_count()
        return added

    def add_folder_path(self, folder: Path) -> int:
        resolved_dir = Path(folder).expanduser().resolve()
        try:
            found = discover_videos([str(resolved_dir)])
        except FileNotFoundError:
            self._messagebox.showinfo(
                "No Videos Found",
                f"No raw videos (.mp4, .avi, .mov, .mkv) were found in:\n{resolved_dir}",
                parent=self.root,
            )
            return 0
        self.last_dir = resolved_dir
        return self.add_paths(found)

    def remove_selected(self, _event: Any = None) -> None:
        selected = list(self.listbox.curselection())
        if not selected:
            return
        for idx in reversed(selected):
            removed = self.video_paths.pop(idx)
            self._seen_paths.discard(removed)
            self.listbox.delete(idx)
        self._update_count()
        self.status_var.set(f"Removed {len(selected)} item(s) ({len(self.video_paths)} remaining).")

    def clear_videos(self) -> None:
        self.video_paths.clear()
        self._seen_paths.clear()
        self.listbox.delete(0, self._tk.END)
        self._update_count()
        self.status_var.set("Cleared video selection.")

    def _on_add_files(self) -> None:
        picked = self._filedialog.askopenfilenames(
            parent=self.root,
            title="Select Looming Video(s)",
            initialdir=str(self.last_dir),
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.MP4 *.AVI *.MOV *.MKV"),
                ("All files", "*.*"),
            ],
        )
        paths = [Path(p) for p in _parse_splitlist(self.root, picked)]
        if paths:
            added = self.add_paths(paths)
            self.status_var.set(f"Added {added} video(s) ({len(self.video_paths)} total).")

    def _on_add_folder(self) -> None:
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Folder Containing Videos",
            initialdir=str(self.last_dir),
            mustexist=True,
        )
        if picked:
            added = self.add_folder_path(Path(picked))
            if added:
                self.status_var.set(f"Added {added} video(s) from folder ({len(self.video_paths)} total).")

    def _on_browse_output_dir(self) -> None:
        start_dir = self.output_dir_var.get().strip() or str(self.last_dir)
        picked = self._filedialog.askdirectory(parent=self.root, title="Select Output Folder", initialdir=start_dir)
        if picked:
            self.output_dir_var.set(picked)

    def _on_reset_output_dir(self) -> None:
        self.output_dir_var.set("")

    def _on_browse_cache_dir(self) -> None:
        start_dir = self.cache_dir_var.get().strip() or self.output_dir_var.get().strip() or str(self.last_dir)
        picked = self._filedialog.askdirectory(parent=self.root, title="Select Cache Folder", initialdir=start_dir)
        if picked:
            self.cache_dir_var.set(picked)

    def _on_reset_cache_dir(self) -> None:
        self.cache_dir_var.set("")

    def _clear_log(self) -> None:
        self.log_text.configure(state=self._tk.NORMAL)
        self.log_text.delete("1.0", self._tk.END)
        self.log_text.configure(state=self._tk.DISABLED)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=self._tk.NORMAL)
        self.log_text.insert(self._tk.END, text)
        self.log_text.see(self._tk.END)
        self.log_text.configure(state=self._tk.DISABLED)

    def _set_running_state(self, running: bool) -> None:
        tk = self._tk
        state = tk.DISABLED if running else tk.NORMAL
        self.btn_run.configure(state=state)
        self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)
        for widget in self._lockable_widgets:
            widget.configure(state=state)

    def build_command(self) -> List[str]:
        if not self.video_paths:
            raise ValueError("Please select at least one video file or folder.")
        try:
            workers = int(self.workers_var.get().strip())
        except ValueError as exc:
            raise ValueError("Workers must be an integer >= 1.") from exc
        if workers < 1:
            raise ValueError("Workers must be >= 1.")

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--no-gui",
            *[str(p) for p in self.video_paths],
            "--workers",
            str(workers),
        ]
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
        return cmd

    def _reader_thread(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                self._queue.put(("line", line))
            proc.stdout.close()
        except Exception as exc:
            self._queue.put(("line", f"[gui-error] Failed reading output: {exc}\n"))
        finally:
            rc = proc.wait()
            self._queue.put(("done", rc))

    def start_run(self) -> None:
        if self._proc is not None:
            return
        try:
            cmd = self.build_command()
        except ValueError as exc:
            self._messagebox.showerror("Invalid Settings", str(exc), parent=self.root)
            return

        self._user_stopped = False
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._set_running_state(True)
        self.progress.configure(mode="indeterminate", maximum=100, value=0)
        self.progress.start(12)
        self.status_var.set(f"Tracking {len(self.video_paths)} video(s)...")
        self._append_log(f"[start] Tracking {len(self.video_paths)} video(s)...\n")

        popen_kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
        except Exception as exc:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
            self._set_running_state(False)
            self.status_var.set("Failed to launch tracking process.")
            self._messagebox.showerror("Launch Failed", str(exc), parent=self.root)
            return

        threading.Thread(target=self._reader_thread, args=(self._proc,), daemon=True).start()
        self._poll_job = self.root.after(50, self._poll_queue)

    def _poll_queue(self) -> None:
        finished_rc: Optional[int] = None
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                self._append_log(str(payload))
            elif kind == "done":
                finished_rc = int(payload)

        if finished_rc is not None:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=100 if finished_rc == 0 else 0)
            self._set_running_state(False)
            self._proc = None
            self._poll_job = None
            if self._user_stopped:
                self.status_var.set("Stopped by user.")
                self._append_log("[stopped] Tracking stopped by user.\n")
            elif finished_rc == 0:
                self.status_var.set("Completed successfully.")
            else:
                self.status_var.set(f"Finished with errors (exit code {finished_rc}).")
            return

        if not self._closing and self._proc is not None:
            self._poll_job = self.root.after(50, self._poll_queue)

    def stop_run(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._user_stopped = True
        self.status_var.set("Stopping...")
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    def on_close(self) -> None:
        self._closing = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self.stop_run()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    if os.name != "nt":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    pass
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self.root.destroy()


def launch_gui(initial_args: Optional[argparse.Namespace] = None) -> int:
    """Launch the interactive Tkinter GUI for looming tracking."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("Looming Escape Behavior Tracker")
    root.geometry("780x650")
    root.minsize(640, 520)

    app = LoomingTrackerGUI(root, initial_args=initial_args)
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    try:
        root.lift()
        root.attributes("-topmost", True)
        root.after(200, lambda: root.attributes("-topmost", False))
    except Exception:
        pass

    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    _install_sigterm_handler()

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gui and args.no_gui:
        parser.error("--gui and --no-gui cannot be used together")
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    if args.gui or (not args.inputs and not args.no_gui):
        return launch_gui(args)
    if not args.inputs:
        raise SystemExit("No input video files or folders provided (and --no-gui specified).")

    videos = discover_videos(args.inputs)
    print(f"Discovered {len(videos)} video(s):")
    for vp in videos:
        print(f"  - {vp}")

    workers = max(1, min(args.workers, len(videos)))
    if workers == 1:
        for vp in videos:
            process_one_video(
                video_path=vp,
                output_dir=args.output_dir,
                cache_dir=args.cache_dir,
                calibrate_only=args.calibrate_only,
                no_video=args.no_video,
                from_csv=args.from_csv,
                skip_existing=args.skip_existing,
                inspect_stages=args.inspect_stages,
            )
    else:
        print(f"Processing {len(videos)} videos across {workers} workers...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    process_one_video,
                    vp,
                    args.output_dir,
                    args.cache_dir,
                    args.calibrate_only,
                    args.no_video,
                    args.from_csv,
                    args.skip_existing,
                    args.inspect_stages,
                )
                for vp in videos
            ]
            for fut in concurrent.futures.as_completed(futs):
                done_tag = fut.result()
                print(f"[{done_tag}] Worker finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
