"""Standalone local CPU tracker for the Mouse-Cricket Predation assay.

Auto-calibrates 3D camera intrinsics, radial distortion, and 3D pose directly
from the rectangular arena floor seams (45 cm x 38 cm, origin (0, 0) at
lower-left interior floor corner) without hardcoded pixel coordinates, manual
labels, or runtime LLM/API calls.

Tracks both the predator mouse (torso, nose, heading, speed) and cricket prey
(position, speed, jump-tolerant association, occluded linear interpolation, and
post-capture absence) across diverse camera crops, lens distortions, and
reflective-wall viewpoints.

Usage:
  python track_predation_mouse.py                          # opens GUI selector
  python track_predation_mouse.py --gui                    # explicitly opens GUI
  python track_predation_mouse.py path/to/video.mp4
  python track_predation_mouse.py path/to/folder --workers 3 --skip-existing

Outputs (beside each input video, or inside --output-dir):
  - <stem>_tracked.csv            Per-frame mouse & cricket kinematics + states
  - <stem>_tracked.mp4            Side-by-side raw overlay + rectified schematic & HUD
  - _tracking_cache/
      <stem>_cal_overlay.png      Auto-calibrated floor grid & undistorted warp
      <stem>_spotcheck.png        4x3 dual-panel visual audit grid
      <stem>_trace_qc.png         Full-session trajectories, speeds, distance & heading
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

ARENA_W_CM = 45.0
ARENA_H_CM = 38.0
MOUSE_Z_CM = 1.5
CRICKET_Z_CM = 0.0

TOP_K_MOUSE = 4
ST_MOUSE_OCC = TOP_K_MOUSE
TOP_K_CRICKET = 6
ST_CRICKET_ABS = TOP_K_CRICKET

K_3_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K_5_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _odd_int(val: float, minimum: int = 3) -> int:
    k = max(minimum, int(round(val)))
    return k if k % 2 == 1 else k + 1


def _ell_kernel(diameter: int) -> np.ndarray:
    d = max(3, int(diameter))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


@dataclass
class CalibrationData:
    """Auto-calibrated 3D camera, floor/mouse LUTs, and scale metrics."""

    width: int
    height: int
    fps: float
    n_frames: int
    params: np.ndarray                 # [f, cx, cy, k1, k2, pitch_x, tilt_y, roll_z, cam_x, cam_y, cam_z]
    lut_floor: np.ndarray              # (H, W, 2) world cm at Z=0
    lut_mouse: np.ndarray              # (H, W, 2) world cm at Z=MOUSE_Z_CM
    valid_floor_mask: np.ndarray       # bool (H, W)
    inner_floor_mask: np.ndarray       # bool (H, W)
    mouse_floor_mask: np.ndarray       # bool (H, W) slightly dilated floor for seam-touching mouse
    active_bbox: Tuple[int, int, int, int]  # (ax0, ay0, ax1, ay1) non-black viewport
    px_per_cm: float
    px2_per_cm2: float
    rmse_px: float
    left_pts: np.ndarray
    right_pts: np.ndarray
    top_pts: np.ndarray
    bot_pts: np.ndarray


@dataclass
class Pass1Data:
    """Per-frame extracted mouse and cricket candidates plus heading cues."""

    n_frames: int
    # Mouse candidates (N, TOP_K_MOUSE)
    m_x: np.ndarray
    m_y: np.ndarray
    m_q: np.ndarray
    m_axis: np.ndarray
    m_ecc: np.ndarray
    m_tail_rad: np.ndarray
    m_tail_conf: np.ndarray
    m_head_rad: np.ndarray
    m_head_conf: np.ndarray
    m_tip_pos_x: np.ndarray
    m_tip_pos_y: np.ndarray
    m_tip_neg_x: np.ndarray
    m_tip_neg_y: np.ndarray
    m_n: np.ndarray
    # Cricket candidates (N, TOP_K_CRICKET)
    c_x: np.ndarray
    c_y: np.ndarray
    c_q: np.ndarray
    c_max_diff: np.ndarray
    c_min_gray: np.ndarray
    c_area_cm2: np.ndarray
    c_n: np.ndarray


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
                    for fn in sorted(filenames):
                        _add(Path(root) / fn)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")

    if not found:
        raise FileNotFoundError(f"No raw videos found in inputs: {list(inputs)}")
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
# Step 1: p95 Background & 3D Arena Floor Calibration
# =============================================================================

def extract_background_and_occupancy(
    video_path: Path,
) -> Tuple[np.ndarray, np.ndarray, int, int, float, int]:
    """Compute p95 grayscale background and very-dark mouse occupancy mask."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    n_sample = min(150, max(16, n_frames))
    sample_idxs = np.unique(np.linspace(0, max(0, n_frames - 1), n_sample, dtype=int))
    sampled: List[np.ndarray] = []
    for fi in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok and fr is not None:
            sampled.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()

    if len(sampled) < 8:
        raise RuntimeError(f"Too few readable frames ({len(sampled)}) in {video_path}")

    stack = np.stack(sampled, axis=0)
    bg_p95 = np.percentile(stack, 95, axis=0).astype(np.uint8)

    # Active non-black viewport
    nonblack = (bg_p95 > 20).astype(np.uint8)
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(nonblack)
    if n_l <= 1:
        raise RuntimeError(f"No non-black region found in {video_path}")
    bi = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    active = lbl == bi
    aw = int(st[bi, cv2.CC_STAT_WIDTH])
    ah = int(st[bi, cv2.CC_STAT_HEIGHT])
    min_occ_area = max(80, int(0.0008 * aw * ah))

    # Very-dark mouse occupancy (excludes fainter wall reflections)
    m_occ = np.zeros((height, width), dtype=bool)
    bg_i16 = bg_p95.astype(np.int16)
    for k in range(len(stack)):
        fr_g = stack[k]
        diff = bg_i16 - fr_g.astype(np.int16)
        m = ((fr_g < 65) & (diff > 65) & active).astype(np.uint8)
        mnl, ml, mst, _ = cv2.connectedComponentsWithStats(m)
        if mnl > 1:
            mbi = 1 + int(np.argmax(mst[1:, cv2.CC_STAT_AREA]))
            if int(mst[mbi, cv2.CC_STAT_AREA]) >= min_occ_area:
                m_occ |= ml == mbi

    return bg_p95, m_occ, width, height, fps, n_frames


def _find_line_candidates(
    score_map: np.ndarray,
    axis: str,
    pos_range: Tuple[int, int],
    perp_range: Tuple[int, int],
    slopes: np.ndarray,
) -> List[Tuple[float, int, float]]:
    """Find NMS-filtered tilted seam line peaks along horizontal ('h') or vertical ('v') bands."""
    h, w = score_map.shape
    p0, p1 = int(perp_range[0]), int(perp_range[1])
    if p1 <= p0 + 10:
        return []
    p_mid = 0.5 * (p0 + p1)
    coords = np.arange(p0, p1, 2, dtype=np.float32)
    coords_i = coords.astype(np.int32)
    pos_lo = max(0, int(pos_range[0]))
    pos_hi = min((h - 1) if axis == "h" else (w - 1), int(pos_range[1]))
    if pos_hi <= pos_lo:
        return []

    best_per_pos: List[Tuple[int, float, float]] = []
    for pos in range(pos_lo, pos_hi + 1):
        best_s = -1.0
        best_sl = 0.0
        for sl in slopes:
            vals = pos + float(sl) * (coords - p_mid)
            vi = np.round(vals).astype(np.int32)
            if axis == "h":
                ok = (vi >= 0) & (vi < h)
                if int(np.count_nonzero(ok)) < 10:
                    continue
                sc = float(score_map[vi[ok], coords_i[ok]].mean())
            else:
                ok = (vi >= 0) & (vi < w)
                if int(np.count_nonzero(ok)) < 10:
                    continue
                sc = float(score_map[coords_i[ok], vi[ok]].mean())
            if sc > best_s:
                best_s = sc
                best_sl = float(sl)
        best_per_pos.append((pos, best_sl, best_s))

    arr_sc = np.array([x[2] for x in best_per_pos], dtype=np.float64)
    peaks: List[Tuple[float, int, float]] = []
    for i, (pos, sl, sc) in enumerate(best_per_pos):
        lo = max(0, i - 10)
        hi = min(len(best_per_pos), i + 11)
        if sc >= float(arr_sc[lo:hi].max()) and sc > 0.0:
            peaks.append((sc, pos, sl))
    peaks.sort(reverse=True)
    return peaks


def _sample_seam_subpixel(
    score_map: np.ndarray,
    axis: str,
    base_pos: float,
    base_sl: float,
    p_mid: float,
    p_lo: float,
    p_hi: float,
    half_win: int = 7,
) -> np.ndarray:
    """Sample parabolic sub-pixel seam peaks every 4 px within +-half_win of a guide line."""
    pts: List[Tuple[float, float]] = []
    h, w = score_map.shape
    limit = h if axis == "h" else w
    for coord in range(int(round(p_lo)), int(round(p_hi)), 4):
        pred = base_pos + base_sl * (coord - p_mid)
        lo_i = max(1, int(round(pred - half_win)))
        hi_i = min(limit - 2, int(round(pred + half_win)))
        if hi_i <= lo_i + 2:
            continue
        prof = score_map[lo_i : hi_i + 1, coord] if axis == "h" else score_map[coord, lo_i : hi_i + 1]
        k = int(np.argmax(prof))
        if float(prof[k]) < 15.0:
            continue
        idx_f = float(lo_i + k)
        if 0 < k < len(prof) - 1:
            y0, y1, y2 = float(prof[k - 1]), float(prof[k]), float(prof[k + 1])
            den = y0 - 2.0 * y1 + y2
            if abs(den) > 1e-6:
                idx_f += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
        pts.append((float(coord), idx_f) if axis == "h" else (idx_f, float(coord)))
    return np.array(pts, dtype=np.float64)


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
    thresh = max(2.0, 3.0 * max(mad, 0.25))
    keep = resid <= thresh
    return pts[keep] if int(np.count_nonzero(keep)) >= 8 else pts


def calibrate_arena(
    bg_p95: np.ndarray,
    m_occ: np.ndarray,
    width: int,
    height: int,
    fps: float,
    n_frames: int,
) -> CalibrationData:
    """Auto-detect floor seams and calibrate 3D pinhole + radial distortion camera."""
    nonblack = (bg_p95 > 20).astype(np.uint8)
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(nonblack)
    bi = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    active = (lbl == bi).astype(np.uint8)
    ax0, ay0 = int(st[bi, cv2.CC_STAT_LEFT]), int(st[bi, cv2.CC_STAT_TOP])
    aw, ah = int(st[bi, cv2.CC_STAT_WIDTH]), int(st[bi, cv2.CC_STAT_HEIGHT])
    ax1, ay1 = ax0 + aw - 1, ay0 + ah - 1

    # Erode only against black borders (keep image edges valid if uncropped)
    pad_nb = np.pad(active, 5, mode="edge")
    valid_edge = cv2.erode(pad_nb, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))[5:-5, 5:-5] > 0

    if np.any(m_occ):
        mys, mxs = np.where(m_occ)
        mx0, mx1, my0, my1 = int(mxs.min()), int(mxs.max()), int(mys.min()), int(mys.max())
    else:
        mx0, mx1, my0, my1 = ax0 + aw // 8, ax1 - aw // 8, ay0 + ah // 8, ay1 - ah // 8

    bg_s = cv2.GaussianBlur(bg_p95.astype(np.float32), (3, 3), 0.7)
    gx = cv2.Sobel(bg_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bg_s, cv2.CV_32F, 0, 1, ksize=3)
    bh_x = cv2.morphologyEx(bg_p95, cv2.MORPH_BLACKHAT, np.ones((1, 11), np.uint8)).astype(np.float32)
    bh_y = cv2.morphologyEx(bg_p95, cv2.MORPH_BLACKHAT, np.ones((11, 1), np.uint8)).astype(np.float32)

    sc_v = (np.abs(gx) + 2.5 * bh_x) * valid_edge
    sc_top = (np.maximum(gy, 0.0) + 0.5 * np.abs(gy) + 2.5 * bh_y) * valid_edge
    sc_bot = (np.maximum(-gy, 0.0) + 0.5 * np.abs(gy) + 2.5 * bh_y) * valid_edge

    x_span_lo = max(ax0 + int(0.15 * aw), mx0 + 10)
    x_span_hi = min(ax1 - int(0.15 * aw), mx1 - 10)
    if x_span_hi - x_span_lo < 60:
        x_span_lo, x_span_hi = ax0 + int(0.20 * aw), ax1 - int(0.20 * aw)

    slopes_h = np.linspace(-0.08, 0.08, 17)
    t_peaks = _find_line_candidates(
        sc_top, "h", (ay0 + 3, min(my0 + 18, ay0 + int(0.35 * ah))), (x_span_lo, x_span_hi), slopes_h
    )
    b_peaks = _find_line_candidates(
        sc_bot, "h", (max(my1 - 18, ay1 - int(0.35 * ah)), ay1 - 2), (x_span_lo, x_span_hi), slopes_h
    )
    if not t_peaks or not b_peaks:
        raise RuntimeError("Could not detect top/bottom arena floor seams.")

    _, top_y, top_sl = t_peaks[0]
    _, bot_y, bot_sl = b_peaks[0]
    floor_h_est = max(20.0, float(bot_y - top_y))

    y_span_lo = int(top_y + 0.12 * floor_h_est)
    y_span_hi = int(bot_y - 0.12 * floor_h_est)
    slopes_v = np.linspace(-0.12, 0.12, 25)
    l_peaks = _find_line_candidates(
        sc_v, "v", (ax0 + 3, min(mx0 + 20, ax0 + int(0.40 * aw))), (y_span_lo, y_span_hi), slopes_v
    )
    r_peaks = _find_line_candidates(
        sc_v, "v", (max(mx1 - 20, ax1 - int(0.40 * aw)), ax1 - 3), (y_span_lo, y_span_hi), slopes_v
    )

    best_pair: Optional[Tuple[int, float, int, float]] = None
    best_pair_sc = -1e18
    for lsc, lx, lsl in l_peaks[:6]:
        for rsc, rx, rsl in r_peaks[:6]:
            fw = rx - lx
            ar = fw / floor_h_est
            if not (1.00 <= ar <= 1.50):
                continue
            if lx > mx0 + 18 or rx < mx1 - 18:
                continue
            ar_pen = abs(ar - 1.26) * 40.0
            cx_m = int(0.5 * (lx + rx))
            c_med = float(np.median(bg_p95[y_span_lo:y_span_hi, max(0, cx_m - 30) : min(width, cx_m + 30)]))
            l_in = float(np.median(bg_p95[y_span_lo:y_span_hi, min(width - 1, lx + 6) : min(width, lx + 20)]))
            r_in = float(np.median(bg_p95[y_span_lo:y_span_hi, max(0, rx - 20) : max(1, rx - 6)]))
            wall_pen = max(0.0, c_med - l_in - 12.0) * 1.5 + max(0.0, c_med - r_in - 12.0) * 1.5
            tot = lsc + rsc - ar_pen - wall_pen
            if tot > best_pair_sc:
                best_pair_sc = tot
                best_pair = (lx, lsl, rx, rsl)

    if best_pair is None:
        if not l_peaks or not r_peaks:
            raise RuntimeError("Could not detect left/right arena floor seams.")
        _, lx, lsl = l_peaks[0]
        _, rx, rsl = r_peaks[0]
    else:
        lx, lsl, rx, rsl = best_pair

    pad_end = max(6, int(round(0.03 * (rx - lx))))
    t_pts_raw = _sample_seam_subpixel(sc_top, "h", top_y, top_sl, 0.5 * (x_span_lo + x_span_hi), lx + pad_end, rx - pad_end)
    b_pts_raw = _sample_seam_subpixel(sc_bot, "h", bot_y, bot_sl, 0.5 * (x_span_lo + x_span_hi), lx + pad_end, rx - pad_end)
    l_pts_raw = _sample_seam_subpixel(sc_v, "v", lx, lsl, 0.5 * (y_span_lo + y_span_hi), top_y + pad_end, bot_y - pad_end)
    r_pts_raw = _sample_seam_subpixel(sc_v, "v", rx, rsl, 0.5 * (y_span_lo + y_span_hi), top_y + pad_end, bot_y - pad_end)

    top_pts = _reject_quad_outliers(t_pts_raw, dep_axis=1)
    bot_pts = _reject_quad_outliers(b_pts_raw, dep_axis=1)
    left_pts = _reject_quad_outliers(l_pts_raw, dep_axis=0)
    right_pts = _reject_quad_outliers(r_pts_raw, dep_axis=0)

    if min(len(left_pts), len(right_pts), len(top_pts), len(bot_pts)) < 8:
        raise RuntimeError(
            f"Insufficient seam points: L={len(left_pts)}, R={len(right_pts)}, T={len(top_pts)}, B={len(bot_pts)}"
        )

    def eval_residuals(
        p: np.ndarray, lp: np.ndarray, rp: np.ndarray, tp: np.ndarray, bp: np.ndarray
    ) -> np.ndarray:
        wl = unproject_img_to_world(lp, p, 0.0)
        wr = unproject_img_to_world(rp, p, 0.0)
        wt = unproject_img_to_world(tp, p, 0.0)
        wb = unproject_img_to_world(bp, p, 0.0)
        el = project_world_to_img(np.column_stack([np.zeros(len(wl)), wl[:, 1]]), p) - lp
        er = project_world_to_img(np.column_stack([np.full(len(wr), ARENA_W_CM), wr[:, 1]]), p) - rp
        et = project_world_to_img(np.column_stack([wt[:, 0], np.full(len(wt), ARENA_H_CM)]), p) - tp
        eb = project_world_to_img(np.column_stack([wb[:, 0], np.zeros(len(wb))]), p) - bp
        return np.concatenate([el.ravel(), er.ravel(), et.ravel(), eb.ravel()])

    f0 = max(300.0, float(rx - lx) * 1.4)
    cx0, cy0 = 0.5 * (lx + rx), 0.5 * (top_y + bot_y)
    camz0 = f0 * ARENA_W_CM / max(float(rx - lx), 50.0)
    lo = np.array([180.0, 0.0, 0.0, -0.45, -0.20, -0.65, -0.65, -0.25, -60.0, -90.0, 25.0])
    hi = np.array([2500.0, float(width), float(height), 0.30, 0.20, 0.65, 0.65, 0.25, 105.0, 115.0, 250.0])

    best_res = None
    for camy0 in (-30.0, 19.0, 65.0):
        p0 = np.array([f0, cx0, cy0, -0.05, 0.0, 0.0, 0.0, 0.0, ARENA_W_CM * 0.5, camy0, camz0])
        res = least_squares(
            eval_residuals,
            p0,
            args=(left_pts, right_pts, top_pts, bot_pts),
            method="trf",
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=1.5,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    p = best_res.x
    err1 = eval_residuals(p, left_pts, right_pts, top_pts, bot_pts).reshape(-1, 2)
    d1 = np.linalg.norm(err1, axis=1)
    nl_, nr_, nt_ = len(left_pts), len(right_pts), len(top_pts)
    kl = d1[:nl_] <= 2.5
    kr = d1[nl_ : nl_ + nr_] <= 2.5
    kt = d1[nl_ + nr_ : nl_ + nr_ + nt_] <= 2.5
    kb = d1[nl_ + nr_ + nt_ :] <= 2.5
    if min(int(kl.sum()), int(kr.sum()), int(kt.sum()), int(kb.sum())) >= 8:
        left_pts = left_pts[kl]
        right_pts = right_pts[kr]
        top_pts = top_pts[kt]
        bot_pts = bot_pts[kb]
        res2 = least_squares(
            eval_residuals,
            p,
            args=(left_pts, right_pts, top_pts, bot_pts),
            method="trf",
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=1.0,
        )
        p = res2.x

    err2 = eval_residuals(p, left_pts, right_pts, top_pts, bot_pts).reshape(-1, 2)
    dists = np.linalg.norm(err2, axis=1)
    rmse_px = float(np.sqrt(np.mean(dists ** 2)))

    yy, xx = np.mgrid[0:height, 0:width]
    pix = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
    lut_floor = unproject_img_to_world(pix, p, z_plane=0.0).reshape(height, width, 2).astype(np.float32)
    lut_mouse = unproject_img_to_world(pix, p, z_plane=MOUSE_Z_CM).reshape(height, width, 2).astype(np.float32)

    valid_floor = (
        (active > 0)
        & (lut_floor[:, :, 0] >= 0.0)
        & (lut_floor[:, :, 0] <= ARENA_W_CM)
        & (lut_floor[:, :, 1] >= 0.0)
        & (lut_floor[:, :, 1] <= ARENA_H_CM)
    )
    floor_area_px = float(np.count_nonzero(valid_floor))
    px_per_cm = math.sqrt(max(floor_area_px, 1.0) / (ARENA_W_CM * ARENA_H_CM))
    px2_per_cm2 = px_per_cm * px_per_cm

    inner_floor = (
        valid_floor
        & (lut_floor[:, :, 0] >= 1.5)
        & (lut_floor[:, :, 0] <= ARENA_W_CM - 1.5)
        & (lut_floor[:, :, 1] >= 1.5)
        & (lut_floor[:, :, 1] <= ARENA_H_CM - 1.5)
    )

    dil_r = _odd_int(0.5 * px_per_cm, minimum=3)
    mouse_floor = (cv2.dilate(valid_floor.astype(np.uint8) * 255, _ell_kernel(dil_r)) > 0) & (active > 0)

    print(
        f"[Calib] L={len(left_pts)} R={len(right_pts)} T={len(top_pts)} B={len(bot_pts)} | "
        f"f={p[0]:.1f} k1={p[3]:+.3f} cam=({p[8]:.1f},{p[9]:.1f},{p[10]:.1f})cm | "
        f"scale={px_per_cm:.2f}px/cm | RMSE={rmse_px:.3f}px (med={np.median(dists):.3f}px)"
    )
    if rmse_px >= 2.5:
        raise RuntimeError(f"Calibration RMSE too high: {rmse_px:.3f} px >= 2.5 px")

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
        mouse_floor_mask=mouse_floor,
        active_bbox=(ax0, ay0, ax1, ay1),
        px_per_cm=px_per_cm,
        px2_per_cm2=px2_per_cm2,
        rmse_px=rmse_px,
        left_pts=left_pts,
        right_pts=right_pts,
        top_pts=top_pts,
        bot_pts=bot_pts,
    )


def save_calib_overlay(bg_p95: np.ndarray, calib: CalibrationData, out_path: Path) -> None:
    """Save calibration overlay (top: distorted grid + inliers, bottom: rectified 45x38 cm floor)."""
    overlay = cv2.cvtColor(bg_p95, cv2.COLOR_GRAY2BGR)
    ax0, ay0, ax1, ay1 = calib.active_bbox
    cv2.rectangle(overlay, (ax0, ay0), (ax1, ay1), (255, 180, 0), 1)

    for val in range(0, int(ARENA_W_CM) + 1, 5):
        s = np.linspace(0.0, ARENA_H_CM, 40)
        c = np.full_like(s, float(val))
        col = (0, 255, 0) if val in (0, 45) else (0, 210, 255)
        th = 2 if val in (0, 45) else 1
        pts_v = project_world_to_img(np.column_stack([c, s]), calib.params).astype(np.int32)
        cv2.polylines(overlay, [pts_v], False, col, th, cv2.LINE_AA)
    for val in range(0, int(ARENA_H_CM) + 1, 5):
        s = np.linspace(0.0, ARENA_W_CM, 50)
        c = np.full_like(s, float(val))
        col = (0, 255, 0) if val in (0, 38) else (0, 210, 255)
        th = 2 if val in (0, 38) else 1
        pts_h = project_world_to_img(np.column_stack([s, c]), calib.params).astype(np.int32)
        cv2.polylines(overlay, [pts_h], False, col, th, cv2.LINE_AA)

    for arr in (calib.left_pts, calib.right_pts, calib.top_pts, calib.bot_pts):
        for x, y in arr[::2]:
            cv2.circle(overlay, (int(round(x)), int(round(y))), 2, (255, 0, 255), -1)

    orig = project_world_to_img(np.array([[0.0, 0.0]]), calib.params)[0]
    cv2.circle(overlay, (int(round(orig[0])), int(round(orig[1]))), 5, (0, 0, 255), -1)
    cv2.putText(
        overlay,
        f"RMSE={calib.rmse_px:.3f}px  scale={calib.px_per_cm:.2f}px/cm  f={calib.params[0]:.0f}px",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Undistorted 450x380 warp (10 px/cm)
    uw, uh = 450, 380
    gx, gy = np.meshgrid(np.linspace(0.0, ARENA_W_CM, uw), np.linspace(ARENA_H_CM, 0.0, uh))
    src_px = project_world_to_img(np.column_stack([gx.ravel(), gy.ravel()]), calib.params, 0.0).reshape(uh, uw, 2).astype(np.float32)
    warped = cv2.remap(cv2.cvtColor(bg_p95, cv2.COLOR_GRAY2BGR), src_px[:, :, 0], src_px[:, :, 1], cv2.INTER_LINEAR)
    for cm in range(5, int(ARENA_W_CM), 5):
        px = int(round(cm * 10.0))
        cv2.line(warped, (px, 0), (px, uh - 1), (0, 210, 255), 1)
    for cm in range(5, int(ARENA_H_CM), 5):
        py = int(round((ARENA_H_CM - cm) * 10.0))
        cv2.line(warped, (0, py), (uw - 1, py), (0, 210, 255), 1)

    bot_band = np.full((uh + 40, calib.width, 3), (22, 24, 28), dtype=np.uint8)
    x_off = max(0, (calib.width - uw) // 2)
    bot_band[28 : 28 + uh, x_off : x_off + uw] = warped
    cv2.putText(
        bot_band,
        "Undistorted 45x38 cm Floor (Z=0, 10 px/cm, origin (0,0) bottom-left)",
        (x_off, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 140),
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([overlay, bot_band]))
    print(f"[Calib] Saved verification overlay -> {out_path}")


# =============================================================================
# Step 2: Pass 1 Candidate Extraction (Mouse + Heading Cues + Cricket)
# =============================================================================

def pass1_extract(video_path: Path, bg_p95: np.ndarray, calib: CalibrationData) -> Pass1Data:
    """Sequential single-pass extraction of mouse torso/heading cues and cricket candidates."""
    t0 = time.perf_counter()
    h, w = calib.height, calib.width
    n_frames = calib.n_frames
    px_cm = calib.px_per_cm
    px2_cm2 = calib.px2_per_cm2

    ys_f, xs_f = np.where(calib.mouse_floor_mask)
    y0 = max(0, int(ys_f.min()) - 2)
    y1 = min(h, int(ys_f.max()) + 3)
    x0 = max(0, int(xs_f.min()) - 2)
    x1 = min(w, int(xs_f.max()) + 3)

    valid_roi = calib.valid_floor_mask[y0:y1, x0:x1]
    mouse_roi = calib.mouse_floor_mask[y0:y1, x0:x1]
    bg_roi = bg_p95[y0:y1, x0:x1]

    # Strided clear-floor samples for fast illumination gain
    sub_mask = calib.inner_floor_mask[y0:y1:3, x0:x1:3]
    in_ys_s, in_xs_s = np.where(sub_mask)
    in_ys = in_ys_s * 3 + y0
    in_xs = in_xs_s * 3 + x0
    ref_vals = bg_p95[in_ys, in_xs]
    ref_p85 = float(np.percentile(ref_vals, 85)) if len(ref_vals) > 20 else 170.0
    p85_rank = 0.85 * len(in_ys)
    ramp = np.arange(256, dtype=np.float32)

    # Scale-invariant morphological kernels
    k_body_open = _ell_kernel(_odd_int(0.75 * px_cm, minimum=3))
    k_thick_open = _ell_kernel(_odd_int(1.0 * px_cm, minimum=5))
    k_dark_open = _ell_kernel(_odd_int(0.45 * px_cm, minimum=3))
    k_ring = _ell_kernel(_odd_int(0.90 * px_cm, minimum=5))
    k_c_close = K_3_ELL

    # Mouse physical thresholds
    min_mouse_area_px = max(80.0, 4.5 * px2_cm2)
    max_mouse_area_px = 55.0 * px2_cm2
    min_dt_px = max(3.0, 0.58 * px_cm)
    tail_pad_px = max(35, int(round(12.0 * px_cm)))
    min_tail_area_px = max(10, int(round(0.30 * px2_cm2)))

    # Cricket physical thresholds
    min_crick_area_px = max(5.0, 0.10 * px2_cm2)
    max_crick_area_px = 4.8 * px2_cm2

    # Output buffers
    m_x = np.full((n_frames, TOP_K_MOUSE), np.nan, dtype=np.float32)
    m_y = np.full((n_frames, TOP_K_MOUSE), np.nan, dtype=np.float32)
    m_q = np.full((n_frames, TOP_K_MOUSE), -1e9, dtype=np.float32)
    m_axis = np.zeros((n_frames, TOP_K_MOUSE), dtype=np.float32)
    m_ecc = np.zeros((n_frames, TOP_K_MOUSE), dtype=np.float32)
    m_tail_rad = np.zeros((n_frames, TOP_K_MOUSE), dtype=np.float32)
    m_tail_conf = np.zeros((n_frames, TOP_K_MOUSE), dtype=np.float32)
    m_head_rad = np.zeros((n_frames, TOP_K_MOUSE), dtype=np.float32)
    m_head_conf = np.zeros((n_frames, TOP_K_MOUSE), dtype=np.float32)
    m_tip_pos_x = np.full((n_frames, TOP_K_MOUSE), np.nan, dtype=np.float32)
    m_tip_pos_y = np.full((n_frames, TOP_K_MOUSE), np.nan, dtype=np.float32)
    m_tip_neg_x = np.full((n_frames, TOP_K_MOUSE), np.nan, dtype=np.float32)
    m_tip_neg_y = np.full((n_frames, TOP_K_MOUSE), np.nan, dtype=np.float32)
    m_n = np.zeros(n_frames, dtype=np.int16)

    c_x = np.full((n_frames, TOP_K_CRICKET), np.nan, dtype=np.float32)
    c_y = np.full((n_frames, TOP_K_CRICKET), np.nan, dtype=np.float32)
    c_q = np.full((n_frames, TOP_K_CRICKET), -1e9, dtype=np.float32)
    c_max_diff = np.zeros((n_frames, TOP_K_CRICKET), dtype=np.float32)
    c_min_gray = np.zeros((n_frames, TOP_K_CRICKET), dtype=np.float32)
    c_area_cm2 = np.zeros((n_frames, TOP_K_CRICKET), dtype=np.float32)
    c_n = np.zeros(n_frames, dtype=np.int16)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Pass 1: {video_path}")

    scaled_bg_roi = bg_roi.copy()
    prev_mean = -100.0
    prev_rois: List[np.ndarray] = []
    actual_frames = 0

    for t in range(n_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        actual_frames = t + 1
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        vals = cur_gray[in_ys, in_xs]
        cur_mean = float(vals.mean()) if len(vals) else ref_p85
        if t == 0 or t % 15 == 0 or abs(cur_mean - prev_mean) > 4.0:
            if len(vals) >= 20:
                hist = np.bincount(vals, minlength=256)
                cdf = np.cumsum(hist)
                cur_p85 = float(np.searchsorted(cdf, p85_rank))
                gain = float(np.clip(cur_p85 / max(ref_p85, 1.0), 0.80, 1.25))
                lut = np.clip(ramp * gain + 0.5, 0.0, 255.0).astype(np.uint8)
                scaled_bg_roi = cv2.LUT(bg_roi, lut)
            prev_mean = cur_mean

        cur_roi = cur_gray[y0:y1, x0:x1]
        diff_roi = cv2.subtract(scaled_bg_roi, cur_roi)

        # Temporal motion mask (2-frame lag helps detect fast-jumping motion-blurred cricket)
        if len(prev_rois) >= 2:
            mot_roi = cv2.absdiff(cur_roi, prev_rois[-2])
        elif prev_rois:
            mot_roi = cv2.absdiff(cur_roi, prev_rois[-1])
        else:
            mot_roi = np.zeros_like(cur_roi)
        prev_rois.append(cur_roi.copy())
        if len(prev_rois) > 2:
            prev_rois.pop(0)

        # -----------------------------------------------------------------
        # 1. Mouse Torso Detection & Heading Cues
        # -----------------------------------------------------------------
        body_mask = np.zeros_like(diff_roi, dtype=np.uint8)
        body_mask[mouse_roi & (diff_roi > 45) & (cur_roi < 95)] = 255
        body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, k_body_open)

        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(body_mask, connectivity=8)
        m_blobs: List[Tuple[Any, ...]] = []
        m_boxes: List[Tuple[int, int, int, int, int]] = []  # (lab, bx, by, bw, bh)

        for lab in range(1, nlab):
            area = int(stats[lab, cv2.CC_STAT_AREA])
            if area < min_mouse_area_px or area > max_mouse_area_px:
                continue
            bx = int(stats[lab, cv2.CC_STAT_LEFT])
            by = int(stats[lab, cv2.CC_STAT_TOP])
            bw = int(stats[lab, cv2.CC_STAT_WIDTH])
            bh = int(stats[lab, cv2.CC_STAT_HEIGHT])

            bmask = (labels[by : by + bh, bx : bx + bw] == lab).astype(np.uint8) * 255
            gpatch = cur_roi[by : by + bh, bx : bx + bw]
            if int(gpatch[bmask > 0].min()) >= 75:
                continue

            dt = cv2.distanceTransform(bmask, cv2.DIST_L2, 5)
            dt_max = float(dt.max())
            if dt_max < min_dt_px:
                continue
            core = dt >= (0.45 * dt_max)
            if int(np.count_nonzero(core)) < 12:
                core = bmask > 0

            dpatch = diff_roi[by : by + bh, bx : bx + bw]
            weights = dpatch[core].astype(np.float64) * dt[core].astype(np.float64)
            wsum = float(weights.sum())
            if wsum <= 0.0:
                continue
            pys, pxs = np.where(core)
            cx_px = x0 + bx + float((pxs * weights).sum() / wsum)
            cy_px = y0 + by + float((pys * weights).sum() / wsum)
            x_cm, y_cm = lookup_world_bilinear(calib.lut_mouse, cx_px, cy_px)

            # World-space PCA on trunk + head pixels
            body_sub = dt >= (0.22 * dt_max)
            bys, bxs = np.where(body_sub)
            step = 2 if len(bys) > 200 else 1
            if len(bys) > 8:
                bys_s = bys[::step]
                bxs_s = bxs[::step]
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

            ax_ux, ax_uy = math.cos(axis_rad), math.sin(axis_rad)

            # Two directional contour tips along +axis and -axis (for nose localization)
            tip_pos_x, tip_pos_y = x_cm, y_cm
            tip_neg_x, tip_neg_y = x_cm, y_cm
            if len(bw_pts) >= 6:
                rx_b = bw_pts[:, 0] - x_cm
                ry_b = bw_pts[:, 1] - y_cm
                ps_b = rx_b * ax_ux + ry_b * ax_uy
                pt_b = np.abs(-rx_b * ax_uy + ry_b * ax_ux)
                fwd_m = (ps_b > 0.3) & (pt_b <= 1.6)
                bwd_m = (ps_b < -0.3) & (pt_b <= 1.6)
                if int(np.count_nonzero(fwd_m)) >= 3:
                    ext_p = float(np.percentile(ps_b[fwd_m], 95))
                    tm = fwd_m & (ps_b >= 0.72 * ext_p)
                    tip_pos_x = float(np.clip(bw_pts[tm, 0].mean(), 0.0, ARENA_W_CM))
                    tip_pos_y = float(np.clip(bw_pts[tm, 1].mean(), 0.0, ARENA_H_CM))
                if int(np.count_nonzero(bwd_m)) >= 3:
                    ext_n = float(np.percentile(-ps_b[bwd_m], 95))
                    tm = bwd_m & ((-ps_b) >= 0.72 * ext_n)
                    tip_neg_x = float(np.clip(bw_pts[tm, 0].mean(), 0.0, ARENA_W_CM))
                    tip_neg_y = float(np.clip(bw_pts[tm, 1].mean(), 0.0, ARENA_H_CM))

            # Protruding thin-tail-root detector in +-12 cm patch
            tail_rad = 0.0
            tail_conf = 0.0
            sy0 = max(0, by - tail_pad_px)
            sy1 = min(diff_roi.shape[0], by + bh + tail_pad_px)
            sx0 = max(0, bx - tail_pad_px)
            sx1 = min(diff_roi.shape[1], bx + bw + tail_pad_px)
            d_win = diff_roi[sy0:sy1, sx0:sx1]
            v_win = mouse_roi[sy0:sy1, sx0:sx1]
            fm_loc = ((d_win > 18) & v_win).astype(np.uint8) * 255
            body_loc = np.zeros_like(fm_loc)
            body_loc[by - sy0 : by + bh - sy0, bx - sx0 : bx + bw - sx0] = bmask
            inv_body = np.where(body_loc > 0, 0, 255).astype(np.uint8)
            body_dist_cm = cv2.distanceTransform(inv_body, cv2.DIST_L2, 5) / px_cm
            thick_loc = cv2.morphologyEx(fm_loc, cv2.MORPH_OPEN, k_thick_open)
            thick_dil = cv2.dilate(thick_loc, k_dark_open) > 0
            fm_dt_cm = cv2.distanceTransform(fm_loc, cv2.DIST_L2, 5) / px_cm
            tail_cand = ((fm_loc > 0) & (~thick_dil) & (body_dist_cm > 0.7)).astype(np.uint8) * 255
            tn, tlab, tstats, _ = cv2.connectedComponentsWithStats(tail_cand, connectivity=8)
            best_tl = -1
            best_ta = 0
            for tl_i in range(1, tn):
                ta = int(tstats[tl_i, cv2.CC_STAT_AREA])
                if ta < min_tail_area_px:
                    continue
                comp_m = tlab == tl_i
                bd_vals = body_dist_cm[comp_m]
                min_bd = float(bd_vals.min())
                max_bd = float(bd_vals.max())
                if min_bd > 2.2 or max_bd < 2.8 or (max_bd - min_bd) < 1.8:
                    continue
                if float(fm_dt_cm[comp_m].mean()) > 0.65 or float(d_win[comp_m].mean()) < 22.0:
                    continue
                if ta > best_ta:
                    best_ta = ta
                    best_tl = tl_i

            if best_tl > 0:
                comp_m = tlab == best_tl
                tys, txs = np.where(comp_m)
                bd_vals = body_dist_cm[tys, txs]
                min_bd = float(bd_vals.min())
                max_bd = float(bd_vals.max())
                prox_m = bd_vals <= (min_bd + 3.0)
                tys_p = tys[prox_m] if int(np.count_nonzero(prox_m)) >= 6 else tys
                txs_p = txs[prox_m] if int(np.count_nonzero(prox_m)) >= 6 else txs
                tw_pts = calib.lut_mouse[y0 + sy0 + tys_p, x0 + sx0 + txs_p].astype(np.float64)
                tdx = tw_pts[:, 0] - x_cm
                tdy = tw_pts[:, 1] - y_cm
                tdist = np.hypot(tdx, tdy)
                ux_u = float((tdx / np.maximum(tdist, 0.3)).mean())
                uy_u = float((tdy / np.maximum(tdist, 0.3)).mean())
                coh = math.hypot(ux_u, uy_u)
                if coh > 1e-4:
                    tail_rad = float(math.atan2(-uy_u, -ux_u))
                    span_f = float(np.clip((max_bd - min_bd) / 5.0, 0.40, 1.0))
                    area_f = float(np.clip(len(tys_p) / max(12.0, 1.0 * px2_cm2), 0.40, 1.0))
                    tail_conf = float(np.clip(coh * span_f * area_f, 0.0, 1.0))

            # Pale-ears + geometric taper head detector
            head_rad = 0.0
            head_conf = 0.0
            d_f = dpatch.astype(np.float32)
            g_patch = gpatch.astype(np.float32)
            bg_patch = scaled_bg_roi[by : by + bh, bx : bx + bw].astype(np.float32)
            fur_diff_p85 = float(np.percentile(d_f[bmask > 0], 85))
            dark_thr = max(65.0, 0.55 * fur_diff_p85)
            dark_m = cv2.morphologyEx(((bmask > 0) & (d_f >= dark_thr)).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_dark_open)
            cnts_dk, _ = cv2.findContours(dark_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_dk:
                dark_fill = np.zeros_like(dark_m)
                cv2.drawContours(dark_fill, [max(cnts_dk, key=cv2.contourArea)], -1, 255, -1)
                dt_dk_cm = cv2.distanceTransform(dark_fill, cv2.DIST_L2, 5) / px_cm
                if float(dt_dk_cm.max()) >= 0.75:
                    fur_g = float(np.percentile(g_patch[dark_fill > 0], 20))
                    floor_g = float(np.percentile(bg_patch[dark_fill > 0], 50))
                    norm_g = (g_patch - fur_g) / max(floor_g - fur_g, 1.0)
                    ear_mask = (
                        (dt_dk_cm >= 0.45)
                        & (norm_g >= 0.12)
                        & (norm_g <= 0.65)
                        & ((g_patch - fur_g) >= 12.0)
                        & (d_f >= 55.0)
                    )
                    en, elab, estats, _ = cv2.connectedComponentsWithStats(ear_mask.astype(np.uint8) * 255, connectivity=8)
                    ecands: List[Tuple[float, int, float, float, float, float]] = []
                    min_ear_a = max(3, int(round(0.10 * px2_cm2)))
                    max_ear_a = max(40, int(round(3.5 * px2_cm2)))
                    for ei in range(1, en):
                        ea = int(estats[ei, cv2.CC_STAT_AREA])
                        if ea < min_ear_a or ea > max_ear_a:
                            continue
                        em = elab == ei
                        if float(dt_dk_cm[em].mean()) < 0.55 or float(norm_g[em].max()) < 0.16:
                            continue
                        ebw = int(estats[ei, cv2.CC_STAT_WIDTH])
                        ebh = int(estats[ei, cv2.CC_STAT_HEIGHT])
                        if max(ebw, ebh) / max(min(ebw, ebh), 1) > 3.5:
                            continue
                        ring = (cv2.dilate(em.astype(np.uint8) * 255, k_ring) > 0) & (~em)
                        if not np.any(ring):
                            continue
                        ear_g_mean = float(g_patch[em].mean())
                        if (ear_g_mean - float(np.median(g_patch[ring]))) < 6.0:
                            continue
                        eys, exs = np.where(em)
                        ew = calib.lut_mouse[y0 + by + eys, x0 + bx + exs].astype(np.float64)
                        ecx, ecy = float(ew[:, 0].mean()), float(ew[:, 1].mean())
                        edist = math.hypot(ecx - x_cm, ecy - y_cm)
                        if 0.6 <= edist <= 3.8:
                            es = (ecx - x_cm) * ax_ux + (ecy - y_cm) * ax_uy
                            et = -(ecx - x_cm) * ax_uy + (ecy - y_cm) * ax_ux
                            ecands.append(((ea / px2_cm2) * float(norm_g[em].mean()), ea, ecx, ecy, es, et))

                    if ecands:
                        fys, fxs = np.where(dt_dk_cm >= 0.25)
                        fstep = 2 if len(fys) > 150 else 1
                        bw_all = calib.lut_mouse[y0 + by + fys[::fstep], x0 + bx + fxs[::fstep]].astype(np.float64)
                        if len(bw_all) >= 6:
                            def _nose_ahead(mx_e: float, my_e: float) -> Tuple[float, float]:
                                vx_e, vy_e = mx_e - x_cm, my_e - y_cm
                                dn_e = math.hypot(vx_e, vy_e)
                                if dn_e < 0.4:
                                    return 0.0, 0.0
                                ux_e, uy_e = vx_e / dn_e, vy_e / dn_e
                                rx_e = bw_all[:, 0] - mx_e
                                ry_e = bw_all[:, 1] - my_e
                                proj_s = rx_e * ux_e + ry_e * uy_e
                                proj_t = np.abs(-rx_e * uy_e + ry_e * ux_e)
                                ahead = (proj_s > 0.15) & (proj_t <= 1.5)
                                if int(np.count_nonzero(ahead)) < 4:
                                    return 0.0, 0.0
                                nose_ext = float(np.percentile(proj_s[ahead], 95))
                                tip_m = ahead & (proj_s >= 0.72 * nose_ext)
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
                                        if 0.5 <= sep_e <= 2.6:
                                            mx_e, my_e = 0.5 * (c1[2] + c2[2]), 0.5 * (c1[3] + c2[3])
                                            pair_es = (mx_e - x_cm) * ax_ux + (my_e - y_cm) * ax_uy
                                            if ecc > 0.30 and abs(pair_es) < 0.65:
                                                continue
                                            if math.hypot(mx_e - x_cm, my_e - y_cm) >= 0.6:
                                                nose_ext, nose_ang = _nose_ahead(mx_e, my_e)
                                                if nose_ext >= 0.55:
                                                    sc_p = c1[0] + c2[0]
                                                    if sc_p > best_pair_sc:
                                                        best_pair_sc = sc_p
                                                        best_pair_ang = nose_ang
                            if best_pair_sc > 0.0:
                                head_rad = best_pair_ang
                                head_conf = float(np.clip(0.55 + 0.45 * min(best_pair_sc / 0.8, 1.0), 0.55, 1.0))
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
                                    if wt_e < 0.18:
                                        continue
                                    ecx_c = sum(c[0] * c[2] for c in chosen) / wt_e
                                    ecy_c = sum(c[0] * c[3] for c in chosen) / wt_e
                                    cluster_es = (ecx_c - x_cm) * ax_ux + (ecy_c - y_cm) * ax_uy
                                    if ecc > 0.30 and abs(cluster_es) < 0.65:
                                        continue
                                    nose_ext, nose_ang = _nose_ahead(ecx_c, ecy_c)
                                    if nose_ext >= 0.65:
                                        head_rad = nose_ang
                                        head_conf = float(np.clip(0.25 + 0.40 * min(wt_e / 0.8, 1.0), 0.25, 0.65))
                                        break

            # Weak geometric taper fallback when ears are unresolved on elongated posture
            if head_conf < 0.1 and ecc > 0.38 and len(bw_pts) >= 12:
                rx_b = bw_pts[:, 0] - x_cm
                ry_b = bw_pts[:, 1] - y_cm
                ps_b = rx_b * ax_ux + ry_b * ax_uy
                pt_b = np.abs(-rx_b * ax_uy + ry_b * ax_ux)
                p_zone = (ps_b > 0.8) & (ps_b < 3.5)
                n_zone = (ps_b < -0.8) & (ps_b > -3.5)
                if int(np.count_nonzero(p_zone)) >= 6 and int(np.count_nonzero(n_zone)) >= 6:
                    w_pos = float(np.percentile(pt_b[p_zone], 85))
                    w_neg = float(np.percentile(pt_b[n_zone], 85))
                    if abs(w_pos - w_neg) > 0.22:
                        # Narrower end is the snout/head; broader end is rump
                        head_rad = axis_rad if w_pos < w_neg else float(wrap_rad_pm_pi(axis_rad + math.pi))
                        head_conf = float(np.clip(0.15 + 0.15 * (abs(w_pos - w_neg) - 0.22), 0.15, 0.30))

            area_cm2 = area / px2_cm2
            mean_diff = float(dpatch[bmask > 0].mean())
            thick_score = min(dt_max / px_cm, 3.0) * 2.0
            if 10.0 <= area_cm2 <= 32.0:
                area_score = 3.5
            elif area_cm2 > 32.0:
                area_score = max(0.0, 3.5 - (area_cm2 - 32.0) / 10.0)
            else:
                area_score = 3.5 * max(0.0, area_cm2 - 4.5) / 5.5
            dark_score = min(mean_diff, 140.0) / 40.0
            q_m = thick_score + area_score + dark_score
            m_blobs.append((
                q_m, x_cm, y_cm, axis_rad, ecc, tail_rad, tail_conf, head_rad, head_conf,
                tip_pos_x, tip_pos_y, tip_neg_x, tip_neg_y, lab, bx, by, bw, bh
            ))

        best_m_x, best_m_y = np.nan, np.nan
        if m_blobs:
            m_blobs.sort(key=lambda b: b[0], reverse=True)
            k_keep = min(len(m_blobs), TOP_K_MOUSE)
            m_n[t] = k_keep
            for k in range(k_keep):
                (
                    m_q[t, k], m_x[t, k], m_y[t, k], m_axis[t, k], m_ecc[t, k],
                    m_tail_rad[t, k], m_tail_conf[t, k], m_head_rad[t, k], m_head_conf[t, k],
                    m_tip_pos_x[t, k], m_tip_pos_y[t, k], m_tip_neg_x[t, k], m_tip_neg_y[t, k],
                    lab_k, bx_k, by_k, bw_k, bh_k
                ) = m_blobs[k]
                m_boxes.append((lab_k, bx_k, by_k, bw_k, bh_k))
            best_m_x, best_m_y = float(m_x[t, 0]), float(m_y[t, 0])

        # -----------------------------------------------------------------
        # 2. Cricket Detection (strictly inside floor, tight mouse exclusion)
        # -----------------------------------------------------------------
        # Build tight mouse exclusion mask: components of (diff > 26) connected to top mouse torso
        fg_26 = ((diff_roi > 26) & mouse_roi).astype(np.uint8)
        _, fg_lbl = cv2.connectedComponents(fg_26, connectivity=8)
        mouse_excl = np.zeros_like(fg_26, dtype=bool)
        if m_boxes:
            for lab_k, bx_k, by_k, bw_k, bh_k in m_boxes[:2]:
                bsub = labels[by_k : by_k + bh_k, bx_k : bx_k + bw_k] == lab_k
                fg_ids = np.unique(fg_lbl[by_k : by_k + bh_k, bx_k : bx_k + bw_k][bsub])
                for fid in fg_ids:
                    if fid > 0:
                        mouse_excl |= fg_lbl == fid
        # Minimal 1-px dilation on body_mask only (so adjacent cricket in front of nose stays separate)
        mouse_excl |= (cv2.dilate(body_mask, K_3_ELL) > 0)

        crick_fg = ((diff_roi > 24) & (~mouse_excl) & valid_roi).astype(np.uint8) * 255
        crick_fg = cv2.morphologyEx(crick_fg, cv2.MORPH_CLOSE, k_c_close)
        nc, clab, cstats, ccents = cv2.connectedComponentsWithStats(crick_fg, connectivity=8)

        c_blobs: List[Tuple[float, float, float, float, float, float]] = []
        for k in range(1, nc):
            area = int(cstats[k, cv2.CC_STAT_AREA])
            if area < min_crick_area_px or area > max_crick_area_px:
                continue
            bx = int(cstats[k, cv2.CC_STAT_LEFT])
            by = int(cstats[k, cv2.CC_STAT_TOP])
            bw = int(cstats[k, cv2.CC_STAT_WIDTH])
            bh = int(cstats[k, cv2.CC_STAT_HEIGHT])
            cm = clab[by : by + bh, bx : bx + bw] == k
            d_patch = diff_roi[by : by + bh, bx : bx + bw]
            g_patch = cur_roi[by : by + bh, bx : bx + bw]
            m_patch = mot_roi[by : by + bh, bx : bx + bw]

            max_d = float(d_patch[cm].max())
            mean_d = float(d_patch[cm].mean())
            min_g = float(g_patch[cm].min())
            max_mot = float(m_patch[cm].max())

            strong_app = (max_d >= 45.0) and (min_g <= 125.0)
            jump_app = (max_d >= 26.0) and (min_g <= 145.0) and (max_mot >= 18.0)
            if not (strong_app or jump_app):
                continue

            ar_blob = max(bw, bh) / max(min(bw, bh), 1)
            area_cm2 = area / px2_cm2
            cx_px = x0 + float(ccents[k][0])
            cy_px = y0 + float(ccents[k][1])
            wx, wy = lookup_world_bilinear(calib.lut_floor, cx_px, cy_px)

            # Reject faint elongated tail slivers, close mouse shadows, or wall-seam reflections
            if not math.isnan(best_m_x):
                d_to_m = math.hypot(wx - best_m_x, wy - best_m_y)
                if d_to_m < 10.0 and max_d < 65.0 and (ar_blob > 3.5 or min_g > 105.0):
                    continue
                if d_to_m < 4.5 and max_d < 55.0:
                    continue
                near_wall = (wx < 1.6) or (wx > ARENA_W_CM - 1.6) or (wy < 1.6) or (wy > ARENA_H_CM - 1.6)
                if near_wall and d_to_m < 9.5 and min_g > 72.0 and max_d < 100.0:
                    continue

            # Quality score calibrated so real crickets score > ~4.5 while smudges/faint shadows score < 3.0
            diff_sc = min(max_d, 130.0) / 16.0
            dark_sc = max(0.0, 120.0 - min_g) / 35.0
            mean_sc = min(mean_d, 80.0) / 35.0
            size_sc = 1.2 if (0.22 <= area_cm2 <= 2.8) else 0.4
            comp_pen = max(0.0, ar_blob - 3.2) * 0.6
            mot_bonus = 0.8 if max_mot >= 20.0 else 0.0
            q_c = diff_sc + dark_sc + mean_sc + size_sc + mot_bonus - comp_pen
            c_blobs.append((q_c, wx, wy, max_d, min_g, area_cm2))

        if c_blobs:
            c_blobs.sort(key=lambda b: b[0], reverse=True)
            kc = min(len(c_blobs), TOP_K_CRICKET)
            c_n[t] = kc
            for k in range(kc):
                c_q[t, k], c_x[t, k], c_y[t, k], c_max_diff[t, k], c_min_gray[t, k], c_area_cm2[t, k] = c_blobs[k]

        if (t + 1) % 500 == 0 or t == n_frames - 1:
            dt_s = time.perf_counter() - t0
            print(f"[Pass 1] {t + 1}/{n_frames} ({100.0 * (t + 1) / n_frames:.1f}%) @ {(t + 1) / max(dt_s, 1e-6):.0f} fps")

    cap.release()
    if actual_frames < n_frames:
        m_x = m_x[:actual_frames]
        m_y = m_y[:actual_frames]
        m_q = m_q[:actual_frames]
        m_axis = m_axis[:actual_frames]
        m_ecc = m_ecc[:actual_frames]
        m_tail_rad = m_tail_rad[:actual_frames]
        m_tail_conf = m_tail_conf[:actual_frames]
        m_head_rad = m_head_rad[:actual_frames]
        m_head_conf = m_head_conf[:actual_frames]
        m_tip_pos_x = m_tip_pos_x[:actual_frames]
        m_tip_pos_y = m_tip_pos_y[:actual_frames]
        m_tip_neg_x = m_tip_neg_x[:actual_frames]
        m_tip_neg_y = m_tip_neg_y[:actual_frames]
        m_n = m_n[:actual_frames]
        c_x = c_x[:actual_frames]
        c_y = c_y[:actual_frames]
        c_q = c_q[:actual_frames]
        c_max_diff = c_max_diff[:actual_frames]
        c_min_gray = c_min_gray[:actual_frames]
        c_area_cm2 = c_area_cm2[:actual_frames]
        c_n = c_n[:actual_frames]

    return Pass1Data(
        n_frames=actual_frames,
        m_x=m_x, m_y=m_y, m_q=m_q, m_axis=m_axis, m_ecc=m_ecc,
        m_tail_rad=m_tail_rad, m_tail_conf=m_tail_conf,
        m_head_rad=m_head_rad, m_head_conf=m_head_conf,
        m_tip_pos_x=m_tip_pos_x, m_tip_pos_y=m_tip_pos_y,
        m_tip_neg_x=m_tip_neg_x, m_tip_neg_y=m_tip_neg_y,
        m_n=m_n,
        c_x=c_x, c_y=c_y, c_q=c_q,
        c_max_diff=c_max_diff, c_min_gray=c_min_gray, c_area_cm2=c_area_cm2,
        c_n=c_n,
    )


# =============================================================================
# Step 3: Global Viterbi Solvers (Mouse, Circular Heading & Nose, Cricket)
# =============================================================================

def solve_mouse_trajectory_and_heading(
    p1: Pass1Data,
    calib: CalibrationData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve continuous mouse trajectory, 72-bin circular heading, and nose coordinates."""
    n = p1.n_frames
    fps = calib.fps
    n_states = TOP_K_MOUSE + 1

    dp = np.full((n, n_states), np.inf, dtype=np.float64)
    back = np.full((n, n_states), -1, dtype=np.int8)
    occ_x = np.full(n, ARENA_W_CM * 0.5, dtype=np.float64)
    occ_y = np.full(n, ARENA_H_CM * 0.5, dtype=np.float64)
    occ_len = np.zeros(n, dtype=np.int32)

    if p1.m_n[0] > 0:
        for k in range(int(p1.m_n[0])):
            dp[0, k] = -float(p1.m_q[0, k])
        occ_x[0], occ_y[0] = float(p1.m_x[0, 0]), float(p1.m_y[0, 0])
        dp[0, ST_MOUSE_OCC] = 10.0
    else:
        dp[0, ST_MOUSE_OCC] = 2.5
    occ_len[0] = 1

    max_step = 5.0 * (30.0 / max(fps, 1.0))  # ~150 cm/s
    inf_val = 1e18

    for t in range(1, n):
        nk = int(p1.m_n[t])
        pk = int(p1.m_n[t - 1])
        p_occ_cost = float(dp[t - 1, ST_MOUSE_OCC])
        p_ox, p_oy = float(occ_x[t - 1]), float(occ_y[t - 1])
        p_olen = int(occ_len[t - 1])
        occ_reach = min(22.0, 2.5 * p_olen + max_step)

        for j in range(nk):
            xj = float(p1.m_x[t, j])
            yj = float(p1.m_y[t, j])
            qj = float(p1.m_q[t, j])
            best_c = inf_val
            best_p = -1

            for i in range(pk):
                pc = float(dp[t - 1, i])
                if pc >= inf_val * 0.5:
                    continue
                d = math.hypot(xj - float(p1.m_x[t - 1, i]), yj - float(p1.m_y[t - 1, i]))
                if d <= max_step:
                    c = pc + 0.30 * (d * d)
                    if c < best_c:
                        best_c = c
                        best_p = i

            if p_occ_cost < inf_val * 0.5:
                d_occ = math.hypot(xj - p_ox, yj - p_oy)
                if d_occ <= occ_reach:
                    c = p_occ_cost + 0.15 * d_occ
                    if c < best_c:
                        best_c = c
                        best_p = ST_MOUSE_OCC
                elif p_olen >= 10 and qj > 3.0:
                    c = p_occ_cost + 5.0 + 0.05 * d_occ
                    if c < best_c:
                        best_c = c
                        best_p = ST_MOUSE_OCC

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
            c = pc + 2.5
            if c < best_oc:
                best_oc = c
                best_op = i
                best_ox = float(p1.m_x[t - 1, i])
                best_oy = float(p1.m_y[t - 1, i])
                best_ol = 1

        if p_occ_cost < inf_val * 0.5:
            c = p_occ_cost + 0.4
            if c < best_oc:
                best_oc = c
                best_op = ST_MOUSE_OCC
                best_ox, best_oy = p_ox, p_oy
                best_ol = min(p_olen + 1, 1000)

        dp[t, ST_MOUSE_OCC] = best_oc + 2.5
        back[t, ST_MOUSE_OCC] = best_op
        occ_x[t], occ_y[t], occ_len[t] = best_ox, best_oy, best_ol

    states = np.empty(n, dtype=np.int8)
    cur = int(np.argmin(dp[n - 1]))
    states[n - 1] = cur
    for t in range(n - 1, 0, -1):
        cur = int(back[t, cur])
        if cur < 0:
            cur = ST_MOUSE_OCC
        states[t - 1] = cur

    is_vis = states < ST_MOUSE_OCC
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
    tip_px = np.full(n, np.nan, dtype=np.float64)
    tip_py = np.full(n, np.nan, dtype=np.float64)
    tip_nx = np.full(n, np.nan, dtype=np.float64)
    tip_ny = np.full(n, np.nan, dtype=np.float64)

    for t in vis_idx:
        k = int(states[t])
        raw_x[t] = float(p1.m_x[t, k])
        raw_y[t] = float(p1.m_y[t, k])
        axis_arr[t] = float(p1.m_axis[t, k])
        ecc_arr[t] = float(p1.m_ecc[t, k])
        tail_rad_arr[t] = float(p1.m_tail_rad[t, k])
        tail_conf_arr[t] = float(p1.m_tail_conf[t, k])
        head_rad_arr[t] = float(p1.m_head_rad[t, k])
        head_conf_arr[t] = float(p1.m_head_conf[t, k])
        tip_px[t] = float(p1.m_tip_pos_x[t, k])
        tip_py[t] = float(p1.m_tip_pos_y[t, k])
        tip_nx[t] = float(p1.m_tip_neg_x[t, k])
        tip_ny[t] = float(p1.m_tip_neg_y[t, k])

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
        a, b = int(vis_idx[idx_pos]), int(vis_idx[idx_pos + 1])
        gap = b - a
        if gap > 1:
            s = np.arange(1, gap, dtype=np.float64) / float(gap)
            h_interp = 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5
            x_filled[a + 1 : b] = x_filled[a] + (x_filled[b] - x_filled[a]) * h_interp
            y_filled[a + 1 : b] = y_filled[a] + (y_filled[b] - y_filled[a]) * h_interp

    if n >= 5:
        x_cm = savgol_filter(x_filled, window_length=5, polyorder=2, mode="interp")
        y_cm = savgol_filter(y_filled, window_length=5, polyorder=2, mode="interp")
    else:
        x_cm = x_filled.copy()
        y_cm = y_filled.copy()
    np.clip(x_cm, 0.0, ARENA_W_CM, out=x_cm)
    np.clip(y_cm, 0.0, ARENA_H_CM, out=y_cm)

    vx = np.gradient(x_cm) * fps
    vy = np.gradient(y_cm) * fps
    speed_cm_s = np.hypot(vx, vy)
    vel_rad = np.arctan2(vy, vx)

    # 72-bin circular Viterbi for heading direction (5 deg resolution)
    n_bins = 72
    bins = np.linspace(-np.pi, np.pi, n_bins, endpoint=False)
    dtheta = wrap_rad_pm_pi(bins[:, None] - bins[None, :])
    trans_cost = 4.0 * (dtheta ** 2) + np.where(np.abs(dtheta) > (0.5 * np.pi), 3.0, 0.0)

    w_ax = 2.4 * np.clip((ecc_arr - 0.15) / 0.45, 0.0, 1.0)
    w_vel = 5.5 * np.clip((speed_cm_s - 6.0) / 14.0, 0.0, 1.0)
    w_tail = 4.8 * tail_conf_arr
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
    theta_ref = theta_dp.copy()
    for t in range(n):
        if not is_vis[t]:
            continue
        if speed_cm_s[t] > 18.0:
            delta = float(wrap_rad_pm_pi(vel_rad[t] - theta_dp[t]))
            if abs(delta) < 0.75:
                theta_ref[t] = theta_dp[t] + 0.65 * delta
        elif ecc_arr[t] > 0.25:
            a0 = axis_arr[t]
            a1 = float(wrap_rad_pm_pi(axis_arr[t] + np.pi))
            cand_a = a0 if abs(float(wrap_rad_pm_pi(a0 - theta_dp[t]))) < abs(float(wrap_rad_pm_pi(a1 - theta_dp[t]))) else a1
            delta = float(wrap_rad_pm_pi(cand_a - theta_dp[t]))
            if abs(delta) < 0.55:
                theta_ref[t] = theta_dp[t] + 0.75 * delta

    if n >= 5:
        cos_s = savgol_filter(np.cos(theta_ref), window_length=5, polyorder=2, mode="interp")
        sin_s = savgol_filter(np.sin(theta_ref), window_length=5, polyorder=2, mode="interp")
    else:
        cos_s, sin_s = np.cos(theta_ref), np.sin(theta_ref)
    heading_rad = np.arctan2(sin_s, cos_s)
    heading_deg = wrap_deg_pm180(np.degrees(heading_rad))

    # Select forward snout/nose coordinate using resolved heading
    nose_x = np.empty(n, dtype=np.float64)
    nose_y = np.empty(n, dtype=np.float64)
    for t in range(n):
        ux, uy = math.cos(heading_rad[t]), math.sin(heading_rad[t])
        fallback_x = float(np.clip(x_cm[t] + 3.0 * ux, 0.0, ARENA_W_CM))
        fallback_y = float(np.clip(y_cm[t] + 3.0 * uy, 0.0, ARENA_H_CM))
        if not is_vis[t] or math.isnan(tip_px[t]) or math.isnan(tip_nx[t]):
            nose_x[t], nose_y[t] = fallback_x, fallback_y
            continue
        dp_pos = (tip_px[t] - x_cm[t]) * ux + (tip_py[t] - y_cm[t]) * uy
        dp_neg = (tip_nx[t] - x_cm[t]) * ux + (tip_ny[t] - y_cm[t]) * uy
        if dp_pos >= dp_neg and dp_pos > 1.2:
            nose_x[t], nose_y[t] = tip_px[t], tip_py[t]
        elif dp_neg > dp_pos and dp_neg > 1.2:
            nose_x[t], nose_y[t] = tip_nx[t], tip_ny[t]
        else:
            nose_x[t], nose_y[t] = fallback_x, fallback_y

    if n >= 5:
        nose_x = np.clip(savgol_filter(nose_x, window_length=5, polyorder=2, mode="interp"), 0.0, ARENA_W_CM)
        nose_y = np.clip(savgol_filter(nose_y, window_length=5, polyorder=2, mode="interp"), 0.0, ARENA_H_CM)

    return x_cm, y_cm, nose_x, nose_y, heading_deg, speed_cm_s, is_vis


def solve_cricket_trajectory(
    p1: Pass1Data,
    calib: CalibrationData,
    mouse_x: np.ndarray,
    mouse_y: np.ndarray,
    mouse_nose_x: np.ndarray,
    mouse_nose_y: np.ndarray,
    mouse_speed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve jump-tolerant cricket trajectory with mouse-occlusion tracking & jump interpolation."""
    n = p1.n_frames
    fps = calib.fps
    n_states = TOP_K_CRICKET + 1

    # Baseline reward threshold: real crickets score ~6-12, faint noise < 4.5
    q_thresh = 4.6

    dp = np.full((n, n_states), np.inf, dtype=np.float64)
    back = np.full((n, n_states), -1, dtype=np.int8)

    if p1.c_n[0] > 0:
        for k in range(int(p1.c_n[0])):
            dp[0, k] = -(float(p1.c_q[0, k]) - q_thresh)
    dp[0, ST_CRICKET_ABS] = 0.0

    # Hysteresis to prevent 1-4 frame false flickers on tail/shadow after capture
    enter_vis_cost = 6.5
    exit_vis_cost = 2.0

    for t in range(1, n):
        nk = int(p1.c_n[t])
        pk = int(p1.c_n[t - 1])
        p_abs_cost = float(dp[t - 1, ST_CRICKET_ABS])

        for j in range(nk):
            xj = float(p1.c_x[t, j])
            yj = float(p1.c_y[t, j])
            net_em = float(p1.c_q[t, j]) - q_thresh
            best_c = 1e18
            best_p = -1

            # From previous visible candidate
            for i in range(pk):
                pc = float(dp[t - 1, i])
                if pc >= 1e17:
                    continue
                d = math.hypot(xj - float(p1.c_x[t - 1, i]), yj - float(p1.c_y[t - 1, i]))
                # Smooth linear cost for normal crawls, saturating Huber-style penalty for real jumps
                if d <= 2.5:
                    t_cost = 0.25 * d
                elif d <= 38.0:
                    t_cost = 0.625 + 4.5 * math.log1p((d - 2.5) / 3.0)
                else:
                    t_cost = 20.0 + 0.3 * (d - 38.0)
                c = pc + t_cost
                if c < best_c:
                    best_c = c
                    best_p = i

            # From ABSENT state
            if p_abs_cost < 1e17:
                c = p_abs_cost + enter_vis_cost
                if c < best_c:
                    best_c = c
                    best_p = ST_CRICKET_ABS

            if best_p >= 0:
                dp[t, j] = best_c - net_em
                back[t, j] = best_p

        # Transition to ABSENT state
        best_ac = p_abs_cost
        best_ap = ST_CRICKET_ABS
        for i in range(pk):
            pc = float(dp[t - 1, i])
            if pc < 1e17:
                c = pc + exit_vis_cost
                if c < best_ac:
                    best_ac = c
                    best_ap = i
        dp[t, ST_CRICKET_ABS] = best_ac
        back[t, ST_CRICKET_ABS] = best_ap

    states = np.empty(n, dtype=np.int8)
    cur = int(np.argmin(dp[n - 1]))
    states[n - 1] = cur
    for t in range(n - 1, 0, -1):
        cur = int(back[t, cur])
        if cur < 0:
            cur = ST_CRICKET_ABS
        states[t - 1] = cur

    # Prune short isolated false-positive islands (e.g., transient tail flicks or wall shadows after capture)
    vis_mask = states < ST_CRICKET_ABS
    islands: List[Tuple[int, int]] = []
    idx = 0
    while idx < n:
        if vis_mask[idx]:
            end = idx + 1
            while end < n and vis_mask[end]:
                end += 1
            run_len = end - idx
            med_diff = float(np.median([p1.c_max_diff[t, int(states[t])] for t in range(idx, end)]))
            med_dist = float(np.median([
                math.hypot(float(p1.c_x[t, int(states[t])]) - mouse_x[t], float(p1.c_y[t, int(states[t])]) - mouse_y[t])
                for t in range(idx, end)
            ]))
            if run_len < 5 or (run_len < 12 and med_diff < 75.0 and med_dist < 10.0):
                states[idx:end] = ST_CRICKET_ABS
            else:
                islands.append((idx, end))
            idx = end
        else:
            idx += 1

    # Also prune short isolated trailing/orphaned islands (<= 8 frames) after long gaps (>= 30 frames) with large jump (>= 15 cm)
    while len(islands) >= 2:
        last_a, last_b = islands[-1]
        prev_a, prev_b = islands[-2]
        gap_f = last_a - prev_b
        if (last_b - last_a) <= 8 and gap_f >= 30:
            x_prev = float(p1.c_x[prev_b - 1, int(states[prev_b - 1])])
            y_prev = float(p1.c_y[prev_b - 1, int(states[prev_b - 1])])
            x_cur = float(p1.c_x[last_a, int(states[last_a])])
            y_cur = float(p1.c_y[last_a, int(states[last_a])])
            if math.hypot(x_cur - x_prev, y_cur - y_prev) >= 15.0:
                states[last_a:last_b] = ST_CRICKET_ABS
                islands.pop()
                continue
        break

    vis_idx = np.where(states < ST_CRICKET_ABS)[0]
    cx_out = np.full(n, np.nan, dtype=np.float64)
    cy_out = np.full(n, np.nan, dtype=np.float64)
    c_state = np.full(n, "not_present", dtype=object)

    if len(vis_idx) == 0:
        return cx_out, cy_out, np.full(n, np.nan, dtype=np.float64), c_state

    for t in vis_idx:
        k = int(states[t])
        cx_out[t] = float(p1.c_x[t, k])
        cy_out[t] = float(p1.c_y[t, k])
        c_state[t] = "visible"

    # Lightly smooth only contiguous visible runs (splitting on jumps > 3.5 cm so jumps stay sharp!)
    for idx_pos in range(len(vis_idx)):
        pass
    # Find contiguous visible segments and split at large jumps
    runs: List[Tuple[int, int]] = []
    run_start = int(vis_idx[0])
    for p_i in range(1, len(vis_idx)):
        t_prev = int(vis_idx[p_i - 1])
        t_cur = int(vis_idx[p_i])
        step_d = math.hypot(cx_out[t_cur] - cx_out[t_prev], cy_out[t_cur] - cy_out[t_prev])
        if t_cur != t_prev + 1 or step_d > 3.5:
            runs.append((run_start, t_prev))
            run_start = t_cur
    runs.append((run_start, int(vis_idx[-1])))

    for a, b in runs:
        rlen = b - a + 1
        if rlen >= 5:
            cx_out[a : b + 1] = np.clip(savgol_filter(cx_out[a : b + 1], 5, 2, mode="interp"), 0.0, ARENA_W_CM)
            cy_out[a : b + 1] = np.clip(savgol_filter(cy_out[a : b + 1], 5, 2, mode="interp"), 0.0, ARENA_H_CM)

    def _is_pre_close(gap_start: int) -> bool:
        if gap_start <= 0:
            return False
        cx_p, cy_p = float(cx_out[gap_start - 1]), float(cy_out[gap_start - 1])
        t_lo = max(0, gap_start - 5)
        t_hi = min(n, gap_start + 6)
        dn = min(math.hypot(cx_p - float(mouse_nose_x[t]), cy_p - float(mouse_nose_y[t])) for t in range(t_lo, t_hi))
        dm = min(math.hypot(cx_p - float(mouse_x[t]), cy_p - float(mouse_y[t])) for t in range(t_lo, t_hi))
        return dn <= 4.5 or dm <= 6.5

    def _is_post_close(gap_end: int) -> bool:
        if gap_end >= n - 1:
            return False
        cx_n, cy_n = float(cx_out[gap_end + 1]), float(cy_out[gap_end + 1])
        t_lo = max(0, gap_end - 5)
        t_hi = min(n, gap_end + 6)
        dn = min(math.hypot(cx_n - float(mouse_nose_x[t]), cy_n - float(mouse_nose_y[t])) for t in range(t_lo, t_hi))
        dm = min(math.hypot(cx_n - float(mouse_x[t]), cy_n - float(mouse_y[t])) for t in range(t_lo, t_hi))
        return dn <= 7.0 or dm <= 10.0

    # Classify every non-visible span [a .. b] (inclusive)
    non_vis = c_state != "visible"
    nv_edges = np.diff(np.r_[False, non_vis, False].astype(int))
    nv_starts = np.where(nv_edges == 1)[0]
    nv_ends = np.where(nv_edges == -1)[0] - 1

    for a, b in zip(nv_starts, nv_ends):
        a_i, b_i = int(a), int(b)
        if a_i == 0:
            # Leading span before cricket appears
            continue
        if b_i == n - 1:
            # Trailing span: if cricket disappeared near mouse, assume captured/occluded at mouse head
            if _is_pre_close(a_i):
                c_state[a_i : b_i + 1] = "occluded_by_mouse"
                cx_out[a_i : b_i + 1] = mouse_nose_x[a_i : b_i + 1]
                cy_out[a_i : b_i + 1] = mouse_nose_y[a_i : b_i + 1]
            continue
        # Interior span
        if _is_pre_close(a_i) and _is_post_close(b_i):
            c_state[a_i : b_i + 1] = "occluded_by_mouse"
            cx_out[a_i : b_i + 1] = mouse_nose_x[a_i : b_i + 1]
            cy_out[a_i : b_i + 1] = mouse_nose_y[a_i : b_i + 1]
        else:
            gap = (b_i + 1) - (a_i - 1)
            s = np.arange(1, gap, dtype=np.float64) / float(gap)
            cx_out[a_i : b_i + 1] = cx_out[a_i - 1] + (cx_out[b_i + 1] - cx_out[a_i - 1]) * s
            cy_out[a_i : b_i + 1] = cy_out[a_i - 1] + (cy_out[b_i + 1] - cy_out[a_i - 1]) * s
            c_state[a_i : b_i + 1] = "interpolated"

    # Compute cricket speed cleanly without artificial jumps at visible <-> occluded_by_mouse boundaries
    c_spd = np.full(n, np.nan, dtype=np.float64)
    occ_m_mask = c_state == "occluded_by_mouse"
    om_edges = np.diff(np.r_[False, occ_m_mask, False].astype(int))
    for sa, sb in zip(np.where(om_edges == 1)[0], np.where(om_edges == -1)[0]):
        sa_i, sb_i = int(sa), int(sb)
        if sb_i - sa_i == 1:
            c_spd[sa_i] = mouse_speed[sa_i]
        else:
            vx_c = np.gradient(cx_out[sa_i:sb_i]) * fps
            vy_c = np.gradient(cy_out[sa_i:sb_i]) * fps
            c_spd[sa_i:sb_i] = np.hypot(vx_c, vy_c)

    vis_or_interp = (c_state == "visible") | (c_state == "interpolated")
    vi_edges = np.diff(np.r_[False, vis_or_interp, False].astype(int))
    for sa, sb in zip(np.where(vi_edges == 1)[0], np.where(vi_edges == -1)[0]):
        sa_i, sb_i = int(sa), int(sb)
        if sb_i - sa_i == 1:
            c_spd[sa_i] = 0.0
        else:
            vx_c = np.gradient(cx_out[sa_i:sb_i]) * fps
            vy_c = np.gradient(cy_out[sa_i:sb_i]) * fps
            c_spd[sa_i:sb_i] = np.hypot(vx_c, vy_c)

    return cx_out, cy_out, c_spd, c_state


# =============================================================================
# Step 4: Pairwise Metrics, CSV Export, Verification Video & QC Figures
# =============================================================================

def compute_pairwise_and_dataframe(
    fps: float,
    mx: np.ndarray,
    my: np.ndarray,
    mnx: np.ndarray,
    mny: np.ndarray,
    mspd: np.ndarray,
    mhdg: np.ndarray,
    mvis: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cspd: np.ndarray,
    cstate: np.ndarray,
) -> pd.DataFrame:
    """Compute pairwise mouse-cricket metrics and assemble output DataFrame."""
    n = len(mx)
    frames = np.arange(n, dtype=np.int64)
    c_present = cstate != "not_present"

    mc_dist = np.full(n, np.nan, dtype=np.float64)
    nc_dist = np.full(n, np.nan, dtype=np.float64)
    rel_hdg = np.full(n, np.nan, dtype=np.float64)

    mc_dist[c_present] = np.hypot(cx[c_present] - mx[c_present], cy[c_present] - my[c_present])
    nc_dist[c_present] = np.hypot(cx[c_present] - mnx[c_present], cy[c_present] - mny[c_present])

    valid_ang = c_present & (mc_dist >= 0.2)
    bearing_deg = np.degrees(np.arctan2(cy[valid_ang] - my[valid_ang], cx[valid_ang] - mx[valid_ang]))
    rel_hdg[valid_ang] = wrap_deg_pm180(bearing_deg - mhdg[valid_ang])

    m_state = np.where(mvis, "visible", "occluded")
    # Overall tracking_state summarizes cricket+mouse availability
    c_occ = (cstate == "occluded_by_mouse") | (cstate == "interpolated")
    overall = np.where(
        cstate == "not_present",
        "not_present",
        np.where(c_occ | (~mvis), "occluded", "visible"),
    )

    return pd.DataFrame(
        {
            "frame": frames,
            "time_s": np.round(frames / fps, 4),
            "mouse_x_cm": np.round(mx, 4),
            "mouse_y_cm": np.round(my, 4),
            "mouse_nose_x_cm": np.round(mnx, 4),
            "mouse_nose_y_cm": np.round(mny, 4),
            "mouse_speed_cm_s": np.round(mspd, 3),
            "mouse_heading_deg": np.round(mhdg, 2),
            "mouse_tracking_state": m_state,
            "cricket_x_cm": np.round(cx, 4),
            "cricket_y_cm": np.round(cy, 4),
            "cricket_speed_cm_s": np.round(cspd, 3),
            "cricket_tracking_state": cstate,
            "mouse_cricket_dist_cm": np.round(mc_dist, 4),
            "nose_cricket_dist_cm": np.round(nc_dist, 4),
            "heading_rel_cricket_deg": np.round(rel_hdg, 2),
            "tracking_state": overall,
        }
    )


class PredationRenderer:
    """Side-by-side raw overlay (left) + rectified 45x38 cm schematic (right) + bottom HUD."""

    def __init__(self, calib: CalibrationData) -> None:
        self.calib = calib
        self.left_w = 640
        self.right_w = 560
        self.panel_h = 460
        self.hud_h = 64
        self.out_w = self.left_w + self.right_w  # 1200
        self.out_h = self.panel_h + self.hud_h   # 524

        # Fit 45x38 cm arena inside right panel with padding for axis labels
        self.px_per_cm = 10.0
        self.arena_w_px = int(round(ARENA_W_CM * self.px_per_cm))  # 450
        self.arena_h_px = int(round(ARENA_H_CM * self.px_per_cm))  # 380
        self.ox = (self.right_w - self.arena_w_px) // 2 + 12
        self.oy = (self.panel_h - self.arena_h_px) // 2 - 4

        self.floor_poly = self._build_floor_outline_px()
        self.template_right = self._build_right_template()

    def _build_floor_outline_px(self) -> np.ndarray:
        pts = np.vstack([
            np.column_stack([np.linspace(0, ARENA_W_CM, 30), np.zeros(30)]),
            np.column_stack([np.full(25, ARENA_W_CM), np.linspace(0, ARENA_H_CM, 25)]),
            np.column_stack([np.linspace(ARENA_W_CM, 0, 30), np.full(30, ARENA_H_CM)]),
            np.column_stack([np.zeros(25), np.linspace(ARENA_H_CM, 0, 25)]),
        ])
        img_pts = project_world_to_img(pts, self.calib.params, 0.0)
        return img_pts

    def cm_to_schematic_px(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        px = int(round(self.ox + x_cm * self.px_per_cm))
        py = int(round(self.oy + (ARENA_H_CM - y_cm) * self.px_per_cm))
        return px, py

    def _build_right_template(self) -> np.ndarray:
        canvas = np.full((self.panel_h, self.right_w, 3), (26, 28, 34), dtype=np.uint8)
        ax0, ay0 = self.ox, self.oy
        ax1, ay1 = ax0 + self.arena_w_px, ay0 + self.arena_h_px

        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (235, 237, 240), -1)
        for cm in range(5, int(ARENA_W_CM), 5):
            gx = int(round(ax0 + cm * self.px_per_cm))
            cv2.line(canvas, (gx, ay0), (gx, ay1), (210, 213, 218), 1)
        for cm in range(5, int(ARENA_H_CM), 5):
            gy = int(round(ay0 + (ARENA_H_CM - cm) * self.px_per_cm))
            cv2.line(canvas, (ax0, gy), (ax1, gy), (210, 213, 218), 1)

        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (95, 100, 110), 2)
        for cm in range(0, int(ARENA_W_CM) + 1, 10):
            gx = int(round(ax0 + cm * self.px_per_cm))
            cv2.line(canvas, (gx, ay1), (gx, ay1 + 4), (185, 190, 200), 1)
            cv2.putText(canvas, f"{cm}", (gx - (4 if cm == 0 else 8), ay1 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 200, 210), 1, cv2.LINE_AA)
        for cm in range(0, int(ARENA_H_CM) + 1, 10):
            gy = int(round(ay0 + (ARENA_H_CM - cm) * self.px_per_cm))
            cv2.line(canvas, (ax0 - 4, gy), (ax0, gy), (185, 190, 200), 1)
            cv2.putText(canvas, f"{cm}", (ax0 - (18 if cm == 0 else 24), gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (195, 200, 210), 1, cv2.LINE_AA)

        cv2.putText(canvas, "Rectified Arena (45 x 38 cm)", (ax0, ay0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, "X (cm)", (ax0 + self.arena_w_px // 2 - 20, ay1 + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 190, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Y", (12, ay0 + self.arena_h_px // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 190, 200), 1, cv2.LINE_AA)

        # Legend
        cv2.circle(canvas, (ax0 + 275, ay0 - 14), 5, (50, 220, 60), -1, cv2.LINE_AA)
        cv2.putText(canvas, "Mouse", (ax0 + 284, ay0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 240, 170), 1, cv2.LINE_AA)
        cv2.circle(canvas, (ax0 + 345, ay0 - 14), 5, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, "Cricket", (ax0 + 354, ay0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 200, 255), 1, cv2.LINE_AA)
        return canvas

    def render_frame(
        self,
        raw_frame: np.ndarray,
        t: int,
        df: pd.DataFrame,
        trail_len: int = 75,
    ) -> np.ndarray:
        """Render one 1200x524 side-by-side verification frame."""
        # Fit raw frame into (left_w=640, panel_h=460) preserving aspect ratio
        scale = min(self.left_w / float(self.calib.width), self.panel_h / float(self.calib.height))
        rw = int(round(self.calib.width * scale))
        rh = int(round(self.calib.height * scale))
        dx_l = (self.left_w - rw) // 2
        dy_l = (self.panel_h - rh) // 2

        left = np.full((self.panel_h, self.left_w, 3), (18, 20, 24), dtype=np.uint8)
        resized = cv2.resize(raw_frame, (rw, rh), interpolation=cv2.INTER_AREA)
        left[dy_l : dy_l + rh, dx_l : dx_l + rw] = resized

        def w_to_left(wx: float, wy: float, z: float) -> Tuple[int, int]:
            px = project_world_to_img(np.array([[wx, wy]]), self.calib.params, z_plane=z)[0]
            return int(round(dx_l + px[0] * scale)), int(round(dy_l + px[1] * scale))

        # Floor border on left panel
        poly_l = np.column_stack([
            np.round(dx_l + self.floor_poly[:, 0] * scale),
            np.round(dy_l + self.floor_poly[:, 1] * scale),
        ]).astype(np.int32)
        cv2.polylines(left, [poly_l], True, (0, 195, 120), 1, cv2.LINE_AA)

        mx = float(df["mouse_x_cm"].iat[t])
        my = float(df["mouse_y_cm"].iat[t])
        mnx = float(df["mouse_nose_x_cm"].iat[t])
        mny = float(df["mouse_nose_y_cm"].iat[t])
        mspd = float(df["mouse_speed_cm_s"].iat[t])
        mhdg = float(df["mouse_heading_deg"].iat[t])
        m_st = str(df["mouse_tracking_state"].iat[t])

        cx = float(df["cricket_x_cm"].iat[t])
        cy = float(df["cricket_y_cm"].iat[t])
        cspd = float(df["cricket_speed_cm_s"].iat[t])
        c_st = str(df["cricket_tracking_state"].iat[t])
        mc_dist = float(df["mouse_cricket_dist_cm"].iat[t])
        rel_hdg = float(df["heading_rel_cricket_deg"].iat[t])

        hrad = math.radians(mhdg)
        mp0 = w_to_left(mx, my, MOUSE_Z_CM)
        mp_nose = w_to_left(mnx, mny, MOUSE_Z_CM)
        mp_hdg = w_to_left(
            float(np.clip(mx + 4.5 * math.cos(hrad), 0.0, ARENA_W_CM)),
            float(np.clip(my + 4.5 * math.sin(hrad), 0.0, ARENA_H_CM)),
            MOUSE_Z_CM,
        )
        m_col = (50, 245, 70) if m_st == "visible" else (80, 190, 140)
        cv2.arrowedLine(left, mp0, mp_hdg, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(left, mp0, 5, (10, 40, 10), -1, cv2.LINE_AA)
        cv2.circle(left, mp0, 3, m_col, -1, cv2.LINE_AA)
        cv2.circle(left, mp_nose, 3, (255, 220, 40), -1, cv2.LINE_AA)

        # Right schematic panel
        right = self.template_right.copy()
        t_start = max(0, t - trail_len + 1)
        span = max(1, t - t_start)

        mx_arr = df["mouse_x_cm"].to_numpy(dtype=np.float64)
        my_arr = df["mouse_y_cm"].to_numpy(dtype=np.float64)
        cx_arr = df["cricket_x_cm"].to_numpy(dtype=np.float64)
        cy_arr = df["cricket_y_cm"].to_numpy(dtype=np.float64)
        cst_arr = df["cricket_tracking_state"].to_numpy()

        for k in range(t_start, t):
            age = (k + 1 - t_start) / float(span)
            thick = 1 if age < 0.4 else 2
            col_m = (
                int(round(140 * (1.0 - age) + 30 * age)),
                int(round(190 * (1.0 - age) + 230 * age)),
                int(round(140 * (1.0 - age) + 40 * age)),
            )
            cv2.line(right, self.cm_to_schematic_px(mx_arr[k], my_arr[k]), self.cm_to_schematic_px(mx_arr[k + 1], my_arr[k + 1]), col_m, thick, cv2.LINE_AA)

            if cst_arr[k] != "not_present" and cst_arr[k + 1] != "not_present":
                if not (math.isnan(cx_arr[k]) or math.isnan(cx_arr[k + 1])):
                    col_c = (
                        int(round(180 * (1.0 - age) + 20 * age)),
                        int(round(180 * (1.0 - age) + 145 * age)),
                        int(round(200 * (1.0 - age) + 255 * age)),
                    )
                    cv2.line(right, self.cm_to_schematic_px(cx_arr[k], cy_arr[k]), self.cm_to_schematic_px(cx_arr[k + 1], cy_arr[k + 1]), col_c, thick, cv2.LINE_AA)

        sc_m = self.cm_to_schematic_px(mx, my)
        sc_n = self.cm_to_schematic_px(mnx, mny)
        sc_h = self.cm_to_schematic_px(
            float(np.clip(mx + 4.2 * math.cos(hrad), 0.0, ARENA_W_CM)),
            float(np.clip(my + 4.2 * math.sin(hrad), 0.0, ARENA_H_CM)),
        )

        # Aiming line & cricket marker
        if c_st != "not_present" and not math.isnan(cx):
            cp_l = w_to_left(cx, cy, CRICKET_Z_CM)
            sc_c = self.cm_to_schematic_px(cx, cy)
            if c_st == "visible":
                cv2.line(right, sc_m, sc_c, (190, 190, 190), 1, cv2.LINE_AA)
                cv2.circle(left, cp_l, 7, (0, 140, 255), 2, cv2.LINE_AA)
                cv2.circle(left, cp_l, 2, (0, 215, 255), -1, cv2.LINE_AA)
                cv2.circle(right, sc_c, 6, (0, 130, 255), -1, cv2.LINE_AA)
                cv2.circle(right, sc_c, 7, (40, 40, 40), 1, cv2.LINE_AA)
            elif c_st == "occluded_by_mouse":
                cv2.circle(left, mp_nose, 8, (220, 70, 240), 2, cv2.LINE_AA)
                cv2.putText(left, "OCC-M", (mp_nose[0] + 10, mp_nose[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 70, 240), 1, cv2.LINE_AA)
                cv2.circle(right, sc_n, 8, (210, 60, 220), 2, cv2.LINE_AA)
                cv2.putText(right, "OCC-M", (sc_n[0] + 10, sc_n[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 40, 190), 1, cv2.LINE_AA)
            else:
                # Interpolated non-mouse-occluded jump
                cv2.line(right, sc_m, sc_c, (190, 190, 190), 1, cv2.LINE_AA)
                cv2.circle(left, cp_l, 8, (240, 200, 50), 2, cv2.LINE_AA)
                cv2.putText(left, "INTERP", (cp_l[0] + 10, cp_l[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 200, 50), 1, cv2.LINE_AA)
                cv2.circle(right, sc_c, 7, (220, 180, 30), 2, cv2.LINE_AA)
                cv2.putText(right, "INTERP", (sc_c[0] + 9, sc_c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 150, 20), 1, cv2.LINE_AA)

        cv2.circle(right, sc_m, 7, (15, 45, 15), -1, cv2.LINE_AA)
        cv2.circle(right, sc_m, 5, m_col, -1, cv2.LINE_AA)
        cv2.arrowedLine(right, sc_m, sc_h, (0, 215, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(right, sc_n, 3, (255, 200, 20), -1, cv2.LINE_AA)

        top_row = np.hstack([left, right])

        # Bottom HUD bar
        hud = np.full((self.hud_h, self.out_w, 3), (20, 22, 28), dtype=np.uint8)
        sec = t / self.calib.fps
        line1 = (
            f"t={sec:5.2f}s (f={t:4d})  |  Mouse: pos=({mx:4.1f},{my:4.1f})cm  nose=({mnx:4.1f},{mny:4.1f})cm  "
            f"spd={mspd:5.1f}cm/s  hdg={mhdg:+6.1f}deg  [{m_st}]"
        )
        if c_st != "not_present" and not math.isnan(cx):
            rel_s = f"{rel_hdg:+6.1f}deg" if not math.isnan(rel_hdg) else "N/A"
            line2 = (
                f"Cricket: pos=({cx:4.1f},{cy:4.1f})cm  spd={cspd:5.1f}cm/s  [{c_st}]  |  "
                f"Dist={mc_dist:4.1f}cm   RelHdg={rel_s}"
            )
        else:
            line2 = "Cricket: [not_present]  |  Dist=N/A   RelHdg=N/A"
        if c_st == "visible":
            hud2_col = (160, 220, 255)
        elif c_st == "occluded_by_mouse":
            hud2_col = (230, 140, 240)
        elif c_st == "interpolated":
            hud2_col = (245, 215, 110)
        else:
            hud2_col = (160, 165, 175)
        cv2.putText(hud, line1, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 235), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, hud2_col, 1, cv2.LINE_AA)

        return np.vstack([top_row, hud])


def render_verification_video(
    video_path: Path,
    mp4_path: Path,
    calib: CalibrationData,
    df: pd.DataFrame,
) -> None:
    """Render side-by-side verification movie (<stem>_tracked.mp4)."""
    t0 = time.perf_counter()
    renderer = PredationRenderer(calib)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(mp4_path), fourcc, calib.fps, (renderer.out_w, renderer.out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {mp4_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Could not reopen video for rendering: {video_path}")

    n = len(df)
    for t in range(n):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        writer.write(renderer.render_frame(fr, t, df))
        if (t + 1) % 500 == 0 or t == n - 1:
            dt_s = time.perf_counter() - t0
            print(f"[Render] {t + 1}/{n} ({100.0 * (t + 1) / n:.1f}%) @ {(t + 1) / max(dt_s, 1e-6):.0f} fps")

    cap.release()
    writer.release()
    print(f"[Video] Saved verification movie -> {mp4_path}")


def save_spotcheck_grid(
    video_path: Path,
    out_path: Path,
    calib: CalibrationData,
    df: pd.DataFrame,
) -> None:
    """Save 4x3 multi-frame spotcheck grid sampling normal, closest approach, occluded, absent & jump frames."""
    n = len(df)
    mx = df["mouse_x_cm"].to_numpy(dtype=np.float64)
    my = df["mouse_y_cm"].to_numpy(dtype=np.float64)
    mnx = df["mouse_nose_x_cm"].to_numpy(dtype=np.float64)
    mny = df["mouse_nose_y_cm"].to_numpy(dtype=np.float64)
    mhdg = df["mouse_heading_deg"].to_numpy(dtype=np.float64)
    mspd = df["mouse_speed_cm_s"].to_numpy(dtype=np.float64)
    cx = df["cricket_x_cm"].to_numpy(dtype=np.float64)
    cy = df["cricket_y_cm"].to_numpy(dtype=np.float64)
    cst = df["cricket_tracking_state"].to_numpy()
    dist = df["mouse_cricket_dist_cm"].to_numpy(dtype=np.float64)

    picks: List[Tuple[int, str]] = [(0, "Start f=0")]

    vis_c = np.where(cst == "visible")[0]
    occ_m_c = np.where(cst == "occluded_by_mouse")[0]
    interp_c = np.where(cst == "interpolated")[0]
    abs_c = np.where(cst == "not_present")[0]

    if len(vis_c) > 0:
        d_vis = dist[vis_c]
        closest_i = int(vis_c[int(np.argmin(d_vis))])
        picks.append((closest_i, f"Closest ({dist[closest_i]:.1f}cm)"))
        picks.append((int(vis_c[len(vis_c) // 3]), "Cricket vis-1"))
        picks.append((int(vis_c[(2 * len(vis_c)) // 3]), "Cricket vis-2"))
        picks.append((int(vis_c[-1]), "Last cricket vis"))

    if len(occ_m_c) > 0:
        picks.append((int(occ_m_c[0]), "Occ-M start"))
        picks.append((int(occ_m_c[len(occ_m_c) // 2]), "Occ-M mid"))
        if len(occ_m_c) > 2:
            picks.append((int(occ_m_c[-1]), "Occ-M end"))

    if len(interp_c) > 0:
        picks.append((int(interp_c[len(interp_c) // 2]), "Interp mid"))

    if len(abs_c) > 0:
        picks.append((int(abs_c[len(abs_c) // 2]), "Not present"))

    # Largest mouse jump & largest cricket visible-to-visible jump
    m_steps = np.hypot(np.diff(mx), np.diff(my))
    if len(m_steps) > 0:
        jf = int(np.argmax(m_steps)) + 1
        picks.append((jf, f"M-jump ({m_steps[jf - 1]:.2f}cm)"))

    if len(vis_c) > 1:
        c_steps = np.hypot(np.diff(cx[vis_c]), np.diff(cy[vis_c]))
        cj_i = int(np.argmax(c_steps)) + 1
        picks.append((int(vis_c[cj_i]), f"C-jump ({c_steps[cj_i - 1]:.1f}cm)"))

    picks.append((int(np.argmax(mspd)), "Peak M-spd"))
    picks.append((n - 1, f"End f={n - 1}"))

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

    # Crop raw view around active arena bounding box so small viewports (M4/M5) are crisp!
    ax0, ay0, ax1, ay1 = calib.active_bbox
    aw, ah = ax1 - ax0 + 1, ay1 - ay0 + 1

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    tw, th = 420, 310
    img_h = 240
    for fi, tag in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or fr is None:
            fr = np.zeros((calib.height, calib.width, 3), dtype=np.uint8)

        # Draw floor border
        for wline in (
            np.column_stack([np.linspace(0, ARENA_W_CM, 30), np.zeros(30)]),
            np.column_stack([np.linspace(0, ARENA_W_CM, 30), np.full(30, ARENA_H_CM)]),
            np.column_stack([np.zeros(20), np.linspace(0, ARENA_H_CM, 20)]),
            np.column_stack([np.full(20, ARENA_W_CM), np.linspace(0, ARENA_H_CM, 20)]),
        ):
            cv2.polylines(fr, [project_world_to_img(wline, calib.params, 0.0).astype(np.int32)], False, (0, 195, 120), 1, cv2.LINE_AA)

        hrad = math.radians(mhdg[fi])
        mp0 = project_world_to_img(np.array([[mx[fi], my[fi]]]), calib.params, MOUSE_Z_CM)[0]
        mp1 = project_world_to_img(
            np.array([[np.clip(mx[fi] + 4.5 * math.cos(hrad), 0.0, ARENA_W_CM), np.clip(my[fi] + 4.5 * math.sin(hrad), 0.0, ARENA_H_CM)]]),
            calib.params,
            MOUSE_Z_CM,
        )[0]
        mpn = project_world_to_img(np.array([[mnx[fi], mny[fi]]]), calib.params, MOUSE_Z_CM)[0]
        cv2.arrowedLine(fr, (int(round(mp0[0])), int(round(mp0[1]))), (int(round(mp1[0])), int(round(mp1[1]))), (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(fr, (int(round(mp0[0])), int(round(mp0[1]))), 4, (0, 255, 70), -1, cv2.LINE_AA)
        cv2.circle(fr, (int(round(mpn[0])), int(round(mpn[1]))), 3, (255, 215, 40), -1, cv2.LINE_AA)

        if cst[fi] != "not_present" and not math.isnan(cx[fi]):
            if cst[fi] == "visible":
                cp = project_world_to_img(np.array([[cx[fi], cy[fi]]]), calib.params, CRICKET_Z_CM)[0]
                cv2.circle(fr, (int(round(cp[0])), int(round(cp[1]))), 6, (0, 140, 255), 2, cv2.LINE_AA)
            elif cst[fi] == "occluded_by_mouse":
                cv2.circle(fr, (int(round(mpn[0])), int(round(mpn[1]))), 8, (220, 70, 240), 2, cv2.LINE_AA)
            else:
                cp = project_world_to_img(np.array([[cx[fi], cy[fi]]]), calib.params, CRICKET_Z_CM)[0]
                cv2.circle(fr, (int(round(cp[0])), int(round(cp[1]))), 7, (240, 200, 50), 2, cv2.LINE_AA)

        sub = fr[ay0 : ay1 + 1, ax0 : ax1 + 1]
        scale = min(tw / float(aw), img_h / float(ah))
        nw, nh = int(round(aw * scale)), int(round(ah * scale))
        ox_c, oy_c = (tw - nw) // 2, (img_h - nh) // 2
        img_box = np.full((img_h, tw, 3), (15, 17, 20), dtype=np.uint8)
        img_box[oy_c : oy_c + nh, ox_c : ox_c + nw] = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)

        strip = np.full((th - img_h, tw, 3), (26, 28, 34), dtype=np.uint8)
        sx0, sy0, sw, sh = 12, 22, 86, 42
        cv2.rectangle(strip, (sx0, sy0), (sx0 + sw, sy0 + sh), (230, 232, 236), -1)
        px_s = sw / ARENA_W_CM
        py_s = sh / ARENA_H_CM
        sm = (int(round(sx0 + mx[fi] * px_s)), int(round(sy0 + (ARENA_H_CM - my[fi]) * py_s)))
        cv2.circle(strip, sm, 3, (40, 220, 60), -1)
        if cst[fi] != "not_present" and not math.isnan(cx[fi]):
            sc = (int(round(sx0 + cx[fi] * px_s)), int(round(sy0 + (ARENA_H_CM - cy[fi]) * py_s)))
            c_col = (0, 130, 255) if cst[fi] == "visible" else ((210, 60, 220) if cst[fi] == "occluded_by_mouse" else (240, 200, 50))
            cv2.circle(strip, sc, 4 if cst[fi] == "occluded_by_mouse" else 3, c_col, 1 if cst[fi] == "occluded_by_mouse" else -1)

        cv2.putText(strip, f"{tag} | f={fi} ({fi / calib.fps:.1f}s) C:{cst[fi]}", (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 240, 245), 1, cv2.LINE_AA)
        d_str = f"{dist[fi]:.1f}cm" if not math.isnan(dist[fi]) else "N/A"
        cv2.putText(strip, f"M=({mx[fi]:.1f},{my[fi]:.1f}) spd={mspd[fi]:.0f} h={mhdg[fi]:+.0f}", (108, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (215, 225, 235), 1, cv2.LINE_AA)
        c_str = f"({cx[fi]:.1f},{cy[fi]:.1f})" if not math.isnan(cx[fi]) else "N/A"
        cv2.putText(strip, f"C={c_str} d={d_str}", (108, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (130, 220, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([img_box, strip]))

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
    df: pd.DataFrame,
) -> None:
    """Save 4-panel full-session quantitative trace QC figure."""
    t_s = df["time_s"].to_numpy(dtype=np.float64)
    mx = df["mouse_x_cm"].to_numpy(dtype=np.float64)
    my = df["mouse_y_cm"].to_numpy(dtype=np.float64)
    mspd = df["mouse_speed_cm_s"].to_numpy(dtype=np.float64)
    cx = df["cricket_x_cm"].to_numpy(dtype=np.float64)
    cy = df["cricket_y_cm"].to_numpy(dtype=np.float64)
    cspd = df["cricket_speed_cm_s"].to_numpy(dtype=np.float64)
    cst = df["cricket_tracking_state"].to_numpy()
    dist = df["mouse_cricket_dist_cm"].to_numpy(dtype=np.float64)
    rel_h = df["heading_rel_cricket_deg"].to_numpy(dtype=np.float64)

    fig, axes = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True)

    # Shade occluded (magenta) and not_present (gray) cricket intervals
    def _shade(mask: np.ndarray, color: str, alpha: float) -> None:
        edges = np.diff(np.r_[False, mask, False].astype(int))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        for a, b in zip(starts, ends):
            for ax in axes:
                ax.axvspan(t_s[a], t_s[min(len(t_s) - 1, b - 1)], color=color, alpha=alpha)

    _shade(cst == "occluded_by_mouse", "magenta", 0.14)
    _shade(cst == "interpolated", "cyan", 0.18)
    _shade(cst == "not_present", "gray", 0.16)

    axes[0].plot(t_s, mx, color="tab:green", lw=1.2, label="Mouse X")
    axes[0].plot(t_s, my, color="tab:olive", lw=1.0, label="Mouse Y")
    axes[0].plot(t_s, cx, color="tab:orange", lw=1.2, ls="--", label="Cricket X")
    axes[0].plot(t_s, cy, color="tab:red", lw=1.0, ls=":", label="Cricket Y")
    axes[0].axvspan(0, 0, color="magenta", alpha=0.22, label="Occ by mouse")
    axes[0].axvspan(0, 0, color="cyan", alpha=0.28, label="Interpolated")
    axes[0].set_ylabel("Pos (cm)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=6)
    axes[0].set_title(f"{stem} — RMSE={calib.rmse_px:.2f}px | scale={calib.px_per_cm:.2f}px/cm")

    axes[1].plot(t_s, mspd, color="tab:green", lw=1.1, label="Mouse speed")
    axes[1].plot(t_s, cspd, color="tab:orange", lw=1.0, alpha=0.85, label="Cricket speed")
    axes[1].set_ylabel("Speed (cm/s)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=2)

    axes[2].plot(t_s, dist, color="tab:blue", lw=1.2, label="Mouse-Cricket dist (cm)")
    axes[2].set_ylabel("Dist (cm)")
    axes[2].legend(loc="upper right", fontsize=8)

    axes[3].plot(t_s, rel_h, ".", ms=2.0, color="purple", alpha=0.75, label="Rel heading (deg)")
    axes[3].axhline(0.0, color="k", ls="--", lw=0.7)
    axes[3].set_ylim(-190, 190)
    axes[3].set_ylabel("Rel heading (deg)")
    axes[3].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=130)
    plt.close(fig)
    print(f"[QC] Saved trace plot -> {out_path}")


def run_audit(df: pd.DataFrame, calib: CalibrationData) -> None:
    """Print full-session quantitative QC summary for one video."""
    n = len(df)
    mx = df["mouse_x_cm"].to_numpy(dtype=np.float64)
    my = df["mouse_y_cm"].to_numpy(dtype=np.float64)
    mspd = df["mouse_speed_cm_s"].to_numpy(dtype=np.float64)
    mvis = (df["mouse_tracking_state"] == "visible").to_numpy()
    m_steps = np.hypot(np.diff(mx), np.diff(my))

    cst = df["cricket_tracking_state"].to_numpy()
    c_vis_n = int((cst == "visible").sum())
    c_occm_n = int((cst == "occluded_by_mouse").sum())
    c_int_n = int((cst == "interpolated").sum())
    c_abs_n = int((cst == "not_present").sum())

    cx = df["cricket_x_cm"].to_numpy(dtype=np.float64)
    cy = df["cricket_y_cm"].to_numpy(dtype=np.float64)
    vis_idx = np.where(cst == "visible")[0]
    if len(vis_idx) > 1:
        c_vis_steps = np.hypot(np.diff(cx[vis_idx]), np.diff(cy[vis_idx]))
        c_max_jump = float(c_vis_steps.max())
        c_jumps_5 = int((c_vis_steps > 5.0).sum())
    else:
        c_max_jump = 0.0
        c_jumps_5 = 0

    dist = df["mouse_cricket_dist_cm"].to_numpy(dtype=np.float64)
    valid_d = dist[~np.isnan(dist)]
    min_d = float(valid_d.min()) if len(valid_d) else float("nan")

    print("\n=== PREDATION TRACKING AUDIT ===")
    print(f"Frames: {n} ({n / calib.fps:.2f}s @ {calib.fps:.3f} fps) | RMSE={calib.rmse_px:.3f} px | scale={calib.px_per_cm:.2f} px/cm")
    print(f"Mouse:   vis={mvis.sum()}/{n} ({100.0 * mvis.mean():.1f}%) | max_step={m_steps.max():.2f}cm | p95_spd={np.percentile(mspd, 95):.1f}cm/s max={mspd.max():.1f}cm/s")
    print(
        f"Cricket: vis={c_vis_n} ({100.0 * c_vis_n / n:.1f}%) | occ_mouse={c_occm_n} ({100.0 * c_occm_n / n:.1f}%) | "
        f"interp={c_int_n} ({100.0 * c_int_n / n:.1f}%) | not_present={c_abs_n} ({100.0 * c_abs_n / n:.1f}%)"
    )
    if len(vis_idx) > 0:
        print(f"Cricket span: f=[{vis_idx[0]}..{vis_idx[-1]}] | max_vis_jump={c_max_jump:.2f}cm (>5cm: {c_jumps_5}) | min_dist={min_d:.2f}cm")
    print("================================\n")


# =============================================================================
# Step 5: Per-Video Pipeline Driver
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
    df: pd.DataFrame,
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

    n = len(df)
    mx_arr = df["mouse_x_cm"].to_numpy(dtype=np.float64)
    my_arr = df["mouse_y_cm"].to_numpy(dtype=np.float64)
    mnx_arr = df["mouse_nose_x_cm"].to_numpy(dtype=np.float64)
    mny_arr = df["mouse_nose_y_cm"].to_numpy(dtype=np.float64)
    mhdg_arr = df["mouse_heading_deg"].to_numpy(dtype=np.float64)
    mspd_arr = df["mouse_speed_cm_s"].to_numpy(dtype=np.float64)
    cx_arr = df["cricket_x_cm"].to_numpy(dtype=np.float64)
    cy_arr = df["cricket_y_cm"].to_numpy(dtype=np.float64)
    cspd_arr = df["cricket_speed_cm_s"].to_numpy(dtype=np.float64)
    cst_arr = df["cricket_tracking_state"].astype(str).to_numpy()
    dist_arr = df["mouse_cricket_dist_cm"].to_numpy(dtype=np.float64)
    bearing_arr = df["heading_rel_cricket_deg"].to_numpy(dtype=np.float64)

    auto_cands: List[int] = [0]
    vis_c = np.where(cst_arr == "visible")[0]
    if len(vis_c) > 0:
        d_fin = np.where(np.isfinite(dist_arr), dist_arr, np.inf)
        auto_cands.append(int(vis_c[0]))
        auto_cands.append(int(np.nanargmax(np.where(np.isfinite(dist_arr), dist_arr, -1.0))))
        if np.any(np.isfinite(d_fin)):
            auto_cands.append(int(np.argmin(d_fin)))
    for st_name in ("occluded_by_mouse", "interpolated"):
        s_idx = np.where(cst_arr == st_name)[0]
        if len(s_idx) > 0:
            auto_cands.append(int(s_idx[len(s_idx) // 2]))
    if np.any(np.isfinite(mspd_arr)):
        auto_cands.append(int(np.nanargmax(np.where(np.isfinite(mspd_arr), mspd_arr, -1.0))))
    if np.any(np.isfinite(cspd_arr)):
        auto_cands.append(int(np.nanargmax(np.where(np.isfinite(cspd_arr), cspd_arr, -1.0))))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    # 3. Background + floor & mouse_floor masks
    bg_vis = cv2.cvtColor(bg_p95, cv2.COLOR_GRAY2BGR)
    c_vf, _ = cv2.findContours(calib.valid_floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_mf, _ = cv2.findContours(calib.mouse_floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(bg_vis, c_mf, -1, (220, 120, 40), 2)
    cv2.drawContours(bg_vis, c_vf, -1, (60, 230, 120), 2)
    bg_path = st_dir / "background_p95.png"
    cv2.imwrite(str(bg_path), _stage_banner(bg_vis, "3. Reference Background (p95) & Floor Masks", f"green=valid_floor_mask | blue=mouse_floor_mask | px_per_cm={calib.px_per_cm:.1f}"))

    px_cm = calib.px_per_cm
    ys_f, xs_f = np.where(calib.mouse_floor_mask)
    y0, y1 = max(0, int(ys_f.min()) - 2), min(calib.height, int(ys_f.max()) + 3)
    x0, x1 = max(0, int(xs_f.min()) - 2), min(calib.width, int(xs_f.max()) + 3)
    valid_roi = calib.valid_floor_mask[y0:y1, x0:x1]
    mouse_roi = calib.mouse_floor_mask[y0:y1, x0:x1]
    bg_roi = bg_p95[y0:y1, x0:x1]

    sub_mask = calib.inner_floor_mask[y0:y1:3, x0:x1:3]
    in_ys_s, in_xs_s = np.where(sub_mask)
    in_ys, in_xs = in_ys_s * 3 + y0, in_xs_s * 3 + x0
    ref_vals = bg_p95[in_ys, in_xs]
    ref_p85 = float(np.percentile(ref_vals, 85)) if len(ref_vals) > 20 else 170.0
    p85_rank = 0.85 * len(in_ys)
    ramp = np.arange(256, dtype=np.float32)

    k_body_open = _ell_kernel(_odd_int(0.75 * px_cm, minimum=3))
    k_c_close = _ell_kernel(3)
    k_3_ell = _ell_kernel(3)

    renderer = PredationRenderer(calib)
    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "mouse_fg_mask": {},
        "mouse_anatomy_nose": {},
        "predator_masked_cricket": {},
        "joint_viterbi_output": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    ax0, ay0, ax1, ay1 = calib.active_bbox
    cap = cv2.VideoCapture(str(video_path))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fk = str(t)
            cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Raw input
            raw_vis = frame.copy()
            cv2.rectangle(raw_vis, (ax0, ay0), (ax1, ay1), (80, 210, 120), 1)
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(raw_vis, f"1. Raw Input Frame | f={t}", f"t={t/calib.fps:.2f}s | cricket_state={cst_arr[t]} | dist={dist_arr[t]:.1f}cm"))
            stage_imgs["raw_input"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(t / calib.fps, 3), "cricket_state": cst_arr[t]}

            # LUT-normalized diff inside mouse_roi
            vals = cur_gray[in_ys, in_xs]
            if len(vals) >= 20:
                cdf = np.cumsum(np.bincount(vals, minlength=256))
                cur_p85 = float(np.searchsorted(cdf, p85_rank))
                gain = float(np.clip(cur_p85 / max(ref_p85, 1.0), 0.80, 1.25))
                scaled_bg = cv2.LUT(bg_roi, np.clip(ramp * gain + 0.5, 0.0, 255.0).astype(np.uint8))
            else:
                scaled_bg = bg_roi
            cur_roi = cur_gray[y0:y1, x0:x1]
            diff_roi = cv2.subtract(scaled_bg, cur_roi)

            body_mask = np.zeros_like(diff_roi, dtype=np.uint8)
            body_mask[mouse_roi & (diff_roi > 45) & (cur_roi < 95)] = 255
            body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, k_body_open)

            # 4. Mouse foreground mask
            heat_m = cv2.applyColorMap(np.clip(np.where(mouse_roi, diff_roi, 0).astype(np.float32) * 2.1, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            mfg_vis = frame.copy()
            mfg_vis[y0:y1, x0:x1] = cv2.addWeighted(frame[y0:y1, x0:x1], 0.35, heat_m, 0.65, 0.0)
            c_bm, _ = cv2.findContours(body_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mfg_vis[y0:y1, x0:x1], c_bm, -1, (0, 255, 150), 2)
            mfg_p = st_dir / f"mouse_fg_mask_s{t:06d}.png"
            m_area = int((body_mask > 0).sum())
            cv2.imwrite(str(mfg_p), _stage_banner(mfg_vis, f"4. Mouse Foreground Mask | f={t}", f"body_px={m_area} | diff_max={int(diff_roi[mouse_roi].max()) if np.any(mouse_roi) else 0}"))
            stage_imgs["mouse_fg_mask"][fk] = f"{stem}_stages/{mfg_p.name}"
            stage_metrics["mouse_fg_mask"][fk] = {"body_px": m_area}

            # 5. Mouse Anatomy, Nose & Heading
            pt_m = project_world_to_img(np.array([[mx_arr[t], my_arr[t]]]), calib.params, z_plane=MOUSE_Z_CM)[0]
            pt_n = project_world_to_img(np.array([[mnx_arr[t], mny_arr[t]]]), calib.params, z_plane=MOUSE_Z_CM)[0]
            ux, uy = int(round(pt_m[0])), int(round(pt_m[1]))
            half_c = max(65, int(round(10.0 * px_cm)))
            cx0, cx1 = max(0, ux - half_c), min(calib.width, ux + half_c)
            cy0, cy1 = max(0, uy - half_c), min(calib.height, uy + half_c)
            crop = frame[cy0:cy1, cx0:cx1].copy()
            if cx1 > cx0 and cy1 > cy0:
                if (y1 > cy0 and y0 < cy1) and (x1 > cx0 and x0 < cx1):
                    oy0, oy1 = max(cy0, y0), min(cy1, y1)
                    ox0, ox1 = max(cx0, x0), min(cx1, x1)
                    c_sub, _ = cv2.findContours(body_mask[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(crop[oy0 - cy0 : oy1 - cy0, ox0 - cx0 : ox1 - cx0], c_sub, -1, (0, 235, 140), 2)
                hrad = math.radians(float(mhdg_arr[t]))
                pt_h = project_world_to_img(np.array([[mx_arr[t] + 4.5 * math.cos(hrad), my_arr[t] + 4.5 * math.sin(hrad)]]), calib.params, z_plane=MOUSE_Z_CM)[0]
                p0_c = (ux - cx0, uy - cy0)
                p1_c = (int(round(pt_h[0])) - cx0, int(round(pt_h[1])) - cy0)
                pn_c = (int(round(pt_n[0])) - cx0, int(round(pt_n[1])) - cy0)
                cv2.circle(crop, p0_c, 5, (0, 255, 120), -1, cv2.LINE_AA)
                cv2.arrowedLine(crop, p0_c, p1_c, (0, 235, 255), 2, cv2.LINE_AA, tipLength=0.32)
                cv2.circle(crop, pn_c, 5, (255, 210, 40), -1, cv2.LINE_AA)
                crop = cv2.resize(crop, (520, int(round(520 * crop.shape[0] / max(1, crop.shape[1])))), interpolation=cv2.INTER_NEAREST)
            ana_p = st_dir / f"mouse_anatomy_nose_s{t:06d}.png"
            sub_ana = f"mouse_hdg={mhdg_arr[t]:+.1f}deg | nose=({mnx_arr[t]:.1f},{mny_arr[t]:.1f})cm"
            if p1 is not None and t < p1.n_frames and p1.m_n[t] > 0:
                sub_ana += f" | head_conf={float(p1.m_head_conf[t, 0]):.2f} | tail_conf={float(p1.m_tail_conf[t, 0]):.2f}"
            cv2.imwrite(str(ana_p), _stage_banner(crop, f"5. Mouse Torso, Nose & Heading Cues | f={t}", sub_ana, max_w=720))
            stage_imgs["mouse_anatomy_nose"][fk] = f"{stem}_stages/{ana_p.name}"
            stage_metrics["mouse_anatomy_nose"][fk] = {"heading_deg": round(float(mhdg_arr[t]), 2), "nose_x_cm": round(float(mnx_arr[t]), 2), "nose_y_cm": round(float(mny_arr[t]), 2)}

            # 6. Hierarchical Predator-Masked Cricket Detection
            fg_26 = ((diff_roi > 26) & mouse_roi).astype(np.uint8)
            _, fg_lbl = cv2.connectedComponents(fg_26, connectivity=8)
            nlab, labels, stats, _ = cv2.connectedComponentsWithStats(body_mask, connectivity=8)
            mouse_excl = np.zeros_like(fg_26, dtype=bool)
            for lab in range(1, nlab):
                if int(stats[lab, cv2.CC_STAT_AREA]) >= max(80.0, 4.5 * calib.px2_per_cm2):
                    bsub = labels == lab
                    for fid in np.unique(fg_lbl[bsub]):
                        if fid > 0:
                            mouse_excl |= (fg_lbl == fid)
            mouse_excl |= (cv2.dilate(body_mask, k_3_ell) > 0)
            crick_fg = ((diff_roi > 24) & (~mouse_excl) & valid_roi).astype(np.uint8) * 255
            crick_fg = cv2.morphologyEx(crick_fg, cv2.MORPH_CLOSE, k_c_close)

            surv_diff = np.where(valid_roi & (~mouse_excl), diff_roi, 0).astype(np.uint8)
            heat_c = cv2.applyColorMap(np.clip(surv_diff.astype(np.float32) * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            crk_vis = frame.copy()
            roi_crk = cv2.addWeighted(frame[y0:y1, x0:x1], 0.35, heat_c, 0.65, 0.0)
            roi_crk[mouse_excl] = (roi_crk[mouse_excl].astype(np.float32) * 0.45 + np.array([110, 20, 120])).astype(np.uint8)
            c_cf, _ = cv2.findContours(crick_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(roi_crk, c_cf, -1, (0, 255, 255), 2)
            crk_vis[y0:y1, x0:x1] = roi_crk
            n_cc = 0
            if p1 is not None and t < p1.n_frames:
                n_cc = int(p1.c_n[t])
                for ck in range(n_cc):
                    if np.isfinite(p1.c_x[t, ck]) and np.isfinite(p1.c_y[t, ck]):
                        cp_px = project_world_to_img(np.array([[float(p1.c_x[t, ck]), float(p1.c_y[t, ck])]]), calib.params, z_plane=CRICKET_Z_CM)[0]
                        cv2.circle(crk_vis, (int(round(cp_px[0])), int(round(cp_px[1]))), 9 if ck == 0 else 6, (0, 220, 255) if ck == 0 else (255, 190, 60), 2, cv2.LINE_AA)
            crk_p = st_dir / f"predator_masked_cricket_s{t:06d}.png"
            cv2.imwrite(str(crk_p), _stage_banner(crk_vis, f"6. Predator-Masked Cricket Detection | f={t}", f"magenta=excluded_mouse | c_cands={n_cc} | cricket_state={cst_arr[t]}"))
            stage_imgs["predator_masked_cricket"][fk] = f"{stem}_stages/{crk_p.name}"
            stage_metrics["predator_masked_cricket"][fk] = {"cricket_cands": n_cc, "cricket_state": cst_arr[t]}

            # 7. Joint Viterbi output
            out_vis = renderer.render_frame(frame, t, df)
            v_p = st_dir / f"joint_viterbi_output_s{t:06d}.png"
            cv2.imwrite(str(v_p), _stage_banner(out_vis, f"7. Joint Viterbi & Occlusion Output | f={t}", f"dist={dist_arr[t]:.1f}cm | bearing={bearing_arr[t]:+.1f}deg | cricket={cst_arr[t]}"))
            stage_imgs["joint_viterbi_output"][fk] = f"{stem}_stages/{v_p.name}"
            stage_metrics["joint_viterbi_output"][fk] = {
                "dist_cm": None if not np.isfinite(dist_arr[t]) else round(float(dist_arr[t]), 2),
                "bearing_deg": None if not np.isfinite(bearing_arr[t]) else round(float(bearing_arr[t]), 2),
                "cricket_state": cst_arr[t],
            }
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "predation",
        "script": str(Path(__file__).resolve()),
        "video": str(video_path.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw Input Frame", "category": "input_sync", "description": "Raw RGB frame with active viewport box.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "arena_calibration", "title": "3D Arena Calibration", "category": "calibration", "description": "Pinhole + radial distortion fit on 45x38 cm floor seams.", "scope": "session", "image": cal_png.name, "metrics": {"rmse_px": round(float(calib.rmse_px), 3), "px_per_cm": round(float(calib.px_per_cm), 2)}},
            {"id": "background_p95", "title": "Background & Floor Masks", "category": "background", "description": "p95 background reference overlaid with floor and mouse_floor masks.", "scope": "session", "image": f"{stem}_stages/{bg_path.name}"},
            {"id": "mouse_fg_mask", "title": "Mouse Foreground Mask", "category": "detection", "description": "LUT illumination-normalized difference inside mouse_floor_mask.", "scope": "frame", "images": stage_imgs["mouse_fg_mask"], "metrics": stage_metrics["mouse_fg_mask"]},
            {"id": "mouse_anatomy_nose", "title": "Mouse Anatomy & Nose", "category": "anatomy", "description": "Zoomed mouse contour, distance-transform core, nose localization, and 360-deg heading.", "scope": "frame", "images": stage_imgs["mouse_anatomy_nose"], "metrics": stage_metrics["mouse_anatomy_nose"]},
            {"id": "predator_masked_cricket", "title": "Predator-Masked Cricket", "category": "detection", "description": "Hierarchical subtraction removing predator mask before cricket detection.", "scope": "frame", "images": stage_imgs["predator_masked_cricket"], "metrics": stage_metrics["predator_masked_cricket"]},
            {"id": "joint_viterbi_output", "title": "Joint Viterbi Output", "category": "temporal", "description": "Final mouse + cricket trajectories, head-occlusion state, and rectified schematic.", "scope": "frame", "images": stage_imgs["joint_viterbi_output"], "metrics": stage_metrics["joint_viterbi_output"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "Multi-frame predation spotcheck grid (approach, occlusion, pursuit).", "scope": "session", "image": spot_png.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Mouse/cricket trajectories, distance, bearing, and speeds.", "scope": "session", "image": trace_png.name},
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
    bg_p95, m_occ, width, height, fps, n_frames = extract_background_and_occupancy(video_path)
    calib = calibrate_arena(bg_p95, m_occ, width, height, fps, n_frames)
    save_calib_overlay(bg_p95, calib, cal_png)

    if calibrate_only:
        return stem

    p1: Optional[Pass1Data] = None
    if from_csv and csv_path.is_file():
        df = pd.read_csv(csv_path)
    else:
        p1 = pass1_extract(video_path, bg_p95, calib)
        mx, my, mnx, mny, mhdg, mspd, mvis = solve_mouse_trajectory_and_heading(p1, calib)
        cx, cy, cspd, cstate = solve_cricket_trajectory(p1, calib, mx, my, mnx, mny, mspd)
        df = compute_pairwise_and_dataframe(calib.fps, mx, my, mnx, mny, mspd, mhdg, mvis, cx, cy, cspd, cstate)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"[CSV] Wrote {len(df)} rows -> {csv_path}")

    run_audit(df, calib)
    save_spotcheck_grid(video_path, spot_png, calib, df)
    save_trace_qc(trace_png, stem, calib, df)

    if not no_video:
        render_verification_video(video_path, mp4_path, calib, df)

    if inspect_stages is not None:
        export_stage_bundle(
            video_path=video_path,
            c_base=c_base,
            mp4_path=mp4_path,
            csv_path=csv_path,
            calib=calib,
            bg_p95=bg_p95,
            df=df,
            cal_png=cal_png,
            spot_png=spot_png,
            trace_png=trace_png,
            p1=p1,
            inspect_spec=inspect_stages,
        )

    return stem


# =============================================================================
# Step 6: CLI & Lazy-Import Tkinter GUI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distortion-corrected automated mouse-cricket predation tracker."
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


class PredationTrackerGUI:
    """Tkinter/ttk GUI for selecting predation videos, configuring options, and running tracking."""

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
        self.status_var = tk.StringVar(value="Ready — select predation video(s) or a folder.")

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

        in_frame = ttk.LabelFrame(main_frame, text="Input Predation Videos", padding=8)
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

        self._lockable_widgets.extend([
            out_entry, btn_out_browse, btn_out_reset,
            cache_entry, btn_cache_browse, btn_cache_reset,
            chk_render, chk_skip, chk_cal, chk_from_csv, workers_spin,
        ])

        run_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        run_frame.grid(row=2, column=0, sticky="nsew")
        run_frame.columnconfigure(0, weight=1)
        run_frame.rowconfigure(2, weight=1)

        ctrl_bar = ttk.Frame(run_frame)
        ctrl_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.btn_run = ttk.Button(ctrl_bar, text="Run Predation Tracking", command=self.start_run)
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
            title="Select Predation Video(s)",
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
    """Launch the interactive Tkinter GUI for predation tracking."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("Mouse-Cricket Predation Tracker")
    root.geometry("780x650")
    root.minsize(640, 520)

    app = PredationTrackerGUI(root, initial_args=initial_args)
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
