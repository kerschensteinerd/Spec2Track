"""Standalone local CPU tracker for the Pole Descent Visual Cliff Task (PDCT).

Auto-calibrates camera intrinsics, radial distortion, 3D pose, cone rim, pole axis,
and which quadrant holds the shallow platform directly from each video's static
checkerboard geometry (no hardcoded pixel coordinates, no LLM/API calls at runtime).

Physical arena defaults (converted exactly from inches to cm, 1 in = 2.54 cm):
- Outer platform box: 32 x 32 in = 81.28 x 81.28 cm, origin (0, 0, 0) at lower-left
  corner of the glass surface (+X right, +Y up, +Z up along the pole).
- Pole + cone top height above surface: 18 1/8 in = 46.0375 cm.
- Pole length above cone: 15 1/4 in = 38.735 cm (cone height: 2 7/8 in = 7.3025 cm).
- Deep quadrants depth below surface: 10 1/2 in = 26.67 cm (Z_deep = -26.67 cm).

Usage:
  python track_pole_descent.py                          # opens GUI video selector
  python track_pole_descent.py --gui                    # explicitly opens GUI
  python track_pole_descent.py path/to/video.mp4
  python track_pole_descent.py path/to/folder --workers 2 --skip-existing

Outputs (beside each input video, or inside --output-dir):
  - <stem>_tracked.csv            Per-frame 3D position (x_cm, y_cm, z_cm), angle to shallow, state
  - <stem>_tracked.mp4            Side-by-side raw video + distortion-corrected schematic & HUD
  - _tracking_cache/
      <stem>_cal_overlay.png      Auto-calibrated checkerboard corners, cone, pole & arena box overlay
      <stem>_spotcheck.png        4x4 dual-panel visual audit grid (states, transitions, jumps)
      <stem>_trace_qc.png         Full-session depth, angular trajectory & Boone et al. descent plot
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

# Exact physical geometry converted from inches to cm
INCH_TO_CM = 2.54
ARENA_SIZE_CM = 32.0 * INCH_TO_CM           # 81.28 cm (32 x 32 in)
ARENA_HALF_CM = 0.5 * ARENA_SIZE_CM         # 40.64 cm (pole axis at center)
Z_POLE_TOP_CM = 18.125 * INCH_TO_CM         # 46.0375 cm (18 1/8 in)
POLE_LEN_CM = 15.25 * INCH_TO_CM            # 38.7350 cm (15 1/4 in)
Z_CONE_TOP_CM = Z_POLE_TOP_CM - POLE_LEN_CM # 7.3025 cm (2 7/8 in)
Z_DEEP_CM = -10.5 * INCH_TO_CM              # -26.6700 cm (10 1/2 in below surface)
CHECKER_SQ_CM = 1.0 * INCH_TO_CM            # 2.5400 cm (1 in checkerboard squares)
Z_SHALLOW_INIT_CM = -2.54                   # ~1 in shallow recessed surface

# Mouse centroid manifold radii & vertical offsets (cm)
R_POLE_EFF_CM = 2.0                         # 0.5 cm pole radius + ~1.5 cm body centroid offset
BODY_Z_SURFACE_CM = 1.5                     # Mouse centroid height above glass surface
TOP_K = 5                                   # Top candidates kept per frame in Stage 1

QUADRANT_NAMES = ("NE", "NW", "SW", "SE")
QUADRANT_CENTERS_DEG = {
    "NE": 45.0,
    "NW": 135.0,
    "SW": -135.0,
    "SE": -45.0,
}

# Reusable morphological kernels
K_3 = np.ones((3, 3), dtype=np.uint8)
K_5 = np.ones((5, 5), dtype=np.uint8)
K_7_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K_9 = np.ones((9, 9), dtype=np.uint8)
K_11_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
K_15_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


@dataclass
class CalibrationData:
    """Auto-calibrated 3D camera, scene geometry, shallow quadrant, and tracking masks."""

    width: int
    height: int
    fps: float
    n_frames: int
    active_box: Tuple[int, int, int, int]  # (ax0, ax1, ay0, ay1)
    K: np.ndarray                          # (3, 3) float64
    dist: np.ndarray                       # (5,) float64 [k1, k2, 0, 0, 0]
    rvec: np.ndarray                       # (3,) float64
    tvec: np.ndarray                       # (3,) float64
    R: np.ndarray                          # (3, 3) float64
    cam_pos: np.ndarray                    # (3,) float64 in arena world cm
    z_shallow_cm: float
    r_cone_bot_cm: float
    r_cone_exit_cm: float
    cone_px: Tuple[float, float, float]    # (cx, cy, r_px)
    pole_line_uv: Tuple[float, float, float, float]  # (x0, y0, ux, uy) pointing upward
    pole_top_px: Tuple[float, float]
    shallow_quadrant: str
    cb_rmse_px: float
    n_cb_corners: int
    quad_lattices: Dict[str, Tuple[np.ndarray, np.ndarray]]  # qname -> (ij, uv)
    glare_mask: np.ndarray                 # uint8 (H, W)
    valid_surface_mask: np.ndarray         # bool (H, W)
    pole_corridor_mask: np.ndarray         # bool (H, W)
    valid_track_mask: np.ndarray           # bool (H, W)
    pole_samples_uv: np.ndarray            # (M, 2) float64 along pole Z=[Z_CONE_TOP..Z_POLE_TOP]
    pole_samples_z: np.ndarray             # (M,) float64


@dataclass
class FrameCandidates:
    """Per-frame extracted foreground mouse candidates and experimenter intrusion metadata."""

    n_frames: int
    cand_u: np.ndarray          # (N, TOP_K) float64
    cand_v: np.ndarray          # (N, TOP_K) float64
    cand_area: np.ndarray       # (N, TOP_K) float64
    cand_seed: np.ndarray       # (N, TOP_K) float64
    cand_in_glare: np.ndarray   # (N, TOP_K) bool
    cand_pole_dist: np.ndarray  # (N, TOP_K) float64
    cand_near_arm: np.ndarray   # (N, TOP_K) bool
    cand_near_blue: np.ndarray  # (N, TOP_K) bool
    cand_pole_dark: np.ndarray  # (N, TOP_K) float64 in [0, 1]
    cand_count: np.ndarray      # (N,) int32
    blue_in_arena: np.ndarray   # (N,) int32
    arm_in_arena: np.ndarray    # (N,) int32


# =============================================================================
# File Discovery & Utility Helpers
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


def wrap_deg_pm180(angle_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in degrees into (-180, 180]."""
    res = (np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0
    if np.ndim(res) == 0:
        val = float(res)
        return 180.0 if val <= -180.0 else val
    res[res <= -180.0] = 180.0
    return res


def depth_to_bgr(z_cm: float) -> Tuple[int, int, int]:
    """Map depth z_cm in [0, Z_POLE_TOP_CM] to a crisp BGR color (green->amber->cyan->magenta)."""
    z = float(np.clip(z_cm, 0.0, Z_POLE_TOP_CM))
    if z <= 0.25:
        # On surface: crisp bright emerald green
        return (80, 235, 60)
    if z <= Z_CONE_TOP_CM:
        # On cone (0 .. 7.30 cm): yellow-green -> warm amber/orange
        t = z / max(Z_CONE_TOP_CM, 1e-6)
        b = int(round(40 * (1.0 - t)))
        g = int(round(235 - 75 * t))
        r = int(round(120 + 135 * t))
        return (b, g, r)
    # On pole (7.30 .. 46.04 cm): orange-red -> bright cyan -> magenta at top
    t = (z - Z_CONE_TOP_CM) / max(Z_POLE_TOP_CM - Z_CONE_TOP_CM, 1e-6)
    if t < 0.5:
        u = t * 2.0
        b = int(round(30 + 225 * u))
        g = int(round(145 + 95 * u))
        r = int(round(255 * (1.0 - 0.75 * u)))
        return (b, g, r)
    u = (t - 0.5) * 2.0
    b = 255
    g = int(round(240 * (1.0 - 0.75 * u)))
    r = int(round(65 + 190 * u))
    return (b, g, r)


# =============================================================================
# Step 1: Background Extraction, Active Bounds & Glare Mask
# =============================================================================

def extract_clean_background(
    video_path: Path, n_frames: int
) -> Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]:
    """Extract quiet static background frame, active non-black bounds, and glare mask."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    n_sample = min(120, max(10, n_frames))
    sample_idxs = np.unique(np.linspace(0, max(0, n_frames - 1), n_sample, dtype=int))
    sampled: List[np.ndarray] = []
    for fi in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok and fr is not None:
            sampled.append(fr)
    cap.release()

    if len(sampled) < 5:
        raise RuntimeError(f"Too few readable frames ({len(sampled)}) in {video_path}")

    stack = np.stack(sampled, axis=0)
    med0 = np.median(stack, axis=0).astype(np.float32)
    diffs = np.mean(np.abs(stack.astype(np.float32) - med0[None, ...]), axis=(1, 2, 3))
    n_keep = min(len(sampled), max(8, len(sampled) // 4))
    quiet_idx = np.argsort(diffs)[:n_keep]
    bg = np.median(stack[quiet_idx], axis=0).astype(np.uint8)

    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    col_m = gray.mean(axis=0)
    row_m = gray.mean(axis=1)
    nz_x = np.where(col_m > 2.0)[0]
    nz_y = np.where(row_m > 2.0)[0]
    ax0 = int(nz_x[0]) if nz_x.size > 0 else 0
    ax1 = int(nz_x[-1]) + 1 if nz_x.size > 0 else w
    ay0 = int(nz_y[0]) if nz_y.size > 0 else 0
    ay1 = int(nz_y[-1]) + 1 if nz_y.size > 0 else h

    # Static overhead light reflection mask: large bright patches (ignores individual white squares)
    bright = (gray > 238).astype(np.uint8)
    glare_opened = cv2.morphologyEx(bright, cv2.MORPH_OPEN, K_7_ELL)
    glare_core = np.zeros_like(glare_opened)
    nl_g, labs_g, stats_g, _ = cv2.connectedComponentsWithStats(glare_opened, connectivity=8)
    for gi in range(1, nl_g):
        if int(stats_g[gi, cv2.CC_STAT_AREA]) >= 220:
            glare_core[labs_g == gi] = 1
    glare_mask = cv2.dilate(glare_core, K_9)
    return bg, (ax0, ax1, ay0, ay1), glare_mask


# =============================================================================
# Step 2: Auto-Calibration (Cone, Pole, 4-Quadrant Lattice, 3D Pinhole Fit)
# =============================================================================

def detect_cone(
    bg: np.ndarray, active_box: Tuple[int, int, int, int]
) -> Tuple[float, float, float]:
    """Automatically localize the conical funnel at the bottom of the pole."""
    ax0, ax1, ay0, ay1 = active_box
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    gf = gray.astype(np.float32)
    h, w = gray.shape

    lm = cv2.boxFilter(gf, -1, (9, 9))
    lsq = cv2.boxFilter(gf * gf, -1, (9, 9))
    lstd = np.sqrt(np.maximum(lsq - lm * lm, 0.0))

    lm15 = cv2.boxFilter(gf, -1, (15, 15))
    lsq15 = cv2.boxFilter(gf * gf, -1, (15, 15))
    lstd15 = np.sqrt(np.maximum(lsq15 - lm15 * lm15, 0.0))

    lm5 = cv2.boxFilter(gf, -1, (5, 5))
    lsq5 = cv2.boxFilter(gf * gf, -1, (5, 5))
    lstd5 = np.sqrt(np.maximum(lsq5 - lm5 * lm5, 0.0))

    sat = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)[:, :, 1]
    cand = ((lstd < 26.0) & (lm > 105.0) & (lm < 232.0) & (sat < 48)).astype(np.uint8)
    marg_y = max(25, int(round(0.10 * (ay1 - ay0))))
    marg_x = max(35, int(round(0.10 * (ax1 - ax0))))
    cand[: ay0 + marg_y, :] = 0
    cand[max(0, ay1 - marg_y) :, :] = 0
    cand[:, : ax0 + marg_x] = 0
    cand[:, max(0, ax1 - marg_x) :] = 0
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, K_7_ELL)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, K_7_ELL)

    nl, labs, stats, cents = cv2.connectedComponentsWithStats(cand)
    best: Optional[Tuple[float, float, float, float]] = None
    yy, xx = np.ogrid[:h, :w]
    for i in range(1, nl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (220 <= area <= 4500):
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        ar = min(bw, bh) / max(bw, bh, 1)
        if ar < 0.62:
            continue
        cx_i, cy_i = float(cents[i, 0]), float(cents[i, 1])
        r_est = math.sqrt(area / math.pi)
        dist = np.hypot(xx - cx_i, yy - cy_i)
        ring = (dist >= 1.35 * r_est) & (dist <= 2.6 * r_est)
        if ring.sum() < 50:
            continue
        ring_std = float(np.median(lstd15[ring]))
        cnts, _ = cv2.findContours((labs == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        perim = cv2.arcLength(cnts[0], True)
        circ = 4.0 * math.pi * area / max(perim * perim, 1.0)
        # Mild center preference among checkerboard regions
        d_center = math.hypot(cx_i - 0.5 * (ax0 + ax1), cy_i - 0.5 * (ay0 + ay1))
        center_wt = 1.0 / (1.0 + 0.002 * d_center)
        score = ring_std * circ * ar * center_wt
        if best is None or score > best[0]:
            best = (score, cx_i, cy_i, r_est)

    if best is None:
        raise RuntimeError("Failed to auto-detect cone in background frame.")

    _, ccx, ccy, r_init = best

    # Refine true outer rim radius using 36 radial scans of 5x5 local std crossing 28
    thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    r_vals = np.linspace(max(4.0, 0.65 * r_init), 1.65 * r_init, 30)
    rim_pts: List[Tuple[float, float]] = []
    for th in thetas:
        ux, uy = math.cos(th), math.sin(th)
        xs = np.clip(np.round(ccx + r_vals * ux).astype(int), 0, w - 1)
        ys = np.clip(np.round(ccy + r_vals * uy).astype(int), 0, h - 1)
        vals = lstd5[ys, xs]
        hit = np.where(vals >= 28.0)[0]
        if hit.size > 0:
            r_hit = float(r_vals[int(hit[0])])
            rim_pts.append((ccx + r_hit * ux, ccy + r_hit * uy))

    if len(rim_pts) >= 18:
        pts_arr = np.array(rim_pts, dtype=np.float64)
        # Fit robust circle [cx, cy, r]
        def _circ_res(c: np.ndarray) -> np.ndarray:
            return np.hypot(pts_arr[:, 0] - c[0], pts_arr[:, 1] - c[1]) - c[2]

        c_res = least_squares(
            _circ_res,
            np.array([ccx, ccy, r_init * 1.18]),
            loss="soft_l1",
            f_scale=1.5,
        )
        ccx, ccy, r_rim = float(c_res.x[0]), float(c_res.x[1]), float(c_res.x[2])
    else:
        r_rim = float(r_init * 1.18)

    return ccx, ccy, r_rim


def detect_pole_axis(
    bg: np.ndarray,
    cone_cx: float,
    cone_cy: float,
    cone_r: float,
    active_box: Tuple[int, int, int, int],
) -> Tuple[Tuple[float, float, float, float], Tuple[float, float]]:
    """Detect the translucent pole extending from the cone across 360 degrees."""
    ax0, ax1, ay0, ay1 = active_box
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    gf = gray.astype(np.float32)
    h, w = gray.shape

    lm15 = cv2.boxFilter(gf, -1, (15, 15))
    lsq15 = cv2.boxFilter(gf * gf, -1, (15, 15))
    lstd15 = np.sqrt(np.maximum(lsq15 - lm15 * lm15, 0.0))

    best_ray: Optional[Tuple[float, float, int]] = None
    max_s = 0.55 * max(ax1 - ax0, ay1 - ay0)
    s_grid = np.arange(max(8.0, cone_r * 0.9), max_s, 1.0)

    for deg in np.linspace(-180.0, 180.0, 721):
        th = math.radians(float(deg))
        dx, dy = math.sin(th), -math.cos(th)
        px_n, py_n = -dy, dx
        xs = cone_cx + dx * s_grid
        ys = cone_cy + dy * s_grid
        ok = (xs >= ax0 + 6) & (xs < ax1 - 6) & (ys >= ay0 + 6) & (ys < ay1 - 6)
        if ok.sum() < 25:
            continue
        xs, ys = xs[ok], ys[ok]

        c0 = gf[np.round(ys).astype(int), np.round(xs).astype(int)]
        cm = gf[
            np.clip(np.round(ys - py_n).astype(int), 0, h - 1),
            np.clip(np.round(xs - px_n).astype(int), 0, w - 1),
        ]
        cp = gf[
            np.clip(np.round(ys + py_n).astype(int), 0, h - 1),
            np.clip(np.round(xs + px_n).astype(int), 0, w - 1),
        ]
        is_rod = (c0 > 115.0) & (np.minimum(cm, cp) > 88.0) & (np.maximum(c0, np.maximum(cm, cp)) < 236.0)
        fl = 0.5 * (
            lstd15[
                np.clip(np.round(ys - 6.0 * py_n).astype(int), 0, h - 1),
                np.clip(np.round(xs - 6.0 * px_n).astype(int), 0, w - 1),
            ]
            + lstd15[
                np.clip(np.round(ys + 6.0 * py_n).astype(int), 0, h - 1),
                np.clip(np.round(xs + 6.0 * px_n).astype(int), 0, w - 1),
            ]
        )

        run_len = 0
        gap = 0
        cb_sum = 0.0
        for k in range(len(is_rod)):
            if is_rod[k]:
                run_len = k + 1
                gap = 0
                cb_sum += float(fl[k])
            else:
                gap += 1
                if gap > 5:
                    break
        if run_len >= 30:
            avg_cb = cb_sum / float(run_len)
            score = float(run_len) * min(avg_cb, 70.0)
            if best_ray is None or score > best_ray[0]:
                best_ray = (score, float(deg), run_len)

    if best_ray is None:
        raise RuntimeError("Failed to auto-detect pole axis from cone.")

    _, best_deg, run_len = best_ray
    th = math.radians(best_deg)
    dx, dy = math.sin(th), -math.cos(th)
    px_n, py_n = -dy, dx

    # Refine line direction using transverse ridge points backed by checkerboard flanks
    ridge_pts: List[Tuple[float, float]] = []
    offs = np.linspace(-4.0, 4.0, 17)
    for s in np.arange(max(10.0, cone_r * 1.05), max(15.0, cone_r + run_len), 2.0):
        cx0 = cone_cx + dx * s
        cy0 = cone_cy + dy * s
        if not (ax0 + 8 <= cx0 < ax1 - 8 and ay0 + 8 <= cy0 < ay1 - 8):
            break
        cb_fl = 0.5 * (
            lstd15[
                np.clip(int(round(cy0 - 6.0 * py_n)), 0, h - 1),
                np.clip(int(round(cx0 - 6.0 * px_n)), 0, w - 1),
            ]
            + lstd15[
                np.clip(int(round(cy0 + 6.0 * py_n)), 0, h - 1),
                np.clip(int(round(cx0 + 6.0 * px_n)), 0, w - 1),
            ]
        )
        if cb_fl < 25.0:
            continue
        xs = np.clip(np.round(cx0 + offs * px_n).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy0 + offs * py_n).astype(int), 0, h - 1)
        prof = gf[ys, xs]
        valid_prof = np.where((prof > 115.0) & (prof < 232.0), prof, -1.0)
        k = int(np.argmax(valid_prof))
        if valid_prof[k] > 0.0:
            ridge_pts.append((cx0 + float(offs[k]) * px_n, cy0 + float(offs[k]) * py_n))

    if len(ridge_pts) >= 12:
        pts_arr = np.array(ridge_pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        vx, vy, x0, y0 = float(vx), float(vy), float(x0), float(y0)
        if vx * dx + vy * dy < 0.0:
            vx, vy = -vx, -vy
    else:
        vx, vy, x0, y0 = dx, dy, cone_cx, cone_cy

    # Project cone_cx, cone_cy onto the fitted line as clean anchor
    proj_s = (cone_cx - x0) * vx + (cone_cy - y0) * vy
    ax_x0 = x0 + proj_s * vx
    ax_y0 = y0 + proj_s * vy
    end_s = min(max_s, cone_r + float(run_len))
    pole_top_est = (ax_x0 + end_s * vx, ax_y0 + end_s * vy)
    return (ax_x0, ax_y0, vx, vy), pole_top_est


def _grow_quadrant_lattice(
    qpts: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, float, float]]:
    """Grow a planar integer checkerboard lattice (i, j) -> (u, v) via BFS + RANSAC homography."""
    if len(qpts) < 20:
        return None
    med = np.median(qpts, axis=0)
    seeds = np.argsort(np.hypot(qpts[:, 0] - med[0], qpts[:, 1] - med[1]))[:12]
    tol = 0.30 * 0.5 * (float(np.linalg.norm(ex)) + float(np.linalg.norm(ey)))

    best_vis: Optional[Dict[int, Tuple[int, int]]] = None
    for s in seeds[:8]:
        s_idx = int(s)
        vis: Dict[int, Tuple[int, int]] = {s_idx: (0, 0)}
        rev: Dict[Tuple[int, int], int] = {(0, 0): s_idx}
        bfs: List[int] = [s_idx]
        while bfs:
            c = bfs.pop(0)
            ci, cj = vis[c]
            if (ci - 1, cj) in rev:
                lex = qpts[c] - qpts[rev[(ci - 1, cj)]]
            elif (ci + 1, cj) in rev:
                lex = qpts[rev[(ci + 1, cj)]] - qpts[c]
            else:
                lex = ex
            if (ci, cj - 1) in rev:
                ley = qpts[c] - qpts[rev[(ci, cj - 1)]]
            elif (ci, cj + 1) in rev:
                ley = qpts[rev[(ci, cj + 1)]] - qpts[c]
            else:
                ley = ey

            for di, dj, step in ((1, 0, lex), (-1, 0, -lex), (0, 1, ley), (0, -1, -ley)):
                ni, nj = ci + di, cj + dj
                if (ni, nj) in rev:
                    continue
                pred_u = qpts[c, 0] + step[0]
                pred_v = qpts[c, 1] + step[1]
                ds = np.hypot(qpts[:, 0] - pred_u, qpts[:, 1] - pred_v)
                k = int(np.argmin(ds))
                if ds[k] < tol and k not in vis:
                    vis[k] = (ni, nj)
                    rev[(ni, nj)] = k
                    bfs.append(k)
        if best_vis is None or len(vis) > len(best_vis):
            best_vis = vis

    if best_vis is None or len(best_vis) < 20:
        return None

    idxs = list(best_vis.keys())
    ij = np.array([best_vis[k] for k in idxs], dtype=np.float64)
    uv = qpts[idxs].astype(np.float64)
    Hm, inl = cv2.findHomography(ij, uv, cv2.RANSAC, 1.2)
    if Hm is None or inl is None or int(inl.sum()) < 20:
        return None
    inl_m = inl.ravel().astype(bool)
    ij, uv = ij[inl_m], uv[inl_m]

    Hm, _ = cv2.findHomography(ij, uv, 0)
    if Hm is None:
        return None
    proj = cv2.perspectiveTransform(ij.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    d = np.linalg.norm(proj - uv, axis=1)
    keep = d < 1.2
    if int(keep.sum()) < 20:
        return None
    ij, uv = ij[keep], uv[keep]
    ij[:, 0] -= ij[:, 0].min()
    ij[:, 1] -= ij[:, 1].min()

    Hm, _ = cv2.findHomography(ij, uv, 0)
    if Hm is None:
        return None
    proj = cv2.perspectiveTransform(ij.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    d = np.linalg.norm(proj - uv, axis=1)
    rmse = float(np.sqrt(np.mean(d * d)))

    # Local Jacobian square spacing at lattice centroid
    ic, jc = float(ij[:, 0].mean()), float(ij[:, 1].mean())
    pts_j = np.array([[ic, jc], [ic + 1.0, jc], [ic, jc + 1.0]], dtype=np.float64).reshape(-1, 1, 2)
    uv_j = cv2.perspectiveTransform(pts_j, Hm).reshape(-1, 2)
    sq_x = float(np.linalg.norm(uv_j[1] - uv_j[0]))
    sq_y = float(np.linalg.norm(uv_j[2] - uv_j[0]))
    sq_px = 0.5 * (sq_x + sq_y)
    return ij, uv, rmse, sq_px, float(uv[:, 0].mean()), float(uv[:, 1].mean())


def extract_quadrant_lattices(
    gray: np.ndarray,
    cone_cx: float,
    cone_cy: float,
    cone_r: float,
    active_box: Tuple[int, int, int, int],
    glare_mask: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float, float]]:
    """Extract sub-pixel planar checkerboard corner lattices for each of the 4 quadrants."""
    ax0, ax1, ay0, ay1 = active_box
    h, w = gray.shape
    gf = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.4)
    ix = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    ixx = cv2.Sobel(ix, cv2.CV_32F, 1, 0, ksize=3)
    iyy = cv2.Sobel(iy, cv2.CV_32F, 0, 1, ksize=3)
    ixy = cv2.Sobel(ix, cv2.CV_32F, 0, 1, ksize=3)
    saddle = ixy * ixy - ixx * iyy

    dil = cv2.dilate(saddle, K_5)
    inner_saddle = saddle[
        ay0 + 25 : max(ay0 + 30, ay1 - 25),
        ax0 + 35 : max(ax0 + 40, ax1 - 35),
    ]
    thr = max(8e3, float(np.percentile(inner_saddle, 96.5)))
    peaks = (saddle == dil) & (saddle > thr) & (glare_mask == 0)
    peaks[: ay0 + 12, :] = False
    peaks[max(0, ay1 - 12) :, :] = False
    peaks[:, : ax0 + 18] = False
    peaks[:, max(0, ax1 - 18) :] = False

    ys, xs = np.where(peaks)
    if len(xs) < 80:
        raise RuntimeError(f"Too few checkerboard saddle corners detected ({len(xs)})")

    pts_init = np.column_stack([xs, ys]).astype(np.float32).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    pts_sub = cv2.cornerSubPix(gray, pts_init, (3, 3), (-1, -1), crit).reshape(-1, 2)

    R = max(12.0, cone_r)
    dist_c = np.hypot(pts_sub[:, 0] - cone_cx, pts_sub[:, 1] - cone_cy)
    span_x = 0.45 * float(ax1 - ax0)
    span_y = 0.45 * float(ay1 - ay0)

    quad_windows = {
        "NE": [
            (pts_sub[:, 0] > cone_cx + 0.35 * R)
            & (pts_sub[:, 0] < cone_cx + span_x)
            & (pts_sub[:, 1] < cone_cy - 0.05 * R)
            & (pts_sub[:, 1] > cone_cy - span_y),
            (pts_sub[:, 0] > cone_cx + 0.35 * R)
            & (pts_sub[:, 0] < cone_cx + span_x)
            & (pts_sub[:, 1] < cone_cy + 0.35 * R)
            & (pts_sub[:, 1] > cone_cy - 4.8 * R),
        ],
        "NW": [
            (pts_sub[:, 0] < cone_cx - 0.45 * R)
            & (pts_sub[:, 0] > cone_cx - span_x)
            & (pts_sub[:, 1] < cone_cy + 0.45 * R)
            & (pts_sub[:, 1] > cone_cy - span_y),
            (pts_sub[:, 0] < cone_cx - 0.45 * R)
            & (pts_sub[:, 0] > cone_cx - span_x)
            & (pts_sub[:, 1] < cone_cy + 0.45 * R)
            & (pts_sub[:, 1] > cone_cy - 4.6 * R),
        ],
        "SW": [
            (pts_sub[:, 0] < cone_cx - 0.45 * R)
            & (pts_sub[:, 0] > cone_cx - span_x)
            & (pts_sub[:, 1] > cone_cy + 1.3 * R)
            & (pts_sub[:, 1] < cone_cy + span_y),
            (pts_sub[:, 0] < cone_cx - 0.45 * R)
            & (pts_sub[:, 0] > cone_cx - span_x)
            & (pts_sub[:, 1] > cone_cy + 0.5 * R)
            & (pts_sub[:, 1] < cone_cy + span_y),
        ],
        "SE": [
            (pts_sub[:, 0] > cone_cx + 0.25 * R)
            & (pts_sub[:, 0] < cone_cx + span_x)
            & (pts_sub[:, 1] > cone_cy + 1.5 * R)
            & (pts_sub[:, 1] < cone_cy + span_y),
            (pts_sub[:, 0] > cone_cx + 0.25 * R)
            & (pts_sub[:, 0] < cone_cx + span_x)
            & (pts_sub[:, 1] > cone_cy + 0.5 * R)
            & (pts_sub[:, 1] < cone_cy + span_y),
        ],
    }

    results: Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float, float]] = {}
    for qn, masks in quad_windows.items():
        best_q = None
        for qmask in masks:
            qpts = pts_sub[qmask & (dist_c > 1.20 * R)]
            if len(qpts) < 25:
                continue
            diff = qpts[:, None, :] - qpts[None, :, :]
            hx_m = (diff[:, :, 0] > 4.0) & (diff[:, :, 0] < 18.0) & (np.abs(diff[:, :, 1]) < 0.40 * diff[:, :, 0])
            hy_m = (diff[:, :, 1] < -4.0) & (diff[:, :, 1] > -18.0) & (np.abs(diff[:, :, 0]) < 0.40 * (-diff[:, :, 1]))
            if int(hx_m.sum()) < 15 or int(hy_m.sum()) < 15:
                continue
            hxs, hys = diff[hx_m], diff[hy_m]
            lx15 = float(np.percentile(np.hypot(hxs[:, 0], hxs[:, 1]), 15))
            ly15 = float(np.percentile(np.hypot(hys[:, 0], hys[:, 1]), 15))
            ex = np.median(hxs[np.hypot(hxs[:, 0], hxs[:, 1]) < lx15 * 1.35], axis=0)
            ey = np.median(hys[np.hypot(hys[:, 0], hys[:, 1]) < ly15 * 1.35], axis=0)
            grown = _grow_quadrant_lattice(qpts, ex, ey)
            if grown is None:
                continue
            if best_q is None or len(grown[0]) > len(best_q[0]):
                best_q = grown
        if best_q is None:
            raise RuntimeError(f"Failed to grow planar checkerboard lattice in quadrant {qn}")
        results[qn] = best_q

    return results


def _kabsch_2d(src_xy: np.ndarray, dst_xy: np.ndarray) -> Tuple[float, float, float]:
    """Fit 2D rigid shift + rotation: dst ≈ R(th) @ src + [tx, ty]."""
    ms = src_xy.mean(axis=0)
    md = dst_xy.mean(axis=0)
    a = src_xy - ms
    b = dst_xy - md
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    th = float(math.atan2(r[1, 0], r[0, 0]))
    shift = md - (r @ ms)
    return float(shift[0]), float(shift[1]), th


def _unproject_to_z_plane(
    pts_uv: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    R: np.ndarray,
    tvec: np.ndarray,
    z_plane: float,
) -> np.ndarray:
    """Unproject 2D pixel coordinates (N, 2) onto world plane Z = z_plane."""
    und = cv2.undistortPoints(pts_uv.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    rays = np.column_stack([und, np.ones(len(und), dtype=np.float64)])
    H_w2c = np.column_stack([R[:, 0], R[:, 1], tvec.ravel() + float(z_plane) * R[:, 2]])
    H_c2w = np.linalg.inv(H_w2c)
    w = (H_c2w @ rays.T).T
    return w[:, :2] / w[:, 2:3]


def _project_world_3d(
    pts_xyz: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> np.ndarray:
    proj, _ = cv2.projectPoints(
        pts_xyz.astype(np.float64), rvec.astype(np.float64), tvec.astype(np.float64), K, dist
    )
    return proj.reshape(-1, 2)


def _solve_2plane_camera(
    shallow_q: str,
    quads: Dict[str, Tuple[np.ndarray, np.ndarray, float, float, float, float]],
    cone_px: Tuple[float, float, float],
    pole_line_uv: Tuple[float, float, float, float],
    active_box: Tuple[int, int, int, int],
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Fit 3D pinhole + radial distortion model for a candidate shallow quadrant."""
    ax0, ax1, ay0, ay1 = active_box
    active_w = float(ax1 - ax0)
    active_h = float(ay1 - ay0)
    ccx, ccy, _ = cone_px
    px0, py0, ux_line, uy_line = pole_line_uv
    nx_line, ny_line = -uy_line, ux_line

    sh_ij, sh_uv, _, _, _, _ = quads[shallow_q]
    deep_qs = [qn for qn in QUADRANT_NAMES if qn != shallow_q]
    deep_data = [(qn, quads[qn][0], quads[qn][1]) for qn in deep_qs]

    # View-invariant PnP initialization from the shallow quadrant
    f_init = 0.72 * active_w
    cx_init = 0.5 * float(ax0 + ax1)
    cy_init = 0.5 * float(ay0 + ay1)
    K_init = np.array([[f_init, 0.0, cx_init], [0.0, f_init, cy_init], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_init = np.array([-0.06, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    obj_sh_init = np.column_stack(
        [sh_ij[:, 0] * CHECKER_SQ_CM, sh_ij[:, 1] * CHECKER_SQ_CM, np.zeros(len(sh_ij), dtype=np.float64)]
    )
    ok_pnp, rvec_init, tvec_init = cv2.solvePnP(
        obj_sh_init, sh_uv.astype(np.float64), K_init, dist_init, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok_pnp:
        rvec_init = np.array([2.85, 0.0, 0.0], dtype=np.float64)
        tvec_init = np.array([-20.0, 15.0, 95.0], dtype=np.float64)
    rvec_init = rvec_init.ravel()
    tvec_init = tvec_init.ravel()
    R_init, _ = cv2.Rodrigues(rvec_init)

    # Ensure camera is above the Z=0 plane (+Z side): if Z_cam < 0, flip plane normal via solvePnP IPPE or negate
    cam_init = -R_init.T @ tvec_init
    if cam_init[2] < 0.0:
        # Mirror rvec/tvec onto +Z side using IPPE
        ok_ippe, rvs, tvs, _ = cv2.solvePnPGeneric(
            obj_sh_init, sh_uv.astype(np.float64), K_init, dist_init, flags=cv2.SOLVEPNP_IPPE
        )
        if ok_ippe and len(rvs) > 0:
            for rv_c, tv_c in zip(rvs, tvs):
                Rc, _ = cv2.Rodrigues(rv_c)
                if (-Rc.T @ tv_c.ravel())[2] > 0.0:
                    rvec_init = rv_c.ravel()
                    tvec_init = tv_c.ravel()
                    R_init = Rc
                    break

    # Adjust tvec_init z-origin to account for shallow plane at Z_SHALLOW_INIT_CM
    tvec_init = tvec_init - Z_SHALLOW_INIT_CM * R_init[:, 2]

    # Initialize pole base world coords on Z=0 and deep quadrant (ox, oy, th)
    p_base_init = _unproject_to_z_plane(
        np.array([[ccx, ccy]], dtype=np.float64), K_init, dist_init, R_init, tvec_init, 0.0
    )[0]
    deep_inits: List[float] = []
    for _, dij, duv in deep_data:
        w_deep = _unproject_to_z_plane(duv, K_init, dist_init, R_init, tvec_init, Z_DEEP_CM)
        ox_cm, oy_cm, th = _kabsch_2d(dij * CHECKER_SQ_CM, w_deep)
        deep_inits.extend([ox_cm / CHECKER_SQ_CM, oy_cm / CHECKER_SQ_CM, float(np.clip(th, -0.35, 0.35))])

    zs_pole = np.linspace(Z_CONE_TOP_CM, Z_POLE_TOP_CM, 5)
    n_cb = len(sh_uv) + sum(len(d[2]) for d in deep_data)

    def _resid(p: np.ndarray) -> np.ndarray:
        f, cx, cy, k1, rx, ry, rz, tx, ty, tz, z_sh, pwx, pwy = p[:13]
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rv = np.array([rx, ry, rz], dtype=np.float64)
        tv = np.array([tx, ty, tz], dtype=np.float64)

        objs = [
            np.column_stack(
                [sh_ij[:, 0] * CHECKER_SQ_CM, sh_ij[:, 1] * CHECKER_SQ_CM, np.full(len(sh_ij), z_sh)]
            )
        ]
        uvs = [sh_uv]
        for qi, (_, dij, duv) in enumerate(deep_data):
            ox, oy, th = p[13 + 3 * qi : 13 + 3 * (qi + 1)]
            ct, st = math.cos(th), math.sin(th)
            x = (dij[:, 0] * ct - dij[:, 1] * st + ox) * CHECKER_SQ_CM
            y = (dij[:, 0] * st + dij[:, 1] * ct + oy) * CHECKER_SQ_CM
            objs.append(np.column_stack([x, y, np.full(len(dij), Z_DEEP_CM)]))
            uvs.append(duv)

        obj_all = np.vstack(objs)
        uv_all = np.vstack(uvs)
        proj = _project_world_3d(obj_all, K, dist, rv, tv)
        r_cb = (proj - uv_all).ravel()

        # Pole base + pole line perpendicular distance constraint
        p_obj = np.column_stack(
            [np.full(6, pwx), np.full(6, pwy), np.concatenate([[0.0], zs_pole])]
        )
        p_proj = _project_world_3d(p_obj, K, dist, rv, tv)
        r_base = (p_proj[0] - np.array([ccx, ccy])) * 3.0
        r_perp = ((p_proj[1:, 0] - px0) * nx_line + (p_proj[1:, 1] - py0) * ny_line) * 3.0
        return np.concatenate([r_cb, r_base, r_perp])

    p0 = np.array(
        [
            f_init,
            cx_init,
            cy_init,
            -0.06,
            rvec_init[0],
            rvec_init[1],
            rvec_init[2],
            tvec_init[0],
            tvec_init[1],
            tvec_init[2],
            Z_SHALLOW_INIT_CM,
            p_base_init[0],
            p_base_init[1],
            *deep_inits,
        ],
        dtype=np.float64,
    )
    lo = np.array(
        [
            0.35 * active_w,
            ax0 + 0.20 * active_w,
            ay0 + 0.15 * active_h,
            -0.65,
            rvec_init[0] - 1.5,
            rvec_init[1] - 1.5,
            rvec_init[2] - 1.5,
            tvec_init[0] - 150.0,
            tvec_init[1] - 150.0,
            25.0,
            -3.0,
            p_base_init[0] - 25.0,
            p_base_init[1] - 25.0,
        ]
        + [
            v
            for k in range(3)
            for v in (deep_inits[3 * k] - 15.0, deep_inits[3 * k + 1] - 15.0, -0.40)
        ],
        dtype=np.float64,
    )
    hi = np.array(
        [
            2.2 * active_w,
            ax0 + 0.80 * active_w,
            ay0 + 0.85 * active_h,
            0.35,
            rvec_init[0] + 1.5,
            rvec_init[1] + 1.5,
            rvec_init[2] + 1.5,
            tvec_init[0] + 150.0,
            tvec_init[1] + 150.0,
            280.0,
            -2.0,
            p_base_init[0] + 25.0,
            p_base_init[1] + 25.0,
        ]
        + [
            v
            for k in range(3)
            for v in (deep_inits[3 * k] + 15.0, deep_inits[3 * k + 1] + 15.0, 0.40)
        ],
        dtype=np.float64,
    )

    p0 = np.clip(p0, lo + 1e-4, hi - 1e-4)
    res = least_squares(_resid, p0, bounds=(lo, hi), method="trf", loss="soft_l1", f_scale=1.0)
    p = res.x

    r_all = _resid(p)
    d_cb = np.linalg.norm(r_all[: 2 * n_cb].reshape(-1, 2), axis=1)
    cb_rmse = float(np.sqrt(np.mean(d_cb * d_cb)))

    f, cx, cy, k1, rx, ry, rz, tx, ty, tz, z_sh, pwx, pwy = p[:13]
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rvec = np.array([rx, ry, rz], dtype=np.float64)
    tvec = np.array([tx, ty, tz], dtype=np.float64)
    return cb_rmse, K, dist, rvec, tvec, float(z_sh), float(pwx), float(pwy), float(np.median(d_cb))


def calibrate_3d_scene(
    video_path: Path,
    bg: np.ndarray,
    active_box: Tuple[int, int, int, int],
    glare_mask: np.ndarray,
    width: int,
    height: int,
    fps: float,
    n_frames: int,
) -> CalibrationData:
    """Auto-calibrate 3D camera, shallow quadrant, cone rim, pole axis, and tracking masks."""
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    cone_cx, cone_cy, cone_r = detect_cone(bg, active_box)
    pole_line_uv, pole_top_est = detect_pole_axis(bg, cone_cx, cone_cy, cone_r, active_box)
    quads = extract_quadrant_lattices(gray, cone_cx, cone_cy, cone_r, active_box, glare_mask)

    # Rank candidate shallow quadrants via perspective-adjusted checkerboard scale excess
    scores: List[Tuple[float, str]] = []
    for q_sh in QUADRANT_NAMES:
        others = [q for q in QUADRANT_NAMES if q != q_sh]
        A = np.array([[quads[q][4], quads[q][5], 1.0] for q in others], dtype=np.float64)
        b = np.array([quads[q][3] for q in others], dtype=np.float64)
        coef, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        sq_pred = float(coef[0] * quads[q_sh][4] + coef[1] * quads[q_sh][5] + coef[2])
        excess = quads[q_sh][3] / max(sq_pred, 1e-6)
        scores.append((excess, q_sh))
    scores.sort(reverse=True)

    # Test top 2 shallow candidates with full 2-plane 3D fit (guarantee lowest RMSE wins)
    best_fit: Optional[Tuple[float, str, Tuple[Any, ...]]] = None
    for excess, q_cand in scores[:2]:
        fit = _solve_2plane_camera(q_cand, quads, (cone_cx, cone_cy, cone_r), pole_line_uv, active_box)
        cb_rmse = fit[0]
        if best_fit is None or cb_rmse < best_fit[0]:
            best_fit = (cb_rmse, q_cand, fit)

    assert best_fit is not None
    cb_rmse, shallow_q, fit = best_fit
    _, K, dist, rvec, tvec, z_sh_cm, pwx, pwy, cb_med = fit
    if cb_rmse >= 1.2:
        raise RuntimeError(f"Calibration checkerboard RMSE too high: {cb_rmse:.3f} px >= 1.2 px")

    # Shift world XY origin so pole base (pwx, pwy) sits at exact center (40.64, 40.64) cm,
    # putting the lower-left corner of the 32 x 32 in (81.28 x 81.28 cm) surface at (0, 0) cm.
    R, _ = cv2.Rodrigues(rvec)
    shift_xy = np.array([ARENA_HALF_CM - pwx, ARENA_HALF_CM - pwy, 0.0], dtype=np.float64)
    tvec = tvec - R @ shift_xy
    cam_pos = -R.T @ tvec

    # Measure physical cone rim radius on Z=0
    ths = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    rim_uv = np.column_stack([cone_cx + cone_r * np.cos(ths), cone_cy + cone_r * np.sin(ths)])
    rim_w = _unproject_to_z_plane(rim_uv, K, dist, R, tvec, 0.0)
    r_cone_raw = float(np.median(np.hypot(rim_w[:, 0] - ARENA_HALF_CM, rim_w[:, 1] - ARENA_HALF_CM)))
    r_cone_bot_cm = float(np.clip(r_cone_raw, 4.0, 6.2))
    r_cone_exit_cm = r_cone_bot_cm + BODY_Z_SURFACE_CM

    # Project 3D pole top & sample points along pole axis
    zs_dense = np.linspace(Z_CONE_TOP_CM, Z_POLE_TOP_CM, 80)
    pole_3d = np.column_stack(
        [np.full(len(zs_dense), ARENA_HALF_CM), np.full(len(zs_dense), ARENA_HALF_CM), zs_dense]
    )
    pole_samples_uv = _project_world_3d(pole_3d, K, dist, rvec, tvec)
    pole_top_px = (float(pole_samples_uv[-1, 0]), float(pole_samples_uv[-1, 1]))

    # Build valid Z=0 arena surface polygon mask [1.5 .. 79.78] cm + pole corridor mask
    m_cm = 1.5
    edge_pts = 20
    s_edge = np.linspace(m_cm, ARENA_SIZE_CM - m_cm, edge_pts)
    poly_w = np.vstack(
        [
            np.column_stack([s_edge, np.full(edge_pts, m_cm)]),
            np.column_stack([np.full(edge_pts, ARENA_SIZE_CM - m_cm), s_edge]),
            np.column_stack([s_edge[::-1], np.full(edge_pts, ARENA_SIZE_CM - m_cm)]),
            np.column_stack([np.full(edge_pts, m_cm), s_edge[::-1]]),
        ]
    )
    poly_3d = np.column_stack([poly_w, np.zeros(len(poly_w), dtype=np.float64)])
    poly_uv = _project_world_3d(poly_3d, K, dist, rvec, tvec)
    valid_surface_u8 = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(valid_surface_u8, [np.round(poly_uv).astype(np.int32)], 1)
    valid_surface_mask = valid_surface_u8 > 0

    # Pole corridor mask: within 19 px of projected pole axis from Z=0 to Z_POLE_TOP_CM + 2.0 cm,
    # clipped cleanly above pole_top_px so overhead sleeves above the pole tip are excluded.
    pole_top_ext = _project_world_3d(
        np.array([[ARENA_HALF_CM, ARENA_HALF_CM, 0.0], [ARENA_HALF_CM, ARENA_HALF_CM, Z_POLE_TOP_CM + 2.0]]),
        K,
        dist,
        rvec,
        tvec,
    )
    pole_corridor_u8 = np.zeros((height, width), dtype=np.uint8)
    cv2.line(
        pole_corridor_u8,
        tuple(np.round(pole_top_ext[0]).astype(int)),
        tuple(np.round(pole_top_ext[1]).astype(int)),
        1,
        thickness=38,
    )
    v_top_clip = max(0, int(round(pole_top_px[1] - 8.0)))
    pole_corridor_u8[:v_top_clip, :] = 0
    pole_corridor_mask = pole_corridor_u8 > 0
    valid_track_mask = valid_surface_mask | pole_corridor_mask

    n_cb = sum(len(quads[q][0]) for q in QUADRANT_NAMES)
    quad_lattices = {q: (quads[q][0], quads[q][1]) for q in QUADRANT_NAMES}

    print(
        f"[Calib] {video_path.name}: shallow={shallow_q} (excess={scores[0][0]:.3f}) | "
        f"CB_RMSE={cb_rmse:.3f} px (med={cb_med:.3f} px, N={n_cb}) | "
        f"f={K[0,0]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f} k1={dist[0]:+.4f} | "
        f"z_sh={z_sh_cm:.2f} cm | cone_D={2*r_cone_bot_cm:.2f} cm | "
        f"cam=({cam_pos[0]:.1f}, {cam_pos[1]:.1f}, {cam_pos[2]:.1f}) cm"
    )

    return CalibrationData(
        width=width,
        height=height,
        fps=fps,
        n_frames=n_frames,
        active_box=active_box,
        K=K,
        dist=dist,
        rvec=rvec,
        tvec=tvec,
        R=R,
        cam_pos=cam_pos,
        z_shallow_cm=z_sh_cm,
        r_cone_bot_cm=r_cone_bot_cm,
        r_cone_exit_cm=r_cone_exit_cm,
        cone_px=(cone_cx, cone_cy, cone_r),
        pole_line_uv=pole_line_uv,
        pole_top_px=pole_top_px,
        shallow_quadrant=shallow_q,
        cb_rmse_px=cb_rmse,
        n_cb_corners=n_cb,
        quad_lattices=quad_lattices,
        glare_mask=glare_mask,
        valid_surface_mask=valid_surface_mask,
        pole_corridor_mask=pole_corridor_mask,
        valid_track_mask=valid_track_mask,
        pole_samples_uv=pole_samples_uv,
        pole_samples_z=zs_dense,
    )


# =============================================================================
# Step 3: Per-Frame Detection (Checkerboard-Bridging + Glove/Arm Exclusion)
# =============================================================================

def _dist_to_segment(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy
    if l2 < 1e-6:
        return math.hypot(px - x0, py - y0)
    t = float(np.clip(((px - x0) * vx + (py - y0) * vy) / l2, 0.0, 1.0))
    return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))


def extract_frame_candidates(
    video_path: Path, bg: np.ndarray, cal: CalibrationData
) -> FrameCandidates:
    """Single-pass extraction of mouse candidates and experimenter hand/arm masks."""
    n = cal.n_frames
    h, w = cal.height, cal.width
    bg_g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)

    cand_u = np.full((n, TOP_K), np.nan, dtype=np.float64)
    cand_v = np.full((n, TOP_K), np.nan, dtype=np.float64)
    cand_area = np.zeros((n, TOP_K), dtype=np.float64)
    cand_seed = np.zeros((n, TOP_K), dtype=np.float64)
    cand_in_glare = np.zeros((n, TOP_K), dtype=bool)
    cand_pole_dist = np.full((n, TOP_K), 999.0, dtype=np.float64)
    cand_near_arm = np.zeros((n, TOP_K), dtype=bool)
    cand_near_blue = np.zeros((n, TOP_K), dtype=bool)
    cand_pole_dark = np.full((n, TOP_K), 0.5, dtype=np.float64)
    cand_count = np.zeros(n, dtype=np.int32)
    blue_in_arena = np.zeros(n, dtype=np.int32)
    arm_in_arena = np.zeros(n, dtype=np.int32)

    k_blue_touch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))

    pole_x0, pole_y0 = cal.cone_px[0], cal.cone_px[1]
    pole_x1, pole_y1 = cal.pole_top_px
    pole_uv = cal.pole_samples_uv
    pole_u_i = np.clip(np.round(pole_uv[:, 0]).astype(int), 0, w - 1)
    pole_v_i = np.clip(np.round(pole_uv[:, 1]).astype(int), 0, h - 1)

    ax0, ax1, ay0, ay1 = cal.active_box
    glare_b = cal.glare_mask > 0
    valid_track = cal.valid_track_mask
    valid_surf = cal.valid_surface_mask

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to reopen video: {video_path}")

    idx = 0
    t0 = time.perf_counter()
    while idx < n:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        # 1. Blue nitrile glove mask
        b = frame[:, :, 0].astype(np.int16)
        g = frame[:, :, 1].astype(np.int16)
        r = frame[:, :, 2].astype(np.int16)
        blue_raw = (((b - r) > 25) & ((b - g) > 10) & (b > 65)).astype(np.uint8)
        blue_clean = cv2.morphologyEx(blue_raw, cv2.MORPH_OPEN, K_3)
        blue_core = cv2.dilate(blue_clean, K_5) > 0
        blue_dil = cv2.dilate(blue_clean, K_15_ELL) > 0

        fg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dd = bg_g - fg

        # 2. Dark sleeve / experimenter arm blobs (connected to border or touching blue glove or huge)
        dark_fg = ((dd > 36.0) & (fg < 95.0) & (~blue_core)).astype(np.uint8)
        dark_fg[:, :ax0] = 0
        dark_fg[:, ax1:] = 0
        dark_fg[:ay0, :] = 0
        dark_fg[ay1:, :] = 0
        arm_mask = np.zeros((h, w), dtype=bool)
        nl_a, labs_a, stats_a, cents_a = cv2.connectedComponentsWithStats(dark_fg, connectivity=8)
        for ci in range(1, nl_a):
            area_a = int(stats_a[ci, cv2.CC_STAT_AREA])
            if area_a < 180:
                continue
            bx = int(stats_a[ci, cv2.CC_STAT_LEFT])
            by = int(stats_a[ci, cv2.CC_STAT_TOP])
            bw = int(stats_a[ci, cv2.CC_STAT_WIDTH])
            bh = int(stats_a[ci, cv2.CC_STAT_HEIGHT])
            comp_m = labs_a == ci
            blue_ov = int((comp_m & blue_dil).sum())
            touches_ext = (bx <= ax0 + 3) or (bx + bw >= ax1 - 3) or (by <= ay0 + 2) or (by + bh >= ay1 - 3)
            outside_frac = float((comp_m & (~valid_track)).sum()) / float(max(area_a, 1))
            d_ptop = math.hypot(float(cents_a[ci, 0]) - pole_x1, float(cents_a[ci, 1]) - pole_y1)
            is_arm = False
            if area_a > 1100:
                is_arm = True
            elif touches_ext and area_a > 240 and d_ptop > 30.0:
                is_arm = True
            elif outside_frac > 0.55 and area_a > 280 and d_ptop > 35.0:
                is_arm = True
            elif blue_ov >= 25 and area_a > 420:
                is_arm = True
            if is_arm:
                arm_mask |= comp_m

        blue_in_arena[idx] = int((blue_clean > 0)[valid_surf].sum())
        arm_in_arena[idx] = int(arm_mask[valid_surf].sum())
        arm_near_mask = cv2.dilate(arm_mask.astype(np.uint8) | blue_core.astype(np.uint8), K_15_ELL) > 0
        blue_touch_mask = cv2.dilate(blue_clean, k_blue_touch) > 0

        # 3. Checkerboard-bridged dark mouse segmentation
        excl = (~valid_track) | blue_core | arm_mask
        seed = (dd > 46.0) & (fg < 90.0) & (~excl)
        bridged = (cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, K_11_ELL) > 0) & (fg < 84.0) & (~excl)

        nl, labs, stats, _ = cv2.connectedComponentsWithStats(bridged.astype(np.uint8), connectivity=8)
        cands: List[Tuple[float, float, float, float, float, bool, float, bool, bool, float]] = []
        for ci in range(1, nl):
            area = int(stats[ci, cv2.CC_STAT_AREA])
            if not (18 <= area <= 950):
                continue
            bx = int(stats[ci, cv2.CC_STAT_LEFT])
            by = int(stats[ci, cv2.CC_STAT_TOP])
            bw = int(stats[ci, cv2.CC_STAT_WIDTH])
            bh = int(stats[ci, cv2.CC_STAT_HEIGHT])
            sub_lab = labs[by : by + bh, bx : bx + bw] == ci
            sub_seed = seed[by : by + bh, bx : bx + bw][sub_lab]
            spix = int(sub_seed.sum())

            # Weighted centroid over dark_diff for stability over black/white squares
            sub_dd = np.maximum(dd[by : by + bh, bx : bx + bw][sub_lab], 15.0)
            ys_l, xs_l = np.where(sub_lab)
            w_sum = float(sub_dd.sum())
            cu = float((xs_l + bx) @ sub_dd) / max(w_sum, 1.0)
            cv = float((ys_l + by) @ sub_dd) / max(w_sum, 1.0)

            pdist = _dist_to_segment(cu, cv, pole_x0, pole_y0, pole_x1, pole_y1)
            min_seed = 7 if pdist <= 26.0 else 14
            if spix < min_seed:
                continue

            glare_ov = int(glare_b[by : by + bh, bx : bx + bw][sub_lab].sum())
            in_glare = (glare_ov > 0.35 * area) or glare_b[int(round(cv)), int(round(cu))]
            near_arm = bool(arm_near_mask[int(round(cv)), int(round(cu))])
            near_blue = bool(blue_touch_mask[int(round(cv)), int(round(cu))])

            # Pole-occlusion cue: dark coverage directly on pole centerline near candidate v
            p_dark = 0.5
            if pdist <= 24.0:
                near_p = np.abs(pole_v_i - cv) <= 5.0
                if int(near_p.sum()) >= 3:
                    p_fg = fg[pole_v_i[near_p], pole_u_i[near_p]]
                    p_dd = dd[pole_v_i[near_p], pole_u_i[near_p]]
                    p_dark = float(((p_fg < 78.0) & (p_dd > 35.0)).mean())

            score = float(spix) * (0.25 if in_glare else 1.0) * (0.45 if near_arm else 1.0)
            cands.append((score, cu, cv, float(area), float(spix), in_glare, pdist, near_arm, near_blue, p_dark))

        if cands:
            cands.sort(key=lambda c: c[0], reverse=True)
            k_keep = min(TOP_K, len(cands))
            cand_count[idx] = k_keep
            for k in range(k_keep):
                _, cu, cv, area, spix, in_gl, pdist, n_arm, n_blue, p_dark = cands[k]
                cand_u[idx, k] = cu
                cand_v[idx, k] = cv
                cand_area[idx, k] = area
                cand_seed[idx, k] = spix
                cand_in_glare[idx, k] = in_gl
                cand_pole_dist[idx, k] = pdist
                cand_near_arm[idx, k] = n_arm
                cand_near_blue[idx, k] = n_blue
                cand_pole_dark[idx, k] = p_dark

        idx += 1

    cap.release()
    actual_n = idx
    dt = max(time.perf_counter() - t0, 1e-6)
    print(f"[Pass 1] Extracted candidates for {actual_n} frames in {dt:.1f}s ({actual_n / dt:.1f} fps)")

    return FrameCandidates(
        n_frames=actual_n,
        cand_u=cand_u[:actual_n],
        cand_v=cand_v[:actual_n],
        cand_area=cand_area[:actual_n],
        cand_seed=cand_seed[:actual_n],
        cand_in_glare=cand_in_glare[:actual_n],
        cand_pole_dist=cand_pole_dist[:actual_n],
        cand_near_arm=cand_near_arm[:actual_n],
        cand_near_blue=cand_near_blue[:actual_n],
        cand_pole_dark=cand_pole_dark[:actual_n],
        cand_count=cand_count[:actual_n],
        blue_in_arena=blue_in_arena[:actual_n],
        arm_in_arena=arm_in_arena[:actual_n],
    )


# =============================================================================
# Step 4: Two-Stage Viterbi (2D Trial Segmentation + 3D Ray-Manifold)
# =============================================================================

def solve_2d_trial_viterbi(
    fc: FrameCandidates, cal: CalibrationData
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segment [t_start, t_end] trial window with bounded-gap occlusion lookback (no teleports)."""
    n = fc.n_frames
    MAX_GAP = 18
    INF = 1e12
    pole_top_v = float(cal.pole_top_px[1])

    # DP over visible candidate states dp[t, k] plus trial entry/exit boundary search:
    # A valid trial is a contiguous chain of visible detections (gap <= MAX_GAP)
    # starting at ABSENT_PRE -> (t_s, k_s) and ending at (t_e, k_e) -> ABSENT_POST.
    dp = np.full((n, TOP_K), INF, dtype=np.float64)
    bp_t = np.full((n, TOP_K), -1, dtype=np.int32)
    bp_k = np.full((n, TOP_K), -1, dtype=np.int32)

    def _emit_cost(t: int, k: int) -> float:
        seed_k = float(fc.cand_seed[t, k])
        area_k = float(fc.cand_area[t, k])
        pdist_k = float(fc.cand_pole_dist[t, k])
        glare_k = bool(fc.cand_in_glare[t, k])
        narm_k = bool(fc.cand_near_arm[t, k])
        nblue_k = bool(fc.cand_near_blue[t, k])

        # Normal mouse detection earns a negative cost (reward) relative to 0 absent baseline
        emit = -min(seed_k, 180.0) * 0.12 - 5.0
        if area_k < 40.0 and pdist_k > 25.0:
            emit += 8.0
        if glare_k:
            emit += 28.0
        if narm_k:
            emit += 16.0
        # Experimenter blue glove grabbing mouse inside arena ends tracking immediately
        if nblue_k and fc.blue_in_arena[t] > 120:
            emit += 45.0
        return emit

    for t in range(n):
        nc = int(fc.cand_count[t])
        for k in range(nc):
            u_k = float(fc.cand_u[t, k])
            v_k = float(fc.cand_v[t, k])
            seed_k = float(fc.cand_seed[t, k])
            pdist_k = float(fc.cand_pole_dist[t, k])
            glare_k = bool(fc.cand_in_glare[t, k])
            narm_k = bool(fc.cand_near_arm[t, k])
            nblue_k = bool(fc.cand_near_blue[t, k])
            emit = _emit_cost(t, k)

            best_val = INF
            best_pt = -1
            best_pk = -1

            # 1. Option to start trial here from ABSENT_PRE
            # Must be on the pole/cone (v >= pole_top_v - 6), non-glare, non-arm, non-blue
            if (
                pdist_k <= 24.0
                and v_k >= (pole_top_v - 6.0)
                and not glare_k
                and not narm_k
                and not nblue_k
                and seed_k >= 22.0
                and fc.cand_area[t, k] <= 750.0
            ):
                # Reward starting promptly once mouse is placed on pole without glove contact
                c_start = 16.0 + emit
                if c_start < best_val:
                    best_val = c_start
                    best_pt = -1
                    best_pk = -1

            # 2. Bounded-gap lookback from previous visible candidate (t_p, j)
            t0_lb = max(0, t - MAX_GAP)
            for t_p in range(t - 1, t0_lb - 1, -1):
                gap = t - t_p
                max_step = min(26.0 + 6.0 * float(gap - 1), 58.0)
                if gap > 1 and glare_k:
                    # Never bridge an occlusion onto an overhead glare reflection
                    continue
                nc_p = int(fc.cand_count[t_p])
                for j in range(nc_p):
                    if dp[t_p, j] >= INF * 0.5:
                        continue
                    step = math.hypot(u_k - fc.cand_u[t_p, j], v_k - fc.cand_v[t_p, j])
                    if step > max_step:
                        continue
                    occ_pen = 11.5 * float(gap - 1)
                    step_pen = 0.55 * step + (0.04 * (step - 14.0) ** 2 if step > 14.0 else 0.0)
                    cand_cost = dp[t_p, j] + occ_pen + step_pen + emit
                    if cand_cost < best_val:
                        best_val = cand_cost
                        best_pt = t_p
                        best_pk = j

            dp[t, k] = best_val
            bp_t[t, k] = best_pt
            bp_k[t, k] = best_pk

    # Pick globally optimal endpoint (t_end, k_end) across the entire video!
    # Minimum dp[t, k] naturally prefers long continuous chains of valid mouse detections
    # and stops right before pickup (when emit turns positive) or end of video.
    best_end_cost = INF
    end_t, end_k = -1, -1
    for t in range(n):
        for k in range(int(fc.cand_count[t])):
            if dp[t, k] < best_end_cost:
                best_end_cost = dp[t, k]
                end_t, end_k = t, k

    if end_t < 0 or best_end_cost >= INF * 0.5:
        raise RuntimeError("No active mouse trajectory detected in video.")

    # Backtrack optimal visible chain
    vis_chain: List[Tuple[int, int]] = []
    ct, ck = end_t, end_k
    while ct >= 0 and ck >= 0:
        vis_chain.append((ct, ck))
        pt, pk = int(bp_t[ct, ck]), int(bp_k[ct, ck])
        ct, ck = pt, pk
    vis_chain.reverse()

    # Truncate cleanly at confirmed experimenter pickup inside arena (when blue glove touches
    # mouse after descent and mouse is subsequently removed before end of recording).
    t_start_init = vis_chain[0][0]
    pick_onset: Optional[int] = None
    for vt, vk in vis_chain:
        if vt >= t_start_init + 30 and fc.blue_in_arena[vt] > 100 and bool(fc.cand_near_blue[vt, vk]):
            pick_onset = vt
            break
    if pick_onset is not None:
        late_blue = np.where(fc.blue_in_arena[pick_onset:] > 50)[0]
        last_blue_t = int(pick_onset + late_blue[-1]) if late_blue.size > 0 else pick_onset
        post_blue_vis = sum(1 for vt, _ in vis_chain if vt > last_blue_t)
        if post_blue_vis < 20 and last_blue_t < n - 5:
            trimmed = [(vt, vk) for vt, vk in vis_chain if vt < pick_onset]
            if len(trimmed) >= 10:
                vis_chain = trimmed

    t_start = vis_chain[0][0]
    t_end = vis_chain[-1][0]

    active = np.zeros(n, dtype=bool)
    active[t_start : t_end + 1] = True
    is_visible = np.zeros(n, dtype=bool)
    u_raw = np.full(n, np.nan, dtype=np.float64)
    v_raw = np.full(n, np.nan, dtype=np.float64)
    area_arr = np.full(n, np.nan, dtype=np.float64)
    pdark_arr = np.full(n, 0.5, dtype=np.float64)

    for vt, vk in vis_chain:
        is_visible[vt] = True
        u_raw[vt] = fc.cand_u[vt, vk]
        v_raw[vt] = fc.cand_v[vt, vk]
        area_arr[vt] = fc.cand_area[vt, vk]
        pdark_arr[vt] = fc.cand_pole_dark[vt, vk]

    is_occluded = active & (~is_visible)

    act_idx = np.arange(t_start, t_end + 1)
    vis_rel = np.where(is_visible[t_start : t_end + 1])[0]
    u_act = np.interp(np.arange(len(act_idx)), vis_rel, u_raw[t_start + vis_rel])
    v_act = np.interp(np.arange(len(act_idx)), vis_rel, v_raw[t_start + vis_rel])
    area_act = np.interp(np.arange(len(act_idx)), vis_rel, area_arr[t_start + vis_rel])

    # Gentle Savitzky-Golay smoothing strictly inside [t_start, t_end]
    if len(act_idx) >= 7:
        u_act = savgol_filter(u_act, window_length=5, polyorder=2, mode="interp")
        v_act = savgol_filter(v_act, window_length=5, polyorder=2, mode="interp")

    u_out = np.full(n, np.nan, dtype=np.float64)
    v_out = np.full(n, np.nan, dtype=np.float64)
    u_out[t_start : t_end + 1] = u_act
    v_out[t_start : t_end + 1] = v_act

    area_out = np.full(n, np.nan, dtype=np.float64)
    area_out[t_start : t_end + 1] = area_act

    return active, is_visible, is_occluded, u_out, v_out, pdark_arr, area_out


def _ray_manifold_hypotheses(
    cam_pos: np.ndarray,
    ray_dir: np.ndarray,
    r_cone_exit_cm: float,
) -> List[Tuple[str, np.ndarray, float]]:
    """Intersect 3D world camera ray P(lam) = cam_pos + lam * ray_dir with C0 body manifold.

    Returns list of (kind, P_xyz, dist_to_cam) where kind in
    {'GLASS', 'CONE', 'POLE_FRONT', 'POLE_BACK', 'POLE_SIDE', 'FALLBACK'}.
    """
    cx, cy, cz = cam_pos
    dx, dy, dz = ray_dir
    px, py = ARENA_HALF_CM, ARENA_HALF_CM
    ox, oy = cx - px, cy - py
    hyps: List[Tuple[str, np.ndarray, float]] = []

    # 1. GLASS surface plane Z = BODY_Z_SURFACE_CM (1.5 cm)
    if abs(dz) > 1e-6:
        lam_g = (BODY_Z_SURFACE_CM - cz) / dz
        if lam_g > 5.0:
            pg = cam_pos + lam_g * ray_dir
            rg = math.hypot(pg[0] - px, pg[1] - py)
            if (r_cone_exit_cm - 1.5) <= rg and (-4.0 <= pg[0] <= ARENA_SIZE_CM + 4.0) and (-4.0 <= pg[1] <= ARENA_SIZE_CM + 4.0):
                hyps.append(("GLASS", pg, float(lam_g)))

    # 2. CONE frustum connecting (r = R_POLE_EFF_CM, Z = Z_CONE_TOP_CM) -> (r = r_cone_exit_cm, Z = 1.5)
    # r(Z) = r0 + s * (Z - Z_0) where Z_0 = BODY_Z_SURFACE_CM, r0 = r_cone_exit_cm
    z0 = BODY_Z_SURFACE_CM
    r0 = r_cone_exit_cm
    s_cone = (R_POLE_EFF_CM - r_cone_exit_cm) / (Z_CONE_TOP_CM - z0)  # negative slope
    rz0 = r0 + s_cone * (cz - z0)
    k_cone = s_cone * dz
    A_c = dx * dx + dy * dy - k_cone * k_cone
    B_c = 2.0 * (ox * dx + oy * dy - rz0 * k_cone)
    C_c = ox * ox + oy * oy - rz0 * rz0
    disc_c = B_c * B_c - 4.0 * A_c * C_c
    if disc_c >= 0.0 and abs(A_c) > 1e-8:
        sq = math.sqrt(disc_c)
        for lam_c in ((-B_c - sq) / (2.0 * A_c), (-B_c + sq) / (2.0 * A_c)):
            if lam_c <= 5.0:
                continue
            pc = cam_pos + lam_c * ray_dir
            zc = pc[2]
            if (z0 - 0.1) <= zc <= (Z_CONE_TOP_CM + 0.1):
                # Check outward normal dot ray_dir <= 0 (facing camera)
                nx, ny = pc[0] - px, pc[1] - py
                nr = max(math.hypot(nx, ny), 1e-6)
                nz = -nr * s_cone  # upward outward normal component
                if (nx * dx + ny * dy + nz * dz) <= 0.1:
                    hyps.append(("CONE", pc, float(lam_c)))

    # 3. POLE vertical cylinder (x - px)^2 + (y - py)^2 = R_POLE_EFF_CM^2, Z in [Z_CONE_TOP, Z_POLE_TOP + 6]
    A_p = dx * dx + dy * dy
    if A_p > 1e-8:
        B_p = 2.0 * (ox * dx + oy * dy)
        C_p = ox * ox + oy * oy - R_POLE_EFF_CM * R_POLE_EFF_CM
        disc_p = B_p * B_p - 4.0 * A_p * C_p
        z_top_max = Z_POLE_TOP_CM + 6.0
        if disc_p >= 0.0:
            sq = math.sqrt(disc_p)
            lam1 = (-B_p - sq) / (2.0 * A_p)
            lam2 = (-B_p + sq) / (2.0 * A_p)
            for kind, lam_p in (("POLE_FRONT", lam1), ("POLE_BACK", lam2)):
                if lam_p <= 5.0:
                    continue
                pp = cam_pos + lam_p * ray_dir
                if (Z_CONE_TOP_CM - 0.2) <= pp[2] <= z_top_max:
                    hyps.append((kind, pp, float(lam_p)))
        else:
            # Closest approach to pole axis: wider tolerance high on the pole (handling lateral
            # placement swings), tightening near the cone so NE surface exits do not snap to pole.
            lam_min = -B_p / (2.0 * A_p)
            if lam_min > 5.0:
                pp = cam_pos + lam_min * ray_dir
                d_perp = math.hypot(pp[0] - px, pp[1] - py)
                if pp[2] >= 35.0:
                    max_d_perp = 5.5
                elif pp[2] >= 20.0:
                    max_d_perp = 3.2
                else:
                    max_d_perp = 2.4
                if d_perp <= max_d_perp and (Z_CONE_TOP_CM - 0.2) <= pp[2] <= z_top_max:
                    # Snap radially onto cylinder R_POLE_EFF_CM
                    ux_r = (pp[0] - px) / max(d_perp, 1e-6)
                    uy_r = (pp[1] - py) / max(d_perp, 1e-6)
                    p_snap = np.array([px + R_POLE_EFF_CM * ux_r, py + R_POLE_EFF_CM * uy_r, pp[2]])
                    hyps.append(("POLE_SIDE", p_snap, float(lam_min)))

    # Fallback if ray misses all geometric pieces slightly (e.g., upper tip or corner grazing)
    if not hyps:
        if A_p > 1e-8:
            lam_min = max(10.0, -2.0 * (ox * dx + oy * dy) / (2.0 * A_p))
            pp = cam_pos + lam_min * ray_dir
            z_cl = float(np.clip(pp[2], BODY_Z_SURFACE_CM, Z_POLE_TOP_CM + 6.0))
            if z_cl >= Z_CONE_TOP_CM:
                d_perp = max(math.hypot(pp[0] - px, pp[1] - py), 1e-6)
                p_fb = np.array(
                    [px + R_POLE_EFF_CM * (pp[0] - px) / d_perp, py + R_POLE_EFF_CM * (pp[1] - py) / d_perp, z_cl]
                )
                hyps.append(("POLE_SIDE", p_fb, float(lam_min)))
            elif abs(dz) > 1e-6:
                lam_g = max(10.0, (BODY_Z_SURFACE_CM - cz) / dz)
                pg = cam_pos + lam_g * ray_dir
                pg[0] = float(np.clip(pg[0], 0.0, ARENA_SIZE_CM))
                pg[1] = float(np.clip(pg[1], 0.0, ARENA_SIZE_CM))
                hyps.append(("GLASS", pg, float(lam_g)))

    return hyps


def solve_3d_manifold_viterbi(
    active: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    pdark_arr: np.ndarray,
    area_arr: np.ndarray,
    cal: CalibrationData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer continuous 3D body position and surface-relative z_cm via ray-manifold Viterbi."""
    n = len(active)
    act_idx = np.where(active)[0]
    m = len(act_idx)

    # Undistort all active (u, v) points and convert to world unit rays
    uv_act = np.column_stack([u_arr[act_idx], v_arr[act_idx]]).astype(np.float64)
    und = cv2.undistortPoints(uv_act.reshape(-1, 1, 2), cal.K, cal.dist).reshape(-1, 2)
    rays_cam = np.column_stack([und, np.ones(m, dtype=np.float64)])
    rays_w = (cal.R.T @ rays_cam.T).T
    rays_w /= np.linalg.norm(rays_w, axis=1, keepdims=True)

    # Reference surface pixel area for gentle perspective scaling cue
    surf_areas = area_arr[act_idx]
    valid_a = surf_areas[np.isfinite(surf_areas)]
    med_area = float(np.median(valid_a)) if valid_a.size > 0 else 220.0
    cam_dist_center = float(np.linalg.norm(cal.cam_pos - np.array([ARENA_HALF_CM, ARENA_HALF_CM, 0.0])))

    hyps_per_t: List[List[Tuple[str, np.ndarray, float]]] = []
    ray_d_perp = np.empty(m, dtype=np.float64)
    ox_cam = cal.cam_pos[0] - ARENA_HALF_CM
    oy_cam = cal.cam_pos[1] - ARENA_HALF_CM
    for i in range(m):
        rw = rays_w[i]
        a_r = rw[0] * rw[0] + rw[1] * rw[1]
        if a_r > 1e-8:
            lam_cl = -(ox_cam * rw[0] + oy_cam * rw[1]) / a_r
            p_cl = cal.cam_pos + lam_cl * rw
            ray_d_perp[i] = math.hypot(p_cl[0] - ARENA_HALF_CM, p_cl[1] - ARENA_HALF_CM)
        else:
            ray_d_perp[i] = math.hypot(ox_cam, oy_cam)
        hyps_per_t.append(_ray_manifold_hypotheses(cal.cam_pos, rw, cal.r_cone_exit_cm))

    MAX_H = max(len(h) for h in hyps_per_t)
    INF = 1e12
    dp = np.full((m, MAX_H), INF, dtype=np.float64)
    bp = np.full((m, MAX_H), -1, dtype=np.int32)
    has_pole_or_cone_0 = any(k != "GLASS" for k, _, _ in hyps_per_t[0])

    def _region_code(kind: str) -> int:
        if kind == "GLASS":
            return 0
        if kind == "CONE":
            return 1
        return 2  # POLE_*

    def _unary_cost(i: int, kind: str, p_xyz: np.ndarray, lam: float) -> float:
        cost = 0.0
        # Initial frame strongly favors POLE (hard start off GLASS whenever pole/cone exists)
        if i == 0:
            if kind == "GLASS" and has_pole_or_cone_0:
                cost += 1000.0
            elif kind == "CONE":
                cost += 35.0
            elif p_xyz[2] < 14.0:
                cost += 12.0

        # Radial excess penalty for POLE_SIDE grazing hits
        if kind == "POLE_SIDE":
            cost += 2.5 * max(0.0, float(ray_d_perp[i]) - R_POLE_EFF_CM)

        # Zero-centered, centerline-weighted pole front vs back occlusion cue
        w_center = max(0.0, 1.0 - float(ray_d_perp[i]) / 1.2)
        delta_dark = float(pdark_arr[act_idx[i]]) - 0.45
        if kind == "POLE_FRONT":
            cost += -6.0 * w_center * delta_dark
        elif kind == "POLE_BACK":
            cost += 6.0 * w_center * delta_dark

        # Gentle perspective area cue (mouse nearer camera has larger pixel area)
        if np.isfinite(area_arr[act_idx[i]]) and area_arr[act_idx[i]] > 40.0:
            pred_ratio = (cam_dist_center / max(lam, 20.0)) ** 2
            obs_ratio = float(area_arr[act_idx[i]]) / max(med_area, 50.0)
            cost += 1.2 * abs(math.log(max(pred_ratio, 0.2) / max(obs_ratio, 0.2)))

        # Keep inside box bounds
        if p_xyz[0] < 0.0 or p_xyz[0] > ARENA_SIZE_CM or p_xyz[1] < 0.0 or p_xyz[1] > ARENA_SIZE_CM:
            cost += 25.0
        return cost

    for j, (kind, p_xyz, lam) in enumerate(hyps_per_t[0]):
        dp[0, j] = _unary_cost(0, kind, p_xyz, lam)

    for i in range(1, m):
        prev_hyps = hyps_per_t[i - 1]
        cur_hyps = hyps_per_t[i]
        for k, (k_cur, p_cur, lam_cur) in enumerate(cur_hyps):
            u_cost = _unary_cost(i, k_cur, p_cur, lam_cur)
            rc_cur = _region_code(k_cur)
            phi_cur = math.atan2(p_cur[1] - ARENA_HALF_CM, p_cur[0] - ARENA_HALF_CM)

            best_v = INF
            best_p = -1
            for j, (k_prev, p_prev, _) in enumerate(prev_hyps):
                if dp[i - 1, j] >= INF * 0.5:
                    continue
                d3 = float(np.linalg.norm(p_cur - p_prev))
                trans = 1.6 * d3 + (1.2 * (d3 - 4.0) ** 2 if d3 > 4.0 else 0.0)

                rc_prev = _region_code(k_prev)
                # Penalize impossible direct POLE <-> GLASS jumps (must transition via CONE!)
                if abs(rc_cur - rc_prev) >= 2:
                    trans += 500.0
                elif rc_cur != rc_prev:
                    # Mild switch cost so cone/surface transitions cleanly without chatter
                    trans += 0.6
                # Penalty for flipping FRONT <-> BACK without wrapping around side
                if (k_prev == "POLE_FRONT" and k_cur == "POLE_BACK") or (
                    k_prev == "POLE_BACK" and k_cur == "POLE_FRONT"
                ):
                    phi_prev = math.atan2(p_prev[1] - ARENA_HALF_CM, p_prev[0] - ARENA_HALF_CM)
                    dphi = abs(math.atan2(math.sin(phi_cur - phi_prev), math.cos(phi_cur - phi_prev)))
                    if dphi > 1.0:
                        trans += 22.0

                tot = dp[i - 1, j] + trans + u_cost
                if tot < best_v:
                    best_v = tot
                    best_p = j
            dp[i, k] = best_v
            bp[i, k] = best_p

    # Backtrack optimal 3D trajectory
    chosen = np.empty(m, dtype=np.int32)
    chosen[m - 1] = int(np.argmin(dp[m - 1, : len(hyps_per_t[m - 1])]))
    for i in range(m - 1, 0, -1):
        chosen[i - 1] = bp[i, chosen[i]]

    x_act = np.empty(m, dtype=np.float64)
    y_act = np.empty(m, dtype=np.float64)
    z_act = np.empty(m, dtype=np.float64)
    reg_act: List[str] = []

    for i in range(m):
        kind, p_xyz, _ = hyps_per_t[i][int(chosen[i])]
        x_act[i] = float(np.clip(p_xyz[0], 0.0, ARENA_SIZE_CM))
        y_act[i] = float(np.clip(p_xyz[1], 0.0, ARENA_SIZE_CM))
        if kind == "GLASS":
            z_act[i] = 0.0
            reg_act.append("surface")
        elif kind == "CONE":
            z_surf = Z_CONE_TOP_CM * (p_xyz[2] - BODY_Z_SURFACE_CM) / max(Z_CONE_TOP_CM - BODY_Z_SURFACE_CM, 1e-6)
            z_act[i] = float(np.clip(z_surf, 0.0, Z_CONE_TOP_CM))
            reg_act.append("cone")
        else:
            z_act[i] = float(np.clip(p_xyz[2], Z_CONE_TOP_CM, Z_POLE_TOP_CM + 6.0))
            reg_act.append("pole")

    # Gentle 5-frame Savitzky-Golay smoothing on active coordinates (preserve z=0 exact on surface)
    if m >= 7:
        x_act = savgol_filter(x_act, window_length=5, polyorder=2, mode="interp")
        y_act = savgol_filter(y_act, window_length=5, polyorder=2, mode="interp")
        z_sm = savgol_filter(z_act, window_length=5, polyorder=2, mode="interp")
        for i in range(m):
            if reg_act[i] == "surface":
                z_act[i] = 0.0
            elif reg_act[i] == "cone":
                z_act[i] = float(np.clip(z_sm[i], 0.0, Z_CONE_TOP_CM))
            else:
                z_act[i] = float(np.clip(z_sm[i], Z_CONE_TOP_CM, Z_POLE_TOP_CM + 6.0))

    x_out = np.full(n, np.nan, dtype=np.float64)
    y_out = np.full(n, np.nan, dtype=np.float64)
    z_out = np.full(n, np.nan, dtype=np.float64)
    reg_out = np.full(n, "absent", dtype=object)

    x_out[act_idx] = np.clip(x_act, 0.0, ARENA_SIZE_CM)
    y_out[act_idx] = np.clip(y_act, 0.0, ARENA_SIZE_CM)
    z_out[act_idx] = z_act
    for i, fidx in enumerate(act_idx):
        reg_out[fidx] = reg_act[i]

    return x_out, y_out, z_out, reg_out


# =============================================================================
# Step 5: Dataframe Assembly, Audit, QC Plots & Verification Video Renderer
# =============================================================================

def build_trajectory_dataframe(
    cal: CalibrationData,
    active: np.ndarray,
    is_visible: np.ndarray,
    is_occluded: np.ndarray,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    z_cm: np.ndarray,
    region: np.ndarray,
) -> pd.DataFrame:
    """Assemble full per-frame trajectory dataframe with angles, quadrants, and zones."""
    n = len(active)
    time_s = np.arange(n, dtype=np.float64) / cal.fps

    dx = x_cm - ARENA_HALF_CM
    dy = y_cm - ARENA_HALF_CM
    radial_cm = np.hypot(dx, dy)
    pole_angle_deg = np.full(n, np.nan, dtype=np.float64)
    angle_to_shallow_deg = np.full(n, np.nan, dtype=np.float64)
    abs_angle_to_shallow_deg = np.full(n, np.nan, dtype=np.float64)

    theta_sh = QUADRANT_CENTERS_DEG[cal.shallow_quadrant]
    quadrant = np.full(n, "absent", dtype=object)
    zone = np.full(n, "absent", dtype=object)
    t_state = np.full(n, "absent", dtype=object)

    for t in range(n):
        if not active[t]:
            continue
        t_state[t] = "visible" if is_visible[t] else "occluded"
        ang = float(math.degrees(math.atan2(dy[t], dx[t])))
        if ang <= -180.0:
            ang = 180.0
        pole_angle_deg[t] = ang
        rel = float(wrap_deg_pm180(ang - theta_sh))
        angle_to_shallow_deg[t] = rel
        abs_angle_to_shallow_deg[t] = abs(rel)

        if dx[t] >= 0.0 and dy[t] >= 0.0:
            qn = "NE"
        elif dx[t] < 0.0 and dy[t] >= 0.0:
            qn = "NW"
        elif dx[t] < 0.0 and dy[t] < 0.0:
            qn = "SW"
        else:
            qn = "SE"
        quadrant[t] = qn
        reg = str(region[t])
        if reg == "surface":
            zone[t] = "shallow" if qn == cal.shallow_quadrant else "deep"
        else:
            zone[t] = reg

    df = pd.DataFrame(
        {
            "frame": np.arange(n, dtype=np.int64),
            "time_s": np.round(time_s, 4),
            "x_cm": np.round(x_cm, 3),
            "y_cm": np.round(y_cm, 3),
            "z_cm": np.round(z_cm, 3),
            "angle_to_shallow_deg": np.round(angle_to_shallow_deg, 2),
            "abs_angle_to_shallow_deg": np.round(abs_angle_to_shallow_deg, 2),
            "pole_angle_deg": np.round(pole_angle_deg, 2),
            "radial_cm": np.round(radial_cm, 3),
            "region": region,
            "quadrant": quadrant,
            "zone": zone,
            "tracking_state": t_state,
            "shallow_quadrant": cal.shallow_quadrant,
            "u_px": np.round(u_arr, 2),
            "v_px": np.round(v_arr, 2),
        }
    )
    return df


def run_audit(df: pd.DataFrame, cal: CalibrationData, tag: str) -> Dict[str, Any]:
    """Compute full-session quantitative QC metrics and identify audit frames."""
    n = len(df)
    state = df["tracking_state"].to_numpy()
    region = df["region"].to_numpy()
    zone = df["zone"].to_numpy()
    x = df["x_cm"].to_numpy(dtype=np.float64)
    y = df["y_cm"].to_numpy(dtype=np.float64)
    z = df["z_cm"].to_numpy(dtype=np.float64)
    abs_ang = df["abs_angle_to_shallow_deg"].to_numpy(dtype=np.float64)

    act_idx = np.where(state != "absent")[0]
    t_start = int(act_idx[0]) if act_idx.size > 0 else 0
    t_end = int(act_idx[-1]) if act_idx.size > 0 else 0

    n_vis = int((state == "visible").sum())
    n_occ = int((state == "occluded").sum())
    n_abs = int((state == "absent").sum())

    # 3D step sizes across consecutive active frames
    step_3d = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        if state[t] != "absent" and state[t - 1] != "absent":
            step_3d[t] = math.sqrt((x[t] - x[t - 1]) ** 2 + (y[t] - y[t - 1]) ** 2 + (z[t] - z[t - 1]) ** 2)

    valid_steps = step_3d[step_3d > 0.0]
    max_step = float(valid_steps.max()) if valid_steps.size > 0 else 0.0
    jumps_gt4 = int((step_3d > 4.0).sum())
    jumps_gt8 = int((step_3d > 8.0).sum())
    top_jump_idx = np.argsort(step_3d)[::-1][:6].tolist()

    pole_m = region == "pole"
    cone_m = region == "cone"
    surf_m = region == "surface"

    mean_ang_pole = float(np.nanmean(abs_ang[pole_m])) if pole_m.any() else float("nan")
    mean_ang_cone = float(np.nanmean(abs_ang[cone_m])) if cone_m.any() else float("nan")
    mean_ang_surf = float(np.nanmean(abs_ang[surf_m])) if surf_m.any() else float("nan")

    surf_idx = np.where(surf_m)[0]
    first_choice = str(zone[surf_idx[0]]) if surf_idx.size > 0 else (str(zone[act_idx[-1]]) if act_idx.size > 0 else "none")
    final_choice = str(zone[act_idx[-1]]) if act_idx.size > 0 else "none"

    print(
        f"[QC] {tag}: active={t_start}..{t_end} ({len(act_idx)}/{n} fr, {len(act_idx)/cal.fps:.2f}s) | "
        f"vis={n_vis}, occ={n_occ} ({100.0*n_occ/max(len(act_idx),1):.1f}% of active), abs={n_abs} | "
        f"pole={int(pole_m.sum())/cal.fps:.2f}s, cone={int(cone_m.sum())/cal.fps:.2f}s, surf={int(surf_m.sum())/cal.fps:.2f}s | "
        f"|ang| pole={mean_ang_pole:.1f}deg cone={mean_ang_cone:.1f}deg surf={mean_ang_surf:.1f}deg | "
        f"choice: first_surf={first_choice}, final={final_choice} | "
        f"max_step={max_step:.2f}cm (jumps>4cm={jumps_gt4}, >8cm={jumps_gt8})"
    )

    return {
        "t_start": t_start,
        "t_end": t_end,
        "n_vis": n_vis,
        "n_occ": n_occ,
        "n_abs": n_abs,
        "max_step_cm": max_step,
        "jumps_gt4": jumps_gt4,
        "jumps_gt8": jumps_gt8,
        "top_jump_idx": top_jump_idx,
        "first_choice": first_choice,
        "final_choice": final_choice,
        "mean_ang_pole": mean_ang_pole,
        "mean_ang_cone": mean_ang_cone,
        "mean_ang_surf": mean_ang_surf,
    }


def save_cal_overlay(bg: np.ndarray, cal: CalibrationData, out_path: Path, tag: str) -> None:
    """Save calibration overlay showing checkerboard corners, cone, pole, glare, and 3D box."""
    vis = bg.copy()

    # 1. Glare outline (magenta tint)
    gl_cnts, _ = cv2.findContours(cal.glare_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, gl_cnts, -1, (255, 0, 255), 1)

    # 2. Detected checkerboard corners per quadrant
    q_colors = {"NE": (0, 255, 0), "NW": (255, 220, 0), "SW": (255, 100, 255), "SE": (0, 235, 255)}
    for qn, (_, uv) in cal.quad_lattices.items():
        col = (0, 255, 0) if qn == cal.shallow_quadrant else q_colors[qn]
        rad = 3 if qn == cal.shallow_quadrant else 2
        for u, v in uv:
            cv2.circle(vis, (int(round(u)), int(round(v))), rad, col, -1)

    # 3. Projected Z=0 outer box [0, 81.28]^2 and quadrant crosshairs
    def _proj_line(p0: Tuple[float, float, float], p1: Tuple[float, float, float], col: Tuple[int, int, int], th: int = 2) -> None:
        ts = np.linspace(0.0, 1.0, 25)
        pts = np.column_stack(
            [
                p0[0] + ts * (p1[0] - p0[0]),
                p0[1] + ts * (p1[1] - p0[1]),
                p0[2] + ts * (p1[2] - p0[2]),
            ]
        )
        uv = _project_world_3d(pts, cal.K, cal.dist, cal.rvec, cal.tvec)
        cv2.polylines(vis, [np.round(uv).astype(np.int32)], False, col, th, cv2.LINE_AA)

    S = ARENA_SIZE_CM
    H = ARENA_HALF_CM
    _proj_line((0, 0, 0), (S, 0, 0), (0, 220, 255), 2)
    _proj_line((S, 0, 0), (S, S, 0), (0, 220, 255), 2)
    _proj_line((S, S, 0), (0, S, 0), (0, 220, 255), 2)
    _proj_line((0, S, 0), (0, 0, 0), (0, 220, 255), 2)
    _proj_line((0, H, 0), (S, H, 0), (255, 180, 0), 1)
    _proj_line((H, 0, 0), (H, S, 0), (255, 180, 0), 1)

    # 4. Cone rim & pole axis
    ccx, ccy, cr = cal.cone_px
    cv2.circle(vis, (int(round(ccx)), int(round(ccy))), int(round(cr)), (0, 165, 255), 2, cv2.LINE_AA)
    p_uv = np.round(cal.pole_samples_uv).astype(np.int32)
    cv2.polylines(vis, [p_uv], False, (0, 80, 255), 2, cv2.LINE_AA)
    cv2.circle(vis, tuple(p_uv[-1]), 5, (0, 0, 255), -1)

    # 5. Summary header banner
    banner = np.zeros((44, vis.shape[1], 3), dtype=np.uint8)
    banner[:] = (22, 24, 30)
    txt1 = (
        f"{tag} | shallow={cal.shallow_quadrant} | CB_RMSE={cal.cb_rmse_px:.3f}px (N={cal.n_cb_corners}) | "
        f"f={cal.K[0,0]:.1f} k1={cal.dist[0]:+.4f}"
    )
    txt2 = (
        f"z_sh={cal.z_shallow_cm:.2f}cm | cone_D={2*cal.r_cone_bot_cm:.2f}cm | "
        f"cam=({cal.cam_pos[0]:.1f}, {cal.cam_pos[1]:.1f}, {cal.cam_pos[2]:.1f}) cm"
    )
    cv2.putText(banner, txt1, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(banner, txt2, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 220, 255), 1, cv2.LINE_AA)
    out_img = np.vstack([banner, vis])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_img)
    print(f"[QC] Saved calibration overlay -> {out_path}")


class PoleSchematicRenderer:
    """Render side-by-side raw video + distortion-corrected 2D/depth schematic + HUD."""

    def __init__(self, cal: CalibrationData, panel_w: int = 520, panel_h: int = 480) -> None:
        self.cal = cal
        self.pw = panel_w
        self.ph = panel_h
        self.margin_l = 48
        self.margin_t = 34
        self.margin_r = 104  # room for depth colorbar
        self.margin_b = 58
        arena_box_size = min(self.pw - self.margin_l - self.margin_r, self.ph - self.margin_t - self.margin_b)
        self.arena_px = arena_box_size
        self.ax0 = self.margin_l
        self.ay0 = self.margin_t + max(0, (self.ph - self.margin_t - self.margin_b - arena_box_size) // 2)
        self.scale = float(arena_box_size) / ARENA_SIZE_CM
        self.trail_len = max(15, int(round(2.5 * cal.fps)))  # ~2.5 s fading trail
        self.bg_panel = self._build_static_panel()

    def world_to_panel(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        px = int(round(self.ax0 + x_cm * self.scale))
        py = int(round(self.ay0 + (ARENA_SIZE_CM - y_cm) * self.scale))
        return px, py

    def _build_static_panel(self) -> np.ndarray:
        panel = np.full((self.ph, self.pw, 3), 24, dtype=np.uint8)
        x0, y0, ap = self.ax0, self.ay0, self.arena_px
        hx, hy = self.world_to_panel(ARENA_HALF_CM, ARENA_HALF_CM)

        # Fill quadrant backgrounds: SHALLOW highlighted softly, DEEP darker slate
        q_rects = {
            "NE": (hx, y0, x0 + ap, hy),
            "NW": (x0, y0, hx, hy),
            "SW": (x0, hy, hx, y0 + ap),
            "SE": (hx, hy, x0 + ap, y0 + ap),
        }
        for qn, (rx0, ry0, rx1, ry1) in q_rects.items():
            if qn == self.cal.shallow_quadrant:
                cv2.rectangle(panel, (rx0, ry0), (rx1, ry1), (42, 68, 52), -1)
                lbl = "SHALLOW"
                lcol = (140, 235, 165)
            else:
                cv2.rectangle(panel, (rx0, ry0), (rx1, ry1), (32, 34, 42), -1)
                lbl = "DEEP"
                lcol = (120, 130, 150)
            lx = int(round(0.5 * (rx0 + rx1))) - (28 if lbl == "SHALLOW" else 16)
            ly = ry0 + 18 if qn in ("NE", "NW") else ry1 - 8
            cv2.putText(panel, lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, lcol, 1, cv2.LINE_AA)

        # Quadrant dividers & outer border
        cv2.line(panel, (hx, y0), (hx, y0 + ap), (95, 102, 118), 1, cv2.LINE_AA)
        cv2.line(panel, (x0, hy), (x0 + ap, hy), (95, 102, 118), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (x0, y0), (x0 + ap, y0 + ap), (205, 210, 220), 2)

        # Dashed 0-deg reference ray to shallow quadrant center
        th_sh = math.radians(QUADRANT_CENTERS_DEG[self.cal.shallow_quadrant])
        p_far = (
            ARENA_HALF_CM + 36.0 * math.cos(th_sh),
            ARENA_HALF_CM + 36.0 * math.sin(th_sh),
        )
        p_far_px = self.world_to_panel(*p_far)
        for t_seg in np.linspace(0.15, 1.0, 12):
            if int(round(t_seg * 12)) % 2 == 1:
                continue
            xa = int(round(hx + t_seg * (p_far_px[0] - hx)))
            ya = int(round(hy + t_seg * (p_far_px[1] - hy)))
            xb = int(round(hx + min(1.0, t_seg + 0.05) * (p_far_px[0] - hx)))
            yb = int(round(hy + min(1.0, t_seg + 0.05) * (p_far_px[1] - hy)))
            cv2.line(panel, (xa, ya), (xb, yb), (120, 200, 145), 1, cv2.LINE_AA)

        # Cone outer rim & pole center circles
        r_cone_px = max(4, int(round(self.cal.r_cone_bot_cm * self.scale)))
        r_pole_px = max(2, int(round(0.5 * self.scale)))
        cv2.circle(panel, (hx, hy), r_cone_px, (185, 190, 205), 1, cv2.LINE_AA)
        cv2.circle(panel, (hx, hy), r_pole_px, (220, 225, 235), -1, cv2.LINE_AA)

        # Axis labels (origin 0,0 at lower-left)
        cv2.putText(panel, "0", (x0 - 14, y0 + ap + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1, cv2.LINE_AA)
        cv2.putText(panel, "81.3 cm", (x0 + ap - 36, y0 + ap + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1, cv2.LINE_AA)
        cv2.putText(panel, "81.3", (x0 - 34, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1, cv2.LINE_AA)
        cv2.putText(panel, "Top-Down Schematic (81.3 x 81.3 cm)", (x0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 235, 245), 1, cv2.LINE_AA)

        # Depth colorbar on right side (z_cm from 0 at bottom to 46.0 cm at top)
        cb_x0 = x0 + ap + 26
        cb_w = 16
        cb_y0 = y0
        cb_h = ap
        for py in range(cb_h):
            frac = 1.0 - float(py) / max(cb_h - 1, 1)
            z_val = frac * Z_POLE_TOP_CM
            col = depth_to_bgr(z_val)
            cv2.line(panel, (cb_x0, cb_y0 + py), (cb_x0 + cb_w, cb_y0 + py), col, 1)
        cv2.rectangle(panel, (cb_x0, cb_y0), (cb_x0 + cb_w, cb_y0 + cb_h), (190, 195, 205), 1)
        cv2.putText(panel, "z (cm)", (cb_x0 - 6, cb_y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 220, 230), 1, cv2.LINE_AA)
        for z_tick, lbl in ((0.0, "0 Surf"), (Z_CONE_TOP_CM, "7.3 Cone"), (25.0, "25"), (Z_POLE_TOP_CM, "46 Top")):
            ty = int(round(cb_y0 + (1.0 - z_tick / Z_POLE_TOP_CM) * cb_h))
            cv2.line(panel, (cb_x0 + cb_w, ty), (cb_x0 + cb_w + 4, ty), (200, 205, 215), 1)
            cv2.putText(panel, lbl, (cb_x0 + cb_w + 6, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 205, 215), 1, cv2.LINE_AA)

        self.cb_x0 = cb_x0
        self.cb_y0 = cb_y0
        self.cb_h = cb_h
        return panel

    def render_pair(
        self,
        raw_frame: np.ndarray,
        t: int,
        df_arrays: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Render one side-by-side frame (raw+HUD left, distortion-corrected schematic right)."""
        left_top = raw_frame.copy()
        panel = self.bg_panel.copy()

        state = str(df_arrays["state"][t])
        time_s = float(df_arrays["time_s"][t])
        x_arr = df_arrays["x_cm"]
        y_arr = df_arrays["y_cm"]
        z_arr = df_arrays["z_cm"]
        u_arr = df_arrays["u_px"]
        v_arr = df_arrays["v_px"]
        ang_arr = df_arrays["ang_sh"]
        reg = str(df_arrays["region"][t])
        zone = str(df_arrays["zone"][t])

        # Draw fading depth-colored trail (~2.5 s)
        t_min = max(0, t - self.trail_len + 1)
        for k in range(t_min + 1, t + 1):
            if str(df_arrays["state"][k]) == "absent" or str(df_arrays["state"][k - 1]) == "absent":
                continue
            if not (np.isfinite(x_arr[k]) and np.isfinite(x_arr[k - 1])):
                continue
            age = float(t - k) / float(self.trail_len)
            fade = max(0.18, 1.0 - 0.82 * age)
            col = depth_to_bgr(float(z_arr[k]))
            fcol = (int(col[0] * fade), int(col[1] * fade), int(col[2] * fade))
            p0 = self.world_to_panel(float(x_arr[k - 1]), float(y_arr[k - 1]))
            p1 = self.world_to_panel(float(x_arr[k]), float(y_arr[k]))
            cv2.line(panel, p0, p1, fcol, 2, cv2.LINE_AA)

        if state != "absent" and np.isfinite(x_arr[t]) and np.isfinite(z_arr[t]):
            cur_z = float(z_arr[t])
            m_col = depth_to_bgr(cur_z)
            # Raw overlay circle
            if np.isfinite(u_arr[t]) and np.isfinite(v_arr[t]):
                uv = (int(round(u_arr[t])), int(round(v_arr[t])))
                cv2.circle(left_top, uv, 9, m_col, 2, cv2.LINE_AA)
                cv2.circle(left_top, uv, 2, (255, 255, 255), -1)

            # Schematic target marker
            px, py = self.world_to_panel(float(x_arr[t]), float(y_arr[t]))
            cv2.circle(panel, (px, py), 7, m_col, -1, cv2.LINE_AA)
            cv2.circle(panel, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)

            # Colorbar pointer arrow
            zy = int(round(self.cb_y0 + (1.0 - float(np.clip(cur_z, 0.0, Z_POLE_TOP_CM)) / Z_POLE_TOP_CM) * self.cb_h))
            cv2.polylines(
                panel,
                [np.array([[self.cb_x0 - 2, zy], [self.cb_x0 - 8, zy - 4], [self.cb_x0 - 8, zy + 4]], dtype=np.int32)],
                True,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Left HUD below raw video (88 px height -> total 480 px)
        hud_h = self.ph - left_top.shape[0]
        if hud_h > 0:
            hud = np.full((hud_h, left_top.shape[1], 3), 20, dtype=np.uint8)
            line1 = f"f={t:4d}  t={time_s:6.2f}s  state={state.upper()}  shallow={self.cal.shallow_quadrant}"
            if state != "absent" and np.isfinite(x_arr[t]):
                line2 = (
                    f"pos=({x_arr[t]:5.1f}, {y_arr[t]:5.1f}) cm  z={z_arr[t]:5.1f} cm  "
                    f"ang_sh={ang_arr[t]:+6.1f} deg  zone={zone}"
                )
            else:
                line2 = "pos=(  ---,   ---) cm  z=  --- cm  ang_sh=   --- deg  zone=absent"
            cv2.putText(hud, line1, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 235, 245), 1, cv2.LINE_AA)
            cv2.putText(hud, line2, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 230, 175) if state != "absent" else (160, 165, 175), 1, cv2.LINE_AA)
            left_col = np.vstack([left_top, hud])
        else:
            left_col = cv2.resize(left_top, (left_top.shape[1], self.ph))

        # Bottom summary on schematic panel
        if state != "absent" and np.isfinite(ang_arr[t]):
            s_txt = f"Region: {reg.upper()} | Zone: {zone.upper()} | Angle->Shallow: {ang_arr[t]:+.1f} deg"
            s_col = (225, 230, 240)
        else:
            s_txt = "Mouse absent (pre-placement / post-pickup)"
            s_col = (155, 160, 170)
        cv2.putText(panel, s_txt, (16, self.ph - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, s_col, 1, cv2.LINE_AA)

        return np.hstack([left_col, panel])


def save_spotcheck_16(
    video_path: Path,
    renderer: PoleSchematicRenderer,
    df_arrays: Dict[str, np.ndarray],
    audit: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save a 4x4 grid of 16 diverse dual-panel verification frames."""
    n = len(df_arrays["state"])
    state = df_arrays["state"]
    region = df_arrays["region"]
    ts = int(audit["t_start"])
    te = int(audit["t_end"])

    picks: List[Tuple[int, str]] = []
    seen: set[int] = set()

    def _add(f: int, label: str) -> None:
        fc = max(0, min(n - 1, int(f)))
        if fc not in seen and len(picks) < 16:
            picks.append((fc, f"{label}_f{fc}"))
            seen.add(fc)

    # 1. Pre-placement absent & glare-distractor check
    if ts > 5:
        _add(0, "pre_abs")
        _add(max(1, ts - 20), "pre_glare")
    # 2. Entry on pole
    _add(ts, "start")
    _add(min(te, ts + 10), "pole_hi")

    # 3. Pole mid / lower & occluded frames
    pole_idx = np.where(region == "pole")[0]
    if pole_idx.size > 0:
        _add(pole_idx[len(pole_idx) // 2], "pole_mid")
        _add(pole_idx[-1], "pole_end")

    occ_idx = np.where(state == "occluded")[0]
    for oi in occ_idx[:2]:
        _add(int(oi), "occluded")

    # 4. Cone entry / mid / exit
    cone_idx = np.where(region == "cone")[0]
    if cone_idx.size > 0:
        _add(cone_idx[0], "cone_in")
        _add(cone_idx[len(cone_idx) // 2], "cone_mid")
        _add(cone_idx[-1], "cone_out")

    # 5. Surface & post-pickup absent
    surf_idx = np.where(region == "surface")[0]
    if surf_idx.size > 0:
        _add(surf_idx[0], "surf_in")
        _add(surf_idx[len(surf_idx) // 2], "surf_mid")
        _add(surf_idx[-1], "surf_end")

    if te < n - 3:
        _add(min(n - 1, te + 8), "post_pick")
        _add(n - 1, "post_end")

    # 6. Top frame-to-frame 3D jumps
    for jf in audit["top_jump_idx"]:
        _add(int(jf), "top_jump")

    # 7. Fill remaining slots across active trial
    for f in np.linspace(ts, te, 16, dtype=int):
        _add(int(f), "sample")
    for f in np.linspace(0, n - 1, 16, dtype=int):
        _add(int(f), "pad")

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    for fidx, label in picks[:16]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((renderer.cal.height, renderer.cal.width, 3), dtype=np.uint8)
        comp = renderer.render_pair(frame, fidx, df_arrays)
        tile = cv2.resize(comp, (608, 240))
        cv2.putText(tile, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()

    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))
    print(f"[QC] Saved 16-panel spotcheck -> {out_path}")


def save_trace_qc(
    df: pd.DataFrame, cal: CalibrationData, out_path: Path, tag: str
) -> None:
    """Save 4-panel QC figure: z(t), angle(t), |angle| vs z (Boone et al. style), and polar distribution."""
    t_s = df["time_s"].to_numpy(dtype=np.float64)
    z = df["z_cm"].to_numpy(dtype=np.float64)
    ang = df["angle_to_shallow_deg"].to_numpy(dtype=np.float64)
    abs_ang = df["abs_angle_to_shallow_deg"].to_numpy(dtype=np.float64)
    state = df["tracking_state"].to_numpy()
    region = df["region"].to_numpy()

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.32, wspace=0.25)

    ax_z = fig.add_subplot(gs[0, :])
    ax_ang = fig.add_subplot(gs[1, 0])
    ax_desc = fig.add_subplot(gs[1, 1])

    # Panel 1: z_cm over time
    ax_z.axhspan(0.0, Z_CONE_TOP_CM, color="gold", alpha=0.18, label=f"Cone (0–{Z_CONE_TOP_CM:.1f} cm)")
    act = state != "absent"
    ax_z.plot(t_s[act], z[act], color="navy", lw=1.6, label="z_cm (from surface)")
    occ = state == "occluded"
    if occ.any():
        ax_z.scatter(t_s[occ], z[occ], color="crimson", s=16, zorder=5, label="occluded (interp)")
    ax_z.set_ylabel("Height from Surface (cm)")
    ax_z.set_xlabel("Time (s)")
    ax_z.set_title(f"{tag} | Height & Angle to Shallow ({cal.shallow_quadrant}) vs Depth")
    ax_z.set_ylim(-2.0, Z_POLE_TOP_CM + 4.0)
    ax_z.set_xlim(0.0, max(t_s[-1], 1.0))
    ax_z.grid(True, alpha=0.25)
    ax_z.legend(loc="upper right", ncol=3, fontsize=9)

    # Panel 2: angle_to_shallow_deg over time
    ax_ang.axhspan(-45.0, 45.0, color="mediumseagreen", alpha=0.18, label="Shallow quadrant (±45°)")
    ax_ang.axhline(0.0, color="darkgreen", ls="--", lw=1.0)
    ax_ang.plot(t_s[act], ang[act], color="teal", lw=1.5)
    ax_ang.set_ylim(-185.0, 185.0)
    ax_ang.set_xlim(max(0.0, float(t_s[act][0]) - 0.5) if act.any() else 0.0, max(t_s[-1], 1.0))
    ax_ang.set_ylabel("Angle to Shallow Center (deg)")
    ax_ang.set_xlabel("Time (s)")
    ax_ang.grid(True, alpha=0.25)
    ax_ang.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Boone et al. style |angle_to_shallow| vs z_cm
    ax_desc.axvspan(0.0, 45.0, color="mediumseagreen", alpha=0.18, label="Shallow quadrant (≤45°)")
    ax_desc.axvline(90.0, color="gray", ls=":", lw=1.0, label="Uniform random mean (90°)")
    ax_desc.axhspan(0.0, Z_CONE_TOP_CM, color="gold", alpha=0.15)
    for reg_name, col, mk in (("pole", "royalblue", "o"), ("cone", "darkorange", "s"), ("surface", "forestgreen", "^")):
        rm = region == reg_name
        if rm.any():
            ax_desc.scatter(abs_ang[rm], z[rm], c=col, marker=mk, s=22, alpha=0.75, label=reg_name)
    ax_desc.set_xlim(-5.0, 185.0)
    ax_desc.set_ylim(-2.0, Z_POLE_TOP_CM + 4.0)
    ax_desc.set_xlabel("|Angle to Shallow Center| (deg)")
    ax_desc.set_ylabel("Height from Surface (cm)")
    ax_desc.grid(True, alpha=0.25)
    ax_desc.legend(loc="upper right", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[QC] Saved trace QC -> {out_path}")


def render_tracked_video(
    video_path: Path,
    out_video_path: Path,
    renderer: PoleSchematicRenderer,
    df_arrays: Dict[str, np.ndarray],
    fps: float,
    tag: str,
) -> None:
    """Pass 2: render full side-by-side tracked MP4 and verify output frame integrity."""
    n = len(df_arrays["state"])
    out_w = renderer.cal.width + renderer.pw
    out_h = renderer.ph
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create VideoWriter at {out_video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Failed to reopen video for rendering: {video_path}")

    t0 = time.perf_counter()
    written = 0
    try:
        for t in range(n):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            comp = renderer.render_pair(frame, t, df_arrays)
            writer.write(comp)
            written += 1
    finally:
        cap.release()
        writer.release()

    if written != n:
        raise AssertionError(f"[{tag}] Rendered {written} frames != expected {n}")

    vcap = cv2.VideoCapture(str(out_video_path))
    if not vcap.isOpened():
        raise RuntimeError(f"Could not reopen rendered video: {out_video_path}")
    aw = int(round(vcap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    ah = int(round(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    acnt = int(round(vcap.get(cv2.CAP_PROP_FRAME_COUNT)))
    ok0, _ = vcap.read()
    vcap.set(cv2.CAP_PROP_POS_FRAMES, max(0, acnt - 1))
    ok_last, _ = vcap.read()
    vcap.release()

    if (aw, ah) != (out_w, out_h) or acnt != n or not ok0 or not ok_last:
        raise AssertionError(
            f"[{tag}] Rendered video verification failed: {aw}x{ah} (exp {out_w}x{out_h}), count={acnt} (exp {n})"
        )
    dt = max(time.perf_counter() - t0, 1e-6)
    size_mb = out_video_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Render] {out_video_path.name}: {acnt} frames, {aw}x{ah} @ {fps:.2f} fps ({size_mb:.1f} MB in {dt:.1f}s)")


# =============================================================================
# Step 6: Per-Video Orchestration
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
    cache_root: Path,
    mp4_path: Path,
    csv_path: Path,
    cal: CalibrationData,
    bg: np.ndarray,
    df: pd.DataFrame,
    df_arrays: Dict[str, np.ndarray],
    renderer: PoleSchematicRenderer,
    cal_png: Path,
    spot_png: Path,
    trace_png: Path,
    fc: Optional[FrameCandidates],
    inspect_spec: str,
) -> Path:
    """Export sequential pipeline stage visualizations and <stem>_stages.json manifest."""
    stem = video_path.stem
    st_dir = cache_root / f"{stem}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)
    bg_g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)

    n = len(df)
    state_arr = df["tracking_state"].astype(str).to_numpy()
    reg_arr = df["region"].astype(str).to_numpy()
    z_arr = df["z_cm"].to_numpy(dtype=np.float64)
    x_arr = df["x_cm"].to_numpy(dtype=np.float64)
    y_arr = df["y_cm"].to_numpy(dtype=np.float64)
    ang_arr = df["angle_to_shallow_deg"].to_numpy(dtype=np.float64)
    zone_arr = df["zone"].astype(str).to_numpy()

    auto_cands: List[int] = []
    abs_idx = np.where(state_arr == "absent")[0]
    if len(abs_idx) > 0:
        auto_cands.append(int(abs_idx[len(abs_idx) // 3]))
    for rname in ("pole", "cone", "surface"):
        r_idx = np.where((reg_arr == rname) & (state_arr != "absent"))[0]
        if len(r_idx) > 0:
            auto_cands.append(int(r_idx[0]))
            auto_cands.append(int(r_idx[len(r_idx) // 2]))
    for zname in ("shallow", "deep"):
        z_idx = np.where((zone_arr == zname) & (state_arr != "absent"))[0]
        if len(z_idx) > 0:
            auto_cands.append(int(z_idx[len(z_idx) // 2]))
    dx_v = np.diff(x_arr, prepend=x_arr[0])
    dy_v = np.diff(y_arr, prepend=y_arr[0])
    step_v = np.hypot(dx_v, dy_v)
    step_v[~np.isfinite(step_v)] = -1.0
    if float(step_v.max()) > 0:
        auto_cands.append(int(np.argmax(step_v)))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    # Session stage: clean background + masks
    clean_vis = bg.copy()
    ov_bg = clean_vis.copy()
    ov_bg[cal.glare_mask > 0] = (0, 0, 220)
    clean_vis = cv2.addWeighted(ov_bg, 0.35, clean_vis, 0.65, 0.0)
    c_surf, _ = cv2.findContours(cal.valid_surface_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_pole, _ = cv2.findContours(cal.pole_corridor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(clean_vis, c_surf, -1, (60, 220, 120), 2)
    cv2.drawContours(clean_vis, c_pole, -1, (240, 220, 40), 2)
    clean_path = st_dir / "clean_background.png"
    cv2.imwrite(str(clean_path), _stage_banner(clean_vis, "3. Clean Background & Glare/Corridor Masks", f"green=surface, cyan=pole_corridor, red=glare_mask ({int((cal.glare_mask > 0).sum())} px)"))

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "fg_distractor_mask": {},
        "candidates_2d": {},
        "manifold_3d_viterbi": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {
        "raw_input": {},
        "fg_distractor_mask": {},
        "candidates_2d": {},
        "manifold_3d_viterbi": {},
    }

    glare_b = cal.glare_mask > 0
    valid_track = cal.valid_track_mask
    ax0, ax1, ay0, ay1 = cal.active_box
    c_trk, _ = cv2.findContours(valid_track.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cap = cv2.VideoCapture(str(video_path))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fk = str(t)
            st_lbl = state_arr[t]
            reg_lbl = reg_arr[t]

            # 1. Raw input
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(frame, f"1. Raw Input Frame | f={t}", f"t={t/cal.fps:.2f}s | state={st_lbl} | region={reg_lbl} | zone={zone_arr[t]}"))
            stage_imgs["raw_input"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(float(df_arrays["time_s"][t]), 3), "state": st_lbl}

            # 4. Foreground & distractor mask
            b = frame[:, :, 0].astype(np.int16)
            g = frame[:, :, 1].astype(np.int16)
            r = frame[:, :, 2].astype(np.int16)
            blue_raw = (((b - r) > 25) & ((b - g) > 10) & (b > 65)).astype(np.uint8)
            blue_clean = cv2.morphologyEx(blue_raw, cv2.MORPH_OPEN, K_3)
            fg = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            dd = np.clip(bg_g - fg, 0.0, 255.0)
            dd_masked = np.where(valid_track & (~(blue_clean > 0)), dd, 0.0)
            heat = cv2.applyColorMap(np.clip(dd_masked * 2.2, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            fg_vis = cv2.addWeighted(frame, 0.42, heat, 0.58, 0.0)
            fg_vis[glare_b] = (fg_vis[glare_b] * 0.55 + np.array([0, 0, 120])).astype(np.uint8)
            cv2.drawContours(fg_vis, c_trk, -1, (0, 230, 140), 1)
            fg_p = st_dir / f"fg_distractor_mask_s{t:06d}.png"
            n_blue = int(blue_clean.sum())
            cv2.imwrite(str(fg_p), _stage_banner(fg_vis, f"4. Foreground & Distractor Mask | f={t}", f"blue_glove_px={n_blue} | max_dark_diff={float(dd_masked.max()):.1f}"))
            stage_imgs["fg_distractor_mask"][fk] = f"{stem}_stages/{fg_p.name}"
            stage_metrics["fg_distractor_mask"][fk] = {"blue_glove_px": n_blue, "max_dark_diff": round(float(dd_masked.max()), 1)}

            # 5. 2D Candidates
            cand_vis = frame.copy()
            n_c = 0
            best_pdist = None
            if fc is not None and t < fc.n_frames:
                n_c = int(fc.cand_count[t])
                for k in range(n_c):
                    cu, cv_p = float(fc.cand_u[t, k]), float(fc.cand_v[t, k])
                    if not (np.isfinite(cu) and np.isfinite(cv_p)):
                        continue
                    in_gl = bool(fc.cand_in_glare[t, k])
                    n_arm = bool(fc.cand_near_arm[t, k])
                    col = (0, 80, 255) if (in_gl or n_arm) else ((0, 255, 140) if k == 0 else (0, 220, 255))
                    pt = (int(round(cu)), int(round(cv_p)))
                    cv2.circle(cand_vis, pt, 10 if k == 0 else 7, col, 2, cv2.LINE_AA)
                    cv2.putText(cand_vis, f"C{k}(a={int(fc.cand_area[t, k])})", (pt[0] + 10, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
                if n_c > 0:
                    best_pdist = round(float(fc.cand_pole_dist[t, 0]), 1)
            else:
                seed = (dd > 46.0) & (fg < 90.0) & valid_track & (~(blue_clean > 0))
                bridged = (cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, K_11_ELL) > 0) & (fg < 84.0) & valid_track
                nl, _, stats, cents = cv2.connectedComponentsWithStats(bridged.astype(np.uint8), connectivity=8)
                for ci in range(1, nl):
                    area = int(stats[ci, cv2.CC_STAT_AREA])
                    if 18 <= area <= 950:
                        n_c += 1
                        pt = (int(round(cents[ci, 0])), int(round(cents[ci, 1])))
                        cv2.circle(cand_vis, pt, 8, (0, 230, 180), 2, cv2.LINE_AA)
                        cv2.putText(cand_vis, f"a={area}", (pt[0] + 8, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 230, 180), 1, cv2.LINE_AA)
            c2_p = st_dir / f"candidates_2d_s{t:06d}.png"
            cv2.imwrite(str(c2_p), _stage_banner(cand_vis, f"5. 2D Dark-Mouse Candidates | f={t}", f"candidates={n_c} | best_pole_dist={best_pdist}px"))
            stage_imgs["candidates_2d"][fk] = f"{stem}_stages/{c2_p.name}"
            stage_metrics["candidates_2d"][fk] = {"cand_count": n_c, "best_pole_dist_px": best_pdist}

            # 6. 3D Manifold Viterbi output
            out_vis = renderer.render_pair(frame, t, df_arrays)
            v_p = st_dir / f"manifold_3d_viterbi_s{t:06d}.png"
            cv2.imwrite(str(v_p), _stage_banner(out_vis, f"6. 3D Manifold Viterbi Output | f={t}", f"region={reg_lbl} | zone={zone_arr[t]} | z={z_arr[t]:.1f}cm | ang_sh={ang_arr[t]:+.1f}deg"))
            stage_imgs["manifold_3d_viterbi"][fk] = f"{stem}_stages/{v_p.name}"
            stage_metrics["manifold_3d_viterbi"][fk] = {
                "x_cm": None if not np.isfinite(x_arr[t]) else round(float(x_arr[t]), 2),
                "y_cm": None if not np.isfinite(y_arr[t]) else round(float(y_arr[t]), 2),
                "z_cm": None if not np.isfinite(z_arr[t]) else round(float(z_arr[t]), 2),
                "region": reg_lbl,
                "zone": zone_arr[t],
                "tracking_state": st_lbl,
            }
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "pole_descent",
        "script": str(Path(__file__).resolve()),
        "video": str(video_path.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw Input Frame", "category": "input_sync", "description": "Source overhead RGB frame before calibration or masking.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "checkerboard_3d_cal", "title": "3D Checkerboard Calibration", "category": "calibration", "description": "3D camera pose, cone rim, pole axis, and shallow quadrant lattice fit.", "scope": "session", "image": cal_png.name, "metrics": {"cb_rmse_px": round(float(cal.rmse_px if hasattr(cal, "rmse_px") else cal.cb_rmse_px), 3), "n_cb_corners": int(cal.n_cb_corners), "shallow_quadrant": str(cal.shallow_quadrant)}},
            {"id": "clean_background", "title": "Clean Background & Masks", "category": "background", "description": "Stationary background reference with static specular glare, surface, and pole corridor masks.", "scope": "session", "image": f"{stem}_stages/{clean_path.name}", "metrics": {"glare_px": int((cal.glare_mask > 0).sum())}},
            {"id": "fg_distractor_mask", "title": "Foreground & Distractor Mask", "category": "detection", "description": "Floor-valid foreground difference heatmap with blue-glove and specular-glare exclusion.", "scope": "frame", "images": stage_imgs["fg_distractor_mask"], "metrics": stage_metrics["fg_distractor_mask"]},
            {"id": "candidates_2d", "title": "2D Candidates", "category": "detection", "description": "Checkerboard-bridged dark mouse components scored against pole proximity, glare, and arms.", "scope": "frame", "images": stage_imgs["candidates_2d"], "metrics": stage_metrics["candidates_2d"]},
            {"id": "manifold_3d_viterbi", "title": "3D Manifold Viterbi", "category": "temporal", "description": "Dynamic-programming 3D pole/cone/floor manifold projection and rectified schematic overlay.", "scope": "frame", "images": stage_imgs["manifold_3d_viterbi"], "metrics": stage_metrics["manifold_3d_viterbi"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "16-panel stratified QC grid across pole, cone, surface, and transitions.", "scope": "session", "image": spot_png.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Session depth, angle-to-shallow, and state timeline.", "scope": "session", "image": trace_png.name},
        ],
    }
    manifest_path = cache_root / f"{stem}_stages.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[{tag if 'tag' in locals() else stem}] Saved stage bundle -> {manifest_path} ({len(manifest['stages'])} stages, {len(sel_frames)} frames)")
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
    """Calibrate, track, export CSV/QC images, and render verification MP4 for one video."""
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_root = output_dir.expanduser().resolve() if output_dir is not None else video_path.parent
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root = cache_dir.expanduser().resolve() if cache_dir is not None else (out_root / "_tracking_cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    tag = f"{video_path.parent.name}/{stem}"
    csv_path = out_root / f"{stem}_tracked.csv"
    mp4_path = out_root / f"{stem}_tracked.mp4"
    cal_png = cache_root / f"{stem}_cal_overlay.png"
    spot_png = cache_root / f"{stem}_spotcheck.png"
    trace_png = cache_root / f"{stem}_trace_qc.png"
    stages_json = cache_root / f"{stem}_stages.json"

    if skip_existing and not calibrate_only:
        csv_ok = csv_path.is_file()
        mp4_ok = no_video or mp4_path.is_file()
        st_ok = (inspect_stages is None) or stages_json.is_file()
        if csv_ok and mp4_ok and st_ok:
            print(f"[{tag}] Outputs already exist; skipping (--skip-existing).")
            return tag

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    print(f"[{tag}] Input: {width}x{height} @ {fps:.3f} fps, {n_frames} frames")

    bg, active_box, glare_mask = extract_clean_background(video_path, n_frames)
    cal = calibrate_3d_scene(video_path, bg, active_box, glare_mask, width, height, fps, n_frames)
    save_cal_overlay(bg, cal, cal_png, tag)

    if calibrate_only:
        return tag

    fc: Optional[FrameCandidates] = None
    if from_csv:
        if not csv_path.is_file():
            raise FileNotFoundError(f"--from-csv requested, but CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if len(df) != n_frames:
            raise AssertionError(f"CSV row count {len(df)} != video frame count {n_frames}")
    else:
        fc = extract_frame_candidates(video_path, bg, cal)
        active, is_visible, is_occluded, u_arr, v_arr, pdark_arr, area_arr = solve_2d_trial_viterbi(fc, cal)
        x_cm, y_cm, z_cm, region = solve_3d_manifold_viterbi(active, u_arr, v_arr, pdark_arr, area_arr, cal)
        df = build_trajectory_dataframe(cal, active, is_visible, is_occluded, u_arr, v_arr, x_cm, y_cm, z_cm, region)
        df.to_csv(csv_path, index=False)
        print(f"[CSV] Wrote {len(df)} rows -> {csv_path}")

    df_arrays = {
        "time_s": df["time_s"].to_numpy(dtype=np.float64),
        "x_cm": df["x_cm"].to_numpy(dtype=np.float64),
        "y_cm": df["y_cm"].to_numpy(dtype=np.float64),
        "z_cm": df["z_cm"].to_numpy(dtype=np.float64),
        "ang_sh": df["angle_to_shallow_deg"].to_numpy(dtype=np.float64),
        "u_px": df["u_px"].to_numpy(dtype=np.float64),
        "v_px": df["v_px"].to_numpy(dtype=np.float64),
        "region": df["region"].to_numpy(dtype=object),
        "zone": df["zone"].to_numpy(dtype=object),
        "state": df["tracking_state"].to_numpy(dtype=object),
    }

    audit = run_audit(df, cal, tag)
    renderer = PoleSchematicRenderer(cal, panel_w=520, panel_h=max(480, height + 88))
    save_trace_qc(df, cal, trace_png, tag)
    save_spotcheck_16(video_path, renderer, df_arrays, audit, spot_png)

    if not no_video:
        render_tracked_video(video_path, mp4_path, renderer, df_arrays, fps, tag)

    if inspect_stages is not None:
        export_stage_bundle(
            video_path=video_path,
            cache_root=cache_root,
            mp4_path=mp4_path,
            csv_path=csv_path,
            cal=cal,
            bg=bg,
            df=df,
            df_arrays=df_arrays,
            renderer=renderer,
            cal_png=cal_png,
            spot_png=spot_png,
            trace_png=trace_png,
            fc=fc,
            inspect_spec=inspect_stages,
        )

    return tag


# =============================================================================
# Step 7: CLI & Cross-Platform Tkinter GUI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated standalone 3D pole-descent visual cliff mouse tracker & QC pipeline."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[],
        help="Input video file(s) or folder(s). Opens the GUI video selector when omitted.",
    )
    parser.add_argument("--gui", action="store_true", help="Open the graphical video selector and tracker UI.")
    parser.add_argument("--no-gui", action="store_true", help="Disable automatic GUI launch when no inputs are provided.")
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


class PoleDescentTrackerGUI:
    """Tkinter/ttk GUI for selecting pole-descent videos, configuring options, and running tracking."""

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
        self.status_var = tk.StringVar(value="Ready — select pole-descent video(s) or a folder.")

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

        in_frame = ttk.LabelFrame(main_frame, text="Input Pole-Descent Videos", padding=8)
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

        self.btn_run = ttk.Button(ctrl_bar, text="Run Pole Descent Tracking", command=self.start_run)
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
            title="Select Pole-Descent Video(s)",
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
    """Launch the interactive Tkinter GUI for pole-descent tracking."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("Pole Descent Visual Cliff Tracker")
    root.geometry("780x650")
    root.minsize(640, 520)

    app = PoleDescentTrackerGUI(root, initial_args=initial_args)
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
