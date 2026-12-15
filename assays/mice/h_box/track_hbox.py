"""
H-Box Arena Mouse Tracking, Distortion Correction, Schematic Movie & CSV Export.

Tracks a mouse filmed from above under IR illumination (with periodic visible-light
blocks in the corridor and feeding zone) through an H-Box arena:
  - Refuge (left):        X in [0, 20] cm,  Y in [0, 20] cm  (20 x 20 cm)
  - Corridor (middle):    X in [20, 55] cm, Y in [7.5, 12.5] cm (35 x 5 cm)
  - Feeding zone (right): X in [55, 70] cm, Y in [2.5, 17.5] cm (15 x 15 cm)
  - Height throughout:    Z = 35 cm
  - Origin (0, 0):        lower-left corner of the refuge floor.

Usage examples:
  python track_hbox.py                                  # opens GUI video selector
  python track_hbox.py --gui                            # explicitly opens GUI
  python track_hbox.py path/to/video.avi
  python track_hbox.py path/to/video_folder --workers 2
  python track_hbox.py path/to/video_folder --no-video --skip-existing
  python track_hbox.py --verify-cal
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
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import medfilt, savgol_filter


# =============================================================================
# Constants & Geometry
# =============================================================================

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}

FRAME_W = 1000
FRAME_H = 300
DEFAULT_FPS = 30.0
MOUSE_CENTROID_Z_CM = 1.5

# World dimensions (cm)
REF_X0, REF_X1 = 0.0, 20.0
REF_Y0, REF_Y1 = 0.0, 20.0
COR_X0, COR_X1 = 20.0, 55.0
COR_Y0, COR_Y1 = 7.5, 12.5
FZ_X0, FZ_X1 = 55.0, 70.0
FZ_Y0, FZ_Y1 = 2.5, 17.5
WALL_H = 35.0

# State IDs in Viterbi trellis
K_MAX = 5
ST_OCC_REF_RIGHT = K_MAX + 0
ST_OCC_FZ_TOP = K_MAX + 1
ST_OCC_FZ_BOT = K_MAX + 2
ST_OCC_INTERF = K_MAX + 3
ST_OCC_BRIEF = K_MAX + 4
N_STATES = K_MAX + 5

OCC_ANCHORS = {
    ST_OCC_REF_RIGHT: (17.5, 10.0),
    ST_OCC_FZ_TOP: (60.5, 15.0),
    ST_OCC_FZ_BOT: (60.5, 5.0),
}

# Occlusion boundary proximity bitflags
EDGE_REF_RIGHT = 1
EDGE_FZ_TOP = 2
EDGE_FZ_BOT = 4


@dataclass
class ArenaCalibration:
    """3D pinhole + radial distortion camera calibration and shifted ROIs."""

    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    R: np.ndarray
    cam_pos: np.ndarray
    rmse_px: float
    shift_xy: Tuple[float, float]
    lut_xy: np.ndarray            # (300, 1000, 2) float32 world (x, y) at Z=1.5 cm
    valid_floor_mask: np.ndarray  # (300, 1000) bool
    zone_map: np.ndarray          # (300, 1000) uint8 (1=refuge, 2=corridor, 3=fz)
    near_occ_map: np.ndarray      # (300, 1000) uint8 bitflags
    floor_roi: Tuple[int, int, int, int]       # (y0, y1, x0, x1)
    fz_light_roi: Tuple[int, int, int, int]    # (y0, y1, x0, x1)
    table_top_roi: Tuple[int, int, int, int]   # (y0, y1, x0, x1)
    table_bot_roi: Tuple[int, int, int, int]   # (y0, y1, x0, x1)
    fz_gain_roi: Tuple[int, int, int, int]     # (y0, y1, x0, x1)
    interf_slices: Dict[str, List[Tuple[int, int, int, int]]]
    pose_rot_deg: float = 0.0
    align_rmse_px: float = 0.0


@dataclass
class LightModel:
    """Per-session adaptive visible-light classification thresholds."""

    fz_thr: float
    warm_thr: float
    out_max: float
    sat_fz_thr: float = 242.0
    sat_warm_thr: float = 2.0
    has_light: bool = False
    dark_fz_med: float = 110.0
    light_fz_med: float = 215.0


# =============================================================================
# Geometry & Calibration Helpers
# =============================================================================

def _shift_box(
    y0: int, y1: int, x0: int, x1: int, dx: int, dy: int
) -> Tuple[int, int, int, int]:
    """Shift an image box (y0, y1, x0, x1) by (dx, dy), clamped to frame bounds."""
    ny0 = max(0, min(FRAME_H - 1, y0 + dy))
    ny1 = max(ny0 + 1, min(FRAME_H, y1 + dy))
    nx0 = max(0, min(FRAME_W - 1, x0 + dx))
    nx1 = max(nx0 + 1, min(FRAME_W, x1 + dx))
    return (ny0, ny1, nx0, nx1)


def clamp_to_hbox(x: float, y: float, margin: float = 0.25) -> Tuple[float, float]:
    """Project any (x, y) point cleanly to the nearest point inside the H-Box interior."""
    x = float(np.clip(x, REF_X0 + margin, FZ_X1 - margin))
    cands = []
    # Refuge [0, 20] x [0, 20]
    xr = min(max(x, REF_X0 + margin), REF_X1 - margin)
    yr = min(max(y, REF_Y0 + margin), REF_Y1 - margin)
    cands.append(((x - xr) ** 2 + (y - yr) ** 2, xr, yr))
    # Corridor [20, 55] x [7.5, 12.5]
    xc = min(max(x, COR_X0 - margin), COR_X1 + margin)
    yc = min(max(y, COR_Y0 + margin), COR_Y1 - margin)
    cands.append(((x - xc) ** 2 + (y - yc) ** 2, xc, yc))
    # Feeding zone [55, 70] x [2.5, 17.5]
    xf = min(max(x, FZ_X0 + margin), FZ_X1 - margin)
    yf = min(max(y, FZ_Y0 + margin), FZ_Y1 - margin)
    cands.append(((x - xf) ** 2 + (y - yf) ** 2, xf, yf))

    _, bx, by = min(cands, key=lambda t: t[0])
    return float(bx), float(by)


def hbox_geodesic_dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Exact shortest path distance (cm) inside the H-Box arena polygon."""
    x1, y1 = p1
    x2, y2 = p2
    if x1 > x2:
        x1, y1, x2, y2 = x2, y2, x1, y1

    same_ref = x2 <= REF_X1 + 0.3
    same_cor = x1 >= COR_X0 - 0.3 and x2 <= COR_X1 + 0.3
    same_fz = x1 >= FZ_X0 - 0.3
    if same_ref or same_cor or same_fz:
        return math.hypot(x2 - x1, y2 - y1)

    dx = x2 - x1
    if dx > 1e-6:
        ok_d1 = True
        if x1 < COR_X0 < x2:
            yd1 = y1 + (y2 - y1) * ((COR_X0 - x1) / dx)
            ok_d1 = (COR_Y0 + 0.15 <= yd1 <= COR_Y1 - 0.15)
        ok_d2 = True
        if x1 < COR_X1 < x2:
            yd2 = y1 + (y2 - y1) * ((COR_X1 - x1) / dx)
            ok_d2 = (COR_Y0 + 0.15 <= yd2 <= COR_Y1 - 0.15)
        if ok_d1 and ok_d2:
            return math.hypot(x2 - x1, y2 - y1)

    if x1 < COR_X0 and x2 <= COR_X1 + 0.3:
        d_lo, d_hi = COR_Y0 + 0.2, COR_Y1 - 0.2
        y_line = y1 + (y2 - y1) * ((COR_X0 - x1) / max(1e-6, x2 - x1))
        yd = min(max(y_line, d_lo), d_hi)
        return math.hypot(COR_X0 - x1, yd - y1) + math.hypot(x2 - COR_X0, y2 - yd)

    if x1 >= COR_X0 - 0.3 and x2 > COR_X1:
        d_lo, d_hi = COR_Y0 + 0.2, COR_Y1 - 0.2
        y_line = y1 + (y2 - y1) * ((COR_X1 - x1) / max(1e-6, x2 - x1))
        yd = min(max(y_line, d_lo), d_hi)
        return math.hypot(COR_X1 - x1, yd - y1) + math.hypot(x2 - COR_X1, y2 - yd)

    d_lo, d_hi = COR_Y0 + 0.2, COR_Y1 - 0.2
    yd1 = min(max(y1, d_lo), d_hi)
    yd2 = min(max(y2, d_lo), d_hi)
    return (
        math.hypot(COR_X0 - x1, yd1 - y1)
        + math.hypot(COR_X1 - COR_X0, yd2 - yd1)
        + math.hypot(x2 - COR_X1, y2 - yd2)
    )


def hbox_geodesic_waypoints(
    p1: Tuple[float, float], p2: Tuple[float, float]
) -> List[Tuple[float, float]]:
    """Return ordered waypoints (cm) along shortest H-Box path from p1 to p2."""
    x1, y1 = p1
    x2, y2 = p2
    rev = False
    if x1 > x2:
        x1, y1, x2, y2 = x2, y2, x1, y1
        rev = True

    pts: List[Tuple[float, float]] = [(x1, y1)]
    dx = x2 - x1
    d_lo, d_hi = COR_Y0 + 0.4, COR_Y1 - 0.4
    if x1 < COR_X0 and x2 > COR_X0:
        yd1 = y1 + (y2 - y1) * ((COR_X0 - x1) / max(1e-6, dx))
        if not (d_lo <= yd1 <= d_hi):
            pts.append((COR_X0, min(max(yd1, d_lo), d_hi)))
    if x1 < COR_X1 and x2 > COR_X1:
        yd2 = y1 + (y2 - y1) * ((COR_X1 - x1) / max(1e-6, dx))
        if not (d_lo <= yd2 <= d_hi):
            pts.append((COR_X1, min(max(yd2, d_lo), d_hi)))
    pts.append((x2, y2))

    if rev:
        pts.reverse()
    return pts


def zone_from_xy(x: float) -> str:
    """Return zone name given world X coordinate in cm."""
    if x < COR_X0:
        return "refuge"
    if x <= COR_X1:
        return "corridor"
    return "feeding_zone"


def project_3d_points(
    cal_K: np.ndarray,
    cal_dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    pts3d: np.ndarray,
) -> np.ndarray:
    """Project (N, 3) 3D world points (cm) to (N, 2) pixel coordinates."""
    proj, _ = cv2.projectPoints(
        np.asarray(pts3d, dtype=np.float64), rvec, tvec, cal_K, cal_dist
    )
    return proj.reshape(-1, 2)


def _proj_box(
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    pts3d: Sequence[Tuple[float, float, float]],
    pad: int = 0,
) -> Tuple[int, int, int, int]:
    """Project 3D world polygon points to a clamped image bounding box (y0, y1, x0, x1)."""
    uv = project_3d_points(K, dist, rvec, tvec, np.asarray(pts3d, dtype=np.float64))
    x0 = max(0, min(FRAME_W - 2, int(math.floor(float(uv[:, 0].min()))) - pad))
    x1 = max(x0 + 1, min(FRAME_W, int(math.ceil(float(uv[:, 0].max()))) + pad))
    y0 = max(0, min(FRAME_H - 2, int(math.floor(float(uv[:, 1].min()))) - pad))
    y1 = max(y0 + 1, min(FRAME_H, int(math.ceil(float(uv[:, 1].max()))) + pad))
    return (y0, y1, x0, x1)


def calibrate_camera(
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    rvec_override: Optional[np.ndarray] = None,
    tvec_override: Optional[np.ndarray] = None,
    pose_rot_deg: float = 0.0,
    align_rmse_px: float = 0.0,
) -> ArenaCalibration:
    """Fit 3D camera model, optionally apply pixel shift and 3D pose refinement, build LUT & masks."""
    correspondences = [
        # Refuge floor (Z=0)
        ((0.0, 20.0, 0.0), (141.5, 58.0)),
        ((0.0, 0.0, 0.0), (141.5, 240.0)),
        # Refuge inner top rim (Z=35)
        ((0.0, 20.0, 35.0), (26.0, 19.0)),
        ((0.0, 0.0, 35.0), (26.0, 276.0)),
        ((20.0, 20.0, 35.0), (263.0, 8.0)),
        ((20.0, 0.0, 35.0), (265.0, 274.0)),
        # Corridor floor (Z=0)
        ((20.0, 12.5, 0.0), (318.0, 125.0)),
        ((20.0, 7.5, 0.0), (318.0, 172.0)),
        ((55.0, 12.5, 0.0), (660.0, 119.0)),
        ((55.0, 7.5, 0.0), (660.0, 167.0)),
        # Corridor inner top rim (Z=35)
        ((20.0, 12.5, 35.0), (265.0, 108.0)),
        ((20.0, 7.5, 35.0), (266.0, 177.0)),
        ((55.0, 12.5, 35.0), (757.0, 101.0)),
        ((55.0, 7.5, 35.0), (758.0, 169.0)),
        # Feeding zone inner top rim (Z=35)
        ((55.0, 17.5, 35.0), (758.0, 35.0)),
        ((55.0, 2.5, 35.0), (759.0, 230.0)),
        ((70.0, 17.5, 35.0), (915.0, 44.0)),
        ((70.0, 2.5, 35.0), (916.0, 224.0)),
        # Feeding zone floor (Z=0)
        ((55.0, 2.5, 0.0), (660.0, 210.0)),
        ((70.0, 17.5, 0.0), (794.0, 77.0)),
        ((70.0, 2.5, 0.0), (796.0, 211.0)),
    ]

    obj = np.array([c[0] for c in correspondences], dtype=np.float64)
    img = np.array([c[1] for c in correspondences], dtype=np.float64)

    rvec0, _ = cv2.Rodrigues(np.diag([1.0, -1.0, -1.0]))
    rvec0 = rvec0.ravel()
    p0 = np.array(
        [
            1075.0, 1020.0, 463.0, 160.0, -0.4, -0.3,
            rvec0[0], rvec0[1], rvec0[2], -32.0, 8.0, 110.0,
        ],
        dtype=np.float64,
    )

    def _unpack(params: np.ndarray):
        fx, fy, cx, cy, k1, k2 = params[:6]
        rvec = params[6:9]
        tvec = params[9:12]
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
        return K, dist, rvec, tvec

    def _resid(params: np.ndarray) -> np.ndarray:
        K, dist, rvec, tvec = _unpack(params)
        pred = project_3d_points(K, dist, rvec, tvec, obj)
        return (pred - img).ravel()

    res = least_squares(_resid, p0, method="lm")
    K, dist, rvec, tvec = _unpack(res.x)
    pred = project_3d_points(K, dist, rvec, tvec, obj)
    err = np.linalg.norm(pred - img, axis=1)
    rmse_px = float(np.sqrt(np.mean(err ** 2)))

    # Apply camera/crop translation shift cleanly to principal point
    K[0, 2] += float(shift_x)
    K[1, 2] += float(shift_y)
    if rvec_override is not None:
        rvec = np.asarray(rvec_override, dtype=np.float64).ravel()
    if tvec_override is not None:
        tvec = np.asarray(tvec_override, dtype=np.float64).ravel()

    R, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R.T @ tvec.reshape(3, 1)).ravel()

    # Inverse pixel -> world (x, y) LUT at Z = MOUSE_CENTROID_Z_CM
    us, vs = np.meshgrid(np.arange(FRAME_W, dtype=np.float64), np.arange(FRAME_H, dtype=np.float64))
    pts_uv = np.stack([us, vs], axis=-1).reshape(-1, 1, 2)
    norm_xy = cv2.undistortPoints(pts_uv, K, dist).reshape(-1, 2)
    dirs_cam = np.concatenate([norm_xy, np.ones((norm_xy.shape[0], 1), dtype=np.float64)], axis=1)
    dirs_w = (R.T @ dirs_cam.T).T
    s = (MOUSE_CENTROID_Z_CM - cam_pos[2]) / dirs_w[:, 2]
    pts_w = cam_pos[None, :] + s[:, None] * dirs_w
    lut_xy = pts_w[:, :2].reshape(FRAME_H, FRAME_W, 2).astype(np.float32)

    valid_mask, zone_map, near_occ_map = _build_visible_floor_mask(
        K, dist, rvec, tvec, lut_xy, shift_x=shift_x
    )
    ys, xs = np.where(valid_mask)
    floor_roi = (
        max(0, int(ys.min()) - 4),
        min(FRAME_H, int(ys.max()) + 5),
        max(0, int(xs.min()) - 4),
        min(FRAME_W, int(xs.max()) + 5),
    )

    if rvec_override is None and tvec_override is None:
        dx_i = int(round(shift_x))
        dy_i = int(round(shift_y))
        fz_light_roi = _shift_box(50, 220, 760, 910, dx_i, dy_i)
        table_top_roi = _shift_box(20, 75, 340, 480, dx_i, dy_i)
        table_bot_roi = _shift_box(205, 275, 340, 480, dx_i, dy_i)
        fz_gain_roi = _shift_box(55, 200, 825, 900, dx_i, dy_i)
        interf_slices = {
            "left": [_shift_box(25, 275, 25, 125, dx_i, dy_i)],
            "table": [
                _shift_box(20, 75, 340, 490, dx_i, dy_i),
                _shift_box(205, 280, 340, 490, dx_i, dy_i),
            ],
            "right": [_shift_box(25, 275, 920, 990, dx_i, dy_i)],
        }
    else:
        fz_light_roi = _proj_box(
            K, dist, rvec, tvec,
            [(58.0, 3.5, 25.0), (70.0, 3.5, 25.0), (70.0, 16.5, 25.0), (58.0, 16.5, 25.0)],
        )
        fz_gain_roi = _proj_box(
            K, dist, rvec, tvec,
            [(70.0, 4.0, 12.0), (70.0, 16.0, 12.0), (70.0, 16.0, 32.0), (70.0, 4.0, 32.0)],
        )
        table_top_roi = _proj_box(
            K, dist, rvec, tvec,
            [(24.0, 17.5, 0.0), (39.0, 17.5, 0.0), (39.0, 23.0, 0.0), (24.0, 23.0, 0.0)],
        )
        table_bot_roi = _proj_box(
            K, dist, rvec, tvec,
            [(24.0, -2.0, 0.0), (39.0, -2.0, 0.0), (39.0, 3.0, 0.0), (24.0, 3.0, 0.0)],
        )
        left_box = _proj_box(
            K, dist, rvec, tvec,
            [(0.0, 2.0, 5.0), (0.0, 18.0, 5.0), (0.0, 18.0, 33.0), (0.0, 2.0, 33.0)],
        )
        fz_r_rim_x = int(round(float(project_3d_points(K, dist, rvec, tvec, np.array([[70.0, 10.0, 35.0]]))[0, 0])))
        if fz_r_rim_x + 20 < FRAME_W:
            rx0 = max(0, fz_r_rim_x + 6)
            rx1 = min(FRAME_W, fz_r_rim_x + 71)
            right_boxes = [(left_box[0], left_box[1], rx0, rx1)]
        else:
            right_boxes = []
        interf_slices = {
            "left": [left_box],
            "table": [table_top_roi, table_bot_roi],
            "right": right_boxes,
        }

    return ArenaCalibration(
        K=K,
        dist=dist,
        rvec=rvec,
        tvec=tvec,
        R=R,
        cam_pos=cam_pos,
        rmse_px=rmse_px,
        shift_xy=(float(shift_x), float(shift_y)),
        lut_xy=lut_xy,
        valid_floor_mask=valid_mask,
        zone_map=zone_map,
        near_occ_map=near_occ_map,
        floor_roi=floor_roi,
        fz_light_roi=fz_light_roi,
        table_top_roi=table_top_roi,
        table_bot_roi=table_bot_roi,
        fz_gain_roi=fz_gain_roi,
        interf_slices=interf_slices,
        pose_rot_deg=float(pose_rot_deg),
        align_rmse_px=float(align_rmse_px),
    )


def _poly_pts_3d(
    corners_xy: List[Tuple[float, float]], z: float, steps_per_edge: int = 16
) -> np.ndarray:
    """Sample polygon boundary densely in 3D so radial distortion curves are preserved."""
    pts = []
    n = len(corners_xy)
    for i in range(n):
        x0, y0 = corners_xy[i]
        x1, y1 = corners_xy[(i + 1) % n]
        for t in np.linspace(0.0, 1.0, steps_per_edge, endpoint=False):
            pts.append(((1.0 - t) * x0 + t * x1, (1.0 - t) * y0 + t * y1, z))
    return np.array(pts, dtype=np.float64)


def _build_visible_floor_mask(
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    lut_xy: np.ndarray,
    shift_x: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build pixel mask of visible H-Box floor (excluding 35cm wall occlusions & reflections)."""

    def _fill_poly(corners_xy: List[Tuple[float, float]], z: float) -> np.ndarray:
        m = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
        p3 = _poly_pts_3d(corners_xy, z)
        p2 = np.round(project_3d_points(K, dist, rvec, tvec, p3)).astype(np.int32)
        cv2.fillPoly(m, [p2], 1)
        return m.astype(bool)

    us, vs = np.meshgrid(np.arange(FRAME_W, dtype=np.float64), np.arange(FRAME_H, dtype=np.float64))

    # 1. Refuge visible floor + doorway window
    ref_z3 = _fill_poly([(0, 0), (20, 0), (20, 20), (0, 20)], z=3.0)
    ys_samp = np.linspace(0.0, 20.0, 40)
    left_z0 = project_3d_points(K, dist, rvec, tvec, np.column_stack([np.zeros(40), ys_samp, np.zeros(40)]))
    u_ref_left_at_v = np.interp(np.arange(FRAME_H), left_z0[::-1, 1], left_z0[::-1, 0])
    right_z35 = project_3d_points(K, dist, rvec, tvec, np.column_stack([np.full(40, 20.0), ys_samp, np.full(40, 35.0)]))
    u_ref_right_at_v = np.interp(np.arange(FRAME_H), right_z35[::-1, 1], right_z35[::-1, 0])

    ref_vis = ref_z3 & (us >= u_ref_left_at_v[:, None] - 14.0) & (us <= u_ref_right_at_v[:, None] + 2.0)

    door_win = _fill_poly([(15.5, 7.3), (20.2, 7.3), (20.2, 12.7), (15.5, 12.7)], z=0.5)
    door_win &= (us >= u_ref_right_at_v[:, None] - 2.0)
    ref_vis = ref_vis | door_win

    # 2. Corridor visible floor (strictly clipped below upper-wall reflection)
    xs_cor = np.linspace(20.0, 55.0, 60)
    cor_top_z0 = project_3d_points(K, dist, rvec, tvec, np.column_stack([xs_cor, np.full(60, 12.5), np.zeros(60)]))
    cor_bot_z0 = project_3d_points(K, dist, rvec, tvec, np.column_stack([xs_cor, np.full(60, 7.5), np.zeros(60)]))
    v_cor_top_at_u = np.interp(np.arange(FRAME_W), cor_top_z0[:, 0], cor_top_z0[:, 1])
    v_cor_bot_at_u = np.interp(np.arange(FRAME_W), cor_bot_z0[:, 0], cor_bot_z0[:, 1])

    cor_z0 = _fill_poly([(20, 7.5), (55, 7.5), (55, 12.5), (20, 12.5)], z=0.0)
    cor_vis = cor_z0 & (vs >= v_cor_top_at_u[None, :] - 2.0) & (vs <= v_cor_bot_at_u[None, :] + 3.0)

    # 3. Feeding zone visible floor (center doorway band + right strip along FED3 wall)
    xs_fz = np.linspace(55.0, 70.0, 30)
    fz_mid_top = project_3d_points(K, dist, rvec, tvec, np.column_stack([xs_fz, np.full(30, 12.5), np.zeros(30)]))
    fz_mid_bot = project_3d_points(K, dist, rvec, tvec, np.column_stack([xs_fz, np.full(30, 7.5), np.zeros(30)]))
    v_fz_mid_top = np.interp(np.arange(FRAME_W), fz_mid_top[:, 0], fz_mid_top[:, 1])
    v_fz_mid_bot = np.interp(np.arange(FRAME_W), fz_mid_bot[:, 0], fz_mid_bot[:, 1])

    fz_center = _fill_poly([(55, 7.5), (70, 7.5), (70, 12.5), (55, 12.5)], z=1.5)
    fz_center &= (vs >= v_fz_mid_top[None, :] - 3.0) & (vs <= v_fz_mid_bot[None, :] + 3.0)

    ys_fz = np.linspace(2.5, 17.5, 40)
    fz_left_z35 = project_3d_points(K, dist, rvec, tvec, np.column_stack([np.full(40, 55.0), ys_fz, np.full(40, 35.0)]))
    fz_right_z15 = project_3d_points(K, dist, rvec, tvec, np.column_stack([np.full(40, 70.0), ys_fz, np.full(40, 1.5)]))
    u_fz_left_at_v = np.interp(np.arange(FRAME_H), fz_left_z35[::-1, 1], fz_left_z35[::-1, 0])
    u_fz_right_at_v = np.interp(np.arange(FRAME_H), fz_right_z15[::-1, 1], fz_right_z15[::-1, 0])

    fz_strip = _fill_poly([(55, 2.5), (70, 2.5), (70, 17.5), (55, 17.5)], z=3.0)
    fz_strip &= (us >= u_fz_left_at_v[:, None] - 3.0) & (us <= u_fz_right_at_v[:, None] + 6.0)

    fz_vis = (fz_center | fz_strip) & (~cor_vis)

    valid_mask = ref_vis | cor_vis | fz_vis
    zone_map = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    zone_map[ref_vis] = 1
    zone_map[cor_vis] = 2
    zone_map[fz_vis] = 3

    near_occ = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    wx = lut_xy[:, :, 0]
    wy = lut_xy[:, :, 1]
    u_door_r = float(project_3d_points(K, dist, rvec, tvec, np.array([[24.5, 10.0, 0.0]], dtype=np.float64))[0, 0])
    near_ref_r = valid_mask & (
        (us >= u_ref_right_at_v[:, None] - 28.0) & (us <= u_door_r) & (wx >= 10.5) & (wx <= 24.5)
    )
    near_fz_t = fz_vis & (wy >= 10.0) & (
        (us <= u_fz_left_at_v[:, None] + 18.0) | (vs <= v_fz_mid_top[None, :] + 12.0)
    )
    near_fz_b = fz_vis & (wy <= 10.0) & (
        (us <= u_fz_left_at_v[:, None] + 18.0) | (vs >= v_fz_mid_bot[None, :] - 12.0)
    )
    near_occ[near_ref_r] |= EDGE_REF_RIGHT
    near_occ[near_fz_t] |= EDGE_FZ_TOP
    near_occ[near_fz_b] |= EDGE_FZ_BOT

    return valid_mask, zone_map, near_occ


POSE_LANDMARKS = [
    ("ref_flr_T",  (0.0, 20.0, 0.0),   (112,  36, 68,  52), "xy"),
    ("ref_flr_B",  (0.0,  0.0, 0.0),   (112, 212, 68,  52), "xy"),
    ("ref_flr_M",  (0.0, 10.0, 0.0),   (115,  95, 64, 100), "x"),
    ("ref_rim_RT", (20.0, 20.0, 35.0), (242,   2, 54,  68), "xy"),
    ("ref_rim_RB", (20.0,  0.0, 35.0), (242, 214, 54,  68), "xy"),
    ("cor_bot_L",  (30.0,  7.5, 0.0),  (355, 152, 120, 36), "y"),
    ("cor_bot_R",  (47.0,  7.5, 0.0),  (510, 148, 120, 36), "y"),
    ("fed_flr_M",  (70.0, 10.0, 0.0),  (772,  82, 62, 126), "xy"),
    ("fz_rim_RT",  (70.0, 17.5, 35.0), (870,  24, 74,  66), "xy"),
    ("fz_rim_RM",  (70.0, 10.0, 35.0), (882,  92, 62,  84), "x"),
    ("fz_rim_RB",  (70.0,  2.5, 35.0), (870, 180, 74,  64), "xy"),
]


def _match_patch_near(
    cur_f32: np.ndarray,
    tmpl_f32: np.ndarray,
    x0: int,
    y0: int,
    dx0: float,
    dy0: float,
    rx: int = 32,
    ry: int = 32,
) -> Optional[Tuple[float, float, float, bool]]:
    """Local normalized cross-correlation template match with subpixel quadratic refinement."""
    th_p, tw_p = tmpl_f32.shape
    xa = max(0, int(round(x0 + dx0 - rx)))
    xb = min(FRAME_W, int(round(x0 + dx0 + tw_p + rx)))
    ya = max(0, int(round(y0 + dy0 - ry)))
    yb = min(FRAME_H, int(round(y0 + dy0 + th_p + ry)))
    if (xb - xa) < tw_p or (yb - ya) < th_p:
        return None
    res = cv2.matchTemplate(cur_f32[ya:yb, xa:xb], tmpl_f32, cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    px, py = int(ml[0]), int(ml[1])
    at_edge = (px == 0) or (px == res.shape[1] - 1) or (py == 0) or (py == res.shape[0] - 1)
    sx, sy = float(px), float(py)
    if 0 < px < res.shape[1] - 1:
        denom = float(res[py, px - 1] - 2.0 * res[py, px] + res[py, px + 1])
        if abs(denom) > 1e-6:
            sx += float(np.clip(0.5 * (res[py, px - 1] - res[py, px + 1]) / denom, -0.5, 0.5))
    if 0 < py < res.shape[0] - 1:
        denom = float(res[py - 1, px] - 2.0 * res[py, px] + res[py + 1, px])
        if abs(denom) > 1e-6:
            sy += float(np.clip(0.5 * (res[py - 1, px] - res[py + 1, px]) / denom, -0.5, 0.5))
    return (sx + xa - x0), (sy + ya - y0), float(mv), at_edge


def estimate_camera_shift(bg_dark: np.ndarray, ref_bg: np.ndarray) -> Tuple[float, float, float]:
    """Estimate (dx, dy, response) shift from canonical ref_bg to bg_dark via edge phase correlation with template fallback."""
    def _edge_mag(img: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        mag -= mag.mean()
        return mag

    win = cv2.createHanningWindow((FRAME_W, FRAME_H), cv2.CV_32F)
    e_ref = _edge_mag(ref_bg) * win
    e_cur = _edge_mag(bg_dark) * win
    (dx, dy), resp = cv2.phaseCorrelate(e_ref, e_cur)
    if resp >= 0.15 and abs(dx) <= 30.0 and abs(dy) <= 30.0:
        return float(dx), float(dy), float(resp)

    margin = 75
    if ref_bg.shape == (FRAME_H, FRAME_W) and bg_dark.shape == (FRAME_H, FRAME_W):
        tmpl = ref_bg[margin : FRAME_H - margin, margin : FRAME_W - margin].astype(np.float32)
        res = cv2.matchTemplate(bg_dark.astype(np.float32), tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        tdx = float(max_loc[0] - margin)
        tdy = float(max_loc[1] - margin)
        if max_val >= 0.72 and abs(tdx) <= 75.0 and abs(tdy) <= 75.0:
            return tdx, tdy, float(max_val)

    return float(dx), float(dy), float(resp)


def estimate_camera_pose(
    bg_dark: np.ndarray,
    ref_bg: np.ndarray,
    cal_ref: Optional[ArenaCalibration] = None,
) -> Optional[ArenaCalibration]:
    """Estimate per-video 3D pose + crop alignment against canonical ref_bg using 11 structural landmarks."""
    if ref_bg.shape != (FRAME_H, FRAME_W) or bg_dark.shape != (FRAME_H, FRAME_W):
        return None
    if cal_ref is None:
        cal_ref = calibrate_camera()

    ref_f = ref_bg.astype(np.float32)
    cur_f = bg_dark.astype(np.float32)

    m = 75
    res0 = cv2.matchTemplate(cur_f, ref_f[m : FRAME_H - m, m : FRAME_W - m], cv2.TM_CCOEFF_NORMED)
    _, v0, _, ml0 = cv2.minMaxLoc(res0)
    dx0, dy0 = float(ml0[0] - m), float(ml0[1] - m)
    if v0 < 0.55:
        return None

    rL = _match_patch_near(cur_f, ref_f[45:245, 115:190], 115, 45, dx0, dy0, rx=35, ry=38)
    rR = _match_patch_near(cur_f, ref_f[24:180, 870:944], 870, 24, dx0, dy0, rx=35, ry=42)
    dxL, dyL = (rL[0], rL[1]) if (rL is not None and rL[2] > 0.70 and not rL[3]) else (dx0, dy0)
    dxR, dyR = (rR[0], rR[1]) if (rR is not None and rR[2] > 0.70 and not rR[3]) else (dx0, dy0)

    l_ref_uv = {
        name: project_3d_points(cal_ref.K, cal_ref.dist, cal_ref.rvec, cal_ref.tvec, np.array([p3], dtype=np.float64))[0]
        for name, p3, _, _ in POSE_LANDMARKS
    }

    obs = []
    for name, p3, (x0, y0, w, h), mode in POSE_LANDMARKS:
        alpha = float(np.clip(((x0 + 0.5 * w) - 152.0) / (907.0 - 152.0), 0.0, 1.0))
        pdx = (1.0 - alpha) * dxL + alpha * dxR
        pdy = (1.0 - alpha) * dyL + alpha * dyR
        r = _match_patch_near(cur_f, ref_f[y0 : y0 + h, x0 : x0 + w], x0, y0, pdx, pdy, rx=32, ry=32)
        if r is not None and r[2] >= 0.70 and not r[3]:
            uv_target = l_ref_uv[name] + np.array([r[0], r[1]], dtype=np.float64)
            obs.append((name, np.array(p3, dtype=np.float64), uv_target, mode, r[2]))

    n_flr_obs = sum(1 for _, p3, _, _, _ in obs if p3[2] == 0.0)
    if len(obs) >= 5 and n_flr_obs >= 3:
        K0 = cal_ref.K.copy()
        dist0 = cal_ref.dist.copy()
        R0 = cal_ref.R.copy()
        tvec0 = cal_ref.tvec.copy()
        pts3 = np.array([o[1] for o in obs], dtype=np.float64)

        def _unpack(params: np.ndarray):
            du, dv, drx, dry, drz, dtx, dty, dtz = params
            K_p = K0.copy()
            K_p[0, 2] += du
            K_p[1, 2] += dv
            dR, _ = cv2.Rodrigues(np.array([drx, dry, drz], dtype=np.float64))
            rv, _ = cv2.Rodrigues(dR @ R0)
            tv = tvec0 + np.array([dtx, dty, dtz], dtype=np.float64)
            return K_p, rv.ravel(), tv

        def _resid(params: np.ndarray) -> np.ndarray:
            _, _, drx, dry, drz, dtx, dty, dtz = params
            K_p, rv, tv = _unpack(params)
            pred = project_3d_points(K_p, dist0, rv, tv, pts3)
            res_list: List[float] = []
            for i, (_, p3, tgt, mode, wt) in enumerate(obs):
                wf = (1.5 if p3[2] == 0.0 else 0.8) * wt
                if mode == "xy":
                    res_list.append(wf * float(pred[i, 0] - tgt[0]))
                    res_list.append(wf * float(pred[i, 1] - tgt[1]))
                elif mode == "x":
                    res_list.append(wf * float(pred[i, 0] - tgt[0]))
                elif mode == "y":
                    res_list.append(wf * float(pred[i, 1] - tgt[1]))
            res_list.extend([25.0 * drx, 25.0 * dry, 0.5 * drz, 0.50 * dtx, 0.50 * dty, 0.60 * dtz])
            return np.array(res_list, dtype=np.float64)

        p_init = np.array([dx0, dy0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        lb = np.array([-95.0, -95.0, -0.08, -0.08, -0.15, -6.0, -6.0, -6.0], dtype=np.float64)
        ub = np.array([95.0, 95.0, 0.08, 0.08, 0.15, 6.0, 6.0, 6.0], dtype=np.float64)
        sol = least_squares(_resid, p_init, bounds=(lb, ub), loss="soft_l1", f_scale=2.0)
        du, dv, _, _, drz, _, _, _ = sol.x
        K_fit, rv_fit, tv_fit = _unpack(sol.x)
        pred_fit = project_3d_points(K_fit, dist0, rv_fit, tv_fit, pts3)
        flr_errs: List[float] = []
        for i, (_, p3, tgt, mode, _) in enumerate(obs):
            if p3[2] != 0.0:
                continue
            if mode == "x":
                e = abs(float(pred_fit[i, 0] - tgt[0]))
            elif mode == "y":
                e = abs(float(pred_fit[i, 1] - tgt[1]))
            else:
                e = math.hypot(float(pred_fit[i, 0] - tgt[0]), float(pred_fit[i, 1] - tgt[1]))
            flr_errs.append(e)
        flr_rmse = float(np.sqrt(np.mean(np.square(flr_errs)))) if flr_errs else 99.0
        if flr_rmse <= 8.0:
            rot_deg = float(np.rad2deg(drz))
            if math.hypot(du, dv) < 0.75 and abs(rot_deg) < 0.15 and flr_rmse < 0.35:
                return calibrate_camera(shift_x=0.0, shift_y=0.0, pose_rot_deg=0.0, align_rmse_px=flr_rmse)
            return calibrate_camera(
                shift_x=float(du),
                shift_y=float(dv),
                rvec_override=rv_fit,
                tvec_override=tv_fit,
                pose_rot_deg=rot_deg,
                align_rmse_px=flr_rmse,
            )

    dx, dy, resp = estimate_camera_shift(bg_dark, ref_bg)
    if (resp >= 0.72 or (resp >= 0.15 and abs(dx) <= 30.0 and abs(dy) <= 30.0)) and abs(dx) <= 75.0 and abs(dy) <= 75.0:
        if math.hypot(dx, dy) >= 0.75:
            return calibrate_camera(shift_x=dx, shift_y=dy)
        return calibrate_camera(shift_x=0.0, shift_y=0.0)
    return None


def save_calibration_overlay(
    bg_dark: np.ndarray,
    cal: ArenaCalibration,
    out_path: str,
    title: str = "",
) -> None:
    """Save visual overlay of 3D arena wireframe and visible-floor mask on bg_dark."""
    im = cv2.cvtColor(np.clip(bg_dark, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(cal.valid_floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cnts, -1, (255, 255, 255), 1, cv2.LINE_AA)

    floor_poly = [
        (0, 0), (20, 0), (20, 7.5), (55, 7.5), (55, 2.5), (70, 2.5),
        (70, 17.5), (55, 17.5), (55, 12.5), (20, 12.5), (20, 20), (0, 20), (0, 0),
    ]
    for z, col in ((0.0, (0, 255, 0)), (1.5, (0, 255, 255)), (35.0, (0, 0, 255))):
        for a, b in zip(floor_poly[:-1], floor_poly[1:]):
            ts = np.linspace(0.0, 1.0, 20)[:, None]
            p3 = (1.0 - ts) * np.array([a[0], a[1], z]) + ts * np.array([b[0], b[1], z])
            uv = np.round(project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, p3)).astype(np.int32)
            cv2.polylines(im, [uv], False, col, 1, cv2.LINE_AA)

    sx, sy = cal.shift_xy
    rot = getattr(cal, "pose_rot_deg", 0.0)
    armse = getattr(cal, "align_rmse_px", 0.0)
    pose_str = f"shift=({sx:+.1f},{sy:+.1f})"
    if abs(rot) >= 0.05 or armse > 0.0:
        pose_str += f" rot={rot:+.1f}d rmse={armse:.1f}px"
    else:
        pose_str += "px"
    short_t = title if len(title) <= 32 else ("..." + title[-29:])
    hdr = f"{short_t} | {pose_str} | white=floor_mask" if short_t else pose_str
    cv2.putText(im, hdr, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, im)


# =============================================================================
# Video Discovery & Fast Illumination / Background Modeling
# =============================================================================

def _is_raw_video(p: Path) -> bool:
    if not p.is_file():
        return False
    name = p.name
    if name.startswith(".") or name.startswith("._"):
        return False
    if p.suffix.lower() not in VIDEO_EXTS:
        return False
    if "_tracked" in p.stem.lower():
        return False
    if any(part == "_tracking_cache" for part in p.parts):
        return False
    return True


def discover_videos(inputs: Sequence[str]) -> List[Tuple[str, str]]:
    """Expand files/folders into unique (stem_tag, abs_path) pairs, skipping *_tracked.* outputs."""
    found: List[str] = []
    seen = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        ap = str(rp)
        if ap in seen or not _is_raw_video(rp):
            return
        seen.add(ap)
        found.append(ap)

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
        raise FileNotFoundError(
            f"No input videos ({', '.join(sorted(VIDEO_EXTS))}) found in: {list(inputs)}"
        )

    return [(os.path.splitext(os.path.basename(p))[0], p) for p in found]


def classify_frame_light(
    frame: np.ndarray,
    fz_box: Tuple[int, int, int, int] = (50, 220, 760, 910),
    top_box: Tuple[int, int, int, int] = (20, 75, 340, 480),
    bot_box: Tuple[int, int, int, int] = (205, 275, 340, 480),
    light_model: Optional[LightModel] = None,
) -> Tuple[bool, float, float, float]:
    """Return (light_on, fz_mean, fz_rb, outside_mean) using fast C++ cv2.mean."""
    y0, y1, x0, x1 = fz_box
    b_m, g_m, r_m, _ = cv2.mean(frame[y0:y1, x0:x1])
    fz_mean = (b_m + g_m + r_m) / 3.0
    fz_rb = r_m - b_m
    warm = 0.5 * ((r_m - b_m) + (g_m - b_m))

    ty0, ty1, tx0, tx1 = top_box
    by0, by1, bx0, bx1 = bot_box
    tb, tg, tr, _ = cv2.mean(frame[ty0:ty1, tx0:tx1])
    bb, bg_c, br, _ = cv2.mean(frame[by0:by1, bx0:bx1])
    outside_mean = ((tb + tg + tr) + (bb + bg_c + br)) / 6.0

    if light_model is not None:
        light_on = (
            (fz_mean > light_model.fz_thr)
            and (
                (warm > light_model.warm_thr)
                or (fz_mean > light_model.sat_fz_thr and warm > light_model.sat_warm_thr)
            )
            and (outside_mean < light_model.out_max)
        )
    else:
        light_on = (
            ((fz_mean > 135.0) and (warm > 14.0))
            or ((fz_mean > 165.0) and (warm > 7.5))
        ) and (outside_mean < 228.0)
    return light_on, fz_mean, fz_rb, outside_mean


def _sample_video_frames_for_bg(
    video_path: str,
) -> Tuple[List[Tuple[int, np.ndarray, bool]], int, float, np.ndarray]:
    """Sample up to 5 early + ~220 uniform frames across video for background & pose calibration."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS)
    ret0, fr0 = cap.read()
    if not ret0:
        cap.release()
        raise RuntimeError(f"Could not read first frame of {video_path}")
    h, w = fr0.shape[:2]
    if (w, h) != (FRAME_W, FRAME_H):
        cap.release()
        raise ValueError(
            f"Video {os.path.basename(video_path)} has resolution {w}x{h}, "
            f"expected {FRAME_W}x{FRAME_H}."
        )

    samples: List[Tuple[int, np.ndarray, bool]] = []
    seen: set[int] = set()

    # Up to 5 pre-introduction empty frames (keeps initial refuge clean without dominating p90)
    early_end = min(181, max(20, n_frames // 5))
    early_idxs = np.unique(np.linspace(0, max(0, early_end - 1), min(5, max(1, early_end)), dtype=int))
    for idx in early_idxs:
        idx_i = int(idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_i)
        ret, fr = cap.read()
        if ret:
            samples.append((idx_i, fr, True))
            seen.add(idx_i)

    # Full-video uniform samples (avoiding intro/outro hand interference when video is long)
    margin = min(600, n_frames // 8)
    lo = margin
    hi = max(lo + 1, n_frames - margin)
    n_uni = min(220, max(10, hi - lo))
    for idx in np.unique(np.linspace(lo, hi - 1, n_uni, dtype=int)):
        idx_i = int(idx)
        if idx_i in seen:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx_i)
        ret, fr = cap.read()
        if ret:
            samples.append((idx_i, fr, False))
            seen.add(idx_i)

    cap.release()
    return samples, n_frames, fps, fr0


def _bootstrap_backgrounds_and_cal(
    video_path: str,
    tag: str,
    cache_dir: str,
    ref_bg_path: Optional[str],
    auto_align: bool,
) -> Tuple[np.ndarray, np.ndarray, ArenaCalibration, LightModel, int, float]:
    """Bootstrap initial dark bg, run 3D pose auto-alignment, fit adaptive LightModel, and build p90 bgs."""
    samples, n_frames, fps, fr0 = _sample_video_frames_for_bg(video_path)
    fr0_gray = cv2.cvtColor(fr0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if not samples:
        cal = calibrate_camera()
        lm = LightModel(fz_thr=160.0, warm_thr=8.0, out_max=228.0, has_light=False)
        return fr0_gray, fr0_gray.copy(), cal, lm, n_frames, fps

    # 1. Pre-alignment coarse dark bootstrap (large right-side & table boxes tolerate +-75 px shift)
    coarse_stats = []
    for _, fr, _ in samples:
        b_c, g_c, r_c, _ = cv2.mean(fr[30:270, 700:950])
        fz_c = (b_c + g_c + r_c) / 3.0
        warm_c = max(r_c - b_c, g_c - b_c)
        tb, tg, tr, _ = cv2.mean(fr[15:75, 340:480])
        bb, bg_c, br, _ = cv2.mean(fr[220:280, 340:480])
        out_c = (tb + tg + tr + bb + bg_c + br) / 6.0
        coarse_stats.append((fz_c, warm_c, out_c))
    sc = np.asarray(coarse_stats, dtype=np.float64)
    out_med_c = float(np.median(sc[:, 2]))
    non_wo = sc[:, 2] < min(226.0, out_med_c + 22.0)
    dark_init_mask = non_wo & (sc[:, 1] < 7.0)
    if int(dark_init_mask.sum()) < 15:
        pool_fz = sc[non_wo, 0] if int(non_wo.sum()) >= 10 else sc[:, 0]
        fz_p40 = float(np.percentile(pool_fz, 40))
        dark_init_mask = non_wo & (sc[:, 0] <= fz_p40 + 5.0)
    if int(dark_init_mask.sum()) == 0:
        dark_init_mask = np.ones(len(samples), dtype=bool)
    dark_init_grays = [cv2.cvtColor(samples[i][1], cv2.COLOR_BGR2GRAY) for i in np.where(dark_init_mask)[0]]
    bg_dark0 = np.percentile(np.stack(dark_init_grays, axis=0), 90, axis=0).astype(np.float32)

    # 2. 3D pose + crop auto-alignment
    cal: Optional[ArenaCalibration] = None
    if auto_align and ref_bg_path and os.path.exists(ref_bg_path):
        ref_img = cv2.imread(ref_bg_path, cv2.IMREAD_GRAYSCALE)
        if ref_img is not None and ref_img.shape == (FRAME_H, FRAME_W):
            cal = estimate_camera_pose(bg_dark0, ref_img)
            if cal is not None:
                sx, sy = cal.shift_xy
                if math.hypot(sx, sy) >= 0.75 or abs(cal.pose_rot_deg) >= 0.15:
                    print(
                        f"[{tag}] Auto-aligned 3D camera pose: shift=({sx:+.2f},{sy:+.2f})px, "
                        f"rot={cal.pose_rot_deg:+.2f}deg, floor_rmse={cal.align_rmse_px:.2f}px"
                    )
                else:
                    print(f"[{tag}] Camera aligned within {math.hypot(sx, sy):.2f}px (floor_rmse={cal.align_rmse_px:.2f}px)")
            else:
                print(
                    f"[{tag}] WARNING: Auto-alignment skipped on coarse match. "
                    f"Check {tag}_cal_overlay.png to verify camera position."
                )
    if cal is None:
        cal = calibrate_camera()

    # 3. Post-alignment adaptive LightModel using exact aligned ROIs
    fy0, fy1, fx0, fx1 = cal.fz_light_roi
    ty0, ty1, tx0, tx1 = cal.table_top_roi
    by0, by1, bx0, bx1 = cal.table_bot_roi
    aligned_stats = []
    for _, fr, _ in samples:
        b_m, g_m, r_m, _ = cv2.mean(fr[fy0:fy1, fx0:fx1])
        fz_m = (b_m + g_m + r_m) / 3.0
        warm = 0.5 * ((r_m - b_m) + (g_m - b_m))
        tb, tg, tr, _ = cv2.mean(fr[ty0:ty1, tx0:tx1])
        bb, bg_c, br, _ = cv2.mean(fr[by0:by1, bx0:bx1])
        out_m = (tb + tg + tr + bb + bg_c + br) / 6.0
        aligned_stats.append((fz_m, warm, out_m))
    sa = np.asarray(aligned_stats, dtype=np.float64)
    out_med = float(np.median(sa[:, 2]))
    out_max = min(230.0, out_med + 25.0)
    ok = sa[:, 2] < out_max
    if int(ok.sum()) < 5:
        ok = np.ones(len(samples), dtype=bool)

    dark_cand = ok & (sa[:, 1] < 6.5)
    dark_fz_med = float(np.median(sa[dark_cand, 0])) if int(dark_cand.sum()) >= 5 else float(np.percentile(sa[ok, 0], 25))
    dark_warm_med = float(np.median(sa[dark_cand, 1])) if int(dark_cand.sum()) >= 5 else 0.0
    light_cand = (
        ok
        & (sa[:, 0] > dark_fz_med + 40.0)
        & ((sa[:, 1] > dark_warm_med + 6.5) | ((sa[:, 0] > 242.0) & (sa[:, 1] > 2.0)))
    )
    if int(light_cand.sum()) >= 3:
        light_fz_med = float(np.median(sa[light_cand, 0]))
        light_warm_med = float(np.median(sa[light_cand, 1]))
        fz_thr = 0.5 * (dark_fz_med + light_fz_med)
        warm_thr = max(7.5, min(11.0, dark_warm_med + 0.45 * (light_warm_med - dark_warm_med)))
        light_model = LightModel(
            fz_thr=fz_thr,
            warm_thr=warm_thr,
            out_max=out_max,
            sat_fz_thr=242.0,
            sat_warm_thr=2.0,
            has_light=True,
            dark_fz_med=dark_fz_med,
            light_fz_med=light_fz_med,
        )
    else:
        light_model = LightModel(
            fz_thr=max(160.0, dark_fz_med + 45.0),
            warm_thr=max(7.0, dark_warm_med + 7.5),
            out_max=out_max,
            sat_fz_thr=242.0,
            sat_warm_thr=3.0,
            has_light=False,
            dark_fz_med=dark_fz_med,
            light_fz_med=dark_fz_med,
        )

    # 4. Build final clean p90 dark & light backgrounds
    dark_idxs = np.where(ok & (~light_cand))[0]
    light_idxs = np.where(light_cand)[0]
    if len(dark_idxs) > 180:
        sel = np.linspace(0, len(dark_idxs) - 1, 180, dtype=int)
        dark_idxs = dark_idxs[sel]
    if len(light_idxs) > 120:
        sel = np.linspace(0, len(light_idxs) - 1, 120, dtype=int)
        light_idxs = light_idxs[sel]

    dark_stack = [cv2.cvtColor(samples[i][1], cv2.COLOR_BGR2GRAY) for i in dark_idxs]
    light_stack = [cv2.cvtColor(samples[i][1], cv2.COLOR_BGR2GRAY) for i in light_idxs]
    bg_dark = np.percentile(np.stack(dark_stack, axis=0), 90, axis=0).astype(np.float32) if dark_stack else bg_dark0
    bg_light = np.percentile(np.stack(light_stack, axis=0), 90, axis=0).astype(np.float32) if light_stack else bg_dark.copy()

    cv2.imwrite(os.path.join(cache_dir, f"{tag}_bg_dark_p90.png"), np.clip(bg_dark, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(cache_dir, f"{tag}_bg_light_p90.png"), np.clip(bg_light, 0, 255).astype(np.uint8))
    return bg_dark, bg_light, cal, light_model, n_frames, fps


def build_p90_backgrounds(
    video_path: str, tag: str, cache_dir: str
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Sample dark and light frames across video and return (bg_dark_f32, bg_light_f32, n_frames, fps)."""
    samples, n_frames, fps, fr0 = _sample_video_frames_for_bg(video_path)
    dark_stack: List[np.ndarray] = []
    light_stack: List[np.ndarray] = []
    for _, fr, _ in samples:
        l_on, _, _, out_m = classify_frame_light(fr)
        if out_m >= 228.0:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if l_on:
            light_stack.append(g)
        else:
            dark_stack.append(g)

    if len(dark_stack) > 180:
        sel = np.linspace(0, len(dark_stack) - 1, 180, dtype=int)
        dark_stack = [dark_stack[i] for i in sel]
    if len(light_stack) > 120:
        sel = np.linspace(0, len(light_stack) - 1, 120, dtype=int)
        light_stack = [light_stack[i] for i in sel]

    fr0_gray = cv2.cvtColor(fr0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_dark = np.percentile(np.stack(dark_stack, axis=0), 90, axis=0).astype(np.float32) if dark_stack else fr0_gray
    bg_light = np.percentile(np.stack(light_stack, axis=0), 90, axis=0).astype(np.float32) if light_stack else bg_dark.copy()

    cv2.imwrite(os.path.join(cache_dir, f"{tag}_bg_dark_p90.png"), np.clip(bg_dark, 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(cache_dir, f"{tag}_bg_light_p90.png"), np.clip(bg_light, 0, 255).astype(np.uint8))
    return bg_dark, bg_light, n_frames, fps


def _fast_quantile_u8(vals_u8: np.ndarray, q: float) -> float:
    """Fast exact quantile for 1D uint8 array via 256-bin bincount (~0.03 ms)."""
    n = vals_u8.size
    if n == 0:
        return 1.0
    hist = np.bincount(vals_u8.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    target = int(round(q * (n - 1)))
    return float(np.searchsorted(cdf, target, side="left"))


def _group_mean_u8(img_u8: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> float:
    """Compute area-weighted mean intensity across a list of (y0, y1, x0, x1) boxes."""
    tot_sum = 0.0
    tot_area = 0
    for y0, y1, x0, x1 in boxes:
        area = (y1 - y0) * (x1 - x0)
        if area > 0:
            tot_sum += float(cv2.mean(img_u8[y0:y1, x0:x1])[0]) * area
            tot_area += area
    return tot_sum / tot_area if tot_area > 0 else 0.0


def _estimate_common_dark_pedestal(
    gray_u8: np.ndarray,
    bg_u8: np.ndarray,
    interf_slices: Dict[str, List[Tuple[int, int, int, int]]],
    bg_lr_means: Optional[Tuple[float, float]] = None,
) -> float:
    """Estimate common negative black-level pedestal shift shared by left & right dark margins."""
    left_boxes = interf_slices.get("left", [])
    right_boxes = interf_slices.get("right", [])
    if not left_boxes or not right_boxes:
        return 0.0
    if bg_lr_means is not None:
        bg_l_m, bg_r_m = bg_lr_means
    else:
        bg_l_m = _group_mean_u8(bg_u8, left_boxes)
        bg_r_m = _group_mean_u8(bg_u8, right_boxes)
    md_l = _group_mean_u8(gray_u8, left_boxes) - bg_l_m
    md_r = _group_mean_u8(gray_u8, right_boxes) - bg_r_m
    if md_l < -6.0 and md_r < -6.0:
        return float(max(-65.0, max(md_l, md_r)))
    return 0.0


def _detect_interference_fast(
    gray_u8: np.ndarray,
    bg_u8: np.ndarray,
    outside_mean: float,
    interf_slices: Dict[str, List[Tuple[int, int, int, int]]],
    common_dark: Optional[float] = None,
) -> bool:
    """Detect whiteout flash or gloved hand/arm entering over arena walls using small ROI slices."""
    if outside_mean > 226.0:
        return True
    if common_dark is None:
        common_dark = _estimate_common_dark_pedestal(gray_u8, bg_u8, interf_slices)
    dark_shift = int(round(common_dark))
    for name, boxes in interf_slices.items():
        changed = 0
        total = 0
        for y0, y1, x0, x1 in boxes:
            bg_patch = bg_u8[y0:y1, x0:x1]
            if dark_shift < 0 and name in ("left", "right"):
                bg_patch = np.clip(bg_patch.astype(np.int16) + dark_shift, 0, 255).astype(np.uint8)
            ad = cv2.absdiff(gray_u8[y0:y1, x0:x1], bg_patch)
            changed += int(cv2.countNonZero(cv2.compare(ad, 32, cv2.CMP_GT)))
            total += (y1 - y0) * (x1 - x0)
        if total > 0 and (changed / total) > 0.22:
            return True
    return False


# =============================================================================
# Pass 1: Fast Candidate Extraction & Auto-Detection of Introduction Frame
# =============================================================================

def extract_candidates(
    video_path: str,
    tag: str,
    cache_dir: str,
    ref_bg_path: Optional[str] = None,
    auto_align: bool = True,
) -> Tuple[str, ArenaCalibration]:
    """Build backgrounds, auto-align 3D camera pose if needed, and extract per-frame mouse candidates."""
    t0 = time.time()
    print(f"[{tag}] Bootstrapping alignment, light model, and p90 backgrounds...")
    bg_dark, bg_light, cal, light_model, n_frames_hdr, fps = _bootstrap_backgrounds_and_cal(
        video_path, tag, cache_dir, ref_bg_path=ref_bg_path, auto_align=auto_align
    )
    shift_x, shift_y = cal.shift_xy

    cal_overlay = os.path.join(cache_dir, f"{tag}_cal_overlay.png")
    save_calibration_overlay(bg_dark, cal, cal_overlay, title=tag)

    cap = cv2.VideoCapture(video_path)
    y0, y1, x0, x1 = cal.floor_roi
    roi_h, roi_w = y1 - y0, x1 - x0
    roi_valid = cal.valid_floor_mask[y0:y1, x0:x1]
    roi_zone = cal.zone_map[y0:y1, x0:x1]
    roi_ref = roi_zone == 1
    roi_cor = roi_zone == 2
    roi_fz = roi_zone == 3
    roi_wx = cal.lut_xy[y0:y1, x0:x1, 0]
    roi_wy = cal.lut_xy[y0:y1, x0:x1, 1]

    bg_dark_u8 = np.clip(np.rint(bg_dark), 0, 255).astype(np.uint8)
    bg_light_u8 = np.clip(np.rint(bg_light), 0, 255).astype(np.uint8)

    # Precompute zone gain reference values and dark/white tone anchors on backgrounds
    ty0, ty1, tx0, tx1 = cal.table_top_roi
    by0, by1, bx0, bx1 = cal.table_bot_roi
    fy0, fy1, fx0, fx1 = cal.fz_gain_roi

    bg_d_lr_means = (
        _group_mean_u8(bg_dark_u8, cal.interf_slices["left"]),
        _group_mean_u8(bg_dark_u8, cal.interf_slices["right"]),
    )
    bg_l_lr_means = (
        _group_mean_u8(bg_light_u8, cal.interf_slices["left"]),
        _group_mean_u8(bg_light_u8, cal.interf_slices["right"]),
    )
    bg_d_black = 0.5 * (bg_d_lr_means[0] + bg_d_lr_means[1])
    bg_l_black = 0.5 * (bg_l_lr_means[0] + bg_l_lr_means[1])
    bg_d_white = 0.5 * (
        float(cv2.mean(bg_dark_u8[ty0:ty1, tx0:tx1])[0])
        + float(cv2.mean(bg_dark_u8[by0:by1, bx0:bx1])[0])
    )
    bg_l_white = 0.5 * (
        float(cv2.mean(bg_light_u8[ty0:ty1, tx0:tx1])[0])
        + float(cv2.mean(bg_light_u8[by0:by1, bx0:bx1])[0])
    )

    bg_d_cor_ref = 0.5 * (
        _fast_quantile_u8(bg_dark_u8[ty0:ty1, tx0:tx1], 0.5)
        + _fast_quantile_u8(bg_dark_u8[by0:by1, bx0:bx1], 0.5)
    )
    bg_l_cor_ref = 0.5 * (
        _fast_quantile_u8(bg_light_u8[ty0:ty1, tx0:tx1], 0.5)
        + _fast_quantile_u8(bg_light_u8[by0:by1, bx0:bx1], 0.5)
    )
    bg_d_fz_ref = _fast_quantile_u8(bg_dark_u8[fy0:fy1, fx0:fx1], 0.5)
    bg_l_fz_ref = _fast_quantile_u8(bg_light_u8[fy0:fy1, fx0:fx1], 0.5)
    bg_d_ref_p85 = _fast_quantile_u8(bg_dark_u8[y0:y1, x0:x1][roi_ref], 0.85)
    bg_l_ref_p85 = _fast_quantile_u8(bg_light_u8[y0:y1, x0:x1][roi_ref], 0.85)

    bg_d_roi_f32 = bg_dark[y0:y1, x0:x1].astype(np.float32).copy()
    bg_l_roi_f32 = bg_light[y0:y1, x0:x1].astype(np.float32).copy()

    # Precompute int16 threshold maps (invalid floor pixels set to 30000 -> never trigger)
    thresh_dark_i16 = np.full((roi_h, roi_w), 30000, dtype=np.int16)
    thresh_dark_i16[roi_ref] = 24
    thresh_dark_i16[roi_cor] = 30
    thresh_dark_i16[roi_fz] = 24

    thresh_light_i16 = np.full((roi_h, roi_w), 30000, dtype=np.int16)
    thresh_light_i16[roi_ref] = 24
    thresh_light_i16[roi_cor] = 35
    thresh_light_i16[roi_fz] = 35

    # Allocate compact candidate arrays
    light_raw = np.zeros(n_frames_hdr, dtype=bool)
    interf_raw = np.zeros(n_frames_hdr, dtype=bool)
    cand_count = np.zeros(n_frames_hdr, dtype=np.uint8)
    cand_xy = np.full((n_frames_hdr, K_MAX, 2), np.nan, dtype=np.float32)
    cand_area = np.zeros((n_frames_hdr, K_MAX), dtype=np.float32)
    cand_mass = np.zeros((n_frames_hdr, K_MAX), dtype=np.float32)
    cand_maxdiff = np.zeros((n_frames_hdr, K_MAX), dtype=np.float32)
    cand_zone = np.zeros((n_frames_hdr, K_MAX), dtype=np.uint8)
    cand_near_occ = np.zeros((n_frames_hdr, K_MAX), dtype=np.uint8)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    gain_map = np.ones((roi_h, roi_w), dtype=np.float32)
    bg_scaled_i16: Optional[np.ndarray] = None
    prev_l_on: Optional[bool] = None
    last_gain_frame = -100
    last_switch_frame = -100
    prev_gray_roi_15: Optional[np.ndarray] = None
    cur_scale_mode: Tuple[str, float, float] = ("mul", 1.0, 0.0)

    print(f"[{tag}] Scanning {n_frames_hdr} frames ({n_frames_hdr/fps/60:.2f} min)...")
    fidx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fidx >= len(light_raw):
            # Handle rare AVI header frame-count undercounts cleanly
            extra = max(1000, fidx // 10)
            light_raw = np.resize(light_raw, fidx + extra)
            interf_raw = np.resize(interf_raw, fidx + extra)
            cand_count = np.resize(cand_count, fidx + extra)
            cand_xy = np.pad(cand_xy, ((0, extra), (0, 0), (0, 0)), constant_values=np.nan)
            cand_area = np.pad(cand_area, ((0, extra), (0, 0)))
            cand_mass = np.pad(cand_mass, ((0, extra), (0, 0)))
            cand_maxdiff = np.pad(cand_maxdiff, ((0, extra), (0, 0)))
            cand_zone = np.pad(cand_zone, ((0, extra), (0, 0)))
            cand_near_occ = np.pad(cand_near_occ, ((0, extra), (0, 0)))

        l_on, _, _, out_m = classify_frame_light(
            frame, cal.fz_light_roi, cal.table_top_roi, cal.table_bot_roi, light_model=light_model
        )
        light_raw[fidx] = l_on
        if prev_l_on is not None and prev_l_on != l_on:
            last_switch_frame = fidx

        gray_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bg_u8 = bg_light_u8 if l_on else bg_dark_u8
        lr_means = bg_l_lr_means if l_on else bg_d_lr_means
        common_dark = _estimate_common_dark_pedestal(gray_u8, bg_u8, cal.interf_slices, lr_means)
        is_interf = _detect_interference_fast(
            gray_u8, bg_u8, out_m, cal.interf_slices, common_dark=common_dark
        )
        interf_raw[fidx] = is_interf

        if not is_interf:
            gray_roi_u8 = cv2.GaussianBlur(gray_u8[y0:y1, x0:x1], (3, 3), 0)

            # Refresh illumination drift gains every 10 frames or on lighting switch
            if (prev_l_on != l_on) or (fidx - last_gain_frame >= 10) or (bg_scaled_i16 is None):
                bg_roi = bg_l_roi_f32 if l_on else bg_d_roi_f32
                if common_dark < -8.0:
                    bg_white = bg_l_white if l_on else bg_d_white
                    bg_black = bg_l_black if l_on else bg_d_black
                    cur_black = bg_black + common_dark
                    a = float(np.clip((out_m - cur_black) / max(20.0, bg_white - bg_black), 0.70, 1.65))
                    b = out_m - a * bg_white
                    bg_scaled_i16 = np.clip(np.rint(bg_roi * a + b), 0, 255).astype(np.int16)
                    cur_scale_mode = ("aff", a, b)
                else:
                    cur_cor_ref = 0.5 * (
                        _fast_quantile_u8(gray_u8[ty0:ty1, tx0:tx1], 0.5)
                        + _fast_quantile_u8(gray_u8[by0:by1, bx0:bx1], 0.5)
                    )
                    g_cor = float(
                        np.clip(cur_cor_ref / max(1.0, bg_l_cor_ref if l_on else bg_d_cor_ref), 0.80, 1.20)
                    )

                    cur_fz_ref = _fast_quantile_u8(gray_u8[fy0:fy1, fx0:fx1], 0.5)
                    g_fz = float(
                        np.clip(cur_fz_ref / max(1.0, bg_l_fz_ref if l_on else bg_d_fz_ref), 0.75, 1.25)
                    )

                    cur_ref_p85 = _fast_quantile_u8(gray_roi_u8[roi_ref], 0.85)
                    g_ref = float(
                        np.clip(cur_ref_p85 / max(1.0, bg_l_ref_p85 if l_on else bg_d_ref_p85), 0.80, 1.20)
                    )

                    gain_map[roi_ref] = g_ref
                    gain_map[roi_cor] = g_cor
                    gain_map[roi_fz] = g_fz
                    bg_scaled_i16 = np.rint(bg_roi * gain_map).astype(np.int16)
                    cur_scale_mode = ("mul", 1.0, 0.0)
                prev_l_on = l_on
                last_gain_frame = fidx

            diff_i16 = bg_scaled_i16 - gray_roi_u8.astype(np.int16)
            thresh_i16 = thresh_light_i16 if l_on else thresh_dark_i16
            fg = cv2.compare(diff_i16, thresh_i16, cv2.CMP_GT)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k3)

            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            blobs = []
            if n_lbl > 1:
                for lbl in range(1, n_lbl):
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    if area < 22 or area > 4500:
                        continue
                    bx0_b = int(stats[lbl, cv2.CC_STAT_LEFT])
                    by0_b = int(stats[lbl, cv2.CC_STAT_TOP])
                    bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

                    sub_mask = labels[by0_b : by0_b + bh, bx0_b : bx0_b + bw] == lbl
                    sub_diff = np.maximum(0.0, diff_i16[by0_b : by0_b + bh, bx0_b : bx0_b + bw].astype(np.float32))
                    w = np.where(sub_mask, sub_diff, 0.0)
                    mass = float(w.sum())
                    if mass < 500.0:
                        continue
                    max_d = float(w.max())

                    core_mask = cv2.morphologyEx(sub_mask.astype(np.uint8), cv2.MORPH_OPEN, k5) > 0
                    if int(core_mask.sum()) >= 30:
                        wc = np.where(core_mask, sub_diff, 0.0)
                    else:
                        wc = w
                    wc_sum = float(wc.sum())
                    if wc_sum <= 1e-3:
                        wc = w
                        wc_sum = mass

                    yy, xx = np.mgrid[by0_b : by0_b + bh, bx0_b : bx0_b + bw]
                    uc = float((xx * wc).sum() / wc_sum) + x0
                    vc = float((yy * wc).sum() / wc_sum) + y0
                    ui = int(np.clip(round(uc), 0, FRAME_W - 1))
                    vi = int(np.clip(round(vc), 0, FRAME_H - 1))

                    xw, yw = cal.lut_xy[vi, ui]
                    xw_c, yw_c = clamp_to_hbox(float(xw), float(yw))
                    z_id = int(cal.zone_map[vi, ui])
                    if z_id == 0:
                        z_id = 1 if xw_c < COR_X0 else (2 if xw_c <= COR_X1 else 3)

                    sub_edge = cal.near_occ_map[y0 + by0_b : y0 + by0_b + bh, x0 + bx0_b : x0 + bx0_b + bw][sub_mask]
                    edge_flags = int(np.bitwise_or.reduce(sub_edge)) if sub_edge.size else 0

                    blobs.append((mass, xw_c, yw_c, float(area), max_d, z_id, edge_flags, bx0_b, by0_b, bw, bh, sub_mask))

                if blobs:
                    blobs.sort(key=lambda b: b[0], reverse=True)
                    keep = blobs[:K_MAX]
                    cand_count[fidx] = len(keep)
                    for k, b_item in enumerate(keep):
                        mass, xw_c, yw_c, area, max_d, z_id, eflag = b_item[:7]
                        cand_xy[fidx, k, 0] = xw_c
                        cand_xy[fidx, k, 1] = yw_c
                        cand_area[fidx, k] = area
                        cand_mass[fidx, k] = mass
                        cand_maxdiff[fidx, k] = max_d
                        cand_zone[fidx, k] = z_id
                        cand_near_occ[fidx, k] = eflag

            # Far-field mouse-excluded EMA background adaptation for permanently moved flaps/wires
            if fidx % 15 == 0:
                if (
                    (prev_gray_roi_15 is not None)
                    and (fidx >= 300)
                    and (fidx - last_switch_frame > 30)
                    and blobs
                ):
                    frame_delta = cv2.absdiff(gray_roi_u8, prev_gray_roi_15)
                    moving = []
                    for b_item in blobs:
                        mass, xw_c, yw_c, area, max_d, _, _, bx0_b, by0_b, bw, bh, sub_mask = b_item
                        if 150.0 <= area <= 3500.0 and mass >= 15000.0 and max_d >= 55.0:
                            mot = float(frame_delta[by0_b : by0_b + bh, bx0_b : bx0_b + bw][sub_mask].mean())
                            if mot >= 14.0:
                                moving.append((mass, xw_c, yw_c))
                    if len(moving) == 1:
                        _, mx, my = moving[0]
                        far_static = (
                            roi_valid
                            & (((roi_wx - mx) ** 2 + (roi_wy - my) ** 2) > 144.0)
                            & (frame_delta < 8)
                        )
                        if cur_scale_mode[0] == "mul":
                            norm_gray = gray_roi_u8.astype(np.float32) / np.maximum(0.5, gain_map)
                        else:
                            _, a_s, b_s = cur_scale_mode
                            norm_gray = (gray_roi_u8.astype(np.float32) - b_s) / max(0.5, a_s)
                        norm_gray = np.clip(norm_gray, 0.0, 255.0)
                        tgt_bg = bg_l_roi_f32 if l_on else bg_d_roi_f32
                        alpha_bg = 0.15
                        tgt_bg[far_static] = (1.0 - alpha_bg) * tgt_bg[far_static] + alpha_bg * norm_gray[far_static]
                prev_gray_roi_15 = gray_roi_u8.copy()
        else:
            prev_gray_roi_15 = None

        fidx += 1
        if fidx % 50000 == 0:
            el = time.time() - t0
            print(f"  [{tag}] {fidx}/{n_frames_hdr} frames ({fidx/el:.0f} fps, elapsed {el:.1f}s)")

    cap.release()
    actual_n = fidx
    light_raw = light_raw[:actual_n]
    interf_raw = interf_raw[:actual_n]
    cand_count = cand_count[:actual_n]
    cand_xy = cand_xy[:actual_n]
    cand_area = cand_area[:actual_n]
    cand_mass = cand_mass[:actual_n]
    cand_maxdiff = cand_maxdiff[:actual_n]
    cand_zone = cand_zone[:actual_n]
    cand_near_occ = cand_near_occ[:actual_n]

    if actual_n >= 90:
        k_med = min(31, actual_n if actual_n % 2 == 1 else actual_n - 1)
    elif actual_n >= 5:
        k_med = 5
    else:
        k_med = 1
    light_clean = medfilt(light_raw.astype(np.uint8), kernel_size=k_med).astype(bool) if k_med >= 3 else light_raw
    trans = np.where(np.diff(light_clean.astype(np.int8)) != 0)[0]
    settling = np.zeros(actual_n, dtype=bool)
    for tc in trans:
        settling[max(0, int(tc) - 2) : min(actual_n, int(tc) + 4)] = True
    cand_count[settling] = 0

    interf_clean = _clean_interference(interf_raw | settling, light_clean)
    cand_count[interf_clean] = 0
    t_intro = _detect_intro_frame(interf_clean, cand_count, cand_xy, cand_area, cand_mass, cand_maxdiff)

    out_npz = os.path.join(cache_dir, f"{tag}_detections.npz")
    np.savez_compressed(
        out_npz,
        n_frames=np.int64(actual_n),
        fps=np.float64(fps),
        t_intro=np.int64(t_intro),
        shift_xy=np.array([shift_x, shift_y], dtype=np.float64),
        cal_K=cal.K.astype(np.float64),
        cal_rvec=cal.rvec.astype(np.float64),
        cal_tvec=cal.tvec.astype(np.float64),
        pose_rot_deg=np.float64(cal.pose_rot_deg),
        align_rmse_px=np.float64(cal.align_rmse_px),
        light_on=light_clean,
        interference=interf_raw | settling,
        cand_count=cand_count,
        cand_xy=cand_xy,
        cand_area=cand_area,
        cand_mass=cand_mass,
        cand_maxdiff=cand_maxdiff,
        cand_zone=cand_zone,
        cand_near_occ=cand_near_occ,
    )
    dt = max(1e-3, time.time() - t0)
    print(
        f"[{tag}] Pass 1 complete in {dt:.1f}s ({actual_n/dt:.0f} fps): "
        f"frames={actual_n}, t_intro={t_intro} ({t_intro/fps:.2f}s), "
        f"light_transitions={trans.tolist()}"
    )
    return out_npz, cal


def _clean_interference(interf: np.ndarray, light_on: np.ndarray) -> np.ndarray:
    """Bridge <=25-frame gaps and +/-3f pad real hand/head interference (not light settling)."""
    n = len(interf)
    trans = np.where(np.diff(light_on.astype(np.int8)) != 0)[0]
    settling = np.zeros(n, dtype=bool)
    for tc in trans:
        settling[max(0, int(tc) - 2) : min(n, int(tc) + 4)] = True

    real_inf = interf & (~settling)
    idx_true = np.where(real_inf)[0]
    if idx_true.size > 1:
        for a, b in zip(idx_true[:-1], idx_true[1:]):
            if 1 < (b - a) <= 26:
                real_inf[a + 1 : b] = True

    padded = real_inf.copy()
    for shift in range(1, 4):
        if n > shift:
            padded[shift:] |= real_inf[:-shift]
            padded[:-shift] |= real_inf[shift:]

    return padded | settling


def _detect_intro_frame(
    interf: np.ndarray,
    cand_count: np.ndarray,
    cand_xy: np.ndarray,
    cand_area: np.ndarray,
    cand_mass: np.ndarray,
    cand_maxdiff: Optional[np.ndarray] = None,
) -> int:
    """Locate earliest confirmed mouse appearance in refuge after hand/arm interference clears."""
    n = len(interf)
    start_t = min(60, max(0, n // 4))
    win = min(30, max(10, n // 10))
    for t in range(start_t, min(n - win - 2, 3600)):
        if interf[t] or cand_count[t] == 0:
            continue
        best_k = -1
        for k in range(int(cand_count[t])):
            md_ok = True if cand_maxdiff is None else (cand_maxdiff[t, k] >= 65.0)
            if cand_xy[t, k, 0] < 70.0 and cand_area[t, k] >= 400.0 and cand_mass[t, k] >= 30000.0 and md_ok:
                best_k = k
                break
        if best_k < 0:
            continue
        interf_lookahead = min(n - t, max(win, 60))
        if int(interf[t : t + interf_lookahead].sum()) > 2:
            continue
        p_cur = (float(cand_xy[t, best_k, 0]), float(cand_xy[t, best_k, 1]))
        t_cur = t
        hits = 0
        for dt in range(1, win + 1):
            best_d = 1e9
            best_pk = None
            max_step = 3.5 * (t + dt - t_cur) + 2.0
            for kk in range(int(cand_count[t + dt])):
                if cand_mass[t + dt, kk] < 12000.0:
                    continue
                pk = (float(cand_xy[t + dt, kk, 0]), float(cand_xy[t + dt, kk, 1]))
                d = hbox_geodesic_dist(p_cur, pk)
                if d <= max_step and d < best_d:
                    best_d = d
                    best_pk = pk
            if best_pk is not None:
                hits += 1
                p_cur = best_pk
                t_cur = t + dt
        if hits >= int(0.65 * win):
            return t

    # Fallback: first valid solid mouse frame anywhere in arena (e.g. clipped test snippet)
    for t in range(0, n):
        if not interf[t] and cand_count[t] > 0 and cand_mass[t, 0] >= 15000.0:
            return t
    return 0


# =============================================================================
# Pass 2: Global Non-Teleporting Viterbi Tracker & Occlusion Reconstruction
# =============================================================================

def _can_enter_exit_occ(occ_state: int, x: float, y: float, near_occ: int) -> bool:
    """Check whether position (x, y) is adjacent to the specified occlusion wall."""
    if occ_state == ST_OCC_REF_RIGHT:
        return (
            (9.5 <= x <= 20.5)
            or (20.0 <= x <= 24.5 and 6.5 <= y <= 13.5)
            or bool(near_occ & EDGE_REF_RIGHT)
        )
    if occ_state == ST_OCC_FZ_TOP:
        return (
            (54.5 <= x <= 70.0 and y >= 10.0)
            and (x <= 66.5 or y >= 11.5 or bool(near_occ & EDGE_FZ_TOP))
        )
    if occ_state == ST_OCC_FZ_BOT:
        return (
            (54.5 <= x <= 70.0 and y <= 10.0)
            and (x <= 66.5 or y <= 8.5 or bool(near_occ & EDGE_FZ_BOT))
        )
    return True


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ease_polyline_pos(pts: List[Tuple[float, float]], frac: float) -> Tuple[float, float]:
    """Evaluate position along polyline at smooth fraction frac in [0, 1]."""
    if len(pts) == 1:
        return pts[0]
    lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-6:
        return pts[0]
    target = frac * total
    acc = 0.0
    for (a, b), seg_l in zip(zip(pts[:-1], pts[1:]), lens):
        if acc + seg_l >= target or seg_l <= 1e-9:
            u = (target - acc) / max(1e-9, seg_l)
            return (a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]))
        acc += seg_l
    return pts[-1]


def solve_trajectory(
    det_npz: str,
    tag: str,
    video_path: str,
    output_dir: str,
    cache_dir: str,
) -> pd.DataFrame:
    """Decode globally optimal non-teleporting mouse trajectory and export CSV."""
    t0 = time.time()
    d = np.load(det_npz)
    n_frames = int(d["n_frames"])
    fps = float(d["fps"])
    light_on = d["light_on"].astype(bool)
    interf = _clean_interference(d["interference"].astype(bool), light_on)
    cand_count = d["cand_count"].astype(np.int32)
    cand_count[interf] = 0
    cand_xy = d["cand_xy"].astype(np.float64)
    cand_area = d["cand_area"].astype(np.float64)
    cand_mass = d["cand_mass"].astype(np.float64)
    cand_maxdiff = d["cand_maxdiff"].astype(np.float64)
    cand_near_occ = d["cand_near_occ"].astype(np.uint8)

    t_intro = _detect_intro_frame(interf, cand_count, cand_xy, cand_area, cand_mass, cand_maxdiff)
    while t_intro < n_frames - 1 and (interf[t_intro] or cand_count[t_intro] == 0):
        t_intro += 1

    NEG_INF = -1e15
    bp = np.full((n_frames, N_STATES), -1, dtype=np.int16)
    prev_scores = np.full(N_STATES, NEG_INF, dtype=np.float64)

    kc0 = int(cand_count[t_intro])
    for k in range(kc0):
        x, _ = cand_xy[t_intro, k]
        r_bonus = 20.0 if x < 22.0 else 0.0
        prev_scores[k] = math.log1p(cand_mass[t_intro, k]) + r_bonus
    prev_scores[ST_OCC_REF_RIGHT] = -5.0

    last_vis_pos = np.full((N_STATES, 2), np.nan, dtype=np.float64)
    last_vis_t = np.full(N_STATES, t_intro, dtype=np.int32)
    for k in range(kc0):
        last_vis_pos[k] = cand_xy[t_intro, k]
        last_vis_t[k] = t_intro
    last_vis_pos[ST_OCC_REF_RIGHT] = (17.5, 10.0)
    last_vis_t[ST_OCC_REF_RIGHT] = t_intro

    MAX_STEP_CM = 4.0
    LAMBDA_V = 0.65
    OCC_STATES = (ST_OCC_REF_RIGHT, ST_OCC_FZ_TOP, ST_OCC_FZ_BOT)

    print(f"[{tag}] Running global Viterbi decoding over {n_frames - t_intro} frames...")
    for t in range(t_intro + 1, n_frames):
        cur_scores = np.full(N_STATES, NEG_INF, dtype=np.float64)
        cur_bp = np.full(N_STATES, -1, dtype=np.int16)
        cur_vis_pos = np.full((N_STATES, 2), np.nan, dtype=np.float64)
        cur_vis_t = np.full(N_STATES, t, dtype=np.int32)

        kc = int(cand_count[t])
        kp = int(cand_count[t - 1])
        is_inf = bool(interf[t])

        # 1. Visible candidates
        if not is_inf:
            for k in range(kc):
                xk = float(cand_xy[t, k, 0])
                yk = float(cand_xy[t, k, 1])
                ak = float(cand_area[t, k])
                mk = float(cand_mass[t, k])
                mdk = float(cand_maxdiff[t, k])
                ek = int(cand_near_occ[t, k])

                if 110.0 <= ak <= 2600.0 and mdk >= 50.0:
                    size_bonus = 6.0
                elif (ak < 100.0 and mk < 4500.0 and ek == 0) or (mdk < 40.0 and ak < 300.0):
                    size_bonus = -25.0
                else:
                    size_bonus = 1.5
                emit = 2.0 * math.log1p(mk) + size_bonus

                best_s = NEG_INF
                best_p = -1

                for j in range(kp):
                    if prev_scores[j] <= NEG_INF * 0.5:
                        continue
                    dist = hbox_geodesic_dist((float(cand_xy[t - 1, j, 0]), float(cand_xy[t - 1, j, 1])), (xk, yk))
                    if dist <= MAX_STEP_CM:
                        sc = prev_scores[j] - LAMBDA_V * (dist * dist)
                        if sc > best_s:
                            best_s = sc
                            best_p = j

                for occ in OCC_STATES:
                    if prev_scores[occ] <= NEG_INF * 0.5:
                        continue
                    if _can_enter_exit_occ(occ, xk, yk, ek):
                        lx_o, ly_o = last_vis_pos[occ]
                        if not np.isnan(lx_o):
                            dt_occ = max(1, t - int(last_vis_t[occ]))
                            d_occ_gap = hbox_geodesic_dist((lx_o, ly_o), (xk, yk))
                            if d_occ_gap > max(6.0, 2.5 * dt_occ + 2.5):
                                continue
                        ax, ay = OCC_ANCHORS[occ]
                        d_occ = hbox_geodesic_dist((ax, ay), (xk, yk))
                        sc = prev_scores[occ] - 0.10 * d_occ
                        if sc > best_s:
                            best_s = sc
                            best_p = occ

                for o_st in (ST_OCC_INTERF, ST_OCC_BRIEF):
                    if prev_scores[o_st] <= NEG_INF * 0.5:
                        continue
                    lx, ly = last_vis_pos[o_st]
                    if not np.isnan(lx):
                        dt = max(1, t - int(last_vis_t[o_st]))
                        d_gap = hbox_geodesic_dist((lx, ly), (xk, yk))
                        max_gap = (1.8 * dt + 2.0) if o_st == ST_OCC_INTERF else min(75.0, 2.0 * dt + 1.5)
                        if d_gap <= max_gap:
                            sc = prev_scores[o_st] - 0.15 * (d_gap * d_gap) / dt
                            if sc > best_s:
                                best_s = sc
                                best_p = o_st

                if best_p >= 0:
                    cur_scores[k] = best_s + emit
                    cur_bp[k] = best_p
                    cur_vis_pos[k] = (xk, yk)
                    cur_vis_t[k] = t

        # 2. Physical wall occlusion states
        for occ in OCC_STATES:
            best_s = NEG_INF
            best_p = -1
            if prev_scores[occ] > NEG_INF * 0.5:
                best_s = prev_scores[occ] - 0.25
                best_p = occ
            for j in range(kp):
                if prev_scores[j] <= NEG_INF * 0.5:
                    continue
                xj, yj = float(cand_xy[t - 1, j, 0]), float(cand_xy[t - 1, j, 1])
                ej = int(cand_near_occ[t - 1, j])
                if _can_enter_exit_occ(occ, xj, yj, ej):
                    sc = prev_scores[j] - 4.0
                    if sc > best_s:
                        best_s = sc
                        best_p = j
            if prev_scores[ST_OCC_INTERF] > NEG_INF * 0.5:
                lx, ly = last_vis_pos[ST_OCC_INTERF]
                if not np.isnan(lx) and _can_enter_exit_occ(occ, lx, ly, 0):
                    sc = prev_scores[ST_OCC_INTERF] - 6.0
                    if sc > best_s:
                        best_s = sc
                        best_p = ST_OCC_INTERF
            if best_p >= 0:
                cur_scores[occ] = best_s
                cur_bp[occ] = best_p
                cur_vis_pos[occ] = last_vis_pos[best_p]
                cur_vis_t[occ] = last_vis_t[best_p]

        # 3. Experimenter / settling interference
        if is_inf:
            best_s = NEG_INF
            best_p = -1
            for s_prev in range(N_STATES):
                if prev_scores[s_prev] <= NEG_INF * 0.5:
                    continue
                sc = prev_scores[s_prev] - (0.0 if s_prev == ST_OCC_INTERF else 1.0)
                if sc > best_s:
                    best_s = sc
                    best_p = s_prev
            if best_p >= 0:
                cur_scores[ST_OCC_INTERF] = best_s
                cur_bp[ST_OCC_INTERF] = best_p
                cur_vis_pos[ST_OCC_INTERF] = last_vis_pos[best_p]
                cur_vis_t[ST_OCC_INTERF] = last_vis_t[best_p]

        # 4. Brief open-floor occlusion safety valve
        best_s = NEG_INF
        best_p = -1
        for s_prev in range(kp):
            if prev_scores[s_prev] <= NEG_INF * 0.5:
                continue
            sc = prev_scores[s_prev] - 14.0
            if sc > best_s:
                best_s = sc
                best_p = s_prev
        if prev_scores[ST_OCC_BRIEF] > NEG_INF * 0.5:
            dt_b = t - int(last_vis_t[ST_OCC_BRIEF])
            pen = 4.0 if dt_b <= 15 else 10.0
            sc = prev_scores[ST_OCC_BRIEF] - pen
            if sc > best_s:
                best_s = sc
                best_p = ST_OCC_BRIEF
        if prev_scores[ST_OCC_INTERF] > NEG_INF * 0.5 and not is_inf:
            sc = prev_scores[ST_OCC_INTERF] - 6.0
            if sc > best_s:
                best_s = sc
                best_p = ST_OCC_INTERF
        if best_p >= 0:
            cur_scores[ST_OCC_BRIEF] = best_s
            cur_bp[ST_OCC_BRIEF] = best_p
            cur_vis_pos[ST_OCC_BRIEF] = last_vis_pos[best_p]
            cur_vis_t[ST_OCC_BRIEF] = last_vis_t[best_p]

        bp[t] = cur_bp
        prev_scores = cur_scores
        last_vis_pos = cur_vis_pos
        last_vis_t = cur_vis_t

    states = np.full(n_frames, -1, dtype=np.int16)
    best_last = int(np.argmax(prev_scores))
    states[n_frames - 1] = best_last
    for t in range(n_frames - 1, t_intro, -1):
        p_st = int(bp[t, states[t]])
        if p_st < 0:
            raise RuntimeError(f"[{tag}] Viterbi backtrace dead-ended at frame {t}!")
        states[t - 1] = p_st

    x_cm = np.full(n_frames, np.nan, dtype=np.float64)
    y_cm = np.full(n_frames, np.nan, dtype=np.float64)
    track_state = np.full(n_frames, "not_present", dtype=object)

    for t in range(t_intro, n_frames):
        st = int(states[t])
        if 0 <= st < K_MAX:
            xv, yv = float(cand_xy[t, st, 0]), float(cand_xy[t, st, 1])
            av = float(cand_area[t, st])
            ev = int(cand_near_occ[t, st])
            if av < 140.0 and ev != 0:
                nudge = 1.2 * (1.0 - av / 140.0)
                if ev & EDGE_REF_RIGHT:
                    dx = 17.5 - xv
                    if abs(dx) > 0.2:
                        xv += math.copysign(min(nudge, abs(dx)), dx)
                elif ev & EDGE_FZ_TOP:
                    xv += -0.6 * nudge if xv > 60.5 else 0.0
                    yv += 0.8 * nudge if yv < 15.0 else 0.0
                elif ev & EDGE_FZ_BOT:
                    xv += -0.6 * nudge if xv > 60.5 else 0.0
                    yv -= 0.8 * nudge if yv > 5.0 else 0.0
            xv, yv = clamp_to_hbox(xv, yv)
            x_cm[t] = xv
            y_cm[t] = yv
            track_state[t] = "visible"
        else:
            track_state[t] = "occluded"

    _reconstruct_occlusions(t_intro, n_frames, fps, states, x_cm, y_cm)

    seg_x = x_cm[t_intro:].copy()
    seg_y = y_cm[t_intro:].copy()
    if len(seg_x) >= 15:
        seg_x = savgol_filter(seg_x, window_length=9, polyorder=2, mode="interp")
        seg_y = savgol_filter(seg_y, window_length=9, polyorder=2, mode="interp")
        for i in range(len(seg_x)):
            cx, cy = clamp_to_hbox(float(seg_x[i]), float(seg_y[i]))
            x_cm[t_intro + i] = cx
            y_cm[t_intro + i] = cy

    zones = np.full(n_frames, "not_present", dtype=object)
    for t in range(t_intro, n_frames):
        zones[t] = zone_from_xy(float(x_cm[t]))

    steps_cm = np.zeros(n_frames, dtype=np.float64)
    for t in range(t_intro + 1, n_frames):
        steps_cm[t] = hbox_geodesic_dist((float(x_cm[t - 1]), float(y_cm[t - 1])), (float(x_cm[t]), float(y_cm[t])))
    active_steps = steps_cm[t_intro + 1 :]
    max_step = float(active_steps.max()) if active_steps.size else 0.0
    p999_speed = float(np.percentile(active_steps, 99.9) * fps) if active_steps.size else 0.0
    n_jumps = int((active_steps > 3.5).sum())

    trans = np.where(np.diff(light_on.astype(np.int8)) != 0)[0]
    print(f"[{tag}] === Trajectory Audit ({time.time() - t0:.1f}s) ===")
    print(f"  t_intro = frame {t_intro} ({t_intro / fps:.2f} s)")
    print(f"  Light transitions (frames): {trans.tolist()}")
    for i in range(0, len(trans), 2):
        s_on = int(trans[i]) + 1
        s_off = int(trans[i + 1]) if i + 1 < len(trans) else n_frames - 1
        print(f"    Light block {i // 2 + 1}: f={s_on}..{s_off} ({(s_off - s_on + 1) / fps / 60:.2f} min)")
    n_vis = int((track_state == "visible").sum())
    n_occ = int((track_state == "occluded").sum())
    print(
        f"  States: not_present={t_intro} ({100*t_intro/n_frames:.2f}%), "
        f"visible={n_vis} ({100*n_vis/n_frames:.2f}%), "
        f"occluded={n_occ} ({100*n_occ/n_frames:.2f}%)"
    )
    print(
        f"  Speed/Bounds: max_step={max_step:.3f} cm/frame ({max_step*fps:.1f} cm/s), "
        f"p99.9_speed={p999_speed:.1f} cm/s, jumps>3.5cm={n_jumps}, "
        f"x=[{np.nanmin(x_cm):.2f}, {np.nanmax(x_cm):.2f}], y=[{np.nanmin(y_cm):.2f}, {np.nanmax(y_cm):.2f}]"
    )
    for z in ("refuge", "corridor", "feeding_zone"):
        m_z = zones == z
        m_d = m_z & (~light_on)
        m_l = m_z & light_on
        print(
            f"  Zone {z:12s}: total={100*m_z.mean():.1f}% | "
            f"dark={100*m_d.sum()/max(1,(~light_on).sum()):.1f}% | "
            f"light={100*m_l.sum()/max(1,light_on.sum()):.1f}%"
        )

    df = pd.DataFrame(
        {
            "frame": np.arange(n_frames, dtype=np.int64),
            "time_s": np.round(np.arange(n_frames, dtype=np.float64) / fps, 4),
            "x_cm": np.round(x_cm, 2),
            "y_cm": np.round(y_cm, 2),
            "visible_light": np.where(light_on, "ON", "OFF"),
            "zone": zones,
            "tracking_state": track_state,
        }
    )
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{tag}_tracked.csv")
    df.to_csv(csv_path, index=False)
    print(f"[{tag}] Saved CSV: {csv_path}")

    spot_path = os.path.join(cache_dir, f"{tag}_spotcheck.png")
    _make_spotcheck_montage(video_path, df, steps_cm, t_intro, fps, spot_path, tag)
    print(f"[{tag}] Saved spotcheck montage: {spot_path}")
    return df


def _reconstruct_occlusions(
    t_intro: int,
    n_frames: int,
    fps: float,
    states: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
) -> None:
    """Fill every occluded bout in-place with physically plausible, arena-aware paths."""
    t = t_intro
    while t < n_frames:
        if states[t] < K_MAX:
            t += 1
            continue
        t_start = t
        while t < n_frames and states[t] >= K_MAX:
            t += 1
        t_end = t - 1

        has_in = (t_start > t_intro) and (not np.isnan(x_cm[t_start - 1]))
        has_out = (t_end + 1 < n_frames) and (not np.isnan(x_cm[t_end + 1]))
        p_in = (float(x_cm[t_start - 1]), float(y_cm[t_start - 1])) if has_in else (17.5, 10.0)
        p_out = (float(x_cm[t_end + 1]), float(y_cm[t_end + 1])) if has_out else p_in

        bout_states = states[t_start : t_end + 1]
        vals, counts = np.unique(bout_states, return_counts=True)
        dom_st = int(vals[np.argmax(counts)])
        L = t_end - t_start + 1

        if dom_st == ST_OCC_REF_RIGHT:
            x_occ = 17.5
            pts: List[Tuple[float, float]] = [p_in]
            if p_in[0] < 20.0 and p_out[0] >= 20.0:
                pts.extend([(x_occ, min(max(p_in[1], 1.0), 19.0)), (x_occ, 10.0), (20.0, 10.0)])
            elif p_in[0] >= 20.0 and p_out[0] < 20.0:
                pts.extend([(20.0, 10.0), (x_occ, 10.0), (x_occ, min(max(p_out[1], 1.0), 19.0))])
            elif p_in[0] < 20.0 and p_out[0] < 20.0:
                ym = 0.5 * (p_in[1] + p_out[1])
                pts.extend([(x_occ, p_in[1]), (x_occ, ym), (x_occ, p_out[1])])
            pts.append(p_out)
            detour_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
            if L <= 5 or detour_len > 1.8 * (L + 1):
                g_pts = hbox_geodesic_waypoints(p_in, p_out)
                for k_idx in range(L):
                    frac = _smoothstep((k_idx + 1) / (L + 1))
                    px, py = _ease_polyline_pos(g_pts, frac)
                    x_cm[t_start + k_idx], y_cm[t_start + k_idx] = clamp_to_hbox(px, py)
            else:
                _fill_bout_with_dwell(x_cm, y_cm, t_start, t_end, pts, fps, anchor=(x_occ, 0.5 * (p_in[1] + p_out[1])))

        elif dom_st in (ST_OCC_FZ_TOP, ST_OCC_FZ_BOT):
            x_occ = 60.5
            y_lo, y_hi = (12.8, 17.0) if dom_st == ST_OCC_FZ_TOP else (3.0, 7.2)
            y_anchor = 15.0 if dom_st == ST_OCC_FZ_TOP else 5.0
            y1c = min(max(p_in[1], y_lo), y_hi)
            y2c = min(max(p_out[1], y_lo), y_hi)
            pts = [p_in, (x_occ, y1c), (x_occ, y_anchor), (x_occ, y2c), p_out]
            detour_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
            if L <= 5 or detour_len > 1.8 * (L + 1):
                g_pts = hbox_geodesic_waypoints(p_in, p_out)
                for k_idx in range(L):
                    frac = _smoothstep((k_idx + 1) / (L + 1))
                    px, py = _ease_polyline_pos(g_pts, frac)
                    x_cm[t_start + k_idx], y_cm[t_start + k_idx] = clamp_to_hbox(px, py)
            else:
                _fill_bout_with_dwell(x_cm, y_cm, t_start, t_end, pts, fps, anchor=(x_occ, y_anchor))

        else:
            pts = hbox_geodesic_waypoints(p_in, p_out)
            for k_idx in range(L):
                frac = _smoothstep((k_idx + 1) / (L + 1))
                px, py = _ease_polyline_pos(pts, frac)
                x_cm[t_start + k_idx], y_cm[t_start + k_idx] = clamp_to_hbox(px, py)


def _fill_bout_with_dwell(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    t_start: int,
    t_end: int,
    pts: List[Tuple[float, float]],
    fps: float,
    anchor: Tuple[float, float],
) -> None:
    """Ease into occluded anchor over <=1s, dwell smoothly, ease out over <=1s."""
    L = t_end - t_start + 1
    trans_n = int(round(1.0 * fps))
    if L <= 2 * trans_n + 2:
        for k_idx in range(L):
            frac = _smoothstep((k_idx + 1) / (L + 1))
            px, py = _ease_polyline_pos(pts, frac)
            x_cm[t_start + k_idx], y_cm[t_start + k_idx] = clamp_to_hbox(px, py)
        return

    in_pts = hbox_geodesic_waypoints(pts[0], anchor)
    out_pts = hbox_geodesic_waypoints(anchor, pts[-1])
    for k_idx in range(L):
        if k_idx < trans_n:
            frac = _smoothstep((k_idx + 1) / (trans_n + 1))
            px, py = _ease_polyline_pos(in_pts, frac)
        elif k_idx >= L - trans_n:
            rem = k_idx - (L - trans_n)
            frac = _smoothstep((rem + 1) / (trans_n + 1))
            px, py = _ease_polyline_pos(out_pts, frac)
        else:
            px, py = anchor
        x_cm[t_start + k_idx], y_cm[t_start + k_idx] = clamp_to_hbox(px, py)


# =============================================================================
# Pass 3: Schematic Pre-Rendering & Dual-Panel Video Output
# =============================================================================

@dataclass
class SchematicRenderer:
    """Pre-rendered H-Box schematic background + per-frame trail/dot painter."""

    base_dark: np.ndarray
    base_light: np.ndarray
    px_per_cm: float = 12.0
    x_origin_px: int = 90
    y_bottom_px: int = 276
    panel_h: int = 312
    hud_h: int = 28

    def cm_to_px(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        px = int(round(self.x_origin_px + x_cm * self.px_per_cm))
        py = int(round(self.y_bottom_px - y_cm * self.px_per_cm))
        return px, py

    def cm_arr_to_px(self, x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        px = np.round(self.x_origin_px + x_arr * self.px_per_cm).astype(np.int32)
        py = np.round(self.y_bottom_px - y_arr * self.px_per_cm).astype(np.int32)
        return np.stack([px, py], axis=1)


def create_schematic_renderer() -> SchematicRenderer:
    """Pre-render crisp anti-aliased Dark and Light H-Box schematic panels."""
    r = SchematicRenderer(
        base_dark=np.zeros((312, FRAME_W, 3), dtype=np.uint8),
        base_light=np.zeros((312, FRAME_W, 3), dtype=np.uint8),
    )

    def _build_base(light_on: bool) -> np.ndarray:
        canvas = np.full((r.panel_h, FRAME_W, 3), (24, 26, 30), dtype=np.uint8)

        ref_tl = r.cm_to_px(0.0, 20.0)
        ref_br = r.cm_to_px(20.0, 0.0)
        cv2.rectangle(canvas, ref_tl, ref_br, (50, 52, 58), -1)

        cor_tl = r.cm_to_px(20.0, 12.5)
        cor_br = r.cm_to_px(55.0, 7.5)
        lit_col = (175, 240, 255) if light_on else (208, 212, 218)
        cv2.rectangle(canvas, cor_tl, cor_br, lit_col, -1)

        fz_tl = r.cm_to_px(55.0, 17.5)
        fz_br = r.cm_to_px(70.0, 2.5)
        cv2.rectangle(canvas, fz_tl, fz_br, lit_col, -1)

        grid_ref = (72, 75, 82)
        grid_lit = (150, 205, 220) if light_on else (182, 186, 192)
        for gx in range(5, 70, 5):
            if gx < 20:
                y0, y1, gcol = 0.0, 20.0, grid_ref
            elif gx == 20:
                continue
            elif gx < 55:
                y0, y1, gcol = 7.5, 12.5, grid_lit
            elif gx == 55:
                continue
            else:
                y0, y1, gcol = 2.5, 17.5, grid_lit
            cv2.line(canvas, r.cm_to_px(gx, y0), r.cm_to_px(gx, y1), gcol, 1)
        for gy in (5.0, 10.0, 15.0):
            cv2.line(canvas, r.cm_to_px(0.0, gy), r.cm_to_px(20.0, gy), grid_ref, 1)
            cv2.line(canvas, r.cm_to_px(55.0, gy), r.cm_to_px(70.0, gy), grid_lit, 1)
        cv2.line(canvas, r.cm_to_px(20.0, 10.0), r.cm_to_px(55.0, 10.0), grid_lit, 1)

        poly_cm = [
            (0.0, 0.0), (20.0, 0.0), (20.0, 7.5), (55.0, 7.5), (55.0, 2.5), (70.0, 2.5),
            (70.0, 17.5), (55.0, 17.5), (55.0, 12.5), (20.0, 12.5), (20.0, 20.0), (0.0, 20.0),
        ]
        poly_px = np.array([r.cm_to_px(x, y) for x, y in poly_cm], dtype=np.int32)
        cv2.polylines(canvas, [poly_px], True, (235, 238, 242), 2, cv2.LINE_AA)

        for xd in (20.0, 55.0):
            for yy in np.linspace(7.7, 12.1, 4):
                cv2.line(canvas, r.cm_to_px(xd, yy), r.cm_to_px(xd, yy + 0.6), (110, 115, 125), 1)

        fed_tl = r.cm_to_px(70.0, 14.5)
        fed_br = r.cm_to_px(74.2, 5.5)
        cv2.rectangle(canvas, fed_tl, fed_br, (88, 92, 100), -1)
        cv2.rectangle(canvas, fed_tl, fed_br, (220, 224, 230), 1, cv2.LINE_AA)
        for yp, col in ((13.0, (255, 190, 90)), (10.0, (120, 230, 140)), (7.0, (255, 190, 90))):
            cv2.circle(canvas, r.cm_to_px(70.0, yp), 4, col, -1, cv2.LINE_AA)
        cv2.putText(
            canvas, "FED3", (fed_tl[0] + 6, r.cm_to_px(70.0, 9.5)[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA,
        )

        cv2.putText(
            canvas, "Refuge (20x20 cm)", (r.cm_to_px(2.5, 20.0)[0], 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 215, 220), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, "Corridor (35x5 cm)", (r.cm_to_px(30.5, 20.0)[0], 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 215, 220), 1, cv2.LINE_AA,
        )
        fz_hdr = "Feeding Zone (15x15 cm) [LIGHT ON]" if light_on else "Feeding Zone (15x15 cm)"
        hdr_col = (120, 240, 255) if light_on else (210, 215, 220)
        cv2.putText(
            canvas, fz_hdr, (r.cm_to_px(51.0, 20.0)[0], 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, hdr_col, 1, cv2.LINE_AA,
        )

        for xv in (0.0, 20.0, 55.0, 70.0):
            px_x, _ = r.cm_to_px(xv, 0.0)
            cv2.line(canvas, (px_x, r.y_bottom_px + 2), (px_x, r.y_bottom_px + 7), (170, 175, 180), 1)
            lbl = f"{int(xv)}" if xv > 0 else "0 cm"
            cv2.putText(
                canvas, lbl, (px_x - 8, r.y_bottom_px + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 195, 200), 1, cv2.LINE_AA,
            )
        for yv in (0.0, 10.0, 20.0):
            _, px_y = r.cm_to_px(0.0, yv)
            cv2.line(canvas, (r.x_origin_px - 6, px_y), (r.x_origin_px - 1, px_y), (170, 175, 180), 1)
            cv2.putText(
                canvas, f"{int(yv)}", (r.x_origin_px - 30, px_y + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 195, 200), 1, cv2.LINE_AA,
            )
        ox, oy = r.cm_to_px(0.0, 0.0)
        cv2.circle(canvas, (ox, oy), 4, (0, 200, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas, "(0,0)", (ox - 48, oy + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 255), 1, cv2.LINE_AA,
        )

        return canvas

    r.base_dark = _build_base(light_on=False)
    r.base_light = _build_base(light_on=True)
    return r


def compose_dual_frame(
    orig_frame: np.ndarray,
    renderer: SchematicRenderer,
    frame_idx: int,
    fps: float,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    light_arr: np.ndarray,
    state_arr: np.ndarray,
    px_pts: np.ndarray,
    t_intro: int = 0,
    trail_frames: int = 90,
    out_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose 1000x640 dual-panel frame (top original, middle HUD, bottom schematic)."""
    if out_buf is None:
        out = np.empty((FRAME_H + renderer.hud_h + renderer.panel_h, FRAME_W, 3), dtype=np.uint8)
    else:
        out = out_buf
    out[:FRAME_H] = orig_frame

    hud = out[FRAME_H : FRAME_H + renderer.hud_h]
    hud[:] = (18, 20, 24)
    l_on = bool(light_arr[frame_idx])
    st = str(state_arr[frame_idx])
    sec = frame_idx / fps
    hh = int(sec // 3600)
    mm = int((sec % 3600) // 60)
    ss = sec % 60.0

    if st == "not_present":
        pos_str = "Pos: (--.-, --.-) cm"
        st_str = "Not Present"
    else:
        pos_str = f"Pos: ({x_arr[frame_idx]:5.1f}, {y_arr[frame_idx]:4.1f}) cm"
        st_str = "Visible" if st == "visible" else "Occluded (Inferred)"

    light_str = "ON " if l_on else "OFF"
    hud_txt = (
        f"Time: {hh:02d}:{mm:02d}:{ss:04.1f}  |  Frame: {frame_idx:06d}  |  "
        f"{pos_str}  |  Light: {light_str}  |  State: {st_str}"
    )
    cv2.putText(hud, hud_txt, (18, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 235, 240), 1, cv2.LINE_AA)
    badge_col = (0, 235, 255) if l_on else (80, 84, 92)
    cv2.circle(hud, (FRAME_W - 24, 14), 7, badge_col, -1, cv2.LINE_AA)

    panel = out[FRAME_H + renderer.hud_h :]
    panel[:] = renderer.base_light if l_on else renderer.base_dark

    if st != "not_present":
        t0 = max(t_intro, frame_idx - trail_frames)
        if frame_idx - t0 >= 1:
            pts = px_pts[t0 : frame_idx + 1]
            n_seg = 12
            m = len(pts)
            for s in range(n_seg):
                i0 = (s * (m - 1)) // n_seg
                i1 = ((s + 1) * (m - 1)) // n_seg
                if i1 <= i0:
                    continue
                alpha = (s + 1) / n_seg
                b = int(round(10 + 30 * alpha))
                g = int(round(90 + 165 * alpha))
                r_c = int(round(10 + 50 * alpha))
                th = 1 + int(round(2.5 * alpha))
                cv2.polylines(panel, [pts[i0 : i1 + 1]], False, (b, g, r_c), th, cv2.LINE_AA)

        cx, cy = int(px_pts[frame_idx, 0]), int(px_pts[frame_idx, 1])
        if st == "occluded":
            cv2.circle(panel, (cx, cy), 10, (180, 255, 160), 1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 7, (40, 255, 60), -1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 7, (0, 80, 0), 1, cv2.LINE_AA)

    return out


def _make_spotcheck_montage(
    video_path: str,
    df: pd.DataFrame,
    steps_cm: np.ndarray,
    t_intro: int,
    fps: float,
    out_path: str,
    tag: str,
) -> None:
    """Render up to 16 diverse frames in full dual-panel layout for quick visual QC."""
    n = len(df)
    x_arr = df["x_cm"].to_numpy(dtype=np.float64)
    y_arr = df["y_cm"].to_numpy(dtype=np.float64)
    light_arr = (df["visible_light"] == "ON").to_numpy()
    state_arr = df["tracking_state"].to_numpy()
    zone_arr = df["zone"].to_numpy()

    renderer = create_schematic_renderer()
    valid = state_arr != "not_present"
    px_pts = np.zeros((n, 2), dtype=np.int32)
    px_pts[valid] = renderer.cm_arr_to_px(x_arr[valid], y_arr[valid])

    picks: List[Tuple[str, int]] = []
    if t_intro > 0:
        picks.append(("pre_intro", max(0, t_intro - 30)))
    picks.append(("post_intro", min(n - 1, t_intro + 30)))

    def _pick_first(label: str, cond: np.ndarray, offset: int = 0) -> None:
        idxs = np.where(cond)[0]
        if idxs.size > 0:
            idx = int(idxs[min(offset, idxs.size - 1)])
            picks.append((label, idx))

    _pick_first("refuge_left", (zone_arr == "refuge") & (state_arr == "visible") & (x_arr < 7.0), 50)
    _pick_first("refuge_occ", (zone_arr == "refuge") & (state_arr == "occluded"), 30)
    _pick_first("doorway", (state_arr == "visible") & (x_arr >= 18.0) & (x_arr <= 23.0), 10)
    _pick_first("cor_dark", (zone_arr == "corridor") & (~light_arr) & (state_arr == "visible"), 100)
    _pick_first("cor_light", (zone_arr == "corridor") & light_arr & (state_arr == "visible"), 100)
    _pick_first("fz_dark_vis", (zone_arr == "feeding_zone") & (~light_arr) & (state_arr == "visible"), 100)
    _pick_first("fz_light_vis", (zone_arr == "feeding_zone") & light_arr & (state_arr == "visible"), 100)
    _pick_first("fz_occ", (zone_arr == "feeding_zone") & (state_arr == "occluded"), 30)

    trans = np.where(np.diff(light_arr.astype(np.int8)) != 0)[0]
    if trans.size >= 1:
        picks.append(("light_on_edge", int(trans[0]) + 2))
    if trans.size >= 2:
        picks.append(("light_off_edge", int(trans[1]) + 2))

    picks.append(("late_85pct", int(n * 0.85)))
    picks.append(("near_end", max(0, n - min(900, max(1, n // 10)))))
    picks.append(("max_speed", int(np.argmax(steps_cm))))

    seen = set()
    final_picks = []
    for lbl, idx in picks:
        if idx not in seen:
            seen.add(idx)
            final_picks.append((lbl, idx))

    cap = cv2.VideoCapture(video_path)
    tiles = []
    for lbl, idx in final_picks[:16]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, fr = cap.read()
        if not ret:
            continue
        comp = compose_dual_frame(fr, renderer, idx, fps, x_arr, y_arr, light_arr, state_arr, px_pts, t_intro=t_intro)
        cv2.putText(comp, lbl, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        tiles.append(cv2.resize(comp, (500, 320), interpolation=cv2.INTER_AREA))
    cap.release()

    if not tiles:
        return
    if len(tiles) == 1:
        cv2.imwrite(out_path, tiles[0])
        return
    while len(tiles) % 2 != 0:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack([tiles[i], tiles[i + 1]]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(out_path, np.vstack(rows))


def render_video(video_path: str, tag: str, output_dir: str) -> str:
    """Render full dual-panel tracked MP4 movie for a video."""
    t0 = time.time()
    csv_path = os.path.join(output_dir, f"{tag}_tracked.csv")
    out_mp4 = os.path.join(output_dir, f"{tag}_tracked.mp4")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing CSV for rendering: {csv_path}")

    df = pd.read_csv(csv_path)
    n_csv = len(df)
    x_arr = df["x_cm"].to_numpy(dtype=np.float64)
    y_arr = df["y_cm"].to_numpy(dtype=np.float64)
    light_arr = (df["visible_light"] == "ON").to_numpy()
    state_arr = df["tracking_state"].to_numpy()

    renderer = create_schematic_renderer()
    valid = state_arr != "not_present"
    valid_idxs = np.where(valid)[0]
    t_intro = int(valid_idxs[0]) if valid_idxs.size > 0 else n_csv
    px_pts = np.zeros((n_csv, 2), dtype=np.int32)
    px_pts[valid] = renderer.cm_arr_to_px(x_arr[valid], y_arr[valid])

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS)
    out_h = FRAME_H + renderer.hud_h + renderer.panel_h
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_W, out_h))
    if not vw.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {out_mp4}")

    out_buf = np.empty((out_h, FRAME_W, 3), dtype=np.uint8)
    print(f"[{tag}] Rendering {n_csv} frames -> {out_mp4}...")
    fidx = 0
    while fidx < n_csv:
        ret, fr = cap.read()
        if not ret:
            break
        comp = compose_dual_frame(
            fr, renderer, fidx, fps, x_arr, y_arr, light_arr, state_arr, px_pts,
            t_intro=t_intro, out_buf=out_buf,
        )
        vw.write(comp)
        fidx += 1
        if fidx % 40000 == 0:
            elapsed = time.time() - t0
            print(f"  [{tag}] Rendered {fidx}/{n_csv} ({fidx/elapsed:.0f} fps, elapsed {elapsed:.1f}s)")

    cap.release()
    vw.release()
    dt = max(1e-3, time.time() - t0)
    print(f"[{tag}] Finished rendering {fidx} frames in {dt:.1f}s ({fidx/dt:.0f} fps) -> {out_mp4}")
    return out_mp4


# =============================================================================
# Per-Video Orchestration & CLI Entrypoint
# =============================================================================

def verify_calibration_visual(cal: ArenaCalibration, cache_dir: str, ref_bg_path: Optional[str]) -> str:
    """Verify canonical 3D calibration and save calibration overlay image."""
    print(f"Calibration RMSE = {cal.rmse_px:.2f} px")
    print(f"fx={cal.K[0,0]:.1f}, fy={cal.K[1,1]:.1f}, cx={cal.K[0,2]:.1f}, cy={cal.K[1,2]:.1f}")
    print(f"k1={cal.dist[0]:.4f}, k2={cal.dist[1]:.4f}")
    print(f"Camera pos (cm): X={cal.cam_pos[0]:.2f}, Y={cal.cam_pos[1]:.2f}, Z={cal.cam_pos[2]:.2f}")

    test_pts = [(10.0, 10.0, 1.5), (37.5, 10.0, 1.5), (62.5, 10.0, 1.5)]
    uv_t = project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, np.array(test_pts))
    for (xw, yw, _), (u, v) in zip(test_pts, uv_t):
        lx, ly = cal.lut_xy[int(round(v)), int(round(u))]
        print(f"  LUT check ({xw:.1f},{yw:.1f}) -> px=({u:.1f},{v:.1f}) -> LUT=({lx:.2f},{ly:.2f})")

    out_path = os.path.join(cache_dir, "canonical_cal_overlay.png")
    if ref_bg_path and os.path.exists(ref_bg_path):
        bg = cv2.imread(ref_bg_path, cv2.IMREAD_GRAYSCALE)
    else:
        bg = np.full((FRAME_H, FRAME_W), 60, dtype=np.uint8)
    save_calibration_overlay(bg, cal, out_path, title="canonical")
    print(f"Saved calibration overlay: {out_path}")
    return out_path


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


def _stage_banner(img_bgr: np.ndarray, title: str, subtitle: str = "", max_w: int = 1000) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w > max_w:
        scale = max_w / float(w)
        img_bgr = cv2.resize(img_bgr, (max_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        h, w = img_bgr.shape[:2]
    bar = np.full((42, w, 3), (20, 24, 30), dtype=np.uint8)
    cv2.putText(bar, title[:90], (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 242, 250), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(bar, subtitle[:110], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (165, 200, 225), 1, cv2.LINE_AA)
    return np.vstack([bar, img_bgr])


def export_stage_bundle(
    video_path: str,
    tag: str,
    v_out: str,
    v_cache: str,
    cal: Optional[ArenaCalibration],
    ref_bg_path: Optional[str],
    auto_align: bool,
    inspect_spec: str,
) -> str:
    """Export sequential pipeline stage visualizations and <tag>_stages.json manifest."""
    csv_path = os.path.join(v_out, f"{tag}_tracked.csv")
    mp4_path = os.path.join(v_out, f"{tag}_tracked.mp4")
    det_npz = os.path.join(v_cache, f"{tag}_detections.npz")
    cal_overlay = os.path.join(v_cache, f"{tag}_cal_overlay.png")
    spot_png = os.path.join(v_cache, f"{tag}_spotcheck.png")
    bg_dark_p = os.path.join(v_cache, f"{tag}_bg_dark_p90.png")
    bg_light_p = os.path.join(v_cache, f"{tag}_bg_light_p90.png")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot export H-Box stages without CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    n_csv = len(df)
    x_arr = df["x_cm"].to_numpy(dtype=np.float64)
    y_arr = df["y_cm"].to_numpy(dtype=np.float64)
    light_arr = (df["visible_light"] == "ON").to_numpy()
    zone_arr = df["zone"].astype(str).to_numpy()
    state_arr = df["tracking_state"].astype(str).to_numpy()

    bg_dark = cv2.imread(bg_dark_p, cv2.IMREAD_GRAYSCALE)
    bg_light = cv2.imread(bg_light_p, cv2.IMREAD_GRAYSCALE)
    if bg_dark is None and bg_light is None:
        bg_dark, bg_light, _, _ = build_p90_backgrounds(video_path, tag, v_cache)
    if bg_dark is None:
        bg_dark = bg_light.copy()
    if bg_light is None:
        bg_light = bg_dark.copy()

    det_data = np.load(det_npz) if os.path.exists(det_npz) else None
    det_cand_count = det_data["cand_count"].astype(np.int32) if det_data is not None else None
    det_cand_xy = det_data["cand_xy"].astype(np.float64) if det_data is not None else None
    det_cand_area = det_data["cand_area"].astype(np.float64) if det_data is not None else None

    if cal is None:
        if det_data is not None and "cal_rvec" in det_data.files and "cal_tvec" in det_data.files:
            sx_d, sy_d = det_data["shift_xy"].tolist() if "shift_xy" in det_data.files else (0.0, 0.0)
            rot_d = float(det_data["pose_rot_deg"]) if "pose_rot_deg" in det_data.files else 0.0
            rmse_d = float(det_data["align_rmse_px"]) if "align_rmse_px" in det_data.files else 0.0
            cal = calibrate_camera(
                shift_x=float(sx_d),
                shift_y=float(sy_d),
                rvec_override=det_data["cal_rvec"],
                tvec_override=det_data["cal_tvec"],
                pose_rot_deg=rot_d,
                align_rmse_px=rmse_d,
            )
        elif auto_align and ref_bg_path and os.path.exists(ref_bg_path):
            ref_img = cv2.imread(ref_bg_path, cv2.IMREAD_GRAYSCALE)
            if ref_img is not None and ref_img.shape == (FRAME_H, FRAME_W):
                cal = estimate_camera_pose(bg_dark.astype(np.float32), ref_img)
        if cal is None:
            cal = calibrate_camera()

    if not os.path.exists(cal_overlay):
        save_calibration_overlay(bg_dark.astype(np.float32), cal, cal_overlay, title=tag)

    auto_cands: List[int] = []
    valid = state_arr != "not_present"
    vis_idx = np.where(state_arr == "visible")[0]
    occ_idx = np.where(state_arr == "occluded")[0]
    if len(occ_idx) > 0:
        auto_cands.append(int(occ_idx[len(occ_idx) // 2]))
    for lval in (False, True):
        for zname in ("refuge", "corridor", "feeding_zone"):
            hits = np.where((light_arr == lval) & (zone_arr == zname) & valid)[0]
            if len(hits) > 0:
                auto_cands.append(int(hits[len(hits) // 2]))
    step_cm = np.hypot(np.diff(x_arr, prepend=x_arr[0]), np.diff(y_arr, prepend=y_arr[0]))
    step_cm[~valid] = -1.0
    if float(step_cm.max()) > 0:
        auto_cands.append(int(np.argmax(step_cm)))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n_csv, auto_cands, default_count=8)

    st_dir = Path(v_cache) / f"{tag}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = cal.floor_roi
    c_fl, _ = cv2.findContours(cal.valid_floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_valid = cal.valid_floor_mask[y0:y1, x0:x1]

    # Save session dark/light bg visualizations cleanly
    bg_d_vis = cv2.cvtColor(bg_dark, cv2.COLOR_GRAY2BGR)
    bg_l_vis = cv2.cvtColor(bg_light, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(bg_d_vis, c_fl, -1, (60, 230, 120), 2)
    cv2.drawContours(bg_l_vis, c_fl, -1, (0, 220, 255), 2)

    renderer = create_schematic_renderer()
    valid_idxs = np.where(valid)[0]
    t_intro = int(valid_idxs[0]) if valid_idxs.size > 0 else n_csv
    px_pts = np.zeros((n_csv, 2), dtype=np.int32)
    px_pts[valid] = renderer.cm_arr_to_px(x_arr[valid], y_arr[valid])

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS)

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "epoch_background": {},
        "foreground_diff": {},
        "candidate_detections": {},
        "viterbi_schematic": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fk = str(t)
            l_on = bool(light_arr[t])
            st_lbl = state_arr[t]
            z_lbl = zone_arr[t]
            t_sec = float(df["time_s"].iat[t])

            # 1. Raw input
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(frame, f"1. Raw Overhead IR Frame | f={t}", f"t={t_sec:.1f}s | light={'ON' if l_on else 'OFF'} | zone={z_lbl} | state={st_lbl}"))
            stage_imgs["raw_input"][fk] = f"{tag}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(t_sec, 2), "visible_light": "ON" if l_on else "OFF"}

            # 3. Epoch-matched background
            bg_vis = bg_l_vis if l_on else bg_d_vis
            bg_p = st_dir / f"epoch_background_s{t:06d}.png"
            cv2.imwrite(str(bg_p), _stage_banner(bg_vis, f"3. Epoch-Matched p90 Background ({'LIGHT' if l_on else 'DARK'}) | f={t}", "green/yellow=valid_floor_mask (shifted calibration)"))
            stage_imgs["epoch_background"][fk] = f"{tag}_stages/{bg_p.name}"
            stage_metrics["epoch_background"][fk] = {"epoch": "LIGHT" if l_on else "DARK", "shift_xy": [round(cal.shift_xy[0], 2), round(cal.shift_xy[1], 2)]}

            # 4. Foreground diff
            gray_u8 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            bg_u8 = bg_light if l_on else bg_dark
            cur_r = gray_u8[y0:y1, x0:x1]
            bg_r = bg_u8[y0:y1, x0:x1]
            ref_cur = float(np.percentile(cur_r[roi_valid], 85)) if np.any(roi_valid) else 150.0
            ref_bg = float(np.percentile(bg_r[roi_valid], 85)) if np.any(roi_valid) else 150.0
            gain = float(np.clip(ref_cur / max(1.0, ref_bg), 0.75, 1.35))
            diff_r = np.clip(bg_r.astype(np.float32) * gain - cur_r.astype(np.float32), 0.0, 255.0)
            diff_r[~roi_valid] = 0.0
            heat = cv2.applyColorMap(np.clip(diff_r * 2.4, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            fg_vis = frame.copy()
            fg_vis[y0:y1, x0:x1] = cv2.addWeighted(frame[y0:y1, x0:x1], 0.35, heat, 0.65, 0.0)
            cv2.drawContours(fg_vis, c_fl, -1, (0, 240, 150), 1)
            fg_p = st_dir / f"foreground_diff_s{t:06d}.png"
            cv2.imwrite(str(fg_p), _stage_banner(fg_vis, f"4. Normalized Floor Foreground Diff | f={t}", f"gain={gain:.3f} | max_diff={float(diff_r.max()):.1f}"))
            stage_imgs["foreground_diff"][fk] = f"{tag}_stages/{fg_p.name}"
            stage_metrics["foreground_diff"][fk] = {"gain": round(gain, 3), "max_diff": round(float(diff_r.max()), 1)}

            # 5. Candidate detections
            cand_vis = frame.copy()
            cv2.drawContours(cand_vis, c_fl, -1, (70, 160, 100), 1)
            nc = 0
            if det_cand_count is not None and t < len(det_cand_count):
                nc = int(det_cand_count[t])
                for k in range(nc):
                    wx, wy = float(det_cand_xy[t, k, 0]), float(det_cand_xy[t, k, 1])
                    if not (np.isfinite(wx) and np.isfinite(wy)):
                        continue
                    pts_im = project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, np.array([[wx, wy, MOUSE_CENTROID_Z_CM]], dtype=np.float64))[0]
                    ux = int(round(pts_im[0]))
                    uy = int(round(pts_im[1]))
                    col = (0, 255, 140) if k == 0 else (0, 200, 255)
                    cv2.circle(cand_vis, (ux, uy), 10 if k == 0 else 7, col, 2, cv2.LINE_AA)
                    cv2.putText(cand_vis, f"C{k}({int(det_cand_area[t, k])}px)", (ux + 10, uy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
            c_p = st_dir / f"candidate_detections_s{t:06d}.png"
            cv2.imwrite(str(c_p), _stage_banner(cand_vis, f"5. Pass-1 Candidate Detections (Z=1.5 cm) | f={t}", f"cand_count={nc} | zone={z_lbl} | state={st_lbl}"))
            stage_imgs["candidate_detections"][fk] = f"{tag}_stages/{c_p.name}"
            stage_metrics["candidate_detections"][fk] = {"cand_count": nc}

            # 6. Viterbi geodesic schematic
            out_vis = compose_dual_frame(frame, renderer, t, fps, x_arr, y_arr, light_arr, state_arr, px_pts, t_intro=t_intro)
            v_p = st_dir / f"viterbi_schematic_s{t:06d}.png"
            cv2.imwrite(str(v_p), _stage_banner(out_vis, f"6. Geodesic Viterbi & Occlusion Output | f={t}", f"pos=({x_arr[t]:.1f},{y_arr[t]:.1f})cm | zone={z_lbl} | state={st_lbl}"))
            stage_imgs["viterbi_schematic"][fk] = f"{tag}_stages/{v_p.name}"
            stage_metrics["viterbi_schematic"][fk] = {
                "x_cm": None if not np.isfinite(x_arr[t]) else round(float(x_arr[t]), 2),
                "y_cm": None if not np.isfinite(y_arr[t]) else round(float(y_arr[t]), 2),
                "zone": z_lbl,
                "tracking_state": st_lbl,
            }
    finally:
        cap.release()
        if det_data is not None:
            det_data.close()

    manifest = {
        "schema_version": "1.0",
        "assay": "h_box",
        "script": str(Path(__file__).resolve()),
        "video": str(Path(video_path).resolve()),
        "tracked_video": str(Path(mp4_path).resolve()) if os.path.exists(mp4_path) else None,
        "csv_path": str(Path(csv_path).resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw Input Frame", "category": "input_sync", "description": "Source overhead IR frame and visible-light state.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "calibration", "title": "21-pt 3D Calibration", "category": "calibration", "description": "3D pinhole + radial distortion wireframe & phase-correlation camera shift alignment.", "scope": "session", "image": os.path.basename(cal_overlay), "metrics": {"rmse_px": round(float(cal.rmse_px), 3), "shift_xy": [round(cal.shift_xy[0], 2), round(cal.shift_xy[1], 2)]}},
            {"id": "epoch_background", "title": "Epoch p90 Background", "category": "background", "description": "Separated Dark or Light p90 reference background with shifted floor mask.", "scope": "frame", "images": stage_imgs["epoch_background"], "metrics": stage_metrics["epoch_background"]},
            {"id": "foreground_diff", "title": "Normalized Floor Diff", "category": "detection", "description": "Gain-normalized floor difference heatmap inside valid_floor_mask.", "scope": "frame", "images": stage_imgs["foreground_diff"], "metrics": stage_metrics["foreground_diff"]},
            {"id": "candidate_detections", "title": "Pass-1 Candidates", "category": "detection", "description": "Extracted blobs projected to Z=1.5 cm world coordinates from _detections.npz.", "scope": "frame", "images": stage_imgs["candidate_detections"], "metrics": stage_metrics["candidate_detections"]},
            {"id": "viterbi_schematic", "title": "Viterbi Trajectory & Schematic", "category": "temporal", "description": "Geodesic Viterbi path, wall-occlusion bridging, and rectified H-Box schematic.", "scope": "frame", "images": stage_imgs["viterbi_schematic"], "metrics": stage_metrics["viterbi_schematic"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "Stratified multi-frame montage across refuge, corridor, feeding zone, and occlusions.", "scope": "session", "image": os.path.basename(spot_png)},
        ],
    }
    manifest_path = os.path.join(v_cache, f"{tag}_stages.json")
    Path(manifest_path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[{tag}] Saved stage bundle -> {manifest_path} ({len(manifest['stages'])} stages, {len(sel_frames)} frames)")
    return manifest_path


def process_one_video(
    tag: str,
    video_path: str,
    output_dir: Optional[str],
    cache_dir: Optional[str],
    ref_bg_path: Optional[str],
    auto_align: bool,
    run_extract: bool,
    run_solve: bool,
    run_render: bool,
    skip_existing: bool,
    inspect_stages: Optional[str] = None,
) -> str:
    """Process one video through selected stages."""
    v_out = output_dir if output_dir else os.path.dirname(video_path)
    v_cache = cache_dir if cache_dir else os.path.join(v_out, "_tracking_cache")
    os.makedirs(v_out, exist_ok=True)
    os.makedirs(v_cache, exist_ok=True)

    csv_target = os.path.join(v_out, f"{tag}_tracked.csv")
    mp4_target = os.path.join(v_out, f"{tag}_tracked.mp4")
    stages_json = os.path.join(v_cache, f"{tag}_stages.json")

    if skip_existing:
        csv_ok = (not run_solve) or os.path.exists(csv_target)
        mp4_ok = (not run_render) or os.path.exists(mp4_target)
        st_ok = (inspect_stages is None) or os.path.exists(stages_json)
        if csv_ok and mp4_ok and st_ok:
            print(f"[{tag}] Outputs already exist; skipping (--skip-existing).")
            return tag

    cal_obj: Optional[ArenaCalibration] = None
    det_npz = os.path.join(v_cache, f"{tag}_detections.npz")
    if run_extract:
        det_npz, cal_obj = extract_candidates(
            video_path, tag, v_cache, ref_bg_path=ref_bg_path, auto_align=auto_align
        )
    if run_solve:
        if not os.path.exists(det_npz):
            raise FileNotFoundError(f"Missing detection cache {det_npz}; run extraction first.")
        solve_trajectory(det_npz, tag, video_path, v_out, v_cache)
    if run_render:
        render_video(video_path, tag, v_out)
    if inspect_stages is not None:
        export_stage_bundle(
            video_path=video_path,
            tag=tag,
            v_out=v_out,
            v_cache=v_cache,
            cal=cal_obj,
            ref_bg_path=ref_bg_path,
            auto_align=auto_align,
            inspect_spec=inspect_stages,
        )

    return tag


def build_parser() -> argparse.ArgumentParser:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_ref_bg = os.path.join(script_dir, "hbox_reference_bg.png")

    parser = argparse.ArgumentParser(
        description="H-Box mouse tracking, distortion correction, schematic movie & CSV export."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[],
        help="One or more video files or folders containing .avi/.mp4/.mov/.mkv videos (opens GUI when omitted)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the graphical video selector and H-Box tracker UI.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open the GUI selector when no inputs are provided.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for *_tracked.csv and *_tracked.mp4 (default: alongside each input video)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory for intermediate detections and QC images (default: <output-dir>/_tracking_cache)",
    )
    parser.add_argument(
        "--ref-bg",
        default=default_ref_bg,
        help="Reference dark background PNG used for automatic camera-shift alignment",
    )
    parser.add_argument("--no-align", action="store_true", help="Disable automatic camera-shift alignment")
    parser.add_argument("--no-video", action="store_true", help="Skip rendering _tracked.mp4 (CSV + QC only)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across multiple videos")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos whose outputs already exist")
    parser.add_argument("--extract-only", action="store_true", help="Run Pass 1 extraction only")
    parser.add_argument("--solve-only", action="store_true", help="Run Pass 2 solver + CSV only")
    parser.add_argument("--render-only", action="store_true", help="Run Pass 3 MP4 render only")
    parser.add_argument("--verify-cal", action="store_true", help="Verify canonical 3D camera calibration and exit")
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
    """Translate SIGTERM on POSIX main thread into SystemExit for clean subprocess exit."""
    if (
        hasattr(signal, "SIGTERM")
        and threading.current_thread() is threading.main_thread()
    ):
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _handle_sigterm)


class HBoxTrackerGUI:
    """Tkinter/ttk GUI for selecting H-Box videos, configuring options, and running tracking."""

    STAGES = (
        "All (Extract + Solve + Render)",
        "Extract only",
        "Solve only",
        "Render only",
    )

    def __init__(
        self,
        root: Any,
        initial_args: Optional[argparse.Namespace] = None,
    ) -> None:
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

        script_dir = Path(__file__).resolve().parent
        default_ref_bg_path = script_dir / "hbox_reference_bg.png"
        self._default_ref_bg = str(default_ref_bg_path) if default_ref_bg_path.is_file() else ""

        out_init = (
            str(initial_args.output_dir)
            if initial_args is not None and initial_args.output_dir
            else ""
        )
        cache_init = (
            str(initial_args.cache_dir)
            if initial_args is not None and initial_args.cache_dir
            else ""
        )
        ref_bg_init = (
            str(initial_args.ref_bg)
            if initial_args is not None and initial_args.ref_bg
            else self._default_ref_bg
        )
        render_mp4_init = not bool(initial_args.no_video) if initial_args is not None else True
        align_init = not bool(initial_args.no_align) if initial_args is not None else True
        skip_init = bool(initial_args.skip_existing) if initial_args is not None else False
        workers_init = str(initial_args.workers) if initial_args is not None else "1"

        stage_init = self.STAGES[0]
        if initial_args is not None:
            if initial_args.extract_only:
                stage_init = "Extract only"
            elif initial_args.solve_only:
                stage_init = "Solve only"
            elif initial_args.render_only:
                stage_init = "Render only"

        self.output_dir_var = tk.StringVar(value=out_init)
        self.cache_dir_var = tk.StringVar(value=cache_init)
        self.ref_bg_var = tk.StringVar(value=ref_bg_init)
        self.render_video_var = tk.BooleanVar(value=render_mp4_init)
        self.auto_align_var = tk.BooleanVar(value=align_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.stage_var = tk.StringVar(value=stage_init)
        self.workers_var = tk.StringVar(value=workers_init)
        self.count_var = tk.StringVar(value="0 video(s) selected")
        self.status_var = tk.StringVar(value="Ready — select H-Box video(s) or a folder.")

        self._build_widgets()

        if initial_args is not None and getattr(initial_args, "inputs", None):
            try:
                discovered = [Path(p) for _, p in discover_videos(initial_args.inputs)]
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

        # --- 1. Input Videos ---
        in_frame = ttk.LabelFrame(main_frame, text="Input H-Box Videos", padding=8)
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

        # --- 2. Output & Tracking Options ---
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

        ttk.Label(opt_frame, text="Ref Background PNG:").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=3)
        ref_entry = ttk.Entry(opt_frame, textvariable=self.ref_bg_var)
        ref_entry.grid(row=2, column=1, sticky="ew", pady=3)
        btn_ref_browse = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_ref_bg)
        btn_ref_reset = ttk.Button(opt_frame, text="Default", command=self._on_reset_ref_bg)
        btn_ref_browse.grid(row=2, column=2, padx=(6, 4), pady=3)
        btn_ref_reset.grid(row=2, column=3, pady=3)

        opts_grid = ttk.Frame(opt_frame)
        opts_grid.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        opts_grid.columnconfigure(2, weight=1)

        chk_render = ttk.Checkbutton(
            opts_grid, text="Render verification MP4", variable=self.render_video_var
        )
        chk_align = ttk.Checkbutton(
            opts_grid, text="Auto-align camera shift", variable=self.auto_align_var
        )
        chk_skip = ttk.Checkbutton(
            opts_grid, text="Skip existing outputs (--skip-existing)", variable=self.skip_existing_var
        )

        chk_render.grid(row=0, column=0, sticky="w", padx=(0, 16), pady=2)
        chk_align.grid(row=0, column=1, sticky="w", padx=(0, 16), pady=2)
        chk_skip.grid(row=1, column=0, sticky="w", padx=(0, 16), pady=2)

        stage_frame = ttk.Frame(opts_grid)
        stage_frame.grid(row=0, column=2, sticky="e", padx=(8, 0), pady=2)
        ttk.Label(stage_frame, text="Stage:").pack(side=tk.LEFT, padx=(0, 6))
        stage_combo = ttk.Combobox(
            stage_frame,
            textvariable=self.stage_var,
            values=self.STAGES,
            state="readonly",
            width=26,
        )
        stage_combo.pack(side=tk.LEFT)

        worker_frame = ttk.Frame(opts_grid)
        worker_frame.grid(row=1, column=2, sticky="e", padx=(8, 0), pady=2)
        ttk.Label(worker_frame, text="Workers:").pack(side=tk.LEFT, padx=(0, 6))
        max_workers = max(1, os.cpu_count() or 4)
        workers_spin = ttk.Spinbox(
            worker_frame, from_=1, to=max_workers, textvariable=self.workers_var, width=5
        )
        workers_spin.pack(side=tk.LEFT)

        self._lockable_widgets.extend(
            [
                out_entry,
                btn_out_browse,
                btn_out_reset,
                cache_entry,
                btn_cache_browse,
                btn_cache_reset,
                ref_entry,
                btn_ref_browse,
                btn_ref_reset,
                chk_render,
                chk_align,
                chk_skip,
                stage_combo,
                workers_spin,
            ]
        )

        # --- 3. Controls, Progress & Live Log ---
        run_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        run_frame.grid(row=2, column=0, sticky="nsew")
        run_frame.columnconfigure(0, weight=1)
        run_frame.rowconfigure(2, weight=1)

        ctrl_bar = ttk.Frame(run_frame)
        ctrl_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.btn_run = ttk.Button(ctrl_bar, text="Run H-Box Tracking", command=self.start_run)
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

        self.log_text = tk.Text(
            log_box,
            height=12,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("TkFixedFont", 10),
        )
        log_scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

    def _update_count(self) -> None:
        self.count_var.set(f"{len(self.video_paths)} video(s) selected")

    def add_paths(self, paths: List[Path]) -> int:
        """Add unique existing raw H-Box video files to the selection list."""
        added = 0
        for raw_path in paths:
            rp = Path(raw_path).expanduser().resolve()
            if not _is_raw_video(rp):
                continue
            if rp in self._seen_paths:
                continue
            self._seen_paths.add(rp)
            self.video_paths.append(rp)
            self.listbox.insert(self._tk.END, str(rp))
            self.last_dir = rp.parent
            added += 1
        self._update_count()
        return added

    def add_folder_path(self, folder: Path) -> int:
        """Discover raw H-Box videos inside folder and add them to the selection list."""
        resolved_dir = Path(folder).expanduser().resolve()
        try:
            found = [Path(p) for _, p in discover_videos([str(resolved_dir)])]
        except FileNotFoundError:
            self._messagebox.showinfo(
                "No Videos Found",
                f"No raw videos (.avi, .mp4, .mov, .mkv) were found in:\n{resolved_dir}",
                parent=self.root,
            )
            return 0
        self.last_dir = resolved_dir
        return self.add_paths(found)

    def remove_selected(self, _event: Any = None) -> None:
        """Remove highlighted entries from the selected video list."""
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
        """Clear all selected videos from the list."""
        self.video_paths.clear()
        self._seen_paths.clear()
        self.listbox.delete(0, self._tk.END)
        self._update_count()
        self.status_var.set("Cleared video selection.")

    def _on_add_files(self) -> None:
        picked = self._filedialog.askopenfilenames(
            parent=self.root,
            title="Select H-Box Video(s)",
            initialdir=str(self.last_dir),
            filetypes=[
                ("Video files", "*.avi *.mp4 *.mov *.mkv *.AVI *.MP4 *.MOV *.MKV"),
                ("AVI videos", "*.avi *.AVI"),
                ("MP4 videos", "*.mp4 *.MP4"),
                ("All files", "*.*"),
            ],
        )
        paths = [Path(p) for p in _parse_splitlist(self.root, picked)]
        if not paths:
            return
        added = self.add_paths(paths)
        self.status_var.set(f"Added {added} video(s) ({len(self.video_paths)} total).")

    def _on_add_folder(self) -> None:
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Folder Containing H-Box Videos",
            initialdir=str(self.last_dir),
            mustexist=True,
        )
        if not picked:
            return
        added = self.add_folder_path(Path(picked))
        if added:
            self.status_var.set(f"Added {added} video(s) from folder ({len(self.video_paths)} total).")

    def _on_browse_output_dir(self) -> None:
        start_dir = self.output_dir_var.get().strip() or str(self.last_dir)
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Output Folder",
            initialdir=start_dir,
        )
        if picked:
            self.output_dir_var.set(picked)

    def _on_reset_output_dir(self) -> None:
        self.output_dir_var.set("")

    def _on_browse_cache_dir(self) -> None:
        start_dir = self.cache_dir_var.get().strip() or self.output_dir_var.get().strip() or str(self.last_dir)
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Cache Folder",
            initialdir=start_dir,
        )
        if picked:
            self.cache_dir_var.set(picked)

    def _on_reset_cache_dir(self) -> None:
        self.cache_dir_var.set("")

    def _on_browse_ref_bg(self) -> None:
        start_dir = str(Path(self.ref_bg_var.get().strip()).parent) if self.ref_bg_var.get().strip() else str(self.last_dir)
        picked = self._filedialog.askopenfilename(
            parent=self.root,
            title="Select Reference Background PNG",
            initialdir=start_dir,
            filetypes=[("PNG images", "*.png *.PNG"), ("All files", "*.*")],
        )
        if picked:
            self.ref_bg_var.set(picked)

    def _on_reset_ref_bg(self) -> None:
        self.ref_bg_var.set(self._default_ref_bg)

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
            if not running and widget.winfo_class() == "TCombobox":
                widget.configure(state="readonly")
            else:
                widget.configure(state=state)

    def build_command(self) -> List[str]:
        """Validate UI settings and build the subprocess CLI invocation."""
        if not self.video_paths:
            raise ValueError("Please select at least one H-Box video file or folder.")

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
        ref_bg = self.ref_bg_var.get().strip()
        if ref_bg:
            cmd.extend(["--ref-bg", ref_bg])
        if not self.auto_align_var.get():
            cmd.append("--no-align")
        if not self.render_video_var.get():
            cmd.append("--no-video")
        if self.skip_existing_var.get():
            cmd.append("--skip-existing")

        stage = self.stage_var.get()
        if stage == "Extract only":
            cmd.append("--extract-only")
        elif stage == "Solve only":
            cmd.append("--solve-only")
        elif stage == "Render only":
            cmd.append("--render-only")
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
        """Validate inputs and start H-Box tracking in a child process."""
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

        reader = threading.Thread(target=self._reader_thread, args=(self._proc,), daemon=True)
        reader.start()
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
        """Terminate the running H-Box tracking process cleanly."""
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
        """Stop any active child process and destroy the GUI window cleanly."""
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
    """Launch the interactive Tkinter GUI for H-Box mouse tracking."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("H-Box Mouse Tracker")
    root.geometry("800x680")
    root.minsize(660, 540)

    app = HBoxTrackerGUI(root, initial_args=initial_args)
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

    if args.verify_cal and not args.gui:
        c_dir = args.cache_dir or os.path.join(args.output_dir or ".", "_tracking_cache")
        os.makedirs(c_dir, exist_ok=True)
        cal = calibrate_camera()
        verify_calibration_visual(cal, c_dir, args.ref_bg)
        return 0

    if args.gui or (not args.inputs and not args.no_gui):
        return launch_gui(args)
    if not args.inputs:
        raise SystemExit("No input video files or folders provided (and --no-gui specified).")

    videos = discover_videos(args.inputs)
    print(f"Discovered {len(videos)} video(s):")
    for tag, vp in videos:
        print(f"  - {tag} ({vp})")

    single_stage = args.extract_only or args.solve_only or args.render_only
    if single_stage:
        run_extract = args.extract_only
        run_solve = args.solve_only
        run_render = args.render_only and (not args.no_video)
    else:
        run_extract = True
        run_solve = True
        run_render = not args.no_video

    workers = max(1, min(args.workers, len(videos)))
    if workers == 1:
        for tag, vp in videos:
            process_one_video(
                tag=tag,
                video_path=vp,
                output_dir=args.output_dir,
                cache_dir=args.cache_dir,
                ref_bg_path=args.ref_bg,
                auto_align=not args.no_align,
                run_extract=run_extract,
                run_solve=run_solve,
                run_render=run_render,
                skip_existing=args.skip_existing,
                inspect_stages=args.inspect_stages,
            )
    else:
        print(f"Processing {len(videos)} videos across {workers} worker processes...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    process_one_video,
                    tag,
                    vp,
                    args.output_dir,
                    args.cache_dir,
                    args.ref_bg,
                    not args.no_align,
                    run_extract,
                    run_solve,
                    run_render,
                    args.skip_existing,
                    args.inspect_stages,
                )
                for tag, vp in videos
            ]
            for fut in concurrent.futures.as_completed(futs):
                done_tag = fut.result()
                print(f"[{done_tag}] Worker finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
