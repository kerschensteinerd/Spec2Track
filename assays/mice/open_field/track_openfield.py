"""Distortion-corrected automated open-field mouse tracker and visualizer.

Arena specification (defaults match the 50 x 50 cm open field, 50 cm walls):
- Origin (0 cm, 0 cm) is the lower-left interior corner of the floor.
- +X goes right (0 .. 50 cm), +Y goes up (0 .. 50 cm).
- Visible light spotlight in the lower-right corner (calibrated automatically).

Usage:
  python track_openfield.py                           # opens GUI video selector
  python track_openfield.py --gui                     # explicitly opens GUI
  python track_openfield.py path/to/OpenField_concatenated.mp4
  python track_openfield.py path/to/folder --skip-existing --workers 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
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
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

ARENA_W_CM = 50.0
ARENA_H_CM = 50.0
MOUSE_Z_CM = 1.5
TOP_K = 4
ST_OCC = TOP_K


@dataclass
class CalibrationData:
    params: np.ndarray  # [f, cx, cy, k1, k2, rx, ry, rz, tx, ty, tz]
    lut_floor: np.ndarray  # (H, W, 2) world cm at Z=0
    lut_mouse: np.ndarray  # (H, W, 2) world cm at Z=1.5
    valid_floor_mask: np.ndarray  # bool (H, W)
    inner_floor_mask: np.ndarray  # bool (H, W)
    spot_cx_cm: float
    spot_cy_cm: float
    spot_r_cm: float
    rmse_px: float
    left_pts: np.ndarray
    right_pts: np.ndarray
    top_pts: np.ndarray
    bot_pts: np.ndarray


def clamp_spot_roi(width: int, height: int) -> Tuple[int, int, int, int]:
    """Lower-right spotlight color ROI (y0, y1, x0, x1)."""
    y0 = max(0, min(height - 1, int(round(330 * height / 480.0))))
    y1 = max(y0 + 1, min(height, int(round(455 * height / 480.0))))
    x0 = max(0, min(width - 1, int(round(415 * width / 640.0))))
    x1 = max(x0 + 1, min(width, int(round(545 * width / 640.0))))
    return y0, y1, x0, x1


def measure_rb(frame: np.ndarray, roi_coords: Tuple[int, int, int, int]) -> float:
    """Fast C mean(R) - mean(B) inside spotlight ROI."""
    y0, y1, x0, x1 = roi_coords
    mean_bgr = cv2.mean(frame[y0:y1, x0:x1])
    return float(mean_bgr[2] - mean_bgr[0])


@dataclass
class BgBank:
    times: np.ndarray       # shape (M,) sorted frame indices
    bgs_roi: np.ndarray     # shape (M, roi_h, roi_w) uint8
    p85s: np.ndarray        # shape (M,) float64
    p15s: np.ndarray        # shape (M,) float64
    epoch_ids: np.ndarray   # shape (M,) int32 contiguous light-epoch id


def sample_backgrounds(
    video_path: Path, n_frames: int, width: int, height: int, n_samples: int = 1200
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass sampling for calibration p90 BGR images and normalized grayscale samples."""
    t0 = time.perf_counter()
    roi_coords = clamp_spot_roi(width, height)
    cy0, cy1 = int(round(80 * height / 480.0)), int(round(400 * height / 480.0))
    cx0, cx1 = int(round(140 * width / 640.0)), int(round(500 * width / 640.0))

    start_idx = min(5, max(0, n_frames - 1))
    sample_indices = np.unique(
        np.linspace(start_idx, max(start_idx, n_frames - 1), min(n_samples, max(1, n_frames - start_idx)), dtype=int)
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    max_s = len(sample_indices)
    samp_gray = np.empty((max_s, height, width), dtype=np.uint8)
    samp_idx = np.empty(max_s, dtype=np.int64)
    samp_rb = np.empty(max_s, dtype=np.float64)
    samp_p85 = np.empty(max_s, dtype=np.float64)
    bgr_subs: List[Tuple[int, np.ndarray, float, float]] = []

    k_valid = 0
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        full_mean = float(gray.mean())
        cur_p85 = float(np.percentile(gray[cy0:cy1, cx0:cx1], 85))
        if full_mean > 160.0 or full_mean < 60.0 or cur_p85 > 235.0 or cur_p85 < 100.0:
            continue
        rb = measure_rb(frame, roi_coords)
        samp_gray[k_valid] = gray
        samp_idx[k_valid] = int(idx)
        samp_rb[k_valid] = rb
        samp_p85[k_valid] = cur_p85
        if k_valid % 2 == 0:
            bgr_subs.append((int(idx), frame, rb, cur_p85))
        k_valid += 1
    cap.release()

    if k_valid < 20:
        raise RuntimeError(f"Too few valid frames sampled ({k_valid}) from {video_path}")

    samp_gray = samp_gray[:k_valid]
    samp_idx = samp_idx[:k_valid]
    samp_rb = samp_rb[:k_valid]
    samp_p85 = samp_p85[:k_valid]

    rb_p10, rb_p90 = float(np.percentile(samp_rb, 10)), float(np.percentile(samp_rb, 90))
    rb_thresh = 0.5 * (rb_p10 + rb_p90) if (rb_p90 - rb_p10) > 10.0 else 8.0
    target_p85 = float(np.median(samp_p85))
    samp_is_light = samp_rb > rb_thresh

    # Normalize all stored grayscale samples in-place to target_p85 via fast uint8 LUT
    ramp = np.arange(256, dtype=np.float32)
    for i in range(k_valid):
        sc = float(np.clip(target_p85 / max(samp_p85[i], 1.0), 0.65, 1.45))
        if abs(sc - 1.0) > 1e-3:
            lut = np.clip(ramp * sc + 0.5, 0.0, 255.0).astype(np.uint8)
            samp_gray[i] = cv2.LUT(samp_gray[i], lut)

    def build_bgr_calib_p90(subs: List[Tuple[int, np.ndarray, float, float]]) -> np.ndarray:
        if len(subs) > 240:
            sel = np.linspace(0, len(subs) - 1, 240, dtype=int)
            subs = [subs[j] for j in sel]
        stack = np.stack([item[1] for item in subs], axis=0)
        scales = np.array(
            [float(np.clip(target_p85 / max(item[3], 1.0), 0.65, 1.45)) for item in subs],
            dtype=np.float32,
        )[:, None, None, None]
        bg_out = np.empty((height, width, 3), dtype=np.uint8)
        stripe = 80
        for sy0 in range(0, height, stripe):
            sy1 = min(height, sy0 + stripe)
            blk = stack[:, sy0:sy1, :, :].astype(np.float32) * scales
            np.clip(blk, 0.0, 255.0, out=blk)
            p90 = np.percentile(blk, 90, axis=0)
            bg_out[sy0:sy1, :, :] = np.clip(p90 + 0.5, 0.0, 255.0).astype(np.uint8)
        return bg_out

    dark_subs = [b for b in bgr_subs if b[2] <= rb_thresh]
    light_subs = [b for b in bgr_subs if b[2] > rb_thresh]
    if not dark_subs:
        dark_subs = bgr_subs

    bg_dark_calib = build_bgr_calib_p90(dark_subs)
    bg_light_calib = build_bgr_calib_p90(light_subs) if len(light_subs) >= 15 else bg_dark_calib.copy()
    del bgr_subs

    print(
        f"[Calib/BG] single-pass sampled {k_valid} valid frames in {time.perf_counter()-t0:.1f}s | "
        f"rb_p10={rb_p10:+.1f}, rb_p90={rb_p90:+.1f}, rb_thresh={rb_thresh:+.1f} | "
        f"target_p85={target_p85:.1f} (dark={int((~samp_is_light).sum())}, light={int(samp_is_light.sum())})"
    )
    return bg_dark_calib, bg_light_calib, rb_thresh, samp_idx, samp_is_light, samp_gray


def _repair_local_bg_holes(
    loc_u8: np.ndarray,
    glob_p95_f: np.ndarray,
    g_spike: np.ndarray,
) -> np.ndarray:
    """Restore compact dark depressions where an immobile mouse was absorbed into the local p90 bank."""
    loc_f = loc_u8.astype(np.float32)
    diff_gl = glob_p95_f - loc_f
    # Two-step robust smooth illumination drift so compact mouse holes do not pull drift upward
    d0 = cv2.GaussianBlur(diff_gl, (0, 0), 45)
    drift = cv2.GaussianBlur(np.minimum(diff_gl, d0 + 1.5), (0, 0), 30)
    hole = diff_gl - drift
    loc_dip = cv2.GaussianBlur(loc_f, (0, 0), 21) - loc_f
    # Case A: dark corner/wall absorbed mouse (excludes 135-160 lamp reflection lobes)
    case_a = (hole > 3.0) & (loc_f < 92.0) & (glob_p95_f < 110.0) & (g_spike < 9.0)
    # Case B: open-floor absorbed mouse (sharp compact dark depression in loc_f itself)
    case_b = (hole > 10.0) & (loc_dip > 18.0) & (g_spike < 6.0)
    rep = np.where(case_a | case_b, np.minimum(hole, np.maximum(0.0, diff_gl)), 0.0)
    return np.clip(loc_f + rep + 0.5, 0.0, 255.0).astype(np.uint8)


def build_local_bg_bank(
    samp_idx: np.ndarray,
    samp_is_light: np.ndarray,
    samp_gray_norm: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    in_ys: np.ndarray,
    in_xs: np.ndarray,
) -> Tuple[BgBank, BgBank]:
    """Build epoch-aware temporally local p90 background banks for DARK and LIGHT states."""
    t0 = time.perf_counter()
    clean_light = median_filter(samp_is_light.astype(np.uint8), size=3) > 0
    roi_gray = samp_gray_norm[:, y0:y1, x0:x1]
    in_ys_roi = in_ys - y0
    in_xs_roi = in_xs - x0

    # Session-wide p95 references per light state to repair stationary-mouse holes in local keyframes
    dark_all = roi_gray[~clean_light] if int((~clean_light).sum()) >= 25 else roi_gray
    light_all = roi_gray[clean_light] if int(clean_light.sum()) >= 25 else roi_gray
    glob_dark_p95 = np.percentile(dark_all, 95, axis=0).astype(np.float32)
    glob_light_p95 = np.percentile(light_all, 95, axis=0).astype(np.float32)
    dark_spike = glob_dark_p95 - cv2.GaussianBlur(glob_dark_p95, (0, 0), 21)
    light_spike = glob_light_p95 - cv2.GaussianBlur(glob_light_p95, (0, 0), 21)

    # Identify contiguous same-light epochs across sampled indices
    n_s = len(clean_light)
    epochs: List[Tuple[bool, int, int]] = []
    es = 0
    for i in range(1, n_s + 1):
        if i == n_s or clean_light[i] != clean_light[es]:
            epochs.append((bool(clean_light[es]), es, i - 1))
            es = i

    dark_entries: List[Tuple[int, np.ndarray, float, float, int]] = []
    light_entries: List[Tuple[int, np.ndarray, float, float, int]] = []

    for ep_id, (ep_light, start_s, end_s) in enumerate(epochs):
        ep_positions = np.arange(start_s, end_s + 1, dtype=np.int64)
        ep_start_f = int(samp_idx[start_s])
        ep_end_f = int(samp_idx[end_s])
        span = max(0, ep_end_f - ep_start_f)
        n_kf = max(2, int(round(span / 5400.0)) + 1) if span > 0 else 1
        kf_times = np.unique(np.linspace(ep_start_f, ep_end_f, n_kf, dtype=int))
        g_ref = glob_light_p95 if ep_light else glob_dark_p95
        g_spike = light_spike if ep_light else dark_spike

        ep_frames = samp_idx[ep_positions]
        for kf_t in kf_times:
            dists = np.abs(ep_frames - int(kf_t))
            win_pos = ep_positions[dists <= 3600]
            if len(win_pos) < 25:
                order = np.argsort(dists)
                win_pos = ep_positions[order[: min(25, len(ep_positions))]]
            bg_roi = np.clip(np.percentile(roi_gray[win_pos], 90, axis=0) + 0.5, 0.0, 255.0).astype(np.uint8)
            bg_roi = _repair_local_bg_holes(bg_roi, g_ref, g_spike)
            rvals = bg_roi[in_ys_roi, in_xs_roi]
            bg_p85 = float(np.percentile(rvals, 85))
            bg_p15 = float(np.percentile(rvals, 15))
            entry = (int(kf_t), bg_roi, bg_p85, bg_p15, ep_id)
            if ep_light:
                light_entries.append(entry)
            else:
                dark_entries.append(entry)

    def pack_bank(entries: List[Tuple[int, np.ndarray, float, float, int]]) -> BgBank:
        entries.sort(key=lambda e: e[0])
        return BgBank(
            times=np.array([e[0] for e in entries], dtype=np.int64),
            bgs_roi=np.stack([e[1] for e in entries], axis=0),
            p85s=np.array([e[2] for e in entries], dtype=np.float64),
            p15s=np.array([e[3] for e in entries], dtype=np.float64),
            epoch_ids=np.array([e[4] for e in entries], dtype=np.int32),
        )

    if not dark_entries:
        dark_entries = light_entries
    dark_bank = pack_bank(dark_entries)
    light_bank = pack_bank(light_entries) if light_entries else dark_bank
    print(
        f"[Calib/Bank] Built local p90 bank in {time.perf_counter()-t0:.1f}s | "
        f"epochs={len(epochs)} | DARK keyframes={len(dark_bank.times)}, LIGHT keyframes={len(light_bank.times)}"
    )
    return dark_bank, light_bank


def interp_bank(bank: BgBank, t: int) -> Tuple[np.ndarray, float, float]:
    """Interpolate local reference background within the same contiguous epoch."""
    times = bank.times
    if len(times) == 1 or t <= int(times[0]):
        return bank.bgs_roi[0], float(bank.p85s[0]), float(bank.p15s[0])
    if t >= int(times[-1]):
        return bank.bgs_roi[-1], float(bank.p85s[-1]), float(bank.p15s[-1])

    k1 = int(np.searchsorted(times, t, side="right"))
    k0 = k1 - 1
    t0, t1 = int(times[k0]), int(times[k1])
    if t == t0:
        return bank.bgs_roi[k0], float(bank.p85s[k0]), float(bank.p15s[k0])

    # Never blend across different epochs or >10,000-frame intervening gaps
    if bank.epoch_ids[k0] != bank.epoch_ids[k1] or (t1 - t0) > 10000:
        k_near = k0 if (t - t0) <= (t1 - t) else k1
        return bank.bgs_roi[k_near], float(bank.p85s[k_near]), float(bank.p15s[k_near])

    w1 = float(t - t0) / float(t1 - t0)
    bg = cv2.addWeighted(bank.bgs_roi[k0], 1.0 - w1, bank.bgs_roi[k1], w1, 0.0)
    p85 = (1.0 - w1) * float(bank.p85s[k0]) + w1 * float(bank.p85s[k1])
    p15 = (1.0 - w1) * float(bank.p15s[k0]) + w1 * float(bank.p15s[k1])
    return bg, p85, p15


def refine_grad_peak(arr: np.ndarray, lo: int, hi: int, sign: int) -> Tuple[float, float]:
    """Parabolic sub-pixel peak localization along a 1D derivative profile."""
    sub = arr[lo:hi] * sign
    k = int(np.argmax(sub))
    idx = float(lo + k)
    val = float(sub[k])
    if 0 < k < len(sub) - 1:
        y0, y1, y2 = float(sub[k - 1]), float(sub[k]), float(sub[k + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-6:
            idx += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return idx, val


def reject_quad_outliers(pts: np.ndarray, dep_axis: int) -> np.ndarray:
    """Reject edge points deviating > 3 * MAD from a robust 2nd-order polynomial fit."""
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
    return pts[keep] if keep.sum() >= 8 else pts


def project_world_to_img(world_xy: np.ndarray, p: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
    f, cx, cy, k1, k2, rx, ry, rz, tx, ty, tz = p
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    obj = np.column_stack([world_xy, np.full(len(world_xy), z_plane, dtype=np.float64)])
    img, _ = cv2.projectPoints(
        obj, np.array([rx, ry, rz], dtype=np.float64), np.array([tx, ty, tz], dtype=np.float64), K, dist
    )
    return img.reshape(-1, 2)


def unproject_img_to_world(pts: np.ndarray, p: np.ndarray, z_plane: float = 0.0) -> np.ndarray:
    f, cx, cy, k1, k2, rx, ry, rz, tx, ty, tz = p
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    R, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    t = np.array([tx, ty, tz], dtype=np.float64)
    und = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    rays = np.column_stack([und, np.ones(len(und), dtype=np.float64)])
    H_w2c = np.column_stack([R[:, 0], R[:, 1], t + z_plane * R[:, 2]])
    H_c2w = np.linalg.inv(H_w2c)
    w = (H_c2w @ rays.T).T
    return w[:, :2] / w[:, 2:3]


def calibrate_arena(bg_dark: np.ndarray, bg_light: np.ndarray) -> CalibrationData:
    """Extract curved floor boundaries via Sobel gradients and fit pinhole + radial distortion."""
    H, W = bg_dark.shape[:2]
    gray = cv2.cvtColor(bg_dark, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)

    left_raw, right_raw, top_raw, bot_raw = [], [], [], []
    for y in range(40, 436, 4):
        lx, lv = refine_grad_peak(gx[y, :], 70, 136, +1)
        rx, rv = refine_grad_peak(gx[y, :], 510, 581, -1)
        if lv > 100.0:
            left_raw.append((lx, float(y)))
        if rv > 100.0:
            right_raw.append((rx, float(y)))
    for x in range(130, 511, 4):
        ty, tv = refine_grad_peak(gy[:, x], 2, 46, +1)
        by, bv = refine_grad_peak(gy[:, x], 430, 477, -1)
        if tv > 100.0:
            top_raw.append((float(x), ty))
        if bv > 100.0:
            bot_raw.append((float(x), by))

    left_pts = reject_quad_outliers(np.array(left_raw, dtype=np.float64), dep_axis=0)
    right_pts = reject_quad_outliers(np.array(right_raw, dtype=np.float64), dep_axis=0)
    top_pts = reject_quad_outliers(np.array(top_raw, dtype=np.float64), dep_axis=1)
    bot_pts = reject_quad_outliers(np.array(bot_raw, dtype=np.float64), dep_axis=1)

    if min(len(left_pts), len(right_pts), len(top_pts), len(bot_pts)) < 20:
        raise RuntimeError(
            f"Insufficient floor boundary edge points: L={len(left_pts)}, R={len(right_pts)}, "
            f"T={len(top_pts)}, B={len(bot_pts)}"
        )

    def eval_residuals(
        p: np.ndarray, l_pts: np.ndarray, r_pts: np.ndarray, t_pts: np.ndarray, b_pts: np.ndarray
    ) -> np.ndarray:
        wL = unproject_img_to_world(l_pts, p, z_plane=0.0)
        wR = unproject_img_to_world(r_pts, p, z_plane=0.0)
        wT = unproject_img_to_world(t_pts, p, z_plane=0.0)
        wB = unproject_img_to_world(b_pts, p, z_plane=0.0)
        pL = project_world_to_img(np.column_stack([np.zeros(len(wL)), wL[:, 1]]), p) - l_pts
        pR = project_world_to_img(np.column_stack([np.full(len(wR), ARENA_W_CM), wR[:, 1]]), p) - r_pts
        pT = project_world_to_img(np.column_stack([wT[:, 0], np.full(len(wT), ARENA_H_CM)]), p) - t_pts
        pB = project_world_to_img(np.column_stack([wB[:, 0], np.zeros(len(wB))]), p) - b_pts
        return np.concatenate([pL.ravel(), pR.ravel(), pT.ravel(), pB.ravel()])

    p0 = np.array([580.0, 320.0, 240.0, -0.35, 0.10, np.pi, 0.0, 0.0, -25.0, 25.0, 65.0], dtype=np.float64)
    lo = np.array([350.0, 260.0, 180.0, -0.95, -0.5, 2.6, -0.4, -0.4, -75.0, -25.0, 55.0], dtype=np.float64)
    hi = np.array([900.0, 380.0, 300.0, 0.05, 0.7, 3.7, 0.4, 0.4, 25.0, 75.0, 140.0], dtype=np.float64)

    res = least_squares(
        eval_residuals, p0, args=(left_pts, right_pts, top_pts, bot_pts),
        method="trf", bounds=(lo, hi), loss="soft_l1", f_scale=1.0,
    )
    err1 = eval_residuals(res.x, left_pts, right_pts, top_pts, bot_pts).reshape(-1, 2)
    d1 = np.linalg.norm(err1, axis=1)
    nL, nR, nT = len(left_pts), len(right_pts), len(top_pts)
    kL = d1[:nL] <= 3.0
    kR = d1[nL : nL + nR] <= 3.0
    kT = d1[nL + nR : nL + nR + nT] <= 3.0
    kB = d1[nL + nR + nT :] <= 3.0

    left_in, right_in, top_in, bot_in = left_pts[kL], right_pts[kR], top_pts[kT], bot_pts[kB]
    n_init = len(d1)
    n_inliers = len(left_in) + len(right_in) + len(top_in) + len(bot_in)
    n_trimmed = n_init - n_inliers
    if min(len(left_in), len(right_in), len(top_in), len(bot_in)) < 20 or (n_inliers / float(n_init)) < 0.75:
        raise RuntimeError(
            f"Insufficient floor boundary inliers after trimming ({n_inliers}/{n_init}): "
            f"L={len(left_in)}, R={len(right_in)}, T={len(top_in)}, B={len(bot_in)}"
        )

    if n_trimmed > 0:
        left_pts, right_pts, top_pts, bot_pts = left_in, right_in, top_in, bot_in
        res = least_squares(
            eval_residuals, res.x, args=(left_pts, right_pts, top_pts, bot_pts),
            method="trf", bounds=(lo, hi), loss="soft_l1", f_scale=1.0,
        )

    p = res.x
    err = eval_residuals(p, left_pts, right_pts, top_pts, bot_pts).reshape(-1, 2)
    dists = np.linalg.norm(err, axis=1)
    rmse_px = float(np.sqrt(np.mean(dists ** 2)))
    R, _ = cv2.Rodrigues(p[5:8])
    cam_pos = -R.T @ p[8:11]
    print(
        f"[Calib/Geom] L={len(left_pts)}, R={len(right_pts)}, T={len(top_pts)}, B={len(bot_pts)} "
        f"(trimmed={n_trimmed}) | f={p[0]:.1f} cx={p[1]:.1f} cy={p[2]:.1f} k1={p[3]:.4f} k2={p[4]:.4f} | "
        f"cam=({cam_pos[0]:.1f}, {cam_pos[1]:.1f}, {cam_pos[2]:.1f}) cm | "
        f"RMSE={rmse_px:.3f} px, med={np.median(dists):.3f}, p95={np.percentile(dists,95):.3f}, max={dists.max():.3f}"
    )
    if rmse_px >= 1.5:
        raise RuntimeError(f"Calibration pixel RMSE too high: {rmse_px:.3f} px >= 1.5 px")

    yy, xx = np.mgrid[0:H, 0:W]
    pix = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
    lut_floor = unproject_img_to_world(pix, p, z_plane=0.0).reshape(H, W, 2).astype(np.float32)
    lut_mouse = unproject_img_to_world(pix, p, z_plane=MOUSE_Z_CM).reshape(H, W, 2).astype(np.float32)

    valid_floor = (
        (lut_floor[:, :, 0] >= 0.0)
        & (lut_floor[:, :, 0] <= ARENA_W_CM)
        & (lut_floor[:, :, 1] >= 0.0)
        & (lut_floor[:, :, 1] <= ARENA_H_CM)
    )
    inner_floor = (
        (lut_floor[:, :, 0] >= 5.0)
        & (lut_floor[:, :, 0] <= ARENA_W_CM - 5.0)
        & (lut_floor[:, :, 1] >= 5.0)
        & (lut_floor[:, :, 1] <= ARENA_H_CM - 5.0)
    )

    # Fit lower-right spotlight circle in world cm
    spot_cx, spot_cy, spot_r = 44.9, 5.7, 12.5
    rb_l = bg_light[:, :, 2].astype(np.float32) - bg_light[:, :, 0].astype(np.float32)
    rb_d = bg_dark[:, :, 2].astype(np.float32) - bg_dark[:, :, 0].astype(np.float32)
    spot_diff = rb_l - rb_d
    if float(np.percentile(spot_diff[valid_floor], 95)) > 10.0:
        ring = (
            valid_floor
            & (spot_diff > 10.0)
            & (spot_diff < 18.0)
            & (lut_floor[:, :, 0] < ARENA_W_CM - 1.5)
            & (lut_floor[:, :, 1] > 1.5)
        )
        rpts = lut_floor[ring].astype(np.float64)
        if len(rpts) >= 25:
            def cres_fn(c: np.ndarray) -> np.ndarray:
                return np.hypot(rpts[:, 0] - c[0], rpts[:, 1] - c[1]) - c[2]

            cres = least_squares(
                cres_fn,
                np.array([44.0, 8.0, 13.0]),
                bounds=([35.0, 0.0, 6.0], [50.0, 15.0, 22.0]),
                loss="soft_l1",
                f_scale=0.5,
            )
            spot_cx, spot_cy, spot_r = [float(v) for v in cres.x]
    print(f"[Calib/Spot] circle center=({spot_cx:.2f}, {spot_cy:.2f}) cm, radius={spot_r:.2f} cm")

    return CalibrationData(
        params=p,
        lut_floor=lut_floor,
        lut_mouse=lut_mouse,
        valid_floor_mask=valid_floor,
        inner_floor_mask=inner_floor,
        spot_cx_cm=spot_cx,
        spot_cy_cm=spot_cy,
        spot_r_cm=spot_r,
        rmse_px=rmse_px,
        left_pts=left_pts,
        right_pts=right_pts,
        top_pts=top_pts,
        bot_pts=bot_pts,
    )


def save_calib_verify(bg_light: np.ndarray, calib: CalibrationData, out_path: Path) -> None:
    """Save calibration overlay (distorted grid + spotlight fit) beside undistorted floor warp."""
    overlay = bg_light.copy()
    for val in range(0, 51, 5):
        s = np.linspace(0.0, ARENA_W_CM, 80)
        c = np.full_like(s, float(val))
        col = (0, 255, 0) if val in (0, 50) else (0, 220, 255)
        th = 2 if val in (0, 50) else 1
        pts_h = project_world_to_img(np.column_stack([s, c]), calib.params).astype(np.int32)
        pts_v = project_world_to_img(np.column_stack([c, s]), calib.params).astype(np.int32)
        cv2.polylines(overlay, [pts_h], False, col, th, cv2.LINE_AA)
        cv2.polylines(overlay, [pts_v], False, col, th, cv2.LINE_AA)

    for arr in (calib.left_pts, calib.right_pts, calib.top_pts, calib.bot_pts):
        for x, y in arr[::3]:
            cv2.circle(overlay, (int(round(x)), int(round(y))), 2, (255, 0, 255), -1)

    th_a = np.linspace(0.0, 2.0 * np.pi, 140)
    cxy = np.column_stack(
        [calib.spot_cx_cm + calib.spot_r_cm * np.cos(th_a), calib.spot_cy_cm + calib.spot_r_cm * np.sin(th_a)]
    )
    in_b = (cxy[:, 0] >= 0.0) & (cxy[:, 0] <= ARENA_W_CM) & (cxy[:, 1] >= 0.0) & (cxy[:, 1] <= ARENA_H_CM)
    if np.any(in_b):
        cimg = project_world_to_img(cxy[in_b], calib.params).astype(np.int32)
        cv2.polylines(overlay, [cimg], False, (0, 0, 255), 2, cv2.LINE_AA)

    # Side-by-side undistorted 480x480 floor warp (Z=0)
    size = 480
    gx, gy = np.meshgrid(np.linspace(0.0, ARENA_W_CM, size), np.linspace(ARENA_H_CM, 0.0, size))
    grid_w = np.column_stack([gx.ravel(), gy.ravel()])
    src_px = project_world_to_img(grid_w, calib.params, z_plane=0.0).reshape(size, size, 2).astype(np.float32)
    warped = cv2.remap(bg_light, src_px[:, :, 0], src_px[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    for cm in range(10, 50, 10):
        px = int(round(cm / ARENA_W_CM * (size - 1)))
        py = int(round((ARENA_H_CM - cm) / ARENA_H_CM * (size - 1)))
        cv2.line(warped, (px, 0), (px, size - 1), (0, 220, 255), 1)
        cv2.line(warped, (0, py), (size - 1, py), (0, 220, 255), 1)
    cv2.putText(
        overlay,
        f"RMSE={calib.rmse_px:.3f}px  Spot=({calib.spot_cx_cm:.1f},{calib.spot_cy_cm:.1f}) r={calib.spot_r_cm:.1f}cm",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.putText(warped, "Undistorted 50x50 cm (Z=0)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.hstack([overlay, warped]))
    print(f"[Calib] Saved verification image: {out_path}")


def lookup_world_bilinear(lut: np.ndarray, cx: float, cy: float) -> Tuple[float, float]:
    """Bilinearly sample (H, W, 2) world coordinate LUT at sub-pixel image location."""
    H, W = lut.shape[:2]
    x = float(np.clip(cx, 0.0, W - 1.001))
    y = float(np.clip(cy, 0.0, H - 1.001))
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


def load_timestamps(folder: Path, n_frames: int, fps: float) -> np.ndarray:
    """Compute effective per-frame dt_eff[t] from FrameTimestamps.csv when valid."""
    dt_eff = np.full(n_frames, 1.0 / fps, dtype=np.float64)
    ts_path = folder / "FrameTimestamps.csv"
    if not ts_path.is_file():
        return dt_eff
    df = pd.read_csv(ts_path)
    valid = df[df.iloc[:, 1] > 0.0]
    if len(valid) < n_frames:
        print(f"[Warn] FrameTimestamps.csv has only {len(valid)} positive rows < {n_frames}; using uniform 1/fps.")
        return dt_eff
    t_arr = valid.iloc[:n_frames, 1].to_numpy(dtype=np.float64)
    diffs = np.diff(t_arr)
    dt_eff[1:] = np.clip(diffs, 1.0 / fps, 2.0)
    n_stutters = int((dt_eff > 0.25).sum())
    print(f"[Timestamps] Loaded {ts_path.name}: {n_stutters} stutter gaps > 0.25s (max dt={dt_eff.max():.3f}s)")
    return dt_eff


def pass1_extract_candidates(
    video_path: Path,
    n_frames: int,
    width: int,
    height: int,
    samp_idx: np.ndarray,
    samp_is_light: np.ndarray,
    samp_gray_norm: np.ndarray,
    rb_thresh: float,
    calib: CalibrationData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast sequential pass extracting top-K dark mouse blobs per frame using local p90 bg banks."""
    t0 = time.perf_counter()
    roi_coords = clamp_spot_roi(width, height)
    valid_u8 = calib.valid_floor_mask.astype(np.uint8) * 255

    ys_f, xs_f = np.where(calib.valid_floor_mask)
    y0 = max(0, int(ys_f.min()) - 2)
    y1 = min(height, int(ys_f.max()) + 3)
    x0 = max(0, int(xs_f.min()) - 2)
    x1 = min(width, int(xs_f.max()) + 3)

    valid_roi = valid_u8[y0:y1, x0:x1]

    # Strided 4x4 grid inside inner_floor_mask for fast bincount 85th percentile illumination gain
    sub_mask = calib.inner_floor_mask[y0:y1:4, x0:x1:4]
    in_ys_s, in_xs_s = np.where(sub_mask)
    in_ys = in_ys_s * 4 + y0
    in_xs = in_xs_s * 4 + x0
    n_in = len(in_ys)
    p15_rank = 0.15 * n_in
    p85_rank = 0.85 * n_in

    dark_bank, light_bank = build_local_bg_bank(
        samp_idx, samp_is_light, samp_gray_norm, y0, y1, x0, x1, in_ys, in_xs
    )

    cand_x = np.full((n_frames, TOP_K), np.nan, dtype=np.float32)
    cand_y = np.full((n_frames, TOP_K), np.nan, dtype=np.float32)
    cand_q = np.full((n_frames, TOP_K), -1e9, dtype=np.float32)
    cand_n = np.zeros(n_frames, dtype=np.int16)
    rb_raw = np.zeros(n_frames, dtype=np.float32)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    b_ramp = np.arange(256, dtype=np.float32)
    thresh_u8_lut = np.clip(
        0.13 * b_ramp + 0.0024 * np.maximum(0.0, b_ramp - 102.0) ** 2 + 0.5,
        10.0,
        44.0,
    ).astype(np.uint8)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Pass 1: {video_path}")

    prev_light: Optional[bool] = None
    prev_mean = -100.0
    ref_bg_roi = dark_bank.bgs_roi[0]
    ref_p85 = float(dark_bank.p85s[0])
    ref_p15 = float(dark_bank.p15s[0])
    cur_p85 = ref_p85
    cur_p15 = ref_p15
    scaled_bg_roi = ref_bg_roi
    thresh_roi = cv2.LUT(scaled_bg_roi, thresh_u8_lut)
    force_gain_refresh = True

    for t in range(n_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        rb = measure_rb(frame, roi_coords)
        rb_raw[t] = rb
        is_light = rb > rb_thresh

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        full_mean = float(cv2.mean(gray)[0])
        vals = gray[in_ys, in_xs]
        cur_mean = float(vals.mean())

        need_bank = (t == 0) or (t % 300 == 0) or (is_light != prev_light)
        if need_bank:
            active_bank = light_bank if is_light else dark_bank
            ref_bg_roi, ref_p85, ref_p15 = interp_bank(active_bank, t)
            force_gain_refresh = True

        need_gain = need_bank or force_gain_refresh or (t <= 5) or (t % 10 == 0) or (abs(cur_mean - prev_mean) > 4.0)
        if need_gain or (full_mean > 160.0) or (full_mean < 60.0):
            hist = np.bincount(vals, minlength=256)
            cdf = np.cumsum(hist)
            cur_p15 = float(np.searchsorted(cdf, p15_rank))
            cur_p85 = float(np.searchsorted(cdf, p85_rank))

        if full_mean > 160.0 or full_mean < 60.0 or cur_p85 > 235.0 or cur_p85 < 100.0:
            prev_light = is_light
            prev_mean = cur_mean
            force_gain_refresh = True
            continue

        if need_gain:
            denom = max(ref_p85 - ref_p15, 25.0)
            slope = float(np.clip((cur_p85 - cur_p15) / denom, 0.75, 1.25))
            offset = float(np.clip(cur_p85 - slope * ref_p85, -45.0, 45.0))
            lut = np.clip(b_ramp * slope + offset + 0.5, 0.0, 255.0).astype(np.uint8)
            scaled_bg_roi = cv2.LUT(ref_bg_roi, lut)
            thresh_roi = cv2.LUT(scaled_bg_roi, thresh_u8_lut)
            force_gain_refresh = False

        prev_light = is_light
        prev_mean = cur_mean

        cur_roi = gray[y0:y1, x0:x1]
        diff_u8 = cv2.subtract(scaled_bg_roi, cur_roi)
        mask = cv2.compare(diff_u8, thresh_roi, cv2.CMP_GT)
        mask = cv2.bitwise_and(mask, valid_roi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)

        nlab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if nlab <= 1:
            continue

        blobs: List[Tuple[float, float, float]] = []
        for lab in range(1, nlab):
            area = int(stats[lab, cv2.CC_STAT_AREA])
            if area < 55 or area > 4500:
                continue
            bx = int(stats[lab, cv2.CC_STAT_LEFT])
            by = int(stats[lab, cv2.CC_STAT_TOP])
            bw = int(stats[lab, cv2.CC_STAT_WIDTH])
            bh = int(stats[lab, cv2.CC_STAT_HEIGHT])

            bmask = (labels[by : by + bh, bx : bx + bw] == lab).astype(np.uint8) * 255
            core = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, k5)
            core_area = cv2.countNonZero(core)
            if area >= 100 and core_area < 35:
                continue
            if core_area >= 35:
                use_m = core > 0
                eval_area = core_area
            else:
                use_m = bmask > 0
                eval_area = area

            dpatch = diff_u8[by : by + bh, bx : bx + bw]
            weights = dpatch[use_m].astype(np.float64)
            wsum = float(weights.sum())
            if wsum <= 0.0:
                continue
            bpatch = scaled_bg_roi[by : by + bh, bx : bx + bw]
            bg_vals = bpatch[use_m].astype(np.float64)
            mean_bg = float(bg_vals.mean())
            mean_rel = float((weights / np.maximum(bg_vals, 80.0)).mean())
            pys, pxs = np.where(use_m)
            cx_px = x0 + bx + float((pxs * weights).sum() / wsum)
            cy_px = y0 + by + float((pys * weights).sum() / wsum)

            x_cm, y_cm = lookup_world_bilinear(calib.lut_mouse, cx_px, cy_px)
            wall_dist = min(x_cm, ARENA_W_CM - x_cm, y_cm, ARENA_H_CM - y_cm)

            # Quality score: relative contrast + glare suppression + morphology-aware area score
            dark_score = min(mean_rel, 0.50) / 0.14
            if mean_bg > 140.0 and mean_rel < 0.21:
                dark_score -= 1.8
            if 220 <= eval_area <= 1600:
                area_score = 2.5
            elif eval_area > 1600:
                area_score = max(0.0, 2.5 - (eval_area - 1600) / 800.0)
            elif eval_area < 140:
                near_wall_score = 0.8 + 1.7 * max(0, eval_area - 55) / 165.0
                open_pen = -1.5
                if wall_dist < 4.5:
                    area_score = near_wall_score
                elif wall_dist >= 6.0:
                    area_score = open_pen
                else:
                    alpha = (wall_dist - 4.5) / 1.5
                    area_score = (1.0 - alpha) * near_wall_score + alpha * open_pen
            else:  # 140 <= eval_area < 220
                near_wall_score = 0.8 + 1.7 * (eval_area - 55) / 165.0
                center_score = 2.5 * (eval_area - 140) / 80.0
                if wall_dist < 4.5:
                    area_score = near_wall_score
                elif wall_dist >= 6.0:
                    area_score = center_score
                else:
                    alpha = (wall_dist - 4.5) / 1.5
                    area_score = (1.0 - alpha) * near_wall_score + alpha * center_score

            q = dark_score + area_score
            blobs.append((q, x_cm, y_cm))

        if blobs:
            blobs.sort(key=lambda b: b[0], reverse=True)
            k_keep = min(len(blobs), TOP_K)
            cand_n[t] = k_keep
            for k in range(k_keep):
                cand_q[t, k], cand_x[t, k], cand_y[t, k] = blobs[k]

        if (t + 1) % 20000 == 0 or t == n_frames - 1:
            dt_s = time.perf_counter() - t0
            print(f"[Pass 1] {t+1}/{n_frames} ({100.0*(t+1)/n_frames:.1f}%) @ {(t+1)/max(dt_s,1e-6):.0f} fps")

    cap.release()
    light_bool = median_filter((rb_raw > rb_thresh).astype(np.uint8), size=9) > 0
    return cand_x, cand_y, cand_q, cand_n, light_bool


def solve_viterbi(
    cand_x: np.ndarray,
    cand_y: np.ndarray,
    cand_q: np.ndarray,
    cand_n: np.ndarray,
    dt_eff: np.ndarray,
    fps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global non-teleporting Viterbi DP + minimum-jerk gap fill + segmented Savitzky-Golay."""
    t0 = time.perf_counter()
    n_frames = len(cand_n)
    n_states = TOP_K + 1  # 0..TOP_K-1 detections + ST_OCC

    max_step = np.where(
        dt_eff <= 0.15,
        8.0,
        np.minimum(48.0, np.maximum(8.0, 80.0 * dt_eff)),
    )
    frame_equiv = np.maximum(1.0, dt_eff * fps)

    dp = np.full((n_frames, n_states), np.inf, dtype=np.float64)
    back = np.full((n_frames, n_states), -1, dtype=np.int8)

    # Track the spatial position, run length, and verified-track anchor flag carried by ST_OCC
    STARTUP_FRAMES = 5
    occ_x = np.full(n_frames, ARENA_W_CM * 0.5, dtype=np.float64)
    occ_y = np.full(n_frames, ARENA_H_CM * 0.5, dtype=np.float64)
    occ_len = np.zeros(n_frames, dtype=np.int32)
    occ_anchored = np.zeros(n_frames, dtype=bool)

    if cand_n[0] > 0:
        for k in range(int(cand_n[0])):
            dp[0, k] = -float(cand_q[0, k])
        occ_x[0], occ_y[0] = float(cand_x[0, 0]), float(cand_y[0, 0])
    dp[0, ST_OCC] = 2.5
    occ_len[0] = 1
    occ_anchored[0] = False

    INF = 1e18
    for t in range(1, n_frames):
        nk = int(cand_n[t])
        pk = int(cand_n[t - 1])
        ms = float(max_step[t])
        feq = float(frame_equiv[t])
        startup_jump = (t == 1) or (t <= STARTUP_FRAMES and (pk == 0 or dt_eff[t] > 0.15))
        ms_eff = 75.0 if startup_jump else ms

        # Visible -> Visible and ST_OCC -> Visible transitions
        p_occ_cost = float(dp[t - 1, ST_OCC])
        p_ox = float(occ_x[t - 1])
        p_oy = float(occ_y[t - 1])
        p_olen = int(occ_len[t - 1])
        p_anchored = bool(occ_anchored[t - 1])
        occ_reach = min(30.0, 3.5 * p_olen + ms)

        for j in range(nk):
            xj = float(cand_x[t, j])
            yj = float(cand_y[t, j])
            qj = float(cand_q[t, j])
            best_c = INF
            best_p = -1

            for i in range(pk):
                pc = float(dp[t - 1, i])
                if pc >= INF * 0.5:
                    continue
                d = float(np.hypot(xj - float(cand_x[t - 1, i]), yj - float(cand_y[t - 1, i])))
                if d <= ms_eff:
                    c = pc if startup_jump else (pc + 0.15 * (d / feq) ** 2)
                    if c < best_c:
                        best_c = c
                        best_p = i

            if p_occ_cost < INF * 0.5:
                d_occ = float(np.hypot(xj - p_ox, yj - p_oy))
                if not p_anchored:
                    c = p_occ_cost
                    if c < best_c:
                        best_c = c
                        best_p = ST_OCC
                elif d_occ <= occ_reach:
                    c = p_occ_cost + 0.10 * d_occ
                    if c < best_c:
                        best_c = c
                        best_p = ST_OCC
                elif p_olen >= 45 and qj > 3.6:
                    c = p_occ_cost + 6.0 + 0.05 * d_occ
                    if c < best_c:
                        best_c = c
                        best_p = ST_OCC

            if best_p >= 0:
                dp[t, j] = best_c - qj
                back[t, j] = best_p

        # Visible -> ST_OCC and ST_OCC -> ST_OCC transitions
        best_oc = INF
        best_op = -1
        best_ox, best_oy, best_ol = p_ox, p_oy, min(p_olen + 1, 1000)
        best_oa = p_anchored

        for i in range(pk):
            pc = float(dp[t - 1, i])
            if pc >= INF * 0.5:
                continue
            c = pc + 1.5
            if c < best_oc:
                best_oc = c
                best_op = i
                best_ox = float(cand_x[t - 1, i])
                best_oy = float(cand_y[t - 1, i])
                best_ol = 1
                best_oa = True

        if p_occ_cost < INF * 0.5 and p_olen < 90:
            c = p_occ_cost + 0.2
            if c < best_oc:
                best_oc = c
                best_op = ST_OCC
                best_ox, best_oy = p_ox, p_oy
                best_ol = min(p_olen + 1, 1000)
                best_oa = p_anchored

        if best_op == -1 and p_occ_cost < INF * 0.5:
            # Keep alive on degenerate all-occluded edge case
            best_oc = p_occ_cost + 2.5
            best_op = ST_OCC
            best_ox, best_oy = p_ox, p_oy
            best_ol = min(p_olen + 1, 1000)
            best_oa = p_anchored

        dp[t, ST_OCC] = best_oc + 2.5
        back[t, ST_OCC] = best_op
        occ_x[t], occ_y[t], occ_len[t] = best_ox, best_oy, best_ol
        occ_anchored[t] = best_oa

    # Backtrack
    states = np.empty(n_frames, dtype=np.int8)
    cur = int(np.argmin(dp[n_frames - 1]))
    states[n_frames - 1] = cur
    for t in range(n_frames - 1, 0, -1):
        cur = int(back[t, cur])
        if cur < 0:
            cur = ST_OCC
        states[t - 1] = cur

    raw_x = np.full(n_frames, np.nan, dtype=np.float64)
    raw_y = np.full(n_frames, np.nan, dtype=np.float64)
    is_vis = states < ST_OCC
    vis_idx = np.where(is_vis)[0]
    if len(vis_idx) == 0:
        raise RuntimeError("Tracker found zero visible mouse detections across entire video.")

    for t in vis_idx:
        k = int(states[t])
        raw_x[t] = float(cand_x[t, k])
        raw_y[t] = float(cand_y[t, k])

    # Minimum-jerk interpolation across occluded gaps
    x_filled = raw_x.copy()
    y_filled = raw_y.copy()
    first_v, last_v = int(vis_idx[0]), int(vis_idx[-1])
    if first_v > 0:
        x_filled[:first_v] = x_filled[first_v]
        y_filled[:first_v] = y_filled[first_v]
    if last_v < n_frames - 1:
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

    # Segmented Savitzky-Golay smoothing across continuous segments (split on dt_eff > 0.25 s or startup jump)
    split_pts = set(int(i) for i in np.where(dt_eff > 0.25)[0])
    if n_frames > 1 and float(np.hypot(x_filled[1] - x_filled[0], y_filled[1] - y_filled[0])) > 8.0:
        split_pts.add(1)
    splits = [0] + sorted(split_pts) + [n_frames]
    x_smooth = x_filled.copy()
    y_smooth = y_filled.copy()
    for s0, s1 in zip(splits[:-1], splits[1:]):
        seg_len = s1 - s0
        if seg_len >= 7:
            x_smooth[s0:s1] = savgol_filter(x_filled[s0:s1], window_length=7, polyorder=2, mode="interp")
            y_smooth[s0:s1] = savgol_filter(y_filled[s0:s1], window_length=7, polyorder=2, mode="interp")
        elif seg_len >= 5:
            x_smooth[s0:s1] = savgol_filter(x_filled[s0:s1], window_length=5, polyorder=2, mode="interp")
            y_smooth[s0:s1] = savgol_filter(y_filled[s0:s1], window_length=5, polyorder=2, mode="interp")

    np.clip(x_smooth, 0.0, ARENA_W_CM, out=x_smooth)
    np.clip(y_smooth, 0.0, ARENA_H_CM, out=y_smooth)
    print(f"[Pass 2/Viterbi] Solved {n_frames} frames in {time.perf_counter()-t0:.2f}s")
    return x_smooth, y_smooth, is_vis


def run_audit(
    df: pd.DataFrame,
    dt_eff: np.ndarray,
    calib: CalibrationData,
    folder: Path,
) -> Dict[str, object]:
    """Print quantitative tracking & light-sync audit and return key diagnostic indices."""
    n = len(df)
    x = df["x_cm"].to_numpy(dtype=np.float64)
    y = df["y_cm"].to_numpy(dtype=np.float64)
    light_on = (df["visible_light"] == "ON").to_numpy()
    is_vis = (df["tracking_state"] == "visible").to_numpy()

    occ_pct = 100.0 * float((~is_vis).sum()) / float(n)
    max_occ_run = 0
    cur_run = 0
    for v in is_vis:
        if not v:
            cur_run += 1
            if cur_run > max_occ_run:
                max_occ_run = cur_run
        else:
            cur_run = 0

    steps = np.hypot(np.diff(x), np.diff(y))
    norm_mask = dt_eff[1:] <= 0.15
    stut_mask = dt_eff[1:] > 0.25
    norm_steps = steps[norm_mask]
    top_norm_idx = np.argsort(np.where(norm_mask, steps, -1.0))[::-1][:5]

    trans_idx = list(np.where(light_on[1:] != light_on[:-1])[0] + 1)
    log_path = folder / "LightEventLog.csv"
    log_info = ""
    if log_path.is_file():
        ev = pd.read_csv(log_path)
        ev_rows = ev[ev.iloc[:, 1].astype(str).str.contains("LIGHT", case=False, na=False)]
        log_info = f" | LightEventLog rows={len(ev_rows)}"
        ts_path = folder / "FrameTimestamps.csv"
        if ts_path.is_file():
            ts_df = pd.read_csv(ts_path)
            valid_ts = ts_df[ts_df.iloc[:, 1] > 0.0].iloc[:n, 1].to_numpy(dtype=np.float64)
            expected = [int(np.argmin(np.abs(valid_ts - float(tval)))) for tval in ev_rows.iloc[:, 0]]
            diffs = [int(a - b) for a, b in zip(trans_idx, expected)]
            log_info += f", expected={expected}, frame_delta={diffs}"

    in_spot = np.hypot(x - calib.spot_cx_cm, y - calib.spot_cy_cm) <= calib.spot_r_cm
    spot_dark = 100.0 * float(in_spot[~light_on].mean()) if (~light_on).any() else 0.0
    spot_light = 100.0 * float(in_spot[light_on].mean()) if light_on.any() else 0.0

    print("\n=== TRACKING AUDIT ===")
    print(f"Frames: {n} | Visible: {is_vis.sum()} ({100.0-occ_pct:.2f}%) | Occluded: {(~is_vis).sum()} ({occ_pct:.3f}%, max_run={max_occ_run})")
    print(f"Bounds: x=[{x.min():.2f}, {x.max():.2f}] cm, y=[{y.min():.2f}, {y.max():.2f}] cm")
    print(
        f"Normal-dt (<=0.15s) steps: med={np.median(norm_steps):.3f} cm, p99={np.percentile(norm_steps,99):.3f} cm, "
        f"max={norm_steps.max():.3f} cm | >5cm: {int((norm_steps>5.0).sum())}, >7cm: {int((norm_steps>7.0).sum())}"
    )
    if stut_mask.any():
        stut_indices = np.where(stut_mask)[0] + 1
        max_stut_i = int(stut_indices[int(np.argmax(dt_eff[stut_indices]))])
        print(
            f"Stutter-dt (>0.25s) steps ({len(stut_indices)}): f=1 step={steps[0]:.2f}cm (dt={dt_eff[1]:.3f}s), "
            f"max_dt f={max_stut_i} step={steps[max_stut_i-1]:.2f}cm (dt={dt_eff[max_stut_i]:.3f}s), max_step={steps[stut_mask].max():.2f}cm"
        )
    print(f"Detected light transitions ({len(trans_idx)}): frames={trans_idx}{log_info}")
    print(f"Spotlight occupancy: Dark={spot_dark:.2f}%, Light ON={spot_light:.2f}%")
    print("======================\n")

    spot_vis_idx = np.where(light_on & in_spot)[0]
    return {
        "trans_idx": trans_idx,
        "top_norm_idx": [int(i + 1) for i in top_norm_idx],
        "spot_vis_idx": spot_vis_idx,
    }


class SchematicRenderer:
    """Fast template-based right-panel schematic renderer + side-by-side compositor."""

    def __init__(self, calib: CalibrationData, panel_w: int = 560, panel_h: int = 480) -> None:
        self.pw = panel_w
        self.ph = panel_h
        self.arena_px = 356
        self.ox = 104
        self.oy = 46  # top of 356x356 square -> bottom y=402 is Y=0 cm
        self.px_per_cm = self.arena_px / ARENA_W_CM
        self.calib = calib
        self.canvas_dark = self._build_template(light_on=False)
        self.canvas_light = self._build_template(light_on=True)

    def cm_to_px(self, x_cm: float, y_cm: float) -> Tuple[int, int]:
        px = int(round(self.ox + x_cm * self.px_per_cm))
        py = int(round(self.oy + (ARENA_H_CM - y_cm) * self.px_per_cm))
        return px, py

    def _build_template(self, light_on: bool) -> np.ndarray:
        canvas = np.full((self.ph, self.pw, 3), (26, 28, 34), dtype=np.uint8)
        ax0, ay0 = self.ox, self.oy
        ax1, ay1 = ax0 + self.arena_px, ay0 + self.arena_px

        # Arena interior floor
        floor_col = (240, 240, 236) if not light_on else (242, 240, 235)
        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), floor_col, -1)

        # Warm yellow spotlight clipped strictly to arena interior when Light ON
        if light_on:
            overlay = canvas[ay0:ay1, ax0:ax1].copy()
            scx = int(round(self.calib.spot_cx_cm * self.px_per_cm))
            scy = int(round((ARENA_H_CM - self.calib.spot_cy_cm) * self.px_per_cm))
            sr = int(round(self.calib.spot_r_cm * self.px_per_cm))
            # Soft glowing radial warm yellow circle
            yy, xx = np.mgrid[0 : self.arena_px, 0 : self.arena_px]
            dist = np.hypot(xx - scx, yy - scy)
            alpha = np.clip(1.0 - np.maximum(0.0, dist - sr * 0.6) / max(sr * 0.45, 1.0), 0.0, 1.0)
            alpha = np.where(dist <= sr * 1.03, alpha * 0.55 + 0.15 * (dist <= sr), 0.0)
            tint = np.array([90.0, 225.0, 255.0], dtype=np.float32)  # BGR warm amber-yellow
            blended = overlay.astype(np.float32) * (1.0 - alpha[:, :, None]) + tint * alpha[:, :, None]
            canvas[ay0:ay1, ax0:ax1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
            cv2.circle(canvas[ay0:ay1, ax0:ax1], (scx, scy), sr, (60, 175, 235), 2, cv2.LINE_AA)

        # Crisp 10 cm grid lines and metric ticks
        for cm in range(10, 50, 10):
            gx = int(round(ax0 + cm * self.px_per_cm))
            gy = int(round(ay0 + (ARENA_H_CM - cm) * self.px_per_cm))
            cv2.line(canvas, (gx, ay0), (gx, ay1), (205, 208, 212), 1)
            cv2.line(canvas, (ax0, gy), (ax1, gy), (205, 208, 212), 1)

        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (90, 95, 105), 2)

        for cm in range(0, 51, 10):
            gx = int(round(ax0 + cm * self.px_per_cm))
            gy = int(round(ay0 + (ARENA_H_CM - cm) * self.px_per_cm))
            cv2.line(canvas, (gx, ay1), (gx, ay1 + 5), (180, 185, 195), 1)
            cv2.putText(canvas, f"{cm}", (gx - (4 if cm == 0 else 9), ay1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 195, 205), 1, cv2.LINE_AA)
            cv2.line(canvas, (ax0 - 5, gy), (ax0, gy), (180, 185, 195), 1)
            cv2.putText(canvas, f"{cm}", (ax0 - (20 if cm == 0 else 28), gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 195, 205), 1, cv2.LINE_AA)

        cv2.putText(canvas, "X (cm)", (ax0 + self.arena_px // 2 - 24, ay1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 215, 225), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Y", (22, ay0 + self.arena_px // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 215, 225), 1, cv2.LINE_AA)
        cv2.putText(canvas, "(cm)", (12, ay0 + self.arena_px // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 215, 225), 1, cv2.LINE_AA)
        cv2.putText(canvas, "(0,0)", (ax0 + 4, ay1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 115, 120), 1, cv2.LINE_AA)
        cv2.line(canvas, (16, 450), (self.pw - 16, 450), (55, 60, 70), 1)

        # Header & light pill
        cv2.putText(canvas, "Open Field (50x50 cm, Undistorted)", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 238, 242), 1, cv2.LINE_AA)
        if light_on:
            cv2.rectangle(canvas, (430, 10), (542, 36), (55, 195, 245), -1)
            cv2.rectangle(canvas, (430, 10), (542, 36), (120, 230, 255), 1)
            cv2.putText(canvas, "LIGHT: ON", (441, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (430, 10), (542, 36), (52, 56, 66), -1)
            cv2.rectangle(canvas, (430, 10), (542, 36), (95, 100, 115), 1)
            cv2.putText(canvas, "LIGHT: OFF", (439, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 220, 230), 1, cv2.LINE_AA)

        return canvas

    def render_pair(
        self,
        orig_frame: np.ndarray,
        t: int,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        light_on: np.ndarray,
        is_vis: np.ndarray,
        dt_eff: np.ndarray,
        fps: float,
        trail_len: int = 45,
    ) -> np.ndarray:
        """Render 1200x480 composite frame with original on left and schematic on right."""
        panel = (self.canvas_light if light_on[t] else self.canvas_dark).copy()

        # Draw fading green trail (~3.0s = 45 frames at 15 fps), breaking across stutter gaps > 0.4s
        t_start = max(0, t - trail_len + 1)
        span = max(1, t - t_start)
        for k in range(t_start, t):
            if dt_eff[k + 1] > 0.4 or np.hypot(float(x_arr[k + 1] - x_arr[k]), float(y_arr[k + 1] - y_arr[k])) > 10.0:
                continue
            age = (k + 1 - t_start) / float(span)  # 0 (oldest) -> 1 (newest)
            b_col = int(round(140 * (1.0 - age) + 30 * age))
            g_col = int(round(190 * (1.0 - age) + 235 * age))
            r_col = int(round(140 * (1.0 - age) + 40 * age))
            thick = 1 if age < 0.4 else (2 if age < 0.8 else 3)
            p0 = self.cm_to_px(float(x_arr[k]), float(y_arr[k]))
            p1 = self.cm_to_px(float(x_arr[k + 1]), float(y_arr[k + 1]))
            cv2.line(panel, p0, p1, (b_col, g_col, r_col), thick, cv2.LINE_AA)

        # Current mouse marker (green dot with dark rim)
        cx, cy = self.cm_to_px(float(x_arr[t]), float(y_arr[t]))
        dot_col = (40, 240, 60) if is_vis[t] else (80, 210, 140)
        cv2.circle(panel, (cx, cy), 7, (10, 50, 15), -1, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 5, dot_col, -1, cv2.LINE_AA)

        # HUD metrics at top/bottom of right panel
        sec = t / fps
        hh = int(sec // 3600)
        mm = int((sec % 3600) // 60)
        ss = sec % 60.0
        hud = f"t={hh:02d}:{mm:02d}:{ss:04.1f}  f={t}  pos=({x_arr[t]:5.1f}, {y_arr[t]:5.1f}) cm"
        if not is_vis[t]:
            hud += " [interp]"
        cv2.putText(panel, hud, (18, self.ph - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200, 205, 215), 1, cv2.LINE_AA)

        return np.hstack([orig_frame, panel])


def save_spotcheck_16(
    video_path: Path,
    renderer: SchematicRenderer,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    light_on: np.ndarray,
    is_vis: np.ndarray,
    dt_eff: np.ndarray,
    fps: float,
    audit_info: Dict[str, object],
    out_path: Path,
) -> None:
    """Save 4x4 grid of 16 diverse dual-panel rendered frames for visual verification."""
    n = len(x_arr)
    picks: List[Tuple[int, str]] = [
        (0, "start_f0"),
        (1, "post_glare_f1"),
        (964, "wall_rear_964"),
        (965, "stutter_pre_965"),
        (966, "stutter_post_966"),
        (min(n - 1, 11186), "right_wall_11186"),
    ]
    seen = {f for f, _ in picks}
    trans_idx: List[int] = list(audit_info["trans_idx"])  # type: ignore[arg-type]
    if len(trans_idx) >= 2:
        for t_i, tag in [(trans_idx[0], f"light_on_{trans_idx[0]}"), (trans_idx[1], f"light_off_{trans_idx[1]}")]:
            if t_i not in seen:
                picks.append((t_i, tag))
                seen.add(t_i)
    spot_vis: np.ndarray = audit_info["spot_vis_idx"]  # type: ignore[assignment]
    if len(spot_vis) >= 3:
        for k in np.linspace(0, len(spot_vis) - 1, 3, dtype=int):
            f = int(spot_vis[k])
            if f not in seen:
                picks.append((f, f"spot_on_{f}"))
                seen.add(f)
    # Add 2 dim chunk6 frames (~96000 and ~107547)
    for f, tag in [(min(n - 1, 96000), "dim_c6_96000"), (min(n - 1, 107547), "dim_top_107547")]:
        if f not in seen:
            picks.append((f, tag))
            seen.add(f)
    # Top normal-dt jumps
    for f in audit_info["top_norm_idx"]:  # type: ignore[attr-defined]
        fi = int(f)
        if len(picks) < 16 and fi not in seen:
            picks.append((fi, f"top_step_{fi}"))
            seen.add(fi)
    # Pad if needed
    cur = 5000
    while len(picks) < 16:
        fc = min(n - 1, cur)
        if fc not in seen:
            picks.append((fc, f"sample_{fc}"))
            seen.add(fc)
        cur += 7000
    picks = picks[:16]

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    for fidx, tag in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((renderer.ph, 640, 3), dtype=np.uint8)
        comp = renderer.render_pair(frame, fidx, x_arr, y_arr, light_on, is_vis, dt_eff, fps)
        tile = cv2.resize(comp, (600, 240))
        cv2.putText(tile, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        tiles.append(tile)
    cap.release()

    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))
    print(f"[Spotcheck] Saved 16-panel dual verification image: {out_path}")


def render_tracked_video(
    video_path: Path,
    out_video_path: Path,
    renderer: SchematicRenderer,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    light_on: np.ndarray,
    is_vis: np.ndarray,
    dt_eff: np.ndarray,
    fps: float,
) -> None:
    """Pass 3: render full side-by-side tracked MP4 movie and verify output."""
    n = len(x_arr)
    out_w = 640 + renderer.pw  # 1200
    out_h = renderer.ph        # 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create VideoWriter at {out_video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Failed to open input video for Pass 3: {video_path}")

    t0 = time.perf_counter()
    written = 0
    try:
        for t in range(n):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            comp = renderer.render_pair(frame, t, x_arr, y_arr, light_on, is_vis, dt_eff, fps)
            writer.write(comp)
            written += 1
            if (t + 1) % 20000 == 0 or t == n - 1:
                dt_s = time.perf_counter() - t0
                print(f"[Pass 3/Render] {t+1}/{n} ({100.0*(t+1)/n:.1f}%) @ {(t+1)/max(dt_s,1e-6):.0f} fps")
    finally:
        cap.release()
        writer.release()

    if written != n:
        raise AssertionError(f"Rendered {written} frames != expected {n}")

    # Verify output video
    vcap = cv2.VideoCapture(str(out_video_path))
    if not vcap.isOpened():
        raise RuntimeError(f"Could not reopen rendered video {out_video_path}")
    aw = int(round(vcap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    ah = int(round(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    afps = float(vcap.get(cv2.CAP_PROP_FPS))
    acnt = int(round(vcap.get(cv2.CAP_PROP_FRAME_COUNT)))
    ret0, _ = vcap.read()
    vcap.set(cv2.CAP_PROP_POS_FRAMES, max(0, acnt - 1))
    ret_last, _ = vcap.read()
    vcap.release()

    if (aw, ah) != (out_w, out_h) or acnt != n or not ret0 or not ret_last:
        raise AssertionError(
            f"Rendered video check failed: {aw}x{ah} (exp {out_w}x{out_h}), count={acnt} (exp {n}), first={ret0}, last={ret_last}"
        )
    size_mb = out_video_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Pass 3/Verified] {out_video_path.name}: {acnt} frames, {aw}x{ah} @ {afps:.3f} fps ({size_mb:.1f} MB)")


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
    c_dir: Path,
    mp4_path: Path,
    csv_path: Path,
    calib: CalibrationData,
    bg_dark: np.ndarray,
    bg_light: np.ndarray,
    x_smooth: np.ndarray,
    y_smooth: np.ndarray,
    light_on: np.ndarray,
    is_vis: np.ndarray,
    dt_eff: np.ndarray,
    fps: float,
    renderer: SchematicRenderer,
    cal_png: Path,
    spot_png: Path,
    inspect_spec: str,
) -> Path:
    """Export sequential pipeline stage visualizations and <stem>_stages.json manifest."""
    stem = video_path.stem
    c_dir.mkdir(parents=True, exist_ok=True)
    st_dir = c_dir / f"{stem}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)

    n = len(x_smooth)
    auto_cands: List[int] = []
    off_idx = np.where(~light_on)[0]
    on_idx = np.where(light_on)[0]
    if len(off_idx) > 0:
        auto_cands.append(int(off_idx[len(off_idx) // 4]))
    if len(on_idx) > 0:
        auto_cands.append(int(on_idx[0]))
        auto_cands.append(int(on_idx[len(on_idx) // 2]))
    trans = np.where(light_on[1:] != light_on[:-1])[0]
    if len(trans) > 0:
        auto_cands.append(int(trans[0]))
    occ_idx = np.where(~is_vis)[0]
    if len(occ_idx) > 0:
        auto_cands.append(int(occ_idx[len(occ_idx) // 2]))
    step_cm = np.hypot(np.diff(x_smooth, prepend=x_smooth[0]), np.diff(y_smooth, prepend=y_smooth[0]))
    if float(step_cm.max()) > 0:
        auto_cands.append(int(np.argmax(step_cm)))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    h, w = calib.valid_floor_mask.shape
    ys_f, xs_f = np.where(calib.valid_floor_mask)
    y0, y1 = max(0, int(ys_f.min()) - 2), min(h, int(ys_f.max()) + 3)
    x0, x1 = max(0, int(xs_f.min()) - 2), min(w, int(xs_f.max()) + 3)
    valid_u8_roi = (calib.valid_floor_mask[y0:y1, x0:x1].astype(np.uint8) * 255)
    inner_sub = calib.inner_floor_mask[y0:y1:4, x0:x1:4]
    in_ys_s, in_xs_s = np.where(inner_sub)
    in_ys, in_xs = in_ys_s * 4 + y0, in_xs_s * 4 + x0
    c_fl, _ = cv2.findContours(calib.valid_floor_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bg_d_vis = bg_dark.copy() if bg_dark.ndim == 3 else cv2.cvtColor(bg_dark, cv2.COLOR_GRAY2BGR)
    bg_l_vis = bg_light.copy() if bg_light.ndim == 3 else cv2.cvtColor(bg_light, cv2.COLOR_GRAY2BGR)
    bg_d_gray = cv2.cvtColor(bg_dark, cv2.COLOR_BGR2GRAY) if bg_dark.ndim == 3 else bg_dark
    bg_l_gray = cv2.cvtColor(bg_light, cv2.COLOR_BGR2GRAY) if bg_light.ndim == 3 else bg_light
    cv2.drawContours(bg_d_vis, c_fl, -1, (60, 230, 120), 2)
    cv2.drawContours(bg_l_vis, c_fl, -1, (0, 220, 255), 2)

    b_ramp = np.arange(256, dtype=np.float32)
    thresh_u8_lut = np.clip(0.13 * b_ramp + 0.0024 * np.maximum(0.0, b_ramp - 102.0) ** 2 + 0.5, 10.0, 44.0).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "epoch_background": {},
        "foreground_diff": {},
        "candidate_blobs": {},
        "viterbi_schematic": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    cap = cv2.VideoCapture(str(video_path))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fk = str(t)
            l_on = bool(light_on[t])
            st_lbl = "visible" if is_vis[t] else "occluded"

            # 1. Raw input
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(frame, f"1. Raw Open-Field Frame | f={t}", f"t={t/fps:.2f}s | light={'ON' if l_on else 'OFF'} | state={st_lbl}"))
            stage_imgs["raw_input"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(t / fps, 2), "visible_light": "ON" if l_on else "OFF"}

            # 3. Epoch background
            bg_ref = bg_l_gray if l_on else bg_d_gray
            bg_p = st_dir / f"epoch_background_s{t:06d}.png"
            cv2.imwrite(str(bg_p), _stage_banner(bg_l_vis if l_on else bg_d_vis, f"3. Epoch p90 Background ({'LIGHT' if l_on else 'DARK'}) | f={t}", "green/yellow=valid_floor_mask"))
            stage_imgs["epoch_background"][fk] = f"{stem}_stages/{bg_p.name}"
            stage_metrics["epoch_background"][fk] = {"epoch": "LIGHT" if l_on else "DARK"}

            # 4. Foreground diff
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bg_roi = bg_ref[y0:y1, x0:x1]
            cur_vals = gray[in_ys, in_xs]
            bg_vals = bg_ref[in_ys, in_xs]
            ref_p85, ref_p15 = float(np.percentile(bg_vals, 85)), float(np.percentile(bg_vals, 15))
            cur_p85, cur_p15 = float(np.percentile(cur_vals, 85)), float(np.percentile(cur_vals, 15))
            slope = float(np.clip((cur_p85 - cur_p15) / max(ref_p85 - ref_p15, 25.0), 0.75, 1.25))
            offset = float(np.clip(cur_p85 - slope * ref_p85, -45.0, 45.0))
            scaled_bg = cv2.LUT(bg_roi, np.clip(b_ramp * slope + offset + 0.5, 0.0, 255.0).astype(np.uint8))
            thresh_roi = cv2.LUT(scaled_bg, thresh_u8_lut)
            diff_u8 = cv2.subtract(scaled_bg, gray[y0:y1, x0:x1])
            mask = cv2.morphologyEx(cv2.bitwise_and(cv2.compare(diff_u8, thresh_roi, cv2.CMP_GT), valid_u8_roi), cv2.MORPH_OPEN, k3)

            heat = cv2.applyColorMap(np.clip(np.where(valid_u8_roi > 0, diff_u8, 0).astype(np.float32) * 2.3, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            fg_vis = frame.copy()
            fg_vis[y0:y1, x0:x1] = cv2.addWeighted(frame[y0:y1, x0:x1], 0.35, heat, 0.65, 0.0)
            c_m, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(fg_vis[y0:y1, x0:x1], c_m, -1, (0, 255, 160), 2)
            fg_p = st_dir / f"foreground_diff_s{t:06d}.png"
            cv2.imwrite(str(fg_p), _stage_banner(fg_vis, f"4. LUT-Normalized Floor Diff & Mask | f={t}", f"slope={slope:.2f}, offset={offset:+.1f} | fg_px={int((mask > 0).sum())}"))
            stage_imgs["foreground_diff"][fk] = f"{stem}_stages/{fg_p.name}"
            stage_metrics["foreground_diff"][fk] = {"slope": round(slope, 3), "fg_px": int((mask > 0).sum())}

            # 5. Candidate blobs (Z=1.5 cm world centroids)
            blob_vis = frame.copy()
            cv2.drawContours(blob_vis, c_fl, -1, (70, 160, 100), 1)
            nlab, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
            nb = 0
            for lab in range(1, nlab):
                area = int(stats[lab, cv2.CC_STAT_AREA])
                if 55 <= area <= 4500:
                    nb += 1
                    sub = (labels == lab).astype(np.uint8) * 255
                    core = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k5)
                    pt = (int(round(x0 + cents[lab, 0])), int(round(y0 + cents[lab, 1])))
                    wx, wy = lookup_world_bilinear(calib.lut_mouse, float(pt[0]), float(pt[1]))
                    cv2.circle(blob_vis, pt, 8, (0, 255, 160) if cv2.countNonZero(core) >= 35 else (0, 180, 255), 2, cv2.LINE_AA)
                    cv2.putText(blob_vis, f"({wx:.1f},{wy:.1f}) a={area}", (pt[0] + 10, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 160), 1, cv2.LINE_AA)
            b_p = st_dir / f"candidate_blobs_s{t:06d}.png"
            cv2.imwrite(str(b_p), _stage_banner(blob_vis, f"5. Candidate Blobs & Z=1.5cm World Projection | f={t}", f"blobs={nb} | state={st_lbl}"))
            stage_imgs["candidate_blobs"][fk] = f"{stem}_stages/{b_p.name}"
            stage_metrics["candidate_blobs"][fk] = {"blob_count": nb}

            # 6. Viterbi schematic
            out_vis = renderer.render_pair(frame, t, x_smooth, y_smooth, light_on, is_vis, dt_eff, fps)
            v_p = st_dir / f"viterbi_schematic_s{t:06d}.png"
            cv2.imwrite(str(v_p), _stage_banner(out_vis, f"6. Viterbi Path & Rectified Schematic | f={t}", f"pos=({x_smooth[t]:.1f},{y_smooth[t]:.1f})cm | light={'ON' if l_on else 'OFF'} | state={st_lbl}"))
            stage_imgs["viterbi_schematic"][fk] = f"{stem}_stages/{v_p.name}"
            stage_metrics["viterbi_schematic"][fk] = {
                "x_cm": round(float(x_smooth[t]), 2),
                "y_cm": round(float(y_smooth[t]), 2),
                "visible_light": "ON" if l_on else "OFF",
                "tracking_state": st_lbl,
            }
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "open_field",
        "script": str(Path(__file__).resolve()),
        "video": str(video_path.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw Input Frame", "category": "input_sync", "description": "Wide-angle IR frame with visible-light spotlight detection.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "calibration", "title": "Sobel 3D Calibration", "category": "calibration", "description": "Glare-robust Sobel/soft_l1 3D pinhole distortion fit + spotlight circle.", "scope": "session", "image": cal_png.name, "metrics": {"rmse_px": round(float(calib.rmse_px), 3), "spot_xy_cm": f"({calib.spot_cx_cm:.1f}, {calib.spot_cy_cm:.1f})"}},
            {"id": "epoch_background", "title": "Epoch p90 Background", "category": "background", "description": "Hole-repaired Dark or Light local background bank reference.", "scope": "frame", "images": stage_imgs["epoch_background"], "metrics": stage_metrics["epoch_background"]},
            {"id": "foreground_diff", "title": "LUT Floor Diff & Mask", "category": "detection", "description": "2-point affine LUT normalized difference and adaptive threshold inside valid floor.", "scope": "frame", "images": stage_imgs["foreground_diff"], "metrics": stage_metrics["foreground_diff"]},
            {"id": "candidate_blobs", "title": "Candidate Blobs (Z=1.5cm)", "category": "detection", "description": "Connected-component mouse candidates projected onto Z=1.5 cm world grid.", "scope": "frame", "images": stage_imgs["candidate_blobs"], "metrics": stage_metrics["candidate_blobs"]},
            {"id": "viterbi_schematic", "title": "Viterbi Trajectory & Schematic", "category": "temporal", "description": "Globally decoded dt-aware Viterbi trajectory + rectified 50x50 cm spotlight schematic.", "scope": "frame", "images": stage_imgs["viterbi_schematic"], "metrics": stage_metrics["viterbi_schematic"]},
            {"id": "spotcheck_qc", "title": "16-Frame Spotcheck Grid", "category": "qa", "description": "Stratified 16-panel grid across Dark/Light blocks, corners, and max jumps.", "scope": "session", "image": spot_png.name},
        ],
    }
    manifest_path = c_dir / f"{stem}_stages.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stages] Wrote {manifest_path} ({len(manifest['stages'])} stages, {len(sel_frames)} frames)")
    return manifest_path


def process_one_video(
    video_path: Path,
    no_video: bool = False,
    from_csv: bool = False,
    calibrate_only: bool = False,
    spotcheck_dir: Optional[Path] = None,
    skip_existing: bool = False,
    multi_video: bool = False,
    cache_dir: Optional[Path] = None,
    inspect_stages: Optional[str] = None,
) -> str:
    """Run calibration, Viterbi tracking, CSV export, and verification MP4 for one video."""
    video_path = video_path.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    folder = video_path.parent
    stem = video_path.stem
    csv_path = folder / f"{stem}_tracked.csv"
    out_video_path = folder / f"{stem}_tracked.mp4"
    c_dir = cache_dir.expanduser().resolve() if cache_dir is not None else (folder / "_tracking_cache")
    stages_json = c_dir / f"{stem}_stages.json"

    if skip_existing and not calibrate_only:
        csv_ok = csv_path.is_file()
        mp4_ok = no_video or out_video_path.is_file()
        st_ok = (inspect_stages is None) or stages_json.is_file()
        if csv_ok and mp4_ok and st_ok:
            print(f"[{stem}] Outputs already exist; skipping (--skip-existing).")
            return stem

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    print(f"Input: {video_path.name} ({width}x{height}, {fps:.3f} fps, {n_frames} frames)")

    bg_dark, bg_light, rb_thresh, samp_idx, samp_is_light, samp_gray_norm = sample_backgrounds(
        video_path, n_frames, width, height
    )
    calib = calibrate_arena(bg_dark, bg_light)
    if spotcheck_dir is not None:
        cal_name = f"{stem}_calib_verify.png" if multi_video else "calib_verify.png"
        save_calib_verify(bg_light, calib, spotcheck_dir / cal_name)
    if calibrate_only:
        return stem

    dt_eff = load_timestamps(folder, n_frames, fps)

    if from_csv:
        del samp_gray_norm
        if not csv_path.is_file():
            raise FileNotFoundError(f"--from-csv requested, but CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if len(df) != n_frames:
            raise AssertionError(f"CSV row count {len(df)} != video frame count {n_frames}")
        x_smooth = df["x_cm"].to_numpy(dtype=np.float64)
        y_smooth = df["y_cm"].to_numpy(dtype=np.float64)
        light_on = (df["visible_light"] == "ON").to_numpy()
        is_vis = (df["tracking_state"] == "visible").to_numpy()
    else:
        cand_x, cand_y, cand_q, cand_n, light_on = pass1_extract_candidates(
            video_path, n_frames, width, height, samp_idx, samp_is_light, samp_gray_norm, rb_thresh, calib
        )
        del samp_gray_norm
        x_smooth, y_smooth, is_vis = solve_viterbi(cand_x, cand_y, cand_q, cand_n, dt_eff, fps)
        df = pd.DataFrame(
            {
                "frame": np.arange(n_frames, dtype=np.int64),
                "time_s": np.round(np.arange(n_frames, dtype=np.float64) / fps, 4),
                "x_cm": np.round(x_smooth, 3),
                "y_cm": np.round(y_smooth, 3),
                "visible_light": np.where(light_on, "ON", "OFF"),
                "tracking_state": np.where(is_vis, "visible", "occluded"),
            }
        )
        df.to_csv(csv_path, index=False)
        print(f"[CSV] Wrote {len(df)} rows -> {csv_path}")

    audit_info = run_audit(df, dt_eff, calib, folder)
    renderer = SchematicRenderer(calib, panel_w=560, panel_h=height)
    if spotcheck_dir is not None:
        spot_name = f"{stem}_spotcheck_16.png" if multi_video else "spotcheck_16.png"
        save_spotcheck_16(
            video_path, renderer, x_smooth, y_smooth, light_on, is_vis, dt_eff, fps, audit_info,
            spotcheck_dir / spot_name,
        )

    if not no_video:
        render_tracked_video(
            video_path, out_video_path, renderer, x_smooth, y_smooth, light_on, is_vis, dt_eff, fps
        )

    if inspect_stages is not None:
        c_dir.mkdir(parents=True, exist_ok=True)
        cal_cache_png = c_dir / f"{stem}_cal_overlay.png"
        spot_cache_png = c_dir / f"{stem}_spotcheck.png"
        save_calib_verify(bg_light, calib, cal_cache_png)
        save_spotcheck_16(
            video_path, renderer, x_smooth, y_smooth, light_on, is_vis, dt_eff, fps, audit_info,
            spot_cache_png,
        )
        export_stage_bundle(
            video_path=video_path,
            c_dir=c_dir,
            mp4_path=out_video_path,
            csv_path=csv_path,
            calib=calib,
            bg_dark=bg_dark,
            bg_light=bg_light,
            x_smooth=x_smooth,
            y_smooth=y_smooth,
            light_on=light_on,
            is_vis=is_vis,
            dt_eff=dt_eff,
            fps=fps,
            renderer=renderer,
            cal_png=cal_cache_png,
            spot_png=spot_cache_png,
            inspect_spec=inspect_stages,
        )

    return stem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track mouse in distortion-corrected 50x50 cm open field.")
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[],
        help="Input open-field video file(s) or folder(s) (opens the GUI selector when omitted).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the graphical video selector and open-field tracker UI.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open the GUI selector when no inputs are provided.",
    )
    parser.add_argument("--no-video", action="store_true", help="Run calibration + tracking + CSV only (skip full MP4 render).")
    parser.add_argument("--from-csv", action="store_true", help="Load existing *_tracked.csv and render the side-by-side MP4.")
    parser.add_argument("--calibrate-only", action="store_true", help="Run background & distortion calibration only.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos whose outputs already exist.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across multiple videos.")
    parser.add_argument("--spotcheck-dir", type=Path, default=None, help="Directory to write calibration and 16-frame spot-check PNGs.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for QC stage bundles (default: <video-dir>/_tracking_cache).")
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


class OpenFieldTrackerGUI:
    """Tkinter/ttk GUI for selecting open-field videos, configuring options, and running tracking."""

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

        spot_init = (
            str(initial_args.spotcheck_dir)
            if initial_args is not None and initial_args.spotcheck_dir is not None
            else ""
        )
        render_mp4_init = not bool(initial_args.no_video) if initial_args is not None else True
        skip_init = bool(initial_args.skip_existing) if initial_args is not None else False
        cal_only_init = bool(initial_args.calibrate_only) if initial_args is not None else False
        from_csv_init = bool(initial_args.from_csv) if initial_args is not None else False
        workers_init = str(initial_args.workers) if initial_args is not None else "1"

        self.spotcheck_dir_var = tk.StringVar(value=spot_init)
        self.render_video_var = tk.BooleanVar(value=render_mp4_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.calibrate_only_var = tk.BooleanVar(value=cal_only_init)
        self.from_csv_var = tk.BooleanVar(value=from_csv_init)
        self.workers_var = tk.StringVar(value=workers_init)
        self.count_var = tk.StringVar(value="0 video(s) selected")
        self.status_var = tk.StringVar(value="Ready — select open-field video(s) or a folder.")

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

        # --- 1. Input Videos ---
        in_frame = ttk.LabelFrame(main_frame, text="Input Open-Field Videos", padding=8)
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

        # --- 2. Tracking Options ---
        opt_frame = ttk.LabelFrame(main_frame, text="Tracking Options", padding=8)
        opt_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        opt_frame.columnconfigure(1, weight=1)

        ttk.Label(opt_frame, text="Spot-Check Folder (optional):").grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=3
        )
        spot_entry = ttk.Entry(opt_frame, textvariable=self.spotcheck_dir_var)
        spot_entry.grid(row=0, column=1, sticky="ew", pady=3)
        btn_spot_browse = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_spotcheck_dir)
        btn_spot_reset = ttk.Button(opt_frame, text="None", command=self._on_reset_spotcheck_dir)
        btn_spot_browse.grid(row=0, column=2, padx=(6, 4), pady=3)
        btn_spot_reset.grid(row=0, column=3, pady=3)

        opts_grid = ttk.Frame(opt_frame)
        opts_grid.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        opts_grid.columnconfigure(2, weight=1)

        chk_render = ttk.Checkbutton(
            opts_grid, text="Render verification MP4", variable=self.render_video_var
        )
        chk_skip = ttk.Checkbutton(
            opts_grid, text="Skip existing outputs (--skip-existing)", variable=self.skip_existing_var
        )
        chk_cal = ttk.Checkbutton(
            opts_grid, text="Calibrate only (--calibrate-only)", variable=self.calibrate_only_var
        )
        chk_from_csv = ttk.Checkbutton(
            opts_grid, text="Reload existing CSV (--from-csv)", variable=self.from_csv_var
        )

        chk_render.grid(row=0, column=0, sticky="w", padx=(0, 18), pady=2)
        chk_skip.grid(row=0, column=1, sticky="w", padx=(0, 18), pady=2)
        chk_cal.grid(row=1, column=0, sticky="w", padx=(0, 18), pady=2)
        chk_from_csv.grid(row=1, column=1, sticky="w", padx=(0, 18), pady=2)

        worker_frame = ttk.Frame(opts_grid)
        worker_frame.grid(row=0, column=2, rowspan=2, sticky="e", padx=(12, 0))
        ttk.Label(worker_frame, text="Workers:").pack(side=tk.LEFT, padx=(0, 6))
        max_workers = max(1, os.cpu_count() or 4)
        workers_spin = ttk.Spinbox(
            worker_frame, from_=1, to=max_workers, textvariable=self.workers_var, width=5
        )
        workers_spin.pack(side=tk.LEFT)

        self._lockable_widgets.extend(
            [
                spot_entry,
                btn_spot_browse,
                btn_spot_reset,
                chk_render,
                chk_skip,
                chk_cal,
                chk_from_csv,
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

        self.btn_run = ttk.Button(ctrl_bar, text="Run Open-Field Tracking", command=self.start_run)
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
        """Add unique existing raw open-field video files to the selection list."""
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
        """Discover raw open-field videos inside folder and add them to the selection list."""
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
            title="Select Open-Field Video(s)",
            initialdir=str(self.last_dir),
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.MP4 *.AVI *.MOV *.MKV"),
                ("MP4 videos", "*.mp4 *.MP4"),
                ("AVI videos", "*.avi *.AVI"),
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
            title="Select Folder Containing Open-Field Videos",
            initialdir=str(self.last_dir),
            mustexist=True,
        )
        if not picked:
            return
        added = self.add_folder_path(Path(picked))
        if added:
            self.status_var.set(f"Added {added} video(s) from folder ({len(self.video_paths)} total).")

    def _on_browse_spotcheck_dir(self) -> None:
        start_dir = self.spotcheck_dir_var.get().strip() or str(self.last_dir)
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Spot-Check Output Folder",
            initialdir=start_dir,
        )
        if picked:
            self.spotcheck_dir_var.set(picked)

    def _on_reset_spotcheck_dir(self) -> None:
        self.spotcheck_dir_var.set("")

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
        """Validate UI settings and build the subprocess CLI invocation."""
        if not self.video_paths:
            raise ValueError("Please select at least one open-field video file or folder.")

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
        spot_dir = self.spotcheck_dir_var.get().strip()
        if spot_dir:
            cmd.extend(["--spotcheck-dir", spot_dir])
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
        """Validate inputs and start open-field tracking in a child process."""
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
        """Terminate the running open-field tracking process cleanly."""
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
    """Launch the interactive Tkinter GUI for open-field mouse tracking."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("Open-Field Mouse Tracker")
    root.geometry("780x640")
    root.minsize(640, 520)

    app = OpenFieldTrackerGUI(root, initial_args=initial_args)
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

    multi_video = len(videos) > 1
    workers = max(1, min(args.workers, len(videos)))
    if workers == 1:
        for vp in videos:
            process_one_video(
                video_path=vp,
                no_video=args.no_video,
                from_csv=args.from_csv,
                calibrate_only=args.calibrate_only,
                spotcheck_dir=args.spotcheck_dir,
                skip_existing=args.skip_existing,
                multi_video=multi_video,
                cache_dir=args.cache_dir,
                inspect_stages=args.inspect_stages,
            )
    else:
        print(f"Processing {len(videos)} videos across {workers} workers...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    process_one_video,
                    vp,
                    args.no_video,
                    args.from_csv,
                    args.calibrate_only,
                    args.spotcheck_dir,
                    args.skip_existing,
                    multi_video,
                    args.cache_dir,
                    args.inspect_stages,
                )
                for vp in videos
            ]
            for fut in concurrent.futures.as_completed(futs):
                done_stem = fut.result()
                print(f"[{done_stem}] Worker finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
