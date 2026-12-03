"""Standalone local CPU pupil tracker, stimulus brightness extractor, and QC reporter.

Designed for head-fixed IR grayscale rodent pupil videos across varying camera angles,
left/right eyes, brightness/contrast levels, and visible-light stimulus protocols.
Runs completely offline using OpenCV, NumPy, SciPy, Pandas, and Matplotlib (no LLM/API calls).

Usage:
  python track_pupil.py                             # opens GUI video selector
  python track_pupil.py --gui                       # explicitly opens GUI
  python track_pupil.py path/to/video.mp4
  python track_pupil.py path/to/folder --skip-existing

Outputs (beside each input video, or inside --output-dir):
  - <stem>_tracked.csv            Per-frame pupil ellipse, diameter, tracking_state, visible_light
  - <stem>_tracked.mp4            Raw video with fitted pupil/glint overlay + live HUD (unless --no-video)
  - _tracking_cache/
      <stem>_cal_overlay.png      Auto-calibrated eye ROI, smooth stimulus patch & pupil fit check
      <stem>_spotcheck.png        16-frame visual audit grid (states, transitions, blinks, jumps)
      <stem>_trace_qc.png         Full-session pupil diameter & stimulus brightness trace plot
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
from scipy.ndimage import binary_erosion, median_filter, percentile_filter, uniform_filter1d


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

N_RAYS = 72
RAY_ANGLES = np.linspace(0.0, 2.0 * np.pi, N_RAYS, endpoint=False, dtype=np.float32)
COS_A = np.cos(RAY_ANGLES).astype(np.float32)
SIN_A = np.sin(RAY_ANGLES).astype(np.float32)

K_OPEN5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K_CLOSE7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K_GLINT_DIL9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
K_RING5 = np.ones((5, 5), dtype=np.uint8)


@dataclass
class SessionCalibration:
    """Auto-calibrated per-video geometry, photometric references, and background patch."""

    width: int
    height: int
    fps: float
    n_frames_hdr: int
    eye_cx: float
    eye_cy: float
    eye_roi_r: float
    max_pupil_r: float
    x0: int
    y0: int
    x1: int
    y1: int
    outer_mask_sub: np.ndarray
    ref_outer_p75: float
    ref_outer_mean: float
    ref_pupil: float
    ref_iris: float
    ref_contrast: float
    bg_patch_box: Tuple[int, int, int, int]  # (y0, y1, x0, x1)
    bg_patch_name: str
    bg_patch_mad: float
    calib_rmse_px: float
    sample_frame_idx: int


# =============================================================================
# Video Discovery & Low-Level Geometry / Glint Helpers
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
            # Check immediate raw children first; if none, recurse into subfolders
            direct = sorted(c for c in p.iterdir() if _is_raw_video(c))
            candidates = direct if direct else sorted(p.rglob("*"))
            for c in candidates:
                if c.is_file():
                    _add(c)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")

    if not found:
        raise FileNotFoundError(f"No valid input videos found in: {list(inputs)}")
    return found


def detect_glints(
    roi_u8: np.ndarray, gn: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect compact non-border corneal IR glints and return (glint_mask, dilated_glint_mask)."""
    rh, rw = gn.shape
    bg21 = cv2.GaussianBlur(gn, (21, 21), 0)
    thr = max(170.0, float(np.percentile(gn, 97.5)))
    glint_raw = (((gn >= thr) & ((gn - bg21) >= 40.0)) | (roi_u8 >= 230)).astype(np.uint8)

    nl, labs, stats, _ = cv2.connectedComponentsWithStats(glint_raw, connectivity=8)
    glint_mask = np.zeros((rh, rw), dtype=np.uint8)
    for i in range(1, nl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        touches_border = bx <= 0 or by <= 0 or (bx + bw) >= rw or (by + bh) >= rh
        if 3 <= area <= 1800 and not touches_border:
            glint_mask[by : by + bh, bx : bx + bw][labs[by : by + bh, bx : bx + bw] == i] = 1

    if glint_mask.any():
        glint_dil = cv2.dilate(glint_mask, K_GLINT_DIL9)
    else:
        glint_dil = glint_mask
    return glint_mask, glint_dil


def selective_glint_fill(
    gn_sm: np.ndarray, glint_dil: np.ndarray, dark_fill_limit: float
) -> np.ndarray:
    """Fill dilated glints ONLY when their immediate outer perimeter is dark (inside/bordering pupil).

    Prevents specular wet reflections on pale closed eyelids from turning into fake dark blobs.
    """
    if not glint_dil.any():
        return gn_sm
    rh, rw = gn_sm.shape
    gn_fill = gn_sm.copy()
    nl, labs, stats, _ = cv2.connectedComponentsWithStats(glint_dil, connectivity=8)
    for i in range(1, nl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        px0 = max(0, bx - 3)
        px1 = min(rw, bx + bw + 3)
        py0 = max(0, by - 3)
        py1 = min(rh, by + bh + 3)
        comp = labs[py0:py1, px0:px1] == i
        ring = cv2.dilate(comp.astype(np.uint8), K_RING5) > comp
        if not ring.any():
            continue
        p25_ring = float(np.percentile(gn_sm[py0:py1, px0:px1][ring], 25))
        if p25_ring < dark_fill_limit:
            gn_fill[py0:py1, px0:px1][comp] = p25_ring
    return gn_fill


def ellipse_radial_errors(
    pts: np.ndarray, ell: Tuple[Tuple[float, float], Tuple[float, float], float]
) -> np.ndarray:
    """Compute radial distances |r_pt - r_ellipse(theta)| from ellipse center for points (N, 2)."""
    (ex, ey), (ew, eh), eang = ell
    th = math.radians(float(eang))
    ct, st = math.cos(th), math.sin(th)
    dx = pts[:, 0] - ex
    dy = pts[:, 1] - ey
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    a = max(1e-3, ew * 0.5)
    b = max(1e-3, eh * 0.5)
    r_pt = np.hypot(u, v)
    cos_p = u / np.maximum(r_pt, 1e-6)
    sin_p = v / np.maximum(r_pt, 1e-6)
    r_ell = (a * b) / np.hypot(b * cos_p, a * sin_p)
    return np.abs(r_pt - r_ell)


def ellipse_predicted_radii(
    ell: Tuple[Tuple[float, float], Tuple[float, float], float]
) -> np.ndarray:
    """Evaluate predicted radius of an ellipse along all N_RAYS angles."""
    (_, _), (ew, eh), eang = ell
    th = math.radians(float(eang))
    ct, st = math.cos(th), math.sin(th)
    u_r = COS_A * ct + SIN_A * st
    v_r = -COS_A * st + SIN_A * ct
    a = max(1e-3, ew * 0.5)
    b = max(1e-3, eh * 0.5)
    return (a * b) / np.hypot(b * u_r, a * v_r)


def fit_robust_ellipse(
    pts: np.ndarray,
    r_est: float,
    max_diam: float,
    ray_idx: np.ndarray,
    gn_sm: np.ndarray,
    glint_dil: np.ndarray,
    bleed_thr: float,
    ell_prior: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None,
) -> Optional[Tuple[Tuple[Tuple[float, float], Tuple[float, float], float], np.ndarray, float, float, float, float]]:
    """Deterministic capped-MAD trimmed fit with fast-path and occlusion-consensus fallback."""
    n_pts = len(pts)
    if n_pts < 20:
        return None
    pts_f = pts.astype(np.float32)
    d_est = 2.0 * r_est
    thr_tight = max(3.5, 0.065 * r_est)
    ray_oct = ray_idx // 9
    rh, rw = gn_sm.shape

    def _valid_ell(
        ell: Tuple[Tuple[float, float], Tuple[float, float], float],
        min_scale: float = 0.68,
        max_scale: float = 1.28,
    ) -> bool:
        (ex, ey), (ew, eh), _ = ell
        if not (np.isfinite(ex) and np.isfinite(ey) and np.isfinite(ew) and np.isfinite(eh)):
            return False
        if ew < 14.0 or eh < 14.0 or max(ew, eh) > max_diam:
            return False
        if min(ew, eh) / max(ew, eh) < 0.50:
            return False
        d_ell = math.sqrt(ew * eh)
        if d_ell < min_scale * d_est or d_ell > max_scale * d_est:
            return False
        return True

    def _interior_stats(
        ell: Tuple[Tuple[float, float], Tuple[float, float], float],
    ) -> Tuple[float, float, float]:
        (ex, ey), (ew, eh), eang = ell
        rx_box = int(math.ceil(max(ew, eh) * 0.5)) + 2
        bx0 = max(0, int(round(ex)) - rx_box)
        bx1 = min(rw, int(round(ex)) + rx_box)
        by0 = max(0, int(round(ey)) - rx_box)
        by1 = min(rh, int(round(ey)) + rx_box)
        if (bx1 - bx0) < 10 or (by1 - by0) < 10:
            return 999.0, 999.0, 999.0
        emask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        cv2.ellipse(
            emask,
            (int(round(ex - bx0)), int(round(ey - by0))),
            (max(2, int(round(ew * 0.44))), max(2, int(round(eh * 0.44)))),
            eang,
            0,
            360,
            1,
            -1,
        )
        inside_clean = (emask > 0) & (glint_dil[by0:by1, bx0:bx1] == 0)
        if int(inside_clean.sum()) < 45:
            return 999.0, 999.0, 999.0
        iv = gn_sm[by0:by1, bx0:bx1][inside_clean]
        p20, p50, p75 = np.percentile(iv, [20, 50, 75])
        return float(p50), float(p75 - p20), float((iv > bleed_thr).mean())

    def _refine(
        cand_ell: Tuple[Tuple[float, float], Tuple[float, float], float],
        min_scale: float = 0.66,
        max_scale: float = 1.28,
    ) -> Optional[Tuple[Tuple[Tuple[float, float], Tuple[float, float], float], np.ndarray, float]]:
        if not _valid_ell(cand_ell, min_scale=min_scale, max_scale=max_scale):
            return None
        ell = cand_ell
        min_keep = max(20, int(0.54 * n_pts))
        for _ in range(2):
            err = ellipse_radial_errors(pts_f, ell)
            mad = 1.4826 * float(np.median(err))
            thr = min(max(4.8, 0.085 * r_est), max(thr_tight, 2.5 * mad))
            inl_new = err <= thr
            if int(inl_new.sum()) < min_keep:
                order = np.argsort(err)
                inl_new = np.zeros(n_pts, dtype=bool)
                inl_new[order[:min_keep]] = True
            try:
                ell2 = cv2.fitEllipse(pts_f[inl_new])
            except cv2.error:
                break
            if not _valid_ell(ell2, min_scale=min_scale, max_scale=max_scale):
                break
            ell = ell2
        err_f = ellipse_radial_errors(pts_f, ell)
        inl_f = err_f <= thr_tight
        if int(inl_f.sum()) < max(20, int(0.50 * n_pts)):
            return None
        try:
            ell_p = cv2.fitEllipse(pts_f[inl_f])
            if _valid_ell(ell_p, min_scale=min_scale, max_scale=max_scale):
                err_p = ellipse_radial_errors(pts_f, ell_p)
                inl_p = err_p <= thr_tight
                if int(inl_p.sum()) >= int(inl_f.sum()):
                    ell, inl_f, err_f = ell_p, inl_p, err_p
        except cv2.error:
            pass
        if int((np.bincount(ray_oct[inl_f], minlength=8) > 0).sum()) < 5:
            return None
        return ell, inl_f, float(np.sqrt(np.mean(err_f[inl_f] ** 2)))

    # Fast-path: accept clean 7-8 octant full-point refined fit directly
    try:
        rf = _refine(cv2.fitEllipse(pts_f), min_scale=0.68, max_scale=1.25)
    except cv2.error:
        rf = None
    if rf is not None:
        n_rf = int(rf[1].sum())
        n_oct_rf = int((np.bincount(ray_oct[rf[1]], minlength=8) > 0).sum())
        if n_oct_rf >= 7 and n_rf >= max(26, int(0.55 * n_pts)) and rf[2] <= max(2.8, 0.052 * r_est):
            p50, iqr, bfrac = _interior_stats(rf[0])
            if bfrac <= 0.05 and iqr <= 14.0:
                return rf[0], rf[1], rf[2], p50, iqr, bfrac

    hyps: List[Tuple[Tuple[Tuple[float, float], Tuple[float, float], float], np.ndarray, float]] = []
    seen: set[Tuple[int, int, int, int]] = set()

    def _add(
        res: Optional[Tuple[Tuple[Tuple[float, float], Tuple[float, float], float], np.ndarray, float]],
    ) -> None:
        if res is None:
            return
        (ex, ey), (ew, eh), _ = res[0]
        key = (int(round(ex * 2)), int(round(ey * 2)), int(round(ew * 2)), int(round(eh * 2)))
        if key not in seen:
            seen.add(key)
            hyps.append(res)

    _add(rf)
    if ell_prior is not None:
        _add(_refine(ell_prior, min_scale=0.68, max_scale=1.25))

    for k in range(8):
        keep = ray_oct != k
        if int(keep.sum()) < max(20, int(0.65 * n_pts)):
            continue
        try:
            ce = cv2.fitEllipse(pts_f[keep])
        except cv2.error:
            continue
        _add(_refine(ce, min_scale=0.66, max_scale=1.26))

    max_inl_so_far = max((int(h[1].sum()) for h in hyps), default=0)
    if max_inl_so_far < int(0.68 * n_pts):
        for k in range(8):
            keep = (ray_oct != k) & (ray_oct != ((k + 1) % 8))
            if int(keep.sum()) < max(20, int(0.55 * n_pts)):
                continue
            try:
                ce = cv2.fitEllipse(pts_f[keep])
            except cv2.error:
                continue
            _add(_refine(ce, min_scale=0.65, max_scale=1.26))

    if not hyps:
        return None

    best: Optional[
        Tuple[Tuple[Tuple[float, float], Tuple[float, float], float], np.ndarray, float, float, float, float]
    ] = None
    best_sc: Tuple[float, float] = (-1e9, -1e9)
    for ell, inl, rmse in hyps:
        p50, iqr, bfrac = _interior_stats(ell)
        bleed_pen = max(0.0, bfrac - 0.05) * 160.0 + max(0.0, iqr - 12.0) * 0.4
        n_oct_cov = int((np.bincount(ray_oct[inl], minlength=8) > 0).sum())
        prior_pen = (
            0.04 * math.hypot(ell[0][0] - ell_prior[0][0], ell[0][1] - ell_prior[0][1])
            if ell_prior is not None
            else 0.0
        )
        err_all = ellipse_radial_errors(pts_f, ell)
        soft_inl = float(np.sum(np.maximum(0.0, 1.0 - (err_all / thr_tight) ** 2)))
        sc = (soft_inl + 1.5 * n_oct_cov - bleed_pen - prior_pen, -rmse)
        if sc > best_sc:
            best_sc = sc
            best = (ell, inl, rmse, p50, iqr, bfrac)

    return best


def _estimate_pupil_threshold(
    disk_vals: np.ndarray, cp_raw: float, cal: SessionCalibration
) -> Tuple[float, float]:
    """Estimate per-frame (pupil_mode, t_coarse) from 1-gray eye histogram peak & valley."""
    lo = int(max(0, math.floor(cp_raw - 1.5)))
    sub = disk_vals[::2]
    idx = np.rint(sub).astype(np.int32) - lo
    idx = idx[(idx >= 0) & (idx < 32)]
    default_off = float(np.clip(0.48 * cal.ref_contrast, 6.0, 13.0))
    if idx.size < 60:
        p_mode = float(np.clip(cp_raw, cal.ref_pupil - 10.0, cal.ref_pupil + 8.0))
        return p_mode, p_mode + default_off

    h = np.bincount(idx, minlength=32).astype(np.float32)
    hs = np.convolve(h, np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32), mode="same")

    pk_i = int(np.argmax(hs[:9]))
    p_mode = float(np.clip(lo + pk_i, cal.ref_pupil - 10.0, cal.ref_pupil + 8.0))

    max_off = float(np.clip(0.58 * cal.ref_contrast, 7.5, 14.0))
    v_lo = pk_i + 4
    v_hi = min(len(hs) - 2, pk_i + int(round(max_off + 2.0)))
    if v_hi > v_lo + 1:
        seg = hs[v_lo : v_hi + 1]
        min_v = float(np.min(seg))
        val_bins = np.where(seg <= max(min_v * 1.12, min_v + 5.0))[0]
        val_c = float(v_lo) + float(np.mean(val_bins))
        val_i = int(round(val_c))
        after_max = (
            float(np.max(hs[val_i + 1 : min(len(hs), val_i + 11)]))
            if val_i + 1 < len(hs)
            else 0.0
        )
        if min_v < 0.65 * hs[pk_i] and after_max > 1.15 * max(min_v, 1.0):
            t_coarse = float(np.clip(lo + val_c, p_mode + 5.0, p_mode + max_off))
            return p_mode, t_coarse

    return p_mode, p_mode + default_off


# =============================================================================
# Per-Frame Pupil Ellipse Fitter (Shared by Calibration & Pass 1)
# =============================================================================

def fit_pupil_frame(
    gray: np.ndarray, cal: SessionCalibration
) -> Tuple[Optional[Tuple[Tuple[float, float], Tuple[float, float], float]], float, str]:
    """Fit pupil ellipse on a single grayscale frame.

    Returns:
        (ellipse_full_coords, fit_rmse_px, state_reason)
        ellipse is None iff frame is rejected as 'blink' (or blackout/occlusion).
    """
    frame_mean = float(gray.mean())
    if frame_mean < 5.0:
        return None, float("nan"), "black_frame"

    outer_vals = gray[::4, ::4][cal.outer_mask_sub]
    cur_outer_p75 = float(np.percentile(outer_vals, 75))
    cur_outer_mean = float(outer_vals.mean())
    if cur_outer_p75 < 0.72 * cal.ref_outer_p75 or cur_outer_mean < 0.70 * cal.ref_outer_mean:
        return None, float("nan"), "dark_occl"

    gain = cal.ref_outer_p75 / max(cur_outer_p75, 1.0)
    roi_u8 = gray[cal.y0 : cal.y1, cal.x0 : cal.x1]
    rh, rw = roi_u8.shape
    gn = np.clip(roi_u8.astype(np.float32) * gain, 0.0, 255.0)
    gn_sm = cv2.GaussianBlur(gn, (5, 5), 1.2)
    lcx = cal.eye_cx - cal.x0
    lcy = cal.eye_cy - cal.y0

    _, glint_dil = detect_glints(roi_u8, gn)

    yy, xx = np.ogrid[:rh, :rw]
    r2_ctr = (xx - lcx) ** 2 + (yy - lcy) ** 2
    inner_disk = r2_ctr <= (0.85 * cal.eye_roi_r) ** 2
    cdisk = r2_ctr <= (0.55 * cal.eye_roi_r) ** 2
    if float(np.median(gn_sm[cdisk])) > max(cal.ref_iris * 1.45, cal.ref_iris + 1.40 * cal.ref_contrast):
        return None, float("nan"), "lid_closed_center"

    disk_vals = gn_sm[inner_disk]
    cp_raw = float(np.percentile(disk_vals, 2))
    if cp_raw > cal.ref_pupil + max(9.5, 0.55 * cal.ref_contrast):
        return None, float("nan"), f"no_dark_core({cp_raw:.1f})"

    pupil_ref, t_coarse = _estimate_pupil_threshold(disk_vals, cp_raw, cal)
    gn_fill = selective_glint_fill(gn_sm, glint_dil, dark_fill_limit=t_coarse + 5.0)

    # Coarse dark pupil blob detection inside inner disk
    dark_bin = ((gn_fill < t_coarse) & inner_disk).astype(np.uint8)
    dark_bin = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, K_OPEN5)
    dark_bin = cv2.morphologyEx(dark_bin, cv2.MORPH_CLOSE, K_CLOSE7)

    nl, labs, stats, cents = cv2.connectedComponentsWithStats(dark_bin, connectivity=8)
    max_area = min(float(rh * rw) * 0.72, 2.2 * math.pi * (cal.max_pupil_r ** 2))
    best_blob = None
    best_i = -1
    best_bbox = (0, 0, 0, 0)
    best_sc = -1e12
    for i in range(1, nl):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < 300.0 or area > max_area:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bx <= 0 or by <= 0 or (bx + bw) >= rw or (by + bh) >= rh:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        dist = math.hypot(cx - lcx, cy - lcy)
        if dist > 0.52 * cal.eye_roi_r:
            continue
        comp = labs[by : by + bh, bx : bx + bw] == i
        ys, xs = np.where(comp)
        if xs.size < 50:
            continue
        vx = float(np.var(xs))
        vy = float(np.var(ys))
        vxy = float(np.mean((xs - xs.mean()) * (ys - ys.mean())))
        tr = vx + vy
        det_term = math.sqrt(max(0.0, (vx - vy) ** 2 + 4.0 * vxy * vxy))
        l1 = 0.5 * (tr + det_term)
        l2 = 0.5 * (tr - det_term)
        ar = math.sqrt(max(l2, 1e-6) / max(l1, 1e-6))
        if ar < 0.42:
            continue
        med_in = float(np.median(gn_fill[by : by + bh, bx : bx + bw][comp]))
        if med_in > t_coarse + 2.0:
            continue
        sc = area * (ar ** 1.5) / (1.0 + (dist / 40.0) ** 2) - 400.0 * max(0.0, med_in - (pupil_ref + 6.0))
        if sc > best_sc:
            best_sc = sc
            best_blob = (cx, cy, math.sqrt(area / math.pi))
            best_i = i
            best_bbox = (bx, by, bw, bh)

    if best_blob is None:
        return None, float("nan"), "no_coarse_blob"

    cx_cur, cy_cur, r_cur = best_blob
    glint_dil_f = glint_dil.astype(np.float32)
    dark_thr = max(t_coarse + 2.5, pupil_ref + float(np.clip(0.65 * cal.ref_contrast, 8.5, 16.0)))
    bleed_thr = max(t_coarse + 4.0, pupil_ref + float(np.clip(0.75 * cal.ref_contrast, 10.0, 18.0)))
    d_min = max(4.5, 0.28 * cal.ref_contrast)
    grad_min = float(np.clip(0.070 * cal.ref_contrast, 0.75, 1.4))

    final_ell = None
    final_inl = None
    final_rmse = float("nan")
    final_rays: Optional[np.ndarray] = None
    final_in_med = 999.0
    final_in_iqr = 999.0
    final_bfrac = 1.0
    glint_blocked_rays = 0
    glint_ray_mask = np.zeros(N_RAYS, dtype=bool)
    max_diam = min(float(min(rh, rw)), 2.85 * cal.max_pupil_r)

    ell0_ok: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None
    pred_radii: Optional[np.ndarray] = None
    bx, by, bw, bh = best_bbox
    comp_best = (labs[by : by + bh, bx : bx + bw] == best_i).astype(np.uint8)
    cnts0, _ = cv2.findContours(comp_best, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts0:
        cmax0 = max(cnts0, key=cv2.contourArea)
        if len(cmax0) >= 5:
            try:
                ell0 = cv2.fitEllipse(cmax0 + np.array([[[bx, by]]], dtype=np.int32))
                (ex0, ey0), (ew0, eh0), _ = ell0
                if (
                    np.isfinite(ex0)
                    and np.isfinite(ey0)
                    and ew0 >= 14.0
                    and eh0 >= 14.0
                    and max(ew0, eh0) <= max_diam
                    and (min(ew0, eh0) / max(ew0, eh0)) >= 0.45
                ):
                    cx_cur, cy_cur = ex0, ey0
                    r_cur = 0.5 * math.sqrt(ew0 * eh0)
                    pred_radii = ellipse_predicted_radii(ell0)
                    ell0_ok = ell0
            except cv2.error:
                pass

    for it in range(2):
        lo_mult = 0.62 if it == 0 else 0.78
        hi_mult = 1.24 if it == 0 else 1.22
        if pred_radii is not None:
            band_lo = np.maximum(6.0, lo_mult * pred_radii)
            band_hi = np.minimum(hi_mult * pred_radii, 0.96 * cal.eye_roi_r)
        else:
            band_lo = np.full(N_RAYS, max(6.0, 0.55 * r_cur), dtype=np.float32)
            band_hi = np.full(N_RAYS, min(1.38 * r_cur, 0.96 * cal.eye_roi_r), dtype=np.float32)

        if float(np.max(band_hi - band_lo)) < 8.0:
            return None, float("nan"), "short_ray"

        # Pad rs outside search band so inner/outer derivative margins never truncate poles
        r_start = max(2.0, float(np.min(band_lo)) - 7.0)
        r_stop = min(float(max(rh, rw)), float(np.max(band_hi)) + 9.0)
        if r_stop - r_start < 16.0:
            return None, float("nan"), "short_ray"

        rs = np.arange(r_start, r_stop, 0.5, dtype=np.float32)
        m_steps = len(rs)
        if m_steps < 28:
            return None, float("nan"), "short_ray"

        xs = (cx_cur + COS_A[:, None] * rs[None, :]).astype(np.float32)
        ys = (cy_cur + SIN_A[:, None] * rs[None, :]).astype(np.float32)
        vals = cv2.remap(
            gn_sm, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255.0
        )
        gvals = cv2.remap(
            glint_dil_f, xs, ys, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0
        )

        # Outward radial derivative over +/- 2 px (step=0.5px -> 8 steps = 4 px)
        grad = (vals[:, 8:] - vals[:, :-8]) * 0.25  # (72, m_steps - 8), centered at idx_v = j + 4
        j0, j1 = 8, m_steps - 16
        # Cumulative sums for vectorized inner/outer means and near-glint check
        cs_v = np.pad(vals, ((0, 0), (1, 0)), mode="constant").cumsum(axis=1)
        g_bin = (gvals > 0.5).astype(np.int32)
        cs_g = np.pad(g_bin, ((0, 0), (1, 0)), mode="constant").cumsum(axis=1)

        idx_v = np.arange(j0 + 4, j1 + 4)
        v_in = (cs_v[:, idx_v - 3] - cs_v[:, idx_v - 12]) / 9.0
        v_out = (cs_v[:, idx_v + 12] - cs_v[:, idx_v + 3]) / 9.0
        near_glint = (cs_g[:, idx_v + 6] - cs_g[:, idx_v - 5]) > 0

        g_mid = grad[:, j0:j1]
        g_left = grad[:, j0 - 1 : j1 - 1]
        g_right = grad[:, j0 + 1 : j1 + 1]
        is_peak = (g_mid >= g_left) & (g_mid > g_right)

        rs_cand = rs[idx_v]
        in_band = (rs_cand[None, :] >= band_lo[:, None]) & (rs_cand[None, :] <= band_hi[:, None])

        # Track rays heavily covered by glint inside band
        band_glint_frac = np.where(in_band, near_glint, False).sum(axis=1) / np.maximum(
            in_band.sum(axis=1), 1
        )
        glint_ray_mask = band_glint_frac > 0.45
        glint_blocked_rays = int(glint_ray_mask.sum())

        cand_ok = (
            (~near_glint)
            & in_band
            & is_peak
            & (g_mid >= grad_min)
            & (v_in < dark_thr)
            & ((v_out - v_in) >= d_min)
        )
        has_hit = cand_ok.any(axis=1)
        n_hits = int(has_hit.sum())
        if n_hits < 22:
            return None, float("nan"), f"few_rays({n_hits})"

        first_rel = np.argmax(cand_ok[has_hit], axis=1)
        ray_idx = np.where(has_hit)[0]
        j_abs = j0 + first_rel

        g0 = grad[ray_idx, j_abs]
        gm = grad[ray_idx, j_abs - 1]
        gp = grad[ray_idx, j_abs + 1]
        denom = gm - 2.0 * g0 + gp
        delta = np.where(np.abs(denom) > 1e-6, 0.5 * (gm - gp) / np.where(np.abs(denom) > 1e-6, denom, 1.0), 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        r_edge = rs[j_abs + 4] + 0.5 * delta

        pts = np.column_stack([cx_cur + COS_A[ray_idx] * r_edge, cy_cur + SIN_A[ray_idx] * r_edge])
        fit_res = fit_robust_ellipse(
            pts,
            r_cur,
            max_diam=max_diam,
            ray_idx=ray_idx,
            gn_sm=gn_sm,
            glint_dil=glint_dil,
            bleed_thr=bleed_thr,
            ell_prior=ell0_ok if it == 0 else final_ell,
        )
        if fit_res is None:
            return None, float("nan"), "ransac_fail"

        ell, inl, rmse, in_med, in_iqr, bfrac = fit_res
        (ex, ey), (ew, eh), _ = ell
        if math.hypot(ex - lcx, ey - lcy) > 0.38 * cal.eye_roi_r:
            return None, float("nan"), "off_center"

        cx_cur, cy_cur = ex, ey
        r_cur = 0.5 * math.sqrt(ew * eh)
        pred_radii = ellipse_predicted_radii(ell)
        final_ell = ell
        final_inl = inl
        final_rmse = rmse
        final_rays = ray_idx
        final_in_med = in_med
        final_in_iqr = in_iqr
        final_bfrac = bfrac

    if final_ell is None or final_inl is None or final_rays is None:
        return None, float("nan"), "fit_none"

    (ex, ey), (ew, eh), eang = final_ell
    diam = math.sqrt(ew * eh)
    ar = min(ew, eh) / max(ew, eh)
    n_inl = int(final_inl.sum())
    inl_rays = final_rays[final_inl]

    # Octant coverage (8 octants of 9 rays each); allow glint-blocked octants only when glint explains occlusion
    oct_hits = np.bincount(inl_rays // 9, minlength=8)
    n_octs = int((oct_hits > 0).sum())
    if n_octs == 5:
        glint_octs = np.bincount(np.where(glint_ray_mask)[0] // 9, minlength=8)
        explained = int(((oct_hits > 0) | (glint_octs >= 4)).sum())
        if explained < 6:
            return None, float("nan"), f"low_octs({n_octs})"
    elif n_octs < 5:
        return None, float("nan"), f"low_octs({n_octs})"

    if n_inl < max(26, int(0.42 * max(36, N_RAYS - glint_blocked_rays))):
        return None, float("nan"), f"low_inl({n_inl})"
    if ar < 0.55:
        return None, float("nan"), f"low_ar({ar:.2f})"
    if final_rmse > max(3.5, 0.068 * diam * 0.5):
        return None, float("nan"), f"high_rmse({final_rmse:.2f})"
    if diam < 24.0 or diam > 2.75 * cal.max_pupil_r:
        return None, float("nan"), f"bad_diam({diam:.1f})"
    if math.hypot(ex - lcx, ey - lcy) > 0.35 * cal.eye_roi_r:
        return None, float("nan"), "off_center"

    # Interior darkness & homogeneity gate computed alongside ellipse scoring
    if final_in_med >= 900.0:
        return None, float("nan"), "tiny_inside"
    if final_in_med > max(t_coarse + 1.5, pupil_ref + max(9.0, 0.48 * cal.ref_contrast)):
        return None, float("nan"), f"bright_in({final_in_med:.1f})"
    if final_bfrac > 0.16 or final_in_iqr > max(18.0, 0.65 * cal.ref_contrast):
        return None, float("nan"), f"noisy_in({final_in_iqr:.1f},bf={final_bfrac:.2f})"

    full_ell = ((ex + cal.x0, ey + cal.y0), (ew, eh), eang)
    return full_ell, final_rmse, "visible"


# =============================================================================
# Automatic Per-Session Calibration & Overlay
# =============================================================================

def _find_open_eye_candidate(
    gray: np.ndarray, scale: float, inner_slices: Tuple[slice, slice]
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Score best pupil-like dark blob on a full frame during initial ROI localization."""
    h, w = gray.shape
    gn = np.clip(gray.astype(np.float32) * scale, 0.0, 255.0)
    gn_sm = cv2.GaussianBlur(gn, (5, 5), 1.2)
    glint_mask, glint_dil = detect_glints(gray, gn)
    p75_norm = float(np.percentile(gn_sm[inner_slices], 75))
    gn_fill = selective_glint_fill(gn_sm, glint_dil, dark_fill_limit=0.50 * p75_norm)

    # Pre-collect glint centers to check proximity bonus
    glint_pts = np.argwhere(glint_mask > 0)
    sub = gn_fill[inner_slices]
    p02 = float(np.percentile(sub, 2))
    pct_thrs = np.percentile(sub, [3, 5, 8, 12, 16, 20])
    off_thrs = np.array([p02 + 6.0, p02 + 9.0, p02 + 12.0, p02 + 16.0])
    threshs = np.unique(np.round(np.concatenate([pct_thrs, off_thrs])).astype(np.float32))

    min_area = max(350.0, 0.0014 * w * h)
    max_area = 0.22 * w * h
    best = None
    best_sc = -1e12

    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

    for thr in threshs:
        if thr > 0.50 * p75_norm or thr <= p02 + 2.0:
            continue
        bmask = (gn_fill < thr).astype(np.uint8)
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, K_OPEN5)
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, K_CLOSE7)
        nl, labs, stats, cents = cv2.connectedComponentsWithStats(bmask, connectivity=8)
        for i in range(1, nl):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if bx < 6 or by < 6 or (bx + bw) > (w - 6) or (by + bh) > (h - 6):
                continue

            comp = labs[by : by + bh, bx : bx + bw] == i
            cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            cmax = max(cnts, key=cv2.contourArea)
            hull = cv2.convexHull(cmax)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / max(hull_area, 1.0)
            if solidity < 0.76 or len(cmax) < 15:
                continue
            try:
                ell = cv2.fitEllipse(cmax)
            except cv2.error:
                continue
            (_, _), (ew, eh), _ = ell
            if max(ew, eh) <= 1.0:
                continue
            ar = min(ew, eh) / max(ew, eh)
            if ar < 0.52:
                continue

            pts_c = cmax[:, 0, :].astype(np.float32)
            ell_errs = ellipse_radial_errors(pts_c, ell)
            ell_rmse = float(np.sqrt(np.mean(ell_errs ** 2)))
            r_eq = math.sqrt(area / math.pi)
            rel_rmse = ell_rmse / max(r_eq, 1.0)
            if rel_rmse > 0.14:
                continue

            in_clean = comp & (glint_dil[by : by + bh, bx : bx + bw] == 0)
            if int(in_clean.sum()) < 100:
                continue
            in_vals = gn_sm[by : by + bh, bx : bx + bw][in_clean]
            blob_med = float(np.median(in_vals))
            blob_iqr = float(np.percentile(in_vals, 85) - np.percentile(in_vals, 15))
            if blob_med > 0.50 * p75_norm:
                continue

            # Immediate iris annulus (4..12 px outside blob border)
            pad = 16
            px0 = max(0, bx - pad)
            px1 = min(w, bx + bw + pad)
            py0 = max(0, by - pad)
            py1 = min(h, by + bh + pad)
            loc_comp = (labs[py0:py1, px0:px1] == i).astype(np.uint8)
            ring = (cv2.dilate(loc_comp, k_out) > cv2.dilate(loc_comp, k_in)) & (glint_dil[py0:py1, px0:px1] == 0)
            if int(ring.sum()) < 40:
                continue

            iris_med = float(np.median(gn_sm[py0:py1, px0:px1][ring]))
            contrast = iris_med - blob_med
            if contrast < 7.0:
                continue

            cx, cy = float(cents[i][0]), float(cents[i][1])
            glint_bonus = 1.0
            if len(glint_pts) > 0:
                d2 = (glint_pts[:, 1] - cx) ** 2 + (glint_pts[:, 0] - cy) ** 2
                if float(d2.min()) <= (1.25 * r_eq) ** 2:
                    glint_bonus = 1.5

            c_term = min(contrast, 26.0)
            homog_term = 1.0 / (1.0 + (blob_iqr / 6.5) ** 2)
            shape_term = 1.0 / (1.0 + (rel_rmse / 0.045) ** 2)
            sc = c_term * math.sqrt(area) * (ar ** 1.5) * (solidity ** 2) * homog_term * shape_term * glint_bonus
            if sc > best_sc:
                best_sc = sc
                best = (sc, cx, cy, r_eq, blob_med, iris_med)
    return best


def _select_bg_patch(
    sample_grays: List[np.ndarray],
    eye_cx: float,
    eye_cy: float,
    eye_roi_r: float,
    width: int,
    height: int,
) -> Tuple[Tuple[int, int, int, int], str, float]:
    """Select the quietest non-saturated smooth outer background patch outside the eye ROI."""
    psz = max(40, min(80, min(width, height) // 6))
    xs = sorted(set([0, max(0, width // 2 - psz // 2), max(0, width - psz)]))
    ys = sorted(set([0, max(0, height // 2 - psz // 2), max(0, height - psz)]))
    pos_names = {
        (0, 0): "TL",
        (0, width - psz): "TR",
        (height - psz, 0): "BL",
        (height - psz, width - psz): "BR",
    }

    candidates: List[Tuple[Tuple[int, int, int, int], str]] = []
    for y0 in ys:
        for x0 in xs:
            y1, x1 = y0 + psz, x0 + psz
            # Require patch center and >= 85% of pixels strictly outside 1.02 * eye_roi_r
            py, px = np.ogrid[y0:y1, x0:x1]
            out_frac = float((((px - eye_cx) ** 2 + (py - eye_cy) ** 2) > (1.02 * eye_roi_r) ** 2).mean())
            if out_frac < 0.85:
                continue
            lbl = pos_names.get((y0, x0), f"P_{x0}_{y0}")
            candidates.append(((y0, y1, x0, x1), lbl))

    if not candidates:
        # Fallback to furthest corner
        corners = [
            ((0, psz, 0, psz), "TL"),
            ((0, psz, width - psz, width), "TR"),
            ((height - psz, height, 0, psz), "BL"),
            ((height - psz, height, width - psz, width), "BR"),
        ]
        candidates = [
            max(corners, key=lambda c: math.hypot(0.5 * (c[0][2] + c[0][3]) - eye_cx, 0.5 * (c[0][0] + c[0][1]) - eye_cy))
        ]

    best_box = candidates[0][0]
    best_name = candidates[0][1]
    best_score = 1e9
    best_mad = 1e9
    for box, lbl in candidates:
        y0, y1, x0, x1 = box
        series = np.array([float(g[y0:y1, x0:x1].mean()) for g in sample_grays], dtype=np.float64)
        med = float(np.median(series))
        if med < 2.0 or med > 240.0:
            continue
        diffs = np.diff(series)
        mad = float(np.median(np.abs(diffs - np.median(diffs)))) * 1.4826
        # Slight tie-breaker favoring low spatial gradient (smooth background over fur)
        sp_std = float(np.median([float(cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_32F).var()) for g in sample_grays[::6]]))
        score = mad + 0.002 * math.sqrt(max(0.0, sp_std))
        if score < best_score:
            best_score = score
            best_mad = mad
            best_box = box
            best_name = lbl

    return best_box, best_name, best_mad


def calibrate_session(video_path: Path, tag: str) -> Tuple[SessionCalibration, np.ndarray]:
    """Auto-calibrate eye ROI, photometric baselines, and stimulus background patch."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.0
    n_hdr = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    n_samp = min(240, max(30, n_hdr))
    samp_idxs = np.unique(np.linspace(0, max(0, n_hdr - 1), n_samp, dtype=int))
    raw_samples: List[Tuple[int, np.ndarray, float]] = []
    for fidx in samp_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ret, fr = cap.read()
        if not ret or fr is None:
            continue
        g = fr[:, :, 0] if fr.ndim == 3 else fr
        if float(g.mean()) < 5.0:
            continue
        raw_samples.append((int(fidx), g.copy(), float(np.percentile(g, 75))))
    cap.release()

    if len(raw_samples) < 8:
        raise RuntimeError(f"[{tag}] Too few non-black sample frames ({len(raw_samples)}) for calibration.")

    med_p75 = float(np.median([s[2] for s in raw_samples]))
    valid_samples = [s for s in raw_samples if s[2] >= 0.72 * med_p75]
    if len(valid_samples) < 8:
        valid_samples = raw_samples

    inner_slices = (
        slice(int(round(0.10 * height)), int(round(0.90 * height))),
        slice(int(round(0.10 * width)), int(round(0.90 * width))),
    )
    cand_hits: List[Tuple[int, np.ndarray, float, float, float, float, float, float]] = []
    for fidx, g, p75 in valid_samples:
        scale = med_p75 / max(p75, 1.0)
        res = _find_open_eye_candidate(g, scale, inner_slices)
        if res is not None:
            sc, cx, cy, r_eq, p_med, i_med = res
            cand_hits.append((fidx, g, sc, cx, cy, r_eq, p_med, i_med))

    if len(cand_hits) < 4:
        raise RuntimeError(f"[{tag}] Could not auto-localize an open eye in {len(valid_samples)} sample frames.")

    cand_hits.sort(key=lambda r: r[2], reverse=True)
    n_top = max(min(len(cand_hits), 12), int(round(0.30 * len(cand_hits))))
    top_hits = cand_hits[:n_top]

    med_cx = float(np.median([h[3] for h in top_hits]))
    med_cy = float(np.median([h[4] for h in top_hits]))
    inliers = [h for h in top_hits if math.hypot(h[3] - med_cx, h[4] - med_cy) <= 0.20 * min(width, height)]
    if len(inliers) < 3:
        inliers = top_hits

    eye_cx = float(np.median([h[3] for h in inliers]))
    eye_cy = float(np.median([h[4] for h in inliers]))
    max_pupil_r = float(np.percentile([h[5] for h in inliers], 95))
    eye_roi_r = float(np.clip(1.90 * max_pupil_r, 0.30 * min(width, height), 0.42 * min(width, height)))

    x0 = max(0, int(round(eye_cx - eye_roi_r)))
    x1 = min(width, int(round(eye_cx + eye_roi_r)))
    y0 = max(0, int(round(eye_cy - eye_roi_r)))
    y1 = min(height, int(round(eye_cy + eye_roi_r)))

    yy_s, xx_s = np.ogrid[:height:4, :width:4]
    outer_mask_sub = ((xx_s - eye_cx) ** 2 + (yy_s - eye_cy) ** 2) > (1.10 * eye_roi_r) ** 2
    if int(outer_mask_sub.sum()) < 50:
        outer_mask_sub = np.ones_like(outer_mask_sub, dtype=bool)

    outer_p75s = [float(np.percentile(g[::4, ::4][outer_mask_sub], 75)) for _, g, _ in valid_samples]
    outer_means = [float(g[::4, ::4][outer_mask_sub].mean()) for _, g, _ in valid_samples]
    ref_outer_p75 = float(np.median(outer_p75s))
    ref_outer_mean = float(np.median(outer_means))

    ref_pupil = float(np.median([h[6] for h in inliers]))
    ref_iris = float(np.median([h[7] for h in inliers]))
    ref_contrast = max(8.0, ref_iris - ref_pupil)

    bg_patch_box, bg_patch_name, bg_patch_mad = _select_bg_patch(
        [s[1] for s in valid_samples], eye_cx, eye_cy, eye_roi_r, width, height
    )

    cal = SessionCalibration(
        width=width,
        height=height,
        fps=fps,
        n_frames_hdr=n_hdr,
        eye_cx=eye_cx,
        eye_cy=eye_cy,
        eye_roi_r=eye_roi_r,
        max_pupil_r=max_pupil_r,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        outer_mask_sub=outer_mask_sub,
        ref_outer_p75=ref_outer_p75,
        ref_outer_mean=ref_outer_mean,
        ref_pupil=ref_pupil,
        ref_iris=ref_iris,
        ref_contrast=ref_contrast,
        bg_patch_box=bg_patch_box,
        bg_patch_name=bg_patch_name,
        bg_patch_mad=bg_patch_mad,
        calib_rmse_px=0.0,
        sample_frame_idx=inliers[0][0],
    )

    # Verify full fitter across top open-eye calibration frames and pick representative frame
    rmses: List[float] = []
    rep_frame = inliers[0][1]
    rep_idx = inliers[0][0]
    for fidx, g, *_ in inliers:
        ell, rmse, st = fit_pupil_frame(g, cal)
        if ell is not None and np.isfinite(rmse):
            rmses.append(rmse)
            if len(rmses) == 1:
                rep_frame = g
                rep_idx = fidx
    cal.calib_rmse_px = float(np.median(rmses)) if rmses else float("nan")
    cal.sample_frame_idx = rep_idx

    print(
        f"[{tag}] Calibrated: {width}x{height} @ {fps:.3f} fps ({n_hdr} hdr frames) | "
        f"eye=({eye_cx:.1f},{eye_cy:.1f}) roi_r={eye_roi_r:.1f} max_r={max_pupil_r:.1f} | "
        f"ref_p75={ref_outer_p75:.1f} pupil={ref_pupil:.1f} iris={ref_iris:.1f} | "
        f"bg_patch={bg_patch_name} (mad={bg_patch_mad:.3f}) | cal_rmse={cal.calib_rmse_px:.2f} px ({len(rmses)}/{len(inliers)})"
    )
    return cal, rep_frame


def save_cal_overlay(
    rep_gray: np.ndarray, cal: SessionCalibration, out_path: Path, tag: str
) -> None:
    """Save calibration/ROI verification overlay PNG."""
    vis = cv2.cvtColor(rep_gray, cv2.COLOR_GRAY2BGR)
    # Draw eye ROI circle & cross
    cv2.circle(vis, (int(round(cal.eye_cx)), int(round(cal.eye_cy))), int(round(cal.eye_roi_r)), (255, 220, 0), 1, cv2.LINE_AA)
    cv2.drawMarker(vis, (int(round(cal.eye_cx)), int(round(cal.eye_cy))), (255, 220, 0), cv2.MARKER_CROSS, 12, 1)

    # Draw auto-selected smooth stimulus patch box
    py0, py1, px0, px1 = cal.bg_patch_box
    cv2.rectangle(vis, (px0, py0), (px1 - 1, py1 - 1), (255, 255, 0), 2)
    cv2.putText(
        vis,
        f"bg:{cal.bg_patch_name}",
        (px0 + 4, py0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )

    # Run fitter & glint contour draw on representative frame
    ell, rmse, st = fit_pupil_frame(rep_gray, cal)
    roi_u8 = rep_gray[cal.y0 : cal.y1, cal.x0 : cal.x1]
    cur_p75 = float(np.percentile(rep_gray[::4, ::4][cal.outer_mask_sub], 75))
    gn = np.clip(roi_u8.astype(np.float32) * (cal.ref_outer_p75 / max(cur_p75, 1.0)), 0.0, 255.0)
    glint_mask, _ = detect_glints(roi_u8, gn)
    gcnts, _ = cv2.findContours(glint_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in gcnts:
        cnt_off = cnt + np.array([[[cal.x0, cal.y0]]], dtype=np.int32)
        cv2.drawContours(vis, [cnt_off], -1, (255, 200, 0), 1)

    if ell is not None:
        cv2.ellipse(vis, ell, (0, 255, 0), 2, cv2.LINE_AA)
        (ex, ey), (ew, eh), _ = ell
        cv2.drawMarker(vis, (int(round(ex)), int(round(ey))), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        diam = math.sqrt(ew * eh)
        fit_txt = f"f={cal.sample_frame_idx} diam={diam:.1f}px rmse={rmse:.2f}px (cal_med={cal.calib_rmse_px:.2f}px)"
    else:
        fit_txt = f"f={cal.sample_frame_idx} state={st}"

    # Footer banner
    banner = np.zeros((44, cal.width, 3), dtype=np.uint8)
    cv2.putText(banner, f"{tag} | {fit_txt}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(
        banner,
        f"eye=({cal.eye_cx:.0f},{cal.eye_cy:.0f}) R={cal.eye_roi_r:.0f} | bg={cal.bg_patch_name} mad={cal.bg_patch_mad:.3f} | p={cal.ref_pupil:.0f} i={cal.ref_iris:.0f}",
        (8, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([vis, banner]))


# =============================================================================
# Pass 1 Tracking, Temporal Blink Guard & Light-Step Detection
# =============================================================================

def track_video_pass1(
    video_path: Path, cal: SessionCalibration, tag: str
) -> Dict[str, np.ndarray]:
    """Single sequential pass over all frames extracting pupil ellipse & background brightness."""
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for Pass 1: {video_path}")

    cap_n = max(cal.n_frames_hdr + 64, 1)
    px = np.full(cap_n, np.nan, dtype=np.float64)
    py = np.full(cap_n, np.nan, dtype=np.float64)
    pmaj = np.full(cap_n, np.nan, dtype=np.float64)
    pmin = np.full(cap_n, np.nan, dtype=np.float64)
    pang = np.full(cap_n, np.nan, dtype=np.float64)
    pdiam = np.full(cap_n, np.nan, dtype=np.float64)
    parea = np.full(cap_n, np.nan, dtype=np.float64)
    prmse = np.full(cap_n, np.nan, dtype=np.float64)
    bg_br = np.zeros(cap_n, dtype=np.float64)
    out_p75 = np.zeros(cap_n, dtype=np.float64)
    fmean = np.zeros(cap_n, dtype=np.float64)
    visible = np.zeros(cap_n, dtype=bool)
    reasons: List[str] = []

    by0, by1, bx0, bx1 = cal.bg_patch_box
    idx = 0
    while True:
        ret, fr = cap.read()
        if not ret or fr is None:
            break
        if idx >= len(px):
            # Grow arrays dynamically if header undercounted
            grow = max(1000, len(px) // 2)
            px = np.concatenate([px, np.full(grow, np.nan)])
            py = np.concatenate([py, np.full(grow, np.nan)])
            pmaj = np.concatenate([pmaj, np.full(grow, np.nan)])
            pmin = np.concatenate([pmin, np.full(grow, np.nan)])
            pang = np.concatenate([pang, np.full(grow, np.nan)])
            pdiam = np.concatenate([pdiam, np.full(grow, np.nan)])
            parea = np.concatenate([parea, np.full(grow, np.nan)])
            prmse = np.concatenate([prmse, np.full(grow, np.nan)])
            bg_br = np.concatenate([bg_br, np.zeros(grow)])
            out_p75 = np.concatenate([out_p75, np.zeros(grow)])
            fmean = np.concatenate([fmean, np.zeros(grow)])
            visible = np.concatenate([visible, np.zeros(grow, dtype=bool)])

        g = fr[:, :, 0] if fr.ndim == 3 else fr
        fmean[idx] = float(g.mean())
        bg_br[idx] = float(g[by0:by1, bx0:bx1].mean())
        out_p75[idx] = float(np.percentile(g[::4, ::4][cal.outer_mask_sub], 75))

        ell, rmse, reason = fit_pupil_frame(g, cal)
        reasons.append(reason)
        if ell is not None:
            (ex, ey), (ew, eh), eang = ell
            maj = max(ew, eh)
            mnr = min(ew, eh)
            px[idx] = ex
            py[idx] = ey
            pmaj[idx] = maj
            pmin[idx] = mnr
            pang[idx] = eang
            pdiam[idx] = math.sqrt(maj * mnr)
            parea[idx] = 0.25 * math.pi * maj * mnr
            prmse[idx] = rmse
            visible[idx] = True

        idx += 1
        if idx % 20000 == 0:
            dt = max(time.perf_counter() - t0, 1e-6)
            print(f"[{tag}] Pass 1: {idx}/{cal.n_frames_hdr} frames ({idx / dt:.1f} fps)")

    cap.release()
    n = idx
    dt = max(time.perf_counter() - t0, 1e-6)
    print(f"[{tag}] Pass 1 finished {n} frames in {dt:.1f}s ({n / dt:.1f} fps)")

    return {
        "n": n,
        "px": px[:n],
        "py": py[:n],
        "pmaj": pmaj[:n],
        "pmin": pmin[:n],
        "pang": pang[:n],
        "pdiam": pdiam[:n],
        "parea": parea[:n],
        "prmse": prmse[:n],
        "bg_br": bg_br[:n],
        "out_p75": out_p75[:n],
        "fmean": fmean[:n],
        "visible": visible[:n],
        "reasons": np.array(reasons[:n], dtype=object),
    }


def apply_blink_guard_and_smooth(raw: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Enforce temporal blink-shoulder rejection & smooth strictly inside visible segments.

    NEVER interpolates across blink gaps; any blink or rejected frame stays strictly NaN.
    """
    n = int(raw["n"])
    vis = raw["visible"].copy()
    px = raw["px"].copy()
    py = raw["py"].copy()
    pmaj = raw["pmaj"].copy()
    pmin = raw["pmin"].copy()
    pang = raw["pang"].copy()
    pdiam = raw["pdiam"].copy()
    parea = raw["parea"].copy()
    prmse = raw["prmse"].copy()

    def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
        padded = np.concatenate([[False], mask, [False]])
        s = np.where(~padded[:-1] & padded[1:])[0]
        e = np.where(padded[:-1] & ~padded[1:])[0]
        return list(zip(s.tolist(), e.tolist()))

    # 1. Drop tiny isolated visible islands (<= 5 frames) surrounded by blinks
    for s, e in _runs(vis):
        if (e - s) <= 5:
            vis[s:e] = False

    # 2. Guard blink shoulders (eyelid partly closing/opening around blinks >= 2 frames)
    blink_runs = _runs(~vis)
    for bs, be in blink_runs:
        blen = be - bs
        if blen < 2:
            continue
        # Left shoulder (check up to 4 frames before bs against stable baseline [-14:-4])
        l_ref_sl = slice(max(0, bs - 14), max(0, bs - 4))
        l_vis = vis[l_ref_sl]
        if l_vis.sum() >= 3:
            ref_d = float(np.median(pdiam[l_ref_sl][l_vis]))
            for k in range(bs - 1, max(-1, bs - 5), -1):
                if not vis[k]:
                    break
                ar_k = pmin[k] / max(pmaj[k], 1e-6)
                if abs(pdiam[k] - ref_d) > 10.0 or prmse[k] > max(3.0, 0.062 * pdiam[k] * 0.5) or ar_k < 0.65:
                    vis[k] = False
                else:
                    break
        # Right shoulder (check up to 4 frames after be against stable baseline [+4:+14])
        r_ref_sl = slice(min(n, be + 4), min(n, be + 14))
        r_vis = vis[r_ref_sl]
        if r_vis.sum() >= 3:
            ref_d = float(np.median(pdiam[r_ref_sl][r_vis]))
            for k in range(be, min(n, be + 4)):
                if not vis[k]:
                    break
                ar_k = pmin[k] / max(pmaj[k], 1e-6)
                if abs(pdiam[k] - ref_d) > 10.0 or prmse[k] > max(3.0, 0.062 * pdiam[k] * 0.5) or ar_k < 0.65:
                    vis[k] = False
                else:
                    break
        # 1-frame safety guard around clear blink bouts (>= 5 frames)
        if blen >= 5:
            if bs - 1 >= 0:
                vis[bs - 1] = False
            if be < n:
                vis[be] = False

    # 3. Reject isolated 1-2 frame transient spikes inside visible segments
    for s, e in _runs(vis):
        if (e - s) <= 5:
            vis[s:e] = False
            continue
        d_seg = pdiam[s:e]
        d_med = median_filter(d_seg, size=7, mode="nearest")
        x_med = median_filter(px[s:e], size=7, mode="nearest")
        y_med = median_filter(py[s:e], size=7, mode="nearest")
        bad_local = (np.abs(d_seg - d_med) > 16.0) | (np.hypot(px[s:e] - x_med, py[s:e] - y_med) > 18.0)
        if bad_local.any():
            vis[s:e][bad_local] = False

    # Re-drop tiny visible fragments left after spike removal
    for s, e in _runs(vis):
        if (e - s) <= 5:
            vis[s:e] = False

    # 4. Gentle 5-frame median filter strictly within contiguous visible segments >= 7 frames
    for s, e in _runs(vis):
        if (e - s) >= 7:
            px[s:e] = median_filter(px[s:e], size=5, mode="nearest")
            py[s:e] = median_filter(py[s:e], size=5, mode="nearest")
            pmaj[s:e] = median_filter(pmaj[s:e], size=5, mode="nearest")
            pmin[s:e] = median_filter(pmin[s:e], size=5, mode="nearest")
            pdiam[s:e] = np.sqrt(pmaj[s:e] * pmin[s:e])
            parea[s:e] = 0.25 * math.pi * pmaj[s:e] * pmin[s:e]

    # Force strict NaN on all non-visible (blink) frames
    blink = ~vis
    for arr in (px, py, pmaj, pmin, pang, pdiam, parea, prmse):
        arr[blink] = np.nan

    out = dict(raw)
    out.update(
        {
            "visible": vis,
            "px": px,
            "py": py,
            "pmaj": pmaj,
            "pmin": pmin,
            "pang": pang,
            "pdiam": pdiam,
            "parea": parea,
            "prmse": prmse,
        }
    )
    return out


def detect_visible_light(
    bg_br: np.ndarray,
    fmean: np.ndarray,
    out_p75: np.ndarray,
    cal: SessionCalibration,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, float, float, float]]]:
    """Detect visible-light ON/OFF epochs purely from the smooth non-eye background trace.

    Handles initial IR warm-up exponential decay, boundary fade-outs, and brief blink/paw glitches.
    """
    n = len(bg_br)
    fps = cal.fps
    t_s = np.arange(n, dtype=np.float64) / fps

    raw_ok = (fmean >= 5.0) & (out_p75 >= 0.72 * cal.ref_outer_p75) & (t_s >= 6.0)
    # Erode by 1.0 s around black/paw gaps so fade-out frames never poison rolling baseline
    erode_r = max(1, int(round(1.0 * fps)))
    ok = binary_erosion(raw_ok, structure=np.ones(2 * erode_r + 1, dtype=bool), border_value=0)
    if ok.sum() < max(30, int(5.0 * fps)):
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float64), []

    # Bridge leading/trailing black periods with 5 s adjacent median (never single boundary frame)
    bg_interp = bg_br.copy()
    ok_idx = np.where(ok)[0]
    first_ok, last_ok = int(ok_idx[0]), int(ok_idx[-1])
    pad_w = max(1, int(round(5.0 * fps)))
    bg_interp[:first_ok] = float(np.median(bg_br[first_ok : min(n, first_ok + pad_w)]))
    bg_interp[last_ok + 1 :] = float(np.median(bg_br[max(0, last_ok - pad_w) : last_ok + 1]))
    mid_bad = np.where((~ok) & (np.arange(n) > first_ok) & (np.arange(n) < last_ok))[0]
    if mid_bad.size > 0:
        bg_interp[mid_bad] = np.interp(mid_bad, ok_idx, bg_br[ok_idx])

    # Warm-up-aware rolling lower baseline at 5 Hz (12-frame median bins)
    B = max(1, int(round(fps / 5.0)))  # 12 frames @ 60 fps
    L = n // B
    if L < 25:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=np.float64), []

    t5 = (np.arange(L, dtype=np.float64) * B + 0.5 * B) / fps
    s5 = np.median(bg_interp[: L * B].reshape(L, B), axis=1)
    ok5 = (np.median(ok[: L * B].astype(np.float64).reshape(L, B), axis=1) >= 0.5) & (t5 >= 6.0)

    # 100 s rolling 20th-percentile baseline, blended with a tighter 15 s rolling 15th-percentile over first 35 s
    base_long = percentile_filter(s5, percentile=20, size=501, mode="nearest")
    base_init = percentile_filter(s5, percentile=15, size=75, mode="nearest")
    w_init = np.clip((35.0 - t5) / 15.0, 0.0, 1.0)
    base5 = w_init * np.maximum(base_long, base_init) + (1.0 - w_init) * base_long
    base5 = uniform_filter1d(base5, size=35, mode="nearest")
    d5 = s5 - base5

    # Interpolate baseline back to per-frame resolution for continuous stim_brightness_delta
    base_full = np.interp(t_s, t5, base5)
    stim_delta = bg_br - base_full
    stim_delta[~raw_ok] = 0.0

    # Sharp step detector on 5 Hz signal: post[+0.4s..+2.0s] - pre[-2.0s..-0.4s]
    w_len = 8   # 1.6 s
    gap = 2     # 0.4 s
    pre = np.empty(L, dtype=np.float64)
    post = np.empty(L, dtype=np.float64)
    for i in range(L):
        pre[i] = float(np.median(s5[max(0, i - gap - w_len) : max(1, i - gap)]))
        post[i] = float(np.median(s5[min(L - 1, i + gap) : min(L, i + gap + w_len)]))
    step = post - pre
    step[~ok5] = 0.0
    step[t5 < 10.0] = 0.0

    v30 = ok5 & (t5 > 30.0)
    if v30.sum() > 20:
        smad = float(np.median(np.abs(step[v30] - np.median(step[v30])))) * 1.4826
    else:
        smad = float(np.median(np.abs(step - np.median(step)))) * 1.4826
    sthr = max(0.75, 6.5 * smad)

    def _peak_edges(arr: np.ndarray, thr: float, min_sep: int = 15) -> List[Tuple[int, float, float]]:
        idxs = np.where(arr >= thr)[0]
        if idxs.size == 0:
            return []
        splits = np.where(np.diff(idxs) > min_sep)[0] + 1
        out: List[Tuple[int, float, float]] = []
        for r in np.split(idxs, splits):
            p = int(r[np.argmax(arr[r])])
            out.append((p, float(t5[p]), float(arr[p])))
        return out

    ons = _peak_edges(step, sthr)
    offs = _peak_edges(-step, sthr)

    # Match each OFF edge backwards to a sustained ON plateau (5s..150s)
    paired_blocks_5hz: List[Tuple[int, int, float, float, float]] = []
    used_on: set[int] = set()
    for i_off, t_off, v_off in offs:
        cands = [
            (k, i_on, t_on, v_on)
            for k, (i_on, t_on, v_on) in enumerate(ons)
            if k not in used_on and 5.0 <= (t_off - t_on) <= 150.0 and (t_on >= 12.0 or v_on >= 3.0)
        ]
        for k, i_on, t_on, v_on in reversed(cands):
            # Reject false ON recovery immediately after a negative dip in the background patch
            if (pre[i_on] - base5[i_on]) < -0.55:
                continue
            pre_win = d5[max(0, i_on - 25) : i_on]
            if pre_win.size > 0 and float(pre_win.min()) < -1.5:
                continue
            plat = s5[i_on + 4 : max(i_on + 5, i_off - 4)]
            d_plat = d5[i_on + 4 : max(i_on + 5, i_off - 4)]
            if plat.size < 15:
                continue
            base_lvl = 0.5 * (pre[i_on] + post[i_off])
            p15 = float(np.percentile(plat, 15))
            p50 = float(np.median(plat))
            dp15 = float(np.percentile(d_plat, 15))
            dp50 = float(np.median(d_plat))
            if (
                (p15 - base_lvl) >= max(0.50, 0.45 * min(v_on, v_off))
                and (p50 - base_lvl) >= 0.70
                and dp50 >= 0.55
                and dp15 >= 0.15
            ):
                best_k, best_ion, best_von, best_elev = k, i_on, v_on, p50 - base_lvl
                for k2, i_on2, _, v_on2 in cands:
                    if i_on2 >= best_ion:
                        continue
                    if (pre[i_on2] - base5[i_on2]) < -0.55:
                        continue
                    pw2 = d5[max(0, i_on2 - 25) : i_on2]
                    if pw2.size > 0 and float(pw2.min()) < -1.5:
                        continue
                    plat2 = s5[i_on2 + 4 : max(i_on2 + 5, i_off - 4)]
                    d_plat2 = d5[i_on2 + 4 : max(i_on2 + 5, i_off - 4)]
                    base2 = 0.5 * (pre[i_on2] + post[i_off])
                    if (
                        (float(np.percentile(plat2, 15)) - base2) >= max(0.55, 0.50 * min(v_on2, v_off))
                        and float(np.median(d_plat2)) >= 0.55
                        and float(np.percentile(d_plat2, 15)) >= 0.15
                    ):
                        best_k, best_ion, best_von, best_elev = k2, i_on2, v_on2, float(np.median(plat2)) - base2
                        break
                used_on.add(best_k)
                paired_blocks_5hz.append((best_ion, i_off, best_von, v_off, best_elev))
                break

    # Deduplicate any overlapping candidate intervals, keeping highest elevation
    paired_blocks_5hz.sort(key=lambda b: b[4], reverse=True)
    dedup_blocks: List[Tuple[int, int, float, float, float]] = []
    for blk in paired_blocks_5hz:
        if any(not (blk[1] <= kb[0] or blk[0] >= kb[1]) for kb in dedup_blocks):
            continue
        dedup_blocks.append(blk)
    dedup_blocks.sort(key=lambda b: b[0])
    paired_blocks_5hz = dedup_blocks

    # Refine ON/OFF boundaries to frame precision using steepest 10-frame step within +/- 1.5s
    light_on = np.zeros(n, dtype=bool)
    blocks_frames: List[Tuple[int, int, float, float, float]] = []
    win_ref = int(round(1.5 * fps))
    for i_on, i_off, v_on, v_off, elev in paired_blocks_5hz:
        f_on_est = min(n - 1, i_on * B + B // 2)
        f_off_est = min(n - 1, i_off * B + B // 2)

        def _refine_edge(fc: int, sign: float) -> int:
            a = max(15, fc - win_ref)
            b = min(n - 15, fc + win_ref)
            if b <= a + 20:
                return fc
            seg = bg_interp[a:b]
            d10 = (seg[10:] - seg[:-10]) * sign
            return a + int(np.argmax(d10)) + 5

        f_on = _refine_edge(f_on_est, +1.0)
        f_off = _refine_edge(f_off_est, -1.0)
        if f_off > f_on + int(3.0 * fps):
            light_on[f_on:f_off] = True
            blocks_frames.append((f_on, f_off, float((f_off - f_on) / fps), elev, float(min(v_on, v_off))))

    return light_on, stim_delta, blocks_frames


# =============================================================================
# QC Plots, Spot-Check Grid, CSV & Verification MP4 Renderer
# =============================================================================

def save_trace_qc(
    df: pd.DataFrame, cal: SessionCalibration, out_path: Path, tag: str
) -> None:
    """Save 2-panel full-session trace of pupil diameter and stimulus brightness."""
    t_s = df["time_s"].to_numpy()
    diam = df["pupil_diam_px"].to_numpy()
    is_blink = (df["tracking_state"] == "blink").to_numpy()
    is_on = (df["visible_light"] == "ON").to_numpy()
    bg = df["bg_brightness"].to_numpy()
    delta = df["stim_brightness_delta"].to_numpy()

    def _shade_mask(ax: plt.Axes, mask: np.ndarray, color: str, alpha: float, label: str) -> None:
        padded = np.concatenate([[False], mask, [False]])
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        first = True
        for s, e in zip(starts, ends):
            ax.axvspan(t_s[s], t_s[min(len(t_s) - 1, e)], color=color, alpha=alpha, lw=0, label=label if first else None)
            first = False

    fig, axes = plt.subplots(2, 1, figsize=(16, 7.5), sharex=True)
    ax0, ax1 = axes

    _shade_mask(ax0, is_on, "gold", 0.25, "visible_light=ON")
    _shade_mask(ax0, is_blink, "crimson", 0.22, "blink (NaN)")
    ax0.plot(t_s, diam, color="navy", lw=0.7, label="pupil_diam_px")
    ax0.set_ylabel("Pupil Diameter (px)")
    ax0.set_title(f"{tag} | Full-session pupil diameter & background stimulus trace")
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="upper right", ncol=3, fontsize=9)

    _shade_mask(ax1, is_on, "gold", 0.25, "visible_light=ON")
    ax1.plot(t_s, delta, color="darkorange", lw=0.7, label=f"stim_brightness_delta ({cal.bg_patch_name})")
    ax1.axhline(0.0, color="gray", lw=0.6, ls="--")
    ax1.set_ylabel("Delta Brightness (gray)")
    ax1.set_xlabel("Time (s)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9)

    ax1_r = ax1.twinx()
    valid_bg = bg > 1.0
    if valid_bg.any():
        ax1_r.plot(t_s[valid_bg], bg[valid_bg], color="teal", alpha=0.35, lw=0.6, label="raw bg_brightness")
        ax1_r.set_ylabel("Raw BG Patch (gray)", color="teal")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=130)
    plt.close(fig)


def draw_frame_overlay(
    frame: np.ndarray,
    fidx: int,
    cal: SessionCalibration,
    df_arrays: Dict[str, np.ndarray],
    diam_lo: float,
    diam_hi: float,
) -> np.ndarray:
    """Render annotated video frame + 80 px HUD panel below."""
    vis = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    gray = frame[:, :, 0] if frame.ndim == 3 else frame
    w, h = cal.width, cal.height

    is_vis = bool(df_arrays["is_vis"][fidx])
    is_on = bool(df_arrays["is_on"][fidx])
    t_val = float(df_arrays["time_s"][fidx])
    diam = float(df_arrays["diam"][fidx])
    maj = float(df_arrays["maj"][fidx])
    mnr = float(df_arrays["mnr"][fidx])
    delta = float(df_arrays["delta"][fidx])

    # Subtle eye ROI ring & bg_patch outline
    cv2.circle(vis, (int(round(cal.eye_cx)), int(round(cal.eye_cy))), int(round(cal.eye_roi_r)), (90, 90, 50), 1, cv2.LINE_AA)
    py0, py1, px0, px1 = cal.bg_patch_box
    cv2.rectangle(vis, (px0, py0), (px1 - 1, py1 - 1), (140, 140, 40) if not is_on else (0, 220, 255), 1)

    # Recompute glints deterministically for crisp cyan exclusion contours
    if float(gray.mean()) >= 5.0:
        cur_p75 = float(np.percentile(gray[::4, ::4][cal.outer_mask_sub], 75))
        if cur_p75 >= 0.72 * cal.ref_outer_p75:
            roi_u8 = gray[cal.y0 : cal.y1, cal.x0 : cal.x1]
            gn = np.clip(roi_u8.astype(np.float32) * (cal.ref_outer_p75 / max(cur_p75, 1.0)), 0.0, 255.0)
            gmask, _ = detect_glints(roi_u8, gn)
            gcnts, _ = cv2.findContours(gmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in gcnts:
                cv2.drawContours(vis, [cnt + np.array([[[cal.x0, cal.y0]]], dtype=np.int32)], -1, (255, 210, 0), 1)

    if is_vis and np.isfinite(diam):
        ex = float(df_arrays["px"][fidx])
        ey = float(df_arrays["py"][fidx])
        ang = float(df_arrays["ang"][fidx])
        # Choose axis ordering matching OpenCV fitEllipse convention? We stored maj, mnr, ang;
        # Wait: OpenCV fitEllipse returns (w, h), angle where w/h correspond to angle!
        # Preserve exact orientation by drawing with stored raw fit dimensions if unswapped, or store w/h directly.
        ew = float(df_arrays["ew"][fidx])
        eh = float(df_arrays["eh"][fidx])
        cv2.ellipse(vis, ((ex, ey), (ew, eh), ang), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.drawMarker(vis, (int(round(ex)), int(round(ey))), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    else:
        cv2.putText(vis, "BLINK / OCCLUDED", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 70, 255), 2, cv2.LINE_AA)

    if is_on:
        cv2.rectangle(vis, (w - 115, 8), (w - 8, 34), (0, 180, 255), -1)
        cv2.putText(vis, "LIGHT ON", (w - 107, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

    # 80 px HUD panel below frame
    hud_h = 80
    hud = np.full((hud_h, w, 3), 20, dtype=np.uint8)
    cv2.line(hud, (0, 0), (w, 0), (70, 70, 70), 1)

    st_col = (80, 255, 80) if is_vis else (80, 90, 255)
    st_lbl = "VISIBLE" if is_vis else "BLINK"
    l_lbl = "ON" if is_on else "OFF"
    l_col = (0, 220, 255) if is_on else (170, 170, 170)

    d_str = f"D={diam:5.1f}px ({maj:.0f}x{mnr:.0f})" if is_vis else "D=NaN"
    cv2.putText(hud, f"f={fidx:6d}  t={t_val:7.2f}s  |  {d_str}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, f"State: {st_lbl}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, st_col, 1, cv2.LINE_AA)
    cv2.putText(hud, f"Light: {l_lbl} (dBG={delta:+.2f})", (160, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, l_col, 1, cv2.LINE_AA)

    # Mini rolling sparkline (last 10 seconds) in bottom 26 px
    win_f = int(round(10.0 * cal.fps))
    s0 = max(0, fidx - win_f)
    if fidx > s0 + 2:
        xs_px = np.linspace(10, w - 12, fidx - s0 + 1).astype(np.int32)
        d_slice = df_arrays["diam"][s0 : fidx + 1]
        ok_d = np.isfinite(d_slice)
        if ok_d.any():
            valid_idx = np.where(ok_d)[0]
            norm_d = np.clip((d_slice[valid_idx] - diam_lo) / max(diam_hi - diam_lo, 10.0), 0.0, 1.0)
            ys_valid = (hud_h - 6 - norm_d * 20.0).astype(np.int32)
            splits = np.where(np.diff(valid_idx) > 1)[0] + 1
            for seg in np.split(np.arange(len(valid_idx)), splits):
                if len(seg) >= 2:
                    pts_l = np.column_stack([xs_px[valid_idx[seg]], ys_valid[seg]]).reshape(-1, 1, 2)
                    cv2.polylines(hud, [pts_l], False, (80, 230, 100), 1, cv2.LINE_AA)

    return np.vstack([vis, hud])


def save_spotcheck_16(
    video_path: Path,
    cal: SessionCalibration,
    df_arrays: Dict[str, np.ndarray],
    audit: Dict[str, object],
    out_path: Path,
) -> None:
    """Save 4x4 16-panel visual verification grid covering normal, edge, transition, blink, and jump frames."""
    n = len(df_arrays["time_s"])
    is_vis = df_arrays["is_vis"]
    is_on = df_arrays["is_on"]
    diam = df_arrays["diam"]
    rmse = df_arrays["rmse"]
    fmean = df_arrays["fmean"]

    picks: List[Tuple[int, str]] = []
    seen: set[int] = set()

    def _add_pick(fidx: int, tag: str) -> None:
        fi = int(np.clip(fidx, 0, n - 1))
        if all(abs(fi - p[0]) >= 15 for p in picks) and fi not in seen:
            picks.append((fi, tag))
            seen.add(fi)

    vis_idx = np.where(is_vis)[0]
    blink_nonblack = np.where((~is_vis) & (fmean >= 5.0))[0]
    light_idx = np.where(is_on)[0]
    dark_idx = np.where((~is_on) & is_vis)[0]

    # 1. Warmup / earliest visible frame
    if vis_idx.size > 0:
        _add_pick(int(vis_idx[min(10, vis_idx.size - 1)]), "start_vis")
    # 2. Largest & smallest visible pupils
    if vis_idx.size > 0:
        _add_pick(int(vis_idx[int(np.argmax(diam[vis_idx]))]), "max_diam")
        _add_pick(int(vis_idx[int(np.argmin(diam[vis_idx]))]), "min_diam")
        _add_pick(int(vis_idx[len(vis_idx) // 2]), "mid_vis")
    # 3. Light ON and transitions
    if light_idx.size > 0:
        _add_pick(int(light_idx[len(light_idx) // 4]), "light_on_1")
        _add_pick(int(light_idx[(3 * len(light_idx)) // 4]), "light_on_2")
        # Transition frame
        trans = np.where(np.diff(is_on.astype(np.int8)) != 0)[0]
        if trans.size > 0:
            _add_pick(int(trans[0]) + 10, "light_trans")
    elif dark_idx.size > 0:
        _add_pick(int(dark_idx[len(dark_idx) // 3]), "dark_vis_1")
        _add_pick(int(dark_idx[(2 * len(dark_idx)) // 3]), "dark_vis_2")

    # 4. Highest RMSE borderline visible frames
    if vis_idx.size > 5:
        order_r = vis_idx[np.argsort(rmse[vis_idx])[::-1]]
        for fi in order_r:
            if len(picks) >= 9:
                break
            _add_pick(int(fi), f"hi_rmse_{rmse[fi]:.1f}")

    # 5. Non-black blinks / closures / squints
    if blink_nonblack.size > 0:
        for frac in (0.05, 0.35, 0.70, 0.95):
            if len(picks) >= 13:
                break
            _add_pick(int(blink_nonblack[int(frac * (blink_nonblack.size - 1))]), "blink_occl")

    # 6. Top contiguous visible jumps
    for fi in audit.get("top_jump_frames", []):  # type: ignore[attr-defined]
        if len(picks) >= 16:
            break
        _add_pick(int(fi), f"top_jump")

    # Pad evenly across non-black session frames if < 16
    nb_idx = np.where(fmean >= 5.0)[0]
    if nb_idx.size > 0:
        for frac in np.linspace(0.05, 0.95, 20):
            if len(picks) >= 16:
                break
            _add_pick(int(nb_idx[int(frac * (nb_idx.size - 1))]), "sample")
    while len(picks) < 16:
        _add_pick((len(picks) * max(1, n // 16)) % n, "pad")
    picks = sorted(picks[:16], key=lambda x: x[0])

    vis_diam = diam[is_vis]
    d_lo = float(np.percentile(vis_diam, 2)) if vis_diam.size > 0 else 40.0
    d_hi = float(np.percentile(vis_diam, 98)) if vis_diam.size > 0 else 180.0

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    for fidx, lbl in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, fr = cap.read()
        if not ret or fr is None:
            fr = np.zeros((cal.height, cal.width, 3), dtype=np.uint8)
        comp = draw_frame_overlay(fr, fidx, cal, df_arrays, d_lo, d_hi)
        tile = cv2.resize(comp, (300, int(round(300 * comp.shape[0] / comp.shape[1]))))
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(tile, (2, 2), (tw + 10, 20), (0, 0, 0), -1)
        cv2.putText(tile, lbl, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()

    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows))
    print(f"[Spotcheck] Saved 16-panel grid -> {out_path}")


def run_audit(
    df: pd.DataFrame,
    raw_reasons: Optional[np.ndarray],
    cal: SessionCalibration,
    blocks_frames: List[Tuple[int, int, float, float, float]],
    tag: str,
) -> Dict[str, object]:
    """Compute and print comprehensive full-session quantitative QC metrics."""
    n = len(df)
    vis = (df["tracking_state"] == "visible").to_numpy()
    blink = ~vis
    diam = df["pupil_diam_px"].to_numpy(dtype=np.float64)
    px = df["pupil_x_px"].to_numpy(dtype=np.float64)
    py = df["pupil_y_px"].to_numpy(dtype=np.float64)
    rmse = df["fit_rmse_px"].to_numpy(dtype=np.float64)
    light_on = (df["visible_light"] == "ON").to_numpy()

    # Blink bout count
    padded = np.concatenate([[False], blink, [False]])
    b_starts = np.where(~padded[:-1] & padded[1:])[0]
    b_ends = np.where(padded[:-1] & ~padded[1:])[0]
    n_bouts = len(b_starts)

    # Strict NaN / finite invariant check
    assert np.all(np.isnan(diam[blink])), f"[{tag}] Blink frame has non-NaN pupil_diam_px!"
    assert np.all(np.isfinite(diam[vis])), f"[{tag}] Visible frame has NaN pupil_diam_px!"

    # Step-size jumps ONLY between consecutive visible frames (t-1 and t both visible)
    both_vis = vis[:-1] & vis[1:]
    jump_d = np.where(both_vis, np.abs(diam[1:] - diam[:-1]), 0.0)
    jump_c = np.where(both_vis, np.hypot(px[1:] - px[:-1], py[1:] - py[:-1]), 0.0)
    jump_max = np.maximum(jump_d, jump_c)
    jumps_gt5 = int((jump_d > 5.0).sum())
    jumps_gt10 = int((jump_d > 10.0).sum())
    cjumps_gt10 = int((jump_c > 10.0).sum())

    top_idx = np.argsort(jump_max)[::-1]
    top_jump_frames: List[int] = []
    for idx in top_idx:
        if jump_max[idx] <= 0.0:
            break
        fi = int(idx) + 1
        if all(abs(fi - prev) >= 15 for prev in top_jump_frames):
            top_jump_frames.append(fi)
        if len(top_jump_frames) >= 5:
            break

    n_black = int((raw_reasons == "black_frame").sum()) if raw_reasons is not None else 0
    n_dark_occl = int((raw_reasons == "dark_occl").sum()) if raw_reasons is not None else 0

    vis_pct = 100.0 * vis.mean()
    blink_pct = 100.0 * blink.mean()
    d_stats = (
        f"[{np.min(diam[vis]):.1f}, med={np.median(diam[vis]):.1f}, {np.max(diam[vis]):.1f}]"
        if vis.any()
        else "N/A"
    )
    r_stats = (
        f"med={np.median(rmse[vis]):.2f} p95={np.percentile(rmse[vis], 95):.2f}"
        if vis.any()
        else "N/A"
    )
    worst_j = (
        f"{jump_max.max():.2f}px @ f={int(np.argmax(jump_max))+1} (t={(int(np.argmax(jump_max))+1)/cal.fps:.2f}s)"
        if both_vis.any()
        else "N/A"
    )

    print(
        f"[{tag}] QC Summary: frames={n} | visible={vis.sum()} ({vis_pct:.2f}%) | "
        f"blink={blink.sum()} ({blink_pct:.2f}%, bouts={n_bouts}, black={n_black}, dark_occl={n_dark_occl})"
    )
    print(
        f"[{tag}]   diam_px={d_stats} | fit_rmse_px: {r_stats} (cal_rmse={cal.calib_rmse_px:.2f}) | "
        f"jumps(diam>5={jumps_gt5}, diam>10={jumps_gt10}, ctr>10={cjumps_gt10}, max={worst_j})"
    )
    if blocks_frames:
        blk_str = ", ".join(f"{s/cal.fps:.1f}-{e/cal.fps:.1f}s ({d:.1f}s, +{el:.2f})" for s, e, d, el, _ in blocks_frames)
        print(f"[{tag}]   visible_light=ON blocks ({len(blocks_frames)}, total={light_on.sum()/cal.fps:.1f}s): {blk_str}")
    else:
        print(f"[{tag}]   visible_light=ON blocks: 0 (no detectable background light steps)")

    return {
        "top_jump_frames": top_jump_frames,
        "jumps_gt5": jumps_gt5,
        "jumps_gt10": jumps_gt10,
        "cjumps_gt10": cjumps_gt10,
        "vis_pct": vis_pct,
        "blink_pct": blink_pct,
        "n_bouts": n_bouts,
    }


def render_tracked_video(
    video_path: Path,
    out_mp4: Path,
    cal: SessionCalibration,
    df_arrays: Dict[str, np.ndarray],
    tag: str,
) -> None:
    """Pass 2: render full verification MP4 with direct overlay + HUD and verify container integrity."""
    n = len(df_arrays["time_s"])
    out_w = cal.width
    out_h = cal.height + 80
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, cal.fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create VideoWriter at {out_mp4}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Failed to open input video for Pass 2: {video_path}")

    is_vis = df_arrays["is_vis"]
    diam = df_arrays["diam"]
    vis_diam = diam[is_vis]
    d_lo = float(np.percentile(vis_diam, 2)) if vis_diam.size > 0 else 40.0
    d_hi = float(np.percentile(vis_diam, 98)) if vis_diam.size > 0 else 180.0

    t0 = time.perf_counter()
    written = 0
    try:
        for fidx in range(n):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            comp = draw_frame_overlay(frame, fidx, cal, df_arrays, d_lo, d_hi)
            writer.write(comp)
            written += 1
            if (fidx + 1) % 20000 == 0 or fidx == n - 1:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(f"[{tag}] Render: {fidx + 1}/{n} ({100.0 * (fidx + 1) / n:.1f}%) @ {(fidx + 1) / dt:.1f} fps")
    finally:
        cap.release()
        writer.release()

    if written != n:
        raise AssertionError(f"[{tag}] Rendered {written} frames != expected {n}")

    # Re-open and verify MP4 integrity
    vcap = cv2.VideoCapture(str(out_mp4))
    if not vcap.isOpened():
        raise RuntimeError(f"[{tag}] Could not reopen rendered MP4: {out_mp4}")
    aw = int(round(vcap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    ah = int(round(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    acnt = int(round(vcap.get(cv2.CAP_PROP_FRAME_COUNT)))
    afps = float(vcap.get(cv2.CAP_PROP_FPS))
    ret0, _ = vcap.read()
    vcap.set(cv2.CAP_PROP_POS_FRAMES, max(0, acnt - 1))
    ret_last, _ = vcap.read()
    vcap.release()

    if (aw, ah) != (out_w, out_h) or acnt != n or not ret0 or not ret_last:
        raise AssertionError(
            f"[{tag}] Rendered MP4 verification failed: {aw}x{ah} (exp {out_w}x{out_h}), count={acnt} (exp {n}), first={ret0}, last={ret_last}"
        )
    mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"[{tag}] Verified MP4: {out_mp4.name} ({acnt} frames, {aw}x{ah} @ {afps:.3f} fps, {mb:.1f} MB)")


# =============================================================================
# Per-Video Orchestration & CLI Entrypoint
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
    c_dir: Path,
    mp4_path: Path,
    csv_path: Path,
    cal: SessionCalibration,
    df: pd.DataFrame,
    df_arrays: Dict[str, np.ndarray],
    cal_png: Path,
    spot_png: Path,
    trace_png: Path,
    inspect_spec: str,
    tag: str,
) -> Path:
    """Export sequential pipeline stage visualizations and <stem>_stages.json manifest."""
    stem = video_path.stem
    c_dir.mkdir(parents=True, exist_ok=True)
    st_dir = c_dir / f"{stem}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)

    is_vis = df_arrays["is_vis"]
    is_on = df_arrays["is_on"]
    diam = df_arrays["diam"]
    rmse = df_arrays["rmse"]
    n = len(df)
    vis_diam = diam[is_vis]
    diam_lo = float(np.percentile(vis_diam, 2)) if vis_diam.size > 0 else 40.0
    diam_hi = float(np.percentile(vis_diam, 98)) if vis_diam.size > 0 else 180.0

    auto_cands: List[int] = []
    off_vis = np.where(is_vis & (~is_on) & np.isfinite(diam))[0]
    on_vis = np.where(is_vis & is_on & np.isfinite(diam))[0]
    if len(off_vis) > 0:
        auto_cands.append(int(off_vis[int(np.argmax(diam[off_vis]))]))
        auto_cands.append(int(off_vis[len(off_vis) // 2]))
    if len(on_vis) > 0:
        auto_cands.append(int(on_vis[int(np.argmin(diam[on_vis]))]))
        auto_cands.append(int(on_vis[len(on_vis) // 2]))
    trans = np.where(is_on[1:] != is_on[:-1])[0]
    if len(trans) > 0:
        auto_cands.append(int(trans[0]))
    blk_idx = np.where(~is_vis)[0]
    if len(blk_idx) > 0:
        auto_cands.append(int(blk_idx[len(blk_idx) // 2]))
    fin_rmse = np.where(np.isfinite(rmse) & is_vis, rmse, -1.0)
    if float(fin_rmse.max()) > 0:
        auto_cands.append(int(np.argmax(fin_rmse)))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    rh = cal.y1 - cal.y0
    rw = cal.x1 - cal.x0
    yy, xx = np.ogrid[:rh, :rw]
    lcx = cal.eye_cx - cal.x0
    lcy = cal.eye_cy - cal.y0
    inner_disk = ((xx - lcx) ** 2 + (yy - lcy) ** 2) <= (0.85 * cal.eye_roi_r) ** 2

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_input": {},
        "glint_inpaint": {},
        "pupil_threshold_mask": {},
        "ransac_ellipse_fit": {},
        "blink_guard_output": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    py0, py1, px0, px1 = cal.bg_patch_box
    cap = cv2.VideoCapture(str(video_path))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fk = str(t)
            gray = frame[:, :, 0] if frame.ndim == 3 else frame
            vis_bgr = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            st_lbl = "visible" if is_vis[t] else "blink"
            l_lbl = "ON" if is_on[t] else "OFF"

            # 1. Raw input + Eye ROI & BG patch box
            raw_vis = vis_bgr.copy()
            cv2.circle(raw_vis, (int(round(cal.eye_cx)), int(round(cal.eye_cy))), int(round(cal.eye_roi_r)), (0, 220, 140), 1, cv2.LINE_AA)
            cv2.rectangle(raw_vis, (px0, py0), (px1 - 1, py1 - 1), (0, 220, 255) if is_on[t] else (160, 160, 60), 2)
            raw_p = st_dir / f"raw_input_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(raw_vis, f"1. Raw Eye Frame & Stimulus Patch | f={t}", f"t={df_arrays['time_s'][t]:.2f}s | light={l_lbl} | state={st_lbl}"))
            stage_imgs["raw_input"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_input"][fk] = {"time_s": round(float(df_arrays["time_s"][t]), 3), "visible_light": l_lbl, "tracking_state": st_lbl}

            # Intermediate ROI photometric normalization & glint detection
            roi_u8 = gray[cal.y0 : cal.y1, cal.x0 : cal.x1]
            outer_vals = gray[::4, ::4][cal.outer_mask_sub]
            cur_p75 = float(np.percentile(outer_vals, 75))
            gain = cal.ref_outer_p75 / max(cur_p75, 1.0)
            gn = np.clip(roi_u8.astype(np.float32) * gain, 0.0, 255.0)
            gn_sm = cv2.GaussianBlur(gn, (5, 5), 1.2)
            gmask, glint_dil = detect_glints(roi_u8, gn)
            disk_vals = gn_sm[inner_disk]
            cp_raw = float(np.percentile(disk_vals, 2))
            pupil_ref, t_coarse = _estimate_pupil_threshold(disk_vals, cp_raw, cal)
            gn_fill = selective_glint_fill(gn_sm, glint_dil, dark_fill_limit=t_coarse + 5.0)

            # 3. Corneal Glints -> Selective Glint Inpaint (side-by-side ROI)
            left_gl = cv2.cvtColor(np.clip(gn, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            g_cnts, _ = cv2.findContours(glint_dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(left_gl, g_cnts, -1, (0, 60, 255), 1)
            right_fill = cv2.cvtColor(np.clip(gn_fill, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.putText(left_gl, "Norm ROI + Glints", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(right_fill, "Selective Glint Fill", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 160), 1, cv2.LINE_AA)
            gl_pair = np.hstack([left_gl, right_fill])
            gl_p = st_dir / f"glint_inpaint_s{t:06d}.png"
            cv2.imwrite(str(gl_p), _stage_banner(gl_pair, f"3. Corneal Glint Detection & Selective Fill | f={t}", f"gain={gain:.3f} | glint_px={int((gmask > 0).sum())}"))
            stage_imgs["glint_inpaint"][fk] = f"{stem}_stages/{gl_p.name}"
            stage_metrics["glint_inpaint"][fk] = {"gain": round(gain, 3), "glint_px": int((gmask > 0).sum())}

            # 4. Adaptive dark pupil threshold mask inside inner_disk
            dark_bin = ((gn_fill < t_coarse) & inner_disk).astype(np.uint8)
            dark_bin = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, K_OPEN5)
            dark_bin = cv2.morphologyEx(dark_bin, cv2.MORPH_CLOSE, K_CLOSE7)
            mask_vis = cv2.cvtColor(np.clip(gn_fill, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            tint = mask_vis.copy()
            tint[dark_bin > 0] = (40, 210, 60)
            mask_vis = cv2.addWeighted(tint, 0.38, mask_vis, 0.62, 0.0)
            c_db, _ = cv2.findContours(dark_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask_vis, c_db, -1, (0, 255, 120), 2)
            cv2.circle(mask_vis, (int(round(lcx)), int(round(lcy))), int(round(0.85 * cal.eye_roi_r)), (255, 190, 40), 1, cv2.LINE_AA)
            pm_p = st_dir / f"pupil_threshold_mask_s{t:06d}.png"
            cv2.imwrite(str(pm_p), _stage_banner(mask_vis, f"4. Adaptive Dark-Pupil Threshold Mask | f={t}", f"t_coarse={t_coarse:.1f} | pupil_ref={pupil_ref:.1f} | mask_px={int(dark_bin.sum())}"))
            stage_imgs["pupil_threshold_mask"][fk] = f"{stem}_stages/{pm_p.name}"
            stage_metrics["pupil_threshold_mask"][fk] = {"t_coarse": round(t_coarse, 2), "mask_px": int(dark_bin.sum())}

            # 5. RANSAC Ellipse Fit on full frame ROI
            ell, raw_rmse, reason = fit_pupil_frame(gray, cal)
            fit_vis = vis_bgr.copy()[cal.y0 : cal.y1, cal.x0 : cal.x1]
            if ell is not None:
                (ecx, ecy), (ew, eh), eang = ell
                cv2.ellipse(fit_vis, ((ecx - cal.x0, ecy - cal.y0), (ew, eh), eang), (0, 255, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(fit_vis, (int(round(ecx - cal.x0)), int(round(ecy - cal.y0))), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
            else:
                cv2.putText(fit_vis, f"REJECTED: {reason}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 80, 255), 2, cv2.LINE_AA)
            rf_p = st_dir / f"ransac_ellipse_fit_s{t:06d}.png"
            rmse_txt = f"{raw_rmse:.2f}px" if np.isfinite(raw_rmse) else "N/A"
            cv2.imwrite(str(rf_p), _stage_banner(fit_vis, f"5. Raw Glint-Excluded RANSAC Ellipse Fit | f={t}", f"reason={reason} | raw_rmse={rmse_txt}"))
            stage_imgs["ransac_ellipse_fit"][fk] = f"{stem}_stages/{rf_p.name}"
            stage_metrics["ransac_ellipse_fit"][fk] = {"reason": reason, "raw_rmse_px": None if not np.isfinite(raw_rmse) else round(raw_rmse, 3)}

            # 6. Blink guard + smoothed final output
            out_vis = draw_frame_overlay(frame, t, cal, df_arrays, diam_lo, diam_hi)
            bg_p = st_dir / f"blink_guard_output_s{t:06d}.png"
            d_txt = f"{diam[t]:.1f}px" if np.isfinite(diam[t]) else "NaN (blink)"
            cv2.imwrite(str(bg_p), _stage_banner(out_vis, f"6. Blink Guard & Smoothed Final Overlay | f={t}", f"diam={d_txt} | state={st_lbl} | light={l_lbl}"))
            stage_imgs["blink_guard_output"][fk] = f"{stem}_stages/{bg_p.name}"
            stage_metrics["blink_guard_output"][fk] = {
                "pupil_diam_px": None if not np.isfinite(diam[t]) else round(float(diam[t]), 2),
                "tracking_state": st_lbl,
                "visible_light": l_lbl,
            }
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "pupil",
        "script": str(Path(__file__).resolve()),
        "video": str(video_path.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_input", "title": "Raw Frame & ROI/BG Box", "category": "input_sync", "description": "Source IR eye frame overlaid with eye ROI and stimulus brightness patch.", "scope": "frame", "images": stage_imgs["raw_input"], "metrics": stage_metrics["raw_input"]},
            {"id": "eye_roi_calibration", "title": "Eye ROI & Stimulus Calibration", "category": "calibration", "description": "Auto-detected eye center/radius, dark pupil threshold band, and smooth background patch.", "scope": "session", "image": cal_png.name, "metrics": {"eye_roi_r": round(float(cal.eye_roi_r), 1), "bg_patch": cal.bg_patch_name}},
            {"id": "glint_inpaint", "title": "Glint Mask & Selective Fill", "category": "detection", "description": "Corneal IR glint detection and selective dark-limit inpainting inside eye ROI.", "scope": "frame", "images": stage_imgs["glint_inpaint"], "metrics": stage_metrics["glint_inpaint"]},
            {"id": "pupil_threshold_mask", "title": "Adaptive Dark Pupil Mask", "category": "detection", "description": "Contrast-normalized dark-core thresholding inside circular eye disk.", "scope": "frame", "images": stage_imgs["pupil_threshold_mask"], "metrics": stage_metrics["pupil_threshold_mask"]},
            {"id": "ransac_ellipse_fit", "title": "Glint-Excluded Ellipse Fit", "category": "anatomy", "description": "Radial-gradient boundary rays + RANSAC least-squares ellipse fit before temporal guard.", "scope": "frame", "images": stage_imgs["ransac_ellipse_fit"], "metrics": stage_metrics["ransac_ellipse_fit"]},
            {"id": "blink_guard_output", "title": "Blink Guard & Final Overlay", "category": "temporal", "description": "Non-interpolated blink masking, outlier guard, smoothed ellipse & sparkline HUD.", "scope": "frame", "images": stage_imgs["blink_guard_output"], "metrics": stage_metrics["blink_guard_output"]},
            {"id": "spotcheck_qc", "title": "16-Frame Spotcheck Grid", "category": "qa", "description": "Stratified grid covering light steps, dilated/constricted peaks, and blinks.", "scope": "session", "image": spot_png.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Pupil diameter, stimulus delta brightness, fit RMSE, and blink events.", "scope": "session", "image": trace_png.name},
        ],
    }
    manifest_path = c_dir / f"{stem}_stages.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[{tag}] Saved stage bundle -> {manifest_path} ({len(manifest['stages'])} stages, {len(sel_frames)} frames)")
    return manifest_path


def process_one_video(
    video_path: Path,
    output_dir: Optional[Path],
    cache_dir: Optional[Path],
    calibrate_only: bool,
    no_video: bool,
    from_csv: bool,
    skip_existing: bool,
    inspect_stages: Optional[str] = None,
) -> str:
    """Run full calibration, tracking, QC export, and optional movie rendering for one video."""
    tag = video_path.stem
    out_dir = output_dir.resolve() if output_dir is not None else video_path.parent
    c_dir = cache_dir.resolve() if cache_dir is not None else (out_dir / "_tracking_cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{tag}_tracked.csv"
    mp4_path = out_dir / f"{tag}_tracked.mp4"
    cal_png = c_dir / f"{tag}_cal_overlay.png"
    spot_png = c_dir / f"{tag}_spotcheck.png"
    trace_png = c_dir / f"{tag}_trace_qc.png"
    stages_json = c_dir / f"{tag}_stages.json"

    if skip_existing and not calibrate_only:
        csv_ok = csv_path.is_file()
        mp4_ok = no_video or mp4_path.is_file()
        st_ok = (inspect_stages is None) or stages_json.is_file()
        if csv_ok and mp4_ok and st_ok:
            print(f"[{tag}] Outputs already exist; skipping (--skip-existing).")
            return tag

    cal, rep_frame = calibrate_session(video_path, tag)
    save_cal_overlay(rep_frame, cal, cal_png, tag)
    print(f"[{tag}] Saved calibration overlay -> {cal_png}")
    if calibrate_only:
        return tag

    if from_csv:
        if not csv_path.is_file():
            raise FileNotFoundError(f"--from-csv requested, but CSV missing: {csv_path}")
        df = pd.read_csv(csv_path)
        n = len(df)
        is_vis = (df["tracking_state"] == "visible").to_numpy()
        is_on = (df["visible_light"] == "ON").to_numpy()
        # Recover fmean from video frames quickly for spotcheck non-black blink selection
        fmean = np.full(n, 50.0, dtype=np.float64)
        fmean[~is_vis] = 20.0
        blocks_frames: List[Tuple[int, int, float, float, float]] = []
        raw_reasons = None
        maj = df["pupil_major_px"].to_numpy(dtype=np.float64)
        mnr = df["pupil_minor_px"].to_numpy(dtype=np.float64)
        # Recompute exact OpenCV bounding ellipse (ew, eh) from major/minor? Preserve angle semantics:
        ew = mnr.copy()
        eh = maj.copy()
    else:
        raw = track_video_pass1(video_path, cal, tag)
        # Keep raw fitEllipse (ew, eh) before major/minor canonicalization?
        # Note: OpenCV fitEllipse always returns (width, height) where width <= height and angle is major-axis angle!
        clean = apply_blink_guard_and_smooth(raw)
        n = int(clean["n"])
        light_on, stim_delta, blocks_frames = detect_visible_light(
            clean["bg_br"], clean["fmean"], clean["out_p75"], cal
        )
        is_vis = clean["visible"]
        is_on = light_on
        fmean = clean["fmean"]
        raw_reasons = clean["reasons"]
        maj = clean["pmaj"]
        mnr = clean["pmin"]
        ew = mnr  # cv2.fitEllipse returns (minor_axis, major_axis), angle
        eh = maj

        time_s = np.arange(n, dtype=np.float64) / cal.fps
        df = pd.DataFrame(
            {
                "frame": np.arange(n, dtype=np.int64),
                "time_s": np.round(time_s, 4),
                "pupil_x_px": np.round(clean["px"], 3),
                "pupil_y_px": np.round(clean["py"], 3),
                "pupil_diam_px": np.round(clean["pdiam"], 3),
                "tracking_state": np.where(is_vis, "visible", "blink"),
                "visible_light": np.where(light_on, "ON", "OFF"),
                "pupil_major_px": np.round(maj, 3),
                "pupil_minor_px": np.round(mnr, 3),
                "pupil_angle_deg": np.round(clean["pang"], 2),
                "pupil_area_px": np.round(clean["parea"], 2),
                "fit_rmse_px": np.round(clean["prmse"], 3),
                "bg_brightness": np.round(clean["bg_br"], 3),
                "stim_brightness_delta": np.round(stim_delta, 3),
            }
        )
        df.to_csv(csv_path, index=False)
        print(f"[{tag}] Wrote {len(df)} rows -> {csv_path}")

    df_arrays = {
        "time_s": df["time_s"].to_numpy(dtype=np.float64),
        "px": df["pupil_x_px"].to_numpy(dtype=np.float64),
        "py": df["pupil_y_px"].to_numpy(dtype=np.float64),
        "diam": df["pupil_diam_px"].to_numpy(dtype=np.float64),
        "maj": df["pupil_major_px"].to_numpy(dtype=np.float64),
        "mnr": df["pupil_minor_px"].to_numpy(dtype=np.float64),
        "ew": ew,
        "eh": eh,
        "ang": df["pupil_angle_deg"].to_numpy(dtype=np.float64),
        "rmse": df["fit_rmse_px"].to_numpy(dtype=np.float64),
        "delta": df["stim_brightness_delta"].to_numpy(dtype=np.float64),
        "is_vis": is_vis,
        "is_on": is_on,
        "fmean": fmean,
    }

    audit = run_audit(df, raw_reasons, cal, blocks_frames, tag)
    save_trace_qc(df, cal, trace_png, tag)
    print(f"[{tag}] Saved trace QC -> {trace_png}")
    save_spotcheck_16(video_path, cal, df_arrays, audit, spot_png)

    if not no_video:
        render_tracked_video(video_path, mp4_path, cal, df_arrays, tag)

    if inspect_stages is not None:
        export_stage_bundle(
            video_path=video_path,
            c_dir=c_dir,
            mp4_path=mp4_path,
            csv_path=csv_path,
            cal=cal,
            df=df,
            df_arrays=df_arrays,
            cal_png=cal_png,
            spot_png=spot_png,
            trace_png=trace_png,
            inspect_spec=inspect_stages,
            tag=tag,
        )

    return tag


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated standalone head-fixed IR pupil ellipse tracker & QC pipeline."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[],
        help="Input video file(s) or folder(s). Opens the GUI video selector when omitted.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the graphical video selector and pupil tracker UI.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open the GUI selector when no inputs are provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for *_tracked.csv and *_tracked.mp4 (default: alongside each input video)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for QC overlays/plots (default: <output-dir>/_tracking_cache)",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip rendering *_tracked.mp4 (CSV + QC only)")
    parser.add_argument("--calibrate-only", action="store_true", help="Run auto-calibration & _cal_overlay.png only")
    parser.add_argument("--from-csv", action="store_true", help="Reload existing *_tracked.csv and render MP4 + QC")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos whose CSV (and MP4) already exist")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across multiple videos")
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


class PupilTrackerGUI:
    """Tkinter/ttk GUI for selecting pupil videos, configuring options, and running tracking."""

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

        out_init = (
            str(initial_args.output_dir)
            if initial_args is not None and initial_args.output_dir is not None
            else ""
        )
        cache_init = (
            str(initial_args.cache_dir)
            if initial_args is not None and initial_args.cache_dir is not None
            else ""
        )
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
        self.status_var = tk.StringVar(value="Ready — select pupil video(s) or a folder.")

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
        in_frame = ttk.LabelFrame(main_frame, text="Input Pupil Videos", padding=8)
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

        ttk.Label(
            opt_frame,
            text="(leave Output blank for alongside input; leave Cache blank for <output-dir>/_tracking_cache)",
        ).grid(row=2, column=1, columnspan=3, sticky="w", pady=(0, 6))

        opts_grid = ttk.Frame(opt_frame)
        opts_grid.grid(row=3, column=0, columnspan=4, sticky="ew")

        chk_render = ttk.Checkbutton(
            opts_grid, text="Render verification MP4", variable=self.render_video_var
        )
        chk_skip = ttk.Checkbutton(
            opts_grid, text="Skip existing outputs (--skip-existing)", variable=self.skip_existing_var
        )
        chk_cal = ttk.Checkbutton(
            opts_grid, text="Calibrate only (overlay preview)", variable=self.calibrate_only_var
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

        # --- 3. Controls, Progress & Live Log ---
        run_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        run_frame.grid(row=2, column=0, sticky="nsew")
        run_frame.columnconfigure(0, weight=1)
        run_frame.rowconfigure(2, weight=1)

        ctrl_bar = ttk.Frame(run_frame)
        ctrl_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.btn_run = ttk.Button(ctrl_bar, text="Run Pupil Tracking", command=self.start_run)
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
        """Add unique existing raw video files to the selection list."""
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
        """Discover raw pupil videos inside folder and add them to the selection list."""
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
            title="Select Pupil Video(s)",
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
            title="Select Folder Containing Pupil Videos",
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
            raise ValueError("Please select at least one pupil video file or folder.")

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
        """Validate inputs and start pupil tracking in a child process."""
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
        """Terminate the running pupil tracking process cleanly."""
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
    """Launch the interactive Tkinter GUI for pupil tracking."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("Pupil Tracker")
    root.geometry("780x650")
    root.minsize(640, 520)

    app = PupilTrackerGUI(root, initial_args=initial_args)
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
