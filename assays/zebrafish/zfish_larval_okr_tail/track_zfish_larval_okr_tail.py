#!/usr/bin/env python3
"""Automated larval zebrafish eye-rotation and tail-motion tracker.

Designed for overhead brightfield/transilluminated recordings of agarose-embedded
larval zebrafish (body restrained, head/eyes free) across varying magnifications,
camera positions, focus levels, ambient brightness steps, and stage drift.

Key features:
  - Automatic raw input discovery (prefers .avi when companion .mp4/DLC files exist).
  - Automatic white sync-flash detection (flagged as 'flash' with NaN, never interpolated).
  - High-pass rigid frame stabilization compensating transient stage/holder drift.
  - Anatomical head & eye calibration in a canonical forward-facing frame using snout
    contour + neck-notch detection and limbus-refined dark eyecup ellipse fitting.
  - Zero-shrinkage sub-degree bilateral eye rotation tracking via two-stage sharp
    template synthesis and rotated eye-only hybrid intensity+gradient ZNCC.
  - Scale-invariant (IOD-normalized) 9-point equal-arclength tail midline tracking
    with illumination-matched p92 background subtraction + transverse dark-ridge cues.
  - Outputs full CSV kinematics, dual-panel verification MP4, QC images in
    _tracking_cache/, CLI flags, and a lazy-imported Tkinter/ttk GUI.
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
# Constants & Input Discovery
# ---------------------------------------------------------------------------
N_TAIL_PTS = 9
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")
EXT_PRIORITY = {".avi": 0, ".mov": 1, ".mkv": 2, ".m4v": 3, ".mp4": 4}

FLASH_MEAN_ABS_THR = 235.0
FLASH_SAT_FRAC_THR = 0.70

EYE_OCCLUDED_CORR_THR = 0.55
EYE_LOW_CONF_CORR_THR = 0.78
TAIL_FULL_IOD_THR = 5.8
TAIL_PARTIAL_IOD_THR = 2.0


def wrap_deg_pm180(deg: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def wrap_rad_pm_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _is_ignored_video_path(p: Path) -> bool:
    stem = p.stem
    if stem.endswith("_tracked") or stem.endswith("_labeled"):
        return True
    if "DLC_" in stem or "DLC" in p.name:
        return True
    if "_tracking_cache" in p.parts:
        return True
    return False


def discover_videos(inputs: Sequence[str | Path]) -> List[Path]:
    """Discover raw input videos, skipping *_tracked.*, *DLC*, *_labeled.*, and _tracking_cache/.

    When scanning a folder that contains both a raw .avi and a converted .mp4 with the
    same stem, strictly prefer the .avi file.
    """
    explicit_files: List[Path] = []
    folder_candidates: List[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            if p.suffix.lower() in VIDEO_EXTS and not _is_ignored_video_path(p):
                explicit_files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in VIDEO_EXTS and not _is_ignored_video_path(child):
                    folder_candidates.append(child.resolve())
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")

    # Deduplicate folder scans by (parent, stem), keeping highest-priority extension (.avi first)
    by_stem: Dict[Tuple[Path, str], Path] = {}
    for c in folder_candidates:
        key = (c.parent, c.stem)
        if key not in by_stem:
            by_stem[key] = c
        else:
            cur_pri = EXT_PRIORITY.get(by_stem[key].suffix.lower(), 99)
            new_pri = EXT_PRIORITY.get(c.suffix.lower(), 99)
            if new_pri < cur_pri:
                by_stem[key] = c

    found: List[Path] = []
    seen: set[Path] = set()
    for p in explicit_files + sorted(by_stem.values()):
        if p not in seen:
            seen.add(p)
            found.append(p)
    return found


def frame_to_gray(frame: np.ndarray, is_mono: bool) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if is_mono:
        return frame[:, :, 1]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def rotate_image_cardinal(img: np.ndarray, k_rot90_ccw: int) -> np.ndarray:
    """Rotate image by k * 90 deg CCW (k in {0,1,2,3}) so head faces +X right."""
    k = k_rot90_ccw % 4
    if k == 0:
        return img
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def canon_to_img_xy(u: np.ndarray | float, v: np.ndarray | float, orig_w: int, orig_h: int, k_rot90_ccw: int) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Map canonical (+X right-facing) coordinates (u, v) back to raw image (x, y)."""
    k = k_rot90_ccw % 4
    if k == 0:
        return u, v
    if k == 1:
        # rot90_ccw: new(u, v) -> u = orig_h - 1 - y? Wait:
        # cv2.ROTATE_90_COUNTERCLOCKWISE: dst(row, col) = src(col, orig_w - 1 - row)
        # i.e. v = orig_w - 1 - x => x = orig_w - 1 - v; u = y => y = u
        return (orig_w - 1.0) - v, u
    if k == 2:
        return (orig_w - 1.0) - u, (orig_h - 1.0) - v
    # k == 3 (90 deg CW): dst(row, col) = src(orig_h - 1 - col, row) -> x = v, y = orig_h - 1 - u
    return v, (orig_h - 1.0) - u


def img_to_canon_xy(x: np.ndarray | float, y: np.ndarray | float, orig_w: int, orig_h: int, k_rot90_ccw: int) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Map raw image (x, y) to canonical (+X right-facing) coordinates (u, v)."""
    k = k_rot90_ccw % 4
    if k == 0:
        return x, y
    if k == 1:
        return y, (orig_w - 1.0) - x
    if k == 2:
        return (orig_w - 1.0) - x, (orig_h - 1.0) - y
    return (orig_h - 1.0) - y, x


# ---------------------------------------------------------------------------
# Session Calibration Data Container
# ---------------------------------------------------------------------------
class EyeModel:
    """Calibrated anatomical eye geometry in canonical stabilized coordinates."""

    def __init__(
        self,
        name: str,
        cx: float,
        cy: float,
        semi_major: float,
        semi_minor: float,
        theta0_img_rad: float,
        sign_lat: float,
    ) -> None:
        self.name = name
        self.cx = cx
        self.cy = cy
        self.semi_major = semi_major
        self.semi_minor = semi_minor
        self.theta0_img_rad = theta0_img_rad
        self.sign_lat = sign_lat  # -1 for upper/left eye, +1 for lower/right eye in canonical +X frame


class SessionCalibration:
    """Per-video stabilization, flash epochs, canonical orientation, eye geometry & tail stats."""

    def __init__(
        self,
        video_path: Path,
        width: int,
        height: int,
        fps: float,
        n_frames: int,
        is_mono: bool,
        k_rot: int,
        canon_w: int,
        canon_h: int,
        is_flash: np.ndarray,
        stim_epoch: List[str],
        stage_dx_canon: np.ndarray,
        stage_dy_canon: np.ndarray,
        med_stab: np.ndarray,
        bg_p92: np.ndarray,
        head_x_c: float,
        head_y_c: float,
        head_angle_canon_rad: float,
        iod_px: float,
        left_eye: EyeModel,
        right_eye: EyeModel,
        session_tail_motion: float,
    ) -> None:
        self.video_path = video_path
        self.width = width
        self.height = height
        self.fps = fps
        self.n_frames = n_frames
        self.is_mono = is_mono
        self.k_rot = k_rot
        self.canon_w = canon_w
        self.canon_h = canon_h
        self.is_flash = is_flash
        self.stim_epoch = stim_epoch
        self.stage_dx_canon = stage_dx_canon
        self.stage_dy_canon = stage_dy_canon
        self.med_stab = med_stab
        self.bg_p92 = bg_p92
        self.head_x_c = head_x_c
        self.head_y_c = head_y_c
        self.head_angle_canon_rad = head_angle_canon_rad
        self.iod_px = iod_px
        self.left_eye = left_eye
        self.right_eye = right_eye
        self.session_tail_motion = session_tail_motion


# ---------------------------------------------------------------------------
# Flash Detection, Rigid Stabilization & Canonical Orientation
# ---------------------------------------------------------------------------
def _detect_flashes_and_read_frames(
    video_path: Path,
) -> Tuple[int, int, float, int, bool, np.ndarray, np.ndarray, np.ndarray]:
    """Stream all frames into uint8 grayscale array and detect white sync flashes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    is_mono = True
    frames: List[np.ndarray] = []
    means: List[float] = []
    sat_fracs: List[float] = []

    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if idx == 0 and fr.ndim == 3:
            b_eq_g = np.array_equal(fr[:, :, 0], fr[:, :, 1])
            r_eq_g = np.array_equal(fr[:, :, 2], fr[:, :, 1])
            is_mono = bool(b_eq_g and r_eq_g)
        g = frame_to_gray(fr, is_mono)
        frames.append(g)
        means.append(float(g.mean()))
        sat_fracs.append(float((g >= 250).mean()))
        idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"Empty video: {video_path}")

    arr = np.stack(frames, axis=0)
    n_frames = arr.shape[0]
    means_arr = np.asarray(means, dtype=np.float64)
    sat_arr = np.asarray(sat_fracs, dtype=np.float64)
    med_m = float(np.median(means_arr))
    is_flash = (means_arr > max(FLASH_MEAN_ABS_THR, med_m + 55.0)) | (sat_arr > FLASH_SAT_FRAC_THR)

    # Guard against deleting every frame if a video is unusually bright overall
    if int((~is_flash).sum()) < max(10, int(0.2 * n_frames)):
        is_flash = sat_arr > 0.92

    return width, height, fps, n_frames, is_mono, arr, is_flash, means_arr


def _assign_stim_epochs(is_flash: np.ndarray) -> List[str]:
    n = len(is_flash)
    edges = np.diff(np.r_[False, is_flash, False].astype(int))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    epochs = ["SESSION"] * n
    if len(starts) >= 2:
        f1_start, f1_end = int(starts[0]), int(ends[0])
        f2_start, f2_end = int(starts[-1]), int(ends[-1])
        for t in range(n):
            if is_flash[t]:
                epochs[t] = "FLASH"
            elif t < f1_start:
                epochs[t] = "PRE_FLASH"
            elif f1_end < t < f2_start:
                epochs[t] = "BETWEEN_FLASHES"
            elif t > f2_end:
                epochs[t] = "POST_FLASH"
            else:
                epochs[t] = "BETWEEN_FLASHES"
    else:
        for t in range(n):
            if is_flash[t]:
                epochs[t] = "FLASH"
    return epochs


def _determine_cardinal_orientation(med0: np.ndarray) -> int:
    """Return k_rot in {0,1,2,3} (90 deg CCW steps) so the agarose-embedded body enters from left (-X) and protruding head faces right (+X)."""
    best_k = 0
    best_score = -1e9
    for k_rot in range(4):
        m = rotate_image_cardinal(med0, k_rot)
        ch, cw = m.shape
        u8 = np.clip(m, 0, 255).astype(np.uint8)
        thr = float(cv2.threshold(u8[:, int(0.25 * cw) :], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
        sil = (m < thr).astype(np.uint8)
        k_c = max(5, int(round(0.012 * min(ch, cw))) | 1)
        ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, ker_c)
        sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, ker_c)
        num, labs, stats, _ = cv2.connectedComponentsWithStats(sil)
        if num > 1:
            main_lab = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            sil = (labs == main_lab).astype(np.uint8)

        bw = max(6, int(round(0.04 * min(ch, cw))))
        left_body = float(sil[:, :bw].mean())
        right_body = float(sil[:, -bw:].mean())
        left_mean = float(m[:, : int(0.35 * cw)].mean())
        right_mean = float(m[:, int(0.65 * cw) :].mean())

        col_sum = sil.sum(axis=0)
        nz = np.where(col_sum >= max(6, int(0.012 * ch)))[0]
        if len(nz) == 0:
            continue
        u_tip = int(nz[-1])
        d_min = min(ch, cw)
        t0 = max(0, u_tip - int(0.10 * d_min))
        t1 = max(t0 + 1, u_tip - int(0.03 * d_min))
        tip_w = float(np.median(col_sum[t0:t1]))

        score = (
            (right_mean - left_mean)
            + 140.0 * (left_body - right_body)
            - 110.0 * (tip_w / max(1.0, float(ch)))
            - (200.0 if right_body > 0.25 else 0.0)
        )
        if score > best_score:
            best_score = score
            best_k = k_rot
    return best_k


def _compute_rigid_stabilization(
    arr_canon: np.ndarray, is_flash: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-pass 2x-downsampled phase correlation registration against initial session median."""
    n, ch, cw = arr_canon.shape
    valid_idx = np.where(~is_flash)[0]
    samp = valid_idx[np.linspace(0, len(valid_idx) - 1, min(60, len(valid_idx)), dtype=int)]
    med0 = np.median(arr_canon[samp], axis=0).astype(np.float32)

    dw, dh = max(64, cw // 2), max(64, ch // 2)
    sx_scale = float(cw) / float(dw)
    sy_scale = float(ch) / float(dh)

    def _hp(img: np.ndarray) -> np.ndarray:
        sm = cv2.resize(img.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA)
        return sm - cv2.GaussianBlur(sm, (0, 0), sigmaX=12.0)

    ref_hp = _hp(med0)
    win = cv2.createHanningWindow((dw, dh), cv2.CV_32F)

    dx = np.full(n, np.nan, dtype=np.float64)
    dy = np.full(n, np.nan, dtype=np.float64)
    prev_dx, prev_dy = 0.0, 0.0
    max_shift = 0.08 * float(max(cw, ch))

    for t in range(n):
        if is_flash[t]:
            continue
        cur_hp = _hp(arr_canon[t])
        (sx, sy), resp = cv2.phaseCorrelate(ref_hp, cur_hp, win)
        sx_full = float(sx * sx_scale)
        sy_full = float(sy * sy_scale)
        if resp < 0.04 or abs(sx_full) > max_shift or abs(sy_full) > max_shift:
            sx_full, sy_full = prev_dx, prev_dy
        dx[t] = sx_full
        dy[t] = sy_full
        prev_dx, prev_dy = sx_full, sy_full

    # Zero-center stabilization shift around session median so coordinates stay grounded
    med_dx = float(np.nanmedian(dx))
    med_dy = float(np.nanmedian(dy))
    dx[~is_flash] -= med_dx
    dy[~is_flash] -= med_dy

    # Build stabilized median image from up to 100 evenly spaced non-flash frames
    samp_s = valid_idx[np.linspace(0, len(valid_idx) - 1, min(100, len(valid_idx)), dtype=int)]
    stab_list: List[np.ndarray] = []
    for t in samp_s:
        M = np.array([[1.0, 0.0, -dx[t]], [0.0, 1.0, -dy[t]]], dtype=np.float32)
        wfr = cv2.warpAffine(arr_canon[t], M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        stab_list.append(wfr)
    med_stab = np.median(np.stack(stab_list, axis=0), axis=0).astype(np.float32)
    return dx, dy, med_stab


# ---------------------------------------------------------------------------
# Anatomical Head & Eye Calibration
# ---------------------------------------------------------------------------
def _fit_eye_in_hemisphere(
    med_stab: np.ndarray,
    sil: np.ndarray,
    u_est: float,
    v_out: float,
    u_lo: int,
    u_hi: int,
    w_head: float,
    sign_lat: float,
    name: str,
) -> EyeModel:
    """Segment dark eyecup anchored to the outer head bulge (v_out) and refine semi-axes via limbus rays."""
    ch, cw = med_stab.shape
    u0 = max(0, int(round(u_lo)))
    u1 = min(cw, int(round(u_hi)))
    v_init = float(v_out - sign_lat * 0.185 * w_head)
    v_a = float(v_out - sign_lat * 0.38 * w_head)
    v_b = float(v_out + sign_lat * 0.08 * w_head)
    v0 = max(0, int(round(min(v_a, v_b))))
    v1 = min(ch, int(round(max(v_a, v_b))))

    patch = med_stab[v0:v1, u0:u1]
    psil = sil[v0:v1, u0:u1]
    if patch.size == 0 or int(psil.sum()) < 20:
        r_def = max(8.0, 0.22 * w_head)
        return EyeModel(name, u_est, v_init, r_def * 1.15, r_def * 0.85, 0.0, sign_lat)

    sil_vals = patch[psil > 0]
    p10 = float(np.percentile(sil_vals, 10))
    p85 = float(np.percentile(sil_vals, 85))
    thr = p10 + 0.28 * max(12.0, p85 - p10)

    dark_bw = ((patch <= thr) & (psil > 0)).astype(np.uint8)
    ys_b, xs_b = np.where(dark_bw > 0)
    if len(xs_b) < 12:
        r_def = max(8.0, 0.22 * w_head)
        return EyeModel(name, u_est, v_init, r_def * 1.15, r_def * 0.85, 0.0, sign_lat)

    # Gaussian weighting centered on (u_est, v_init) prevents neck/brain edges from pulling center
    xs_abs = xs_b.astype(np.float64) + float(u0)
    ys_abs = ys_b.astype(np.float64) + float(v0)
    du = (xs_abs - u_est) / max(4.0, 0.24 * w_head)
    dv = (ys_abs - v_init) / max(4.0, 0.19 * w_head)
    w_b = np.exp(-0.5 * (du * du + dv * dv))
    sw = float(w_b.sum())
    cx = float(np.sum(xs_abs * w_b) / sw)
    cy = float(np.sum(ys_abs * w_b) / sw)

    uxx = float(np.sum(w_b * ((xs_abs - cx) ** 2)) / sw)
    uyy = float(np.sum(w_b * ((ys_abs - cy) ** 2)) / sw)
    uxy = float(np.sum(w_b * (xs_abs - cx) * (ys_abs - cy)) / sw)
    eig_mid = 0.5 * (uxx + uyy)
    eig_rad = math.hypot(0.5 * (uxx - uyy), uxy)
    # 2.15 * sqrt(eigenvalue) matches the outer boundary of a uniform ellipse (~2.0 * std)
    a = float(np.clip(2.15 * math.sqrt(max(4.0, eig_mid + eig_rad)), 0.19 * w_head, 0.29 * w_head))
    b = float(np.clip(2.15 * math.sqrt(max(4.0, eig_mid - eig_rad)), 0.14 * w_head, 0.22 * w_head))
    if a < b * 1.10:
        a = min(0.29 * w_head, b * 1.18)

    th_rad = 0.5 * math.atan2(2.0 * uxy, uxx - uyy)
    th_rad = wrap_rad_pm_pi(th_rad)
    if math.cos(th_rad) < 0.0:
        th_rad = wrap_rad_pm_pi(th_rad + math.pi)

    # Refine outer boundary radius & lateral center along outward-facing limbus rays
    out_ang = -0.5 * math.pi if sign_lat < 0 else 0.5 * math.pi
    rel_phis = np.deg2rad(np.arange(-65.0, 66.0, 5.0)) + out_ang
    r_max = max(a, b) * 1.55
    rs = np.linspace(0.30 * min(a, b), r_max, 45, dtype=np.float32)
    gx = (cx + rs[:, None] * np.cos(rel_phis[None, :])).astype(np.float32)
    gy = (cy + rs[:, None] * np.sin(rel_phis[None, :])).astype(np.float32)
    strip = cv2.remap(med_stab, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d_v = float(np.percentile(strip[:10, :], 15))
    b_v = float(np.percentile(strip[-8:, :], 80))
    if b_v - d_v > 20.0:
        r_thr = d_v + 0.42 * (b_v - d_v)
        above = strip >= r_thr
        r_limbus = np.empty(len(rel_phis), dtype=np.float64)
        for j in range(len(rel_phis)):
            col = above[:, j]
            if not col.any():
                r_limbus[j] = rs[-1]
            else:
                k = int(np.argmax(col))
                if k == 0:
                    r_limbus[j] = rs[0]
                else:
                    v0_s, v1_s = float(strip[k - 1, j]), float(strip[k, j])
                    r_limbus[j] = rs[k - 1] + ((r_thr - v0_s) / max(1e-4, v1_s - v0_s)) * (rs[k] - rs[k - 1])
        mid_lim = float(np.median(r_limbus[len(rel_phis) // 3 : 2 * len(rel_phis) // 3]))
        if 0.70 * b <= mid_lim <= 1.65 * b:
            b = float(np.clip(0.5 * (b + mid_lim), 0.14 * w_head, 0.23 * w_head))
            a = float(max(a, min(0.30 * w_head, b * 1.25)))

    return EyeModel(name, cx, cy, a, b, th_rad, sign_lat)


def calibrate_head_and_eyes(
    med_stab: np.ndarray,
) -> Tuple[float, float, float, float, EyeModel, EyeModel, float]:
    """Auto-detect protruding head, neck flare, bilateral eyes, and IOD scale on med_stab."""
    ch, cw = med_stab.shape
    med_u8 = np.clip(med_stab, 0, 255).astype(np.uint8)
    x_otsu = int(0.25 * cw)
    bg_thr = float(cv2.threshold(med_u8[:, x_otsu:], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    dark_sil = (med_stab < bg_thr).astype(np.uint8)
    k_c = max(5, int(round(0.012 * min(ch, cw))) | 1)
    ker_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))
    dark_sil = cv2.morphologyEx(dark_sil, cv2.MORPH_CLOSE, ker_c)
    dark_sil = cv2.morphologyEx(dark_sil, cv2.MORPH_OPEN, ker_c)

    num, labs, stats, _ = cv2.connectedComponentsWithStats(dark_sil)
    if num <= 1:
        raise RuntimeError("Could not segment larval silhouette during calibration.")
    main_lab = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sil = (labs == main_lab).astype(np.uint8)

    col_sum = sil.sum(axis=0)
    xs_nz = np.where(col_sum >= max(6, int(0.012 * ch)))[0]
    if len(xs_nz) == 0:
        raise RuntimeError("Empty larval silhouette after filtering.")
    u_tip = int(xs_nz[-1])

    d_min = min(ch, cw)
    tip_band_x0 = max(0, u_tip - max(18, int(0.06 * d_min)))
    ys_tip = np.where(sil[:, tip_band_x0 : u_tip + 1] > 0)[0]
    v_mid = float(np.median(ys_tip))

    scan_len = min(u_tip + 1, max(60, int(0.45 * d_min)))
    u_scan = np.arange(u_tip, u_tip - scan_len, -1, dtype=int)
    v_top = np.full(len(u_scan), np.nan, dtype=np.float64)
    v_bot = np.full(len(u_scan), np.nan, dtype=np.float64)
    cur_vm = int(round(v_mid))
    for i, u in enumerate(u_scan):
        col = sil[:, u]
        if col[cur_vm] == 0:
            near = np.where(col > 0)[0]
            if len(near) == 0:
                continue
            cur_vm = int(near[np.argmin(np.abs(near - cur_vm))])
        vt = cur_vm
        while vt > 0 and col[vt - 1] > 0:
            vt -= 1
        vb = cur_vm
        while vb < ch - 1 and col[vb + 1] > 0:
            vb += 1
        v_top[i] = float(vt)
        v_bot[i] = float(vb)

    width_prof = v_bot - v_top
    s0 = max(2, int(0.03 * d_min))
    s1 = min(len(width_prof), max(s0 + 10, int(0.14 * d_min)))
    valid_wp = width_prof[s0:s1]
    valid_wp = valid_wp[np.isfinite(valid_wp)]
    w_head = float(np.percentile(valid_wp, 75)) if len(valid_wp) > 0 else float(0.20 * d_min)
    w_head = float(np.clip(w_head, 40.0, 0.65 * ch))

    # Locate shoulder flare where width jumps > 1.32 * w_head behind the eye bulge
    flare_idx = np.where(np.isfinite(width_prof) & (np.arange(len(width_prof)) > 0.45 * w_head) & (width_prof > 1.32 * w_head))[0]
    u_neck = int(u_scan[flare_idx[0]]) if len(flare_idx) > 0 else int(u_tip - 0.72 * w_head)

    i0 = max(2, int(0.25 * w_head))
    i1 = max(i0 + 4, min(int(0.62 * w_head), max(i0 + 5, u_tip - u_neck)))
    if np.any(np.isfinite(width_prof[i0:i1])):
        w_head = float(np.clip(np.nanmedian(width_prof[i0:i1]), 40.0, 0.65 * ch))
        v_mid = 0.5 * (float(np.nanmedian(v_top[i0:i1])) + float(np.nanmedian(v_bot[i0:i1])))

    u_eye_lo = max(u_neck, int(u_tip - 0.64 * w_head))
    u_eye_hi = min(u_tip - 4, int(u_tip - 0.16 * w_head))
    if u_eye_hi <= u_eye_lo + 10:
        u_eye_lo = max(0, u_tip - int(0.64 * w_head))
        u_eye_hi = max(u_eye_lo + 14, u_tip - int(0.14 * w_head))
    u_eye_est = 0.5 * float(u_eye_lo + u_eye_hi)

    idx_est = int(np.clip(u_tip - round(u_eye_est), 0, len(u_scan) - 1))
    v_out_l = float(v_top[idx_est]) if np.isfinite(v_top[idx_est]) else (v_mid - 0.5 * w_head)
    v_out_r = float(v_bot[idx_est]) if np.isfinite(v_bot[idx_est]) else (v_mid + 0.5 * w_head)

    left_eye = _fit_eye_in_hemisphere(
        med_stab, sil, u_eye_est, v_out_l, u_eye_lo, u_eye_hi, w_head, sign_lat=-1.0, name="left_eye",
    )
    right_eye = _fit_eye_in_hemisphere(
        med_stab, sil, u_eye_est, v_out_r, u_eye_lo, u_eye_hi, w_head, sign_lat=+1.0, name="right_eye",
    )

    iod_px = float(math.hypot(left_eye.cx - right_eye.cx, left_eye.cy - right_eye.cy))
    head_x_c = 0.5 * (left_eye.cx + right_eye.cx)
    head_y_c = 0.5 * (left_eye.cy + right_eye.cy)

    dx_rl = left_eye.cx - right_eye.cx
    dy_rl = left_eye.cy - right_eye.cy
    head_ang_rad = wrap_rad_pm_pi(math.atan2(dx_rl, -dy_rl))
    if abs(head_ang_rad) > math.radians(25.0):
        head_ang_rad = float(np.clip(head_ang_rad, -math.radians(15.0), math.radians(15.0)))

    return head_x_c, head_y_c, head_ang_rad, iod_px, left_eye, right_eye, w_head


# ---------------------------------------------------------------------------
# Zero-Shrinkage Bilateral Eye Rotation Tracker
# ---------------------------------------------------------------------------
def _warp_patch_centered(img: np.ndarray, cx: float, cy: float, half_r: int) -> np.ndarray:
    sz = 2 * half_r + 1
    return cv2.getRectSubPix(img.astype(np.float32), (sz, sz), (float(cx), float(cy)))


def _grad_mag(patch: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _track_single_eye_rotation(
    arr_canon: np.ndarray,
    is_flash: np.ndarray,
    stage_dx: np.ndarray,
    stage_dy: np.ndarray,
    head_dx: np.ndarray,
    head_dy: np.ndarray,
    med_stab: np.ndarray,
    eye: EyeModel,
    iod_px: float,
    head_angle_rad: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track eye rotation (dtheta_world_deg, corr, cx_stab, cy_stab) via 2-stage sharp template & rotated eye-only mask."""
    n = arr_canon.shape[0]
    valid_idx = np.where(~is_flash)[0]

    pr = max(18, int(round(max(eye.semi_major, eye.semi_minor) * 1.48 + 4)))
    sz = 2 * pr + 1
    yy, xx = np.mgrid[-pr : pr + 1, -pr : pr + 1].astype(np.float32)

    # Local eye ellipse frame aligned to baseline eye major axis
    ct = math.cos(eye.theta0_img_rad)
    st = math.sin(eye.theta0_img_rad)
    x_el = xx * ct + yy * st
    y_el = -xx * st + yy * ct

    # Tight eye-only anatomical mask: covers the rotating eyecup + immediate outer limbus,
    # explicitly excluding the static posterior neck and medial dorsal brain!
    a_m = eye.semi_major * 1.15
    b_m = eye.semi_minor * 1.15
    base_mask = (
        (((x_el / a_m) ** 2 + (y_el / b_m) ** 2) <= 1.0)
        & (x_el >= -1.04 * eye.semi_major)
        & (eye.sign_lat * yy >= -0.82 * eye.semi_minor)
    ).astype(np.float32)

    # Smooth outer-limbus emphasis weight so contour + lens aperture dominate over flat dark core
    r_ell = np.sqrt((x_el / max(1.0, eye.semi_major)) ** 2 + (y_el / max(1.0, eye.semi_minor)) ** 2)
    weight_map = (0.45 + 0.55 * np.exp(-0.5 * ((r_ell - 0.88) / 0.28) ** 2)).astype(np.float32) * base_mask

    # Helper to extract eye patch at stabilized head coordinates
    def _get_eye_patch(t: int, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
        cx_t = eye.cx + stage_dx[t] + head_dx[t] + ox
        cy_t = eye.cy + stage_dy[t] + head_dy[t] + oy
        return _warp_patch_centered(arr_canon[t], cx_t, cy_t, pr)

    # Pick crisp initial reference frame near median posture
    med_patch = _warp_patch_centered(med_stab, eye.cx, eye.cy, pr)
    cand_frames = valid_idx[np.linspace(0, len(valid_idx) - 1, min(80, len(valid_idx)), dtype=int)]
    best_ref_t = int(cand_frames[0])
    best_ref_sc = 1e9
    for t in cand_frames:
        p_t = _get_eye_patch(int(t))
        # Match ambient brightness before comparing to med_stab
        m_diff = float(np.mean(np.abs((p_t - p_t.mean()) - (med_patch - med_patch.mean()))[base_mask > 0.5]))
        shift_pen = 0.05 * math.hypot(stage_dx[t], stage_dy[t])
        if m_diff + shift_pen < best_ref_sc:
            best_ref_sc = m_diff + shift_pen
            best_ref_t = int(t)

    tpl0 = _get_eye_patch(best_ref_t)

    def _build_rot_bank(tpl_img: np.ndarray, angles_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute rotated intensity, gradient, and mask vectors for a grid of world CCW angles."""
        tpl_g = _grad_mag(tpl_img)
        n_a = len(angles_deg)
        n_p = sz * sz
        vi = np.zeros((n_a, n_p), dtype=np.float32)
        vg = np.zeros((n_a, n_p), dtype=np.float32)
        mk = np.zeros((n_a, n_p), dtype=bool)
        wm = np.zeros((n_a, n_p), dtype=np.float32)
        for k, ang in enumerate(angles_deg):
            # In image coords (+Y down), cv2.getRotationMatrix2D(+ang) rotates CCW visually = +ang dorsal world!
            M = cv2.getRotationMatrix2D((float(pr), float(pr)), float(ang), 1.0)
            ri = cv2.warpAffine(tpl_img, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rg = cv2.warpAffine(tpl_g, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rm = cv2.warpAffine(base_mask, M, (sz, sz), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            rw = cv2.warpAffine(weight_map, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            m_b = (rm > 0.5).ravel()
            w_b = rw.ravel()[m_b]
            w_b = w_b / max(1e-6, float(w_b.sum()))

            iv = ri.ravel()[m_b]
            iv_c = iv - float(np.dot(iv, w_b))
            iv_w = iv_c * np.sqrt(w_b)
            iv_w /= max(1e-6, float(np.linalg.norm(iv_w)))

            gv = rg.ravel()[m_b]
            gv_c = gv - float(np.dot(gv, w_b))
            gv_w = gv_c * np.sqrt(w_b)
            gv_w /= max(1e-6, float(np.linalg.norm(gv_w)))

            mk[k] = m_b
            wm[k, m_b] = np.sqrt(w_b)
            vi[k, m_b] = iv_w
            vg[k, m_b] = gv_w
        return vi, vg, wm

    def _score_bank(cur_img: np.ndarray, cur_g: np.ndarray, vi: np.ndarray, vg: np.ndarray, wm: np.ndarray) -> np.ndarray:
        ci = cur_img.ravel()
        cg = cur_g.ravel()
        # Masked weighted ZNCC across all angles simultaneously via matrix-vector ops:
        # Note: sum(w) = 1 for each row k inside mask, and wm[k] == 0 outside mask!
        w_sq = wm * wm  # (A, P), rows sum to 1
        mean_i = w_sq @ ci  # (A,)
        mean_g = w_sq @ cg  # (A,)
        # Weighted centered dot with normalized template:
        # dot(vi[k], (ci - mean_i[k])*wm[k]) = dot(vi[k]*wm[k], ci) - mean_i[k]*dot(vi[k], wm[k])
        # Since dot(vi[k], wm[k]) == 0 by construction (zero weighted mean!), this simplifies cleanly!
        num_i = (vi * wm) @ ci
        num_g = (vg * wm) @ cg
        ci2 = w_sq @ (ci * ci) - mean_i * mean_i
        cg2 = w_sq @ (cg * cg) - mean_g * mean_g
        zncc_i = num_i / np.sqrt(np.maximum(1e-8, ci2))
        zncc_g = num_g / np.sqrt(np.maximum(1e-8, cg2))
        return 0.65 * zncc_i + 0.35 * zncc_g

    # Stage 1: Fast coarse pass (every 1.5 deg) to synthesize noise-free sharp canonical template
    coarse_grid_s1 = np.arange(-40.0, 40.5, 1.5, dtype=np.float32)
    vi1, vg1, wm1 = _build_rot_bank(tpl0, coarse_grid_s1)
    ang_s1 = np.full(n, np.nan, dtype=np.float64)
    sc_s1 = np.full(n, np.nan, dtype=np.float64)
    for t in valid_idx:
        p_t = _get_eye_patch(int(t))
        g_t = _grad_mag(p_t)
        scores = _score_bank(p_t, g_t, vi1, vg1, wm1)
        bi = int(np.argmax(scores))
        ang_s1[t] = float(coarse_grid_s1[bi])
        sc_s1[t] = float(scores[bi])

    med_s1 = float(np.nanmedian(ang_s1))
    # Select up to 18 high-correlation frames near median posture, de-rotate to med_s1, and median-combine
    good_s1 = valid_idx[np.isfinite(sc_s1[valid_idx]) & (sc_s1[valid_idx] >= np.nanpercentile(sc_s1[valid_idx], 40))]
    if len(good_s1) >= 5:
        ord_s1 = good_s1[np.argsort(np.abs(ang_s1[good_s1] - med_s1))[:18]]
        aligned_tpls = []
        for t in ord_s1:
            p_t = _get_eye_patch(int(t))
            # Normalize patch brightness scale to med_patch
            p_norm = (p_t - float(p_t.mean())) * (float(med_patch.std()) / max(1e-4, float(p_t.std()))) + float(med_patch.mean())
            d_ang = float(ang_s1[t] - med_s1)
            M = cv2.getRotationMatrix2D((float(pr), float(pr)), -d_ang, 1.0)
            aligned_tpls.append(cv2.warpAffine(p_norm, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        tpl_sharp = np.median(np.stack(aligned_tpls, axis=0), axis=0).astype(np.float32)
    else:
        tpl_sharp = tpl0
        med_s1 = 0.0

    # Stage 2: Precompute a single 0.5-deg fine rotation bank once (avoids per-frame warps!)
    fine_step = 0.5
    fine_grid = np.arange(-42.0, 42.0 + 0.5 * fine_step, fine_step, dtype=np.float32)
    vi_all, vg_all, wm_all = _build_rot_bank(tpl_sharp, fine_grid)
    coarse_step_idx = 3  # 1.5 deg coarse search
    coarse_indices = np.arange(0, len(fine_grid), coarse_step_idx)
    vi_c, vg_c, wm_c = vi_all[coarse_indices], vg_all[coarse_indices], wm_all[coarse_indices]

    shift_step = max(0.75, min(1.8, 0.018 * iod_px))
    offsets = [(0.0, 0.0), (shift_step, 0.0), (-shift_step, 0.0), (0.0, shift_step), (0.0, -shift_step)]

    angs_out = np.full(n, np.nan, dtype=np.float64)
    corrs_out = np.full(n, np.nan, dtype=np.float64)
    ex_out = np.zeros(n, dtype=np.float64)
    ey_out = np.zeros(n, dtype=np.float64)

    for t in valid_idx:
        p0 = _get_eye_patch(int(t), 0.0, 0.0)
        g0 = _grad_mag(p0)
        sc0 = _score_bank(p0, g0, vi_c, vg_c, wm_c)
        bi_c = int(coarse_indices[int(np.argmax(sc0))])
        f_lo = max(0, bi_c - 5)
        f_hi = min(len(fine_grid), bi_c + 6)

        vi_f, vg_f, wm_f = vi_all[f_lo:f_hi], vg_all[f_lo:f_hi], wm_all[f_lo:f_hi]
        best_fine_scores = _score_bank(p0, g0, vi_f, vg_f, wm_f)
        best_sc = float(np.max(best_fine_scores))
        best_ox, best_oy = 0.0, 0.0

        for ox, oy in offsets[1:]:
            po = _get_eye_patch(int(t), ox, oy)
            go = _grad_mag(po)
            so = _score_bank(po, go, vi_f, vg_f, wm_f)
            m_so = float(np.max(so))
            if m_so > best_sc + 0.002:
                best_sc = m_so
                best_fine_scores = so
                best_ox, best_oy = ox, oy

        bi_f = int(np.argmax(best_fine_scores))
        bd = float(fine_grid[f_lo + bi_f])
        if 0 < bi_f < len(best_fine_scores) - 1:
            y0, y1, y2 = float(best_fine_scores[bi_f - 1]), float(best_fine_scores[bi_f]), float(best_fine_scores[bi_f + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                bd += fine_step * float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))

        angs_out[t] = bd + med_s1
        corrs_out[t] = best_sc
        ex_out[t] = best_ox
        ey_out[t] = best_oy

    return angs_out, corrs_out, eye.cx + ex_out, eye.cy + ey_out


def track_eyes(
    arr_canon: np.ndarray,
    calib: SessionCalibration,
) -> Dict[str, np.ndarray]:
    """Run local eye-masked head registration + bilateral eye rotation tracking."""
    n = calib.n_frames
    valid_idx = np.where(~calib.is_flash)[0]

    # Per-frame residual head micro-stabilization (masking out the two rotating eye ellipses)
    hr = max(32, int(round(1.35 * calib.iod_px)))
    hsz = 2 * hr + 1
    hx0 = int(round(calib.head_x_c)) - hr
    hy0 = int(round(calib.head_y_c)) - hr
    ref_patch = _warp_patch_centered(calib.med_stab, calib.head_x_c, calib.head_y_c, hr)

    # Mask out both eye regions so eye rotation does not bias head translation
    yy, xx = np.mgrid[0:hsz, 0:hsz].astype(np.float32)
    mask_h = np.ones((hsz, hsz), dtype=np.float32)
    for em in (calib.left_eye, calib.right_eye):
        ex_p = em.cx - hx0
        ey_p = em.cy - hy0
        rad_e = max(em.semi_major, em.semi_minor) * 1.25
        mask_h[((xx - ex_p) ** 2 + (yy - ey_p) ** 2) <= rad_e ** 2] = 0.0

    sig_hp = max(2.5, 0.07 * calib.iod_px)
    ref_hp = (ref_patch - cv2.GaussianBlur(ref_patch, (0, 0), sig_hp)) * mask_h
    win_h = cv2.createHanningWindow((hsz, hsz), cv2.CV_32F)

    hdx = np.zeros(n, dtype=np.float64)
    hdy = np.zeros(n, dtype=np.float64)
    max_micro = 0.12 * calib.iod_px
    for t in valid_idx:
        cx_s = calib.head_x_c + calib.stage_dx_canon[t]
        cy_s = calib.head_y_c + calib.stage_dy_canon[t]
        cur_p = _warp_patch_centered(arr_canon[t], cx_s, cy_s, hr)
        cur_hp = (cur_p - cv2.GaussianBlur(cur_p, (0, 0), sig_hp)) * mask_h
        (sx, sy), resp = cv2.phaseCorrelate(ref_hp, cur_hp, win_h)
        if resp >= 0.08 and abs(sx) <= max_micro and abs(sy) <= max_micro:
            hdx[t] = float(sx)
            hdy[t] = float(sy)

    # Track both eyes independently
    l_dth, l_corr, l_cx_c, l_cy_c = _track_single_eye_rotation(
        arr_canon, calib.is_flash, calib.stage_dx_canon, calib.stage_dy_canon, hdx, hdy,
        calib.med_stab, calib.left_eye, calib.iod_px, calib.head_angle_canon_rad,
    )
    r_dth, r_corr, r_cx_c, r_cy_c = _track_single_eye_rotation(
        arr_canon, calib.is_flash, calib.stage_dx_canon, calib.stage_dy_canon, hdx, hdy,
        calib.med_stab, calib.right_eye, calib.iod_px, calib.head_angle_canon_rad,
    )

    # Convert baseline ellipse angle + delta rotation to dorsal world angle relative to head axis
    # In image coords (+Y down), theta0_world = -theta0_img; head_angle_world = -head_angle_canon_rad
    head_w_deg = math.degrees(-calib.head_angle_canon_rad)
    l_base_w_deg = math.degrees(-calib.left_eye.theta0_img_rad) - head_w_deg
    r_base_w_deg = math.degrees(-calib.right_eye.theta0_img_rad) - head_w_deg

    l_ang_deg = wrap_deg_pm180(l_base_w_deg + l_dth)
    r_ang_deg = wrap_deg_pm180(r_base_w_deg + r_dth)

    l_rel_deg = wrap_deg_pm180(l_ang_deg - np.nanmedian(l_ang_deg))
    r_rel_deg = wrap_deg_pm180(r_ang_deg - np.nanmedian(r_ang_deg))

    # Compute anterior & posterior poles along rotating major axis in canonical stabilized coordinates
    def _poles(cx_arr: np.ndarray, cy_arr: np.ndarray, ang_rel_head_deg: np.ndarray, eye: EyeModel, dx_off: np.ndarray, dy_off: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # World angle = ang_rel_head_deg + head_w_deg; image angle = -world_angle
        img_ang_rad = np.deg2rad(-(ang_rel_head_deg + head_w_deg))
        ux = np.cos(img_ang_rad)
        uy = np.sin(img_ang_rad)
        cx_full = cx_arr + calib.stage_dx_canon + dx_off
        cy_full = cy_arr + calib.stage_dy_canon + dy_off
        ax = cx_full + eye.semi_major * ux
        ay = cy_full + eye.semi_major * uy
        px = cx_full - eye.semi_major * ux
        py = cy_full - eye.semi_major * uy
        return ax, ay, px, py

    l_ax, l_ay, l_px, l_py = _poles(l_cx_c, l_cy_c, l_ang_deg, calib.left_eye, hdx, hdy)
    r_ax, r_ay, r_px, r_py = _poles(r_cx_c, r_cy_c, r_ang_deg, calib.right_eye, hdx, hdy)

    l_cx_full = l_cx_c + calib.stage_dx_canon + hdx
    l_cy_full = l_cy_c + calib.stage_dy_canon + hdy
    r_cx_full = r_cx_c + calib.stage_dx_canon + hdx
    r_cy_full = r_cy_c + calib.stage_dy_canon + hdy

    # Angular velocities (deg/s) using valid neighbors only
    def _ang_vel(ang: np.ndarray) -> np.ndarray:
        vel = np.full(n, np.nan, dtype=np.float64)
        for t in range(1, n - 1):
            if np.isfinite(ang[t - 1]) and np.isfinite(ang[t + 1]):
                vel[t] = float(wrap_deg_pm180(ang[t + 1] - ang[t - 1])) * (0.5 * calib.fps)
        return vel

    l_vel = _ang_vel(l_rel_deg)
    r_vel = _ang_vel(r_rel_deg)

    # Mask occluded eye frames
    occ_mask = (~calib.is_flash) & ((l_corr < EYE_OCCLUDED_CORR_THR) | (r_corr < EYE_OCCLUDED_CORR_THR))
    for arr_m in (l_ang_deg, r_ang_deg, l_rel_deg, r_rel_deg, l_vel, r_vel,
                  l_cx_full, l_cy_full, l_ax, l_ay, l_px, l_py,
                  r_cx_full, r_cy_full, r_ax, r_ay, r_px, r_py):
        arr_m[calib.is_flash | occ_mask] = np.nan

    return {
        "hdx_c": hdx,
        "hdy_c": hdy,
        "l_cx_c": l_cx_full,
        "l_cy_c": l_cy_full,
        "l_ax_c": l_ax,
        "l_ay_c": l_ay,
        "l_px_c": l_px,
        "l_py_c": l_py,
        "l_ang_deg": l_ang_deg,
        "l_rel_deg": l_rel_deg,
        "l_vel_deg_s": l_vel,
        "l_corr": l_corr,
        "r_cx_c": r_cx_full,
        "r_cy_c": r_cy_full,
        "r_ax_c": r_ax,
        "r_ay_c": r_ay,
        "r_px_c": r_px,
        "r_py_c": r_py,
        "r_ang_deg": r_ang_deg,
        "r_rel_deg": r_rel_deg,
        "r_vel_deg_s": r_vel,
        "r_corr": r_corr,
        "eye_occ": occ_mask,
    }


# ---------------------------------------------------------------------------
# Scale-Invariant 9-Point Equal-Arclength Tail Midline Tracker
# ---------------------------------------------------------------------------
def _illumination_match_to_ref(
    cur_stab: np.ndarray,
    med_stab: np.ndarray,
    u_cor0: int,
    u_cor1: int,
    v_mid: float,
    iod_px: float,
) -> np.ndarray:
    """Match smooth ambient illumination drift/steps per-column using static outer holder bands."""
    ch, cw = med_stab.shape
    v_out_lo1 = max(0, int(round(v_mid - 2.7 * iod_px)))
    v_out_hi1 = max(v_out_lo1 + 1, int(round(v_mid - 1.45 * iod_px)))
    v_out_lo2 = min(ch - 1, int(round(v_mid + 1.45 * iod_px)))
    v_out_hi2 = min(ch, int(round(v_mid + 2.7 * iod_px)))

    band_slices = []
    if v_out_hi1 > v_out_lo1 + 2:
        band_slices.append(slice(v_out_lo1, v_out_hi1))
    if v_out_hi2 > v_out_lo2 + 2:
        band_slices.append(slice(v_out_lo2, v_out_hi2))
    if not band_slices:
        return cur_stab.astype(np.float32)

    cur_f = cur_stab.astype(np.float32)
    ref_cols = []
    cur_cols = []
    for sl in band_slices:
        ref_cols.append(np.median(med_stab[sl, :], axis=0))
        cur_cols.append(np.median(cur_f[sl, :], axis=0))
    ref_1d = np.mean(np.stack(ref_cols, axis=0), axis=0)
    cur_1d = np.mean(np.stack(cur_cols, axis=0), axis=0)

    # Smooth 1D ratio + clamped gain (handles Ex3 ambient drop at f=60 cleanly)
    ratio = cv2.GaussianBlur(((ref_1d + 8.0) / np.maximum(8.0, cur_1d + 8.0)).reshape(1, -1), (1, 31), 0).ravel()
    ratio = np.clip(ratio, 0.5, 2.2)
    return np.clip(cur_f * ratio[None, :], 0.0, 255.0)


def _compute_tail_corridor_and_bg(
    arr_canon: np.ndarray,
    is_flash: np.ndarray,
    stage_dx: np.ndarray,
    stage_dy: np.ndarray,
    med_stab: np.ndarray,
    head_x_c: float,
    head_y_c: float,
    iod_px: float,
) -> Tuple[np.ndarray, float]:
    """Build illumination-matched stabilized bg_p92 and measure session tail motion energy."""
    n, ch, cw = arr_canon.shape
    valid_idx = np.where(~is_flash)[0]
    samp = valid_idx[np.linspace(0, len(valid_idx) - 1, min(110, len(valid_idx)), dtype=int)]

    u0 = max(0, int(round(head_x_c - 9.8 * iod_px)))
    u1 = min(cw, int(round(head_x_c + 0.5 * iod_px)))

    matched_list: List[np.ndarray] = []
    for t in samp:
        M = np.array([[1.0, 0.0, -stage_dx[t]], [0.0, 1.0, -stage_dy[t]]], dtype=np.float32)
        wfr = cv2.warpAffine(arr_canon[t], M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        matched_list.append(_illumination_match_to_ref(wfr, med_stab, u0, u1, head_y_c, iod_px))

    bg_p92 = np.percentile(np.stack(matched_list, axis=0), 92, axis=0).astype(np.float32)

    # Measure motion inside central tail corridor
    v0 = max(0, int(round(head_y_c - 1.2 * iod_px)))
    v1 = min(ch, int(round(head_y_c + 1.2 * iod_px)))
    u_m0 = max(0, int(round(head_x_c - 8.5 * iod_px)))
    u_m1 = max(u_m0 + 10, int(round(head_x_c - 1.2 * iod_px)))
    motion_patch = np.clip(bg_p92[v0:v1, u_m0:u_m1] - med_stab[v0:v1, u_m0:u_m1], 0.0, 255.0)
    session_motion = float(np.percentile(motion_patch, 98)) if motion_patch.size > 0 else 0.0
    return bg_p92, session_motion


def _resample_polyline_arclen(px: np.ndarray, py: np.ndarray, n_out: int, target_len: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, float]:
    """Uniformly resample a polyline by arclength (optionally capped at target_len) into n_out keypoints."""
    if len(px) < 2:
        return np.full(n_out, float(px[0])), np.full(n_out, float(py[0])), 0.0
    segs = np.hypot(np.diff(px), np.diff(py))
    s = np.r_[0.0, np.cumsum(segs)]
    total = float(s[-1])
    if total < 1e-4:
        return np.full(n_out, float(px[0])), np.full(n_out, float(py[0])), 0.0
    s_max = min(total, float(target_len)) if target_len is not None else total
    qs = np.linspace(0.0, s_max, n_out)
    return np.interp(qs, s, px), np.interp(qs, s, py), s_max


def _compute_tapered_tail_score(
    gm: np.ndarray,
    bg_p92: np.ndarray,
    hx: float,
    hy: float,
    iod: float,
    session_motion: float,
    u_samples: np.ndarray,
    v0: int,
    v1: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute tapered-width transverse matched-filter + foreground tail score (H_cor x M) and local bg."""
    ch, cw = gm.shape
    M = len(u_samples)
    H_c = v1 - v0

    # Restrict filtering to a padded horizontal strip around the tail corridor for speed
    pad_v = max(16, int(round(0.35 * iod)))
    vc0 = max(0, v0 - pad_v)
    vc1 = min(ch, v1 + pad_v)
    uc0 = max(0, int(math.floor(float(u_samples.min()))) - pad_v)
    uc1 = min(cw, int(math.ceil(float(u_samples.max()))) + pad_v + 1)

    gm_c = gm[vc0:vc1, uc0:uc1].astype(np.float32)
    bg_c = bg_p92[vc0:vc1, uc0:uc1].astype(np.float32)
    fg_bg = np.clip(bg_c - gm_c, 0.0, 255.0)
    fg_sm = cv2.GaussianBlur(fg_bg, (0, 0), sigmaX=max(1.2, 0.05 * iod), sigmaY=max(0.9, 0.03 * iod))

    lbg = cv2.GaussianBlur(gm_c, (0, 0), sigmaX=max(8.0, 0.45 * iod))
    shadow_gate = np.clip((lbg - 34.0) / 22.0, 0.0, 1.0)

    gx_abs = np.abs(cv2.Sobel(gm_c, cv2.CV_32F, 1, 0, ksize=3))
    gy_abs = np.abs(cv2.Sobel(gm_c, cv2.CV_32F, 0, 1, ksize=3))
    horiz_gate = np.clip(1.6 - gx_abs / np.maximum(8.0, gy_abs + 4.0), 0.1, 1.0)

    hw_u = max(1, int(round(0.08 * iod)))
    gm_u = cv2.boxFilter(gm_c, cv2.CV_32F, (2 * hw_u + 1, 1))
    fg_u = cv2.boxFilter(fg_sm, cv2.CV_32F, (2 * hw_u + 1, 1))

    row_off = v0 - vc0
    score = np.zeros((H_c, M), dtype=np.float32)
    bg_col_mat = np.zeros((H_c, M), dtype=np.float32)

    for m, u_f in enumerate(u_samples):
        u_i = int(np.clip(round(float(u_f)) - uc0, 0, gm_c.shape[1] - 1))
        s_iod = max(0.0, (hx - float(u_f)) / iod)
        frac = float(np.clip((s_iod - 1.4) / 7.1, 0.0, 1.0))
        hw_tail = max(1.5, iod * (0.24 * (1.0 - frac) + 0.055 * frac))

        col_g = gm_u[row_off : row_off + H_c, u_i]
        col_fg = fg_u[row_off : row_off + H_c, u_i]
        col_sh = shadow_gate[row_off : row_off + H_c, u_i]
        col_hg = horiz_gate[row_off : row_off + H_c, u_i]
        bg_col_mat[:, m] = lbg[row_off : row_off + H_c, u_i]

        sig_c = max(0.8, 0.45 * hw_tail)
        sig_f = max(2.0, 1.35 * hw_tail)
        g_c = cv2.GaussianBlur(col_g.reshape(-1, 1), (1, 0), sigmaX=0.0, sigmaY=sig_c).ravel()
        g_f = cv2.GaussianBlur(col_g.reshape(-1, 1), (1, 0), sigmaX=0.0, sigmaY=sig_f).ravel()
        ridge = np.clip(g_f - g_c, 0.0, 255.0) * col_sh * col_hg

        fg_m = cv2.GaussianBlur(col_fg.reshape(-1, 1), (1, 0), sigmaX=0.0, sigmaY=max(0.8, 0.40 * hw_tail)).ravel()
        fg_flank = cv2.GaussianBlur(col_fg.reshape(-1, 1), (1, 0), sigmaX=0.0, sigmaY=max(2.5, 1.6 * hw_tail)).ravel()
        fg_sharp = fg_m + 0.45 * np.clip(fg_m - fg_flank, 0.0, 255.0)

        if session_motion >= 18.0:
            w_r = float(np.clip(1.0 - (s_iod - 1.4) / 3.0, 0.12, 0.90))
            score[:, m] = fg_sharp + w_r * 1.4 * ridge
        else:
            score[:, m] = 0.20 * fg_sharp + 1.85 * ridge

    return score, bg_col_mat


def _solve_cantilever_dp(
    score: np.ndarray,
    hy: float,
    v0: int,
    iod: float,
    u_samples: np.ndarray,
    hx: float,
    anchor_v: Optional[np.ndarray] = None,
    temp_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Global cantilever-constrained elastic-beam DP over M longitudinal slices."""
    H_c, M = score.shape
    vs = np.arange(H_c, dtype=np.float64) + float(v0)
    du = abs(float(u_samples[1] - u_samples[0])) if M > 1 else 10.0

    dp = np.full((M, H_c), -1e12, dtype=np.float64)
    back = np.zeros((M, H_c), dtype=np.int32)

    ok0 = np.abs(vs - hy) <= (0.18 * iod)
    if not np.any(ok0):
        ok0 = np.abs(vs - hy) <= (0.40 * iod)
    dp[0, ok0] = score[ok0, 0].astype(np.float64) - 10.0 * ((vs[ok0] - hy) / max(1.0, 0.16 * iod)) ** 2
    if anchor_v is not None and temp_weights is not None and float(temp_weights[0]) > 0.0:
        dp[0, ok0] -= float(temp_weights[0]) * np.minimum(12.0, ((vs[ok0] - float(anchor_v[0])) / max(1.0, 0.12 * iod)) ** 2)

    max_dv = max(3, int(round(0.55 * du)))
    dvs = np.arange(-max_dv, max_dv + 1, dtype=np.int32)
    slope_pen = 26.0 * (dvs.astype(np.float64) / max(1.0, du)) ** 2

    for m in range(1, M):
        s_iod = max(0.0, (hx - float(u_samples[m])) / iod)
        frac = float(np.clip((s_iod - 1.4) / 7.1, 0.0, 1.0))
        env_m = iod * (0.16 + 1.18 * (frac ** 1.6))
        ok_m = np.abs(vs - hy) <= env_m

        prev_row = dp[m - 1]
        best_val = np.full(H_c, -1e12, dtype=np.float64)
        best_prev = np.zeros(H_c, dtype=np.int32)
        for k_i, dv in enumerate(dvs):
            j_lo = max(0, dv)
            j_hi = min(H_c, H_c + dv)
            if j_hi <= j_lo:
                continue
            cand = prev_row[j_lo - dv : j_hi - dv] - slope_pen[k_i]
            better = cand > best_val[j_lo:j_hi]
            best_val[j_lo:j_hi] = np.where(better, cand, best_val[j_lo:j_hi])
            best_prev[j_lo:j_hi] = np.where(better, np.arange(j_lo - dv, j_hi - dv, dtype=np.int32), best_prev[j_lo:j_hi])

        em = score[:, m].astype(np.float64)
        if anchor_v is not None and temp_weights is not None and float(temp_weights[m]) > 0.0:
            em = em - float(temp_weights[m]) * np.minimum(12.0, ((vs - float(anchor_v[m])) / max(1.0, 0.12 * iod)) ** 2)
        dp[m, ok_m] = best_val[ok_m] + em[ok_m]
        back[m] = best_prev

    path_idx = np.zeros(M, dtype=np.int32)
    path_idx[M - 1] = int(np.argmax(dp[M - 1]))
    for m in range(M - 1, 0, -1):
        path_idx[m - 1] = back[m, path_idx[m]]
    path_v = vs[path_idx]
    if M >= 7:
        win = min(9, M if M % 2 == 1 else M - 1)
        path_v = savgol_filter(path_v, win, 2, mode="interp")
    return path_v


def _shift_invariant_distal_diff(cur_blur: np.ndarray, prev_blur: np.ndarray) -> float:
    """Minimum over +-1 px shifts of p99.7 |cur - prev| so thin distal tail flicks stand out over stage jitter."""
    h, w = cur_blur.shape
    if h < 6 or w < 6:
        return 0.0
    a = cur_blur[1 : h - 1, 1 : w - 1]
    best = np.abs(a - prev_blur[1 : h - 1, 1 : w - 1])
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            d = np.abs(a - prev_blur[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx])
            best = np.minimum(best, d)
    return float(np.percentile(best, 99.7))


def _align_tail_holder_patch(
    raw_canon_frame: np.ndarray,
    calib: SessionCalibration,
    t: int,
    hx: float,
    hy: float,
    iod: float,
) -> Tuple[np.ndarray, float, float]:
    """Warp frame using stage shift plus optional local static-holder sub-alignment during stage flex."""
    ch, cw = calib.canon_h, calib.canon_w
    dx_tot = float(calib.stage_dx_canon[t])
    dy_tot = float(calib.stage_dy_canon[t])
    Mat = np.array([[1.0, 0.0, -dx_tot], [0.0, 1.0, -dy_tot]], dtype=np.float32)
    wfr = cv2.warpAffine(raw_canon_frame, Mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gm = _illumination_match_to_ref(wfr, calib.med_stab, 0, cw, hy, iod)

    # Check outer static holder residual away from central tail corridor
    u0 = max(0, int(round(hx - 9.0 * iod)))
    u1 = min(cw, int(round(hx - 1.3 * iod)))
    v0 = max(0, int(round(hy - 2.3 * iod)))
    v1 = min(ch, int(round(hy + 2.3 * iod)))
    if (u1 - u0) < 32 or (v1 - v0) < 32:
        return gm, dx_tot, dy_tot

    band_hi1 = max(v0, int(round(hy - 1.15 * iod)))
    band_lo2 = min(v1, int(round(hy + 1.15 * iod)))
    outer_res = 0.0
    cnt = 0
    if band_hi1 > v0 + 4:
        outer_res += float(np.mean(np.abs(calib.bg_p92[v0:band_hi1, u0:u1] - gm[v0:band_hi1, u0:u1])))
        cnt += 1
    if v1 > band_lo2 + 4:
        outer_res += float(np.mean(np.abs(calib.bg_p92[band_lo2:v1, u0:u1] - gm[band_lo2:v1, u0:u1])))
        cnt += 1

    if cnt > 0 and (outer_res / float(cnt)) > 10.0:
        ref_p = calib.med_stab[v0:v1, u0:u1].astype(np.float32)
        cur_p = gm[v0:v1, u0:u1].astype(np.float32)
        sig = max(3.5, 0.09 * iod)
        ref_hp = ref_p - cv2.GaussianBlur(ref_p, (0, 0), sig)
        cur_hp = cur_p - cv2.GaussianBlur(cur_p, (0, 0), sig)
        # Mask out central tail corridor so moving tail never biases holder shift
        yc_lo = max(0, int(round(hy - 1.15 * iod)) - v0)
        yc_hi = min(v1 - v0, int(round(hy + 1.15 * iod)) - v0)
        ref_hp[yc_lo:yc_hi, :] = 0.0
        cur_hp[yc_lo:yc_hi, :] = 0.0
        win = cv2.createHanningWindow((u1 - u0, v1 - v0), cv2.CV_32F)
        (sdx, sdy), resp = cv2.phaseCorrelate(ref_hp, cur_hp, win)
        if resp >= 0.08 and abs(sdx) <= 6.0 and abs(sdy) <= 6.0 and math.hypot(sdx, sdy) >= 0.35:
            dx_tot += float(sdx)
            dy_tot += float(sdy)
            Mat2 = np.array([[1.0, 0.0, -dx_tot], [0.0, 1.0, -dy_tot]], dtype=np.float32)
            wfr2 = cv2.warpAffine(raw_canon_frame, Mat2, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            gm = _illumination_match_to_ref(wfr2, calib.med_stab, 0, cw, hy, iod)

    return gm, dx_tot, dy_tot


def _build_isotropic_distal_map(
    gm: np.ndarray,
    bg_p92: np.ndarray,
    hy: float,
    hx: float,
    iod: float,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Build orientation-isotropic distal tail score map & fg_sm in the extended tail ROI."""
    ch, cw = gm.shape
    v0 = max(0, int(round(hy - 2.45 * iod)))
    v1 = min(ch, int(round(hy + 2.45 * iod)))
    u0 = max(0, int(round(hx - 10.3 * iod)))
    u1 = min(cw, int(round(hx + 0.3 * iod)))

    gm_c = gm[v0:v1, u0:u1].astype(np.float32)
    bg_c = bg_p92[v0:v1, u0:u1].astype(np.float32)
    fg = np.clip(bg_c - gm_c, 0.0, 255.0)
    fg_sm = cv2.GaussianBlur(fg, (0, 0), sigmaX=max(1.2, 0.045 * iod))

    k_iso = max(5, int(round(0.28 * iod)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_iso, k_iso))
    bh_iso = cv2.morphologyEx(gm_c, cv2.MORPH_BLACKHAT, ker)
    bh_sm = cv2.GaussianBlur(bh_iso, (0, 0), sigmaX=max(1.0, 0.035 * iod))
    lbg = cv2.GaussianBlur(gm_c, (0, 0), sigmaX=max(8.0, 0.45 * iod))
    sh = np.clip((lbg - 32.0) / 22.0, 0.0, 1.0)

    # Measure outer static-holder striation/flex artifact floor (|v - hy| in [1.45, 2.25]*iod)
    cy_roi = int(round(hy)) - v0
    b_lo1 = max(0, cy_roi - int(round(2.25 * iod)))
    b_hi1 = max(b_lo1, cy_roi - int(round(1.45 * iod)))
    b_lo2 = min(fg_sm.shape[0], cy_roi + int(round(1.45 * iod)))
    b_hi2 = min(fg_sm.shape[0], cy_roi + int(round(2.25 * iod)))
    outer_vals = []
    if b_hi1 > b_lo1 + 2:
        outer_vals.append(fg_sm[b_lo1:b_hi1, :])
    if b_hi2 > b_lo2 + 2:
        outer_vals.append(fg_sm[b_lo2:b_hi2, :])
    outer_p90 = float(np.percentile(np.concatenate([ov.ravel() for ov in outer_vals]), 92)) if outer_vals else 0.0
    # Subtract half of outer stage-flex noise floor & boost isotropic dark-tail ridge during stage shake
    fg_clean = np.clip(fg_sm - 0.55 * max(0.0, outer_p90 - 8.0), 0.0, 255.0)
    w_bh = 0.30 if outer_p90 < 20.0 else 0.85
    dmap = fg_clean + w_bh * bh_sm * sh * np.clip(fg_sm / 12.0, 0.15, 1.0)
    return dmap.astype(np.float32), fg_clean.astype(np.float32), u0, v0


def _sample_bilinear_roi(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray, u0: int, v0: int) -> np.ndarray:
    h, w = arr.shape
    lx = xs - float(u0)
    ly = ys - float(v0)
    inb = (lx >= 1.0) & (lx <= w - 2.0) & (ly >= 1.0) & (ly <= h - 2.0)
    xc = np.clip(lx, 0.0, w - 1.001)
    yc = np.clip(ly, 0.0, h - 1.001)
    ix = xc.astype(np.int32)
    iy = yc.astype(np.int32)
    fx = xc - ix
    fy = yc - iy
    v = (
        (1.0 - fx) * (1.0 - fy) * arr[iy, ix]
        + fx * (1.0 - fy) * arr[iy, ix + 1]
        + (1.0 - fx) * fy * arr[iy + 1, ix]
        + fx * fy * arr[iy + 1, ix + 1]
    )
    return np.where(inb, v, -40.0)


def _solve_distal_arclen_beam(
    dmap_roi: np.ndarray,
    u0_roi: int,
    v0_roi: int,
    start_x: float,
    start_y: float,
    start_ang: float,
    rem_len: float,
    iod: float,
    hy: float,
    ch: int,
    cw: int,
    anchor_arclen: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Global beam-search DP in arclength-angle space (x, y, theta) for arbitrary-angle distal tail flicks."""
    ds = max(3.5, 0.24 * iod)
    K = max(6, int(round(rem_len / ds)))
    ds = rem_len / float(K)

    alphas = np.deg2rad(np.linspace(-26.0, 26.0, 15))
    seg_fracs = np.array([0.35, 0.70, 1.0], dtype=np.float64)
    beam: List[Tuple[float, float, float, float, float, List[float], List[float]]] = [
        (0.0, float(start_x), float(start_y), float(start_ang), 0.0, [float(start_x)], [float(start_y)])
    ]
    max_beam = 64

    v_lo = max(2.0, hy - 2.35 * iod)
    v_hi = min(ch - 3.0, hy + 2.35 * iod)
    u_lo = 2.0
    u_hi = min(cw - 3.0, start_x + 1.5 * iod)

    xy_bin = max(2.5, 0.12 * iod)
    ang_bin = math.radians(10.0)

    for k in range(K):
        s_iod = (anchor_arclen + (k + 0.5) * ds) / iod
        frac = float(np.clip((s_iod - 1.4) / 7.1, 0.0, 1.0))
        flank_off = max(3.0, iod * (0.28 * (1.0 - frac) + 0.11 * frac))

        n_b = len(beam)
        bx = np.array([b[1] for b in beam], dtype=np.float64)[:, None]
        by = np.array([b[2] for b in beam], dtype=np.float64)[:, None]
        ba = np.array([b[3] for b in beam], dtype=np.float64)[:, None]
        bcum = np.array([b[4] for b in beam], dtype=np.float64)[:, None]
        bsc = np.array([b[0] for b in beam], dtype=np.float64)[:, None]

        cand_a = ba + alphas[None, :]
        cand_cum = bcum + alphas[None, :]
        ca = np.cos(cand_a)
        sa = np.sin(cand_a)
        px = -sa
        py = ca

        mx = bx[:, :, None] + (ds * seg_fracs[None, None, :]) * ca[:, :, None]
        my = by[:, :, None] + (ds * seg_fracs[None, None, :]) * sa[:, :, None]
        fpx = mx + flank_off * px[:, :, None]
        fpy = my + flank_off * py[:, :, None]
        fmx = mx - flank_off * px[:, :, None]
        fmy = my - flank_off * py[:, :, None]

        cm = _sample_bilinear_roi(dmap_roi, mx.ravel(), my.ravel(), u0_roi, v0_roi).reshape(n_b, len(alphas), 3).mean(axis=2)
        cfp = _sample_bilinear_roi(dmap_roi, fpx.ravel(), fpy.ravel(), u0_roi, v0_roi).reshape(n_b, len(alphas), 3).mean(axis=2)
        cfm = _sample_bilinear_roi(dmap_roi, fmx.ravel(), fmy.ravel(), u0_roi, v0_roi).reshape(n_b, len(alphas), 3).mean(axis=2)
        c_flank = 0.5 * (np.maximum(cfp, 0.0) + np.maximum(cfm, 0.0))
        step_em = (cm - 0.45 * c_flank) + 0.55 * cm

        nx = mx[:, :, -1]
        ny = my[:, :, -1]
        valid = (
            (nx >= u_lo) & (nx <= u_hi)
            & (ny >= v_lo) & (ny <= v_hi)
            & (np.abs(cand_cum) <= math.radians(125.0))
            & (cm > -20.0)
        )
        # Extra stiffness on the very last 3 tip steps when signal fades so tips extend smoothly
        is_faint_tip = (k >= K - 3) & (cm < 12.0)
        lam_bend = np.where(is_faint_tip, 9.5, 5.5)
        bend_pen = lam_bend * (alphas[None, :] / math.radians(26.0)) ** 2
        tot_sc = np.where(valid, bsc + step_em - bend_pen, -1e12)

        flat_scores = tot_sc.ravel()
        flat_idx = np.argsort(flat_scores)[::-1]
        next_beam = []
        seen_bins = set()
        n_a = len(alphas)
        for fi in flat_idx:
            sc_val = float(flat_scores[fi])
            if sc_val < -1e9:
                break
            bi = int(fi // n_a)
            ai = int(fi % n_a)
            n_x = float(nx[bi, ai])
            n_y = float(ny[bi, ai])
            n_a_rad = wrap_rad_pm_pi(float(cand_a[bi, ai]))
            key = (int(round(n_x / xy_bin)), int(round(n_y / xy_bin)), int(round(n_a_rad / ang_bin)))
            if key in seen_bins:
                continue
            seen_bins.add(key)
            next_beam.append((
                sc_val, n_x, n_y, n_a_rad, float(cand_cum[bi, ai]),
                beam[bi][5] + [n_x], beam[bi][6] + [n_y],
            ))
            if len(next_beam) >= max_beam:
                break
        if not next_beam:
            break
        beam = next_beam

    best = max(beam, key=lambda b: b[0])
    return np.asarray(best[5], dtype=np.float64), np.asarray(best[6], dtype=np.float64)


def _solve_hybrid_active_tail(
    sc_col: np.ndarray,
    dmap_roi: np.ndarray,
    u0_roi: int,
    v0_roi: int,
    u_samples: np.ndarray,
    cal_tail_px: float,
    hy: float,
    v0_cor: int,
    iod: float,
    hx: float,
    ch: int,
    cw: int,
    prox_anchor_v: Optional[np.ndarray] = None,
    prox_temp_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve proximal 42% via cantilever DP + distal ~58% via isotropic arclength-angle beam DP."""
    M = len(u_samples)
    # Split proximal vs distal cleanly at ~48% of tail length so the final ~52% flicks freely
    # while the middle trunk cannot jump 90 deg onto horizontal agarose striations during stage flex
    m_split = max(4, int(round(0.48 * M)))
    v_prox_all = _solve_cantilever_dp(sc_col, hy, v0_cor, iod, u_samples, hx, anchor_v=prox_anchor_v, temp_weights=prox_temp_weights)
    px_prox = u_samples[: m_split + 1]
    py_prox = v_prox_all[: m_split + 1]
    prox_arclen = float(np.hypot(np.diff(px_prox), np.diff(py_prox)).sum())
    t_idx_prev = max(0, len(px_prox) - 3)
    start_ang = math.atan2(py_prox[-1] - py_prox[t_idx_prev], px_prox[-1] - px_prox[t_idx_prev])

    rem_len = max(1.0 * iod, cal_tail_px - prox_arclen)
    dx_arr, dy_arr = _solve_distal_arclen_beam(
        dmap_roi, u0_roi, v0_roi, float(px_prox[-1]), float(py_prox[-1]),
        start_ang, rem_len, iod, hy, ch, cw, prox_arclen,
    )
    full_x = np.r_[px_prox[:-1], dx_arr]
    full_y = np.r_[py_prox[:-1], dy_arr]
    if len(full_x) >= 7:
        full_x = savgol_filter(full_x, 5, 2, mode="interp")
        full_y = savgol_filter(full_y, 5, 2, mode="interp")
    return full_x, full_y


def _calibrate_visible_tail_extent(
    arr_canon: np.ndarray,
    calib: SessionCalibration,
    v0: int,
    v1: int,
) -> Tuple[np.ndarray, float]:
    """Calibrate constant visible tail span u_samples and target arclength L_tail_px across sampled frames."""
    ch, cw = calib.canon_h, calib.canon_w
    hx, hy, iod = calib.head_x_c, calib.head_y_c, calib.iod_px
    valid_idx = np.where(~calib.is_flash)[0]
    samp = valid_idx[np.linspace(0, len(valid_idx) - 1, min(40, len(valid_idx)), dtype=int)]

    u_start = hx - 1.40 * iod
    u_max = max(6.0, u_start - 8.6 * iod)
    step_u = max(3.0, 0.22 * iod)
    n_probe = max(16, int(round((u_start - u_max) / step_u)))
    u_probe = np.linspace(u_start, u_max, n_probe)

    path_sc = np.zeros((len(samp), n_probe), dtype=np.float32)
    path_bg = np.zeros((len(samp), n_probe), dtype=np.float32)
    arclens: List[float] = []

    for fi, t in enumerate(samp):
        M = np.array([[1.0, 0.0, -calib.stage_dx_canon[t]], [0.0, 1.0, -calib.stage_dy_canon[t]]], dtype=np.float32)
        wfr = cv2.warpAffine(arr_canon[t], M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gm = _illumination_match_to_ref(wfr, calib.med_stab, 0, cw, hy, iod)
        sc_m, bg_m = _compute_tapered_tail_score(gm, calib.bg_p92, hx, hy, iod, calib.session_tail_motion, u_probe, v0, v1)
        pv = _solve_cantilever_dp(sc_m, hy, v0, iod, u_probe, hx)
        vi = np.clip(np.round(pv - v0).astype(int), 0, (v1 - v0) - 1)
        path_sc[fi] = sc_m[vi, np.arange(n_probe)]
        path_bg[fi] = bg_m[vi, np.arange(n_probe)]

    p80_sc = np.percentile(path_sc, 80, axis=0)
    p50_bg = np.median(path_bg, axis=0)

    if calib.session_tail_motion >= 18.0:
        good = np.where((p80_sc >= 5.5) & (p50_bg >= 32.0))[0]
        m_end = int(good[-1]) if len(good) > 0 else n_probe - 1
        m_end = max(m_end, min(n_probe - 1, int(round(0.75 * n_probe))))
    else:
        m_end = 0
        for m in range(n_probe):
            if p50_bg[m] < 45.0 or (m >= 6 and p80_sc[m] < 4.5):
                break
            m_end = m
        m_end = max(m_end, min(n_probe - 1, int(round(2.4 * iod / step_u))))

    u_end = float(u_probe[m_end])
    n_final = max(16, int(round((u_start - u_end) / step_u)))
    u_samples = np.linspace(u_start, u_end, n_final)

    for fi, t in enumerate(samp[:16]):
        M = np.array([[1.0, 0.0, -calib.stage_dx_canon[t]], [0.0, 1.0, -calib.stage_dy_canon[t]]], dtype=np.float32)
        wfr = cv2.warpAffine(arr_canon[t], M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gm = _illumination_match_to_ref(wfr, calib.med_stab, 0, cw, hy, iod)
        sc_m, _ = _compute_tapered_tail_score(gm, calib.bg_p92, hx, hy, iod, calib.session_tail_motion, u_samples, v0, v1)
        pv = _solve_cantilever_dp(sc_m, hy, v0, iod, u_samples, hx)
        arclens.append(float(np.hypot(np.diff(u_samples), np.diff(pv)).sum()))

    cal_tail_px = float(np.clip(np.median(arclens) if arclens else (u_start - u_end), 2.2 * iod, 9.0 * iod))
    print(f"[Calib-Tail] {calib.video_path.name}: cal_tail_px={cal_tail_px:.1f}px ({cal_tail_px / iod:.2f} IOD), slices={n_final}, motion={calib.session_tail_motion:.1f}")
    return u_samples, cal_tail_px


def track_tail(
    arr_canon: np.ndarray,
    calib: SessionCalibration,
) -> Dict[str, np.ndarray]:
    """Motion-gated hybrid tracker: pooled quiet plateaus + distal arclength beam DP for full flick capture."""
    n = calib.n_frames
    ch, cw = calib.canon_h, calib.canon_w
    hx, hy, iod = calib.head_x_c, calib.head_y_c, calib.iod_px
    low_motion = calib.session_tail_motion < 18.0

    half_cor = int(round(1.48 * iod))
    v0 = max(0, int(round(hy)) - half_cor)
    v1 = min(ch, int(round(hy)) + half_cor + 1)
    H_c = v1 - v0

    u_samples, cal_tail_px = _calibrate_visible_tail_extent(arr_canon, calib, v0, v1)
    M = len(u_samples)
    # Split proximal vs distal cleanly at ~48% of tail length so the final ~52% flicks freely
    # while the middle trunk cannot jump 90 deg onto horizontal agarose striations during stage flex
    m_split = max(4, int(round(0.48 * M)))

    # Extended distal ROI for shift-invariant pixel motion & off-plateau flick detection
    # Keep dv inside +-1.38*iod (channel interior) so outer wall bubbles/striations don't trigger false active frames!
    du_0 = max(0, int(round(hx - 10.0 * iod)))
    du_1 = min(cw, int(round(hx - 4.2 * iod)))
    dv_0 = max(0, int(round(hy - 1.38 * iod)))
    dv_1 = min(ch, int(round(hy + 1.38 * iod)))

    # Pass 1: Local holder sub-alignment, score maps, distal shift-invariant motion, & proximal baseline DP
    scores_all = np.zeros((n, H_c, M), dtype=np.float32)
    v_raw = np.full((n, M), np.nan, dtype=np.float64)
    eff_dx = calib.stage_dx_canon.copy()
    eff_dy = calib.stage_dy_canon.copy()
    e_dist_inv = np.zeros(n, dtype=np.float64)
    prev_dist_blur: Optional[np.ndarray] = None

    for t in range(n):
        if calib.is_flash[t]:
            prev_dist_blur = None
            continue
        gm, dx_t, dy_t = _align_tail_holder_patch(arr_canon[t], calib, t, hx, hy, iod)
        eff_dx[t] = dx_t
        eff_dy[t] = dy_t

        dist_blur = cv2.GaussianBlur(gm[dv_0:dv_1, du_0:du_1].astype(np.float32), (5, 5), 0)
        if prev_dist_blur is not None:
            e_dist_inv[t] = _shift_invariant_distal_diff(dist_blur, prev_dist_blur)
        prev_dist_blur = dist_blur

        sc_m, _ = _compute_tapered_tail_score(gm, calib.bg_p92, hx, hy, iod, calib.session_tail_motion, u_samples, v0, v1)
        scores_all[t] = sc_m
        v_raw[t] = _solve_cantilever_dp(sc_m, hy, v0, iod, u_samples, hx)

    valid_nf = ~calib.is_flash
    e_valid = e_dist_inv[valid_nf]
    med_e = float(np.median(e_valid)) if len(e_valid) else 0.0
    mad_e = float(np.median(np.abs(e_valid - med_e))) if len(e_valid) else 0.0
    thr_pix = max(7.5, med_e + 4.5 * mad_e)

    tip_disp_step = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        if valid_nf[t] and valid_nf[t - 1]:
            tip_disp_step[t] = abs(float(np.mean(v_raw[t, -3:]) - np.mean(v_raw[t - 1, -3:]))) / iod

    if low_motion:
        raw_active = valid_nf & (e_dist_inv > max(15.0, thr_pix * 1.5)) & (tip_disp_step > 0.14)
    else:
        raw_active = valid_nf & ((e_dist_inv > thr_pix) | (tip_disp_step > 0.055))

    active = raw_active.copy()
    for t in range(1, n - 1):
        if valid_nf[t] and (raw_active[t - 1] or raw_active[t + 1]):
            active[t] = True

    # For active-tail sessions, verify quiet-plateau frames don't hide a stationary-or-slow distal flick
    # by checking off-track distal fg_sm against the initial plateau curve!
    if not low_motion:
        quiet_init = valid_nf & (~active)
        q_edges0 = np.diff(np.r_[False, quiet_init, False].astype(int))
        for qa, qb in zip(np.where(q_edges0 == 1)[0], np.where(q_edges0 == -1)[0] - 1):
            qa_i, qb_i = int(qa), int(qb)
            if (qb_i - qa_i + 1) < 3:
                active[qa_i : qb_i + 1] = True
                continue
            pos = qa_i
            while pos <= qb_i:
                c_end = min(qb_i, pos + 59)
                if (qb_i - c_end) < 3:
                    c_end = qb_i
                pooled_sc = np.median(scores_all[pos : c_end + 1], axis=0)
                v_plat = _solve_cantilever_dp(pooled_sc, hy, v0, iod, u_samples, hx)
                pts_plat = np.stack([u_samples - du_0, v_plat - dv_0], axis=1).astype(np.int32)
                off_mask = np.ones((dv_1 - dv_0, du_1 - du_0), dtype=np.float32)
                cv2.polylines(off_mask, [pts_plat], False, 0.0, thickness=max(10, int(round(0.76 * iod))))
                for t in range(pos, c_end + 1):
                    Mat = np.array([[1.0, 0.0, -eff_dx[t]], [0.0, 1.0, -eff_dy[t]]], dtype=np.float32)
                    wfr = cv2.warpAffine(arr_canon[t], Mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    gm = _illumination_match_to_ref(wfr, calib.med_stab, 0, cw, hy, iod)
                    _, fg_clean_roi, u0_f, v0_f = _build_isotropic_distal_map(gm, calib.bg_p92, hy, hx, iod)
                    sub_fg = fg_clean_roi[dv_0 - v0_f : dv_1 - v0_f, du_0 - u0_f : du_1 - u0_f]
                    if sub_fg.shape == off_mask.shape and float(np.percentile(sub_fg * off_mask, 99.7)) > 24.0:
                        for dt_w in (-1, 0, 1):
                            if 0 <= t + dt_w < n and valid_nf[t + dt_w]:
                                active[t + dt_w] = True
                pos = c_end + 1

    # Pass 2: Solve final polylines (quiet plateaus pooled; active frames via hybrid proximal DP + distal beam DP)
    poly_x: List[Optional[np.ndarray]] = [None] * n
    poly_y: List[Optional[np.ndarray]] = [None] * n
    prox_settled = np.full((n, M), np.nan, dtype=np.float64)
    settled = np.zeros(n, dtype=bool)

    quiet = valid_nf & (~active)
    q_edges = np.diff(np.r_[False, quiet, False].astype(int))
    for qa, qb in zip(np.where(q_edges == 1)[0], np.where(q_edges == -1)[0] - 1):
        qa_i, qb_i = int(qa), int(qb)
        if (qb_i - qa_i + 1) < 3:
            active[qa_i : qb_i + 1] = True
            continue
        pos = qa_i
        while pos <= qb_i:
            c_end = min(qb_i, pos + 59)
            if (qb_i - c_end) < 3:
                c_end = qb_i
            pooled_sc = np.median(scores_all[pos : c_end + 1], axis=0)
            if low_motion:
                v_plat = _solve_cantilever_dp(pooled_sc, hy, v0, iod, u_samples, hx)
                px_p, py_p = u_samples.copy(), v_plat
            else:
                # Build median illumination-matched crop across the plateau for consistent distal beam refinement
                samp_p = np.linspace(pos, c_end, min(15, c_end - pos + 1), dtype=int)
                dmaps = []
                for tp in samp_p:
                    Mat = np.array([[1.0, 0.0, -eff_dx[tp]], [0.0, 1.0, -eff_dy[tp]]], dtype=np.float32)
                    wfr = cv2.warpAffine(arr_canon[tp], Mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    gm = _illumination_match_to_ref(wfr, calib.med_stab, 0, cw, hy, iod)
                    dm, _, u0_r, v0_r = _build_isotropic_distal_map(gm, calib.bg_p92, hy, hx, iod)
                    dmaps.append(dm)
                dmap_med = np.median(np.stack(dmaps, axis=0), axis=0).astype(np.float32)
                px_p, py_p = _solve_hybrid_active_tail(
                    pooled_sc, dmap_med, u0_r, v0_r, u_samples, cal_tail_px, hy, v0, iod, hx, ch, cw,
                )
            v_plat_prox = _solve_cantilever_dp(pooled_sc, hy, v0, iod, u_samples, hx)
            for t in range(pos, c_end + 1):
                poly_x[t] = px_p
                poly_y[t] = py_p
                prox_settled[t] = v_plat_prox
                settled[t] = True
            pos = c_end + 1

    # Pass 2B: Solve every active frame with proximal stability + unconstrained distal arclength beam DP
    settled_idx = np.where(settled)[0]
    tw_prox = np.zeros(M, dtype=np.float64)
    tw_prox[: m_split + 2] = 6.0  # Keep embedded anterior trunk steady, zero pull on distal flick!

    for t in np.where(active)[0]:
        v_ref = None
        if len(settled_idx) > 0:
            pos_r = int(np.searchsorted(settled_idx, t))
            t_pre = int(settled_idx[pos_r - 1]) if pos_r > 0 else None
            t_nxt = int(settled_idx[pos_r]) if pos_r < len(settled_idx) else None
            if t_pre is not None and t_nxt is not None and (t_nxt - t_pre) <= 16:
                a_t = float(t - t_pre) / float(t_nxt - t_pre)
                v_ref = (1.0 - a_t) * prox_settled[t_pre] + a_t * prox_settled[t_nxt]
            elif t_pre is not None:
                v_ref = prox_settled[t_pre]
            elif t_nxt is not None:
                v_ref = prox_settled[t_nxt]

        if low_motion:
            v_act = _solve_cantilever_dp(scores_all[t], hy, v0, iod, u_samples, hx, anchor_v=v_ref, temp_weights=(tw_prox if v_ref is not None else None))
            poly_x[t] = u_samples.copy()
            poly_y[t] = v_act
        else:
            Mat = np.array([[1.0, 0.0, -eff_dx[t]], [0.0, 1.0, -eff_dy[t]]], dtype=np.float32)
            wfr = cv2.warpAffine(arr_canon[t], Mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            gm = _illumination_match_to_ref(wfr, calib.med_stab, 0, cw, hy, iod)
            dmap_roi, _, u0_r, v0_r = _build_isotropic_distal_map(gm, calib.bg_p92, hy, hx, iod)
            px_a, py_a = _solve_hybrid_active_tail(
                scores_all[t], dmap_roi, u0_r, v0_r, u_samples, cal_tail_px, hy, v0, iod, hx, ch, cw,
                prox_anchor_v=v_ref, prox_temp_weights=(tw_prox if v_ref is not None else None),
            )
            poly_x[t] = px_a
            poly_y[t] = py_a

    # Resample constant-arclength 9 keypoints & compute kinematics
    tail_x_c = np.full((n, N_TAIL_PTS), np.nan, dtype=np.float64)
    tail_y_c = np.full((n, N_TAIL_PTS), np.nan, dtype=np.float64)
    tail_len_px = np.full(n, np.nan, dtype=np.float64)
    tail_tip_ang_deg = np.full(n, np.nan, dtype=np.float64)
    tail_bend_sum_deg = np.full(n, np.nan, dtype=np.float64)
    tail_tip_disp_iod = np.full(n, np.nan, dtype=np.float64)
    tail_mean_curv = np.full(n, np.nan, dtype=np.float64)
    tail_max_curv = np.full(n, np.nan, dtype=np.float64)

    post_axis_world_deg = math.degrees(-calib.head_angle_canon_rad) + 180.0
    bx = -math.cos(calib.head_angle_canon_rad)
    by = -math.sin(calib.head_angle_canon_rad)
    lx_u, ly_u = by, -bx

    for t in range(n):
        if calib.is_flash[t] or poly_x[t] is None or poly_y[t] is None:
            continue
        kx, ky, alen = _resample_polyline_arclen(poly_x[t], poly_y[t], N_TAIL_PTS, target_len=cal_tail_px)
        if alen < TAIL_PARTIAL_IOD_THR * iod:
            continue

        tail_x_c[t] = kx + eff_dx[t]
        tail_y_c[t] = ky + eff_dy[t]
        tail_len_px[t] = alen

        dx_tip = kx[-1] - kx[0]
        dy_tip = ky[-1] - ky[0]
        tip_world_deg = math.degrees(math.atan2(-dy_tip, dx_tip))
        tail_tip_ang_deg[t] = float(wrap_deg_pm180(tip_world_deg - post_axis_world_deg))
        tail_tip_disp_iod[t] = float((dx_tip * lx_u + dy_tip * ly_u) / iod)

        segs_dx = np.diff(kx)
        segs_dy = np.diff(ky)
        seg_angs = np.arctan2(-segs_dy, segs_dx)
        d_angs = np.array([wrap_rad_pm_pi(float(seg_angs[i + 1] - seg_angs[i])) for i in range(len(seg_angs) - 1)])
        seg_ds_iod = float(alen / ((N_TAIL_PTS - 1) * iod))
        tail_bend_sum_deg[t] = float(np.degrees(np.sum(d_angs)))
        curvs = np.abs(d_angs) / max(1e-4, seg_ds_iod)
        tail_mean_curv[t] = float(np.mean(curvs))
        tail_max_curv[t] = float(np.max(curvs))

    return {
        "tail_x_c": tail_x_c,
        "tail_y_c": tail_y_c,
        "tail_len_px": tail_len_px,
        "tail_tip_ang_deg": tail_tip_ang_deg,
        "tail_bend_sum_deg": tail_bend_sum_deg,
        "tail_tip_disp_iod": tail_tip_disp_iod,
        "tail_mean_curv": tail_mean_curv,
        "tail_max_curv": tail_max_curv,
    }


# ---------------------------------------------------------------------------
# End-to-End Session Calibration, DataFrame Assembly, QC & Video Rendering
# ---------------------------------------------------------------------------
def calibrate_session(video_path: Path, cache_dir: Path, save_overlay: bool = True) -> Tuple[SessionCalibration, np.ndarray]:
    width, height, fps, n_frames, is_mono, arr_raw, is_flash, _ = _detect_flashes_and_read_frames(video_path)
    stim_epoch = _assign_stim_epochs(is_flash)

    valid_idx = np.where(~is_flash)[0]
    samp = valid_idx[np.linspace(0, len(valid_idx) - 1, min(40, len(valid_idx)), dtype=int)]
    med_raw = np.median(arr_raw[samp], axis=0).astype(np.float32)
    k_rot = _determine_cardinal_orientation(med_raw)

    if k_rot == 0:
        arr_canon = arr_raw
    else:
        arr_canon = np.stack([rotate_image_cardinal(arr_raw[i], k_rot) for i in range(n_frames)], axis=0)
    canon_h, canon_w = arr_canon.shape[1], arr_canon.shape[2]

    stage_dx, stage_dy, med_stab = _compute_rigid_stabilization(arr_canon, is_flash)
    head_x_c, head_y_c, head_ang_c, iod_px, left_eye, right_eye, _ = calibrate_head_and_eyes(med_stab)
    bg_p92, session_motion = _compute_tail_corridor_and_bg(
        arr_canon, is_flash, stage_dx, stage_dy, med_stab, head_x_c, head_y_c, iod_px
    )

    calib = SessionCalibration(
        video_path=video_path,
        width=width,
        height=height,
        fps=fps,
        n_frames=n_frames,
        is_mono=is_mono,
        k_rot=k_rot,
        canon_w=canon_w,
        canon_h=canon_h,
        is_flash=is_flash,
        stim_epoch=stim_epoch,
        stage_dx_canon=stage_dx,
        stage_dy_canon=stage_dy,
        med_stab=med_stab,
        bg_p92=bg_p92,
        head_x_c=head_x_c,
        head_y_c=head_y_c,
        head_angle_canon_rad=head_ang_c,
        iod_px=iod_px,
        left_eye=left_eye,
        right_eye=right_eye,
        session_tail_motion=session_motion,
    )

    if save_overlay:
        save_cal_overlay(calib, cache_dir / f"{video_path.stem}_cal_overlay.png")

    return calib, arr_canon


def save_cal_overlay(calib: SessionCalibration, out_path: Path) -> None:
    """Save _cal_overlay.png showing calibrated head/eyes/IOD/tail corridor and motion heatmap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top_vis = cv2.cvtColor(np.clip(calib.med_stab, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Tail corridor
    u0 = max(0, int(round(calib.head_x_c - 9.3 * calib.iod_px)))
    u1 = min(calib.canon_w - 1, int(round(calib.head_x_c - 1.45 * calib.iod_px)))
    v0 = max(0, int(round(calib.head_y_c - 1.45 * calib.iod_px)))
    v1 = min(calib.canon_h - 1, int(round(calib.head_y_c + 1.45 * calib.iod_px)))
    cv2.rectangle(top_vis, (u0, v0), (u1, v1), (80, 180, 255), 1, cv2.LINE_AA)

    # Head axis & IOD line
    hx, hy = int(round(calib.head_x_c)), int(round(calib.head_y_c))
    ax_end = (int(round(calib.head_x_c + 1.1 * calib.iod_px * math.cos(calib.head_angle_canon_rad))),
              int(round(calib.head_y_c + 1.1 * calib.iod_px * math.sin(calib.head_angle_canon_rad))))
    cv2.arrowedLine(top_vis, (hx, hy), ax_end, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
    cv2.line(top_vis,
             (int(round(calib.left_eye.cx)), int(round(calib.left_eye.cy))),
             (int(round(calib.right_eye.cx)), int(round(calib.right_eye.cy))),
             (0, 255, 0), 1, cv2.LINE_AA)

    for em, col in ((calib.left_eye, (255, 255, 0)), (calib.right_eye, (255, 0, 255))):
        cv2.ellipse(
            top_vis,
            (int(round(em.cx)), int(round(em.cy))),
            (int(round(em.semi_major)), int(round(em.semi_minor))),
            math.degrees(em.theta0_img_rad),
            0, 360, col, 2, cv2.LINE_AA,
        )
        cv2.circle(top_vis, (int(round(em.cx)), int(round(em.cy))), 3, col, -1, cv2.LINE_AA)

    # Zoomed head inset pasted onto top-right corner of top_vis? Even better: side-by-side in matplotlib!
    motion = np.clip(calib.bg_p92 - calib.med_stab, 0.0, 255.0)
    m_norm = np.clip(motion / max(20.0, float(np.percentile(motion, 99.6))) * 255.0, 0, 255).astype(np.uint8)
    bot_vis = cv2.applyColorMap(m_norm, cv2.COLORMAP_INFERNO)

    hr = max(32, int(round(1.4 * calib.iod_px)))
    x0 = max(0, int(round(calib.head_x_c)) - hr)
    x1 = min(calib.canon_w, int(round(calib.head_x_c)) + hr)
    y0 = max(0, int(round(calib.head_y_c)) - hr)
    y1 = min(calib.canon_h, int(round(calib.head_y_c)) + hr)
    zoom_crop = cv2.cvtColor(top_vis[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.0], height_ratios=[1.0, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(top_vis, cv2.COLOR_BGR2RGB))
    ax1.set_title(
        f"{calib.video_path.name} ({calib.width}x{calib.height}, {calib.fps:.1f}fps, rot90={calib.k_rot}) | "
        f"IOD={calib.iod_px:.1f}px, flashes={int(calib.is_flash.sum())}"
    )
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.imshow(cv2.cvtColor(bot_vis, cv2.COLOR_BGR2RGB))
    ax2.set_title(f"Illumination-matched motion heatmap (bg_p92 - med_stab, tail_motion={calib.session_tail_motion:.1f})")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[:, 1])
    ax3.imshow(zoom_crop)
    ax3.set_title(
        f"Head/Eye Calibration\n"
        f"L: a={calib.left_eye.semi_major:.1f} b={calib.left_eye.semi_minor:.1f}\n"
        f"R: a={calib.right_eye.semi_major:.1f} b={calib.right_eye.semi_minor:.1f}"
    )
    ax3.axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=135)
    plt.close(fig)


def build_final_dataframe(calib: SessionCalibration, eye_tr: Dict[str, np.ndarray], tail_tr: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Assemble full-session CSV dataframe mapped back to raw unstabilized image pixel coordinates."""
    n = calib.n_frames
    w, h, k_rot = calib.width, calib.height, calib.k_rot

    def _to_raw(u_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_out, y_out = canon_to_img_xy(u_arr, v_arr, w, h, k_rot)
        return np.asarray(x_out, dtype=np.float64), np.asarray(y_out, dtype=np.float64)

    # Head center in raw image pixels
    hx_c = calib.head_x_c + calib.stage_dx_canon + eye_tr["hdx_c"]
    hy_c = calib.head_y_c + calib.stage_dy_canon + eye_tr["hdy_c"]
    hx_c[calib.is_flash] = np.nan
    hy_c[calib.is_flash] = np.nan
    hx_raw, hy_raw = _to_raw(hx_c, hy_c)

    # Stage shift vector in raw image coordinates (origin shift only)
    st_dx_raw, st_dy_raw = _to_raw(calib.stage_dx_canon, calib.stage_dy_canon)
    o_x0, o_y0 = canon_to_img_xy(0.0, 0.0, w, h, k_rot)
    stage_dx_img = st_dx_raw - float(o_x0)
    stage_dy_img = st_dy_raw - float(o_y0)

    head_ang_world_deg = float(wrap_deg_pm180(math.degrees(-calib.head_angle_canon_rad) + 90.0 * k_rot))

    l_cx_r, l_cy_r = _to_raw(eye_tr["l_cx_c"], eye_tr["l_cy_c"])
    l_ax_r, l_ay_r = _to_raw(eye_tr["l_ax_c"], eye_tr["l_ay_c"])
    l_px_r, l_py_r = _to_raw(eye_tr["l_px_c"], eye_tr["l_py_c"])

    r_cx_r, r_cy_r = _to_raw(eye_tr["r_cx_c"], eye_tr["r_cy_c"])
    r_ax_r, r_ay_r = _to_raw(eye_tr["r_ax_c"], eye_tr["r_ay_c"])
    r_px_r, r_py_r = _to_raw(eye_tr["r_px_c"], eye_tr["r_py_c"])

    conj_deg = 0.5 * (eye_tr["l_rel_deg"] + eye_tr["r_rel_deg"])
    # Vergence: positive = eyes rotating nasally (left eye CW -> negative, right eye CCW -> positive)
    verg_deg = eye_tr["r_rel_deg"] - eye_tr["l_rel_deg"]

    tail_len_px = tail_tr["tail_len_px"]
    tail_len_iod = tail_len_px / calib.iod_px

    eye_state: List[str] = []
    tail_state: List[str] = []
    comb_state: List[str] = []

    for t in range(n):
        if calib.is_flash[t]:
            es = "flash"
            ts = "flash"
            cs = "flash"
        else:
            if eye_tr["eye_occ"][t] or not np.isfinite(eye_tr["l_rel_deg"][t]):
                es = "occluded"
            elif min(float(eye_tr["l_corr"][t]), float(eye_tr["r_corr"][t])) < EYE_LOW_CONF_CORR_THR:
                es = "low_conf"
            else:
                es = "visible"

            tl_iod = float(tail_len_iod[t]) if np.isfinite(tail_len_iod[t]) else 0.0
            if not np.isfinite(tail_len_iod[t]) or tl_iod < TAIL_PARTIAL_IOD_THR:
                ts = "occluded"
            elif tl_iod < TAIL_FULL_IOD_THR:
                ts = "partial"
            else:
                ts = "visible"

            if es == "occluded" or ts == "occluded":
                cs = "occluded"
            elif es == "low_conf" or ts == "partial":
                cs = "partial"
            else:
                cs = "visible"
        eye_state.append(es)
        tail_state.append(ts)
        comb_state.append(cs)

    data: Dict[str, Any] = {
        "frame": np.arange(n, dtype=np.int32),
        "time_s": np.arange(n, dtype=np.float64) / calib.fps,
        "sync_flash": np.where(calib.is_flash, "ON", "OFF"),
        "stim_epoch": calib.stim_epoch,
        "stage_dx_px": stage_dx_img,
        "stage_dy_px": stage_dy_img,
        "iod_px": np.full(n, calib.iod_px, dtype=np.float64),
        "head_x_px": hx_raw,
        "head_y_px": hy_raw,
        "head_angle_deg": np.where(calib.is_flash, np.nan, head_ang_world_deg),
        "left_eye_x_px": l_cx_r,
        "left_eye_y_px": l_cy_r,
        "left_eye_ant_x_px": l_ax_r,
        "left_eye_ant_y_px": l_ay_r,
        "left_eye_post_x_px": l_px_r,
        "left_eye_post_y_px": l_py_r,
        "left_eye_semi_major_px": np.where(calib.is_flash, np.nan, calib.left_eye.semi_major),
        "left_eye_semi_minor_px": np.where(calib.is_flash, np.nan, calib.left_eye.semi_minor),
        "left_eye_angle_deg": eye_tr["l_ang_deg"],
        "left_eye_rel_deg": eye_tr["l_rel_deg"],
        "left_eye_vel_deg_s": eye_tr["l_vel_deg_s"],
        "left_eye_corr": np.where(calib.is_flash, np.nan, eye_tr["l_corr"]),
        "right_eye_x_px": r_cx_r,
        "right_eye_y_px": r_cy_r,
        "right_eye_ant_x_px": r_ax_r,
        "right_eye_ant_y_px": r_ay_r,
        "right_eye_post_x_px": r_px_r,
        "right_eye_post_y_px": r_py_r,
        "right_eye_semi_major_px": np.where(calib.is_flash, np.nan, calib.right_eye.semi_major),
        "right_eye_semi_minor_px": np.where(calib.is_flash, np.nan, calib.right_eye.semi_minor),
        "right_eye_angle_deg": eye_tr["r_ang_deg"],
        "right_eye_rel_deg": eye_tr["r_rel_deg"],
        "right_eye_vel_deg_s": eye_tr["r_vel_deg_s"],
        "right_eye_corr": np.where(calib.is_flash, np.nan, eye_tr["r_corr"]),
        "conjugate_eye_angle_deg": conj_deg,
        "eye_vergence_deg": verg_deg,
    }

    for k in range(N_TAIL_PTS):
        tx_r, ty_r = _to_raw(tail_tr["tail_x_c"][:, k], tail_tr["tail_y_c"][:, k])
        data[f"tail_{k}_x_px"] = tx_r
        data[f"tail_{k}_y_px"] = ty_r

    data["tail_length_px"] = tail_len_px
    data["tail_length_iod"] = tail_len_iod
    data["tail_tip_angle_deg"] = tail_tr["tail_tip_ang_deg"]
    data["tail_bend_sum_deg"] = tail_tr["tail_bend_sum_deg"]
    data["tail_tip_disp_iod"] = tail_tr["tail_tip_disp_iod"]
    data["tail_mean_curvature_rad_iod"] = tail_tr["tail_mean_curv"]
    data["tail_max_curvature_rad_iod"] = tail_tr["tail_max_curv"]
    data["eye_tracking_state"] = eye_state
    data["tail_tracking_state"] = tail_state
    data["tracking_state"] = comb_state

    return pd.DataFrame(data)


def _draw_frame_overlays(
    raw_bgr: np.ndarray,
    row: pd.Series,
    k_rot: int,
    iod_px: float,
    panel_h: int = 540,
) -> np.ndarray:
    """Render side-by-side verification panel (full frame left, zoomed head/eyes right) + bottom HUD."""
    h_img, w_img = raw_bgr.shape[:2]
    vis_full = raw_bgr.copy()
    is_fl = str(row["sync_flash"]) == "ON"

    # Tail color gradient (green -> yellow -> orange -> red)
    tail_cols = [
        (0, 230, 120), (0, 240, 180), (0, 245, 235), (0, 220, 255), (0, 185, 255),
        (0, 145, 255), (0, 100, 255), (40, 60, 255), (80, 30, 255),
    ]

    if not is_fl:
        # Draw tail midline & 9 keypoints
        t_pts: List[Tuple[int, int]] = []
        for k in range(N_TAIL_PTS):
            tx, ty = row[f"tail_{k}_x_px"], row[f"tail_{k}_y_px"]
            if np.isfinite(tx) and np.isfinite(ty):
                t_pts.append((int(round(tx)), int(round(ty))))
        if len(t_pts) >= 2:
            line_col = (0, 185, 255) if str(row["tail_tracking_state"]) == "partial" else (0, 240, 200)
            for i in range(len(t_pts) - 1):
                if str(row["tail_tracking_state"]) != "partial" or (i % 2 == 0):
                    cv2.line(vis_full, t_pts[i], t_pts[i + 1], line_col, 2, cv2.LINE_AA)
            for k, pt in enumerate(t_pts):
                cv2.circle(vis_full, pt, max(3, int(round(0.055 * iod_px))), tail_cols[k], -1, cv2.LINE_AA)

        # Head arrow & zoom ROI box
        hx, hy = row["head_x_px"], row["head_y_px"]
        if np.isfinite(hx) and np.isfinite(hy):
            hang = math.radians(-float(row["head_angle_deg"]))
            h_end = (int(round(hx + 1.15 * iod_px * math.cos(hang))), int(round(hy + 1.15 * iod_px * math.sin(hang))))
            cv2.arrowedLine(vis_full, (int(round(hx)), int(round(hy))), h_end, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)

    # Create high-mag head/eye zoom panel BEFORE full-frame box clutter
    zoom_sz = panel_h
    if np.isfinite(row["head_x_px"]) and np.isfinite(row["head_y_px"]):
        zcx, zcy = float(row["head_x_px"]), float(row["head_y_px"])
    else:
        zcx, zcy = w_img * 0.5, h_img * 0.5
    crop_r = max(40.0, 1.45 * iod_px)
    crop_d = int(round(2.0 * crop_r))
    patch = cv2.getRectSubPix(raw_bgr, (crop_d, crop_d), (zcx, zcy))
    zoom = cv2.resize(patch, (zoom_sz, zoom_sz), interpolation=cv2.INTER_CUBIC)
    z_scale = float(zoom_sz) / float(crop_d)

    def _to_zoom(px: float, py: float) -> Tuple[int, int]:
        zx = (px - (zcx - crop_r)) * z_scale
        zy = (py - (zcy - crop_r)) * z_scale
        return int(round(zx)), int(round(zy))

    if not is_fl:
        for prefix, col, lat_sign, lbl in (
            ("left_eye", (255, 255, 0), -1.0, "L"),
            ("right_eye", (255, 0, 255), +1.0, "R"),
        ):
            ex, ey = row[f"{prefix}_x_px"], row[f"{prefix}_y_px"]
            ax, ay = row[f"{prefix}_ant_x_px"], row[f"{prefix}_ant_y_px"]
            px_p, py_p = row[f"{prefix}_post_x_px"], row[f"{prefix}_post_y_px"]
            smaj, smin = row[f"{prefix}_semi_major_px"], row[f"{prefix}_semi_minor_px"]
            if np.isfinite(ex) and np.isfinite(ax) and np.isfinite(px_p):
                z_c = _to_zoom(float(ex), float(ey))
                z_a = _to_zoom(float(ax), float(ay))
                z_p = _to_zoom(float(px_p), float(py_p))
                ang_img_deg = math.degrees(math.atan2(float(ay) - float(ey), float(ax) - float(ex)))
                # Draw ellipse + major axis + anterior (filled) & posterior (open) poles on zoom
                cv2.ellipse(
                    zoom, z_c,
                    (max(4, int(round(float(smaj) * z_scale))), max(4, int(round(float(smin) * z_scale)))),
                    ang_img_deg, 0, 360, col, 2, cv2.LINE_AA,
                )
                cv2.line(zoom, z_p, z_a, col, 2, cv2.LINE_AA)
                cv2.circle(zoom, z_c, 4, col, -1, cv2.LINE_AA)
                cv2.circle(zoom, z_a, 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(zoom, z_a, 4, col, -1, cv2.LINE_AA)
                cv2.circle(zoom, z_p, 5, col, 2, cv2.LINE_AA)
                # Outward optical-axis tick perpendicular to major axis
                u_vec_x = (z_a[0] - z_c[0]) / max(1.0, math.hypot(z_a[0] - z_c[0], z_a[1] - z_c[1]))
                u_vec_y = (z_a[1] - z_c[1]) / max(1.0, math.hypot(z_a[0] - z_c[0], z_a[1] - z_c[1]))
                # Choose outward normal perpendicular to major axis pointing away from head center
                n1x, n1y = -u_vec_y, u_vec_x
                zhx, zhy = _to_zoom(zcx, zcy)
                if (z_c[0] + n1x * 20 - zhx) ** 2 + (z_c[1] + n1y * 20 - zhy) ** 2 < (z_c[0] - n1x * 20 - zhx) ** 2 + (z_c[1] - n1y * 20 - zhy) ** 2:
                    n1x, n1y = -n1x, -n1y
                out_pt = (int(round(z_c[0] + n1x * float(smin) * z_scale * 1.15)),
                          int(round(z_c[1] + n1y * float(smin) * z_scale * 1.15)))
                cv2.line(zoom, z_c, out_pt, (0, 255, 0), 2, cv2.LINE_AA)

                rel_d = row[f"{prefix}_rel_deg"]
                txt_y = max(46, z_c[1] - int(round(float(smin) * z_scale)) - 10) if lbl == "L" else min(zoom_sz - 12, z_c[1] + int(round(float(smin) * z_scale)) + 24)
                cv2.putText(zoom, f"{lbl}: {rel_d:+.1f} deg", (max(8, z_c[0] - 55), txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

                # Also mark poles on full frame
                cv2.line(vis_full, (int(round(px_p)), int(round(py_p))), (int(round(ax)), int(round(ay))), col, 2, cv2.LINE_AA)
                cv2.circle(vis_full, (int(round(ax)), int(round(ay))), 3, (255, 255, 255), -1, cv2.LINE_AA)

        # Draw zoom box on full frame
        bx0 = max(0, int(round(zcx - crop_r)))
        by0 = max(0, int(round(zcy - crop_r)))
        bx1 = min(w_img - 1, int(round(zcx + crop_r)))
        by1 = min(h_img - 1, int(round(zcy + crop_r)))
        cv2.rectangle(vis_full, (bx0, by0), (bx1, by1), (0, 220, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(zoom, "SYNC FLASH (NaN)", (zoom_sz // 2 - 115, zoom_sz // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(vis_full, "SYNC FLASH", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)

    # Scale left full-frame panel to height = panel_h
    left_w = max(200, int(round(w_img * (float(panel_h) / float(h_img)))))
    left_panel = cv2.resize(vis_full, (left_w, panel_h), interpolation=cv2.INTER_AREA)
    cv2.putText(left_panel, "Full View (Tail & Head Frame)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(zoom, "Zoomed Eyes (Major Axis & Poles)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    top_row = np.hstack([left_panel, np.full((panel_h, 4, 3), 40, dtype=np.uint8), zoom])
    tot_w = top_row.shape[1]

    # Bottom HUD bar
    hud_h = 64
    hud = np.full((hud_h, tot_w, 3), 24, dtype=np.uint8)
    f_i = int(row["frame"])
    t_s = float(row["time_s"])
    ep = str(row["stim_epoch"])
    fl = str(row["sync_flash"])
    st = str(row["tracking_state"])
    l_s = f"{row['left_eye_rel_deg']:+.1f}d" if np.isfinite(row["left_eye_rel_deg"]) else "NaN"
    r_s = f"{row['right_eye_rel_deg']:+.1f}d" if np.isfinite(row["right_eye_rel_deg"]) else "NaN"
    cj_s = f"{row['conjugate_eye_angle_deg']:+.1f}d" if np.isfinite(row["conjugate_eye_angle_deg"]) else "NaN"
    vg_s = f"{row['eye_vergence_deg']:+.1f}d" if np.isfinite(row["eye_vergence_deg"]) else "NaN"
    tt_s = f"{row['tail_tip_angle_deg']:+.1f}d" if np.isfinite(row["tail_tip_angle_deg"]) else "NaN"
    tb_s = f"{row['tail_bend_sum_deg']:+.1f}d" if np.isfinite(row["tail_bend_sum_deg"]) else "NaN"
    tl_s = f"{row['tail_length_iod']:.2f} IOD" if np.isfinite(row["tail_length_iod"]) else "NaN"
    dx_s = f"({row['stage_dx_px']:+.1f},{row['stage_dy_px']:+.1f})" if np.isfinite(row["stage_dx_px"]) else "(NaN)"

    line1 = f"Frame {f_i} | t={t_s:.2f}s | Epoch={ep} | Flash={fl} | State={st} (eye={row['eye_tracking_state']}, tail={row['tail_tracking_state']})"
    line2 = f"L_eye={l_s}  R_eye={r_s}  Conj={cj_s}  Verg={vg_s}  |  Tail tip={tt_s}  sum={tb_s}  len={tl_s}  |  IOD={iod_px:.1f}px  Stage={dx_s}"
    cv2.putText(hud, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, line2, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (170, 230, 255), 1, cv2.LINE_AA)
    return np.vstack([top_row, hud])


def save_spotcheck_grid(video_path: Path, spot_path: Path, calib: SessionCalibration, df: pd.DataFrame) -> None:
    """Save 4x3 multi-frame spotcheck grid covering normal, flash, peak eye rotations, saccade, tail bends, and stage shift."""
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)
    valid = (df["sync_flash"] == "OFF").to_numpy()
    v_idx = np.where(valid)[0]

    def _safe_argmax(series: pd.Series, fallback: int) -> int:
        arr = series.to_numpy(dtype=np.float64)
        mask = valid & np.isfinite(arr)
        if not np.any(mask):
            return fallback
        idxs = np.where(mask)[0]
        return int(idxs[np.argmax(arr[idxs])])

    def _safe_argmin(series: pd.Series, fallback: int) -> int:
        arr = series.to_numpy(dtype=np.float64)
        mask = valid & np.isfinite(arr)
        if not np.any(mask):
            return fallback
        idxs = np.where(mask)[0]
        return int(idxs[np.argmin(arr[idxs])])

    flash_idx = np.where(~valid)[0]
    f_flash = int(flash_idx[0]) if len(flash_idx) > 0 else n // 6
    f_pre_flash = max(0, f_flash - 3)
    f_ccw = _safe_argmax(df["conjugate_eye_angle_deg"], n // 4)
    f_cw = _safe_argmin(df["conjugate_eye_angle_deg"], (3 * n) // 4)
    f_sacc = _safe_argmax(df["left_eye_vel_deg_s"].abs().fillna(0.0) + df["right_eye_vel_deg_s"].abs().fillna(0.0), n // 2)
    f_tail_l = _safe_argmax(df["tail_tip_angle_deg"], n // 3)
    f_tail_r = _safe_argmin(df["tail_tip_angle_deg"], (2 * n) // 3)
    f_stage = _safe_argmax(np.hypot(df["stage_dx_px"].fillna(0.0), df["stage_dy_px"].fillna(0.0)), n // 2)

    picks = [
        ("Start", int(v_idx[0])),
        ("Pre-Flash", f_pre_flash),
        ("Sync Flash", f_flash),
        ("Peak CCW Eye", f_ccw),
        ("Peak CW Eye", f_cw),
        ("Max Saccade", f_sacc),
        ("Peak Left Tail", f_tail_l),
        ("Peak Right Tail", f_tail_r),
        ("Max Stage Shift", f_stage),
        ("Mid Session", int(v_idx[len(v_idx) // 2])),
        ("Late (85%)", int(v_idx[int(0.85 * len(v_idx))])),
        ("End", int(v_idx[-1])),
    ]

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    try:
        for label, fi in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            panel = _draw_frame_overlays(fr, df.iloc[fi], calib.k_rot, calib.iod_px, panel_h=300)
            cv2.rectangle(panel, (4, 32), (185, 56), (20, 20, 20), -1)
            cv2.putText(panel, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 140), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(panel, (620, 260), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()

    if tiles:
        while len(tiles) < 12:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[r * 3 : (r + 1) * 3]) for r in range(4)]
        cv2.imwrite(str(spot_path), np.vstack(rows))


def save_trace_qc(trace_path: Path, stem: str, calib: SessionCalibration, df: pd.DataFrame) -> None:
    """Save 4-panel session QC time-series figure."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    t_s = df["time_s"].to_numpy()
    fl_mask = (df["sync_flash"] == "ON").to_numpy()

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)

    # Panel 1: Bilateral Eye Rotation
    ax = axes[0]
    ax.plot(t_s, df["left_eye_rel_deg"], label="Left eye rel (deg)", color="tab:cyan", lw=1.0)
    ax.plot(t_s, df["right_eye_rel_deg"], label="Right eye rel (deg)", color="tab:pink", lw=1.0)
    ax.set_ylabel("Eye Angle (deg)")
    ax.set_title(f"{stem} — Bilateral Eye Rotation & Tail Kinematics (IOD={calib.iod_px:.1f} px)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Conjugate & Vergence
    ax = axes[1]
    ax.plot(t_s, df["conjugate_eye_angle_deg"], label="Conjugate gaze (deg)", color="tab:blue", lw=1.1)
    ax.plot(t_s, df["eye_vergence_deg"], label="Vergence R-L (deg)", color="tab:orange", lw=0.9, alpha=0.85)
    ax.set_ylabel("Conj / Verg (deg)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Tail Kinematics
    ax = axes[2]
    ax.plot(t_s, df["tail_tip_angle_deg"], label="Tail tip angle (deg)", color="tab:green", lw=1.1)
    ax.plot(t_s, df["tail_bend_sum_deg"], label="Tail bend sum (deg)", color="tab:olive", lw=0.9, alpha=0.85)
    ax.set_ylabel("Tail Angle (deg)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: QC Metrics (Correlation, Tail Length in IOD, Stage Shift)
    ax = axes[3]
    ax.plot(t_s, df["left_eye_corr"], label="L eye corr", color="tab:cyan", lw=0.9)
    ax.plot(t_s, df["right_eye_corr"], label="R eye corr", color="tab:pink", lw=0.9)
    ax.axhline(EYE_OCCLUDED_CORR_THR, color="red", ls="--", lw=0.8, alpha=0.7)
    ax.set_ylabel("Eye Corr")
    ax.set_ylim(0.0, 1.05)
    ax_r = ax.twinx()
    ax_r.plot(t_s, df["tail_length_iod"], label="Tail len (IOD)", color="tab:green", lw=0.9, ls=":")
    ax_r.set_ylabel("Tail Len (IOD)", color="tab:green")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Time (s)")

    # Shade white flash blocks in gold on all panels
    edges = np.diff(np.r_[False, fl_mask, False].astype(int))
    for sa, sb in zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1):
        for a in axes:
            a.axvspan(t_s[sa], t_s[sb], color="gold", alpha=0.35)

    plt.tight_layout()
    fig.savefig(str(trace_path), dpi=135)
    plt.close(fig)


def render_verification_video(
    video_path: Path,
    mp4_path: Path,
    calib: SessionCalibration,
    df: pd.DataFrame,
    video_stride: int = 1,
    video_fps: Optional[float] = None,
) -> None:
    """Render side-by-side verification MP4 with full view, zoomed eyes, and HUD."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    out_fps = float(video_fps) if (video_fps is not None and video_fps > 0) else max(1.0, calib.fps / float(max(1, video_stride)))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for rendering: {video_path}")

    writer: Optional[cv2.VideoWriter] = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    try:
        for fi in range(0, len(df), max(1, video_stride)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            vis = _draw_frame_overlays(fr, df.iloc[fi], calib.k_rot, calib.iod_px, panel_h=540)
            if writer is None:
                vh, vw = vis.shape[:2]
                writer = cv2.VideoWriter(str(mp4_path), fourcc, out_fps, (vw, vh))
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open VideoWriter for {mp4_path}")
            writer.write(vis)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    print(f"[MP4] Wrote {mp4_path}")


def run_audit(video_path: Path, calib: SessionCalibration, df: pd.DataFrame) -> None:
    """Print full-session quantitative QC audit metrics."""
    non_fl = df[df["sync_flash"] == "OFF"]
    n_fl = int((df["sync_flash"] == "ON").sum())
    l_corr = float(non_fl["left_eye_corr"].median())
    r_corr = float(non_fl["right_eye_corr"].median())
    l_rng = float(non_fl["left_eye_rel_deg"].quantile(0.99) - non_fl["left_eye_rel_deg"].quantile(0.01))
    r_rng = float(non_fl["right_eye_rel_deg"].quantile(0.99) - non_fl["right_eye_rel_deg"].quantile(0.01))

    # Conjugate correlation on valid eye frames
    sub = non_fl[["left_eye_rel_deg", "right_eye_rel_deg"]].dropna()
    conj_r = float(sub["left_eye_rel_deg"].corr(sub["right_eye_rel_deg"])) if len(sub) >= 10 and sub["left_eye_rel_deg"].std() > 0.2 and sub["right_eye_rel_deg"].std() > 0.2 else float("nan")

    tl_med = float(non_fl["tail_length_iod"].median()) if non_fl["tail_length_iod"].notna().any() else float("nan")
    tt_rng = float(non_fl["tail_tip_angle_deg"].quantile(0.99) - non_fl["tail_tip_angle_deg"].quantile(0.01)) if non_fl["tail_tip_angle_deg"].notna().any() else float("nan")
    st_max = float(np.hypot(non_fl["stage_dx_px"], non_fl["stage_dy_px"]).max())

    print(
        f"[QC] {video_path.name}: frames={len(df)}, flashes={n_fl}, IOD={calib.iod_px:.1f}px | "
        f"eye_corr=(L:{l_corr:.3f}, R:{r_corr:.3f}), eye_rng=(L:{l_rng:.1f}d, R:{r_rng:.1f}d), conj_r={conj_r:.2f} | "
        f"tail_len={tl_med:.2f} IOD ({df['tail_tracking_state'].value_counts().to_dict()}), tail_rng={tt_rng:.1f}d, max_stage={st_max:.1f}px"
    )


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
    calib: SessionCalibration,
    arr_canon: np.ndarray,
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

    n, ch, cw = arr_canon.shape
    st_arr = df["tracking_state"].astype(str).to_numpy()
    tst_arr = df["tail_tracking_state"].astype(str).to_numpy()
    t_tip = df["tail_tip_angle_deg"].to_numpy(dtype=np.float64)
    conj = df["conjugate_eye_angle_deg"].to_numpy(dtype=np.float64)

    auto_cands: List[int] = [0]
    vis_idx = np.where((st_arr == "visible") & np.isfinite(t_tip))[0]
    if len(vis_idx) > 0:
        auto_cands.append(int(vis_idx[int(np.argmin(np.abs(t_tip[vis_idx])))]))
        auto_cands.append(int(vis_idx[int(np.argmax(t_tip[vis_idx]))]))
        auto_cands.append(int(vis_idx[int(np.argmin(t_tip[vis_idx]))]))
        dc = np.abs(np.diff(conj, prepend=conj[0]))
        dc[~np.isfinite(dc)] = -1.0
        if float(dc.max()) > 0:
            auto_cands.append(int(np.argmax(dc)))
    for sp in ("partial", "occluded", "flash"):
        s_idx = np.where((st_arr == sp) | (tst_arr == sp))[0]
        if len(s_idx) > 0:
            auto_cands.append(int(s_idx[len(s_idx) // 2]))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    iod = calib.iod_px
    u0 = max(0, int(round(calib.head_x_c - 9.8 * iod)))
    u1 = min(cw, int(round(calib.head_x_c + 0.5 * iod)))
    v0 = max(0, int(round(calib.head_y_c - 2.2 * iod)))
    v1 = min(ch, int(round(calib.head_y_c + 2.2 * iod)))
    u_samples = np.arange(max(u0, int(round(calib.head_x_c - 8.8 * iod))), max(u0 + 2, int(round(calib.head_x_c - 1.2 * iod))), max(1.0, 0.10 * iod), dtype=np.float32)

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_canonical_sync": {},
        "stabilized_tail_bg": {},
        "tail_ridge_map": {},
        "eye_rotation_fit": {},
        "hybrid_tail_dp": {},
        "tracked_overlay": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    cap = cv2.VideoCapture(str(vid))
    h_raw, w_raw = None, None
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, raw_bgr = cap.read()
            if not ok or raw_bgr is None:
                continue
            if raw_bgr.ndim == 2:
                raw_bgr = cv2.cvtColor(raw_bgr, cv2.COLOR_GRAY2BGR)
            h_raw, w_raw = raw_bgr.shape[:2]
            fk = str(t)
            st_lbl = st_arr[t]
            ep_lbl = str(df["stim_epoch"].iat[t])
            fl_lbl = str(df["sync_flash"].iat[t])

            # 1. Canonical Frame + Sync
            canon_bgr = cv2.cvtColor(arr_canon[t], cv2.COLOR_GRAY2BGR)
            raw_p = st_dir / f"raw_canonical_sync_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(canon_bgr, f"1. Canonical Head-Right Frame & Sync | f={t}", f"t={df['time_s'].iat[t]:.2f}s | k_rot={calib.k_rot} | epoch={ep_lbl} | flash={fl_lbl}"))
            stage_imgs["raw_canonical_sync"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_canonical_sync"][fk] = {"epoch": ep_lbl, "sync_flash": fl_lbl, "state": st_lbl}

            # 3. Rigidly stabilized frame vs bg_p92 inside tail corridor
            dx_c, dy_c = float(calib.stage_dx_canon[t]), float(calib.stage_dy_canon[t])
            M = np.array([[1.0, 0.0, -dx_c], [0.0, 1.0, -dy_c]], dtype=np.float32)
            wfr = cv2.warpAffine(arr_canon[t], M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            gm = _illumination_match_to_ref(wfr, calib.med_stab, u0, u1, calib.head_y_c, iod)
            cur_cor = cv2.cvtColor(np.clip(gm[v0:v1, u0:u1], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            bg_cor = cv2.cvtColor(np.clip(calib.bg_p92[v0:v1, u0:u1], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.putText(cur_cor, "Illum-Matched Stabilized", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 235, 255), 1, cv2.LINE_AA)
            cv2.putText(bg_cor, "p92 Background Corridor", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 160), 1, cv2.LINE_AA)
            stb_pair = np.vstack([cur_cor, bg_cor])
            stb_p = st_dir / f"stabilized_tail_bg_s{t:06d}.png"
            cv2.imwrite(str(stb_p), _stage_banner(stb_pair, f"3. Rigid Drift Stabilization & Tail BG | f={t}", f"stage_dx={dx_c:+.2f}px, stage_dy={dy_c:+.2f}px"))
            stage_imgs["stabilized_tail_bg"][fk] = f"{stem}_stages/{stb_p.name}"
            stage_metrics["stabilized_tail_bg"][fk] = {"stage_dx_c": round(dx_c, 2), "stage_dy_c": round(dy_c, 2)}

            # 4. Tail Ridge & Foreground Diff Map
            fg_cor = np.clip(calib.bg_p92[v0:v1, u0:u1] - gm[v0:v1, u0:u1], 0.0, 255.0)
            fg_heat = cv2.applyColorMap(np.clip(fg_cor * 2.6, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            sc_mat, _ = _compute_tapered_tail_score(gm, calib.bg_p92, calib.head_x_c, calib.head_y_c, iod, calib.session_tail_motion, u_samples, v0, v1)
            sc_vis = cv2.resize(np.clip((sc_mat - sc_mat.min()) / max(1e-3, sc_mat.max() - sc_mat.min()) * 255.0, 0, 255).astype(np.uint8), (fg_heat.shape[1], fg_heat.shape[0]), interpolation=cv2.INTER_NEAREST)
            sc_heat = cv2.applyColorMap(sc_vis, cv2.COLORMAP_INFERNO)
            cv2.putText(fg_heat, "Corridor BG Diff", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(sc_heat, "Tapered Ridge Filter", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            rm_p = st_dir / f"tail_ridge_map_s{t:06d}.png"
            cv2.imwrite(str(rm_p), _stage_banner(np.vstack([fg_heat, sc_heat]), f"4. Corridor BG Subtraction & Tapered Ridge | f={t}", f"tail_state={tst_arr[t]} | tip_ang={t_tip[t]:+.1f}deg"))
            stage_imgs["tail_ridge_map"][fk] = f"{stem}_stages/{rm_p.name}"
            stage_metrics["tail_ridge_map"][fk] = {"tail_state": tst_arr[t], "fg_max": round(float(fg_cor.max()), 1)}

            # 5. Eye Rotation Fit + 7. Full Overlay via _draw_frame_overlays
            comp = _draw_frame_overlays(raw_bgr, df.iloc[t], calib.k_rot, calib.iod_px)
            eye_zoom = comp[:540, -540:].copy()
            er_p = st_dir / f"eye_rotation_fit_s{t:06d}.png"
            cv2.imwrite(str(er_p), _stage_banner(eye_zoom, f"5. Hybrid Intensity+Gradient Eye Rotation Fit | f={t}", f"L={df['left_eye_rel_deg'].iat[t]:+.2f}d | R={df['right_eye_rel_deg'].iat[t]:+.2f}d | Conj={conj[t]:+.2f}d", max_w=720))
            stage_imgs["eye_rotation_fit"][fk] = f"{stem}_stages/{er_p.name}"
            stage_metrics["eye_rotation_fit"][fk] = {"conjugate_deg": None if not np.isfinite(conj[t]) else round(float(conj[t]), 2)}

            # 6. Hybrid Tail DP 9-pt midline zoomed corridor
            tail_vis = cur_cor.copy()
            tail_cols = [(0, 230, 120), (0, 240, 180), (0, 245, 235), (0, 220, 255), (0, 185, 255), (0, 145, 255), (0, 100, 255), (40, 60, 255), (80, 30, 255)]
            pts_c: List[Tuple[int, int]] = []
            for k_pt in range(N_TAIL_PTS):
                tx_r, ty_r = df[f"tail_{k_pt}_x_px"].iat[t], df[f"tail_{k_pt}_y_px"].iat[t]
                if np.isfinite(tx_r) and np.isfinite(ty_r) and w_raw is not None:
                    cu, cv_p = img_to_canon_xy(float(tx_r), float(ty_r), w_raw, h_raw, calib.k_rot)
                    pts_c.append((int(round(float(cu) - dx_c - u0)), int(round(float(cv_p) - dy_c - v0))))
            if len(pts_c) >= 2:
                for i_pt in range(len(pts_c) - 1):
                    cv2.line(tail_vis, pts_c[i_pt], pts_c[i_pt + 1], (0, 240, 200), 2, cv2.LINE_AA)
                for k_pt, p_pt in enumerate(pts_c):
                    cv2.circle(tail_vis, p_pt, 4, tail_cols[k_pt], -1, cv2.LINE_AA)
            dp_p = st_dir / f"hybrid_tail_dp_s{t:06d}.png"
            tl_val = df["tail_length_iod"].iat[t]
            cv2.imwrite(str(dp_p), _stage_banner(tail_vis, f"6. Hybrid Cantilever+Beam 9-pt Tail DP | f={t}", f"tail_state={tst_arr[t]} | len={tl_val:.2f} IOD | tip_ang={t_tip[t]:+.1f}deg"))
            stage_imgs["hybrid_tail_dp"][fk] = f"{stem}_stages/{dp_p.name}"
            stage_metrics["hybrid_tail_dp"][fk] = {"tail_tip_angle_deg": None if not np.isfinite(t_tip[t]) else round(float(t_tip[t]), 2), "tail_length_iod": None if not np.isfinite(tl_val) else round(float(tl_val), 2)}

            # 7. Tracked Overlay
            ov_p = st_dir / f"tracked_overlay_s{t:06d}.png"
            cv2.imwrite(str(ov_p), _stage_banner(comp, f"7. Full Tracked Eyes & Tail Verification | f={t}", f"state={st_lbl} | tail={tst_arr[t]} | epoch={ep_lbl}"))
            stage_imgs["tracked_overlay"][fk] = f"{stem}_stages/{ov_p.name}"
            stage_metrics["tracked_overlay"][fk] = {"tracking_state": st_lbl}
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "zfish_larval_okr_tail",
        "script": str(Path(__file__).resolve()),
        "video": str(vid.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_canonical_sync", "title": "Canonical Frame & Sync", "category": "input_sync", "description": "Canonical head-right oriented frame with flash & OKR epoch flags.", "scope": "frame", "images": stage_imgs["raw_canonical_sync"], "metrics": stage_metrics["raw_canonical_sync"]},
            {"id": "head_eye_calibration", "title": "Head & Eye Anatomy Calibration", "category": "calibration", "description": "Snout-contour + neck-notch orientation and limbus dark eyecup ellipse calibration.", "scope": "session", "image": cal_path.name, "metrics": {"iod_px": round(float(calib.iod_px), 1), "k_rot": int(calib.k_rot)}},
            {"id": "stabilized_tail_bg", "title": "Rigid Stabilization & Tail BG", "category": "background", "description": "High-pass rigid stage stabilization and illumination-matched p92 tail background.", "scope": "frame", "images": stage_imgs["stabilized_tail_bg"], "metrics": stage_metrics["stabilized_tail_bg"]},
            {"id": "tail_ridge_map", "title": "Tail Diff & Ridge Response", "category": "detection", "description": "Corridor subtraction + tapered-width transverse matched-filter ridge map.", "scope": "frame", "images": stage_imgs["tail_ridge_map"], "metrics": stage_metrics["tail_ridge_map"]},
            {"id": "eye_rotation_fit", "title": "Eye Rotation Fitting", "category": "anatomy", "description": "Zoomed bilateral eyes with major axis, optical normal, and ZNCC angle estimates.", "scope": "frame", "images": stage_imgs["eye_rotation_fit"], "metrics": stage_metrics["eye_rotation_fit"]},
            {"id": "hybrid_tail_dp", "title": "Hybrid 9-pt Tail DP Midline", "category": "temporal", "description": "Cantilever + distal arclength-beam DP 9-point midline in stabilized tail corridor.", "scope": "frame", "images": stage_imgs["hybrid_tail_dp"], "metrics": stage_metrics["hybrid_tail_dp"]},
            {"id": "tracked_overlay", "title": "Final Tracked Overlay", "category": "temporal", "description": "Full-frame eyes + 9-point tail verification overlay with HUD.", "scope": "frame", "images": stage_imgs["tracked_overlay"], "metrics": stage_metrics["tracked_overlay"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "Multi-frame montage across OKR epochs, peak tail flicks, and flashes.", "scope": "session", "image": spot_path.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Bilateral eye angles, tail tip angle, tail length, and stimulus epochs.", "scope": "session", "image": trace_path.name},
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
    video_stride: int = 1,
    video_fps: Optional[float] = None,
    inspect_stages: Optional[str] = None,
) -> Path:
    """Process one agarose-embedded larval zebrafish recording end-to-end."""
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

    calib, arr_canon = calibrate_session(vid, c_root, save_overlay=True)
    if calibrate_only:
        return cal_path

    if from_csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"--from-csv requested, but CSV missing: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        eye_tr = track_eyes(arr_canon, calib)
        tail_tr = track_tail(arr_canon, calib)
        df = build_final_dataframe(calib, eye_tr, tail_tr)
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
            arr_canon=arr_canon,
            df=df,
            cal_path=cal_path,
            spot_path=spot_path,
            trace_path=trace_path,
            inspect_spec=inspect_stages,
        )

    return csv_path


# ---------------------------------------------------------------------------
# CLI & Embedded Lazy-Imported Tkinter GUI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated larval zebrafish eye-rotation & tail-motion tracker.")
    parser.add_argument("inputs", nargs="*", help="Input video file(s) or folder(s). Omit to launch the interactive GUI.")
    parser.add_argument("--gui", action="store_true", help="Launch interactive Tkinter GUI.")
    parser.add_argument("--no-gui", action="store_true", help="Disable GUI launch (headless CLI mode).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for *_tracked.csv and *_tracked.mp4.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for QC outputs (default: <output-dir>/_tracking_cache).")
    parser.add_argument("--no-video", action="store_true", help="Skip rendering *_tracked.mp4 (CSV + QC only).")
    parser.add_argument("--calibrate-only", action="store_true", help="Run calibration & _cal_overlay.png only.")
    parser.add_argument("--from-csv", action="store_true", help="Reload existing *_tracked.csv and render MP4 + QC.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip videos whose CSV (and MP4) already exist.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across multiple videos.")
    parser.add_argument("--video-stride", type=int, default=1, help="Frame stride when rendering *_tracked.mp4 (default: 1).")
    parser.add_argument("--video-fps", type=float, default=None, help="Playback FPS for *_tracked.mp4 (default: source fps / stride).")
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


class ZfishLarvaTrackerGUI:
    """Tkinter/ttk GUI for selecting larval zebrafish videos, configuring options, and running tracking."""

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
        stride_init = str(initial_args.video_stride) if initial_args is not None else "1"

        self.output_dir_var = tk.StringVar(value=out_init)
        self.cache_dir_var = tk.StringVar(value=cache_init)
        self.render_video_var = tk.BooleanVar(value=render_mp4_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.calibrate_only_var = tk.BooleanVar(value=cal_only_init)
        self.from_csv_var = tk.BooleanVar(value=from_csv_init)
        self.workers_var = tk.StringVar(value=workers_init)
        self.stride_var = tk.StringVar(value=stride_init)
        self.count_var = tk.StringVar(value="0 video(s) selected")
        self.status_var = tk.StringVar(value="Ready — select zebrafish larva AVI video(s) or a folder.")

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

        in_frame = ttk.LabelFrame(main_frame, text="Input Larval Zebrafish Videos (AVI preferred)", padding=8)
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
        ttk.Label(num_row, text="Video stride (1 = every frame):").pack(side=tk.LEFT, padx=(0, 4))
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
            title="Select larval zebrafish video(s)",
            initialdir=str(self.last_dir),
            filetypes=[("AVI videos", "*.avi"), ("Video files", "*.avi *.mp4 *.mov *.mkv *.m4v"), ("All files", "*.*")],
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
        stride = max(1, int(self.stride_var.get() or "1"))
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
    root.title("Zebrafish Larva Eye & Tail Tracker")
    root.geometry("880x640")
    gui = ZfishLarvaTrackerGUI(root, initial_args)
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
                video_fps=args.video_fps,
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
                "video_fps": args.video_fps,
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
