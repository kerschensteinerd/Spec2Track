#!/usr/bin/env python3
"""Automated agarose-embedded adult zebrafish eye-rotation tracker.

Designed for overhead brightfield/transilluminated recordings of agarose-embedded
adult zebrafish (trunk restrained, head and eyes free) across varying magnifications,
camera positions, optical focus levels, asymmetric lighting gradients, and post-struggle
head translations/rotations.

Key features:
  - Automatic raw input discovery (strictly prefers .avi and ignores companion
    .mp4, *_rendered.mp4, *_labeled.mp4, *DLC*, and *predictions* files).
  - Full-frame and adjacent rolling-shutter white sync-flash detection (flagged
    as 'flash' with NaN, never interpolated).
  - 1D bilateral valley-depth silhouette segmentation (immune to dark edge
    vignettes and bottom agarose glare) + cranial-proportion eye calibration
    with bilateral symmetry clamping.
  - Eye-masked 3-DOF rigid head pose tracking (incremental same-size Euclidean
    ECC + fast multi-angle FFT global re-locking after flashes and struggles).
  - Automatic violent struggle / motion-blur detection (flagged as 'struggle'
    with NaN, never interpolated).
  - Zero-shrinkage sub-degree bilateral eye rotation tracking in head-stabilized
    coordinates via two-stage sharp template synthesis and rotated eye-only
    hybrid intensity+gradient weighted ZNCC.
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
from scipy.ndimage import median_filter

# ---------------------------------------------------------------------------
# Constants & Input Discovery
# ---------------------------------------------------------------------------
VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv", ".m4v")
EXT_PRIORITY = {".avi": 0, ".mov": 1, ".mkv": 2, ".m4v": 3, ".mp4": 4}

FLASH_MEAN_ABS_THR = 230.0
FLASH_SAT_FRAC_THR = 0.65

HEAD_WORK_IOD = 96.0
HEAD_TPL_W = 210
HEAD_TPL_H = 230
HEAD_TPL_CX = 105.0
HEAD_TPL_CY = 125.0

STAB_IOD = 160.0
STAB_W = 440
STAB_H = 400
STAB_CX = 220.0
STAB_CY = 195.0

HEAD_STRUGGLE_CORR_THR = 0.56
EYE_OCCLUDED_CORR_THR = 0.55
EYE_LOW_CONF_CORR_THR = 0.75


def wrap_deg_pm180(deg: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def wrap_rad_pm_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _is_ignored_video_path(p: Path) -> bool:
    stem = p.stem
    name = p.name
    if stem.endswith("_tracked") or stem.endswith("_labeled") or stem.endswith("_rendered"):
        return True
    if "DLC_" in stem or "DLC" in name or "predictions" in name.lower():
        return True
    if "_tracking_cache" in p.parts:
        return True
    return False


def discover_videos(inputs: Sequence[str | Path]) -> List[Path]:
    """Discover raw input videos, skipping *_tracked.*, *_rendered.*, *DLC*, *predictions*, and _tracking_cache/.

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
    """Rotate image by k * 90 deg CCW (k in {0,1,2,3}) so body enters from bottom and head faces UP (-v)."""
    k = k_rot90_ccw % 4
    if k == 0:
        return img
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def canon_to_img_xy(
    u: np.ndarray | float,
    v: np.ndarray | float,
    orig_w: int,
    orig_h: int,
    k_rot90_ccw: int,
) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Map canonical (upward-facing) coordinates (u, v) back to raw image (x, y)."""
    k = k_rot90_ccw % 4
    if k == 0:
        return u, v
    if k == 1:
        return (orig_w - 1.0) - v, u
    if k == 2:
        return (orig_w - 1.0) - u, (orig_h - 1.0) - v
    return v, (orig_h - 1.0) - u


# ---------------------------------------------------------------------------
# Session Calibration Data Container
# ---------------------------------------------------------------------------
class EyeModel:
    """Calibrated asymmetric elliptical eyeball geometry in head-stabilized coordinates (warp IOD = STAB_IOD)."""

    def __init__(
        self,
        name: str,
        cx_s: float,
        cy_s: float,
        radius_s: float,
        theta0_rel_head_rad: float,
        sign_lat: float,
        semi_minor_s: Optional[float] = None,
        cornea_minor_s: Optional[float] = None,
        chord_dx_s: float = 0.0,
        chord_dy_s: float = 0.0,
    ) -> None:
        self.name = name
        self.cx_s = cx_s
        self.cy_s = cy_s
        self.radius_s = radius_s
        self.semi_major_s = radius_s
        self.semi_minor_s = float(semi_minor_s) if semi_minor_s is not None else 0.62 * radius_s
        self.cornea_minor_s = float(cornea_minor_s) if cornea_minor_s is not None else 0.58 * self.semi_minor_s
        self.chord_dx_s = float(chord_dx_s)
        self.chord_dy_s = float(chord_dy_s)
        self.theta0_rel_head_rad = theta0_rel_head_rad
        self.sign_lat = sign_lat  # -1 for left eye (-x in stab), +1 for right eye (+x in stab)


class SessionCalibration:
    """Per-video flash mask, canonical orientation, reference burst, eye geometry & head baseline."""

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
        fdiff: np.ndarray,
        burst_start: int,
        ref_med: np.ndarray,
        sil_ref: np.ndarray,
        head_x0_c: float,
        head_y0_c: float,
        head_ang0_img_rad: float,
        warp_iod_px: float,
        iod_px: float,
        left_x0_c: float,
        left_y0_c: float,
        right_x0_c: float,
        right_y0_c: float,
        left_eye: EyeModel,
        right_eye: EyeModel,
        med_head_stab: Optional[np.ndarray] = None,
        eye_motion_stab: Optional[np.ndarray] = None,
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
        self.fdiff = fdiff
        self.burst_start = burst_start
        self.ref_med = ref_med
        self.sil_ref = sil_ref
        self.head_x0_c = head_x0_c
        self.head_y0_c = head_y0_c
        self.head_ang0_img_rad = head_ang0_img_rad
        self.warp_iod_px = warp_iod_px
        self.iod_px = iod_px
        self.left_x0_c = left_x0_c
        self.left_y0_c = left_y0_c
        self.right_x0_c = right_x0_c
        self.right_y0_c = right_y0_c
        self.left_eye = left_eye
        self.right_eye = right_eye
        self.med_head_stab = med_head_stab
        self.eye_motion_stab = eye_motion_stab


# ---------------------------------------------------------------------------
# Flash Detection, Quiet Burst Selection & Canonical Orientation
# ---------------------------------------------------------------------------
def _detect_flashes_and_read_frames(
    video_path: Path,
) -> Tuple[int, int, float, int, bool, np.ndarray, np.ndarray, np.ndarray]:
    """Stream all frames into uint8 grayscale array and detect full + partial rolling-shutter flashes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    is_mono = True
    frames: List[np.ndarray] = []
    means: List[float] = []
    sat245: List[float] = []
    band_sat: List[bool] = []
    band_h = max(8, height // 12)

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
        sat245.append(float((g >= 245).mean()))
        top_s = float((g[:band_h, :] >= 245).mean())
        bot_s = float((g[-band_h:, :] >= 245).mean())
        band_sat.append((top_s > 0.70) or (bot_s > 0.70))
        idx += 1
    cap.release()

    if not frames:
        raise RuntimeError(f"Empty video: {video_path}")

    arr = np.stack(frames, axis=0)
    n_frames = arr.shape[0]
    means_arr = np.asarray(means, dtype=np.float64)
    sat_arr = np.asarray(sat245, dtype=np.float64)
    band_arr = np.asarray(band_sat, dtype=bool)
    med_m = float(np.median(means_arr))

    full_flash = (means_arr > max(FLASH_MEAN_ABS_THR, med_m + 60.0)) | (sat_arr > FLASH_SAT_FRAC_THR)
    if int((~full_flash).sum()) < max(10, int(0.2 * n_frames)):
        full_flash = sat_arr > 0.92

    adj_full = np.r_[False, full_flash[:-1]] | np.r_[full_flash[1:], False]
    is_flash = full_flash | (band_arr & adj_full)
    return width, height, fps, n_frames, is_mono, arr, is_flash, means_arr


def _assign_stim_epochs(is_flash: np.ndarray) -> List[str]:
    """Label contiguous intervals separated by sync flashes (PRE_FLASH, EPOCH_1..K, POST_FLASH, FLASH)."""
    n = len(is_flash)
    edges = np.diff(np.r_[False, is_flash, False].astype(int))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    k = len(starts)
    if k == 0:
        return ["SESSION"] * n

    epochs = ["SESSION"] * n
    for t in range(n):
        if is_flash[t]:
            epochs[t] = "FLASH"
        elif t < int(starts[0]):
            epochs[t] = "PRE_FLASH"
        elif t > int(ends[-1]):
            epochs[t] = "POST_FLASH"
        elif k == 2:
            epochs[t] = "BETWEEN_FLASHES"
        else:
            # Find which inter-flash epoch t belongs to
            assigned = "EPOCH_1"
            for j in range(k - 1):
                if int(ends[j]) < t < int(starts[j + 1]):
                    assigned = f"EPOCH_{j + 1}"
                    break
            epochs[t] = assigned
    return epochs


def _compute_frame_diff(arr: np.ndarray, is_flash: np.ndarray) -> np.ndarray:
    """Compute 1/4-resolution mean absolute frame-to-frame difference (NaN on flash/post-flash steps)."""
    n, h, w = arr.shape
    dw, dh = max(64, w // 4), max(64, h // 4)
    sm = np.stack([cv2.resize(arr[t], (dw, dh), interpolation=cv2.INTER_AREA) for t in range(n)], axis=0).astype(np.float32)
    fdiff = np.zeros(n, dtype=np.float64)
    if n > 1:
        fdiff[1:] = np.mean(np.abs(sm[1:] - sm[:-1]), axis=(1, 2))
    fdiff[is_flash] = np.nan
    if n > 1:
        prev_fl = np.r_[False, is_flash[:-1]]
        fdiff[prev_fl] = np.nan
    return fdiff


def _select_quiet_reference_burst(
    arr: np.ndarray,
    is_flash: np.ndarray,
    means_arr: np.ndarray,
    fdiff: np.ndarray,
) -> Tuple[int, np.ndarray]:
    """Select the quietest 25-frame flash-free burst in the first half of the session."""
    n = arr.shape[0]
    win = min(25, max(5, n // 4))
    search_end = min(n - win + 1, max(1, n // 2))
    med_m = float(np.median(means_arr[~is_flash])) if np.any(~is_flash) else float(np.median(means_arr))

    best_b = 0
    best_sc = 1e12
    for b in range(search_end):
        if is_flash[b : b + win].any():
            continue
        fd_seg = fdiff[b + 1 : b + win]
        fd_mean = float(np.nanmean(fd_seg)) if np.any(np.isfinite(fd_seg)) else 1e6
        sc = fd_mean + 0.05 * abs(float(means_arr[b : b + win].mean()) - med_m)
        if sc < best_sc:
            best_sc = sc
            best_b = b

    if best_sc > 1e10:
        valid = np.where(~is_flash)[0]
        if len(valid) == 0:
            valid = np.arange(n)
        samp = valid[: min(win, len(valid))]
        return int(samp[0]), np.median(arr[samp], axis=0).astype(np.float32)

    return best_b, np.median(arr[best_b : best_b + win], axis=0).astype(np.float32)


def _valley_silhouette(img_f: np.ndarray, require_bottom_touch: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    """Segment dark fish silhouette via 1D horizontal bilateral valley depth (immune to edge vignettes & glare)."""
    h, w = img_f.shape
    clean = img_f.copy()
    glare = clean > 232.0
    if glare.any() and np.any(~glare):
        clean[glare] = float(np.median(clean[~glare]))
    sm = cv2.GaussianBlur(
        clean,
        (0, 0),
        sigmaX=max(2.5, 0.005 * min(h, w)),
        sigmaY=max(6.0, 0.015 * min(h, w)),
    )
    l_max = np.maximum.accumulate(sm, axis=1)
    r_max = np.maximum.accumulate(sm[:, ::-1], axis=1)[:, ::-1]
    flank = np.minimum(l_max, r_max)
    v_norm = np.clip((flank - sm) / np.maximum(30.0, flank), 0.0, 1.0)
    v_norm[glare] = 0.0

    vn_u8 = np.clip(v_norm * 255.0, 0, 255).astype(np.uint8)
    otsu = float(cv2.threshold(vn_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]) / 255.0
    thr = float(np.clip(otsu * 0.98, 0.24, 0.48))
    bw = (v_norm >= thr).astype(np.uint8)
    k = max(15, int(round(0.055 * min(h, w))) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, ker)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, ker)

    num, labs, stats, _ = cv2.connectedComponentsWithStats(bw)
    if num <= 1:
        return np.zeros((h, w), dtype=np.uint8), v_norm, thr

    best_l = 1
    best_a = -1
    for lab in range(1, num):
        bot_l = int(stats[lab, cv2.CC_STAT_TOP] + stats[lab, cv2.CC_STAT_HEIGHT])
        area_l = int(stats[lab, cv2.CC_STAT_AREA])
        if (not require_bottom_touch or bot_l >= int(0.65 * h)) and area_l > best_a:
            best_a = area_l
            best_l = lab

    if best_a < 0:
        best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    sil = (labs == best_l).astype(np.uint8)
    cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sil_filled = np.zeros_like(sil)
    cv2.drawContours(sil_filled, cnts, -1, 1, thickness=-1)
    return sil_filled, v_norm, thr


def _determine_cardinal_orientation(ref_med_raw: np.ndarray) -> int:
    """Return k_rot in {0,1,2,3} (90 deg CCW steps) so the trunk enters from bottom (+v) and snout faces UP (-v)."""
    h0, w0 = ref_med_raw.shape
    scale = min(1.0, 480.0 / float(max(h0, w0)))
    sm0 = cv2.resize(ref_med_raw, (max(64, int(round(w0 * scale))), max(64, int(round(h0 * scale)))), interpolation=cv2.INTER_AREA)

    best_k = 0
    best_sc = -1e9
    for k_rot in range(4):
        m = rotate_image_cardinal(sm0, k_rot)
        ch, cw = m.shape
        sil, _, _ = _valley_silhouette(m, require_bottom_touch=False)
        bh = max(6, int(round(0.08 * ch)))
        bw = max(6, int(round(0.06 * cw)))
        bot_m = float(sil[-bh:, :].mean())
        top_m = float(sil[:bh, :].mean())
        left_m = float(sil[:, :bw].mean())
        right_m = float(sil[:, -bw:].mean())
        bright_diff = float(m[: max(8, ch // 4), :].mean() - m[-max(8, ch // 4) :, :].mean())
        sc = 220.0 * (bot_m - top_m) - 140.0 * max(left_m, right_m) + 0.5 * bright_diff
        if sc > best_sc:
            best_sc = sc
            best_k = k_rot
    return best_k


# ---------------------------------------------------------------------------
# Anatomical Head & Eye Calibration
# ---------------------------------------------------------------------------
def _calibrate_anatomy_from_ref(ref_med: np.ndarray) -> Dict[str, Any]:
    """Locate head midline, tilt, bilateral eye centers, semi-axes, and IOD in canonical upward-facing ref_med."""
    h, w = ref_med.shape
    sil, _, thr = _valley_silhouette(ref_med, require_bottom_touch=True)

    rsum = sil.sum(axis=1)
    ys_s = np.where(rsum >= max(15, int(0.08 * w)))[0]
    if len(ys_s) < 20:
        raise RuntimeError("Could not segment adult zebrafish head silhouette during calibration.")
    v0, v1 = int(ys_s[0]), int(ys_s[-1])

    vs_fit: List[float] = []
    mids_fit: List[float] = []
    for v in range(v0 + int(0.06 * (v1 - v0)), v0 + int(0.72 * (v1 - v0)), 3):
        xs_r = np.where(sil[v] > 0)[0]
        if len(xs_r) >= max(15, int(0.08 * w)) and xs_r[0] > 4 and xs_r[-1] < w - 5:
            vs_fit.append(float(v))
            mids_fit.append(0.5 * (float(xs_r[0]) + float(xs_r[-1])))

    slope = 0.0
    if len(vs_fit) >= 6:
        vs_a, ms_a = np.asarray(vs_fit), np.asarray(mids_fit)
        step_p = max(1, len(vs_a) // 30)
        vp, mp = vs_a[::step_p], ms_a[::step_p]
        slopes = [
            (mp[j] - mp[i]) / (vp[j] - vp[i])
            for i in range(len(vp))
            for j in range(i + 1, len(vp))
            if abs(vp[j] - vp[i]) > 25.0
        ]
        if slopes:
            slope = float(np.median(slopes))
    tilt_cw_rad = float(np.clip(math.atan(-slope), -math.radians(40.0), math.radians(40.0)))

    cx_rot = float(np.median(mids_fit)) if mids_fit else w * 0.5
    cy_rot = 0.5 * (v0 + v1)
    M_rot = cv2.getRotationMatrix2D((cx_rot, cy_rot), math.degrees(tilt_cw_rad), 1.0)
    sil_up = cv2.warpAffine(sil, M_rot, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    rsum_u = sil_up.sum(axis=1)
    v_nz = np.where(rsum_u >= max(15, int(0.08 * w)))[0]
    v_tip, v_bot = int(v_nz[0]), int(v_nz[-1])
    L = v_bot - v_tip + 1
    u_l = np.full(L, np.nan)
    u_r = np.full(L, np.nan)
    for i, v in enumerate(range(v_tip, v_bot + 1)):
        xs_r = np.where(sil_up[v] > 0)[0]
        if len(xs_r) >= 10:
            u_l[i] = float(xs_r[0])
            u_r[i] = float(xs_r[-1])

    k_med = max(21, int(round(0.08 * min(h, w))) | 1)
    ul_m = median_filter(np.nan_to_num(u_l, nan=w * 0.5), size=k_med).astype(np.float64)
    ur_m = median_filter(np.nan_to_num(u_r, nan=w * 0.5), size=k_med).astype(np.float64)

    # Bilateral snout-midline symmetry clamp: rejects one-sided horizontal shadow streaks
    # (e.g. Example 1 left shadow streak) without affecting symmetric eye bulges.
    sn_lo = max(2, int(round(0.06 * L)))
    sn_hi = max(sn_lo + 6, int(round(0.35 * L)))
    sn_mids = 0.5 * (ul_m[sn_lo:sn_hi] + ur_m[sn_lo:sn_hi])
    clean_sn = (ul_m[sn_lo:sn_hi] > 6.0) & (ur_m[sn_lo:sn_hi] < w - 7.0)
    u_mid_sn = float(np.median(sn_mids[clean_sn])) if np.any(clean_sn) else float(np.median(sn_mids))

    ul_sym = ul_m.copy()
    ur_sym = ur_m.copy()
    max_sym_end = int(round(0.74 * L))
    for i in range(max_sym_end):
        d_l = max(0.0, u_mid_sn - ul_m[i])
        d_r = max(0.0, ur_m[i] - u_mid_sn)
        if d_l > 1.18 * max(25.0, d_r):
            ul_sym[i] = u_mid_sn - 1.12 * d_r
        elif d_r > 1.18 * max(25.0, d_l):
            ur_sym[i] = u_mid_sn + 1.12 * d_l

    w_prof = ur_sym - ul_sym
    wp_sm = cv2.GaussianBlur(w_prof.reshape(-1, 1).astype(np.float32), (1, 25), 0).ravel()

    # Anatomical cranial proportion gate: adult zebrafish eyes sit at dv / w_eyes in [0.46, 0.82]
    dvs = np.arange(L, dtype=np.float64)
    ratio = dvs / np.maximum(1.0, wp_sm)
    valid_c = (ratio >= 0.46) & (ratio <= 0.82) & (wp_sm >= 0.12 * w)
    if not np.any(valid_c):
        valid_c = (dvs >= 0.15 * L) & (dvs <= 0.70 * L)

    scores = np.full(L, -1e9, dtype=np.float64)
    for i in np.where(valid_c)[0]:
        i_sn = max(2, int(round(0.38 * i)))
        bulge = float(wp_sm[i]) - 0.55 * float(wp_sm[i_sn])
        prior = 1.0 - 0.40 * ((ratio[i] - 0.63) / 0.18) ** 2
        scores[i] = bulge * prior

    i_peak = int(np.argmax(scores))
    w_eyes = float(wp_sm[i_peak])

    b0 = max(0, i_peak - int(0.14 * w_eyes))
    b1 = min(L, i_peak + int(0.14 * w_eyes) + 1)
    i_l = b0 + int(np.argmin(ul_sym[b0:b1]))
    i_r = b0 + int(np.argmax(ur_sym[b0:b1]))
    if abs(i_l - i_r) > 0.10 * w_eyes:
        i_l = i_r = i_peak

    # Inset medially from outer eye edge to eyeball pivot (~0.125 * w_eyes)
    inset = 0.125 * w_eyes
    lx_u, ly_u = float(ul_sym[i_l]) + inset, float(v_tip + i_l)
    rx_u, ry_u = float(ur_sym[i_r]) - inset, float(v_tip + i_r)
    iod = float(math.hypot(rx_u - lx_u, ry_u - ly_u))

    M_inv = cv2.invertAffineTransform(M_rot)

    def _inv(x: float, y: float) -> Tuple[float, float]:
        return (
            float(M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]),
            float(M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]),
        )

    lx, ly = _inv(lx_u, ly_u)
    rx, ry = _inv(rx_u, ry_u)
    hx, hy = 0.5 * (lx + rx), 0.5 * (ly + ry)

    fx, fy = (ry - ly), -(rx - lx)
    eye_perp = math.atan2(fy, fx)
    mid_ang = -0.5 * math.pi + tilt_cw_rad
    d_ang = wrap_rad_pm_pi(eye_perp - mid_ang)
    head_ang_img_rad = wrap_rad_pm_pi(mid_ang + 0.5 * float(np.clip(d_ang, -math.radians(8.0), math.radians(8.0))))

    return {
        "hx": hx,
        "hy": hy,
        "lx": lx,
        "ly": ly,
        "rx": rx,
        "ry": ry,
        "iod": iod,
        "head_ang_img_rad": head_ang_img_rad,
        "sil": sil,
        "thr": thr,
    }


# ---------------------------------------------------------------------------
# Head-Stabilized Coordinate Transforms & 3-DOF Rigid Head Tracking
# ---------------------------------------------------------------------------
def _pose_to_M_stab2canon(hx: float, hy: float, ang_img_rad: float, iod_px: float) -> np.ndarray:
    """Affine 2x3 matrix mapping head-stabilized (xs, ys) [IOD=STAB_IOD, upright] -> canonical (u, v)."""
    s_e = STAB_IOD / iod_px
    inv_s = 1.0 / s_e
    ca = math.cos(ang_img_rad)
    sa = math.sin(ang_img_rad)
    a00 = -sa * inv_s
    a01 = -ca * inv_s
    a10 = ca * inv_s
    a11 = -sa * inv_s
    tx = hx - a00 * STAB_CX - a01 * STAB_CY
    ty = hy - a10 * STAB_CX - a11 * STAB_CY
    return np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float32)


def _track_head_pose(
    arr_canon: np.ndarray,
    is_flash: np.ndarray,
    fdiff: np.ndarray,
    ref_med: np.ndarray,
    anat: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track 3-DOF rigid head pose via eye-masked Euclidean ECC + fast FFT global re-locking."""
    n, ch, cw = arr_canon.shape
    iod = float(anat["iod"])
    scale = HEAD_WORK_IOD / iod
    tw = max(HEAD_TPL_W, int(round(cw * scale)))
    th = max(HEAD_TPL_H, int(round(ch * scale)))

    hx0 = float(anat["hx"]) * scale
    hy0 = float(anat["hy"]) * scale
    ang0 = float(anat["head_ang_img_rad"])

    def pose_to_M(hx: float, hy: float, ang: float) -> np.ndarray:
        ca, sa = math.cos(ang), math.sin(ang)
        return np.array(
            [
                [-sa, -ca, hx + HEAD_TPL_CX * sa + HEAD_TPL_CY * ca],
                [ca, -sa, hy - HEAD_TPL_CX * ca + HEAD_TPL_CY * sa],
            ],
            dtype=np.float32,
        )

    def M_to_pose(M: np.ndarray) -> Tuple[float, float, float]:
        ang = math.atan2(-float(M[0, 0]), float(M[1, 0]))
        hx = float(M[0, 0] * HEAD_TPL_CX + M[0, 1] * HEAD_TPL_CY + M[0, 2])
        hy = float(M[1, 0] * HEAD_TPL_CX + M[1, 1] * HEAD_TPL_CY + M[1, 2])
        return hx, hy, ang

    def compose_M(M_cur: np.ndarray, dM: np.ndarray) -> np.ndarray:
        A = np.vstack([M_cur, [0.0, 0.0, 1.0]]).astype(np.float64)
        B = np.vstack([dM, [0.0, 0.0, 1.0]]).astype(np.float64)
        C = (A @ B)[:2]
        ang = math.atan2(-float(C[0, 0]), float(C[1, 0]))
        hx = float(C[0, 0] * HEAD_TPL_CX + C[0, 1] * HEAD_TPL_CY + C[0, 2])
        hy = float(C[1, 0] * HEAD_TPL_CX + C[1, 1] * HEAD_TPL_CY + C[1, 2])
        return pose_to_M(hx, hy, ang)

    ref_sm = cv2.resize(ref_med, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
    M0 = pose_to_M(hx0, hy0, ang0)
    tpl = cv2.warpAffine(
        ref_sm, M0, (HEAD_TPL_W, HEAD_TPL_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Rigid cranium/snout mask preserving central forehead bridge while excluding protruding eyeballs, barbels, and gills
    yy, xx = np.mgrid[0:HEAD_TPL_H, 0:HEAD_TPL_W].astype(np.float32)
    mask = np.zeros((HEAD_TPL_H, HEAD_TPL_W), dtype=np.uint8)
    mask[(((xx - HEAD_TPL_CX) / 86.0) ** 2 + ((yy - (HEAD_TPL_CY + 8.0)) / 98.0) ** 2) <= 1.0] = 255
    for ex_t in (HEAD_TPL_CX - 0.50 * HEAD_WORK_IOD, HEAD_TPL_CX + 0.50 * HEAD_WORK_IOD):
        mask[(((xx - ex_t) / 40.3) ** 2 + ((yy - HEAD_TPL_CY) / 50.6) ** 2) <= 1.0] = 0
    mask[(np.abs(xx - HEAD_TPL_CX) > 0.36 * HEAD_WORK_IOD) & (np.abs(yy - HEAD_TPL_CY) <= 0.48 * HEAD_WORK_IOD)] = 0
    mask[yy < (HEAD_TPL_CY - 92.0)] = 0
    mask[(yy > (HEAD_TPL_CY + 45.0)) & (np.abs(xx - HEAD_TPL_CX) > 42.0)] = 0

    # Zero-DC band-pass feature: invariant to smooth spotlight ramps while retaining soft-focus cranial contour
    def feat(im: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(im, (0, 0), sigmaX=1.2) - cv2.GaussianBlur(im, (0, 0), sigmaX=18.0)

    tpl_f = feat(tpl)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1.5e-4)

    # Precompute fast 1/3-scale unmasked FFT template bank across [-54, +54] deg
    c_div = 3.0
    cw_t = int(round(HEAD_TPL_W / c_div))
    ch_t = int(round(HEAD_TPL_H / c_div))
    t_mean = float(tpl_f[mask > 0].mean())
    tpl_c = cv2.resize((tpl_f - t_mean) * (mask > 0), (cw_t, ch_t), interpolation=cv2.INTER_AREA).astype(np.float32)
    rot_bank: List[Tuple[float, np.ndarray]] = []
    for da in np.arange(-54.0, 54.1, 6.0):
        Mr = cv2.getRotationMatrix2D((cw_t * 0.5, ch_t * 0.5), float(da), 1.0)
        rt = cv2.warpAffine(tpl_c, Mr, (cw_t, ch_t), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        rot_bank.append((float(da), rt))

    def global_relock(cur_sm: np.ndarray) -> Tuple[float, Tuple[float, float, float]]:
        cw_i = max(cw_t + 4, int(round(tw / c_div)))
        ch_i = max(ch_t + 4, int(round(th / c_div)))
        cur_f = feat(cur_sm)
        cur_c = cv2.resize(cur_f, (cw_i, ch_i), interpolation=cv2.INTER_AREA).astype(np.float32)
        pad = max(cw_t, ch_t) // 2
        cur_p = cv2.copyMakeBorder(cur_c, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
        best_sc = -1e9
        best_pose = (hx0, hy0, ang0)
        dv_hc = HEAD_TPL_CY - HEAD_TPL_H * 0.5
        for da, rt in rot_bank:
            res = cv2.matchTemplate(cur_p, rt, cv2.TM_CCOEFF_NORMED)
            _, mx, _, mloc = cv2.minMaxLoc(res)
            if mx > best_sc:
                best_sc = float(mx)
                ang_cand = wrap_rad_pm_pi(ang0 - math.radians(da))
                cx_box = (mloc[0] - pad + cw_t * 0.5) * c_div
                cy_box = (mloc[1] - pad + ch_t * 0.5) * c_div
                best_pose = (
                    cx_box - dv_hc * math.cos(ang_cand),
                    cy_box - dv_hc * math.sin(ang_cand),
                    ang_cand,
                )
        return best_sc, best_pose

    m_bool = mask > 0
    tpl_v = tpl_f[m_bool]
    tpl_v = (tpl_v - float(tpl_v.mean()))
    tpl_vn = float(np.linalg.norm(tpl_v)) + 1e-8

    def _patch_zncc(cur_sm: np.ndarray, M_pose: np.ndarray) -> float:
        patch = cv2.warpAffine(
            cur_sm, M_pose, (HEAD_TPL_W, HEAD_TPL_H),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pv = feat(patch)[m_bool]
        pv = pv - float(pv.mean())
        return float(np.dot(tpl_v, pv) / (tpl_vn * (float(np.linalg.norm(pv)) + 1e-8)))

    def ecc_step(cur_sm: np.ndarray, M_init: np.ndarray) -> Tuple[float, np.ndarray]:
        M_now = M_init.copy()
        cc_best = _patch_zncc(cur_sm, M_now)
        for _ in range(2):
            patch = cv2.warpAffine(
                cur_sm, M_now, (HEAD_TPL_W, HEAD_TPL_H),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            pf = feat(patch)
            dM = np.eye(2, 3, dtype=np.float32)
            try:
                cc, dM = cv2.findTransformECC(tpl_f, pf, dM, cv2.MOTION_EUCLIDEAN, criteria, mask, 5)
            except cv2.error:
                break
            M_cand = compose_M(M_now, dM)
            cc_cand = _patch_zncc(cur_sm, M_cand)
            if cc_cand > cc_best + 1e-4:
                M_now = M_cand
                cc_best = cc_cand
            else:
                break
            if math.hypot(float(dM[0, 2]), float(dM[1, 2])) < 0.6 and abs(math.atan2(float(dM[1, 0]), float(dM[0, 0]))) < 0.006:
                break
        return cc_best, M_now

    hx_out = np.full(n, np.nan, dtype=np.float64)
    hy_out = np.full(n, np.nan, dtype=np.float64)
    ang_out = np.full(n, np.nan, dtype=np.float64)
    cc_out = np.full(n, np.nan, dtype=np.float64)

    M_cur = M0.copy()
    need_relock = False
    for t in range(n):
        if is_flash[t]:
            need_relock = True
            continue
        cur_sm = cv2.resize(arr_canon[t], (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)

        cc, M_try = ecc_step(cur_sm, M_cur)
        if need_relock or cc < 0.65:
            _, (rx_g, ry_g, ra_g) = global_relock(cur_sm)
            M_g = pose_to_M(rx_g, ry_g, ra_g)
            cc2, M_g2 = ecc_step(cur_sm, M_g)
            if cc2 > cc + 0.03:
                cc, M_try = cc2, M_g2
        need_relock = False

        if cc >= 0.54:
            M_cur = M_try
        else:
            need_relock = True

        hx_t, hy_t, ang_t = M_to_pose(M_try)
        hx_out[t] = hx_t / scale
        hy_out[t] = hy_t / scale
        ang_out[t] = ang_t
        cc_out[t] = cc

    # Detect struggle / severe motion-blur frames (never interpolate across them!)
    valid_nf = ~is_flash
    fd_v = fdiff[valid_nf & np.isfinite(fdiff)]
    med_fd = float(np.median(fd_v)) if len(fd_v) else 1.0
    mad_fd = float(np.median(np.abs(fd_v - med_fd))) if len(fd_v) else 0.3
    fd_spike_thr = max(6.5, med_fd + 9.0 * max(0.3, mad_fd))

    step_px = np.zeros(n, dtype=np.float64)
    step_deg = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        if valid_nf[t] and valid_nf[t - 1] and np.isfinite(hx_out[t]) and np.isfinite(hx_out[t - 1]):
            step_px[t] = math.hypot(hx_out[t] - hx_out[t - 1], hy_out[t] - hy_out[t - 1])
            step_deg[t] = abs(math.degrees(wrap_rad_pm_pi(float(ang_out[t] - ang_out[t - 1]))))

    is_struggle = np.zeros(n, dtype=bool)
    for t in range(n):
        if is_flash[t]:
            continue
        cc_t = float(cc_out[t]) if np.isfinite(cc_out[t]) else 0.0
        fd_t = float(fdiff[t]) if np.isfinite(fdiff[t]) else 0.0
        if cc_t < HEAD_STRUGGLE_CORR_THR:
            is_struggle[t] = True
        elif fd_t > fd_spike_thr and (cc_t < 0.85 or step_px[t] > 0.12 * iod or step_deg[t] > 6.0):
            is_struggle[t] = True

    # Bridge isolated 1-frame non-struggle blips inside a struggle burst
    for t in range(1, n - 1):
        if valid_nf[t] and is_struggle[t - 1] and is_struggle[t + 1]:
            is_struggle[t] = True

    for arr_m in (hx_out, hy_out, ang_out):
        arr_m[is_flash | is_struggle] = np.nan

    return hx_out, hy_out, ang_out, cc_out, is_struggle


def _build_head_stabilized_summary(
    arr_canon: np.ndarray,
    is_flash: np.ndarray,
    is_struggle: np.ndarray,
    head_x_c: np.ndarray,
    head_y_c: np.ndarray,
    head_ang_c: np.ndarray,
    head_corr: np.ndarray,
    iod_px: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp clean frames into upright head-stabilized coordinates (IOD=STAB_IOD) for median & eye refinement."""
    n = arr_canon.shape[0]
    good = np.where((~is_flash) & (~is_struggle) & np.isfinite(head_x_c) & (head_corr >= 0.80))[0]
    if len(good) < 5:
        good = np.where((~is_flash) & (~is_struggle) & np.isfinite(head_x_c))[0]
    samp = good[np.linspace(0, len(good) - 1, min(65, len(good)), dtype=int)]

    warps: List[np.ndarray] = []
    for t in samp:
        M_s2c = _pose_to_M_stab2canon(float(head_x_c[t]), float(head_y_c[t]), float(head_ang_c[t]), iod_px)
        wfr = cv2.warpAffine(
            arr_canon[t], M_s2c, (STAB_W, STAB_H),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        warps.append(wfr)

    stack = np.stack(warps, axis=0)
    med_stab = np.median(stack, axis=0).astype(np.float32)
    # High-pass each warped frame before range estimation so spotlight shifts across struggles do not look like motion
    stack_hp = np.stack([w - cv2.GaussianBlur(w, (0, 0), 22.0) for w in warps], axis=0)
    eye_motion = (np.percentile(stack_hp, 95, axis=0) - np.percentile(stack_hp, 5, axis=0)).astype(np.float32)
    return med_stab, eye_motion, samp


def _refine_head_symmetry(
    ref_med: np.ndarray,
    hx0: float,
    hy0: float,
    ang0_img_rad: float,
    iod0: float,
) -> Tuple[float, float, float]:
    """Refine head sagittal midline offset & tilt via bilateral mirror ZNCC of cranial DoG features."""
    W_s, H_s = 360, 360
    CX_s, CY_s = 180.0, 190.0
    inv_s = iod0 / STAB_IOD

    def _warp_s(hx: float, hy: float, ang: float) -> np.ndarray:
        ca, sa = math.cos(ang), math.sin(ang)
        a00, a01 = -sa * inv_s, -ca * inv_s
        a10, a11 = ca * inv_s, -sa * inv_s
        M = np.array(
            [[a00, a01, hx - a00 * CX_s - a01 * CY_s], [a10, a11, hy - a10 * CX_s - a11 * CY_s]],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            ref_med, M, (W_s, H_s), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float32)

    best_sc = -1e9
    best_du, best_da = 0.0, 0.0
    for step_a, rng_a, step_u, rng_u in ((2.0, 12.0, 4.0, 40.0), (0.5, 2.5, 1.0, 5.0)):
        b_da0, b_du0 = best_da, best_du
        for da_deg in np.arange(b_da0 - rng_a, b_da0 + rng_a + 1e-6, step_a):
            w_im = _warp_s(hx0, hy0, ang0_img_rad + math.radians(float(da_deg)))
            f = cv2.GaussianBlur(w_im, (0, 0), 2.0) - cv2.GaussianBlur(w_im, (0, 0), 26.0)
            for du in np.arange(b_du0 - rng_u, b_du0 + rng_u + 1e-6, step_u):
                xc = int(round(CX_s + float(du)))
                hw = min(125, xc - 4, W_s - 4 - xc)
                if hw < 70:
                    continue
                y0, y1 = int(CY_s - 130), int(CY_s + 60)
                L_h = f[y0:y1, xc - hw : xc]
                R_h = f[y0:y1, xc : xc + hw][:, ::-1]
                lv = L_h - float(L_h.mean())
                rv = R_h - float(R_h.mean())
                sc = float(np.dot(lv.ravel(), rv.ravel()) / (np.linalg.norm(lv) * np.linalg.norm(rv) + 1e-8))
                if sc > best_sc:
                    best_sc = sc
                    best_du = float(du)
                    best_da = float(da_deg)

    ang_new = wrap_rad_pm_pi(ang0_img_rad + math.radians(best_da))
    ca1, sa1 = math.cos(ang_new), math.sin(ang_new)
    hx_new = hx0 + best_du * inv_s * (-sa1)
    hy_new = hy0 + best_du * inv_s * ca1
    return hx_new, hy_new, ang_new


def _calibrate_symmetric_eyeballs(
    med_stab: np.ndarray,
    eye_motion: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Locate bilaterally symmetric eye pivots (STAB_CX +- d_eye, y_eye) and RPE half-ellipse (a_eye, b_rpe)."""
    a_eye = 0.31 * STAB_IOD  # 49.6 px A-P semi-major along iris/pupil chord
    b_rpe = 0.62 * a_eye     # 30.8 px M-L medial dark-RPE half-ellipse semi-minor
    yy, xx = np.mgrid[-58:59, -58:59].astype(np.float32)
    rho = np.hypot(xx / b_rpe, yy / a_eye)

    d_m = cv2.GaussianBlur(med_stab, (0, 0), 36.0) - cv2.GaussianBlur(med_stab, (0, 0), 2.0)
    g_m = _grad_mag(cv2.GaussianBlur(med_stab, (0, 0), 1.5))

    y_lo = max(62, int(round(STAB_CY - 22)))
    y_hi = min(STAB_H - 62, int(round(STAB_CY + 22)))
    mot_roi = eye_motion[y_lo:y_hi, int(STAB_CX - 140) : int(STAB_CX + 140)]
    has_motion = mot_roi.size > 0 and float(np.percentile(mot_roi, 98)) > 10.0

    best_sc = -1e9
    best_pair = (91.0, STAB_CY)
    for ye in range(y_lo, y_hi + 1, 2):
        for de in range(84, 97, 2):
            sc_tot = 0.0
            for s_lat in (-1.0, +1.0):
                cx = STAB_CX + s_lat * float(de)
                p_dk = cv2.getRectSubPix(d_m, (117, 117), (float(cx), float(ye)))
                p_gr = cv2.getRectSubPix(g_m, (117, 117), (float(cx), float(ye)))
                m_rt = (rho <= 0.88) & (s_lat * xx <= 0.05 * b_rpe) & (yy < 0)
                m_rb = (rho <= 0.88) & (s_lat * xx <= 0.05 * b_rpe) & (yy > 0)
                m_cor = (rho <= 1.05) & (s_lat * xx >= 0.20 * b_rpe)
                m_ant = (rho >= 0.55) & (rho <= 1.10) & (yy <= -0.35 * a_eye) & (s_lat * xx >= -0.55 * b_rpe)
                m_pos = (rho >= 0.55) & (rho <= 1.10) & (yy >= 0.35 * a_eye) & (s_lat * xx >= -0.55 * b_rpe)
                rt = float(p_dk[m_rt].mean())
                rb = float(p_dk[m_rb].mean())
                g_bal = math.sqrt(max(0.0, float(p_gr[m_ant].mean())) * max(0.0, float(p_gr[m_pos].mean())))
                sc_side = 0.95 * (0.5 * (rt + rb)) - 0.80 * abs(rt - rb) - 0.65 * float(p_dk[m_cor].mean()) + 0.55 * g_bal
                if has_motion:
                    p_rng = cv2.getRectSubPix(eye_motion, (117, 117), (float(cx), float(ye)))
                    m_bal = math.sqrt(max(0.0, float(p_rng[m_ant].mean())) * max(0.0, float(p_rng[m_pos].mean())))
                    sc_side += 1.6 * m_bal
                sc_tot += sc_side
            sc_tot -= 0.09 * ((float(de) - 91.0) ** 2) + 0.04 * ((float(ye) - STAB_CY) ** 2)
            if sc_tot > best_sc:
                best_sc = sc_tot
                best_pair = (float(de), float(ye))
    return best_pair[0], best_pair[1], a_eye, b_rpe


def _fit_iris_chord_near_eye(
    med_stab: np.ndarray,
    cx_piv: float,
    cy_piv: float,
    s_lat: float,
    a_eye: float,
    b_rpe: float,
) -> Tuple[float, float, float]:
    """Fit resting straight iris/pupil chord midpoint (cx_ch, cy_ch) and optical-axis angle phi0_deg."""
    bg = cv2.GaussianBlur(med_stab, (0, 0), 36.0)
    sm = cv2.GaussianBlur(med_stab, (0, 0), 1.5)
    dk = bg - sm
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)

    us = np.linspace(-34.0, 28.0, 32, dtype=np.float32)
    vs = np.linspace(-56.0, 56.0, 57, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    rho_rpe = np.hypot(uu / b_rpe, vv / a_eye)

    m_rpe = (uu <= -2.0) & (uu >= -b_rpe) & (rho_rpe <= 0.96)
    m_rpe_top = m_rpe & (vv > 0)
    m_rpe_bot = m_rpe & (vv < 0)
    m_rpe_edge = (uu >= -12.0) & (uu <= -2.0) & (np.abs(vv) <= 0.85 * a_eye)
    m_lat_wing = (uu >= 3.0) & (uu <= 20.0) & (np.abs(vv) >= 0.30 * a_eye) & (np.abs(vv) <= 0.90 * a_eye)
    m_lat_far = (uu >= 16.0) & (uu <= 28.0) & (np.abs(vv) <= 0.45 * a_eye)
    m_lat = m_lat_wing | m_lat_far
    m_edge_wing = (np.abs(uu) <= 4.0) & (np.abs(vv) >= 0.25 * a_eye) & (np.abs(vv) <= 0.90 * a_eye)
    m_edge_all = (np.abs(uu) <= 4.0) & (np.abs(vv) <= 0.90 * a_eye)
    m_tips_out = (uu >= -8.0) & (uu <= 10.0) & (np.abs(vv) >= 0.98 * a_eye) & (np.abs(vv) <= 1.16 * a_eye)

    phi_prior = -12.0 if s_lat < 0 else 12.0

    def _eval(cx: float, cy: float, phi_d: float) -> float:
        pr = math.radians(phi_d)
        ax, ay = -math.sin(pr), -math.cos(pr)
        lx, ly = s_lat * math.cos(pr), -s_lat * math.sin(pr)
        g_lat = gx * lx + gy * ly
        mx = (uu * lx + vv * ax + float(cx)).astype(np.float32)
        my = (uu * ly + vv * ay + float(cy)).astype(np.float32)
        p_dk = cv2.remap(dk, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p_gl = cv2.remap(g_lat, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rt = float(p_dk[m_rpe_top].mean())
        rb = float(p_dk[m_rpe_bot].mean())
        rmin = min(rt, rb)
        re = float(p_dk[m_rpe_edge].mean())
        lm = float(p_dk[m_lat].mean())
        tm = float(p_dk[m_tips_out].mean())
        ew = float(p_gl[m_edge_wing].mean())
        ea = float(p_gl[m_edge_all].mean())
        dlat = s_lat * (cx - cx_piv)
        sc = (
            0.70 * (0.5 * (rt + rb) - lm)
            + 0.50 * (rmin - lm)
            + 0.35 * re
            - 0.50 * max(0.0, tm)
            + 0.70 * ew
            + 0.25 * ea
        )
        sc -= 0.06 * ((phi_d - phi_prior) ** 2) + 0.06 * ((cy - cy_piv) ** 2) + 0.03 * ((dlat - 8.0) ** 2)
        return sc

    best_s = -1e9
    best_p = (cx_piv + s_lat * 8.0, cy_piv, phi_prior)
    for phi_d in range(int(phi_prior - 18), int(phi_prior + 19), 3):
        for dcy in range(-8, 9, 2):
            for dlat in range(-4, 17, 2):
                cx = cx_piv + s_lat * float(dlat)
                sc = _eval(cx, cy_piv + float(dcy), float(phi_d))
                if sc > best_s:
                    best_s = sc
                    best_p = (cx, cy_piv + float(dcy), float(phi_d))

    cx0, cy0, phi0 = best_p
    best_s = -1e9
    for phi_d in np.arange(phi0 - 3.0, phi0 + 3.5, 1.0):
        for dcy in range(-2, 3, 1):
            for dcx in range(-2, 3, 1):
                sc = _eval(cx0 + float(dcx), cy0 + float(dcy), float(phi_d))
                if sc > best_s:
                    best_s = sc
                    best_p = (cx0 + float(dcx), cy0 + float(dcy), float(phi_d))
    return float(best_p[0]), float(best_p[1]), float(best_p[2])


# ---------------------------------------------------------------------------
# Zero-Shrinkage Polar-Sector Bilateral Eye Rotation Tracker
# ---------------------------------------------------------------------------
def _grad_mag(patch: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _track_single_eye_polar(
    arr_canon: np.ndarray,
    is_flash: np.ndarray,
    is_struggle: np.ndarray,
    head_x_c: np.ndarray,
    head_y_c: np.ndarray,
    head_ang_c: np.ndarray,
    warp_iod_px: float,
    med_stab: np.ndarray,
    eye: EyeModel,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Track single eye rotation via polar-sector circular-shift matching over RPE+lens+cornea."""
    n = arr_canon.shape[0]
    valid_idx = np.where((~is_flash) & (~is_struggle) & np.isfinite(head_x_c))[0]

    a_eye = eye.semi_major_s
    b_eye = eye.semi_minor_s
    n_r = 28
    n_th = 720  # 0.5 deg angular resolution
    rs = np.linspace(0.12 * a_eye, 1.05 * a_eye, n_r, dtype=np.float32)
    thetas = np.linspace(-180.0, 180.0, n_th, endpoint=False, dtype=np.float32)
    rad = np.deg2rad(thetas)

    # Unit polar offsets in head-stabilized frame: theta=0 is outward (s_lat, 0); +theta is CCW
    ux_grid = (rs[:, None] * (eye.sign_lat * np.cos(rad[None, :]))).astype(np.float32)
    uy_grid = (rs[:, None] * (-eye.sign_lat * np.sin(rad[None, :]))).astype(np.float32)

    def _extract_polar_strip(t: int, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
        M_s2c = _pose_to_M_stab2canon(float(head_x_c[t]), float(head_y_c[t]), float(head_ang_c[t]), warp_iod_px)
        xs = ux_grid + float(eye.cx_s + ox)
        ys = uy_grid + float(eye.cy_s + oy)
        gu = (M_s2c[0, 0] * xs + M_s2c[0, 1] * ys + M_s2c[0, 2]).astype(np.float32)
        gv = (M_s2c[1, 0] * xs + M_s2c[1, 1] * ys + M_s2c[1, 2]).astype(np.float32)
        return cv2.remap(arr_canon[t], gu, gv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    def _polar_feats(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ps = cv2.GaussianBlur(p, (5, 3), 0)
        dth = np.roll(ps, -4, axis=1) - np.roll(ps, 4, axis=1)
        dr = cv2.Sobel(ps, cv2.CV_32F, 0, 1, ksize=3)
        return ps, dth, np.hypot(dth, dr)

    # Reference polar strip on session median
    gx_m = (ux_grid + float(eye.cx_s)).astype(np.float32)
    gy_m = (uy_grid + float(eye.cy_s)).astype(np.float32)
    med_strip = cv2.remap(med_stab, gx_m, gy_m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    if len(valid_idx) == 0:
        nan_a = np.full(n, np.nan, dtype=np.float64)
        return nan_a, nan_a.copy(), nan_a.copy(), nan_a.copy(), 0.0

    rho_grid = np.hypot((rs[:, None] * np.cos(rad[None, :])) / b_eye, (rs[:, None] * np.sin(rad[None, :])) / a_eye).astype(np.float32)
    r_ell_w = np.exp(-0.5 * ((rho_grid - 0.72) / 0.35) ** 2) * (rho_grid <= 1.10)
    sec_base = np.abs(thetas) <= 135.0
    th_w = np.clip(1.0 - (np.abs(thetas) / 140.0) ** 4, 0.0, 1.0)[None, :].astype(np.float32)
    W_base = (r_ell_w * th_w).astype(np.float32)
    W_base[:, ~sec_base] = 0.0

    # Pick crisp initial reference frame near median posture
    cand_frames = valid_idx[np.linspace(0, len(valid_idx) - 1, min(80, len(valid_idx)), dtype=int)]
    best_ref_t = int(cand_frames[0])
    best_ref_sc = 1e12
    for t in cand_frames:
        p_t = _extract_polar_strip(int(t))
        diff = float(np.mean(np.abs((p_t - p_t.mean()) - (med_strip - med_strip.mean()))[:, sec_base]))
        if diff < best_ref_sc:
            best_ref_sc = diff
            best_ref_t = int(t)

    tpl0 = _extract_polar_strip(best_ref_t)

    def _build_shift_bank(p_tpl: np.ndarray, shift_bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ti0, td0, tg0 = _polar_feats(p_tpl)
        n_a = len(shift_bins)
        n_p = n_r * n_th
        vi = np.zeros((n_a, n_p), dtype=np.float32)
        vd = np.zeros((n_a, n_p), dtype=np.float32)
        vg = np.zeros((n_a, n_p), dtype=np.float32)
        wm = np.zeros((n_a, n_p), dtype=np.float32)
        cur_ok = (np.abs(thetas) <= 140.0)[None, :]

        for k, sb in enumerate(shift_bins):
            sb_i = int(sb)
            ri = np.roll(ti0, sb_i, axis=1)
            rd = np.roll(td0, sb_i, axis=1)
            rg = np.roll(tg0, sb_i, axis=1)
            rw = np.roll(W_base, sb_i, axis=1) * cur_ok
            m_b = (rw > 1e-4).ravel()
            w_b = rw.ravel()[m_b]
            w_b = w_b / max(1e-8, float(w_b.sum()))
            sw_b = np.sqrt(w_b)

            def _prep(arr_f: np.ndarray) -> np.ndarray:
                v = arr_f.ravel()[m_b]
                v_c = v - float(np.dot(v, w_b))
                v_w = v_c * sw_b
                return v_w / max(1e-8, float(np.linalg.norm(v_w)))

            wm[k, m_b] = sw_b
            vi[k, m_b] = _prep(ri)
            vd[k, m_b] = _prep(rd)
            vg[k, m_b] = _prep(rg)
        return vi, vd, vg, wm

    def _score_bank(p_cur: np.ndarray, vi: np.ndarray, vd: np.ndarray, vg: np.ndarray, wm: np.ndarray) -> np.ndarray:
        ci_m, cd_m, cg_m = _polar_feats(p_cur)
        ci = ci_m.ravel()
        cd = cd_m.ravel()
        cg = cg_m.ravel()
        w_sq = wm * wm
        mi = w_sq @ ci
        md = w_sq @ cd
        mg = w_sq @ cg
        ni = (vi * wm) @ ci
        nd = (vd * wm) @ cd
        ng = (vg * wm) @ cg
        ci2 = w_sq @ (ci * ci) - mi * mi
        cd2 = w_sq @ (cd * cd) - md * md
        cg2 = w_sq @ (cg * cg) - mg * mg
        zi = ni / np.sqrt(np.maximum(1e-8, ci2))
        zd = nd / np.sqrt(np.maximum(1e-8, cd2))
        zg = ng / np.sqrt(np.maximum(1e-8, cg2))
        return 0.35 * zi + 0.45 * zd + 0.20 * zg

    # Stage 1: Coarse pass (-45..+45 deg, step 1.5 deg = 3 bins) to synthesize sharp polar template
    coarse_bins = np.arange(-90, 91, 3, dtype=np.int32)
    coarse_deg = coarse_bins.astype(np.float64) * 0.5
    vi1, vd1, vg1, wm1 = _build_shift_bank(tpl0, coarse_bins)
    ang_s1 = np.full(n, np.nan, dtype=np.float64)
    sc_s1 = np.full(n, np.nan, dtype=np.float64)
    for t in valid_idx:
        p_t = _extract_polar_strip(int(t))
        scores = _score_bank(p_t, vi1, vd1, vg1, wm1)
        bi = int(np.argmax(scores))
        ang_s1[t] = float(coarse_deg[bi])
        sc_s1[t] = float(scores[bi])

    med_s1 = float(np.nanmedian(ang_s1))
    good_s1 = valid_idx[np.isfinite(sc_s1[valid_idx]) & (sc_s1[valid_idx] >= np.nanpercentile(sc_s1[valid_idx], 40))]
    if len(good_s1) >= 5:
        ord_s1 = good_s1[np.argsort(np.abs(ang_s1[good_s1] - med_s1))[:20]]
        aligned_strips = []
        for t in ord_s1:
            p_t = _extract_polar_strip(int(t))
            p_norm = (p_t - float(p_t.mean())) * (float(med_strip.std()) / max(1e-4, float(p_t.std()))) + float(med_strip.mean())
            d_bins = int(round(2.0 * float(ang_s1[t] - med_s1)))
            aligned_strips.append(np.roll(p_norm, -d_bins, axis=1))
        tpl_sharp = np.median(np.stack(aligned_strips, axis=0), axis=0).astype(np.float32)
    else:
        tpl_sharp = tpl0
        med_s1 = 0.0

    # Resting anatomical optical-axis angle from oriented iris-chord baseline
    phi0_deg = math.degrees(eye.theta0_rel_head_rad)

    # Stage 2: Fine 0.5-deg circular-shift bank (-46..+46 deg) + 5-point pivot offset refinement
    fine_step = 0.5
    fine_bins = np.arange(-92, 93, 1, dtype=np.int32)
    fine_grid = fine_bins.astype(np.float64) * fine_step
    vi_all, vd_all, vg_all, wm_all = _build_shift_bank(tpl_sharp, fine_bins)
    coarse_indices = np.arange(0, len(fine_grid), 3)
    vi_c, vd_c, vg_c, wm_c = vi_all[coarse_indices], vd_all[coarse_indices], vg_all[coarse_indices], wm_all[coarse_indices]

    shift_step = 2.5
    offsets = [(0.0, 0.0), (shift_step, 0.0), (-shift_step, 0.0), (0.0, shift_step), (0.0, -shift_step)]

    bd_out = np.full(n, np.nan, dtype=np.float64)
    corrs_out = np.full(n, np.nan, dtype=np.float64)
    ox_out = np.full(n, np.nan, dtype=np.float64)
    oy_out = np.full(n, np.nan, dtype=np.float64)

    for t in valid_idx:
        p0 = _extract_polar_strip(int(t), 0.0, 0.0)
        sc0 = _score_bank(p0, vi_c, vd_c, vg_c, wm_c)
        bi_c = int(coarse_indices[int(np.argmax(sc0))])
        f_lo = max(0, bi_c - 18)
        f_hi = min(len(fine_grid), bi_c + 19)

        vi_f, vd_f, vg_f, wm_f = vi_all[f_lo:f_hi], vd_all[f_lo:f_hi], vg_all[f_lo:f_hi], wm_all[f_lo:f_hi]
        best_fine_scores = _score_bank(p0, vi_f, vd_f, vg_f, wm_f)
        best_sc = float(np.max(best_fine_scores))
        best_ox, best_oy = 0.0, 0.0

        for ox, oy in offsets[1:]:
            po = _extract_polar_strip(int(t), ox, oy)
            so = _score_bank(po, vi_f, vd_f, vg_f, wm_f)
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

        bd_out[t] = bd
        corrs_out[t] = best_sc
        ox_out[t] = best_ox
        oy_out[t] = best_oy

    angs_out = np.full(n, np.nan, dtype=np.float64)
    ch_x_out = np.full(n, np.nan, dtype=np.float64)
    ch_y_out = np.full(n, np.nan, dtype=np.float64)
    if len(valid_idx):
        med_bd = float(np.nanmedian(bd_out[valid_idx]))
        dth_v = wrap_deg_pm180(bd_out[valid_idx] - med_bd)
        angs_out[valid_idx] = wrap_deg_pm180(phi0_deg + dth_v)
        dr = np.deg2rad(dth_v)
        cd = np.cos(dr)
        sd = np.sin(dr)
        px_v = eye.cx_s + ox_out[valid_idx]
        py_v = eye.cy_s + oy_out[valid_idx]
        ch_x_out[valid_idx] = px_v + eye.chord_dx_s * cd + eye.chord_dy_s * sd
        ch_y_out[valid_idx] = py_v - eye.chord_dx_s * sd + eye.chord_dy_s * cd

    return angs_out, corrs_out, ch_x_out, ch_y_out, phi0_deg


def track_eyes(
    arr_canon: np.ndarray,
    calib: SessionCalibration,
    head_x_c: np.ndarray,
    head_y_c: np.ndarray,
    head_ang_c: np.ndarray,
    is_struggle: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Track left and right eye rotations via polar RPE+cornea model and map landmarks to canonical coords."""
    n = calib.n_frames
    l_ang_deg, l_corr, l_cx_s, l_cy_s, l_phi0 = _track_single_eye_polar(
        arr_canon, calib.is_flash, is_struggle, head_x_c, head_y_c, head_ang_c,
        calib.warp_iod_px, calib.med_head_stab, calib.left_eye,
    )
    r_ang_deg, r_corr, r_cx_s, r_cy_s, r_phi0 = _track_single_eye_polar(
        arr_canon, calib.is_flash, is_struggle, head_x_c, head_y_c, head_ang_c,
        calib.warp_iod_px, calib.med_head_stab, calib.right_eye,
    )
    calib.left_eye.theta0_rel_head_rad = math.radians(l_phi0)
    calib.right_eye.theta0_rel_head_rad = math.radians(r_phi0)

    l_rel_deg = wrap_deg_pm180(l_ang_deg - np.nanmedian(l_ang_deg))
    r_rel_deg = wrap_deg_pm180(r_ang_deg - np.nanmedian(r_ang_deg))

    l_cx_c = np.full(n, np.nan, dtype=np.float64)
    l_cy_c = np.full(n, np.nan, dtype=np.float64)
    l_ax_c = np.full(n, np.nan, dtype=np.float64)
    l_ay_c = np.full(n, np.nan, dtype=np.float64)
    l_px_c = np.full(n, np.nan, dtype=np.float64)
    l_py_c = np.full(n, np.nan, dtype=np.float64)

    r_cx_c = np.full(n, np.nan, dtype=np.float64)
    r_cy_c = np.full(n, np.nan, dtype=np.float64)
    r_ax_c = np.full(n, np.nan, dtype=np.float64)
    r_ay_c = np.full(n, np.nan, dtype=np.float64)
    r_px_c = np.full(n, np.nan, dtype=np.float64)
    r_py_c = np.full(n, np.nan, dtype=np.float64)

    l_smaj_c = calib.left_eye.semi_major_s * (calib.warp_iod_px / STAB_IOD)
    l_smin_c = calib.left_eye.semi_minor_s * (calib.warp_iod_px / STAB_IOD)
    r_smaj_c = calib.right_eye.semi_major_s * (calib.warp_iod_px / STAB_IOD)
    r_smin_c = calib.right_eye.semi_minor_s * (calib.warp_iod_px / STAB_IOD)

    def _map_pt(M: np.ndarray, xs: float, ys: float) -> Tuple[float, float]:
        return float(M[0, 0] * xs + M[0, 1] * ys + M[0, 2]), float(M[1, 0] * xs + M[1, 1] * ys + M[1, 2])

    for t in range(n):
        if calib.is_flash[t] or is_struggle[t] or not np.isfinite(head_x_c[t]):
            continue
        M_s2c = _pose_to_M_stab2canon(float(head_x_c[t]), float(head_y_c[t]), float(head_ang_c[t]), calib.warp_iod_px)

        if np.isfinite(l_ang_deg[t]):
            al = math.radians(float(l_ang_deg[t]))
            ux, uy = -math.sin(al), -math.cos(al)
            cx_s, cy_s = float(l_cx_s[t]), float(l_cy_s[t])
            l_cx_c[t], l_cy_c[t] = _map_pt(M_s2c, cx_s, cy_s)
            l_ax_c[t], l_ay_c[t] = _map_pt(M_s2c, cx_s + calib.left_eye.radius_s * ux, cy_s + calib.left_eye.radius_s * uy)
            l_px_c[t], l_py_c[t] = _map_pt(M_s2c, cx_s - calib.left_eye.radius_s * ux, cy_s - calib.left_eye.radius_s * uy)

        if np.isfinite(r_ang_deg[t]):
            ar = math.radians(float(r_ang_deg[t]))
            ux, uy = -math.sin(ar), -math.cos(ar)
            cx_s, cy_s = float(r_cx_s[t]), float(r_cy_s[t])
            r_cx_c[t], r_cy_c[t] = _map_pt(M_s2c, cx_s, cy_s)
            r_ax_c[t], r_ay_c[t] = _map_pt(M_s2c, cx_s + calib.right_eye.radius_s * ux, cy_s + calib.right_eye.radius_s * uy)
            r_px_c[t], r_py_c[t] = _map_pt(M_s2c, cx_s - calib.right_eye.radius_s * ux, cy_s - calib.right_eye.radius_s * uy)

    def _ang_vel(ang: np.ndarray) -> np.ndarray:
        vel = np.full(n, np.nan, dtype=np.float64)
        for t in range(1, n - 1):
            if np.isfinite(ang[t - 1]) and np.isfinite(ang[t + 1]):
                vel[t] = float(wrap_deg_pm180(ang[t + 1] - ang[t - 1])) * (0.5 * calib.fps)
        return vel

    l_vel = _ang_vel(l_rel_deg)
    r_vel = _ang_vel(r_rel_deg)

    occ_mask = (~calib.is_flash) & (~is_struggle) & ((l_corr < EYE_OCCLUDED_CORR_THR) | (r_corr < EYE_OCCLUDED_CORR_THR))
    bad_mask = calib.is_flash | is_struggle | occ_mask
    for arr_m in (
        l_ang_deg, r_ang_deg, l_rel_deg, r_rel_deg, l_vel, r_vel,
        l_cx_c, l_cy_c, l_ax_c, l_ay_c, l_px_c, l_py_c,
        r_cx_c, r_cy_c, r_ax_c, r_ay_c, r_px_c, r_py_c,
    ):
        arr_m[bad_mask] = np.nan

    return {
        "l_cx_c": l_cx_c,
        "l_cy_c": l_cy_c,
        "l_ax_c": l_ax_c,
        "l_ay_c": l_ay_c,
        "l_px_c": l_px_c,
        "l_py_c": l_py_c,
        "l_smaj_c": np.full(n, l_smaj_c, dtype=np.float64),
        "l_smin_c": np.full(n, l_smin_c, dtype=np.float64),
        "l_ang_deg": l_ang_deg,
        "l_rel_deg": l_rel_deg,
        "l_vel_deg_s": l_vel,
        "l_corr": l_corr,
        "r_cx_c": r_cx_c,
        "r_cy_c": r_cy_c,
        "r_ax_c": r_ax_c,
        "r_ay_c": r_ay_c,
        "r_px_c": r_px_c,
        "r_py_c": r_py_c,
        "r_smaj_c": np.full(n, r_smaj_c, dtype=np.float64),
        "r_smin_c": np.full(n, r_smin_c, dtype=np.float64),
        "r_ang_deg": r_ang_deg,
        "r_rel_deg": r_rel_deg,
        "r_vel_deg_s": r_vel,
        "r_corr": r_corr,
        "eye_occ": occ_mask,
    }


# ---------------------------------------------------------------------------
# End-to-End Session Calibration, DataFrame Assembly, QC & Video Rendering
# ---------------------------------------------------------------------------
def calibrate_session(video_path: Path, cache_dir: Path, save_overlay: bool = True) -> Tuple[SessionCalibration, np.ndarray]:
    width, height, fps, n_frames, is_mono, arr_raw, is_flash, means_arr = _detect_flashes_and_read_frames(video_path)
    stim_epoch = _assign_stim_epochs(is_flash)
    fdiff_raw = _compute_frame_diff(arr_raw, is_flash)
    burst_start, ref_med_raw = _select_quiet_reference_burst(arr_raw, is_flash, means_arr, fdiff_raw)

    k_rot = _determine_cardinal_orientation(ref_med_raw)
    if k_rot == 0:
        arr_canon = arr_raw
        ref_med = ref_med_raw
    else:
        arr_canon = np.stack([rotate_image_cardinal(arr_raw[i], k_rot) for i in range(n_frames)], axis=0)
        ref_med = rotate_image_cardinal(ref_med_raw, k_rot)
    canon_h, canon_w = arr_canon.shape[1], arr_canon.shape[2]

    anat = _calibrate_anatomy_from_ref(ref_med)
    warp_iod_px = float(anat["iod"])
    hx_sym, hy_sym, ang_sym = _refine_head_symmetry(
        ref_med, float(anat["hx"]), float(anat["hy"]), float(anat["head_ang_img_rad"]), warp_iod_px,
    )
    radius_s = 0.30 * STAB_IOD

    M_s2c0 = _pose_to_M_stab2canon(hx_sym, hy_sym, ang_sym, warp_iod_px)
    med_stab0 = cv2.warpAffine(
        ref_med, M_s2c0, (STAB_W, STAB_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    d_eye0, y_eye0, a_eye0, b_rpe0 = _calibrate_symmetric_eyeballs(med_stab0, np.zeros_like(med_stab0))
    b_cor0 = 0.58 * b_rpe0
    lp0_x, lp0_y = STAB_CX - d_eye0, y_eye0
    rp0_x, rp0_y = STAB_CX + d_eye0, y_eye0
    l_ch_x, l_ch_y, l_phi0 = _fit_iris_chord_near_eye(med_stab0, lp0_x, lp0_y, -1.0, a_eye0, b_rpe0)
    r_ch_x, r_ch_y, r_phi0 = _fit_iris_chord_near_eye(med_stab0, rp0_x, rp0_y, +1.0, a_eye0, b_rpe0)

    def _map0(xs: float, ys: float) -> Tuple[float, float]:
        return float(M_s2c0[0, 0] * xs + M_s2c0[0, 1] * ys + M_s2c0[0, 2]), float(M_s2c0[1, 0] * xs + M_s2c0[1, 1] * ys + M_s2c0[1, 2])

    lx0, ly0 = _map0(l_ch_x, l_ch_y)
    rx0, ry0 = _map0(r_ch_x, r_ch_y)
    iod_px = math.hypot(rx0 - lx0, ry0 - ly0)

    left_eye = EyeModel(
        "left_eye", lp0_x, lp0_y, a_eye0, math.radians(l_phi0), -1.0,
        semi_minor_s=b_rpe0, cornea_minor_s=b_cor0, chord_dx_s=l_ch_x - lp0_x, chord_dy_s=l_ch_y - lp0_y,
    )
    right_eye = EyeModel(
        "right_eye", rp0_x, rp0_y, a_eye0, math.radians(r_phi0), +1.0,
        semi_minor_s=b_rpe0, cornea_minor_s=b_cor0, chord_dx_s=r_ch_x - rp0_x, chord_dy_s=r_ch_y - rp0_y,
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
        fdiff=fdiff_raw,
        burst_start=burst_start,
        ref_med=ref_med,
        sil_ref=anat["sil"],
        head_x0_c=hx_sym,
        head_y0_c=hy_sym,
        head_ang0_img_rad=ang_sym,
        warp_iod_px=warp_iod_px,
        iod_px=iod_px,
        left_x0_c=lx0,
        left_y0_c=ly0,
        right_x0_c=rx0,
        right_y0_c=ry0,
        left_eye=left_eye,
        right_eye=right_eye,
        med_head_stab=med_stab0,
        eye_motion_stab=np.zeros_like(med_stab0),
    )

    if save_overlay:
        save_cal_overlay(calib, cache_dir / f"{video_path.stem}_cal_overlay.png")

    return calib, arr_canon


def _draw_spherical_eye_overlay(
    img: np.ndarray,
    cx: float,
    cy: float,
    ax: float,
    ay: float,
    px: float,
    py: float,
    semi_major_px: float,
    semi_minor_px: float,
    hx: float,
    hy: float,
    col: Tuple[int, int, int],
    thick_arc: int = 3,
    draw_center_dot: bool = True,
    cornea_minor_px: Optional[float] = None,
) -> None:
    """Draw asymmetric eye contour (thick medial dark-RPE half-ellipse + thin lateral cornea dome), chord A-P, and gaze arrow."""
    ic = (int(round(cx)), int(round(cy)))
    ia = (int(round(ax)), int(round(ay)))
    ip = (int(round(px)), int(round(py)))
    maj_i = max(6, int(round(semi_major_px)))
    min_i = max(4, int(round(semi_minor_px)))
    cor_px = float(cornea_minor_px) if cornea_minor_px is not None else 0.58 * float(semi_minor_px)
    cor_i = max(3, int(round(cor_px)))

    # Compute iris chord unit vector (C -> A) and medial normal pointing toward head center (hx, hy)
    du_x = ax - cx
    du_y = ay - cy
    n_len = max(1e-4, math.hypot(du_x, du_y))
    ux, uy = du_x / n_len, du_y / n_len
    n1x, n1y = -uy, ux
    if (n1x * (hx - cx) + n1y * (hy - cy)) < 0.0:
        n1x, n1y = -n1x, -n1y
    # OpenCV ellipse major axis is along (ux, uy); +90 deg clockwise in image coords (+Y down) points along (-uy, ux)
    maj_deg = math.degrees(math.atan2(uy, ux))
    dot_cw = (-uy) * n1x + ux * n1y
    s_med, e_med = (0.0, 180.0) if dot_cw >= 0.0 else (180.0, 360.0)
    s_lat, e_lat = (180.0, 360.0) if dot_cw >= 0.0 else (0.0, 180.0)

    # 1. Thin lateral half-ellipse enclosing transparent cornea dome & spherical lens
    cv2.ellipse(img, ic, (maj_i, cor_i), maj_deg, s_lat, e_lat, col, 1, cv2.LINE_AA)
    # 2. Thick medial half-ellipse hugging the dark RPE/retina edge toward the head
    cv2.ellipse(img, ic, (maj_i, min_i), maj_deg, s_med, e_med, col, thick_arc, cv2.LINE_AA)
    # 3. Straight iris/pupil chord P - A with filled white-core Anterior RPE corner and open Posterior RPE corner
    cv2.line(img, ip, ia, col, 2, cv2.LINE_AA)
    if draw_center_dot:
        cv2.circle(img, ic, 3, col, -1, cv2.LINE_AA)
    cv2.circle(img, ia, 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, ia, 3, col, -1, cv2.LINE_AA)
    cv2.circle(img, ip, 4, col, 2, cv2.LINE_AA)
    # 4. Outward green optical/gaze arrow through spherical lens & transparent cornea
    gaze_pt = (
        int(round(cx - 1.85 * cor_px * n1x)),
        int(round(cy - 1.85 * cor_px * n1y)),
    )
    cv2.arrowedLine(img, ic, gaze_pt, (0, 255, 0), 2, cv2.LINE_AA, tipLength=0.25)


def save_cal_overlay(calib: SessionCalibration, out_path: Path) -> None:
    """Save _cal_overlay.png showing calibrated silhouette, eyeball ellipses, RPE arcs, median, and eye motion."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left_vis = cv2.cvtColor(np.clip(calib.ref_med, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(calib.sil_ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left_vis, cnts, -1, (0, 220, 0), 2, cv2.LINE_AA)

    M_s2c0 = _pose_to_M_stab2canon(calib.head_x0_c, calib.head_y0_c, calib.head_ang0_img_rad, calib.warp_iod_px)
    hx0_io = float(M_s2c0[0, 0] * STAB_CX + M_s2c0[0, 1] * calib.left_eye.cy_s + M_s2c0[0, 2])
    hy0_io = float(M_s2c0[1, 0] * STAB_CX + M_s2c0[1, 1] * calib.left_eye.cy_s + M_s2c0[1, 2])

    ax_end = (
        int(round(hx0_io + 0.9 * calib.iod_px * math.cos(calib.head_ang0_img_rad))),
        int(round(hy0_io + 0.9 * calib.iod_px * math.sin(calib.head_ang0_img_rad))),
    )
    cv2.arrowedLine(left_vis, (int(round(hx0_io)), int(round(hy0_io))), ax_end, (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.22)
    cv2.line(
        left_vis,
        (int(round(calib.left_x0_c)), int(round(calib.left_y0_c))),
        (int(round(calib.right_x0_c)), int(round(calib.right_y0_c))),
        (0, 255, 0), 2, cv2.LINE_AA,
    )

    scale_c = calib.warp_iod_px / STAB_IOD
    med_s = calib.med_head_stab if calib.med_head_stab is not None else np.zeros((STAB_H, STAB_W), dtype=np.float32)
    stab_vis = cv2.cvtColor(np.clip(med_s, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.line(stab_vis, (int(STAB_CX), 25), (int(STAB_CX), STAB_H - 25), (0, 255, 255), 1, cv2.LINE_AA)

    for em, col in ((calib.left_eye, (255, 255, 0)), (calib.right_eye, (255, 0, 255))):
        phi = em.theta0_rel_head_rad
        ux, uy = -math.sin(phi), -math.cos(phi)
        ch_x_s = em.cx_s + em.chord_dx_s
        ch_y_s = em.cy_s + em.chord_dy_s
        ax_s, ay_s = ch_x_s + em.semi_major_s * ux, ch_y_s + em.semi_major_s * uy
        px_s, py_s = ch_x_s - em.semi_major_s * ux, ch_y_s - em.semi_major_s * uy
        _draw_spherical_eye_overlay(
            stab_vis, ch_x_s, ch_y_s, ax_s, ay_s, px_s, py_s,
            em.semi_major_s, em.semi_minor_s, STAB_CX, ch_y_s, col, thick_arc=3,
            cornea_minor_px=em.cornea_minor_s,
        )
        cx_c = float(M_s2c0[0, 0] * ch_x_s + M_s2c0[0, 1] * ch_y_s + M_s2c0[0, 2])
        cy_c = float(M_s2c0[1, 0] * ch_x_s + M_s2c0[1, 1] * ch_y_s + M_s2c0[1, 2])
        ax_c = float(M_s2c0[0, 0] * ax_s + M_s2c0[0, 1] * ay_s + M_s2c0[0, 2])
        ay_c = float(M_s2c0[1, 0] * ax_s + M_s2c0[1, 1] * ay_s + M_s2c0[1, 2])
        px_c = float(M_s2c0[0, 0] * px_s + M_s2c0[0, 1] * py_s + M_s2c0[0, 2])
        py_c = float(M_s2c0[1, 0] * px_s + M_s2c0[1, 1] * py_s + M_s2c0[1, 2])
        _draw_spherical_eye_overlay(
            left_vis, cx_c, cy_c, ax_c, ay_c, px_c, py_c,
            em.semi_major_s * scale_c, em.semi_minor_s * scale_c, hx0_io, hy0_io, col, thick_arc=3,
            cornea_minor_px=em.cornea_minor_s * scale_c,
        )

    em_map = calib.eye_motion_stab if calib.eye_motion_stab is not None else np.zeros((STAB_H, STAB_W), dtype=np.float32)
    em_norm = np.clip(em_map / max(20.0, float(np.percentile(em_map, 99.5))) * 255.0, 0, 255).astype(np.uint8)
    heat_vis = cv2.applyColorMap(em_norm, cv2.COLORMAP_INFERNO)

    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0])

    ax1 = fig.add_subplot(gs[:, 0])
    ax1.imshow(cv2.cvtColor(left_vis, cv2.COLOR_BGR2RGB))
    ax1.set_title(
        f"{calib.video_path.name} ({calib.width}x{calib.height}, {calib.fps:.1f}fps, rot90={calib.k_rot})\n"
        f"Quiet burst f={calib.burst_start} | IOD={calib.iod_px:.1f}px | flashes={int(calib.is_flash.sum())}"
    )
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(cv2.cvtColor(stab_vis, cv2.COLOR_BGR2RGB))
    ax2.set_title(
        f"Head-Stabilized Median (a={calib.left_eye.semi_major_s:.0f}px, b_rpe={calib.left_eye.semi_minor_s:.0f}px, b_cor={calib.left_eye.cornea_minor_s:.0f}px)"
    )
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.imshow(cv2.cvtColor(heat_vis, cv2.COLOR_BGR2RGB))
    ax3.set_title("Head-Stabilized Eye Motion (p95 - p05)")
    ax3.axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=135)
    plt.close(fig)


def build_final_dataframe(
    calib: SessionCalibration,
    head_x_c: np.ndarray,
    head_y_c: np.ndarray,
    head_ang_c: np.ndarray,
    head_corr: np.ndarray,
    is_struggle: np.ndarray,
    eye_tr: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Assemble full-session CSV dataframe mapped back to raw unstabilized image pixel coordinates."""
    n = calib.n_frames
    w, h, k_rot = calib.width, calib.height, calib.k_rot

    def _to_raw(u_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_out, y_out = canon_to_img_xy(u_arr, v_arr, w, h, k_rot)
        return np.asarray(x_out, dtype=np.float64), np.asarray(y_out, dtype=np.float64)

    hx_raw, hy_raw = _to_raw(head_x_c, head_y_c)
    hx0_raw, hy0_raw = canon_to_img_xy(calib.head_x0_c, calib.head_y0_c, w, h, k_rot)
    head_dx_raw = hx_raw - float(hx0_raw)
    head_dy_raw = hy_raw - float(hy0_raw)

    # Dorsal world angle: +X right, +Y up (0 deg = +X, +90 deg = +Y)
    head_ang_world_deg = np.where(
        np.isfinite(head_ang_c),
        wrap_deg_pm180(np.degrees(-head_ang_c) + 90.0 * k_rot),
        np.nan,
    )
    head_ang0_world_deg = float(wrap_deg_pm180(math.degrees(-calib.head_ang0_img_rad) + 90.0 * k_rot))
    head_dtheta_deg = np.where(
        np.isfinite(head_ang_world_deg),
        wrap_deg_pm180(head_ang_world_deg - head_ang0_world_deg),
        np.nan,
    )

    l_cx_r, l_cy_r = _to_raw(eye_tr["l_cx_c"], eye_tr["l_cy_c"])
    l_ax_r, l_ay_r = _to_raw(eye_tr["l_ax_c"], eye_tr["l_ay_c"])
    l_px_r, l_py_r = _to_raw(eye_tr["l_px_c"], eye_tr["l_py_c"])

    r_cx_r, r_cy_r = _to_raw(eye_tr["r_cx_c"], eye_tr["r_cy_c"])
    r_ax_r, r_ay_r = _to_raw(eye_tr["r_ax_c"], eye_tr["r_ay_c"])
    r_px_r, r_py_r = _to_raw(eye_tr["r_px_c"], eye_tr["r_py_c"])

    conj_deg = 0.5 * (eye_tr["l_rel_deg"] + eye_tr["r_rel_deg"])
    verg_deg = eye_tr["r_rel_deg"] - eye_tr["l_rel_deg"]

    head_state: List[str] = []
    eye_state: List[str] = []
    comb_state: List[str] = []
    bad_eye = calib.is_flash | is_struggle | eye_tr["eye_occ"]

    for t in range(n):
        if calib.is_flash[t]:
            hs, es, cs = "flash", "flash", "flash"
        elif is_struggle[t]:
            hs, es, cs = "struggle", "struggle", "struggle"
        else:
            hs = "visible"
            if eye_tr["eye_occ"][t] or not np.isfinite(eye_tr["l_rel_deg"][t]) or not np.isfinite(eye_tr["r_rel_deg"][t]):
                es = "occluded"
                cs = "occluded"
            elif min(float(eye_tr["l_corr"][t]), float(eye_tr["r_corr"][t])) < EYE_LOW_CONF_CORR_THR:
                es = "low_conf"
                cs = "low_conf"
            else:
                es = "visible"
                cs = "visible"
        head_state.append(hs)
        eye_state.append(es)
        comb_state.append(cs)

    data: Dict[str, Any] = {
        "frame": np.arange(n, dtype=np.int32),
        "time_s": np.arange(n, dtype=np.float64) / calib.fps,
        "sync_flash": np.where(calib.is_flash, "ON", "OFF"),
        "stim_epoch": calib.stim_epoch,
        "iod_px": np.full(n, calib.iod_px, dtype=np.float64),
        "head_x_px": hx_raw,
        "head_y_px": hy_raw,
        "head_angle_deg": head_ang_world_deg,
        "head_dx_px": head_dx_raw,
        "head_dy_px": head_dy_raw,
        "head_dtheta_deg": head_dtheta_deg,
        "head_corr": np.where(calib.is_flash, np.nan, head_corr),
        "left_eye_x_px": l_cx_r,
        "left_eye_y_px": l_cy_r,
        "left_eye_ant_x_px": l_ax_r,
        "left_eye_ant_y_px": l_ay_r,
        "left_eye_post_x_px": l_px_r,
        "left_eye_post_y_px": l_py_r,
        "left_eye_semi_major_px": np.where(bad_eye, np.nan, eye_tr["l_smaj_c"]),
        "left_eye_semi_minor_px": np.where(bad_eye, np.nan, eye_tr["l_smin_c"]),
        "left_eye_angle_deg": eye_tr["l_ang_deg"],
        "left_eye_rel_deg": eye_tr["l_rel_deg"],
        "left_eye_vel_deg_s": eye_tr["l_vel_deg_s"],
        "left_eye_corr": np.where(calib.is_flash | is_struggle, np.nan, eye_tr["l_corr"]),
        "right_eye_x_px": r_cx_r,
        "right_eye_y_px": r_cy_r,
        "right_eye_ant_x_px": r_ax_r,
        "right_eye_ant_y_px": r_ay_r,
        "right_eye_post_x_px": r_px_r,
        "right_eye_post_y_px": r_py_r,
        "right_eye_semi_major_px": np.where(bad_eye, np.nan, eye_tr["r_smaj_c"]),
        "right_eye_semi_minor_px": np.where(bad_eye, np.nan, eye_tr["r_smin_c"]),
        "right_eye_angle_deg": eye_tr["r_ang_deg"],
        "right_eye_rel_deg": eye_tr["r_rel_deg"],
        "right_eye_vel_deg_s": eye_tr["r_vel_deg_s"],
        "right_eye_corr": np.where(calib.is_flash | is_struggle, np.nan, eye_tr["r_corr"]),
        "conjugate_eye_angle_deg": conj_deg,
        "eye_vergence_deg": verg_deg,
        "head_tracking_state": head_state,
        "eye_tracking_state": eye_state,
        "tracking_state": comb_state,
    }
    return pd.DataFrame(data)


def _draw_frame_overlays(
    raw_bgr: np.ndarray,
    df: pd.DataFrame,
    fi: int,
    calib: SessionCalibration,
    panel_h: int = 540,
) -> np.ndarray:
    """Render side-by-side verification panel (raw left, head-stabilized zoomed eyes right) + bottom HUD."""
    row = df.iloc[fi]
    h_img, w_img = raw_bgr.shape[:2]
    vis_full = raw_bgr.copy()
    st_str = str(row["tracking_state"])
    is_fl = str(row["sync_flash"]) == "ON"
    is_st = str(row["head_tracking_state"]) == "struggle"

    # Draw subtle 3s head-center motion trail on left panel
    trail_len = max(2, int(round(3.0 * calib.fps)))
    t0 = max(0, fi - trail_len)
    pts_tr: List[Tuple[int, int]] = []
    for k in range(t0, fi + 1):
        xk, yk = df["head_x_px"].iloc[k], df["head_y_px"].iloc[k]
        if np.isfinite(xk) and np.isfinite(yk):
            pts_tr.append((int(round(xk)), int(round(yk))))
    for k in range(1, len(pts_tr)):
        cv2.line(vis_full, pts_tr[k - 1], pts_tr[k], (0, 190, 255), 2, cv2.LINE_AA)

    hx = row["head_x_px"]
    hy = row["head_y_px"]
    hang_deg = row["head_angle_deg"]

    # Build head-stabilized right panel directly from raw image when head pose is valid
    zoom_sz = panel_h
    if not is_fl and not is_st and np.isfinite(hx) and np.isfinite(hy) and np.isfinite(hang_deg):
        # Forward vector in raw image (+X right, +Y down) for dorsal world angle hang_deg
        hang_img_rad = math.radians(-float(hang_deg))
        ca, sa = math.cos(hang_img_rad), math.sin(hang_img_rad)
        # Zoom window covers +-1.20 * IOD around head center in stabilized space
        crop_half = 1.20 * calib.iod_px
        inv_scale = (2.0 * crop_half) / float(zoom_sz)
        z_cx = zoom_sz * 0.5
        z_cy = zoom_sz * 0.52
        # Map zoom pixel (zx, zy) -> raw image (x, y)
        a00 = -sa * inv_scale
        a01 = -ca * inv_scale
        a10 = ca * inv_scale
        a11 = -sa * inv_scale
        tx = float(hx) - a00 * z_cx - a01 * z_cy
        ty = float(hy) - a10 * z_cx - a11 * z_cy
        M_z2raw = np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float32)
        zoom = cv2.warpAffine(
            raw_bgr, M_z2raw, (zoom_sz, zoom_sz),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Invert M_z2raw to project raw eye coordinates accurately onto zoom panel
        M_raw2z = cv2.invertAffineTransform(M_z2raw)

        def _to_zoom(px: float, py: float) -> Tuple[int, int]:
            return (
                int(round(M_raw2z[0, 0] * px + M_raw2z[0, 1] * py + M_raw2z[0, 2])),
                int(round(M_raw2z[1, 0] * px + M_raw2z[1, 1] * py + M_raw2z[1, 2])),
            )

        z_scale = float(zoom_sz) / (2.0 * crop_half)

        # Draw head axis & ROI box on raw panel
        h_end = (int(round(float(hx) + 0.85 * calib.iod_px * ca)), int(round(float(hy) + 0.85 * calib.iod_px * sa)))
        cv2.arrowedLine(vis_full, (int(round(hx)), int(round(hy))), h_end, (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.25)
        # Draw rotated zoom ROI box on raw panel
        box_corners = []
        for bx_z, by_z in ((0, 0), (zoom_sz - 1, 0), (zoom_sz - 1, zoom_sz - 1), (0, zoom_sz - 1)):
            rx_b = int(round(M_z2raw[0, 0] * bx_z + M_z2raw[0, 1] * by_z + M_z2raw[0, 2]))
            ry_b = int(round(M_z2raw[1, 0] * bx_z + M_z2raw[1, 1] * by_z + M_z2raw[1, 2]))
            box_corners.append([rx_b, ry_b])
        cv2.polylines(vis_full, [np.array(box_corners, dtype=np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA)

        # Draw upright head-axis reference arrow in center of zoom panel
        zh_c = _to_zoom(float(hx), float(hy))
        cv2.arrowedLine(zoom, zh_c, (zh_c[0], max(32, zh_c[1] - int(round(0.55 * calib.iod_px * z_scale)))), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.22)

        for prefix, col, lbl in (("left_eye", (255, 255, 0), "L"), ("right_eye", (255, 0, 255), "R")):
            ex, ey = row[f"{prefix}_x_px"], row[f"{prefix}_y_px"]
            ax, ay = row[f"{prefix}_ant_x_px"], row[f"{prefix}_ant_y_px"]
            px_p, py_p = row[f"{prefix}_post_x_px"], row[f"{prefix}_post_y_px"]
            smaj_px = row[f"{prefix}_semi_major_px"]
            smin_px = row[f"{prefix}_semi_minor_px"]
            if np.isfinite(ex) and np.isfinite(ax) and np.isfinite(px_p):
                z_c = _to_zoom(float(ex), float(ey))
                z_a = _to_zoom(float(ax), float(ay))
                z_p = _to_zoom(float(px_p), float(py_p))
                cor_px = 0.58 * float(smin_px)
                _draw_spherical_eye_overlay(
                    zoom, z_c[0], z_c[1], z_a[0], z_a[1], z_p[0], z_p[1],
                    float(smaj_px) * z_scale, float(smin_px) * z_scale, zh_c[0], zh_c[1], col, thick_arc=3,
                    cornea_minor_px=cor_px * z_scale,
                )

                rel_d = row[f"{prefix}_rel_deg"]
                txt_x = max(8, z_c[0] - 58)
                txt_y = min(zoom_sz - 14, z_c[1] + int(round(float(smaj_px) * z_scale)) + 26)
                cv2.putText(zoom, f"{lbl}: {rel_d:+.1f} deg", (txt_x, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

                # Draw asymmetric dorsal eye overlay (dark-RPE half-ellipse + cornea dome + iris chord + gaze arrow)
                _draw_spherical_eye_overlay(
                    vis_full, float(ex), float(ey), float(ax), float(ay), float(px_p), float(py_p),
                    float(smaj_px), float(smin_px), float(hx), float(hy), col, thick_arc=3,
                    cornea_minor_px=cor_px,
                )
    else:
        # Fallback unstabilized crop for flash / struggle frames
        cx_f = float(hx) if np.isfinite(hx) else w_img * 0.5
        cy_f = float(hy) if np.isfinite(hy) else h_img * 0.5
        cd = max(80, int(round(2.4 * calib.iod_px)))
        patch = cv2.getRectSubPix(raw_bgr, (cd, cd), (cx_f, cy_f))
        zoom = cv2.resize(patch, (zoom_sz, zoom_sz), interpolation=cv2.INTER_AREA)
        banner = "SYNC FLASH (NaN)" if is_fl else "STRUGGLE / BLUR (NaN)"
        col_b = (0, 0, 255) if is_fl else (0, 140, 255)
        cv2.putText(zoom, banner, (zoom_sz // 2 - 145, zoom_sz // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col_b, 2, cv2.LINE_AA)
        cv2.putText(vis_full, banner, (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.25, col_b, 3, cv2.LINE_AA)

    left_w = max(220, int(round(w_img * (float(panel_h) / float(h_img)))))
    left_panel = cv2.resize(vis_full, (left_w, panel_h), interpolation=cv2.INTER_AREA)
    cv2.putText(left_panel, "Raw View (Head Pose & Eye Axes)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(zoom, "Head-Stabilized Eyes (Upright)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    top_row = np.hstack([left_panel, np.full((panel_h, 4, 3), 40, dtype=np.uint8), zoom])
    tot_w = top_row.shape[1]

    hud_h = 64
    hud = np.full((hud_h, tot_w, 3), 24, dtype=np.uint8)
    t_s = float(row["time_s"])
    ep = str(row["stim_epoch"])
    fl = str(row["sync_flash"])
    hd_th = f"{row['head_dtheta_deg']:+.1f}d" if np.isfinite(row["head_dtheta_deg"]) else "NaN"
    hd_cc = f"{row['head_corr']:.2f}" if np.isfinite(row["head_corr"]) else "NaN"
    l_s = f"{row['left_eye_rel_deg']:+.1f}d" if np.isfinite(row["left_eye_rel_deg"]) else "NaN"
    r_s = f"{row['right_eye_rel_deg']:+.1f}d" if np.isfinite(row["right_eye_rel_deg"]) else "NaN"
    cj_s = f"{row['conjugate_eye_angle_deg']:+.1f}d" if np.isfinite(row["conjugate_eye_angle_deg"]) else "NaN"
    vg_s = f"{row['eye_vergence_deg']:+.1f}d" if np.isfinite(row["eye_vergence_deg"]) else "NaN"
    dx_s = f"({row['head_dx_px']:+.0f},{row['head_dy_px']:+.0f})" if np.isfinite(row["head_dx_px"]) else "(NaN)"

    line1 = f"Frame {fi} | t={t_s:.2f}s | Epoch={ep} | Flash={fl} | State={st_str} (head={row['head_tracking_state']}, eye={row['eye_tracking_state']})"
    line2 = f"L_eye={l_s}  R_eye={r_s}  Conj={cj_s}  Verg={vg_s}  |  Head dxy={dx_s}  dyaw={hd_th}  h_cc={hd_cc}  |  IOD={calib.iod_px:.1f}px"
    cv2.putText(hud, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(hud, line2, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (170, 230, 255), 1, cv2.LINE_AA)
    return np.vstack([top_row, hud])


def save_spotcheck_grid(video_path: Path, spot_path: Path, calib: SessionCalibration, df: pd.DataFrame) -> None:
    """Save 4x3 multi-frame spotcheck grid covering normal, flash, struggle, recovery, peak eye rotations, and head tilt."""
    spot_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)
    valid = (df["tracking_state"].isin(["visible", "low_conf"])).to_numpy()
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

    flash_idx = np.where(df["sync_flash"] == "ON")[0]
    f_flash = int(flash_idx[0]) if len(flash_idx) > 0 else n // 6
    f_pre_flash = max(0, f_flash - 3)

    strug_idx = np.where(df["head_tracking_state"] == "struggle")[0]
    if len(strug_idx) > 0:
        f_strug = int(strug_idx[len(strug_idx) // 2])
        # Find first valid frame after first struggle burst
        edges_s = np.diff(np.r_[False, (df["head_tracking_state"] == "struggle").to_numpy(), False].astype(int))
        s_end = int((np.where(edges_s == -1)[0] - 1)[0])
        post_valid = v_idx[v_idx > s_end]
        f_post_strug = int(post_valid[min(2, len(post_valid) - 1)]) if len(post_valid) > 0 else min(n - 1, s_end + 3)
    else:
        f_strug = int(v_idx[len(v_idx) // 3]) if len(v_idx) else n // 3
        f_post_strug = min(n - 1, f_strug + 5)

    f_ccw = _safe_argmax(df["conjugate_eye_angle_deg"], n // 4)
    f_cw = _safe_argmin(df["conjugate_eye_angle_deg"], (3 * n) // 4)
    f_sacc = _safe_argmax(df["left_eye_vel_deg_s"].abs().fillna(0.0) + df["right_eye_vel_deg_s"].abs().fillna(0.0), n // 2)
    f_tilt = _safe_argmax(df["head_dtheta_deg"].abs().fillna(0.0), (2 * n) // 3)
    f_shift = _safe_argmax(np.hypot(df["head_dx_px"].fillna(0.0), df["head_dy_px"].fillna(0.0)), (2 * n) // 3)

    picks = [
        ("Start", int(v_idx[0]) if len(v_idx) else 0),
        ("Pre-Flash", f_pre_flash),
        ("Sync Flash", f_flash),
        ("Struggle / Blur", f_strug),
        ("Post-Struggle Lock", f_post_strug),
        ("Peak CCW Eye", f_ccw),
        ("Peak CW Eye", f_cw),
        ("Max Saccade", f_sacc),
        ("Max Head Tilt", f_tilt),
        ("Max Head Shift", f_shift),
        ("Late (85%)", int(v_idx[int(0.85 * len(v_idx))]) if len(v_idx) else int(0.85 * n)),
        ("End", int(v_idx[-1]) if len(v_idx) else n - 1),
    ]

    cap = cv2.VideoCapture(str(video_path))
    tiles: List[np.ndarray] = []
    try:
        for label, fi in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            panel = _draw_frame_overlays(fr, df, fi, calib, panel_h=300)
            cv2.rectangle(panel, (4, 32), (205, 56), (20, 20, 20), -1)
            cv2.putText(panel, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 140), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(panel, (620, 270), interpolation=cv2.INTER_AREA))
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
    st_mask = (df["head_tracking_state"] == "struggle").to_numpy()

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)

    ax = axes[0]
    ax.plot(t_s, df["left_eye_rel_deg"], label="Left eye rel (deg)", color="tab:cyan", lw=1.0)
    ax.plot(t_s, df["right_eye_rel_deg"], label="Right eye rel (deg)", color="tab:pink", lw=1.0)
    ax.set_ylabel("Eye Angle (deg)")
    ax.set_title(f"{stem} — Adult Zebrafish Bilateral Eye Rotation & 3-DOF Head Pose (IOD={calib.iod_px:.1f} px)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t_s, df["conjugate_eye_angle_deg"], label="Conjugate gaze (deg)", color="tab:blue", lw=1.1)
    ax.plot(t_s, df["eye_vergence_deg"], label="Vergence R-L (deg)", color="tab:orange", lw=0.9, alpha=0.85)
    ax.set_ylabel("Conj / Verg (deg)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(t_s, df["head_dx_px"], label="Head dX (px)", color="tab:green", lw=1.0)
    ax.plot(t_s, df["head_dy_px"], label="Head dY (px)", color="tab:olive", lw=1.0)
    ax.set_ylabel("Head Shift (px)")
    ax_r = ax.twinx()
    ax_r.plot(t_s, df["head_dtheta_deg"], label="Head dYaw (deg)", color="tab:purple", lw=1.0, ls="--")
    ax_r.set_ylabel("Head dYaw (deg)", color="tab:purple")
    ax.legend(loc="upper left", fontsize=8)
    ax_r.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    ax.plot(t_s, df["head_corr"], label="Head ECC corr", color="tab:purple", lw=1.0)
    ax.plot(t_s, df["left_eye_corr"], label="L eye corr", color="tab:cyan", lw=0.9)
    ax.plot(t_s, df["right_eye_corr"], label="R eye corr", color="tab:pink", lw=0.9)
    ax.axhline(HEAD_STRUGGLE_CORR_THR, color="red", ls=":", lw=0.8, alpha=0.7)
    ax.axhline(EYE_OCCLUDED_CORR_THR, color="orange", ls="--", lw=0.8, alpha=0.7)
    ax.set_ylabel("Match Corr")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Time (s)")

    # Shade white flashes (gold) and struggle intervals (salmon)
    fl_edges = np.diff(np.r_[False, fl_mask, False].astype(int))
    for sa, sb in zip(np.where(fl_edges == 1)[0], np.where(fl_edges == -1)[0] - 1):
        for a in axes:
            a.axvspan(t_s[sa], t_s[sb], color="gold", alpha=0.35)
    st_edges = np.diff(np.r_[False, st_mask, False].astype(int))
    for sa, sb in zip(np.where(st_edges == 1)[0], np.where(st_edges == -1)[0] - 1):
        for a in axes:
            a.axvspan(t_s[sa], t_s[sb], color="tomato", alpha=0.25)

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
    """Render side-by-side verification MP4 with raw view, head-stabilized zoomed eyes, and HUD."""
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
            vis = _draw_frame_overlays(fr, df, fi, calib, panel_h=540)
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
    n_fl = int((df["sync_flash"] == "ON").sum())
    n_st = int((df["head_tracking_state"] == "struggle").sum())
    valid = df[df["tracking_state"].isin(["visible", "low_conf"])]

    h_corr = float(valid["head_corr"].median()) if len(valid) else float("nan")
    dx_span = float(valid["head_dx_px"].max() - valid["head_dx_px"].min()) if len(valid) else float("nan")
    dy_span = float(valid["head_dy_px"].max() - valid["head_dy_px"].min()) if len(valid) else float("nan")
    yaw_span = float(valid["head_dtheta_deg"].max() - valid["head_dtheta_deg"].min()) if len(valid) else float("nan")

    l_corr = float(valid["left_eye_corr"].median()) if len(valid) else float("nan")
    r_corr = float(valid["right_eye_corr"].median()) if len(valid) else float("nan")
    l_rng = float(valid["left_eye_rel_deg"].quantile(0.99) - valid["left_eye_rel_deg"].quantile(0.01)) if len(valid) else float("nan")
    r_rng = float(valid["right_eye_rel_deg"].quantile(0.99) - valid["right_eye_rel_deg"].quantile(0.01)) if len(valid) else float("nan")

    sub = valid[["left_eye_rel_deg", "right_eye_rel_deg"]].dropna()
    conj_r = (
        float(sub["left_eye_rel_deg"].corr(sub["right_eye_rel_deg"]))
        if len(sub) >= 10 and sub["left_eye_rel_deg"].std() > 0.2 and sub["right_eye_rel_deg"].std() > 0.2
        else float("nan")
    )

    # Median absolute step during non-saccade frames (quiet jitter proxy)
    dl = np.abs(np.diff(valid["left_eye_rel_deg"].to_numpy())) if len(valid) > 5 else np.array([np.nan])
    dr = np.abs(np.diff(valid["right_eye_rel_deg"].to_numpy())) if len(valid) > 5 else np.array([np.nan])
    jit = 0.5 * (float(np.nanmedian(dl)) + float(np.nanmedian(dr)))

    print(
        f"[QC] {video_path.name}: frames={len(df)}, flashes={n_fl}, struggles={n_st}, valid={len(valid)}, IOD={calib.iod_px:.1f}px | "
        f"head_corr={h_corr:.3f}, head_span=({dx_span:.0f},{dy_span:.0f})px, yaw_span={yaw_span:.1f}d | "
        f"eye_corr=(L:{l_corr:.3f}, R:{r_corr:.3f}), eye_rng=(L:{l_rng:.1f}d, R:{r_rng:.1f}d), conj_r={conj_r:.2f}, med_step={jit:.2f}d"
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
    head_x_c: Optional[np.ndarray] = None,
    head_y_c: Optional[np.ndarray] = None,
    head_ang_c: Optional[np.ndarray] = None,
) -> Path:
    """Export sequential pipeline stage visualizations and <stem>_stages.json manifest."""
    stem = vid.stem
    c_root.mkdir(parents=True, exist_ok=True)
    st_dir = c_root / f"{stem}_stages"
    st_dir.mkdir(parents=True, exist_ok=True)

    n = len(df)
    st_arr = df["tracking_state"].astype(str).to_numpy()
    l_deg = df["left_eye_rel_deg"].to_numpy(dtype=np.float64)
    r_deg = df["right_eye_rel_deg"].to_numpy(dtype=np.float64)
    conj = df["conjugate_eye_angle_deg"].to_numpy(dtype=np.float64)

    auto_cands: List[int] = [int(calib.burst_start)]
    vis_idx = np.where(st_arr == "visible")[0]
    if len(vis_idx) > 0:
        auto_cands.append(int(vis_idx[int(np.nanargmin(conj[vis_idx]))]))
        auto_cands.append(int(vis_idx[int(np.nanargmax(conj[vis_idx]))]))
        dc = np.abs(np.diff(conj, prepend=conj[0]))
        dc[~np.isfinite(dc)] = -1.0
        if float(dc.max()) > 0:
            auto_cands.append(int(np.argmax(dc)))
    for bad_st in ("struggle", "low_conf", "flash", "occluded"):
        b_idx = np.where(st_arr == bad_st)[0]
        if len(b_idx) > 0:
            auto_cands.append(int(b_idx[len(b_idx) // 2]))
    sel_frames = _parse_inspect_stage_frames(inspect_spec, n, auto_cands, default_count=8)

    stage_imgs: Dict[str, Dict[str, str]] = {
        "raw_canonical_sync": {},
        "head_stabilization": {},
        "eye_polar_patches": {},
        "eye_angle_fit": {},
        "tracked_overlay": {},
    }
    stage_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {k: {} for k in stage_imgs}

    cap = cv2.VideoCapture(str(vid))
    try:
        for t in sel_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(t))
            ok, raw_bgr = cap.read()
            if not ok or raw_bgr is None:
                continue
            if raw_bgr.ndim == 2:
                raw_bgr = cv2.cvtColor(raw_bgr, cv2.COLOR_GRAY2BGR)
            fk = str(t)
            st_lbl = st_arr[t]
            ep_lbl = str(df["stim_epoch"].iat[t])
            fl_lbl = str(df["sync_flash"].iat[t])

            # 1. Raw Canonical + Sync State
            canon_u8 = arr_canon[t] if t < len(arr_canon) else rotate_image_cardinal(frame_to_gray(raw_bgr, calib.is_mono), calib.k_rot)
            canon_bgr = cv2.cvtColor(canon_u8, cv2.COLOR_GRAY2BGR)
            raw_p = st_dir / f"raw_canonical_sync_s{t:06d}.png"
            cv2.imwrite(str(raw_p), _stage_banner(canon_bgr, f"1. Canonical Orientation & Flash Sync | f={t}", f"t={df['time_s'].iat[t]:.2f}s | k_rot={calib.k_rot} | epoch={ep_lbl} | flash={fl_lbl} | state={st_lbl}"))
            stage_imgs["raw_canonical_sync"][fk] = f"{stem}_stages/{raw_p.name}"
            stage_metrics["raw_canonical_sync"][fk] = {"epoch": ep_lbl, "sync_flash": fl_lbl, "state": st_lbl}

            # Compute head-stabilized patch
            hx_c = float(head_x_c[t]) if (head_x_c is not None and np.isfinite(head_x_c[t])) else float(calib.head_x0_c)
            hy_c = float(head_y_c[t]) if (head_y_c is not None and np.isfinite(head_y_c[t])) else float(calib.head_y0_c)
            ha_c = float(head_ang_c[t]) if (head_ang_c is not None and np.isfinite(head_ang_c[t])) else float(calib.head_ang0_img_rad)
            M_s2c = _pose_to_M_stab2canon(hx_c, hy_c, ha_c, calib.warp_iod_px)
            stab_u8 = cv2.warpAffine(canon_u8, M_s2c, (STAB_W, STAB_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            ref_stab = calib.med_head_stab if calib.med_head_stab is not None else stab_u8

            # 3. 3-DOF Head Stabilization vs Reference + Residual Diff
            abs_d = cv2.absdiff(stab_u8, ref_stab.astype(np.uint8))
            d_heat = cv2.applyColorMap(np.clip(abs_d.astype(np.float32) * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            p_cur = cv2.cvtColor(stab_u8, cv2.COLOR_GRAY2BGR)
            p_ref = cv2.cvtColor(ref_stab.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.putText(p_cur, "Stabilized Frame", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 235, 255), 1, cv2.LINE_AA)
            cv2.putText(p_ref, "Median Head Ref", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 160), 1, cv2.LINE_AA)
            cv2.putText(d_heat, "|Cur - Ref| Heatmap", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            stab_trip = np.hstack([p_cur, p_ref, d_heat])
            hs_p = st_dir / f"head_stabilization_s{t:06d}.png"
            h_cc = df["head_corr"].iat[t]
            hcc_s = f"{h_cc:.3f}" if np.isfinite(h_cc) else "NaN"
            cv2.imwrite(str(hs_p), _stage_banner(stab_trip, f"3. 3-DOF ECC Head Stabilization | f={t}", f"head_corr={hcc_s} | mean_abs_diff={float(abs_d.mean()):.1f}"))
            stage_imgs["head_stabilization"][fk] = f"{stem}_stages/{hs_p.name}"
            stage_metrics["head_stabilization"][fk] = {"head_corr": None if not np.isfinite(h_cc) else round(float(h_cc), 3)}

            # 4. Left & Right Stabilized Eye Patches + Gradient Magnitude
            patch_tiles: List[np.ndarray] = []
            stab_f32 = stab_u8.astype(np.float32)
            for eye, lbl in ((calib.left_eye, "Left Eye"), (calib.right_eye, "Right Eye")):
                r_box = int(max(44, round(1.35 * eye.semi_major_s)))
                x_lo = max(0, int(round(eye.cx_s)) - r_box)
                x_hi = min(STAB_W, int(round(eye.cx_s)) + r_box)
                y_lo = max(0, int(round(eye.cy_s)) - r_box)
                y_hi = min(STAB_H, int(round(eye.cy_s)) + r_box)
                ep = stab_f32[y_lo:y_hi, x_lo:x_hi]
                gm = _grad_mag(ep)
                e_bgr = cv2.resize(cv2.cvtColor(ep.astype(np.uint8), cv2.COLOR_GRAY2BGR), (220, 220), interpolation=cv2.INTER_NEAREST)
                g_bgr = cv2.resize(cv2.applyColorMap(np.clip(gm * 1.4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), (220, 220), interpolation=cv2.INTER_NEAREST)
                cv2.putText(e_bgr, f"{lbl} ROI", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 240, 255), 1, cv2.LINE_AA)
                cv2.putText(g_bgr, f"{lbl} Grad", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
                patch_tiles.extend([e_bgr, g_bgr])
            eye_strip = np.hstack(patch_tiles)
            ep_p = st_dir / f"eye_polar_patches_s{t:06d}.png"
            cv2.imwrite(str(ep_p), _stage_banner(eye_strip, f"4. Eye ROIs & Gradient Features | f={t}", f"L_rel={l_deg[t]:+.2f}deg | R_rel={r_deg[t]:+.2f}deg"))
            stage_imgs["eye_polar_patches"][fk] = f"{stem}_stages/{ep_p.name}"
            stage_metrics["eye_polar_patches"][fk] = {"left_eye_rel_deg": None if not np.isfinite(l_deg[t]) else round(float(l_deg[t]), 2), "right_eye_rel_deg": None if not np.isfinite(r_deg[t]) else round(float(r_deg[t]), 2)}

            # 5. Eye Angle Fit overlay (right zoom panel from _draw_frame_overlays) & 6. Full tracked overlay
            comp = _draw_frame_overlays(raw_bgr, df, t, calib)
            # Extract right zoomed eye panel cleanly (panel_h=540 right-hand square)
            zoom_crop = comp[:540, -540:].copy()
            ea_p = st_dir / f"eye_angle_fit_s{t:06d}.png"
            cv2.imwrite(str(ea_p), _stage_banner(zoom_crop, f"5. Spherical Eye Model & Iris Chord Fit | f={t}", f"Conj={conj[t]:+.2f}deg | state={st_lbl}", max_w=720))
            stage_imgs["eye_angle_fit"][fk] = f"{stem}_stages/{ea_p.name}"
            stage_metrics["eye_angle_fit"][fk] = {"conjugate_deg": None if not np.isfinite(conj[t]) else round(float(conj[t]), 2)}

            ov_p = st_dir / f"tracked_overlay_s{t:06d}.png"
            cv2.imwrite(str(ov_p), _stage_banner(comp, f"6. Full Tracked Eye/Head Verification Overlay | f={t}", f"state={st_lbl} | epoch={ep_lbl}"))
            stage_imgs["tracked_overlay"][fk] = f"{stem}_stages/{ov_p.name}"
            stage_metrics["tracked_overlay"][fk] = {"tracking_state": st_lbl}
    finally:
        cap.release()

    manifest = {
        "schema_version": "1.0",
        "assay": "zfish_adult",
        "script": str(Path(__file__).resolve()),
        "video": str(vid.resolve()),
        "tracked_video": str(mp4_path.resolve()) if mp4_path.is_file() else None,
        "csv_path": str(csv_path.resolve()),
        "frames": sel_frames,
        "stages": [
            {"id": "raw_canonical_sync", "title": "Canonical Frame & Sync", "category": "input_sync", "description": "Canonical head-upward rotated frame with flash & stimulus epoch detection.", "scope": "frame", "images": stage_imgs["raw_canonical_sync"], "metrics": stage_metrics["raw_canonical_sync"]},
            {"id": "anatomy_calibration", "title": "Cranial & Eyeball Calibration", "category": "calibration", "description": "Bilateral valley-depth head silhouette, symmetry refinement, and spherical eye calibration.", "scope": "session", "image": cal_path.name, "metrics": {"iod_px": round(float(calib.iod_px), 1), "k_rot": int(calib.k_rot)}},
            {"id": "head_stabilization", "title": "3-DOF ECC Head Stabilization", "category": "background", "description": "Rigid head-stabilized frame vs. median reference and residual motion map.", "scope": "frame", "images": stage_imgs["head_stabilization"], "metrics": stage_metrics["head_stabilization"]},
            {"id": "eye_polar_patches", "title": "Eye ROIs & Gradients", "category": "detection", "description": "Left and right eye intensity ROIs + Sobel gradient magnitude for hybrid ZNCC matching.", "scope": "frame", "images": stage_imgs["eye_polar_patches"], "metrics": stage_metrics["eye_polar_patches"]},
            {"id": "eye_angle_fit", "title": "Spherical Iris Chord Fit", "category": "anatomy", "description": "Head-stabilized RPE + cornea arc fit & iris rotation angles.", "scope": "frame", "images": stage_imgs["eye_angle_fit"], "metrics": stage_metrics["eye_angle_fit"]},
            {"id": "tracked_overlay", "title": "Final Tracked Overlay", "category": "temporal", "description": "Dual-panel verification overlay with struggle/flash state masking.", "scope": "frame", "images": stage_imgs["tracked_overlay"], "metrics": stage_metrics["tracked_overlay"]},
            {"id": "spotcheck_qc", "title": "Spotcheck Montage", "category": "qa", "description": "Multi-frame montage across OKR epochs, peak saccades, flashes, and struggles.", "scope": "session", "image": spot_path.name},
            {"id": "trace_qc", "title": "Full-Session Trace QC", "category": "qa", "description": "Eye angles, vergence, head motion, correlation, and stimulus epochs.", "scope": "session", "image": trace_path.name},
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
    """Process one agarose-embedded adult zebrafish recording end-to-end."""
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

    calib, arr_canon = calibrate_session(vid, c_root, save_overlay=False)
    if calibrate_only:
        save_cal_overlay(calib, cal_path)
        return cal_path

    head_x_c: Optional[np.ndarray] = None
    head_y_c: Optional[np.ndarray] = None
    head_ang_c: Optional[np.ndarray] = None
    if from_csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"--from-csv requested, but CSV missing: {csv_path}")
        df = pd.read_csv(csv_path)
        save_cal_overlay(calib, cal_path)
    else:
        head_x_c, head_y_c, head_ang_c, head_corr, is_struggle = _track_head_pose(
            arr_canon, calib.is_flash, calib.fdiff, calib.ref_med,
            {"hx": calib.head_x0_c, "hy": calib.head_y0_c, "head_ang_img_rad": calib.head_ang0_img_rad, "iod": calib.warp_iod_px},
        )
        med_stab, eye_motion, _ = _build_head_stabilized_summary(
            arr_canon, calib.is_flash, is_struggle, head_x_c, head_y_c, head_ang_c, head_corr, calib.warp_iod_px,
        )
        calib.med_head_stab = med_stab
        calib.eye_motion_stab = eye_motion

        # Calibrate symmetric eye pivots and oriented resting iris chords in head-stabilized coordinates
        d_eye, y_eye, a_eye, b_rpe = _calibrate_symmetric_eyeballs(med_stab, eye_motion)
        b_cor = 0.58 * b_rpe
        lp_x, lp_y = STAB_CX - d_eye, y_eye
        rp_x, rp_y = STAB_CX + d_eye, y_eye
        l_ch_x, l_ch_y, l_phi0 = _fit_iris_chord_near_eye(med_stab, lp_x, lp_y, -1.0, a_eye, b_rpe)
        r_ch_x, r_ch_y, r_phi0 = _fit_iris_chord_near_eye(med_stab, rp_x, rp_y, +1.0, a_eye, b_rpe)

        calib.left_eye = EyeModel(
            "left_eye", lp_x, lp_y, a_eye, math.radians(l_phi0), -1.0,
            semi_minor_s=b_rpe, cornea_minor_s=b_cor, chord_dx_s=l_ch_x - lp_x, chord_dy_s=l_ch_y - lp_y,
        )
        calib.right_eye = EyeModel(
            "right_eye", rp_x, rp_y, a_eye, math.radians(r_phi0), +1.0,
            semi_minor_s=b_rpe, cornea_minor_s=b_cor, chord_dx_s=r_ch_x - rp_x, chord_dy_s=r_ch_y - rp_y,
        )

        M_s2c0 = _pose_to_M_stab2canon(calib.head_x0_c, calib.head_y0_c, calib.head_ang0_img_rad, calib.warp_iod_px)
        calib.left_x0_c = float(M_s2c0[0, 0] * l_ch_x + M_s2c0[0, 1] * l_ch_y + M_s2c0[0, 2])
        calib.left_y0_c = float(M_s2c0[1, 0] * l_ch_x + M_s2c0[1, 1] * l_ch_y + M_s2c0[1, 2])
        calib.right_x0_c = float(M_s2c0[0, 0] * r_ch_x + M_s2c0[0, 1] * r_ch_y + M_s2c0[0, 2])
        calib.right_y0_c = float(M_s2c0[1, 0] * r_ch_x + M_s2c0[1, 1] * r_ch_y + M_s2c0[1, 2])
        calib.iod_px = math.hypot(calib.right_x0_c - calib.left_x0_c, calib.right_y0_c - calib.left_y0_c)

        eye_tr = track_eyes(arr_canon, calib, head_x_c, head_y_c, head_ang_c, is_struggle)
        save_cal_overlay(calib, cal_path)

        # Report inter-ocular midpoint in CSV/overlays while keeping ECC head trajectory exact
        head_mid_y_s = 0.5 * (l_ch_y + r_ch_y)
        head_io_x = np.full_like(head_x_c, np.nan)
        head_io_y = np.full_like(head_y_c, np.nan)
        for t in range(calib.n_frames):
            if np.isfinite(head_x_c[t]):
                Mt = _pose_to_M_stab2canon(float(head_x_c[t]), float(head_y_c[t]), float(head_ang_c[t]), calib.warp_iod_px)
                head_io_x[t] = float(Mt[0, 0] * STAB_CX + Mt[0, 1] * head_mid_y_s + Mt[0, 2])
                head_io_y[t] = float(Mt[1, 0] * STAB_CX + Mt[1, 1] * head_mid_y_s + Mt[1, 2])
        calib.head_x0_c = 0.5 * (calib.left_x0_c + calib.right_x0_c)
        calib.head_y0_c = 0.5 * (calib.left_y0_c + calib.right_y0_c)

        df = build_final_dataframe(calib, head_io_x, head_io_y, head_ang_c, head_corr, is_struggle, eye_tr)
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
            head_x_c=head_x_c,
            head_y_c=head_y_c,
            head_ang_c=head_ang_c,
        )

    return csv_path


# ---------------------------------------------------------------------------
# CLI & Embedded Lazy-Imported Tkinter GUI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated adult zebrafish eye-rotation tracker.")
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


class ZfishAdultTrackerGUI:
    """Tkinter/ttk GUI for selecting adult zebrafish videos, configuring options, and running tracking."""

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
        self.status_var = tk.StringVar(value="Ready — select adult zebrafish AVI video(s) or a folder.")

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

        in_frame = ttk.LabelFrame(main_frame, text="Input Adult Zebrafish Videos (AVI preferred)", padding=8)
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
            btn_add_files, btn_add_folder, btn_remove, btn_clear,
            out_entry, btn_out, btn_out_clr,
            cache_entry, btn_cache, btn_cache_clr,
            chk_video, chk_skip, chk_cal, chk_csv,
            sp_workers, sp_stride, self.run_btn,
        ]

    def _on_add_files(self) -> None:
        picked = self._filedialog.askopenfilenames(
            parent=self.root,
            title="Select adult zebrafish video(s)",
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
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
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
    root.title("Zebrafish Adult Eye-Rotation Tracker")
    root.geometry("880x640")
    gui = ZfishAdultTrackerGUI(root, initial_args)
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
