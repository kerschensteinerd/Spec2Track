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
    """Calibrated anatomical eye geometry in head-stabilized coordinates (IOD = STAB_IOD)."""

    def __init__(
        self,
        name: str,
        cx_s: float,
        cy_s: float,
        semi_major_s: float,
        semi_minor_s: float,
        theta0_rel_head_rad: float,
        sign_lat: float,
    ) -> None:
        self.name = name
        self.cx_s = cx_s
        self.cy_s = cy_s
        self.semi_major_s = semi_major_s
        self.semi_minor_s = semi_minor_s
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

    # Rigid cranium/snout mask excluding both eyes (generously), barbels, and posterior opercular gill flaps
    yy, xx = np.mgrid[0:HEAD_TPL_H, 0:HEAD_TPL_W].astype(np.float32)
    mask = np.zeros((HEAD_TPL_H, HEAD_TPL_W), dtype=np.uint8)
    mask[(((xx - HEAD_TPL_CX) / 86.0) ** 2 + ((yy - (HEAD_TPL_CY + 8.0)) / 98.0) ** 2) <= 1.0] = 255
    smin_w = 0.24 * HEAD_WORK_IOD
    smaj_w = 0.34 * HEAD_WORK_IOD
    for ex_t in (HEAD_TPL_CX - 0.5 * HEAD_WORK_IOD, HEAD_TPL_CX + 0.5 * HEAD_WORK_IOD):
        mask[(((xx - ex_t) / (smin_w * 1.75)) ** 2 + ((yy - HEAD_TPL_CY) / (smaj_w * 1.55)) ** 2) <= 1.0] = 0
    mask[yy < (HEAD_TPL_CY - 92.0)] = 0
    mask[(yy > (HEAD_TPL_CY + 45.0)) & (np.abs(xx - HEAD_TPL_CX) > 42.0)] = 0

    # Band-pass feature: invariant to smooth spotlight ramps while retaining soft-focus cranial contour
    def feat(im: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(im, (0, 0), sigmaX=1.2) - 0.90 * cv2.GaussianBlur(im, (0, 0), sigmaX=16.0)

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
            if cc_cand >= cc_best - 0.005:
                M_now = M_cand
                cc_best = max(float(cc), cc_cand)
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
        if need_relock:
            _, (rx_g, ry_g, ra_g) = global_relock(cur_sm)
            M_cur = pose_to_M(rx_g, ry_g, ra_g)
            need_relock = False

        cc, M_try = ecc_step(cur_sm, M_cur)
        if cc < 0.62:
            _, (rx_g, ry_g, ra_g) = global_relock(cur_sm)
            M_g = pose_to_M(rx_g, ry_g, ra_g)
            cc2, M_g2 = ecc_step(cur_sm, M_g)
            if cc2 > cc + 0.03:
                cc, M_try = cc2, M_g2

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
    eye_motion = (np.percentile(stack, 95, axis=0) - np.percentile(stack, 5, axis=0)).astype(np.float32)
    return med_stab, eye_motion, samp


def _fit_baseline_eye_axis_stab(
    med_stab: np.ndarray,
    cx_s: float,
    cy_s: float,
    semi_maj: float,
    semi_min: float,
    sign_lat: float,
) -> float:
    """Estimate mild baseline anatomical eye orientation relative to head axis (bounded within +-18 deg)."""
    pr = int(round(max(semi_maj, semi_min) * 1.15))
    patch = cv2.getRectSubPix(med_stab, (2 * pr + 1, 2 * pr + 1), (float(cx_s), float(cy_s)))
    yy, xx = np.mgrid[-pr : pr + 1, -pr : pr + 1].astype(np.float64)
    in_e = (((xx / semi_min) ** 2 + (yy / semi_maj) ** 2) <= 1.0) & (sign_lat * xx >= -0.70 * semi_min)
    vals = patch[in_e]
    if vals.size < 30:
        return 0.0
    thr = float(np.percentile(vals, 35))
    sel = in_e & (patch <= thr)
    ys_b, xs_b = np.where(sel)
    if len(xs_b) < 20:
        return 0.0
    dx = xs_b.astype(np.float64) - pr
    dy = ys_b.astype(np.float64) - pr
    uxx = float((dx * dx).mean())
    uyy = float((dy * dy).mean())
    uxy = float((dx * dy).mean())
    # Major axis angle relative to UP (0, -1), where + is CCW (dx < 0 when dy < 0):
    # eigenvector of largest eigenvalue
    ang_img = 0.5 * math.atan2(2.0 * uxy, uxx - uyy)
    # Two opposite directions; pick the one pointing upward (sin(ang_img) < 0)
    if math.sin(ang_img) > 0:
        ang_img -= math.pi
    # Relative to UP (-pi/2): positive CCW means ang_img = -pi/2 - theta_ccw => theta_ccw = -pi/2 - ang_img
    theta_ccw = wrap_rad_pm_pi(-0.5 * math.pi - ang_img)
    return float(np.clip(theta_ccw, -math.radians(18.0), math.radians(18.0)))


# ---------------------------------------------------------------------------
# Zero-Shrinkage Bilateral Eye Rotation Tracker (in Head-Stabilized Frame)
# ---------------------------------------------------------------------------
def _grad_mag(patch: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _track_single_eye_stab(
    arr_canon: np.ndarray,
    is_flash: np.ndarray,
    is_struggle: np.ndarray,
    head_x_c: np.ndarray,
    head_y_c: np.ndarray,
    head_ang_c: np.ndarray,
    iod_px: float,
    med_stab: np.ndarray,
    eye: EyeModel,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track single eye rotation (dtheta_ccw_deg, corr, cx_stab, cy_stab) via 2-stage sharp template & ZNCC."""
    n = arr_canon.shape[0]
    valid_idx = np.where((~is_flash) & (~is_struggle) & np.isfinite(head_x_c))[0]

    pr = max(44, int(round(max(eye.semi_major_s, eye.semi_minor_s) * 1.55 + 6)))
    sz = 2 * pr + 1

    # Local eye ellipse frame aligned to baseline eye major axis (rotated CCW by theta0_rel_head_rad from UP)
    yy, xx = np.mgrid[-pr : pr + 1, -pr : pr + 1].astype(np.float32)
    # Forward axis of eye at theta0 CCW from (0,-1) is (-sin(th), -cos(th)); lateral right is (cos(th), -sin(th))
    ct = math.cos(eye.theta0_rel_head_rad)
    st = math.sin(eye.theta0_rel_head_rad)
    # Projection onto major axis (u_maj, + = anterior) and minor axis (v_min, + = right)
    u_maj = -xx * st - yy * ct
    v_min = xx * ct - yy * st

    # Tight eye-only mask: covers dark eyecup + lateral protruding corneal/lens dome, excludes static medial cranium
    a_m = eye.semi_major_s * 1.16
    b_m = eye.semi_minor_s * 1.24
    base_mask = (
        (((u_maj / a_m) ** 2 + (v_min / b_m) ** 2) <= 1.0)
        & (eye.sign_lat * xx >= -0.78 * eye.semi_minor_s)
    ).astype(np.float32)

    r_ell = np.sqrt((u_maj / max(1.0, eye.semi_major_s)) ** 2 + (v_min / max(1.0, eye.semi_minor_s)) ** 2)
    weight_map = (0.45 + 0.55 * np.exp(-0.5 * ((r_ell - 0.85) / 0.32) ** 2)).astype(np.float32) * base_mask

    # Precompute head-stabilized eye patch extractor directly from raw canonical frame t (single bilinear warp!)
    # Patch pixel (px, py) corresponds to stabilized coords (eye.cx_s + ox + px - pr, eye.cy_s + oy + py - pr)
    def _extract_eye_patch(t: int, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
        M_s2c = _pose_to_M_stab2canon(float(head_x_c[t]), float(head_y_c[t]), float(head_ang_c[t]), iod_px)
        # M_p2s maps patch (px, py) -> stab (xs, ys): xs = px + (eye.cx_s + ox - pr), ys = py + (eye.cy_s + oy - pr)
        tx_p = eye.cx_s + ox - float(pr)
        ty_p = eye.cy_s + oy - float(pr)
        A_s2c = np.vstack([M_s2c, [0.0, 0.0, 1.0]]).astype(np.float64)
        B_p2s = np.array([[1.0, 0.0, tx_p], [0.0, 1.0, ty_p], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_p2c = (A_s2c @ B_p2s)[:2].astype(np.float32)
        return cv2.warpAffine(
            arr_canon[t], M_p2c, (sz, sz),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)

    med_patch = cv2.getRectSubPix(med_stab, (sz, sz), (float(eye.cx_s), float(eye.cy_s))).astype(np.float32)

    if len(valid_idx) == 0:
        nan_a = np.full(n, np.nan, dtype=np.float64)
        return nan_a, nan_a.copy(), nan_a.copy(), nan_a.copy()

    cand_frames = valid_idx[np.linspace(0, len(valid_idx) - 1, min(80, len(valid_idx)), dtype=int)]
    best_ref_t = int(cand_frames[0])
    best_ref_sc = 1e12
    m_bool = base_mask > 0.5
    for t in cand_frames:
        p_t = _extract_eye_patch(int(t))
        diff = float(np.mean(np.abs((p_t - p_t.mean()) - (med_patch - med_patch.mean()))[m_bool]))
        if diff < best_ref_sc:
            best_ref_sc = diff
            best_ref_t = int(t)

    tpl0 = _extract_eye_patch(best_ref_t)

    def _build_rot_bank(tpl_img: np.ndarray, angles_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tpl_g = _grad_mag(tpl_img)
        n_a = len(angles_deg)
        n_p = sz * sz
        vi = np.zeros((n_a, n_p), dtype=np.float32)
        vg = np.zeros((n_a, n_p), dtype=np.float32)
        wm = np.zeros((n_a, n_p), dtype=np.float32)
        for k, ang in enumerate(angles_deg):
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

            wm[k, m_b] = np.sqrt(w_b)
            vi[k, m_b] = iv_w
            vg[k, m_b] = gv_w
        return vi, vg, wm

    def _score_bank(cur_img: np.ndarray, cur_g: np.ndarray, vi: np.ndarray, vg: np.ndarray, wm: np.ndarray) -> np.ndarray:
        ci = cur_img.ravel()
        cg = cur_g.ravel()
        w_sq = wm * wm
        mean_i = w_sq @ ci
        mean_g = w_sq @ cg
        num_i = (vi * wm) @ ci
        num_g = (vg * wm) @ cg
        ci2 = w_sq @ (ci * ci) - mean_i * mean_i
        cg2 = w_sq @ (cg * cg) - mean_g * mean_g
        zncc_i = num_i / np.sqrt(np.maximum(1e-8, ci2))
        zncc_g = num_g / np.sqrt(np.maximum(1e-8, cg2))
        return 0.50 * zncc_i + 0.50 * zncc_g

    # Stage 1: Coarse pass (-44..+44 deg, step 1.5 deg) to synthesize noise-free sharp canonical template
    coarse_grid = np.arange(-44.0, 44.5, 1.5, dtype=np.float32)
    vi1, vg1, wm1 = _build_rot_bank(tpl0, coarse_grid)
    ang_s1 = np.full(n, np.nan, dtype=np.float64)
    sc_s1 = np.full(n, np.nan, dtype=np.float64)
    for t in valid_idx:
        p_t = _extract_eye_patch(int(t))
        g_t = _grad_mag(p_t)
        scores = _score_bank(p_t, g_t, vi1, vg1, wm1)
        bi = int(np.argmax(scores))
        ang_s1[t] = float(coarse_grid[bi])
        sc_s1[t] = float(scores[bi])

    med_s1 = float(np.nanmedian(ang_s1))
    good_s1 = valid_idx[np.isfinite(sc_s1[valid_idx]) & (sc_s1[valid_idx] >= np.nanpercentile(sc_s1[valid_idx], 40))]
    if len(good_s1) >= 5:
        ord_s1 = good_s1[np.argsort(np.abs(ang_s1[good_s1] - med_s1))[:20]]
        aligned_tpls = []
        for t in ord_s1:
            p_t = _extract_eye_patch(int(t))
            p_norm = (p_t - float(p_t.mean())) * (float(med_patch.std()) / max(1e-4, float(p_t.std()))) + float(med_patch.mean())
            d_ang = float(ang_s1[t] - med_s1)
            M = cv2.getRotationMatrix2D((float(pr), float(pr)), -d_ang, 1.0)
            aligned_tpls.append(cv2.warpAffine(p_norm, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        tpl_sharp = np.median(np.stack(aligned_tpls, axis=0), axis=0).astype(np.float32)
    else:
        tpl_sharp = tpl0
        med_s1 = 0.0

    # Stage 2: Precomputed 0.5 deg fine rotation bank + 5-point sub-pixel pivot offset refinement
    fine_step = 0.5
    fine_grid = np.arange(-46.0, 46.0 + 0.5 * fine_step, fine_step, dtype=np.float32)
    vi_all, vg_all, wm_all = _build_rot_bank(tpl_sharp, fine_grid)
    coarse_step_idx = 3
    coarse_indices = np.arange(0, len(fine_grid), coarse_step_idx)
    vi_c, vg_c, wm_c = vi_all[coarse_indices], vg_all[coarse_indices], wm_all[coarse_indices]

    shift_step = 2.8  # ~1.75% of STAB_IOD=160 px
    offsets = [(0.0, 0.0), (shift_step, 0.0), (-shift_step, 0.0), (0.0, shift_step), (0.0, -shift_step)]

    angs_out = np.full(n, np.nan, dtype=np.float64)
    corrs_out = np.full(n, np.nan, dtype=np.float64)
    ox_out = np.full(n, np.nan, dtype=np.float64)
    oy_out = np.full(n, np.nan, dtype=np.float64)

    for t in valid_idx:
        p0 = _extract_eye_patch(int(t), 0.0, 0.0)
        g0 = _grad_mag(p0)
        sc0 = _score_bank(p0, g0, vi_c, vg_c, wm_c)
        bi_c = int(coarse_indices[int(np.argmax(sc0))])
        # Wide +-9 deg fine window so 5-point pivot offset shifts never clip at f_lo/f_hi
        f_lo = max(0, bi_c - 18)
        f_hi = min(len(fine_grid), bi_c + 19)

        vi_f, vg_f, wm_f = vi_all[f_lo:f_hi], vg_all[f_lo:f_hi], wm_all[f_lo:f_hi]
        best_fine_scores = _score_bank(p0, g0, vi_f, vg_f, wm_f)
        best_sc = float(np.max(best_fine_scores))
        best_ox, best_oy = 0.0, 0.0

        for ox, oy in offsets[1:]:
            po = _extract_eye_patch(int(t), ox, oy)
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
        ox_out[t] = best_ox
        oy_out[t] = best_oy

    return angs_out, corrs_out, eye.cx_s + ox_out, eye.cy_s + oy_out


def track_eyes(
    arr_canon: np.ndarray,
    calib: SessionCalibration,
    head_x_c: np.ndarray,
    head_y_c: np.ndarray,
    head_ang_c: np.ndarray,
    is_struggle: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Track left and right eye rotations and map all eye landmarks back to canonical coordinates."""
    n = calib.n_frames
    l_dth, l_corr, l_cx_s, l_cy_s = _track_single_eye_stab(
        arr_canon, calib.is_flash, is_struggle, head_x_c, head_y_c, head_ang_c,
        calib.iod_px, calib.med_head_stab, calib.left_eye,
    )
    r_dth, r_corr, r_cx_s, r_cy_s = _track_single_eye_stab(
        arr_canon, calib.is_flash, is_struggle, head_x_c, head_y_c, head_ang_c,
        calib.iod_px, calib.med_head_stab, calib.right_eye,
    )

    l_ang_deg = wrap_deg_pm180(math.degrees(calib.left_eye.theta0_rel_head_rad) + l_dth)
    r_ang_deg = wrap_deg_pm180(math.degrees(calib.right_eye.theta0_rel_head_rad) + r_dth)

    l_rel_deg = wrap_deg_pm180(l_ang_deg - np.nanmedian(l_ang_deg))
    r_rel_deg = wrap_deg_pm180(r_ang_deg - np.nanmedian(r_ang_deg))

    # Compute poles in head-stabilized coords, then map center & poles to canonical coords via M_stab2canon(t)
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

    l_smaj_c = calib.left_eye.semi_major_s * (calib.iod_px / STAB_IOD)
    l_smin_c = calib.left_eye.semi_minor_s * (calib.iod_px / STAB_IOD)
    r_smaj_c = calib.right_eye.semi_major_s * (calib.iod_px / STAB_IOD)
    r_smin_c = calib.right_eye.semi_minor_s * (calib.iod_px / STAB_IOD)

    def _map_pt(M: np.ndarray, xs: float, ys: float) -> Tuple[float, float]:
        return float(M[0, 0] * xs + M[0, 1] * ys + M[0, 2]), float(M[1, 0] * xs + M[1, 1] * ys + M[1, 2])

    for t in range(n):
        if calib.is_flash[t] or is_struggle[t] or not np.isfinite(head_x_c[t]):
            continue
        M_s2c = _pose_to_M_stab2canon(float(head_x_c[t]), float(head_y_c[t]), float(head_ang_c[t]), calib.iod_px)

        if np.isfinite(l_ang_deg[t]):
            al = math.radians(float(l_ang_deg[t]))
            ux, uy = -math.sin(al), -math.cos(al)
            cx_s, cy_s = float(l_cx_s[t]), float(l_cy_s[t])
            l_cx_c[t], l_cy_c[t] = _map_pt(M_s2c, cx_s, cy_s)
            l_ax_c[t], l_ay_c[t] = _map_pt(M_s2c, cx_s + calib.left_eye.semi_major_s * ux, cy_s + calib.left_eye.semi_major_s * uy)
            l_px_c[t], l_py_c[t] = _map_pt(M_s2c, cx_s - calib.left_eye.semi_major_s * ux, cy_s - calib.left_eye.semi_major_s * uy)

        if np.isfinite(r_ang_deg[t]):
            ar = math.radians(float(r_ang_deg[t]))
            ux, uy = -math.sin(ar), -math.cos(ar)
            cx_s, cy_s = float(r_cx_s[t]), float(r_cy_s[t])
            r_cx_c[t], r_cy_c[t] = _map_pt(M_s2c, cx_s, cy_s)
            r_ax_c[t], r_ay_c[t] = _map_pt(M_s2c, cx_s + calib.right_eye.semi_major_s * ux, cy_s + calib.right_eye.semi_major_s * uy)
            r_px_c[t], r_py_c[t] = _map_pt(M_s2c, cx_s - calib.right_eye.semi_major_s * ux, cy_s - calib.right_eye.semi_major_s * uy)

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
    iod_px = float(anat["iod"])
    semi_maj_s = 0.34 * STAB_IOD
    semi_min_s = 0.24 * STAB_IOD

    M_s2c0 = _pose_to_M_stab2canon(float(anat["hx"]), float(anat["hy"]), float(anat["head_ang_img_rad"]), iod_px)
    med_stab0 = cv2.warpAffine(
        ref_med, M_s2c0, (STAB_W, STAB_H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    l_cx_s, l_cy_s = STAB_CX - 0.5 * STAB_IOD, STAB_CY
    r_cx_s, r_cy_s = STAB_CX + 0.5 * STAB_IOD, STAB_CY
    l_th0 = _fit_baseline_eye_axis_stab(med_stab0, l_cx_s, l_cy_s, semi_maj_s, semi_min_s, -1.0)
    r_th0 = _fit_baseline_eye_axis_stab(med_stab0, r_cx_s, r_cy_s, semi_maj_s, semi_min_s, +1.0)

    left_eye = EyeModel("left_eye", l_cx_s, l_cy_s, semi_maj_s, semi_min_s, l_th0, -1.0)
    right_eye = EyeModel("right_eye", r_cx_s, r_cy_s, semi_maj_s, semi_min_s, r_th0, +1.0)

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
        head_x0_c=float(anat["hx"]),
        head_y0_c=float(anat["hy"]),
        head_ang0_img_rad=float(anat["head_ang_img_rad"]),
        iod_px=iod_px,
        left_x0_c=float(anat["lx"]),
        left_y0_c=float(anat["ly"]),
        right_x0_c=float(anat["rx"]),
        right_y0_c=float(anat["ry"]),
        left_eye=left_eye,
        right_eye=right_eye,
        med_head_stab=med_stab0,
        eye_motion_stab=np.zeros_like(med_stab0),
    )

    if save_overlay:
        save_cal_overlay(calib, cache_dir / f"{video_path.stem}_cal_overlay.png")

    return calib, arr_canon


def save_cal_overlay(calib: SessionCalibration, out_path: Path) -> None:
    """Save _cal_overlay.png showing calibrated silhouette, eyes, IOD ruler, stabilized median, and eye motion."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left_vis = cv2.cvtColor(np.clip(calib.ref_med, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cnts, _ = cv2.findContours(calib.sil_ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(left_vis, cnts, -1, (0, 220, 0), 2, cv2.LINE_AA)

    hx, hy = int(round(calib.head_x0_c)), int(round(calib.head_y0_c))
    ax_end = (
        int(round(calib.head_x0_c + 0.9 * calib.iod_px * math.cos(calib.head_ang0_img_rad))),
        int(round(calib.head_y0_c + 0.9 * calib.iod_px * math.sin(calib.head_ang0_img_rad))),
    )
    cv2.arrowedLine(left_vis, (hx, hy), ax_end, (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.22)
    cv2.line(
        left_vis,
        (int(round(calib.left_x0_c)), int(round(calib.left_y0_c))),
        (int(round(calib.right_x0_c)), int(round(calib.right_y0_c))),
        (0, 255, 0), 2, cv2.LINE_AA,
    )

    scale_c = calib.iod_px / STAB_IOD
    for em, cx0, cy0, col in (
        (calib.left_eye, calib.left_x0_c, calib.left_y0_c, (255, 255, 0)),
        (calib.right_eye, calib.right_x0_c, calib.right_y0_c, (255, 0, 255)),
    ):
        ang_d = math.degrees(calib.head_ang0_img_rad - em.theta0_rel_head_rad)
        cv2.ellipse(
            left_vis,
            (int(round(cx0)), int(round(cy0))),
            (int(round(em.semi_major_s * scale_c)), int(round(em.semi_minor_s * scale_c))),
            ang_d, 0, 360, col, 3, cv2.LINE_AA,
        )
        cv2.circle(left_vis, (int(round(cx0)), int(round(cy0))), 5, col, -1, cv2.LINE_AA)

    med_s = calib.med_head_stab if calib.med_head_stab is not None else np.zeros((STAB_H, STAB_W), dtype=np.float32)
    stab_vis = cv2.cvtColor(np.clip(med_s, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for em, col in ((calib.left_eye, (255, 255, 0)), (calib.right_eye, (255, 0, 255))):
        ang_s = -90.0 - math.degrees(em.theta0_rel_head_rad)
        cv2.ellipse(
            stab_vis,
            (int(round(em.cx_s)), int(round(em.cy_s))),
            (int(round(em.semi_major_s)), int(round(em.semi_minor_s))),
            ang_s, 0, 360, col, 2, cv2.LINE_AA,
        )
        cv2.circle(stab_vis, (int(round(em.cx_s)), int(round(em.cy_s))), 4, col, -1, cv2.LINE_AA)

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
    ax2.set_title(f"Head-Stabilized Median (IOD={STAB_IOD:.0f}px)")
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
            smaj, smin = row[f"{prefix}_semi_major_px"], row[f"{prefix}_semi_minor_px"]
            if np.isfinite(ex) and np.isfinite(ax) and np.isfinite(px_p):
                z_c = _to_zoom(float(ex), float(ey))
                z_a = _to_zoom(float(ax), float(ay))
                z_p = _to_zoom(float(px_p), float(py_p))
                ang_z_deg = math.degrees(math.atan2(float(z_a[1] - z_c[1]), float(z_a[0] - z_c[0])))
                cv2.ellipse(
                    zoom, z_c,
                    (max(6, int(round(float(smaj) * z_scale))), max(6, int(round(float(smin) * z_scale)))),
                    ang_z_deg, 0, 360, col, 2, cv2.LINE_AA,
                )
                cv2.line(zoom, z_p, z_a, col, 2, cv2.LINE_AA)
                cv2.circle(zoom, z_c, 4, col, -1, cv2.LINE_AA)
                cv2.circle(zoom, z_a, 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(zoom, z_a, 4, col, -1, cv2.LINE_AA)
                cv2.circle(zoom, z_p, 5, col, 2, cv2.LINE_AA)

                # Outward lateral gaze normal perpendicular to major axis
                du_x = z_a[0] - z_c[0]
                du_y = z_a[1] - z_c[1]
                n_len = max(1.0, math.hypot(du_x, du_y))
                n1x, n1y = -du_y / n_len, du_x / n_len
                if ((z_c[0] + n1x * 20 - zh_c[0]) ** 2 + (z_c[1] + n1y * 20 - zh_c[1]) ** 2) < (
                    (z_c[0] - n1x * 20 - zh_c[0]) ** 2 + (z_c[1] - n1y * 20 - zh_c[1]) ** 2
                ):
                    n1x, n1y = -n1x, -n1y
                out_pt = (
                    int(round(z_c[0] + n1x * float(smin) * z_scale * 1.15)),
                    int(round(z_c[1] + n1y * float(smin) * z_scale * 1.15)),
                )
                cv2.line(zoom, z_c, out_pt, (0, 255, 0), 2, cv2.LINE_AA)

                rel_d = row[f"{prefix}_rel_deg"]
                txt_x = max(8, z_c[0] - 58)
                txt_y = min(zoom_sz - 14, z_c[1] + int(round(float(smaj) * z_scale)) + 26)
                cv2.putText(zoom, f"{lbl}: {rel_d:+.1f} deg", (txt_x, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

                # Also mark major axis + anterior pole on raw panel
                cv2.line(vis_full, (int(round(px_p)), int(round(py_p))), (int(round(ax)), int(round(ay))), col, 3, cv2.LINE_AA)
                cv2.circle(vis_full, (int(round(ax)), int(round(ay))), 5, (255, 255, 255), -1, cv2.LINE_AA)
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

    if skip_existing and csv_path.exists() and (no_video or mp4_path.exists()):
        print(f"[Skip] Outputs already exist for {vid.name}")
        return csv_path

    calib, arr_canon = calibrate_session(vid, c_root, save_overlay=False)
    if calibrate_only:
        save_cal_overlay(calib, cal_path)
        return cal_path

    if from_csv:
        if not csv_path.exists():
            raise FileNotFoundError(f"--from-csv requested, but CSV missing: {csv_path}")
        df = pd.read_csv(csv_path)
        save_cal_overlay(calib, cal_path)
    else:
        head_x_c, head_y_c, head_ang_c, head_corr, is_struggle = _track_head_pose(
            arr_canon, calib.is_flash, calib.fdiff, calib.ref_med,
            {"hx": calib.head_x0_c, "hy": calib.head_y0_c, "head_ang_img_rad": calib.head_ang0_img_rad, "iod": calib.iod_px},
        )
        med_stab, eye_motion, _ = _build_head_stabilized_summary(
            arr_canon, calib.is_flash, is_struggle, head_x_c, head_y_c, head_ang_c, head_corr, calib.iod_px,
        )
        calib.med_head_stab = med_stab
        calib.eye_motion_stab = eye_motion
        save_cal_overlay(calib, cal_path)

        eye_tr = track_eyes(arr_canon, calib, head_x_c, head_y_c, head_ang_c, is_struggle)
        df = build_final_dataframe(calib, head_x_c, head_y_c, head_ang_c, head_corr, is_struggle, eye_tr)
        out_root.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"[CSV] Wrote {len(df)} rows -> {csv_path}")

    run_audit(vid, calib, df)
    save_spotcheck_grid(vid, spot_path, calib, df)
    save_trace_qc(trace_path, vid.stem, calib, df)

    if not no_video:
        render_verification_video(vid, mp4_path, calib, df, video_stride=video_stride, video_fps=video_fps)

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
