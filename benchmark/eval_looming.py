#!/usr/bin/env python3
"""
Spec2Track Looming Benchmark (Three-Tier Validation: Untrimmed Full & Trim DLC)
===============================================================================

Evaluates frozen full-video Spec2Track ``*_tracked.csv`` outputs against raw
uncorrected DeepLabCut outputs across all populated ``looming_*`` sessions:

1. **Direct 1:1 full-video mode (default when untrimmed DLC CSV is present):**
   Uses exact native-frame correspondence (``frame 0 .. N-1``) between
   ``<stem>_tracked.csv`` and ``<stem>DLC*.csv`` across the full recording.
2. **Sub-frame timestamp alignment fallback (``--source trim`` or no full DLC):**
   Aligns 754-frame Adobe Premiere ``Trim_*.mp4`` clips (``29.97 fps``) onto
   the raw full video (``~29.78 fps``) via coarse correlation + 1 ms median-
   distance refinement, restricted to the overlapping ``t_full in [0, T_end]``
   window.
3. **Exact 3D arena projection:** imports the 3D pinhole + radial-distortion
   camera calibrator from ``track_looming.py`` so DLC pixel keypoints are
   unprojected onto ``Z = 1.5 cm`` (mouse height), and Spec2Track world ``cm``
   coordinates are projected back into exact image pixels for blinded
   visualization & Tier 2 scoring.
   Verified DLC keypoint mapping (``ChinI_loomingJan5shuffle1_100000``):
     - ``objectA``   -> mouse torso center
     - ``bodypart1`` -> nose
     - ``bodypart2``, ``bodypart3`` -> right & left ears (midpoint = head anchor)
     - ``bodypart4`` -> tail base
     - Harmonized DLC heading = ``tail_base -> ear_midpoint`` vector in world ``cm``
4. **Harmonized kinematics & looming escape endpoints:**
   Identical Savitzky-Golay speed smoothing, shelter radius threshold
   (``shelter_r_cm + 0.8 cm``), reaction time (first ``speed > 40 cm/s`` in
   ``[0, 6 s]`` post-onset, matching ``calcReactionTime.m``), peak escape speed,
   and shelter entry latency applied to both trackers.
5. **Blinded Tier 2 & Tier 3 exports (with rater-preservation safeguards):**
   Stratified raw frames (Tier 2) and identically styled ``Method A`` vs.
   ``Method B`` disagreement pairs (Tier 3) compatible with
   ``adjudicate_blinded.py``. Existing ``tier2_human_*.csv`` or
   ``tier3_scores_*.csv`` files are preserved automatically unless
   ``--force-overwrite-tier2`` / ``--force-overwrite-tier3`` is passed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter

BENCHMARK_DIR = Path(__file__).resolve().parent
SPEC2TRACK_ROOT = BENCHMARK_DIR.parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from eval_vs_dlc import load_pose_csv, safe_pearson, wrap_180  # noqa: E402


# ---------------------------------------------------------------------------
# Lazy import of Spec2Track looming calibrator
# ---------------------------------------------------------------------------

def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_session_meta(stem: str) -> Tuple[Optional[int], str]:
    """Parse contrast (%) and experimenter escape flag (Y/N) from video stem."""
    m = re.search(r"_(\d+)_\d+_([YN])$", stem)
    if not m:
        return None, "unknown"
    return int(m.group(1)), m.group(2)


def _compute_px_per_cm(tl: Any, params: np.ndarray, z_plane: float) -> float:
    """Estimate median arena-interior scale (px/cm) at Z = z_plane."""
    xs = np.linspace(6.0, 54.0, 17)
    ys = np.linspace(3.0, 17.0, 8)
    gx, gy = np.meshgrid(xs, ys)
    pts0 = np.column_stack([gx.ravel(), gy.ravel()])
    pts_dx = np.column_stack([gx.ravel() + 1.0, gy.ravel()])
    pts_dy = np.column_stack([gx.ravel(), gy.ravel() + 1.0])
    p0 = tl.project_world_to_img(pts0, params, z_plane=z_plane)
    px = tl.project_world_to_img(pts_dx, params, z_plane=z_plane)
    py = tl.project_world_to_img(pts_dy, params, z_plane=z_plane)
    sx = np.hypot(px[:, 0] - p0[:, 0], px[:, 1] - p0[:, 1])
    sy = np.hypot(py[:, 0] - p0[:, 0], py[:, 1] - p0[:, 1])
    return float(np.median(np.concatenate([sx, sy])))


# ---------------------------------------------------------------------------
# Sub-frame time alignment & interpolation helpers
# ---------------------------------------------------------------------------

def _interp_circular_deg(t_q: np.ndarray, t_ref: np.ndarray, ang_deg: np.ndarray) -> np.ndarray:
    """Circularly interpolate heading angles (deg) at query timestamps t_q."""
    rad = np.deg2rad(ang_deg)
    c = np.interp(t_q, t_ref, np.cos(rad), left=np.nan, right=np.nan)
    s = np.interp(t_q, t_ref, np.sin(rad), left=np.nan, right=np.nan)
    valid = np.isfinite(c) & np.isfinite(s) & ((c * c + s * s) > 1e-8)
    out = np.full(len(t_q), np.nan, dtype=float)
    out[valid] = wrap_180(np.degrees(np.arctan2(s[valid], c[valid])))
    return out


def align_trim_to_full(
    t_sp: np.ndarray,
    x_sp: np.ndarray,
    y_sp: np.ndarray,
    t_dl: np.ndarray,
    x_dl: np.ndarray,
    y_dl: np.ndarray,
    valid_dl: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Find optimal start offset ``t0`` (s) such that ``t_full(k) = t0 + t_dl(k)``
    aligns the trimmed DLC trajectory with the full-video Spec2Track trajectory.

    Returns ``(t0, align_r_xy, align_med_dist_cm)``.
    """
    t0_min = -6.0
    t0_max = max(1.0, float(t_sp[-1] - t_dl[-1] + 6.0))
    n_coarse = max(60, int(round((t0_max - t0_min) * 30.0)) + 1)

    best_r = -2.0
    best_t0 = 0.0
    for t0 in np.linspace(t0_min, t0_max, n_coarse):
        tq = t0 + t_dl
        ov = valid_dl & (tq >= 0.0) & (tq <= float(t_sp[-1]))
        if int(ov.sum()) < 150:
            continue
        xs = np.interp(tq[ov], t_sp, x_sp)
        ys = np.interp(tq[ov], t_sp, y_sp)
        rx = safe_pearson(xs, x_dl[ov])
        ry = safe_pearson(ys, y_dl[ov])
        if np.isfinite(rx) and np.isfinite(ry):
            r_xy = 0.5 * (rx + ry)
        elif np.isfinite(rx):
            r_xy = rx
        else:
            continue
        if r_xy > best_r:
            best_r = r_xy
            best_t0 = float(t0)

    if best_r < 0.5:
        raise RuntimeError(f"Coarse trajectory alignment failed (best r={best_r:.4f})")

    # Fine 1 ms search minimizing median 2D Euclidean discrepancy in cm
    best_med = float("inf")
    fine_t0 = best_t0
    for t0 in np.linspace(best_t0 - 0.15, best_t0 + 0.15, 301):
        tq = t0 + t_dl
        ov = valid_dl & (tq >= 0.0) & (tq <= float(t_sp[-1]))
        if int(ov.sum()) < 150:
            continue
        xs = np.interp(tq[ov], t_sp, x_sp)
        ys = np.interp(tq[ov], t_sp, y_sp)
        med = float(np.median(np.hypot(xs - x_dl[ov], ys - y_dl[ov])))
        if med < best_med:
            best_med = med
            fine_t0 = float(t0)

    # Recompute exact Pearson r at refined offset
    tq_f = fine_t0 + t_dl
    ov_f = valid_dl & (tq_f >= 0.0) & (tq_f <= float(t_sp[-1]))
    xs_f = np.interp(tq_f[ov_f], t_sp, x_sp)
    ys_f = np.interp(tq_f[ov_f], t_sp, y_sp)
    r_final = float(np.nanmean([safe_pearson(xs_f, x_dl[ov_f]), safe_pearson(ys_f, y_dl[ov_f])]))
    return fine_t0, r_final, best_med


# ---------------------------------------------------------------------------
# Harmonized Looming Kinematics & Endpoints
# ---------------------------------------------------------------------------

def _contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive (start, end) index pairs for True runs in a 1D bool array."""
    runs: List[Tuple[int, int]] = []
    in_run = False
    s = 0
    for i, val in enumerate(mask):
        if val and not in_run:
            s = i
            in_run = True
        elif not val and in_run:
            runs.append((s, i - 1))
            in_run = False
    if in_run:
        runs.append((s, len(mask) - 1))
    return runs


def _smooth_speed(x: np.ndarray, y: np.ndarray, fps: float) -> np.ndarray:
    """
    Compute mouse speed (cm/s) identically over contiguous finite runs without
    interpolating across missing gaps (matching eval_predation.py).
    """
    n = len(x)
    speed = np.full(n, np.nan, dtype=float)
    dt = 1.0 / max(1.0, float(fps))
    for s, e in _contiguous_runs(np.isfinite(x) & np.isfinite(y)):
        length = e - s + 1
        if length >= 5:
            xs = savgol_filter(x[s : e + 1], 5, 2)
            ys = savgol_filter(y[s : e + 1], 5, 2)
            vx = np.gradient(xs, dt)
            vy = np.gradient(ys, dt)
            speed[s : e + 1] = np.hypot(vx, vy)
        elif length >= 2:
            vx = np.gradient(x[s : e + 1], dt)
            vy = np.gradient(y[s : e + 1], dt)
            speed[s : e + 1] = np.hypot(vx, vy)
    return speed


def compute_looming_endpoints(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    heading_deg: np.ndarray,
    t_rel_stim: np.ndarray,
    shelter_xy: Tuple[float, float],
    shelter_r_cm: float,
    fps: float,
    speed_threshold: float,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply identical kinematics, shelter-zone threshold, and looming escape
    endpoints (peak speed, reaction time, shelter entry) to one tracker.
    """
    n = len(x_cm)
    sx_c, sy_c = shelter_xy
    dist_sh = np.where(
        np.isfinite(x_cm) & np.isfinite(y_cm),
        np.hypot(x_cm - sx_c, y_cm - sy_c),
        np.nan,
    )
    in_sh = np.isfinite(dist_sh) & (dist_sh <= (shelter_r_cm + 0.8))
    speed = _smooth_speed(x_cm, y_cm, fps)

    has_torso = np.isfinite(x_cm) & np.isfinite(y_cm)
    has_hdg = np.isfinite(heading_deg)

    base_mask = (t_rel_stim >= -5.0) & (t_rel_stim < 0.0) & np.isfinite(speed)
    esc_mask = (t_rel_stim >= 0.0) & (t_rel_stim <= 6.0) & np.isfinite(speed)
    post10_mask = (t_rel_stim >= 0.0) & (t_rel_stim <= 10.0)

    baseline_speed = float(np.nanmean(speed[base_mask])) if np.any(base_mask) else float("nan")
    peak_escape_speed = float(np.nanmax(speed[esc_mask])) if np.any(esc_mask) else float("nan")

    rt_s = float("nan")
    esc_idxs = np.where(esc_mask & (speed > speed_threshold))[0]
    if len(esc_idxs) > 0:
        rt_s = float(t_rel_stim[esc_idxs[0]])
    escaped = bool(np.isfinite(rt_s))

    # Onset shelter status (closest overlapping sample to t_rel_stim == 0)
    onset_idx = int(np.argmin(np.abs(t_rel_stim)))
    in_sh_onset = bool(in_sh[onset_idx]) if has_torso[onset_idx] else False

    post_sh_idxs = np.where(post10_mask & in_sh)[0]
    if in_sh_onset:
        entered_post = False
        sh_lat_s = 0.0
    elif len(post_sh_idxs) > 0:
        entered_post = True
        sh_lat_s = float(t_rel_stim[post_sh_idxs[0]])
    else:
        entered_post = False
        sh_lat_s = float("nan")

    post_dist_valid = post10_mask & np.isfinite(dist_sh)
    min_dist_post = float(np.nanmin(dist_sh[post_dist_valid])) if np.any(post_dist_valid) else float("nan")
    mean_dist = float(np.nanmean(dist_sh)) if np.any(np.isfinite(dist_sh)) else float("nan")
    frac_sh = float(np.sum(in_sh) / max(1, int(np.sum(has_torso)))) if np.any(has_torso) else float("nan")

    frame_df = pd.DataFrame({
        "dist_shelter_cm": dist_sh,
        "speed_cm_s": speed,
        "in_shelter": in_sh,
    })
    endpoints: Dict[str, Any] = {
        "n_overlap_frames": int(n),
        "tracked_torso_pct": round(100.0 * float(np.mean(has_torso)), 2),
        "tracked_heading_pct": round(100.0 * float(np.mean(has_hdg)), 2),
        "baseline_mean_speed_cm_s": round(baseline_speed, 3) if np.isfinite(baseline_speed) else float("nan"),
        "peak_escape_speed_cm_s": round(peak_escape_speed, 3) if np.isfinite(peak_escape_speed) else float("nan"),
        "reaction_time_s": round(rt_s, 4) if np.isfinite(rt_s) else float("nan"),
        "escaped_40cms": escaped,
        "in_shelter_at_onset": in_sh_onset,
        "entered_shelter_post_stim": entered_post,
        "shelter_entry_latency_s": round(sh_lat_s, 4) if np.isfinite(sh_lat_s) else float("nan"),
        "min_dist_shelter_post_stim_cm": round(min_dist_post, 3) if np.isfinite(min_dist_post) else float("nan"),
        "mean_dist_shelter_cm": round(mean_dist, 3) if np.isfinite(mean_dist) else float("nan"),
        "frac_in_shelter": round(frac_sh, 4) if np.isfinite(frac_sh) else float("nan"),
    }
    return frame_df, endpoints


def _cohen_kappa_and_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> Tuple[float, float, float]:
    mask = np.isin(y_true, labels) & np.isin(y_pred, labels)
    if int(mask.sum()) == 0:
        return float("nan"), float("nan"), float("nan")
    a = y_true[mask]
    b = y_pred[mask]
    acc = float(np.mean(a == b))
    f1s = []
    pe = 0.0
    n = len(a)
    for lb in labels:
        tp = int(np.sum((a == lb) & (b == lb)))
        fp = int(np.sum((a != lb) & (b == lb)))
        fn = int(np.sum((a == lb) & (b != lb)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
        pe += (int(np.sum(a == lb)) / n) * (int(np.sum(b == lb)) / n)
    macro_f1 = float(np.mean(f1s)) if f1s else float("nan")
    kappa = float((acc - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else float("nan")
    return round(acc, 4), round(macro_f1, 4), round(kappa, 4)


# ---------------------------------------------------------------------------
# Metric summarization
# ---------------------------------------------------------------------------

def _pos_metric_row(
    video: str,
    contrast_pct: Optional[int],
    metric: str,
    unit: str,
    sx: np.ndarray,
    sy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    subset_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    full_dist = np.where(
        np.isfinite(sx) & np.isfinite(sy) & np.isfinite(dx) & np.isfinite(dy),
        np.hypot(sx - dx, sy - dy),
        np.nan,
    )
    if subset_mask is not None:
        m_sub = np.asarray(subset_mask, dtype=bool)
        sx_u = sx[m_sub]
        sy_u = sy[m_sub]
        dx_u = dx[m_sub]
        dy_u = dy[m_sub]
    else:
        sx_u, sy_u, dx_u, dy_u = sx, sy, dx, dy

    n = len(sx_u)
    sv = np.isfinite(sx_u) & np.isfinite(sy_u)
    dv = np.isfinite(dx_u) & np.isfinite(dy_u)
    bv = sv & dv
    dist = np.where(bv, np.hypot(sx_u - dx_u, sy_u - dy_u), np.nan)
    if int(bv.sum()) >= 3:
        bx = float(np.nanmedian((sx_u - dx_u)[bv]))
        by = float(np.nanmedian((sy_u - dy_u)[bv]))
        bc = np.hypot((sx_u - dx_u)[bv] - bx, (sy_u - dy_u)[bv] - by)
        r_xy = float(np.nanmean([safe_pearson(sx_u, dx_u), safe_pearson(sy_u, dy_u)]))
        row: Dict[str, Any] = {
            "video_folder": video,
            "contrast_pct": contrast_pct,
            "metric": metric,
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
            "pearson_r": round(r_xy, 4) if np.isfinite(r_xy) else float("nan"),
            "bias_median": round(float(math.hypot(bx, by)), 4),
            "raw_rmse": round(float(np.sqrt(np.mean(dist[bv] ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(bc ** 2))), 4),
            "mae": round(float(np.mean(dist[bv])), 4),
            "median_abs_err": round(float(np.median(dist[bv])), 4),
            "p95_abs_err": round(float(np.percentile(dist[bv], 95)), 4),
        }
    else:
        row = {
            "video_folder": video,
            "contrast_pct": contrast_pct,
            "metric": metric,
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
        }
    return row, full_dist


def _scalar_metric_row(
    video: str,
    contrast_pct: Optional[int],
    metric: str,
    unit: str,
    s_val: np.ndarray,
    d_val: np.ndarray,
    circular: bool = False,
    subset_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    full_diff = np.where(
        np.isfinite(s_val) & np.isfinite(d_val),
        wrap_180(s_val - d_val) if circular else (s_val - d_val),
        np.nan,
    )
    if subset_mask is not None:
        m_sub = np.asarray(subset_mask, dtype=bool)
        su = s_val[m_sub]
        du = d_val[m_sub]
    else:
        su, du = s_val, d_val

    n = len(su)
    sv = np.isfinite(su)
    dv = np.isfinite(du)
    bv = sv & dv
    diff = np.where(bv, wrap_180(su - du) if circular else (su - du), np.nan)
    abs_d = np.abs(diff)
    if int(bv.sum()) >= 3:
        bmed = float(np.nanmedian(diff[bv]))
        dyn = wrap_180(diff[bv] - bmed) if circular else (diff[bv] - bmed)
        if circular:
            sr = np.deg2rad(su[bv])
            dr = np.deg2rad(du[bv])
            r_val = float(0.5 * (safe_pearson(np.cos(sr), np.cos(dr)) + safe_pearson(np.sin(sr), np.sin(dr))))
        else:
            r_val = safe_pearson(su, du)
        row: Dict[str, Any] = {
            "video_folder": video,
            "contrast_pct": contrast_pct,
            "metric": metric,
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
            "pearson_r": round(r_val, 4) if np.isfinite(r_val) else float("nan"),
            "bias_median": round(bmed, 4),
            "raw_rmse": round(float(np.sqrt(np.mean(diff[bv] ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(dyn ** 2))), 4),
            "mae": round(float(np.mean(abs_d[bv])), 4),
            "median_abs_err": round(float(np.median(abs_d[bv])), 4),
            "p95_abs_err": round(float(np.percentile(abs_d[bv], 95)), 4),
        }
    else:
        row = {
            "video_folder": video,
            "contrast_pct": contrast_pct,
            "metric": metric,
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
        }
    return row, np.abs(full_diff)


# ---------------------------------------------------------------------------
# Identically Styled Tier 3 Blinded Overlays
# ---------------------------------------------------------------------------

def _draw_looming_overlay(
    img: np.ndarray,
    torso_px: Tuple[float, float],
    tip_px: Tuple[float, float],
    panel_label: str,
) -> np.ndarray:
    """Identically styled neutral overlay for Spec2Track or DLC (zero method clues)."""
    out = img.copy()
    h, w = out.shape[:2]
    tx, ty = torso_px
    ax, ay = tip_px

    has_torso = np.isfinite(tx) and np.isfinite(ty)
    has_hdg = has_torso and np.isfinite(ax) and np.isfinite(ay)

    if has_torso:
        pt_t = (int(round(tx)), int(round(ty)))
        cv2.circle(out, pt_t, 7, (255, 255, 0), 2, cv2.LINE_AA)
        if has_hdg:
            pt_a = (int(round(ax)), int(round(ay)))
            cv2.arrowedLine(out, pt_t, pt_a, (255, 255, 0), 2, cv2.LINE_AA, tipLength=0.28)
        else:
            cv2.putText(out, "[No valid heading]", (14, max(66, h // 2 - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(out, "[No valid mouse]", (14, max(66, h // 2 - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv2.LINE_AA)

    cv2.rectangle(out, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(out, panel_label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Overview Figure
# ---------------------------------------------------------------------------

def make_overview_plot(
    frame_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    sample_traces: Dict[str, pd.DataFrame],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=170)
    ax00, ax01, ax02 = axes[0]
    ax10, ax11, ax12 = axes[1]

    # A. Spatial discrepancy across zones (All, Open Arena, In Shelter)
    pos_metrics = ["mouse_torso_cm", "mouse_torso_open_cm", "mouse_torso_shelter_cm", "dist_shelter_cm"]
    pos_labels = ["Torso\n(All)", "Torso\n(Open)", "Torso\n(Shelter)", "Shelter\nDist"]
    meds, iqr_lo, iqr_hi = [], [], []
    for pm in pos_metrics:
        sub = frame_df[frame_df["metric"] == pm]["median_abs_err"].dropna()
        if len(sub):
            m = float(np.median(sub))
            meds.append(m)
            iqr_lo.append(max(0.0, m - float(np.percentile(sub, 25))))
            iqr_hi.append(max(0.0, float(np.percentile(sub, 75)) - m))
        else:
            meds.append(0.0)
            iqr_lo.append(0.0)
            iqr_hi.append(0.0)
    x_pos = np.arange(len(pos_metrics))
    ax00.bar(x_pos, meds, width=0.55, yerr=[iqr_lo, iqr_hi], capsize=4, color=["#1B9E77", "#66A61E", "#7570B3", "#386CB0"], alpha=0.88)
    for i, m in enumerate(meds):
        ax00.text(i, m + iqr_hi[i] + 0.04, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax00.set_xticks(x_pos)
    ax00.set_xticklabels(pos_labels, fontsize=9)
    ax00.set_ylabel("Median Discrepancy (cm)")
    ax00.set_title("A. Spatial Agreement (Spec2Track vs. Raw DLC)")

    # B. Valid-frame coverage: Spec2Track vs Raw DLC (Torso All, Torso Shelter, Heading All)
    cov_rows = [
        ("Torso (All)", "mouse_torso_cm"),
        ("Torso (Shelter)", "mouse_torso_shelter_cm"),
        ("Heading (All)", "heading_deg"),
    ]
    yc = np.arange(len(cov_rows))
    spec_means, dlc_means = [], []
    for _, met in cov_rows:
        sub = frame_df[frame_df["metric"] == met]
        spec_means.append(float(sub["spec_valid_pct"].mean()))
        dlc_means.append(float(sub["dlc_valid_pct"].mean()))
    ax01.barh(yc - 0.17, spec_means, height=0.32, color="#1B9E77", label="Spec2Track %")
    ax01.barh(yc + 0.17, dlc_means, height=0.32, color="#D95F02", label="Raw DLC (p >= 0.6) %")
    for idx, (sv, dv) in enumerate(zip(spec_means, dlc_means)):
        ax01.text(max(8.0, min(98.0, sv)) - 2.0, idx - 0.17, f"{sv:.1f}%", va="center", ha="right", color="white", fontsize=8, fontweight="bold")
        ax01.text(max(8.0, min(98.0, dv)) - 2.0, idx + 0.17, f"{dv:.1f}%", va="center", ha="right", color="white", fontsize=8, fontweight="bold")
    ax01.set_yticks(yc)
    ax01.set_yticklabels([c[0] for c in cov_rows], fontsize=9)
    ax01.set_xlim(0, 106)
    ax01.set_ylim(-0.95, len(cov_rows) - 0.45)
    n_sess = int(frame_df["video_folder"].nunique())
    ax01.set_xlabel(f"Valid Frame Coverage Across {n_sess} Sessions (%)")
    ax01.set_title("B. Coverage Comparison (Spec2Track vs. Raw DLC)")
    ax01.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)

    # C. Peak Escape Speed concordance ([0, 6] s post-stimulus)
    c_palette = {25: "#66C2A5", 60: "#FC8D62", 98: "#8DA0CB"}
    for c_val in (25, 60, 98):
        sub = ep_df[ep_df["contrast_pct"] == c_val]
        if len(sub):
            ax02.scatter(
                sub["dlc_peak_escape_speed_cm_s"],
                sub["spec_peak_escape_speed_cm_s"],
                c=c_palette.get(c_val, "#333333"),
                s=60, alpha=0.9, label=f"{c_val}% contrast",
            )
    sp_vals = np.r_[ep_df["spec_peak_escape_speed_cm_s"].to_numpy(float), ep_df["dlc_peak_escape_speed_cm_s"].to_numpy(float)]
    hi_sp = max(60.0, float(np.nanmax(sp_vals)) * 1.1) if np.any(np.isfinite(sp_vals)) else 120.0
    ax02.plot([0, hi_sp], [0, hi_sp], "--", color="gray", lw=1)
    ax02.axhline(40.0, color="crimson", ls=":", lw=0.9)
    ax02.axvline(40.0, color="crimson", ls=":", lw=0.9)
    ax02.set_xlabel("Raw DLC Peak Escape Speed (cm/s)")
    ax02.set_ylabel("Spec2Track Peak Escape Speed (cm/s)")
    ax02.set_title("C. Peak Escape Speed Concordance ([0, 6] s)")
    ax02.legend(frameon=False, fontsize=8)

    # D. Reaction Time concordance (first speed > 40 cm/s in [0, 6] s)
    both_rt = ep_df.dropna(subset=["spec_reaction_time_s", "dlc_reaction_time_s"])
    for c_val in (25, 60, 98):
        sub = both_rt[both_rt["contrast_pct"] == c_val]
        if len(sub):
            ax10.scatter(
                sub["dlc_reaction_time_s"],
                sub["spec_reaction_time_s"],
                c=c_palette.get(c_val, "#333333"),
                s=60, alpha=0.9, label=f"{c_val}% (n={len(sub)})",
            )
    if len(both_rt):
        rt_vals = np.r_[both_rt["spec_reaction_time_s"].to_numpy(float), both_rt["dlc_reaction_time_s"].to_numpy(float)]
        hi_rt = max(1.0, float(np.nanmax(rt_vals)) * 1.15)
        ax10.plot([0, hi_rt], [0, hi_rt], "--", color="gray", lw=1)
    ax10.set_xlabel("Raw DLC Reaction Time (s)")
    ax10.set_ylabel("Spec2Track Reaction Time (s)")
    ax10.set_title("D. Reaction Time Concordance (> 40 cm/s)")
    ax10.legend(frameon=False, fontsize=8)

    # E & F. Representative speed traces (-5 to +10 s around stimulus onset)
    for ax, key, title in [
        (ax11, "responder", "E. Example Escape Responder (Speed)"),
        (ax12, "non_responder", "F. Example Low/Non-Responder (Speed)"),
    ]:
        if key in sample_traces:
            tr = sample_traces[key]
            win = (tr["t_rel_stim_s"] >= -5.0) & (tr["t_rel_stim_s"] <= 10.0)
            tw = tr.loc[win]
            ax.plot(tw["t_rel_stim_s"], tw["dlc_speed_cm_s"], lw=1.2, color="#D95F02", alpha=0.85, label="Raw DLC")
            ax.plot(tw["t_rel_stim_s"], tw["spec_speed_cm_s"], lw=1.3, color="#1B9E77", alpha=0.9, label="Spec2Track")
            ax.axvline(0.0, color="black", ls="--", lw=1.0, label="Loom onset")
            ax.axhline(40.0, color="crimson", ls=":", lw=0.9, label="40 cm/s thresh")
            ax.set_xlabel("Time from Looming Onset (s)")
            ax.set_ylabel("Speed (cm/s)")
            ax.set_title(f"{title}\n({tw['video_folder'].iloc[0]})", fontsize=9.5)
            ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    looming_dir = args.looming_dir.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else looming_dir / "benchmark_results").resolve()
    per_vid_dir = out_dir / "per_video"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_vid_dir.mkdir(parents=True, exist_ok=True)

    tl = _load_module("spec2track_looming", SPEC2TRACK_ROOT / "assays/mice/looming/track_looming.py")

    def _folder_sort_key(p: Path) -> Tuple[int, str]:
        m = re.search(r"(\d+)$", p.name)
        return (int(m.group(1)) if m else 999999, p.name)

    folders = sorted([d for d in looming_dir.glob("looming_*") if d.is_dir()], key=_folder_sort_key)
    if not folders:
        print(f"[ERROR] No looming_* folders found in {looming_dir}", file=sys.stderr)
        return 1

    all_frame_metrics: List[Dict[str, Any]] = []
    all_endpoints: List[Dict[str, Any]] = []
    sample_traces: Dict[str, pd.DataFrame] = {}
    vdf_by_folder: Dict[str, pd.DataFrame] = {}

    tier2_pool: List[Dict[str, Any]] = []
    tier3_pool: List[Dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)

    for folder in folders:
        raw_mp4s = sorted(
            p for p in folder.glob("*.mp4")
            if not p.name.startswith("Trim_")
            and not p.name.endswith("_tracked.mp4")
            and not p.name.startswith("._")
        )
        if not raw_mp4s:
            print(f"[SKIP] {folder.name}: no raw video found")
            continue
        if len(raw_mp4s) != 1:
            raise FileNotFoundError(f"Expected 1 raw mp4 in {folder}, got {raw_mp4s}")
        raw_video = raw_mp4s[0]
        stem = raw_video.stem
        contrast_pct, escape_lbl = _parse_session_meta(stem)

        spec_csv = folder / f"{stem}_tracked.csv"
        if not spec_csv.exists():
            raise FileNotFoundError(f"Missing Spec2Track CSV in {folder}: {spec_csv}")

        full_dlc_csvs = sorted(
            p for p in (list(folder.glob(f"{stem}DLC*.csv")) + list(folder.glob(f"{stem}DeepCut*.csv")))
            if not p.name.startswith("._") and not p.name.startswith("Trim_")
        )
        trim_mp4s = sorted(p for p in folder.glob("Trim_*.mp4") if not p.name.startswith("._"))
        trim_dlc_csvs = sorted(
            p for p in (list(folder.glob("Trim_*DLC*.csv")) + list(folder.glob("Trim_*DeepCut*.csv")))
            if not p.name.startswith("._")
        )

        if args.source == "full":
            if len(full_dlc_csvs) != 1:
                raise FileNotFoundError(f"Expected 1 untrimmed DLC CSV matching {stem}DLC*.csv in {folder}, got {full_dlc_csvs}")
            dlc_mode = "full_1to1"
            dlc_csv = full_dlc_csvs[0]
            trim_video: Optional[Path] = None
        elif args.source == "trim":
            if len(trim_mp4s) != 1 or len(trim_dlc_csvs) != 1:
                raise FileNotFoundError(f"Expected 1 Trim_*.mp4 and 1 Trim_*DLC*.csv in {folder}")
            dlc_mode = "trim_time_aligned"
            dlc_csv = trim_dlc_csvs[0]
            trim_video = trim_mp4s[0]
        else:
            if len(full_dlc_csvs) == 1:
                dlc_mode = "full_1to1"
                dlc_csv = full_dlc_csvs[0]
                trim_video = None
            elif len(full_dlc_csvs) > 1:
                raise FileNotFoundError(f"Ambiguous untrimmed DLC CSVs in {folder}: {full_dlc_csvs}")
            elif len(trim_mp4s) == 1 and len(trim_dlc_csvs) == 1:
                dlc_mode = "trim_time_aligned"
                dlc_csv = trim_dlc_csvs[0]
                trim_video = trim_mp4s[0]
            else:
                raise FileNotFoundError(f"No matching untrimmed or Trim DLC CSV found in {folder}")

        # Calibrate using the exact Spec2Track looming 3D pinhole + distortion solver
        bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi = tl.extract_background_and_mirror(raw_video)
        cal = tl.calibrate_arena(bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi)
        px_per_cm = _compute_px_per_cm(tl, cal.params, tl.MOUSE_Z_CM)

        spec_df = pd.read_csv(spec_csv)
        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        n_dlc = len(dlc_frames)

        # Extract DLC pixel keypoints masked by min_likelihood
        def get_px(bp: str) -> Tuple[np.ndarray, np.ndarray]:
            if bp not in parts:
                raise KeyError(f"Expected DLC bodypart '{bp}' not found in {dlc_csv} (found {list(parts.keys())})")
            bdf = parts[bp]
            x = bdf["x"].to_numpy(float)
            y = bdf["y"].to_numpy(float)
            like = bdf["likelihood"].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y) & (like >= args.min_likelihood)
            return np.where(ok, x, np.nan), np.where(ok, y, np.nan)

        nose_px_x, nose_px_y = get_px("bodypart1")
        rear_px_x, rear_px_y = get_px("bodypart2")
        lear_px_x, lear_px_y = get_px("bodypart3")
        tail_px_x, tail_px_y = get_px("bodypart4")
        torso_px_x, torso_px_y = get_px("objectA")

        ear_mid_px_x = 0.5 * (rear_px_x + lear_px_x)
        ear_mid_px_y = 0.5 * (rear_px_y + lear_px_y)

        def unproj_safe(px_x: np.ndarray, px_y: np.ndarray, z_val: float) -> Tuple[np.ndarray, np.ndarray]:
            ox = np.full(len(px_x), np.nan, dtype=float)
            oy = np.full(len(px_x), np.nan, dtype=float)
            v = np.isfinite(px_x) & np.isfinite(px_y)
            if v.any():
                pts = np.column_stack([px_x[v], px_y[v]])
                wxy = tl.unproject_img_to_world(pts, cal.params, z_plane=z_val)
                ox[v] = wxy[:, 0]
                oy[v] = wxy[:, 1]
            return ox, oy

        dlc_torso_x_all, dlc_torso_y_all = unproj_safe(torso_px_x, torso_px_y, tl.MOUSE_Z_CM)
        dlc_head_x_all, dlc_head_y_all = unproj_safe(ear_mid_px_x, ear_mid_px_y, tl.MOUSE_Z_CM)
        dlc_nose_x_all, dlc_nose_y_all = unproj_safe(nose_px_x, nose_px_y, tl.MOUSE_Z_CM)
        dlc_tail_x_all, dlc_tail_y_all = unproj_safe(tail_px_x, tail_px_y, tl.MOUSE_Z_CM)

        # Spec2Track full-video series
        t_sp = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(float)
        frames_sp = pd.to_numeric(spec_df["frame"], errors="coerce").to_numpy(int)
        x_sp = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(float)
        y_sp = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(float)
        hd_sp = pd.to_numeric(spec_df["heading_deg"], errors="coerce").to_numpy(float)
        stim_sp = spec_df["stimulus"].astype(str).to_numpy()
        state_sp = spec_df["tracking_state"].astype(str).to_numpy()

        stim_on_idx = np.where(stim_sp == "ON")[0]
        if len(stim_on_idx) == 0:
            raise RuntimeError(f"No stimulus ON frames detected in {spec_csv}")
        stim_t0_full = float(t_sp[stim_on_idx[0]])

        if dlc_mode == "full_1to1":
            dlc_row_by_frame = {int(f): idx for idx, f in enumerate(dlc_frames)}
            ov_idx = np.array([dlc_row_by_frame.get(int(f), -1) for f in frames_sp], dtype=int)
            if np.any(ov_idx < 0):
                raise RuntimeError(f"Frame index mismatch between {spec_csv.name} and {dlc_csv.name} in {folder.name}")
            n_ov = len(frames_sp)
            fps_eval = float(fps_full)
            t0_align = 0.0
            full_frames = frames_sp
            trim_frames = frames_sp
            t_full = t_sp
            t_rel_stim = t_full - stim_t0_full
            dt_match_ms = np.zeros(n_ov, dtype=float)
            spec_x = x_sp
            spec_y = y_sp
            spec_hd = hd_sp
            spec_x_raw = x_sp
            spec_y_raw = y_sp
            spec_hd_raw = hd_sp
            spec_stim = stim_sp
            spec_state = state_sp
            v_pair = np.isfinite(spec_x) & np.isfinite(spec_y) & np.isfinite(dlc_torso_x_all[ov_idx]) & np.isfinite(dlc_torso_y_all[ov_idx])
            align_r = float(np.nanmean([
                safe_pearson(spec_x[v_pair], dlc_torso_x_all[ov_idx][v_pair]),
                safe_pearson(spec_y[v_pair], dlc_torso_y_all[ov_idx][v_pair]),
            ]))
            trim_stem_lbl = ""
        else:
            assert trim_video is not None
            cap_t = cv2.VideoCapture(str(trim_video))
            fps_trim = float(cap_t.get(cv2.CAP_PROP_FPS)) or 29.97002997
            cap_t.release()
            fps_eval = fps_trim
            t_dl_all = np.asarray(dlc_frames, dtype=float) / fps_trim

            valid_dl_all = np.isfinite(dlc_torso_x_all) & np.isfinite(dlc_torso_y_all)
            t0_align, align_r, _ = align_trim_to_full(
                t_sp, x_sp, y_sp, t_dl_all, dlc_torso_x_all, dlc_torso_y_all, valid_dl_all
            )

            t_full_all = t0_align + t_dl_all
            ov_idx = np.where((t_full_all >= 0.0) & (t_full_all <= float(t_sp[-1])))[0]
            n_ov = len(ov_idx)
            if n_ov < 150:
                raise RuntimeError(f"Too few overlapping frames ({n_ov}) in {folder.name}")

            trim_frames = np.asarray(dlc_frames, dtype=int)[ov_idx]
            t_full = t_full_all[ov_idx]
            t_rel_stim = t_full - stim_t0_full

            full_near_idx = np.array([int(np.argmin(np.abs(t_sp - tf))) for tf in t_full], dtype=int)
            full_frames = frames_sp[full_near_idx]
            dt_match_ms = 1000.0 * (t_sp[full_near_idx] - t_full)

            spec_x = np.interp(t_full, t_sp, x_sp)
            spec_y = np.interp(t_full, t_sp, y_sp)
            spec_hd = _interp_circular_deg(t_full, t_sp, hd_sp)
            spec_stim = stim_sp[full_near_idx]
            spec_state = state_sp[full_near_idx]

            spec_x_raw = x_sp[full_near_idx]
            spec_y_raw = y_sp[full_near_idx]
            spec_hd_raw = hd_sp[full_near_idx]
            trim_stem_lbl = trim_video.stem

        # Overlapping DLC arrays
        dlc_torso_x = dlc_torso_x_all[ov_idx]
        dlc_torso_y = dlc_torso_y_all[ov_idx]
        dlc_head_x = dlc_head_x_all[ov_idx]
        dlc_head_y = dlc_head_y_all[ov_idx]
        dlc_nose_x = dlc_nose_x_all[ov_idx]
        dlc_nose_y = dlc_nose_y_all[ov_idx]
        dlc_tail_x = dlc_tail_x_all[ov_idx]
        dlc_tail_y = dlc_tail_y_all[ov_idx]

        dlc_torso_px_x = torso_px_x[ov_idx]
        dlc_torso_px_y = torso_px_y[ov_idx]
        dlc_head_px_x = ear_mid_px_x[ov_idx]
        dlc_head_px_y = ear_mid_px_y[ov_idx]

        dlc_heading = np.where(
            np.isfinite(dlc_head_x) & np.isfinite(dlc_tail_x),
            wrap_180(np.degrees(np.arctan2(dlc_head_y - dlc_tail_y, dlc_head_x - dlc_tail_x))),
            np.nan,
        )
        dlc_heading_tn = np.where(
            np.isfinite(dlc_nose_x) & np.isfinite(dlc_tail_x),
            wrap_180(np.degrees(np.arctan2(dlc_nose_y - dlc_tail_y, dlc_nose_x - dlc_tail_x))),
            np.nan,
        )

        def proj_safe(wx: np.ndarray, wy: np.ndarray, z_val: float) -> Tuple[np.ndarray, np.ndarray]:
            ox = np.full(len(wx), np.nan, dtype=float)
            oy = np.full(len(wx), np.nan, dtype=float)
            v = np.isfinite(wx) & np.isfinite(wy)
            if v.any():
                pts = np.column_stack([wx[v], wy[v]])
                pxy = tl.project_world_to_img(pts, cal.params, z_plane=z_val)
                ox[v] = pxy[:, 0]
                oy[v] = pxy[:, 1]
            return ox, oy

        spec_torso_px_x, spec_torso_px_y = proj_safe(spec_x_raw, spec_y_raw, tl.MOUSE_Z_CM)
        spec_head_px_x, spec_head_px_y = proj_safe(
            spec_x_raw + 3.5 * np.cos(np.deg2rad(spec_hd_raw)),
            spec_y_raw + 3.5 * np.sin(np.deg2rad(spec_hd_raw)),
            tl.MOUSE_Z_CM,
        )
        spec_tip_px_x, spec_tip_px_y = proj_safe(
            spec_x_raw + 4.5 * np.cos(np.deg2rad(spec_hd_raw)),
            spec_y_raw + 4.5 * np.sin(np.deg2rad(spec_hd_raw)),
            tl.MOUSE_Z_CM,
        )
        dlc_tip_px_x, dlc_tip_px_y = proj_safe(
            dlc_torso_x + 4.5 * np.cos(np.deg2rad(dlc_heading)),
            dlc_torso_y + 4.5 * np.sin(np.deg2rad(dlc_heading)),
            tl.MOUSE_Z_CM,
        )

        # Harmonized kinematics & downstream looming endpoints
        shelter_xy = (float(cal.shelter_x_cm), float(cal.shelter_y_cm))
        spec_ep_df, spec_ep = compute_looming_endpoints(
            spec_x, spec_y, spec_hd, t_rel_stim, shelter_xy, float(cal.shelter_r_cm), fps_eval, args.speed_threshold
        )
        dlc_ep_df, dlc_ep = compute_looming_endpoints(
            dlc_torso_x, dlc_torso_y, dlc_heading, t_rel_stim, shelter_xy, float(cal.shelter_r_cm), fps_eval, args.speed_threshold
        )

        spec_in_sh = spec_ep_df["in_shelter"].to_numpy(bool)
        dlc_in_sh = dlc_ep_df["in_shelter"].to_numpy(bool)
        open_mask = ~spec_in_sh

        # Frame-level metrics (Tier 1A)
        r_torso, e_torso = _pos_metric_row(folder.name, contrast_pct, "mouse_torso_cm", "cm", spec_x, spec_y, dlc_torso_x, dlc_torso_y)
        r_open, _ = _pos_metric_row(folder.name, contrast_pct, "mouse_torso_open_cm", "cm", spec_x, spec_y, dlc_torso_x, dlc_torso_y, subset_mask=open_mask)
        r_sh, _ = _pos_metric_row(folder.name, contrast_pct, "mouse_torso_shelter_cm", "cm", spec_x, spec_y, dlc_torso_x, dlc_torso_y, subset_mask=spec_in_sh)
        r_dsh, e_dsh = _scalar_metric_row(folder.name, contrast_pct, "dist_shelter_cm", "cm", spec_ep_df["dist_shelter_cm"].to_numpy(), dlc_ep_df["dist_shelter_cm"].to_numpy(), circular=False)
        r_spd, e_spd = _scalar_metric_row(folder.name, contrast_pct, "speed_cm_s", "cm/s", spec_ep_df["speed_cm_s"].to_numpy(), dlc_ep_df["speed_cm_s"].to_numpy(), circular=False)
        r_hdg, e_hdg = _scalar_metric_row(folder.name, contrast_pct, "heading_deg", "deg", spec_hd, dlc_heading, circular=True)
        r_hdg_open, _ = _scalar_metric_row(folder.name, contrast_pct, "heading_open_deg", "deg", spec_hd, dlc_heading, circular=True, subset_mask=open_mask)
        all_frame_metrics.extend([r_torso, r_open, r_sh, r_dsh, r_spd, r_hdg, r_hdg_open])

        # Shelter state agreement
        s_zone = np.where(np.isfinite(spec_x), np.where(spec_in_sh, "shelter", "open"), "untracked")
        d_zone = np.where(np.isfinite(dlc_torso_x), np.where(dlc_in_sh, "shelter", "open"), "untracked")
        sh_acc, sh_f1, sh_kappa = _cohen_kappa_and_f1(s_zone, d_zone, ("open", "shelter"))

        ep_row: Dict[str, Any] = {
            "video_folder": folder.name,
            "raw_stem": stem,
            "dlc_mode": dlc_mode,
            "dlc_csv": dlc_csv.name,
            "trim_stem": trim_stem_lbl,
            "contrast_pct": contrast_pct,
            "escape_label": escape_lbl,
            "n_full_frames": int(len(spec_df)),
            "n_dlc_frames": int(n_dlc),
            "n_overlap_frames": int(n_ov),
            "fps_full": round(float(fps_full), 3),
            "fps_eval": round(float(fps_eval), 3),
            "align_t0_s": round(float(t0_align), 4),
            "stim_t0_full_s": round(float(stim_t0_full), 4),
            "stim_in_eval_s": round(float(stim_t0_full - t0_align), 4),
            "align_pearson_r": round(float(align_r), 5),
            "cal_rmse_px": round(float(cal.rmse_px), 3),
            "px_per_cm": round(float(px_per_cm), 3),
            "shelter_accuracy": sh_acc,
            "shelter_macro_f1": sh_f1,
            "shelter_cohen_kappa": sh_kappa,
        }
        for k, v in spec_ep.items():
            ep_row[f"spec_{k}"] = v
        for k, v in dlc_ep.items():
            ep_row[f"dlc_{k}"] = v
        all_endpoints.append(ep_row)

        # Phase labels for per-video & stratified Tier 2 sampling
        phases = np.where(
            t_rel_stim < 0.0,
            "pre_stim",
            np.where(t_rel_stim <= 6.0, "stim_escape", "post_stim"),
        )
        strata = np.where(spec_in_sh, "in_shelter", phases)

        vdf = pd.DataFrame({
            "video_folder": folder.name,
            "contrast_pct": contrast_pct,
            "trim_frame": trim_frames,
            "frame": full_frames,
            "time_s": np.round(t_full, 4),
            "t_rel_stim_s": np.round(t_rel_stim, 4),
            "dt_match_ms": np.round(dt_match_ms, 3),
            "phase": phases,
            "phase_stratum": strata,
            "stimulus": spec_stim,
            "spec_tracking_state": spec_state,
            "spec_in_shelter": spec_in_sh,
            "dlc_in_shelter": dlc_in_sh,
            "px_per_cm": round(float(px_per_cm), 4),
            "spec_x_cm": spec_x,
            "spec_y_cm": spec_y,
            "dlc_x_cm": dlc_torso_x,
            "dlc_y_cm": dlc_torso_y,
            "spec_dist_shelter_cm": spec_ep_df["dist_shelter_cm"],
            "dlc_dist_shelter_cm": dlc_ep_df["dist_shelter_cm"],
            "spec_speed_cm_s": spec_ep_df["speed_cm_s"],
            "dlc_speed_cm_s": dlc_ep_df["speed_cm_s"],
            "spec_heading_deg": spec_hd,
            "dlc_heading_deg": dlc_heading,
            "dlc_heading_tail_nose_deg": dlc_heading_tn,
            "spec_mouse_torso_px_x": spec_torso_px_x,
            "spec_mouse_torso_px_y": spec_torso_px_y,
            "dlc_mouse_torso_px_x": dlc_torso_px_x,
            "dlc_mouse_torso_px_y": dlc_torso_px_y,
            "spec_mouse_head_px_x": spec_head_px_x,
            "spec_mouse_head_px_y": spec_head_px_y,
            "dlc_mouse_head_px_x": dlc_head_px_x,
            "dlc_mouse_head_px_y": dlc_head_px_y,
            "spec_arrow_tip_px_x": spec_tip_px_x,
            "spec_arrow_tip_px_y": spec_tip_px_y,
            "dlc_arrow_tip_px_x": dlc_tip_px_x,
            "dlc_arrow_tip_px_y": dlc_tip_px_y,
            "err_torso_cm": e_torso,
            "err_dist_shelter_cm": e_dsh,
            "err_speed_cm_s": e_spd,
            "err_heading_deg": e_hdg,
        })
        vdf.to_csv(per_vid_dir / f"{folder.name}_tier1_frames.csv", index=False)
        vdf_by_folder[folder.name] = vdf.set_index("frame", drop=False)

        if spec_ep["escaped_40cms"] and "responder" not in sample_traces:
            sample_traces["responder"] = vdf
        elif (not spec_ep["escaped_40cms"]) and "non_responder" not in sample_traces:
            sample_traces["non_responder"] = vdf

        # Tier 2 stratified sampling (preferring frames with |dt_match_ms| <= max_dt_ms)
        if args.tier2_per_video > 0:
            tight = np.abs(dt_match_ms) <= args.max_dt_ms
            picks_t2: List[int] = []
            for st_name in ("stim_escape", "pre_stim", "in_shelter", "post_stim"):
                pool = np.where((strata == st_name) & tight)[0]
                if len(pool) == 0:
                    pool = np.where(strata == st_name)[0]
                if len(pool) > 0:
                    k = min(len(pool), 2)
                    picks_t2.extend(rng.choice(pool, size=k, replace=False).tolist())
            if len(picks_t2) < args.tier2_per_video:
                rem_pool = np.setdiff1d(np.where(tight)[0], np.array(picks_t2, dtype=int))
                if len(rem_pool) == 0:
                    rem_pool = np.setdiff1d(np.arange(n_ov), np.array(picks_t2, dtype=int))
                if len(rem_pool) > 0:
                    need = min(len(rem_pool), args.tier2_per_video - len(picks_t2))
                    picks_t2.extend(rng.choice(rem_pool, size=need, replace=False).tolist())
            picks_t2 = picks_t2[: args.tier2_per_video]
            for ridx in picks_t2:
                rec = vdf.iloc[int(ridx)].to_dict()
                rec["video_path"] = str(raw_video)
                tier2_pool.append(rec)

        # Tier 3 disagreement selection
        if args.tier3_per_video > 0:
            sv_t = np.isfinite(spec_torso_px_x) & np.isfinite(spec_torso_px_y)
            dv_t = np.isfinite(dlc_torso_px_x) & np.isfinite(dlc_torso_px_y)
            sv_h = np.isfinite(spec_tip_px_x)
            dv_h = np.isfinite(dlc_tip_px_x)
            one_sided_torso = sv_t ^ dv_t
            one_sided_hdg = sv_h ^ dv_h

            dis_score = np.zeros(n_ov, dtype=float)
            dis_score += np.where(np.isfinite(e_torso) & (e_torso > args.disagree_cm), e_torso, 0.0)
            dis_score += np.where(open_mask & np.isfinite(e_hdg) & (e_hdg > args.disagree_deg), e_hdg / 25.0, 0.0)
            dis_score += np.where(one_sided_torso, 12.0, 0.0)
            dis_score += np.where(one_sided_hdg & (~one_sided_torso), 4.0, 0.0)

            tight_mask = np.abs(dt_match_ms) <= args.max_dt_ms
            cand = np.where((dis_score > 0) & tight_mask)[0]
            if len(cand) == 0:
                cand = np.where(dis_score > 0)[0]
            if len(cand) == 0:
                fallback = np.nan_to_num(e_torso, nan=0.0) + np.nan_to_num(e_hdg, nan=0.0) / 30.0
                cand = np.argsort(-fallback)
            else:
                cand = cand[np.argsort(-dis_score[cand])]

            chosen_t3: List[int] = []
            for idx in cand:
                fnum = int(full_frames[idx])
                if all(abs(fnum - int(full_frames[c])) >= args.min_gap_frames for c in chosen_t3):
                    chosen_t3.append(int(idx))
                    if len(chosen_t3) >= args.tier3_per_video:
                        break
            for ridx in chosen_t3:
                rec = vdf.iloc[int(ridx)].to_dict()
                rec["video_path"] = str(raw_video)
                rec["disagree_score"] = round(float(dis_score[ridx]), 3)
                if one_sided_torso[ridx]:
                    dtype = "one_sided_torso_dropout"
                elif one_sided_hdg[ridx]:
                    dtype = "one_sided_heading_dropout"
                elif np.isfinite(e_torso[ridx]) and e_torso[ridx] > args.disagree_cm:
                    dtype = "torso_magnitude"
                else:
                    dtype = "heading_magnitude"
                rec["disagreement_type"] = dtype
                tier3_pool.append(rec)

        print(
            f"[{folder.name:10s}] {dlc_mode:17s} ov={n_ov:4d}/{n_dlc:4d} t0={t0_align:+7.3f}s r={align_r:.4f} | "
            f"cal={cal.rmse_px:.2f}px | torso_med={r_torso['median_abs_err']:.2f}cm "
            f"(open={r_open['median_abs_err']:.2f}, sh={r_sh['median_abs_err']:.2f}) | "
            f"hdg_med={r_hdg['median_abs_err']:.1f}deg | "
            f"cov(Spec={r_torso['spec_valid_pct']:.0f}% vs DLC={r_torso['dlc_valid_pct']:.0f}%)"
        )

    if not all_frame_metrics:
        print("[ERROR] No looming sessions were processed.", file=sys.stderr)
        return 1

    # Remove stale per-video CSVs from previous folder numbering (e.g. obsolete looming_10)
    processed_folders = set(vdf_by_folder.keys())
    for old_pv in per_vid_dir.glob("*_tier1_frames.csv"):
        fname_folder = old_pv.name[: -len("_tier1_frames.csv")]
        if fname_folder not in processed_folders:
            old_pv.unlink()
            print(f"[CLEAN] Removed stale per-video CSV: {old_pv.name}")

    # Ensure both example trace slots are filled if all sessions escaped or none escaped
    if "responder" not in sample_traces and len(folders) > 0:
        first_csv = sorted(per_vid_dir.glob("*_tier1_frames.csv"))[0]
        sample_traces["responder"] = pd.read_csv(first_csv)
    if "non_responder" not in sample_traces:
        all_pvs = sorted(per_vid_dir.glob("*_tier1_frames.csv"))
        if len(all_pvs) > 1:
            sample_traces["non_responder"] = pd.read_csv(all_pvs[-1])

    # Save Tier 1 tables & pooled summary
    frame_df = pd.DataFrame(all_frame_metrics)
    ep_df = pd.DataFrame(all_endpoints)
    frame_df.to_csv(out_dir / "tier1_looming_frame_metrics.csv", index=False)
    ep_df.to_csv(out_dir / "tier1_looming_downstream_endpoints.csv", index=False)

    pooled: Dict[str, Any] = {
        "n_sessions": int(len(ep_df)),
        "dlc_modes": {str(k): int(v) for k, v in ep_df["dlc_mode"].value_counts().items()},
        "min_likelihood": float(args.min_likelihood),
        "speed_threshold_cm_s": float(args.speed_threshold),
        "groups": {},
    }
    group_defs: List[Tuple[str, pd.DataFrame]] = [("all", frame_df)]
    for c_val in sorted(frame_df["contrast_pct"].dropna().unique()):
        group_defs.append((f"contrast_{int(c_val)}", frame_df[frame_df["contrast_pct"] == c_val]))

    for grp_name, sub in group_defs:
        grp_metrics: Dict[str, Any] = {}
        for met in sub["metric"].unique():
            ms = sub[sub["metric"] == met]
            med_ser = ms["median_abs_err"].dropna()
            r_ser = ms["pearson_r"].dropna()
            grp_metrics[met] = {
                "unit": str(ms["unit"].iloc[0]),
                "n_videos_valid": int(len(med_ser)),
                "median_of_video_medians": round(float(med_ser.median()), 4) if len(med_ser) else float("nan"),
                "iqr_of_video_medians": (
                    [round(float(med_ser.quantile(0.25)), 4), round(float(med_ser.quantile(0.75)), 4)]
                    if len(med_ser) else [float("nan"), float("nan")]
                ),
                "median_pearson_r": round(float(r_ser.median()), 4) if len(r_ser) else float("nan"),
                "mean_spec_valid_pct": round(float(ms["spec_valid_pct"].mean()), 2),
                "mean_dlc_valid_pct": round(float(ms["dlc_valid_pct"].mean()), 2),
            }
        pooled["groups"][grp_name] = grp_metrics

    # Downstream endpoint concordance across sessions
    for col_base in ("peak_escape_speed_cm_s", "reaction_time_s", "mean_dist_shelter_cm"):
        s_arr = pd.to_numeric(ep_df[f"spec_{col_base}"], errors="coerce").to_numpy(float)
        d_arr = pd.to_numeric(ep_df[f"dlc_{col_base}"], errors="coerce").to_numpy(float)
        m = np.isfinite(s_arr) & np.isfinite(d_arr)
        pooled[f"endpoint_{col_base}"] = {
            "n_paired": int(m.sum()),
            "pearson_r": round(safe_pearson(s_arr, d_arr), 4) if int(m.sum()) >= 3 else float("nan"),
            "median_abs_diff": round(float(np.median(np.abs(s_arr[m] - d_arr[m]))), 4) if int(m.sum()) >= 1 else float("nan"),
        }

    (out_dir / "tier1_looming_summary.json").write_text(json.dumps(pooled, indent=2) + "\n", encoding="utf-8")
    make_overview_plot(frame_df, ep_df, sample_traces, out_dir / "tier1_looming_overview.png")

    # Export Tier 2 blinded frames (preserving any existing rater annotations unless forced)
    if args.tier2_per_video > 0 and tier2_pool:
        t2_dir = out_dir / "tier2_blinded"
        t2_img_dir = t2_dir / "tier2_human_frames"
        t2_key_path = t2_dir / "tier2_key_DO_NOT_OPEN.csv"
        existing_t2_raters = sorted(p for p in t2_dir.glob("tier2_human_*.csv") if not p.name.startswith("._")) if t2_dir.exists() else []

        if existing_t2_raters and not args.force_overwrite_tier2:
            if not t2_key_path.exists():
                raise FileNotFoundError(f"Found {existing_t2_raters} but missing {t2_key_path}")
            backup_path = t2_dir / "tier2_key_DO_NOT_OPEN.pre_refresh_backup.csv"
            if not backup_path.exists():
                shutil.copy2(t2_key_path, backup_path)

            old_key = pd.read_csv(t2_key_path)
            remapped_count = 0
            refreshed_rows: List[Dict[str, Any]] = []
            for _, row in old_key.iterrows():
                fnum = int(row["frame"])
                orig_folder = str(row["video_folder"])
                old_sx = float(row["spec_mouse_torso_px_x"])
                old_sy = float(row["spec_mouse_torso_px_y"])

                matched_folder: Optional[str] = None
                matched_row: Optional[pd.Series] = None

                # Prefer same folder name first, checking Spec2Track pixel match < 2.0 px
                if orig_folder in vdf_by_folder and fnum in vdf_by_folder[orig_folder].index:
                    cand = vdf_by_folder[orig_folder].loc[fnum]
                    delta = math.hypot(old_sx - float(cand["spec_mouse_torso_px_x"]), old_sy - float(cand["spec_mouse_torso_px_y"]))
                    if delta < 2.0:
                        matched_folder = orig_folder
                        matched_row = cand

                if matched_row is None:
                    matches: List[Tuple[str, pd.Series, float]] = []
                    for fname, vdf_idx in vdf_by_folder.items():
                        if fnum in vdf_idx.index:
                            cand = vdf_idx.loc[fnum]
                            delta = math.hypot(old_sx - float(cand["spec_mouse_torso_px_x"]), old_sy - float(cand["spec_mouse_torso_px_y"]))
                            if delta < 2.0:
                                matches.append((fname, cand, delta))
                    if len(matches) != 1:
                        raise RuntimeError(
                            f"Could not uniquely match Tier 2 {row['item_id']} ({orig_folder} frame={fnum}): "
                            f"found {len(matches)} matches with <2.0px delta"
                        )
                    matched_folder, matched_row, _ = matches[0]
                    if matched_folder != orig_folder:
                        remapped_count += 1

                rec_out = row.to_dict()
                rec_out.update({
                    "video_folder": matched_folder,
                    "trim_frame": int(matched_row["trim_frame"]),
                    "time_s": round(float(matched_row["time_s"]), 4),
                    "t_rel_stim_s": round(float(matched_row["t_rel_stim_s"]), 4),
                    "dt_match_ms": round(float(matched_row["dt_match_ms"]), 3),
                    "px_per_cm": round(float(matched_row["px_per_cm"]), 4),
                    "spec_mouse_torso_px_x": float(matched_row["spec_mouse_torso_px_x"]),
                    "spec_mouse_torso_px_y": float(matched_row["spec_mouse_torso_px_y"]),
                    "dlc_mouse_torso_px_x": float(matched_row["dlc_mouse_torso_px_x"]),
                    "dlc_mouse_torso_px_y": float(matched_row["dlc_mouse_torso_px_y"]),
                    "spec_mouse_head_px_x": float(matched_row["spec_mouse_head_px_x"]),
                    "spec_mouse_head_px_y": float(matched_row["spec_mouse_head_px_y"]),
                    "dlc_mouse_head_px_x": float(matched_row["dlc_mouse_head_px_x"]),
                    "dlc_mouse_head_px_y": float(matched_row["dlc_mouse_head_px_y"]),
                    "spec_heading_deg": float(matched_row["spec_heading_deg"]),
                    "dlc_heading_deg": float(matched_row["dlc_heading_deg"]),
                })
                refreshed_rows.append(rec_out)

            pd.DataFrame(refreshed_rows).to_csv(t2_key_path, index=False)
            print(
                f"[Tier 2 PRESERVED] Found existing human annotations ({[p.name for p in existing_t2_raters]}); "
                f"refreshed {len(refreshed_rows)} rows in {t2_key_path.name} ({remapped_count} remapped across renumbered folders)"
            )
        else:
            t2_img_dir.mkdir(parents=True, exist_ok=True)
            for old_png in t2_img_dir.glob("*.png"):
                old_png.unlink()
            order_t2 = rng.permutation(len(tier2_pool))
            m2_rows, k2_rows = [], []

            caps: Dict[str, cv2.VideoCapture] = {}
            try:
                for i, pidx in enumerate(order_t2, start=1):
                    rec = tier2_pool[int(pidx)]
                    vp = str(rec["video_path"])
                    if vp not in caps:
                        caps[vp] = cv2.VideoCapture(vp)
                    cap = caps[vp]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame"]))
                    ok, img = cap.read()
                    if not ok or img is None:
                        continue
                    item_id = f"item_{i:04d}"
                    rel_img = f"tier2_human_frames/{item_id}.png"
                    cv2.imwrite(str(t2_dir / rel_img), img)
                    m2_rows.append({"item_id": item_id, "image_file": rel_img})
                    k2_rows.append({
                        "item_id": item_id,
                        "video_folder": rec["video_folder"],
                        "contrast_pct": rec["contrast_pct"],
                        "frame": int(rec["frame"]),
                        "trim_frame": int(rec["trim_frame"]),
                        "time_s": round(float(rec["time_s"]), 4),
                        "t_rel_stim_s": round(float(rec["t_rel_stim_s"]), 4),
                        "dt_match_ms": round(float(rec["dt_match_ms"]), 3),
                        "phase_stratum": rec["phase_stratum"],
                        "px_per_cm": round(float(rec["px_per_cm"]), 4),
                        "spec_mouse_torso_px_x": rec["spec_mouse_torso_px_x"],
                        "spec_mouse_torso_px_y": rec["spec_mouse_torso_px_y"],
                        "dlc_mouse_torso_px_x": rec["dlc_mouse_torso_px_x"],
                        "dlc_mouse_torso_px_y": rec["dlc_mouse_torso_px_y"],
                        "spec_mouse_head_px_x": rec["spec_mouse_head_px_x"],
                        "spec_mouse_head_px_y": rec["spec_mouse_head_px_y"],
                        "dlc_mouse_head_px_x": rec["dlc_mouse_head_px_x"],
                        "dlc_mouse_head_px_y": rec["dlc_mouse_head_px_y"],
                        "spec_heading_deg": rec["spec_heading_deg"],
                        "dlc_heading_deg": rec["dlc_heading_deg"],
                        "image_file": rel_img,
                    })
            finally:
                for cap in caps.values():
                    cap.release()

            pd.DataFrame(m2_rows).to_csv(t2_dir / "tier2_blinded_manifest.csv", index=False)
            pd.DataFrame(k2_rows).to_csv(t2_key_path, index=False)
            print(f"Exported {len(m2_rows)} Tier 2 blinded human frames to {t2_dir}")

    # Export Tier 3 blinded A/B pairs (preserving any existing rater scores unless forced)
    if args.tier3_per_video > 0 and tier3_pool:
        t3_dir = out_dir / "tier3_blinded"
        t3_img_dir = t3_dir / "tier3_ab_pairs"
        existing_t3_raters = sorted(p for p in t3_dir.glob("tier3_scores_*.csv") if not p.name.startswith("._")) if t3_dir.exists() else []

        if existing_t3_raters and not args.force_overwrite_tier3:
            print(f"[Tier 3 PRESERVED] Found existing scores ({[p.name for p in existing_t3_raters]}); pass --force-overwrite-tier3 to regenerate.")
        else:
            t3_img_dir.mkdir(parents=True, exist_ok=True)
            for old_png in t3_img_dir.glob("*.png"):
                old_png.unlink()
            order_t3 = rng.permutation(len(tier3_pool))
            m3_rows, k3_rows = [], []

            caps = {}
            try:
                for i, pidx in enumerate(order_t3, start=1):
                    rec = tier3_pool[int(pidx)]
                    vp = str(rec["video_path"])
                    if vp not in caps:
                        caps[vp] = cv2.VideoCapture(vp)
                    cap = caps[vp]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame"]))
                    ok, img = cap.read()
                    if not ok or img is None:
                        continue

                    if int(rng.integers(0, 2)) == 0:
                        a_src, b_src = "spec2track", "dlc_or_sleap"
                    else:
                        a_src, b_src = "dlc_or_sleap", "spec2track"

                    def args_for(src: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
                        pfx = "spec" if src == "spec2track" else "dlc"
                        return (
                            (float(rec[f"{pfx}_mouse_torso_px_x"]), float(rec[f"{pfx}_mouse_torso_px_y"])),
                            (float(rec[f"{pfx}_arrow_tip_px_x"]), float(rec[f"{pfx}_arrow_tip_px_y"])),
                        )

                    pan_a = _draw_looming_overlay(img, *args_for(a_src), "Method A")
                    pan_b = _draw_looming_overlay(img, *args_for(b_src), "Method B")
                    sep = np.full((img.shape[0], 6, 3), 230, dtype=np.uint8)
                    combo = np.hstack([pan_a, sep, pan_b])
                    if combo.shape[1] > 1920:
                        sc = 1920.0 / combo.shape[1]
                        combo = cv2.resize(combo, (1920, int(round(combo.shape[0] * sc))), interpolation=cv2.INTER_AREA)

                    pair_id = f"pair_{i:04d}"
                    rel_img = f"tier3_ab_pairs/{pair_id}.png"
                    cv2.imwrite(str(t3_dir / rel_img), combo)
                    m3_rows.append({"pair_id": pair_id, "image_file": rel_img})
                    k3_rows.append({
                        "pair_id": pair_id,
                        "video_folder": rec["video_folder"],
                        "contrast_pct": rec["contrast_pct"],
                        "frame": int(rec["frame"]),
                        "trim_frame": int(rec["trim_frame"]),
                        "time_s": round(float(rec["time_s"]), 4),
                        "t_rel_stim_s": round(float(rec["t_rel_stim_s"]), 4),
                        "dt_match_ms": round(float(rec["dt_match_ms"]), 3),
                        "disagreement_score": rec["disagree_score"],
                        "disagreement_type": rec["disagreement_type"],
                        "A_is": a_src,
                        "B_is": b_src,
                    })
            finally:
                for cap in caps.values():
                    cap.release()

            pd.DataFrame(m3_rows).to_csv(t3_dir / "tier3_blinded_manifest.csv", index=False)
            pd.DataFrame(k3_rows).to_csv(t3_dir / "tier3_key_DO_NOT_OPEN.csv", index=False)
            print(f"Exported {len(m3_rows)} Tier 3 blinded A/B pairs to {t3_dir}")

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Spec2Track Three-Tier Looming Benchmark (Untrimmed Full & Trim DLC)"
    )
    ap.add_argument("--looming-dir", type=Path, default=Path("looming"), help="Workspace looming directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <looming_dir>/benchmark_results)")
    ap.add_argument("--source", choices=("auto", "full", "trim"), default="auto", help="DLC source selection: untrimmed full (auto/full) or Trim fallback (trim)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Minimum DLC likelihood cutoff (default: 0.6)")
    ap.add_argument("--speed-threshold", type=float, default=40.0, help="Escape reaction-time speed threshold in cm/s (default: 40.0)")
    ap.add_argument("--tier2-per-video", type=int, default=8, help="Stratified Tier 2 human frames per video (default: 8 -> 72 total)")
    ap.add_argument("--tier3-per-video", type=int, default=5, help="Blinded Tier 3 A/B disagreement pairs per video (default: 5 -> 45 total)")
    ap.add_argument("--min-gap-frames", type=int, default=5, help="Minimum frame separation within a video for Tier 3 pairs")
    ap.add_argument("--disagree-cm", type=float, default=2.5, help="Torso discrepancy (cm) flagging Tier 3 disagreement (default: 2.5)")
    ap.add_argument("--disagree-deg", type=float, default=45.0, help="Open-arena heading discrepancy (deg) flagging Tier 3 disagreement (default: 45.0)")
    ap.add_argument("--max-dt-ms", type=float, default=10.0, help="Preferred max frame-time mismatch (ms) for Tier 2/3 visual frames (default: 10.0)")
    ap.add_argument("--force-overwrite-tier2", action="store_true", help="Overwrite existing Tier 2 frames/key even if tier2_human_*.csv exists")
    ap.add_argument("--force-overwrite-tier3", action="store_true", help="Overwrite existing Tier 3 pairs/key even if tier3_scores_*.csv exists")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for stratified sampling & blinding")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
