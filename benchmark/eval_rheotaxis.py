#!/usr/bin/env python3
"""
Spec2Track Benchmark — Multi-Session Larval Zebrafish Rheotaxis Suite (Tier 1 + Optional Tier 2/3)
===================================================================================================

Evaluates frozen Spec2Track ``*_tracked.csv`` outputs across ``zfish_rheotaxis_1..7``
against raw uncorrected DeepLabCut outputs (``DLC_resnet50_500fps_free-swimmingJun26shuffle1_200000``)
without treating DLC as ground truth.

Key harmonizations built into the evaluation:
1. Discovers ``zfish_rheotaxis_<N>`` folders sorted numerically, matching raw ``.avi``,
   Spec2Track ``*_tracked.csv``, and raw ``*DLC*.csv`` files (verifying exact 1:1 frame count).
   Tags ``split`` (``dev`` for ``1..3``; ``held_out`` for ``4..7``) and condition
   (``HaloBlank`` vs. ``HaloDART``).
2. Calibrates each chamber's inner acrylic walls ``[chamber_x_left, chamber_x_right]``
   and woven mesh boundaries automatically via ``track_zfish_rheotaxis.calibrate_chamber_and_backgrounds``.
3. Harmonizes coordinates to metric world space (``0.0313253 mm/px``, ``+X`` right, ``+Y`` up):
   - Spec2Track ``head`` (inter-ocular midpoint) <-> DLC ``eye_mid = 0.5 * (lefteye + righteye)``
     (note: DLC's ``head`` keypoint sits on the anterior snout tip ~8-10 px ahead of ``eye_mid``).
   - Spec2Track ``left_eye`` / ``right_eye`` <-> DLC ``lefteye`` / ``righteye``.
   - Spec2Track ``heading_deg`` <-> DLC ``eye_perp`` (orthogonal to ``righteye -> lefteye``,
     primary) and ``body -> eye_mid`` (secondary sensitivity check).
   - Tail midline: definition-invariant perpendicular distance from valid DLC tail points
     to Spec2Track's ``[head, tail_0..tail_8]`` polyline (avoiding longitudinal origin offset
     between ``tail_0`` and DLC ``tailstart``), plus harmonized cumulative tail tip angle
     ``tail_tip_angle_deg`` and curvature computed identically on DLC's 9-point tail chain.
4. Reports Tier 1A frame-level concordance (overall, static ``OFF``, flow ``ON``, and
   ``10.0-11.5 s`` meniscus onset), Tier 1B harmonized downstream rheotaxis endpoints, and
   a physical & contextual plausibility audit + DLC likelihood threshold Pareto sweep
   (``L in {0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95}``).
5. Optionally exports stratified blinded Tier 2 cropped larva frames and Tier 3 blinded
   ``Method A`` vs. ``Method B`` side-by-side panels when ``--tier2-per-video`` /
   ``--tier3-per-video`` > 0.

Usage:
    python Spec2Track/benchmark/eval_rheotaxis.py --rheotaxis-dir zfish_rheotaxis
    python Spec2Track/benchmark/eval_rheotaxis.py --rheotaxis-dir zfish_rheotaxis --tier2-per-video 10 --tier3-per-video 8
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter

BENCH_DIR = Path(__file__).resolve().parent
SPEC_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_vs_dlc import load_pose_csv, safe_pearson  # noqa: E402


MM_PER_PX = 0.0313253
FLOW_ONSET_S = 10.0
MENISCUS_END_S = 11.5
DEV_FOLDERS = {"zfish_rheotaxis_1", "zfish_rheotaxis_2", "zfish_rheotaxis_3"}
DLC_TAIL_BPS = [
    "tailstart",
    "tailstart-mid1",
    "tailstart-mid2",
    "tailstart-mid3",
    "tailmid",
    "tailmid-end1",
    "tailmid-end2",
    "tailmid-end3",
    "tailend",
]
SWEEP_THRESHOLDS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95)


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------

def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _wrap180(deg: np.ndarray | float) -> np.ndarray | float:
    return ((deg + 180.0) % 360.0) - 180.0


def _wrap_pi(rad: np.ndarray | float) -> np.ndarray | float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return float("nan")
    aa = a[mask]
    bb = b[mask]
    if float(np.std(aa)) < 1e-12 or float(np.std(bb)) < 1e-12:
        return float("nan")
    r, _ = stats.spearmanr(aa, bb)
    return float(r)


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


def _discover_sessions(rheo_dir: Path) -> List[Path]:
    sessions = [
        p for p in rheo_dir.iterdir()
        if p.is_dir() and re.match(r"^zfish_rheotaxis_\d+$", p.name)
    ]
    return sorted(sessions, key=_folder_sort_key)


def _parse_session_meta(folder_name: str, stem: str) -> Dict[str, str]:
    split = "dev" if folder_name in DEV_FOLDERS else "held_out"
    cond = "HaloDART" if "halodart" in stem.lower() else ("HaloBlank" if "haloblank" in stem.lower() else "unknown")
    m_fish = re.search(r"_(f\d+_\d+)$", stem)
    fish_id = m_fish.group(1) if m_fish else stem
    return {"split": split, "condition": cond, "fish_id": fish_id}


def _load_tracker_module() -> Any:
    script = SPEC_ROOT / "assays" / "zebrafish" / "zfish_rheotaxis" / "track_zfish_rheotaxis.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing frozen tracker script at {script}")
    spec = importlib.util.spec_from_file_location("spec2track_zfish_rheotaxis", str(script))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["spec2track_zfish_rheotaxis"] = mod
    spec.loader.exec_module(mod)
    return mod


def _contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.where(edges == 1)[0].tolist(), np.where(edges == -1)[0].tolist()))


def _err_summary(vals: np.ndarray) -> Dict[str, Any]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return {"n": 0, "median": None, "mae": None, "rmse": None, "p25": None, "p75": None, "p95": None}
    return {
        "n": int(len(v)),
        "median": round(float(np.median(v)), 4),
        "mae": round(float(np.mean(v)), 4),
        "rmse": round(float(np.sqrt(np.mean(v * v))), 4),
        "p25": round(float(np.percentile(v, 25)), 4),
        "p75": round(float(np.percentile(v, 75)), 4),
        "p95": round(float(np.percentile(v, 95)), 4),
    }


def _px_to_world_mm(x_px: np.ndarray, y_px: np.ndarray, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
    return x_px * MM_PER_PX, (float(img_h - 1) - y_px) * MM_PER_PX


def _world_mm_to_px(x_mm: np.ndarray, y_mm: np.ndarray, img_h: int) -> Tuple[np.ndarray, np.ndarray]:
    return x_mm / MM_PER_PX, float(img_h - 1) - (y_mm / MM_PER_PX)


# ---------------------------------------------------------------------------
# Vectorized Geometry & DLC Reconstruction
# ---------------------------------------------------------------------------

def _dlc_bp_arrays(
    parts: Dict[str, pd.DataFrame],
    bp: str,
    n_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bp not in parts:
        raise KeyError(f"Expected DLC bodypart '{bp}' not found in {list(parts.keys())}")
    sub = parts[bp]
    x = pd.to_numeric(sub["x"], errors="coerce").to_numpy(dtype=np.float64)[:n_frames]
    y = pd.to_numeric(sub["y"], errors="coerce").to_numpy(dtype=np.float64)[:n_frames]
    lk = pd.to_numeric(sub["likelihood"], errors="coerce").to_numpy(dtype=np.float64)[:n_frames]
    return x, y, lk


def _vectorized_polyline_point_dist(
    pts_q: np.ndarray,
    poly: np.ndarray,
) -> np.ndarray:
    """Compute min Euclidean distance from each query point (N, K, 2) to polyline (N, M, 2).

    Returns shape (N, K) distances in same coordinate units as inputs.
    """
    A = poly[:, :-1, :]  # (N, M-1, 2)
    B = poly[:, 1:, :]
    AB = B - A           # (N, M-1, 2)
    AB2 = np.sum(AB * AB, axis=2) + 1e-12  # (N, M-1)
    AP = pts_q[:, :, None, :] - A[:, None, :, :]  # (N, K, M-1, 2)
    t = np.sum(AP * AB[:, None, :, :], axis=3) / AB2[:, None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = A[:, None, :, :] + t[:, :, :, None] * AB[:, None, :, :]
    diff = pts_q[:, :, None, :] - proj
    d2 = np.sum(diff * diff, axis=3)  # (N, K, M-1)
    return np.sqrt(np.min(d2, axis=2))


def _compute_tail_chain_kinematics(
    chain_wx: np.ndarray,
    chain_wy: np.ndarray,
    heading_world_deg: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the exact Spec2Track cumulative segment-angle formula to an M-point tail chain.

    Matches track_zfish_rheotaxis.py lines 2204-2226 so tail_tip_angle_deg and
    curvatures are strictly method-harmonized.
    """
    n, m_pts = chain_wx.shape
    tail_len = np.full(n, np.nan, dtype=np.float64)
    tip_ang = np.full(n, np.nan, dtype=np.float64)
    mean_curv = np.full(n, np.nan, dtype=np.float64)
    max_curv = np.full(n, np.nan, dtype=np.float64)

    body_back_rad = np.radians(_wrap180(np.nan_to_num(heading_world_deg, nan=0.0) + 180.0))
    dx_s = np.diff(chain_wx, axis=1)  # (N, M-1)
    dy_s = np.diff(chain_wy, axis=1)
    seg_l = np.hypot(dx_s, dy_s)
    tot_l = np.sum(seg_l, axis=1)

    ok = valid_mask & np.isfinite(heading_world_deg) & np.all(np.isfinite(chain_wx), axis=1) & np.all(np.isfinite(chain_wy), axis=1) & (tot_l >= 0.3)
    tail_len[ok] = tot_l[ok]

    seg_ang = np.arctan2(dy_s[ok], dx_s[ok])  # (K, M-1)
    a0 = _wrap_pi(seg_ang[:, 0] - body_back_rad[ok])
    d_angs = _wrap_pi(np.diff(seg_ang, axis=1))  # (K, M-2)
    unwrapped_last = a0 + np.sum(d_angs, axis=1)
    tip_ang[ok] = np.degrees(unwrapped_last)

    mean_ds = tot_l[ok] / float(m_pts - 1)
    ds_ok = mean_ds > 1e-4
    curvs = d_angs / mean_ds[:, None]
    mc = np.where(ds_ok, np.mean(curvs, axis=1), np.nan)
    xc = np.where(ds_ok, np.max(np.abs(curvs), axis=1), np.nan)
    mean_curv[ok] = mc
    max_curv[ok] = xc
    return tail_len, tip_ang, mean_curv, max_curv


def _reconstruct_dlc_session(
    parts: Dict[str, pd.DataFrame],
    n_frames: int,
    img_h: int,
    min_likelihood: float,
) -> Dict[str, Any]:
    """Extract raw & thresholded DLC coordinates, headings, and tail kinematics."""
    x_le, y_le, lk_le = _dlc_bp_arrays(parts, "lefteye", n_frames)
    x_re, y_re, lk_re = _dlc_bp_arrays(parts, "righteye", n_frames)
    x_sn, y_sn, lk_sn = _dlc_bp_arrays(parts, "head", n_frames)
    x_bd, y_bd, lk_bd = _dlc_bp_arrays(parts, "body", n_frames)

    tail_px_list = []
    tail_lk_list = []
    for bp in DLC_TAIL_BPS:
        tx, ty, tlk = _dlc_bp_arrays(parts, bp, n_frames)
        tail_px_list.append(np.column_stack([tx, ty]))
        tail_lk_list.append(tlk)
    tail_px = np.stack(tail_px_list, axis=1)     # (N, 9, 2)
    tail_lk = np.column_stack(tail_lk_list)      # (N, 9)

    eyes_valid = (
        np.isfinite(x_le) & np.isfinite(y_le) & np.isfinite(x_re) & np.isfinite(y_re)
        & (lk_le >= min_likelihood) & (lk_re >= min_likelihood)
    )
    body_valid = np.isfinite(x_bd) & np.isfinite(y_bd) & (lk_bd >= min_likelihood)
    snout_valid = np.isfinite(x_sn) & np.isfinite(y_sn) & (lk_sn >= min_likelihood)

    x_em_px = 0.5 * (x_le + x_re)
    y_em_px = 0.5 * (y_le + y_re)

    # Convert to metric world coordinates (+X right, +Y up)
    x_le_mm, y_le_mm = _px_to_world_mm(x_le, y_le, img_h)
    x_re_mm, y_re_mm = _px_to_world_mm(x_re, y_re, img_h)
    x_em_mm, y_em_mm = _px_to_world_mm(x_em_px, y_em_px, img_h)
    x_bd_mm, y_bd_mm = _px_to_world_mm(x_bd, y_bd, img_h)
    tail_wx, tail_wy = _px_to_world_mm(tail_px[:, :, 0], tail_px[:, :, 1], img_h)

    ied_mm = np.hypot(x_le_mm - x_re_mm, y_le_mm - y_re_mm)

    # Primary DLC heading: perpendicular to (righteye -> lefteye) in dorsal view
    dx_e = x_le_mm - x_re_mm
    dy_e = y_le_mm - y_re_mm
    hdg_eye_perp = np.where(
        eyes_valid & (np.hypot(dx_e, dy_e) > 1e-4),
        _wrap180(np.degrees(np.arctan2(-dx_e, dy_e))),
        np.nan,
    )
    rel_eye_perp = np.where(np.isfinite(hdg_eye_perp), _wrap180(hdg_eye_perp - 90.0), np.nan)

    # Secondary DLC heading: body -> eye_mid
    v_be = eyes_valid & body_valid & (np.hypot(x_em_mm - x_bd_mm, y_em_mm - y_bd_mm) > 1e-4)
    hdg_body_em = np.where(
        v_be,
        _wrap180(np.degrees(np.arctan2(y_em_mm - y_bd_mm, x_em_mm - x_bd_mm))),
        np.nan,
    )
    rel_body_em = np.where(np.isfinite(hdg_body_em), _wrap180(hdg_body_em - 90.0), np.nan)

    # Tail validity and harmonized kinematics
    tail_pt_valid = np.isfinite(tail_px[:, :, 0]) & np.isfinite(tail_px[:, :, 1]) & (tail_lk >= min_likelihood)
    full_tail_valid = eyes_valid & np.all(tail_pt_valid, axis=1)
    tail_len_mm, tail_tip_ang_deg, tail_mean_curv, tail_max_curv = _compute_tail_chain_kinematics(
        tail_wx, tail_wy, hdg_eye_perp, full_tail_valid
    )

    return {
        "x_le_px": x_le, "y_le_px": y_le, "lk_le": lk_le,
        "x_re_px": x_re, "y_re_px": y_re, "lk_re": lk_re,
        "x_em_px": x_em_px, "y_em_px": y_em_px,
        "x_bd_px": x_bd, "y_bd_px": y_bd, "lk_bd": lk_bd,
        "x_sn_px": x_sn, "y_sn_px": y_sn, "lk_sn": lk_sn,
        "x_le_mm": x_le_mm, "y_le_mm": y_le_mm,
        "x_re_mm": x_re_mm, "y_re_mm": y_re_mm,
        "x_em_mm": x_em_mm, "y_em_mm": y_em_mm,
        "x_bd_mm": x_bd_mm, "y_bd_mm": y_bd_mm,
        "ied_mm": ied_mm,
        "eyes_valid": eyes_valid,
        "body_valid": body_valid,
        "snout_valid": snout_valid,
        "hdg_eye_perp": hdg_eye_perp,
        "rel_eye_perp": rel_eye_perp,
        "hdg_body_em": hdg_body_em,
        "rel_body_em": rel_body_em,
        "tail_px": tail_px,
        "tail_wx": tail_wx,
        "tail_wy": tail_wy,
        "tail_lk": tail_lk,
        "tail_pt_valid": tail_pt_valid,
        "full_tail_valid": full_tail_valid,
        "tail_len_mm": tail_len_mm,
        "tail_tip_ang_deg": tail_tip_ang_deg,
        "tail_mean_curv": tail_mean_curv,
        "tail_max_curv": tail_max_curv,
    }


# ---------------------------------------------------------------------------
# Harmonized Downstream Behavioral Endpoints (Tier 1B)
# ---------------------------------------------------------------------------

def _harmonized_kinematic_speed_and_bouts(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    valid: np.ndarray,
    fps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smoothed 500 Hz head speed (mm/s) and swim bout boolean mask identically.

    - Bridges isolated 1-frame dropouts inside contiguous segments before smoothing.
    - Applies Savitzky-Golay (window=11, poly=2) on coordinates within each valid run >= 11,
      then central difference velocity * fps.
    - Smooths speed (window=21, poly=2) for bout detection (speed > 12.0 mm/s, merging gaps
      < 20 frames [40 ms], retaining bouts >= 15 frames [30 ms]).
    """
    n = len(x_mm)
    speed = np.full(n, np.nan, dtype=np.float64)
    bout = np.zeros(n, dtype=bool)
    dt = 1.0 / fps

    v = valid & np.isfinite(x_mm) & np.isfinite(y_mm)
    # Bridge isolated 1-frame gaps linearly
    xw = x_mm.copy()
    yw = y_mm.copy()
    vw = v.copy()
    if n >= 3:
        gap1 = (~vw[1:-1]) & vw[:-2] & vw[2:]
        idx1 = np.where(gap1)[0] + 1
        xw[idx1] = 0.5 * (xw[idx1 - 1] + xw[idx1 + 1])
        yw[idx1] = 0.5 * (yw[idx1 - 1] + yw[idx1 + 1])
        vw[idx1] = True

    for sa, sb in _contiguous_runs(vw):
        seg_len = sb - sa
        if seg_len < 3:
            continue
        xs = xw[sa:sb]
        ys = yw[sa:sb]
        if seg_len >= 11:
            xs = savgol_filter(xs, 11, 2, mode="interp")
            ys = savgol_filter(ys, 11, 2, mode="interp")
        vx = np.gradient(xs, dt)
        vy = np.gradient(ys, dt)
        sp = np.hypot(vx, vy)
        speed[sa:sb] = sp
        if seg_len >= 21:
            sp_b = savgol_filter(sp, 21, 2, mode="interp")
        else:
            sp_b = sp
        bout[sa:sb] = sp_b > 12.0

    # Retain only original non-gap frames in speed
    speed[~v] = np.nan

    # Merge bout gaps < 20 frames (40 ms) within valid tracking and require >= 15 frames (30 ms)
    runs = _contiguous_runs(bout)
    merged = np.zeros(n, dtype=bool)
    if runs:
        cur_a, cur_b = runs[0]
        for nxt_a, nxt_b in runs[1:]:
            if (nxt_a - cur_b) < 20 and np.all(vw[cur_b:nxt_a]):
                cur_b = nxt_b
            else:
                if (cur_b - cur_a) >= 15:
                    merged[cur_a:cur_b] = True
                cur_a, cur_b = nxt_a, nxt_b
        if (cur_b - cur_a) >= 15:
            merged[cur_a:cur_b] = True

    return speed, merged


def _compute_method_endpoints(
    water_flow: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    head_valid: np.ndarray,
    rel_deg: np.ndarray,
    tail_tip_deg: np.ndarray,
    tail_valid: np.ndarray,
    fps: float,
) -> Dict[str, Any]:
    """Compute harmonized rheotactic orientation, locomotion, bout, and tail bend endpoints."""
    speed, bout_mask = _harmonized_kinematic_speed_and_bouts(x_mm, y_mm, head_valid, fps)
    out: Dict[str, Any] = {}

    for wf in ("OFF", "ON"):
        wf_m = (water_flow == wf)
        epoch_s = float(wf_m.sum()) / fps
        hm = wf_m & head_valid & np.isfinite(rel_deg)
        if int(hm.sum()) >= 10:
            ang_rad = np.radians(rel_deg[hm])
            c_val = np.cos(ang_rad)
            s_val = np.sin(ang_rad)
            out[f"upstream_cos_{wf}"] = round(float(np.mean(c_val)), 4)
            out[f"vector_strength_R_{wf}"] = round(float(math.hypot(float(np.mean(c_val)), float(np.mean(s_val)))), 4)
            out[f"frac_upstream45_{wf}"] = round(float(np.mean(np.abs(rel_deg[hm]) <= 45.0)), 4)
            out[f"med_abs_rel_{wf}_deg"] = round(float(np.median(np.abs(rel_deg[hm]))), 2)
        else:
            out[f"upstream_cos_{wf}"] = float("nan")
            out[f"vector_strength_R_{wf}"] = float("nan")
            out[f"frac_upstream45_{wf}"] = float("nan")
            out[f"med_abs_rel_{wf}_deg"] = float("nan")

        sm = wf_m & np.isfinite(speed)
        if int(sm.sum()) >= 10:
            sp_w = speed[sm]
            out[f"mean_speed_{wf}_mm_s"] = round(float(np.mean(sp_w)), 3)
            out[f"p95_speed_{wf}_mm_s"] = round(float(np.percentile(sp_w, 95)), 3)
            # Path length summed across contiguous valid pairs in epoch
            idx_w = np.where(wf_m)[0]
            vw = head_valid[idx_w] & np.isfinite(x_mm[idx_w]) & np.isfinite(y_mm[idx_w])
            pair_ok = vw[:-1] & vw[1:]
            dx = np.diff(x_mm[idx_w])[pair_ok]
            dy = np.diff(y_mm[idx_w])[pair_ok]
            steps = np.hypot(dx, dy)
            # Exclude implausible > 1.5 mm 1-frame teleports from path length if desired? No—keep exact raw path length so teleport sensitivity is visible, or note both
            out[f"path_length_{wf}_mm"] = round(float(np.sum(steps)), 2)
        else:
            out[f"mean_speed_{wf}_mm_s"] = float("nan")
            out[f"p95_speed_{wf}_mm_s"] = float("nan")
            out[f"path_length_{wf}_mm"] = float("nan")

        # Bouts within epoch
        bm = bout_mask & wf_m
        b_runs = _contiguous_runs(bm)
        out[f"swim_bout_rate_{wf}_hz"] = round(float(len(b_runs) / max(epoch_s, 1e-6)), 3)
        if b_runs:
            durs_ms = [(b - a) * (1000.0 / fps) for a, b in b_runs]
            out[f"mean_bout_dur_{wf}_ms"] = round(float(np.mean(durs_ms)), 2)
        else:
            out[f"mean_bout_dur_{wf}_ms"] = float("nan")

        # Net Y displacement across epoch (positive = upstream station gain, negative = downstream drift)
        vm_y = wf_m & head_valid & np.isfinite(y_mm)
        y_idx = np.where(vm_y)[0]
        if len(y_idx) >= 20:
            # Median of first 100ms vs last 100ms present frames for robustness
            out[f"net_y_disp_{wf}_mm"] = round(float(np.median(y_mm[y_idx[-25:]]) - np.median(y_mm[y_idx[:25]])), 3)
        else:
            out[f"net_y_disp_{wf}_mm"] = float("nan")

        # Tail tip amplitude
        tm = wf_m & tail_valid & np.isfinite(tail_tip_deg)
        if int(tm.sum()) >= 10:
            tt = tail_tip_deg[tm]
            out[f"tail_tip_rms_{wf}_deg"] = round(float(np.sqrt(np.mean(tt * tt))), 2)
            out[f"tail_tip_p95_{wf}_deg"] = round(float(np.percentile(np.abs(tt), 95)), 2)
        else:
            out[f"tail_tip_rms_{wf}_deg"] = float("nan")
            out[f"tail_tip_p95_{wf}_deg"] = float("nan")

    u_off, u_on = out["upstream_cos_OFF"], out["upstream_cos_ON"]
    out["delta_upstream_cos"] = (
        round(float(u_on - u_off), 4) if (math.isfinite(u_off) and math.isfinite(u_on)) else float("nan")
    )
    return out


# ---------------------------------------------------------------------------
# Physical & Contextual Plausibility Audit
# ---------------------------------------------------------------------------

def _audit_method_plausibility(
    n_frames: int,
    x_px: np.ndarray,
    y_px: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    head_valid: np.ndarray,
    ied_mm: np.ndarray,
    dx_eye_mm: np.ndarray,
    dy_eye_mm: np.ndarray,
    fx_fwd_mm: np.ndarray,
    fy_fwd_mm: np.ndarray,
    fwd_valid: np.ndarray,
    tail_wx: np.ndarray,
    tail_wy: np.ndarray,
    tail_pt_valid: np.ndarray,
    tailend_valid: np.ndarray,
    chamber_x_left: float,
    chamber_x_right: float,
    img_h: int,
    spec_not_present: np.ndarray,
) -> Dict[str, Any]:
    """Compute physical plausibility violation counts & rates per 10k valid frames."""
    hv_n = max(int(head_valid.sum()), 1)
    pair_ok = head_valid[:-1] & head_valid[1:]
    pair_n = max(int(pair_ok.sum()), 1)

    # 1. Out of inner acrylic chamber or off sensor (>24 px outside calibrated inner walls,
    #    matching track_zfish_rheotaxis.SOFT_WALL_MARGIN_PX for wall-hugging larvae)
    oob_wall = head_valid & (
        (x_px < (chamber_x_left - 24.0))
        | (x_px > (chamber_x_right + 24.0))
        | (y_px < 0.0)
        | (y_px > float(img_h - 1))
    )
    oob_cnt = int(oob_wall.sum())

    # 2. 1-frame head teleportation (> 1.0 mm in 2 ms = > 500 mm/s)
    h_step = np.hypot(np.diff(x_mm), np.diff(y_mm))
    tp_cnt = int(np.sum(pair_ok & (h_step > 1.0)))

    # 3. Implausible inter-eye distance (< 0.15 mm or > 0.70 mm)
    ied_bad = head_valid & ((~np.isfinite(ied_mm)) | (ied_mm < 0.15) | (ied_mm > 0.70))
    ied_cnt = int(ied_bad.sum())

    # 4. Eye handedness flip relative to forward body axis:
    #    u_fwd x (right -> left) should be > 0 in (+X right, +Y up) dorsal view
    cross = fx_fwd_mm * dy_eye_mm - fy_fwd_mm * dx_eye_mm
    fv = head_valid & fwd_valid & np.isfinite(cross)
    fv_n = max(int(fv.sum()), 1)
    flip_cnt = int(np.sum(fv & (cross < 0.0)))

    # 5. Tail segment kink (any adjacent valid tail keypoint step > 0.80 mm)
    seg_valid = tail_pt_valid[:, :-1] & tail_pt_valid[:, 1:]
    seg_len = np.hypot(np.diff(tail_wx, axis=1), np.diff(tail_wy, axis=1))
    frame_seg_kink = np.any(seg_valid & (seg_len > 0.80), axis=1)
    # Also distal tail-tip 1-frame jump > 2.5 mm on consecutive valid tip frames
    tip_pair = tailend_valid[:-1] & tailend_valid[1:]
    tip_step = np.hypot(np.diff(tail_wx[:, -1]), np.diff(tail_wy[:, -1]))
    tip_jump_mask = np.zeros(n_frames, dtype=bool)
    tip_jump_mask[1:] = tip_pair & (tip_step > 2.5)
    any_tail_kink = frame_seg_kink | tip_jump_mask
    tail_any_n = max(int(np.any(tail_pt_valid, axis=1).sum()), 1)
    kink_cnt = int(any_tail_kink.sum())

    # 6. Phantom detection while larva is out-of-FOV / absent (per Spec2Track not_present)
    np_phantom_cnt = int(np.sum(spec_not_present & head_valid))

    # Total physical violation events per 10k present frames (union of per-frame physical errors)
    any_head_phys = oob_wall | ied_bad | (fv & (cross < 0.0))
    tp_mask = np.zeros(n_frames, dtype=bool)
    tp_mask[1:] = pair_ok & (h_step > 1.0)
    any_phys = any_head_phys | tp_mask | any_tail_kink
    phys_cnt = int(any_phys.sum())
    any_valid_n = max(int((head_valid | np.any(tail_pt_valid, axis=1)).sum()), 1)

    return {
        "head_coverage_pct": round(100.0 * float(head_valid.mean()), 2),
        "full_tail9_coverage_pct": round(100.0 * float(np.all(tail_pt_valid, axis=1).mean()), 2),
        "tailend_coverage_pct": round(100.0 * float(tailend_valid.mean()), 2),
        "oob_chamber_cnt": oob_cnt,
        "oob_chamber_per10k": round(10000.0 * oob_cnt / hv_n, 2),
        "teleport_gt1mm_cnt": tp_cnt,
        "teleport_gt1mm_per10k": round(10000.0 * tp_cnt / pair_n, 2),
        "ied_implausible_cnt": ied_cnt,
        "ied_implausible_per10k": round(10000.0 * ied_cnt / hv_n, 2),
        "eye_flip_cnt": flip_cnt,
        "eye_flip_per10k": round(10000.0 * flip_cnt / fv_n, 2),
        "tail_kink_cnt": kink_cnt,
        "tail_kink_per10k": round(10000.0 * kink_cnt / tail_any_n, 2),
        "not_present_phantom_cnt": np_phantom_cnt,
        "any_phys_violation_cnt": phys_cnt,
        "any_phys_violation_per10k": round(10000.0 * phys_cnt / any_valid_n, 2),
    }


# ---------------------------------------------------------------------------
# Optional Blinded Tier 2 / Tier 3 Packet Builders
# ---------------------------------------------------------------------------

def _crop_larva_patch(
    frame_bgr: np.ndarray,
    cx: float,
    cy: float,
    patch_sz: int = 320,
) -> Tuple[np.ndarray, int, int]:
    """Crop a square patch centered near (cx, cy), clamped inside the image."""
    h, w = frame_bgr.shape[:2]
    half = patch_sz // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x0 = max(0, min(w - patch_sz, x0))
    y0 = max(0, min(h - patch_sz, y0))
    return frame_bgr[y0 : y0 + patch_sz, x0 : x0 + patch_sz].copy(), x0, y0


def _draw_rheotaxis_crop_overlay(
    patch_bgr: np.ndarray,
    x0: int,
    y0: int,
    le_xy: Optional[Tuple[float, float]],
    re_xy: Optional[Tuple[float, float]],
    hdg_deg: Optional[float],
    tail_pts_px: Optional[np.ndarray],
    label: str,
) -> np.ndarray:
    """Identically styled Method A / B overlay on a cropped larva patch for blinded Tier 3."""
    vis = patch_bgr.copy()
    if tail_pts_px is not None and len(tail_pts_px) >= 2:
        ok = np.all(np.isfinite(tail_pts_px), axis=1)
        pts = tail_pts_px[ok] - np.array([[float(x0), float(y0)]])
        if len(pts) >= 2:
            ip = np.round(pts).astype(np.int32)
            cv2.polylines(vis, [ip], False, (0, 220, 255), 2, cv2.LINE_AA)
            for p in ip:
                cv2.circle(vis, (int(p[0]), int(p[1])), 2, (0, 165, 255), -1, cv2.LINE_AA)
    if le_xy is not None and all(np.isfinite(le_xy)):
        cv2.circle(vis, (int(round(le_xy[0] - x0)), int(round(le_xy[1] - y0))), 4, (255, 220, 0), -1, cv2.LINE_AA)
    if re_xy is not None and all(np.isfinite(re_xy)):
        cv2.circle(vis, (int(round(re_xy[0] - x0)), int(round(re_xy[1] - y0))), 4, (255, 0, 255), -1, cv2.LINE_AA)
    if (
        le_xy is not None and re_xy is not None
        and all(np.isfinite(le_xy)) and all(np.isfinite(re_xy))
        and hdg_deg is not None and math.isfinite(hdg_deg)
    ):
        hx = 0.5 * (le_xy[0] + re_xy[0]) - x0
        hy = 0.5 * (le_xy[1] + re_xy[1]) - y0
        rad = math.radians(hdg_deg)
        dx = 26.0 * math.cos(rad)
        dy = -26.0 * math.sin(rad)
        cv2.arrowedLine(
            vis,
            (int(round(hx)), int(round(hy))),
            (int(round(hx + dx)), int(round(hy + dy))),
            (0, 255, 120), 2, cv2.LINE_AA, tipLength=0.28,
        )
    cv2.rectangle(vis, (0, 0), (145, 28), (15, 15, 15), -1)
    cv2.putText(vis, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Overview Figure
# ---------------------------------------------------------------------------

def make_overview_plot(
    session_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    rep_trace: Dict[str, Any],
    out_path: Path,
) -> None:
    """Create a 2x2 publication-grade overview figure for the 7-fish rheotaxis benchmark."""
    fig = plt.figure(figsize=(14.6, 10.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    # --- Panel A: Per-session spatial error (px / mm) across dev (1-3) & held-out (4-7) ---
    ax_a = fig.add_subplot(gs[0, 0])
    n_s = len(session_df)
    x_idx = np.arange(n_s)
    width = 0.25
    metrics_a = [
        ("head_med_px", "Head (eye_mid)", "#1b6ca8"),
        ("eyes_med_px", "Eyes (L/R avg)", "#2ca25f"),
        ("tail_midline_med_px", "Tail midline", "#d95f02"),
    ]
    for k, (col, lbl, clr) in enumerate(metrics_a):
        vals = pd.to_numeric(session_df[col], errors="coerce").to_numpy(float)
        ax_a.bar(x_idx + (k - 1) * width, vals, width=width, color=clr, alpha=0.88, label=lbl, edgecolor="white", linewidth=0.5)

    dev_n = int((session_df["split"] == "dev").sum())
    if 0 < dev_n < n_s:
        ax_a.axvline(dev_n - 0.5, color="#333333", linestyle="--", linewidth=1.1)
        ymax_a = max(4.2, float(np.nanmax(session_df[["head_med_px", "eyes_med_px", "tail_midline_med_px"]].to_numpy(float))) * 1.28)
        ax_a.set_ylim(0.0, ymax_a)
        ax_a.text(dev_n * 0.5 - 0.5, ymax_a * 0.94, "Development (1–3)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#333333")
        ax_a.text(dev_n + (n_s - dev_n) * 0.5 - 0.5, ymax_a * 0.94, "Held-Out Generalization (4–7)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#7a0177")

    xlabels = [
        f"z{i+1}\n{r['fish_id']}\n({'Dev' if r['split']=='dev' else 'Held'})"
        for i, (_, r) in enumerate(session_df.iterrows())
    ]
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels(xlabels, fontsize=7.8)
    ax_a.set_ylabel("Median Discrepancy vs. DLC (px)", fontsize=9.5)
    ax_a_mm = ax_a.twinx()
    y0, y1 = ax_a.get_ylim()
    ax_a_mm.set_ylim(y0 * MM_PER_PX, y1 * MM_PER_PX)
    ax_a_mm.set_ylabel("Discrepancy (mm)", fontsize=9.0, color="#555555")
    ax_a_mm.tick_params(axis="y", labelsize=8, colors="#555555")
    ax_a.set_title("A. Spatial Concordance (Spec2Track vs. DLC L ≥ 0.6)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=7.8, frameon=True, framealpha=0.9)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel B: Acquisition-valid in-chamber rheotaxis orientation concordance (OFF vs ON) ---
    ax_b = fig.add_subplot(gs[0, 1])
    for split_val, clr, split_lbl in [("dev", "#1b6ca8", "Dev (1–3)"), ("held_out", "#b2182b", "Held-Out (4–7)")]:
        sub = ep_df[ep_df["split"] == split_val]
        ax_b.scatter(
            sub["dlc_fov_upstream_cos_OFF"], sub["spec_fov_upstream_cos_OFF"],
            s=58, facecolors="none", edgecolors=clr, linewidths=1.7, marker="o",
            label=f"{split_lbl} Static (OFF)",
        )
        ax_b.scatter(
            sub["dlc_fov_upstream_cos_ON"], sub["spec_fov_upstream_cos_ON"],
            s=62, color=clr, edgecolors="white", linewidths=0.7, marker="s",
            label=f"{split_lbl} Flow (ON)",
        )
    all_dlc_cos = np.r_[ep_df["dlc_fov_upstream_cos_OFF"].to_numpy(float), ep_df["dlc_fov_upstream_cos_ON"].to_numpy(float)]
    all_s2t_cos = np.r_[ep_df["spec_fov_upstream_cos_OFF"].to_numpy(float), ep_df["spec_fov_upstream_cos_ON"].to_numpy(float)]
    valid_b = np.isfinite(all_dlc_cos) & np.isfinite(all_s2t_cos)
    lo = min(-0.15, float(np.nanmin(np.r_[all_dlc_cos[valid_b], all_s2t_cos[valid_b]])) - 0.08)
    hi = max(1.02, float(np.nanmax(np.r_[all_dlc_cos[valid_b], all_s2t_cos[valid_b]])) + 0.06)
    ax_b.plot([lo, hi], [lo, hi], linestyle="--", color="#666666", linewidth=1.1, label="Identity (y = x)")
    r_cos = safe_pearson(all_dlc_cos, all_s2t_cos)
    mae_cos = float(np.nanmean(np.abs(all_s2t_cos - all_dlc_cos)))
    ax_b.set_xlim(lo, hi)
    ax_b.set_ylim(lo, hi)
    for _, er in ep_df.iterrows():
        for ep_tag in ("OFF", "ON"):
            dx_v = float(er[f"dlc_fov_upstream_cos_{ep_tag}"])
            sy_v = float(er[f"spec_fov_upstream_cos_{ep_tag}"])
            if math.isfinite(dx_v) and math.isfinite(sy_v) and abs(sy_v - dx_v) > 0.15:
                ax_b.annotate(
                    f"{er['fish_id']} ({ep_tag})",
                    (dx_v, sy_v),
                    textcoords="offset points", xytext=(7, -4),
                    fontsize=7.6, color="#67000d", fontweight="bold",
                )
    ax_b.set_xlabel("Collaborator DLC Upstream Index ⟨cos θ_rel⟩", fontsize=9.5)
    ax_b.set_ylabel("Spec2Track Upstream Index ⟨cos θ_rel⟩", fontsize=9.5)
    ax_b.set_title("B. In-Chamber Rheotaxis Endpoint (Excl. Edge Exits)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_b.text(
        0.03, 0.96, f"In-chamber epochs: r = {r_cos:.3f}, MAE = {mae_cos:.3f}",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.02, 0.87), fontsize=7.4, frameon=True, framealpha=0.92)
    ax_b.grid(True, linestyle=":", alpha=0.45)

    # --- Panel C: Plausibility violation rate vs. Full-Tail / Head Coverage Pareto ---
    ax_c = fig.add_subplot(gs[1, 0])
    dlc_sw = sweep_df[sweep_df["method"] == "dlc"].sort_values("threshold")
    s2t_sw = sweep_df[sweep_df["method"] == "spec2track"].iloc[0]

    cov_tail = dlc_sw["full_tail9_coverage_pct"].to_numpy(float)
    viol_dlc = dlc_sw["any_phys_violation_per10k"].to_numpy(float)
    ax_c.plot(cov_tail, viol_dlc, "-o", color="#d95f02", linewidth=1.9, markersize=6, label="DLC (varying L threshold)")
    c_offsets = {
        0.0: (-26, -12),
        0.2: (-28, 7),
        0.4: (-26, 8),
        0.6: (6, -11),
        0.8: (-18, 9),
        0.9: (-18, 9),
        0.95: (-10, -14),
    }
    for _, r in dlc_sw.iterrows():
        thr = round(float(r["threshold"]), 2)
        dx_t, dy_t = c_offsets.get(thr, (-18, 8))
        ax_c.annotate(
            f"L={thr:.2g}",
            (float(r["full_tail9_coverage_pct"]), float(r["any_phys_violation_per10k"])),
            textcoords="offset points", xytext=(dx_t, dy_t), fontsize=7.5, color="#7f2704",
        )
    ax_c.scatter(
        [float(s2t_sw["full_tail9_coverage_pct"])],
        [float(s2t_sw["any_phys_violation_per10k"])],
        marker="*", s=240, color="#1b6ca8", edgecolors="black", linewidths=0.7, zorder=6,
        label=f"Spec2Track (visible+partial tail: {s2t_sw['tail_tracked_pct']:.1f}%)",
    )
    ax_c.set_xlim(34.0, 105.0)
    ymax_c = max(100.0, float(np.nanmax(viol_dlc)) * 1.08)
    ax_c.set_ylim(0.0, ymax_c)
    ax_c.set_xlabel("Full 9-Point Tail Coverage (% frames)", fontsize=9.5)
    ax_c.set_ylabel("Physical / Tail Violations (per 10k valid frames)", fontsize=9.5)
    ax_c.set_title("C. Coverage vs. Plausibility Violations (69,986 Frames)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_c.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)
    ax_c.grid(True, linestyle=":", alpha=0.45)

    # --- Panel D: Representative Held-Out Session Trace (20 s, 500 Hz) ---
    ax_d = fig.add_subplot(gs[1, 1])
    t_s = rep_trace["time_s"]
    s_rel = rep_trace["s2t_rel_deg"]
    d_rel = rep_trace["dlc_rel_deg"]
    stride = 5  # 100 Hz display stride for crisp plotting
    ax_d.axvspan(FLOW_ONSET_S, MENISCUS_END_S, color="#fdb863", alpha=0.25, label="Flow onset meniscus")
    ax_d.axvline(FLOW_ONSET_S, color="#b35806", linestyle="--", linewidth=1.1)
    ax_d.plot(t_s[::stride], d_rel[::stride], color="#e66101", alpha=0.68, linewidth=0.95, label="DLC (eye_perp, L ≥ 0.6)")
    ax_d.plot(t_s[::stride], s_rel[::stride], color="#1b6ca8", alpha=0.9, linewidth=1.05, label="Spec2Track")
    ax_d.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax_d.set_xlim(0.0, 20.0)
    ax_d.set_ylim(-185.0, 185.0)
    ax_d.set_yticks([-180, -90, 0, 90, 180])
    ax_d.set_xlabel("Time (s)", fontsize=9.5)
    ax_d.set_ylabel("Heading Relative to Flow (deg)", fontsize=9.5)
    ax_d.set_title(f"D. Representative Held-Out Trial ({rep_trace['session']}: {rep_trace['fish_id']})", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax_d.text(5.0, 166.0, "Static Water (OFF)", ha="center", va="top", fontsize=8.2, color="#444444")
    ax_d.text(15.0, 166.0, "Flow ON (0° = upstream)", ha="center", va="top", fontsize=8.2, color="#444444")
    ax_d.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
    ax_d.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        "Larval Zebrafish Rheotaxis Benchmark (500 fps, 7 Fish, 69,986 Frames): Spec2Track vs. Collaborator DLC",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    rheo_dir = args.rheotaxis_dir.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else rheo_dir / "benchmark_results").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    calib_tmp_dir = out_dir / "_calib_tmp"
    calib_tmp_dir.mkdir(parents=True, exist_ok=True)

    sessions = _discover_sessions(rheo_dir)
    if not sessions:
        raise FileNotFoundError(f"No zfish_rheotaxis_<N> folders found under {rheo_dir}")

    tracker_mod = _load_tracker_module()
    rng = np.random.default_rng(args.seed)

    frame_metric_rows: List[Dict[str, Any]] = []
    session_quick_rows: List[Dict[str, Any]] = []
    endpoint_rows: List[Dict[str, Any]] = []
    plausibility_per_session_rows: List[Dict[str, Any]] = []

    # Accumulators for likelihood sweep across all sessions
    sweep_acc: Dict[str, List[Dict[str, Any]]] = {f"dlc_{t}": [] for t in SWEEP_THRESHOLDS}
    sweep_acc["spec2track"] = []

    rep_trace: Optional[Dict[str, Any]] = None
    tier2_pool: List[Dict[str, Any]] = []
    tier3_pool: List[Dict[str, Any]] = []

    print(f"[Rheotaxis Benchmark] Found {len(sessions)} sessions under {rheo_dir} (L >= {args.min_likelihood})")

    for sdir in sessions:
        sname = sdir.name
        avi_files = sorted(sdir.glob("*.avi"))
        s2t_files = sorted(sdir.glob("*_tracked.csv"))
        dlc_files = sorted(f for f in sdir.glob("*DLC*.csv") if not f.name.endswith("_tracked.csv"))
        if not (avi_files and s2t_files and dlc_files):
            raise FileNotFoundError(f"{sname} missing required .avi / *_tracked.csv / *DLC*.csv")

        avi_path = avi_files[0]
        s2t_path = s2t_files[0]
        dlc_path = dlc_files[0]
        stem = avi_path.stem
        meta = _parse_session_meta(sname, stem)

        cap = cv2.VideoCapture(str(avi_path))
        img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 500.0
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        spec_df = pd.read_csv(s2t_path)
        n_frames = len(spec_df)
        fmt, dlc_frames, parts = load_pose_csv(dlc_path)
        if len(dlc_frames) != n_frames or n_vid != n_frames:
            raise ValueError(f"{sname}: frame mismatch video={n_vid}, s2t={n_frames}, dlc={len(dlc_frames)}")

        # Calibrate inner acrylic chamber walls via frozen Spec2Track detector
        calib = tracker_mod.calibrate_chamber_and_backgrounds(avi_path, calib_tmp_dir, save_overlay=False)
        ch_left = float(calib.chamber_x_left)
        ch_right = float(calib.chamber_x_right)

        # Extract Spec2Track arrays
        time_s = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(float)
        wf = spec_df["water_flow"].astype(str).to_numpy()
        s_h_state = spec_df["head_tracking_state"].astype(str).to_numpy()
        s_t_state = spec_df["tail_tracking_state"].astype(str).to_numpy()

        s_hx_mm = pd.to_numeric(spec_df["head_x_mm"], errors="coerce").to_numpy(float)
        s_hy_mm = pd.to_numeric(spec_df["head_y_mm"], errors="coerce").to_numpy(float)
        s_lx_mm = pd.to_numeric(spec_df["left_eye_x_mm"], errors="coerce").to_numpy(float)
        s_ly_mm = pd.to_numeric(spec_df["left_eye_y_mm"], errors="coerce").to_numpy(float)
        s_rx_mm = pd.to_numeric(spec_df["right_eye_x_mm"], errors="coerce").to_numpy(float)
        s_ry_mm = pd.to_numeric(spec_df["right_eye_y_mm"], errors="coerce").to_numpy(float)
        s_ied_mm = pd.to_numeric(spec_df["inter_eye_dist_mm"], errors="coerce").to_numpy(float)
        s_hdg = pd.to_numeric(spec_df["heading_deg"], errors="coerce").to_numpy(float)
        s_rel = pd.to_numeric(spec_df["heading_rel_flow_deg"], errors="coerce").to_numpy(float)
        s_tip_ang = pd.to_numeric(spec_df["tail_tip_angle_deg"], errors="coerce").to_numpy(float)
        s_tlen = pd.to_numeric(spec_df["tail_length_mm"], errors="coerce").to_numpy(float)

        s_hx_px, s_hy_px = _world_mm_to_px(s_hx_mm, s_hy_mm, img_h)
        s_lx_px, s_ly_px = _world_mm_to_px(s_lx_mm, s_ly_mm, img_h)
        s_rx_px, s_ry_px = _world_mm_to_px(s_rx_mm, s_ry_mm, img_h)

        s_tail_wx = np.column_stack([pd.to_numeric(spec_df[f"tail_{k}_x_mm"], errors="coerce").to_numpy(float) for k in range(9)])
        s_tail_wy = np.column_stack([pd.to_numeric(spec_df[f"tail_{k}_y_mm"], errors="coerce").to_numpy(float) for k in range(9)])
        s_tail_px_x, s_tail_px_y = _world_mm_to_px(s_tail_wx, s_tail_wy, img_h)
        s_tail_px = np.stack([s_tail_px_x, s_tail_px_y], axis=2)  # (N, 9, 2)

        s_head_present = (s_h_state != "not_present") & np.isfinite(s_hx_mm) & np.isfinite(s_hy_mm)
        s_head_vis = (s_h_state == "visible") & np.isfinite(s_hx_mm) & np.isfinite(s_hy_mm)
        s_tail_vis = (s_t_state == "visible") & np.all(np.isfinite(s_tail_px), axis=(1, 2))
        s_tail_tracked = np.isin(s_t_state, ["visible", "partial"]) & np.all(np.isfinite(s_tail_px), axis=(1, 2))
        s_tail_present = np.isin(s_t_state, ["visible", "partial", "estimated"]) & np.all(np.isfinite(s_tail_px), axis=(1, 2))
        s_not_present = (s_h_state == "not_present")

        # Reconstruct DLC at primary threshold
        dlc = _reconstruct_dlc_session(parts, n_frames, img_h, args.min_likelihood)

        # Vectorized tail midline distance (DLC tail pts -> Spec2Track [head, tail_0..8] polyline)
        s_poly_px = np.concatenate([np.stack([s_hx_px, s_hy_px], axis=1)[:, None, :], s_tail_px], axis=1)  # (N, 10, 2)
        dlc_to_s2t_dists_px = _vectorized_polyline_point_dist(dlc["tail_px"], s_poly_px)  # (N, 9)
        dlc_tail_cnt = np.sum(dlc["tail_pt_valid"], axis=1)
        dlc_to_s2t_dists_masked = np.where(dlc["tail_pt_valid"], dlc_to_s2t_dists_px, np.nan)
        tail_mid_valid = s_tail_vis & (dlc_tail_cnt >= 5)
        tail_midline_med_per_frame_px = np.full(n_frames, np.nan, dtype=np.float64)
        if np.any(tail_mid_valid):
            tail_midline_med_per_frame_px[tail_mid_valid] = np.nanmedian(dlc_to_s2t_dists_masked[tail_mid_valid], axis=1)

        # Frame-level errors across regimes
        both_head = s_head_vis & dlc["eyes_valid"]
        err_head_px = np.where(both_head, np.hypot(s_hx_px - dlc["x_em_px"], s_hy_px - dlc["y_em_px"]), np.nan)
        err_le_px = np.where(both_head, np.hypot(s_lx_px - dlc["x_le_px"], s_ly_px - dlc["y_le_px"]), np.nan)
        err_re_px = np.where(both_head, np.hypot(s_rx_px - dlc["x_re_px"], s_ry_px - dlc["y_re_px"]), np.nan)
        err_eyes_px = 0.5 * (err_le_px + err_re_px)
        err_tail_end_px = np.where(
            s_tail_vis & dlc["tail_pt_valid"][:, -1],
            np.hypot(s_tail_px[:, -1, 0] - dlc["tail_px"][:, -1, 0], s_tail_px[:, -1, 1] - dlc["tail_px"][:, -1, 1]),
            np.nan,
        )

        err_hdg_perp_deg = np.where(
            both_head & np.isfinite(s_hdg) & np.isfinite(dlc["hdg_eye_perp"]),
            np.abs(_wrap180(s_hdg - dlc["hdg_eye_perp"])),
            np.nan,
        )
        err_hdg_body_deg = np.where(
            both_head & np.isfinite(s_hdg) & np.isfinite(dlc["hdg_body_em"]),
            np.abs(_wrap180(s_hdg - dlc["hdg_body_em"])),
            np.nan,
        )
        tail_both_ang = s_tail_vis & dlc["full_tail_valid"] & np.isfinite(s_tip_ang) & np.isfinite(dlc["tail_tip_ang_deg"])
        err_tip_ang_deg = np.where(
            tail_both_ang,
            np.abs(_wrap180(s_tip_ang - dlc["tail_tip_ang_deg"])),
            np.nan,
        )

        # Calibrated acquisition-valid in-chamber FOV bounds (excluding top/bottom border & mesh exits)
        fov_y_lo = float(calib.mesh_y_top)
        fov_y_hi = float(min(img_h - 30, calib.mesh_y_bot + 20))
        s_in_fov = s_head_present & (s_hy_px >= fov_y_lo) & (s_hy_px <= fov_y_hi)
        d_in_fov = dlc["eyes_valid"] & (dlc["y_em_px"] >= fov_y_lo) & (dlc["y_em_px"] <= fov_y_hi)

        regimes = {
            "all": np.ones(n_frames, dtype=bool),
            "in_chamber_fov": s_in_fov & d_in_fov,
            "static_OFF": wf == "OFF",
            "flow_ON": wf == "ON",
            "meniscus_onset": (time_s >= FLOW_ONSET_S) & (time_s <= MENISCUS_END_S),
        }
        metric_arrays = {
            "head_eye_mid_px": err_head_px,
            "head_eye_mid_mm": err_head_px * MM_PER_PX,
            "left_eye_px": err_le_px,
            "right_eye_px": err_re_px,
            "eyes_avg_px": err_eyes_px,
            "tail_midline_px": tail_midline_med_per_frame_px,
            "tail_midline_mm": tail_midline_med_per_frame_px * MM_PER_PX,
            "tail_end_px": err_tail_end_px,
            "heading_eye_perp_deg": err_hdg_perp_deg,
            "heading_body_eyemid_deg": err_hdg_body_deg,
            "tail_tip_angle_deg": err_tip_ang_deg,
        }
        for reg_name, reg_m in regimes.items():
            for m_name, m_arr in metric_arrays.items():
                st = _err_summary(m_arr[reg_m])
                row: Dict[str, Any] = {
                    "session": sname,
                    "fish_id": meta["fish_id"],
                    "split": meta["split"],
                    "condition": meta["condition"],
                    "regime": reg_name,
                    "metric": m_name,
                    **st,
                }
                if m_name == "tail_tip_angle_deg":
                    mm = reg_m & tail_both_ang
                    row["pearson_r"] = round(safe_pearson(s_tip_ang[mm], dlc["tail_tip_ang_deg"][mm]), 4) if int(mm.sum()) >= 3 else None
                    row["spearman_r"] = round(_safe_spearman(s_tip_ang[mm], dlc["tail_tip_ang_deg"][mm]), 4) if int(mm.sum()) >= 3 else None
                elif m_name == "heading_eye_perp_deg":
                    mm = reg_m & both_head & np.isfinite(s_rel) & np.isfinite(dlc["rel_eye_perp"])
                    row["cos_pearson_r"] = round(safe_pearson(np.cos(np.radians(s_rel[mm])), np.cos(np.radians(dlc["rel_eye_perp"][mm]))), 4) if int(mm.sum()) >= 3 else None
                frame_metric_rows.append(row)

        # Tier 1B Harmonized Endpoints (both acquisition-valid in-chamber FOV and all-frame sensitivity)
        s2t_ep = _compute_method_endpoints(wf, s_hx_mm, s_hy_mm, s_head_present, s_rel, s_tip_ang, s_tail_tracked, fps)
        dlc_ep = _compute_method_endpoints(
            wf, dlc["x_em_mm"], dlc["y_em_mm"], dlc["eyes_valid"],
            dlc["rel_eye_perp"], dlc["tail_tip_ang_deg"], dlc["full_tail_valid"], fps,
        )
        s2t_fov_ep = _compute_method_endpoints(
            wf, s_hx_mm, s_hy_mm, s_in_fov, s_rel, s_tip_ang, s_in_fov & s_tail_tracked, fps,
        )
        dlc_fov_ep = _compute_method_endpoints(
            wf, dlc["x_em_mm"], dlc["y_em_mm"], d_in_fov,
            dlc["rel_eye_perp"], dlc["tail_tip_ang_deg"], d_in_fov & dlc["full_tail_valid"], fps,
        )
        on_mask = wf == "ON"
        ep_row: Dict[str, Any] = {
            "session": sname,
            "fish_id": meta["fish_id"],
            "split": meta["split"],
            "condition": meta["condition"],
            "n_frames": n_frames,
            "chamber_x_left_px": round(ch_left, 1),
            "chamber_x_right_px": round(ch_right, 1),
            "chamber_width_mm": round((ch_right - ch_left) * MM_PER_PX, 2),
            "fov_y_lo_px": round(fov_y_lo, 1),
            "fov_y_hi_px": round(fov_y_hi, 1),
            "acq_clipped_or_mesh_ON_pct": round(100.0 * float(np.mean(~s_in_fov[on_mask])), 2),
            "dlc_acq_clipped_or_mesh_ON_pct": round(100.0 * float(np.mean(~d_in_fov[on_mask])), 2),
            "spec_head_present_pct": round(100.0 * float(s_head_present.mean()), 2),
            "spec_head_visible_pct": round(100.0 * float(s_head_vis.mean()), 2),
            "spec_tail_visible_pct": round(100.0 * float(s_tail_vis.mean()), 2),
            "spec_tail_tracked_pct": round(100.0 * float(s_tail_tracked.mean()), 2),
            "dlc_eyes_valid_pct": round(100.0 * float(dlc["eyes_valid"].mean()), 2),
            "dlc_body_valid_pct": round(100.0 * float(dlc["body_valid"].mean()), 2),
            "dlc_tailmid_valid_pct": round(100.0 * float((dlc["tail_lk"][:, 4] >= args.min_likelihood).mean()), 2),
            "dlc_tailend_valid_pct": round(100.0 * float(dlc["tail_pt_valid"][:, -1].mean()), 2),
            "dlc_full_tail9_valid_pct": round(100.0 * float(dlc["full_tail_valid"].mean()), 2),
            "spec_ied_med_mm": round(float(np.nanmedian(s_ied_mm[s_head_vis])), 4),
            "dlc_ied_med_mm": round(float(np.nanmedian(dlc["ied_mm"][dlc["eyes_valid"]])), 4),
        }
        for k, v in s2t_ep.items():
            ep_row[f"spec_{k}"] = v
        for k, v in dlc_ep.items():
            ep_row[f"dlc_{k}"] = v
        for k, v in s2t_fov_ep.items():
            ep_row[f"spec_fov_{k}"] = v
        for k, v in dlc_fov_ep.items():
            ep_row[f"dlc_fov_{k}"] = v
        endpoint_rows.append(ep_row)

        # Physical Plausibility Audit (Spec2Track + DLC across L thresholds)
        s_fwd_vec_x = np.cos(np.radians(np.nan_to_num(s_hdg, nan=0.0)))
        s_fwd_vec_y = np.sin(np.radians(np.nan_to_num(s_hdg, nan=0.0)))
        s_plaus = _audit_method_plausibility(
            n_frames=n_frames,
            x_px=s_hx_px, y_px=s_hy_px, x_mm=s_hx_mm, y_mm=s_hy_mm,
            head_valid=s_head_present,
            ied_mm=s_ied_mm,
            dx_eye_mm=(s_lx_mm - s_rx_mm), dy_eye_mm=(s_ly_mm - s_ry_mm),
            fx_fwd_mm=s_fwd_vec_x, fy_fwd_mm=s_fwd_vec_y,
            fwd_valid=s_head_present & np.isfinite(s_hdg),
            tail_wx=s_tail_wx, tail_wy=s_tail_wy,
            tail_pt_valid=np.isfinite(s_tail_wx) & np.isfinite(s_tail_wy) & s_tail_tracked[:, None],
            tailend_valid=s_tail_tracked,
            chamber_x_left=ch_left, chamber_x_right=ch_right, img_h=img_h,
            spec_not_present=s_not_present,
        )
        s_plaus["tail_tracked_pct"] = round(100.0 * float(s_tail_tracked.mean()), 2)
        s_plaus["tail_present_incl_est_pct"] = round(100.0 * float(s_tail_present.mean()), 2)
        sweep_acc["spec2track"].append(s_plaus)
        plausibility_per_session_rows.append({
            "session": sname, "fish_id": meta["fish_id"], "split": meta["split"],
            "method": "spec2track", "threshold": None, **s_plaus,
        })

        for thr in SWEEP_THRESHOLDS:
            dlc_t = _reconstruct_dlc_session(parts, n_frames, img_h, thr)
            d_plaus = _audit_method_plausibility(
                n_frames=n_frames,
                x_px=dlc_t["x_em_px"], y_px=dlc_t["y_em_px"],
                x_mm=dlc_t["x_em_mm"], y_mm=dlc_t["y_em_mm"],
                head_valid=dlc_t["eyes_valid"],
                ied_mm=dlc_t["ied_mm"],
                dx_eye_mm=(dlc_t["x_le_mm"] - dlc_t["x_re_mm"]),
                dy_eye_mm=(dlc_t["y_le_mm"] - dlc_t["y_re_mm"]),
                fx_fwd_mm=(dlc_t["x_em_mm"] - dlc_t["x_bd_mm"]),
                fy_fwd_mm=(dlc_t["y_em_mm"] - dlc_t["y_bd_mm"]),
                fwd_valid=dlc_t["body_valid"] & (np.hypot(dlc_t["x_em_mm"] - dlc_t["x_bd_mm"], dlc_t["y_em_mm"] - dlc_t["y_bd_mm"]) > 0.15),
                tail_wx=dlc_t["tail_wx"], tail_wy=dlc_t["tail_wy"],
                tail_pt_valid=dlc_t["tail_pt_valid"],
                tailend_valid=dlc_t["tail_pt_valid"][:, -1],
                chamber_x_left=ch_left, chamber_x_right=ch_right, img_h=img_h,
                spec_not_present=s_not_present,
            )
            plausibility_per_session_rows.append({
                "session": sname, "fish_id": meta["fish_id"], "split": meta["split"],
                "method": "dlc", "threshold": thr, **d_plaus,
            })
            sweep_acc[f"dlc_{thr}"].append(d_plaus)

        # Quick summary row for overview Figure & JSON
        all_head_st = _err_summary(err_head_px)
        all_eyes_st = _err_summary(err_eyes_px)
        all_tmid_st = _err_summary(tail_midline_med_per_frame_px)
        all_hdg_st = _err_summary(err_hdg_perp_deg)
        all_tip_st = _err_summary(err_tip_ang_deg)
        tip_r = safe_pearson(s_tip_ang[tail_both_ang], dlc["tail_tip_ang_deg"][tail_both_ang]) if int(tail_both_ang.sum()) >= 3 else float("nan")
        dlc_plaus_pri = [r for r in plausibility_per_session_rows if r["session"] == sname and r["method"] == "dlc" and r["threshold"] == args.min_likelihood][0]
        pct_div_gt1mm = round(100.0 * float(np.mean((err_head_px[both_head] * MM_PER_PX) > 1.0)), 2) if int(both_head.sum()) >= 1 else 0.0

        qrow = {
            "session": sname,
            "fish_id": meta["fish_id"],
            "split": meta["split"],
            "condition": meta["condition"],
            "head_med_px": all_head_st["median"],
            "head_p95_px": all_head_st["p95"],
            "head_med_mm": round(all_head_st["median"] * MM_PER_PX, 4) if all_head_st["median"] is not None else None,
            "pct_divergent_gt1mm": pct_div_gt1mm,
            "eyes_med_px": all_eyes_st["median"],
            "tail_midline_med_px": all_tmid_st["median"],
            "tail_midline_p95_px": all_tmid_st["p95"],
            "heading_perp_med_deg": all_hdg_st["median"],
            "heading_perp_p95_deg": all_hdg_st["p95"],
            "tail_tip_angle_med_deg": all_tip_st["median"],
            "tail_tip_angle_r": round(tip_r, 4) if math.isfinite(tip_r) else None,
            "spec_head_present_pct": ep_row["spec_head_present_pct"],
            "dlc_eyes_valid_pct": ep_row["dlc_eyes_valid_pct"],
            "spec_tail_tracked_pct": ep_row["spec_tail_tracked_pct"],
            "dlc_full_tail9_valid_pct": ep_row["dlc_full_tail9_valid_pct"],
            "dlc_tailend_valid_pct": ep_row["dlc_tailend_valid_pct"],
            "spec_phys_viol_cnt": s_plaus["any_phys_violation_cnt"],
            "dlc_phys_viol_cnt": dlc_plaus_pri["any_phys_violation_cnt"],
            "dlc_oob_cnt": dlc_plaus_pri["oob_chamber_cnt"],
            "dlc_eye_flip_cnt": dlc_plaus_pri["eye_flip_cnt"],
            "dlc_tail_kink_cnt": dlc_plaus_pri["tail_kink_cnt"],
        }
        session_quick_rows.append(qrow)

        if rep_trace is None and meta["split"] == "held_out" and sname == "zfish_rheotaxis_5":
            rep_trace = {
                "session": sname, "fish_id": meta["fish_id"],
                "time_s": time_s, "s2t_rel_deg": s_rel, "dlc_rel_deg": dlc["rel_eye_perp"],
            }
        if rep_trace is None and meta["split"] == "held_out":
            rep_trace = {
                "session": sname, "fish_id": meta["fish_id"],
                "time_s": time_s, "s2t_rel_deg": s_rel, "dlc_rel_deg": dlc["rel_eye_perp"],
            }

        # Optional Tier 2 / Tier 3 candidate collection
        if args.tier2_per_video > 0:
            strata = [
                ("static_open", np.where((wf == "OFF") & s_head_present & np.isfinite(err_head_px) & (err_head_px < 4.0))[0]),
                ("meniscus_onset", np.where((time_s >= FLOW_ONSET_S) & (time_s <= MENISCUS_END_S) & s_head_present)[0]),
                ("flow_active", np.where((wf == "ON") & (time_s > MENISCUS_END_S) & s_head_present)[0]),
                ("tail_disagree_or_dropout", np.where(s_head_present & ((~dlc["tail_pt_valid"][:, -1]) | (np.nan_to_num(err_tip_ang_deg, nan=0.0) > 15.0)))[0]),
            ]
            chosen2: List[Tuple[str, int]] = []
            used2: List[int] = []
            per_st = max(1, math.ceil(args.tier2_per_video / len(strata)))
            for st_name, cands in strata:
                if len(cands) == 0:
                    continue
                cnt = 0
                for fi in rng.permutation(cands).tolist():
                    if cnt >= per_st or len(chosen2) >= args.tier2_per_video:
                        break
                    if all(abs(int(fi) - p) >= 150 for p in used2):
                        chosen2.append((st_name, int(fi)))
                        used2.append(int(fi))
                        cnt += 1
            for fi in rng.permutation(np.where(s_head_present)[0]).tolist():
                if len(chosen2) >= args.tier2_per_video:
                    break
                if all(abs(int(fi) - p) >= 150 for p in used2):
                    chosen2.append(("backfill", int(fi)))
                    used2.append(int(fi))
            for st_name, fi in chosen2[: args.tier2_per_video]:
                cx = float(s_hx_px[fi]) if np.isfinite(s_hx_px[fi]) else float(dlc["x_em_px"][fi])
                cy = float(s_hy_px[fi]) if np.isfinite(s_hy_px[fi]) else float(dlc["y_em_px"][fi])
                tier2_pool.append({
                    "video_folder": sname, "fish_id": meta["fish_id"], "split": meta["split"],
                    "video_path": str(avi_path), "frame": fi, "time_s": round(float(time_s[fi]), 4),
                    "stratum": st_name, "crop_cx": cx, "crop_cy": cy,
                    "img_w": img_w, "img_h": img_h,
                    "spec_left_eye_px": (float(s_lx_px[fi]), float(s_ly_px[fi])) if s_head_vis[fi] else None,
                    "spec_right_eye_px": (float(s_rx_px[fi]), float(s_ry_px[fi])) if s_head_vis[fi] else None,
                    "spec_tail_mid_px": (float(s_tail_px[fi, 4, 0]), float(s_tail_px[fi, 4, 1])) if s_tail_vis[fi] else None,
                    "spec_tail_tip_px": (float(s_tail_px[fi, 8, 0]), float(s_tail_px[fi, 8, 1])) if s_tail_vis[fi] else None,
                    "dlc_left_eye_px": (float(dlc["x_le_px"][fi]), float(dlc["y_le_px"][fi])) if dlc["eyes_valid"][fi] else None,
                    "dlc_right_eye_px": (float(dlc["x_re_px"][fi]), float(dlc["y_re_px"][fi])) if dlc["eyes_valid"][fi] else None,
                    "dlc_tail_mid_px": (float(dlc["tail_px"][fi, 4, 0]), float(dlc["tail_px"][fi, 4, 1])) if dlc["tail_pt_valid"][fi, 4] else None,
                    "dlc_tail_tip_px": (float(dlc["tail_px"][fi, 8, 0]), float(dlc["tail_px"][fi, 8, 1])) if dlc["tail_pt_valid"][fi, 8] else None,
                })

        if args.tier3_per_video > 0:
            dis_idx = np.where(both_head & ((np.nan_to_num(err_head_px, nan=0.0) > 6.0) | (np.nan_to_num(err_hdg_perp_deg, nan=0.0) > 20.0) | (np.nan_to_num(err_tip_ang_deg, nan=0.0) > 25.0)))[0]
            so_idx = np.where(s_head_vis & (~dlc["eyes_valid"]))[0]
            tail_so_idx = np.where(s_tail_vis & (~dlc["tail_pt_valid"][:, -1]))[0]
            do_idx = np.where((~s_head_present) & dlc["eyes_valid"])[0]
            targets3 = [
                ("large_disagree", rng.permutation(dis_idx).tolist(), max(1, args.tier3_per_video // 3)),
                ("dlc_eye_dropout", rng.permutation(so_idx).tolist(), max(1, args.tier3_per_video // 4)),
                ("dlc_tail_dropout", rng.permutation(tail_so_idx).tolist(), max(1, args.tier3_per_video // 3)),
                ("spec_not_present_dlc_active", rng.permutation(do_idx).tolist(), max(1, args.tier3_per_video // 4)),
            ]
            chosen3: List[Tuple[str, int]] = []
            used3: List[int] = []
            for dtyp, clist, cap_n in targets3:
                cnt = 0
                for fi in clist:
                    if cnt >= cap_n or len(chosen3) >= args.tier3_per_video:
                        break
                    if all(abs(int(fi) - p) >= 150 for p in used3):
                        chosen3.append((dtyp, int(fi)))
                        used3.append(int(fi))
                        cnt += 1
            for dtyp, clist, _ in targets3:
                if len(chosen3) >= args.tier3_per_video:
                    break
                for fi in clist:
                    if all(abs(int(fi) - p) >= 150 for p in used3):
                        chosen3.append((dtyp, int(fi)))
                        used3.append(int(fi))
                        if len(chosen3) >= args.tier3_per_video:
                            break
            for dtyp, fi in chosen3[: args.tier3_per_video]:
                cx = float(s_hx_px[fi]) if np.isfinite(s_hx_px[fi]) else float(dlc["x_em_px"][fi])
                cy = float(s_hy_px[fi]) if np.isfinite(s_hy_px[fi]) else float(dlc["y_em_px"][fi])
                tier3_pool.append({
                    "video_folder": sname, "fish_id": meta["fish_id"], "split": meta["split"],
                    "video_path": str(avi_path), "frame": fi, "time_s": round(float(time_s[fi]), 4),
                    "disagreement_type": dtyp, "crop_cx": cx, "crop_cy": cy,
                    "spec_le": (float(s_lx_px[fi]), float(s_ly_px[fi])) if s_head_present[fi] else None,
                    "spec_re": (float(s_rx_px[fi]), float(s_ry_px[fi])) if s_head_present[fi] else None,
                    "spec_hdg": float(s_hdg[fi]) if (s_head_present[fi] and np.isfinite(s_hdg[fi])) else None,
                    "spec_tail": s_tail_px[fi].copy() if s_tail_tracked[fi] else None,
                    "dlc_le": (float(dlc["x_le_px"][fi]), float(dlc["y_le_px"][fi])) if dlc["eyes_valid"][fi] else None,
                    "dlc_re": (float(dlc["x_re_px"][fi]), float(dlc["y_re_px"][fi])) if dlc["eyes_valid"][fi] else None,
                    "dlc_hdg": float(dlc["hdg_eye_perp"][fi]) if (dlc["eyes_valid"][fi] and np.isfinite(dlc["hdg_eye_perp"][fi])) else None,
                    "dlc_tail": np.where(dlc["tail_pt_valid"][fi][:, None], dlc["tail_px"][fi], np.nan),
                })

        print(
            f"  {sname:17s} [{meta['split']:8s} | {meta['fish_id']:5s}] "
            f"head={qrow['head_med_px']:.2f}px ({qrow['head_med_mm']:.3f}mm) | "
            f"tail_mid={qrow['tail_midline_med_px']:.2f}px | "
            f"hdg={qrow['heading_perp_med_deg']:.2f}deg | "
            f"cov head s2t={qrow['spec_head_present_pct']:.1f}% dlc={qrow['dlc_eyes_valid_pct']:.1f}% | "
            f"tail9 s2t={qrow['spec_tail_tracked_pct']:.1f}% dlc={qrow['dlc_full_tail9_valid_pct']:.1f}%"
        )

    # Aggregate likelihood sweep summary
    sweep_summary_rows: List[Dict[str, Any]] = []
    # Spec2Track first
    s_list = sweep_acc["spec2track"]
    sweep_summary_rows.append({
        "method": "spec2track",
        "threshold": None,
        "head_coverage_pct": round(float(np.mean([r["head_coverage_pct"] for r in s_list])), 2),
        "tail_tracked_pct": round(float(np.mean([r["tail_tracked_pct"] for r in s_list])), 2),
        "full_tail9_coverage_pct": round(float(np.mean([r["full_tail9_coverage_pct"] for r in s_list])), 2),
        "tailend_coverage_pct": round(float(np.mean([r["tailend_coverage_pct"] for r in s_list])), 2),
        "oob_chamber_cnt": int(sum(r["oob_chamber_cnt"] for r in s_list)),
        "teleport_gt1mm_cnt": int(sum(r["teleport_gt1mm_cnt"] for r in s_list)),
        "ied_implausible_cnt": int(sum(r["ied_implausible_cnt"] for r in s_list)),
        "eye_flip_cnt": int(sum(r["eye_flip_cnt"] for r in s_list)),
        "tail_kink_cnt": int(sum(r["tail_kink_cnt"] for r in s_list)),
        "not_present_phantom_cnt": int(sum(r["not_present_phantom_cnt"] for r in s_list)),
        "any_phys_violation_cnt": int(sum(r["any_phys_violation_cnt"] for r in s_list)),
        "any_phys_violation_per10k": round(float(np.mean([r["any_phys_violation_per10k"] for r in s_list])), 2),
    })
    for thr in SWEEP_THRESHOLDS:
        d_list = sweep_acc[f"dlc_{thr}"]
        sweep_summary_rows.append({
            "method": "dlc",
            "threshold": thr,
            "head_coverage_pct": round(float(np.mean([r["head_coverage_pct"] for r in d_list])), 2),
            "tail_tracked_pct": None,
            "full_tail9_coverage_pct": round(float(np.mean([r["full_tail9_coverage_pct"] for r in d_list])), 2),
            "tailend_coverage_pct": round(float(np.mean([r["tailend_coverage_pct"] for r in d_list])), 2),
            "oob_chamber_cnt": int(sum(r["oob_chamber_cnt"] for r in d_list)),
            "teleport_gt1mm_cnt": int(sum(r["teleport_gt1mm_cnt"] for r in d_list)),
            "ied_implausible_cnt": int(sum(r["ied_implausible_cnt"] for r in d_list)),
            "eye_flip_cnt": int(sum(r["eye_flip_cnt"] for r in d_list)),
            "tail_kink_cnt": int(sum(r["tail_kink_cnt"] for r in d_list)),
            "not_present_phantom_cnt": int(sum(r["not_present_phantom_cnt"] for r in d_list)),
            "any_phys_violation_cnt": int(sum(r["any_phys_violation_cnt"] for r in d_list)),
            "any_phys_violation_per10k": round(float(np.mean([r["any_phys_violation_per10k"] for r in d_list])), 2),
        })

    # Cohort summaries (all n=7, dev n=3, held_out n=4)
    q_df = pd.DataFrame(session_quick_rows)
    ep_df = pd.DataFrame(endpoint_rows)
    frame_df = pd.DataFrame(frame_metric_rows)
    sweep_df = pd.DataFrame(sweep_summary_rows)
    plaus_sess_df = pd.DataFrame(plausibility_per_session_rows)

    def _endpoint_concordance_table(es: pd.DataFrame, pfx: str) -> Dict[str, Any]:
        ep_conc: Dict[str, Any] = {}
        for ep_name in (
            "upstream_cos_OFF", "upstream_cos_ON", "delta_upstream_cos",
            "frac_upstream45_ON", "mean_speed_OFF_mm_s", "mean_speed_ON_mm_s",
            "swim_bout_rate_ON_hz", "tail_tip_rms_ON_deg",
        ):
            sv = pd.to_numeric(es[f"spec_{pfx}{ep_name}"], errors="coerce").to_numpy(float)
            dv = pd.to_numeric(es[f"dlc_{pfx}{ep_name}"], errors="coerce").to_numpy(float)
            vv = np.isfinite(sv) & np.isfinite(dv)
            if int(vv.sum()) >= 3:
                w_p = None
                try:
                    if np.any(np.abs(sv[vv] - dv[vv]) > 1e-12):
                        _, wp = stats.wilcoxon(sv[vv], dv[vv])
                        w_p = round(float(wp), 4)
                except Exception:
                    w_p = None
                ep_conc[ep_name] = {
                    "n": int(vv.sum()),
                    "spec_mean": round(float(np.mean(sv[vv])), 4),
                    "dlc_mean": round(float(np.mean(dv[vv])), 4),
                    "mae": round(float(np.mean(np.abs(sv[vv] - dv[vv]))), 4),
                    "pearson_r": round(safe_pearson(sv[vv], dv[vv]), 4),
                    "spearman_r": round(_safe_spearman(sv[vv], dv[vv]), 4),
                    "wilcoxon_p": w_p,
                }
        return ep_conc

    def _summarize_cohort(mask_q: pd.Series, mask_ep: pd.Series) -> Dict[str, Any]:
        qs = q_df[mask_q]
        es = ep_df[mask_ep]
        ep_fov = _endpoint_concordance_table(es, "fov_")
        ep_all = _endpoint_concordance_table(es, "")
        return {
            "n_sessions": int(len(qs)),
            "head_med_px_median": round(float(qs["head_med_px"].median()), 3),
            "head_med_mm_median": round(float(qs["head_med_mm"].median()), 4),
            "eyes_med_px_median": round(float(qs["eyes_med_px"].median()), 3),
            "tail_midline_med_px_median": round(float(qs["tail_midline_med_px"].median()), 3),
            "heading_perp_med_deg_median": round(float(qs["heading_perp_med_deg"].median()), 3),
            "tail_tip_angle_r_median": round(float(qs["tail_tip_angle_r"].median()), 4),
            "spec_head_present_pct_mean": round(float(qs["spec_head_present_pct"].mean()), 2),
            "dlc_eyes_valid_pct_mean": round(float(qs["dlc_eyes_valid_pct"].mean()), 2),
            "spec_tail_tracked_pct_mean": round(float(qs["spec_tail_tracked_pct"].mean()), 2),
            "dlc_full_tail9_valid_pct_mean": round(float(qs["dlc_full_tail9_valid_pct"].mean()), 2),
            "dlc_tailend_valid_pct_mean": round(float(qs["dlc_tailend_valid_pct"].mean()), 2),
            "acq_clipped_or_mesh_ON_pct_mean": round(float(es["acq_clipped_or_mesh_ON_pct"].mean()), 2),
            "endpoint_concordance_in_chamber_fov": ep_fov,
            "endpoint_concordance_all_frames": ep_all,
        }

    summary = {
        "assay": "zfish_rheotaxis",
        "min_likelihood": float(args.min_likelihood),
        "mm_per_px": MM_PER_PX,
        "notes": {
            "head_harmonization": "DLC 'head' is snout tip (~8-10 px ahead of eyes); Spec2Track 'head' is inter-ocular midpoint, compared against DLC eye_mid = 0.5*(lefteye + righteye).",
            "heading_harmonization": "Primary DLC heading is orthogonal to righteye->lefteye (zero bias); body->eye_mid is reported as a secondary sensitivity check.",
            "tail_harmonization": "Spec2Track tail_0 sits anterior to DLC tailstart (~16-24 px); tail geometry is evaluated via perpendicular midline-to-polyline distance and identical cumulative tail-tip bend angles.",
        },
        "cohorts": {
            "all_sessions": _summarize_cohort(pd.Series(True, index=q_df.index), pd.Series(True, index=ep_df.index)),
            "dev": _summarize_cohort(q_df["split"] == "dev", ep_df["split"] == "dev"),
            "held_out": _summarize_cohort(q_df["split"] == "held_out", ep_df["split"] == "held_out"),
        },
        "likelihood_sweep": sweep_summary_rows,
        "per_session_quick": session_quick_rows,
    }

    frame_df.to_csv(out_dir / "tier1_rheotaxis_frame_metrics.csv", index=False)
    ep_df.to_csv(out_dir / "tier1_rheotaxis_downstream_endpoints.csv", index=False)
    plaus_sess_df.to_csv(out_dir / "tier1_rheotaxis_plausibility_per_session.csv", index=False)
    sweep_df.to_csv(out_dir / "tier1_rheotaxis_plausibility_sweep.csv", index=False)
    (out_dir / "tier1_rheotaxis_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    if rep_trace is None:
        raise RuntimeError("No representative trace available")
    make_overview_plot(q_df, ep_df, sweep_df, rep_trace, out_dir / "tier1_rheotaxis_overview.png")

    # Optional blinded Tier 2 export (320x320 cropped larva frames for left_eye, right_eye, tail_mid, tail_tip)
    if args.tier2_per_video > 0 and tier2_pool:
        t2_dir = out_dir / "tier2_blinded"
        t2_img = t2_dir / "tier2_human_frames"
        t2_img.mkdir(parents=True, exist_ok=True)
        m2_rows, k2_rows = [], []
        caps: Dict[str, cv2.VideoCapture] = {}
        try:
            for idx_i, pidx in enumerate(rng.permutation(len(tier2_pool)), start=1):
                rec = tier2_pool[int(pidx)]
                vp = rec["video_path"]
                if vp not in caps:
                    caps[vp] = cv2.VideoCapture(vp)
                cap = caps[vp]
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame"]))
                ok, img = cap.read()
                if not ok or img is None:
                    continue
                patch, x0, y0 = _crop_larva_patch(img, rec["crop_cx"], rec["crop_cy"], patch_sz=320)
                item_id = f"item_{idx_i:04d}"
                rel = f"tier2_human_frames/{item_id}.png"
                cv2.imwrite(str(t2_dir / rel), patch)
                m2_rows.append({"item_id": item_id, "image_file": rel})

                def _rel_pt(pt: Optional[Tuple[float, float]]) -> Tuple[float, float]:
                    if pt is None or not all(np.isfinite(pt)):
                        return float("nan"), float("nan")
                    return round(float(pt[0] - x0), 3), round(float(pt[1] - y0), 3)

                sle = _rel_pt(rec["spec_left_eye_px"])
                sre = _rel_pt(rec["spec_right_eye_px"])
                stm = _rel_pt(rec["spec_tail_mid_px"])
                stt = _rel_pt(rec["spec_tail_tip_px"])
                dle = _rel_pt(rec["dlc_left_eye_px"])
                dre = _rel_pt(rec["dlc_right_eye_px"])
                dtm = _rel_pt(rec["dlc_tail_mid_px"])
                dtt = _rel_pt(rec["dlc_tail_tip_px"])
                k2_rows.append({
                    "item_id": item_id,
                    "video_folder": rec["video_folder"],
                    "fish_id": rec["fish_id"],
                    "split": rec["split"],
                    "frame": rec["frame"],
                    "time_s": rec["time_s"],
                    "stratum": rec["stratum"],
                    "crop_x0": x0, "crop_y0": y0,
                    "px_per_cm": round(10.0 / MM_PER_PX, 4),
                    "spec_left_eye_px_x": sle[0], "spec_left_eye_px_y": sle[1],
                    "spec_right_eye_px_x": sre[0], "spec_right_eye_px_y": sre[1],
                    "spec_tail_mid_px_x": stm[0], "spec_tail_mid_px_y": stm[1],
                    "spec_tail_tip_px_x": stt[0], "spec_tail_tip_px_y": stt[1],
                    "dlc_left_eye_px_x": dle[0], "dlc_left_eye_px_y": dle[1],
                    "dlc_right_eye_px_x": dre[0], "dlc_right_eye_px_y": dre[1],
                    "dlc_tail_mid_px_x": dtm[0], "dlc_tail_mid_px_y": dtm[1],
                    "dlc_tail_tip_px_x": dtt[0], "dlc_tail_tip_px_y": dtt[1],
                    "image_file": rel,
                })
        finally:
            for c in caps.values():
                c.release()
        pd.DataFrame(m2_rows).to_csv(t2_dir / "tier2_blinded_manifest.csv", index=False)
        pd.DataFrame(k2_rows).to_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv", index=False)
        print(f"Exported {len(m2_rows)} Tier 2 blinded cropped frames to {t2_dir}")

    # Optional blinded Tier 3 export (320x320 cropped A/B overlays)
    if args.tier3_per_video > 0 and tier3_pool:
        t3_dir = out_dir / "tier3_blinded"
        t3_img = t3_dir / "tier3_ab_pairs"
        t3_img.mkdir(parents=True, exist_ok=True)
        m3_rows, k3_rows = [], []
        caps = {}
        try:
            for idx_i, pidx in enumerate(rng.permutation(len(tier3_pool)), start=1):
                rec = tier3_pool[int(pidx)]
                vp = rec["video_path"]
                if vp not in caps:
                    caps[vp] = cv2.VideoCapture(vp)
                cap = caps[vp]
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame"]))
                ok, img = cap.read()
                if not ok or img is None:
                    continue
                patch, x0, y0 = _crop_larva_patch(img, rec["crop_cx"], rec["crop_cy"], patch_sz=320)
                a_src, b_src = ("spec2track", "dlc") if int(rng.integers(0, 2)) == 0 else ("dlc", "spec2track")
                s_args = (rec["spec_le"], rec["spec_re"], rec["spec_hdg"], rec["spec_tail"])
                d_args = (rec["dlc_le"], rec["dlc_re"], rec["dlc_hdg"], rec["dlc_tail"])
                pa = _draw_rheotaxis_crop_overlay(patch, x0, y0, *(s_args if a_src == "spec2track" else d_args), "Method A")
                pb = _draw_rheotaxis_crop_overlay(patch, x0, y0, *(s_args if b_src == "spec2track" else d_args), "Method B")
                sep = np.full((patch.shape[0], 6, 3), 230, dtype=np.uint8)
                pair_id = f"pair_{idx_i:04d}"
                rel = f"tier3_ab_pairs/{pair_id}.png"
                cv2.imwrite(str(t3_dir / rel), np.hstack([pa, sep, pb]))
                m3_rows.append({"pair_id": pair_id, "image_file": rel})
                k3_rows.append({
                    "pair_id": pair_id, "video_folder": rec["video_folder"],
                    "fish_id": rec["fish_id"], "split": rec["split"],
                    "frame": rec["frame"], "time_s": rec["time_s"],
                    "disagreement_type": rec["disagreement_type"],
                    "A_is": a_src, "B_is": b_src, "image_file": rel,
                })
        finally:
            for c in caps.values():
                c.release()
        pd.DataFrame(m3_rows).to_csv(t3_dir / "tier3_blinded_manifest.csv", index=False)
        pd.DataFrame(k3_rows).to_csv(t3_dir / "tier3_key_DO_NOT_OPEN.csv", index=False)
        print(f"Exported {len(m3_rows)} Tier 3 blinded A/B pairs to {t3_dir}")

    # Clean up temporary calib folder if empty
    try:
        calib_tmp_dir.rmdir()
    except OSError:
        pass

    print(f"[Rheotaxis Benchmark] Saved outputs to {out_dir}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Spec2Track Larval Zebrafish Rheotaxis Multi-Session Benchmark")
    ap.add_argument("--rheotaxis-dir", type=Path, default=Path("zfish_rheotaxis"), help="Directory containing zfish_rheotaxis_<N> folders")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <rheotaxis-dir>/benchmark_results)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Primary DLC likelihood cutoff (default: 0.6)")
    ap.add_argument("--tier2-per-video", type=int, default=0, help="Stratified Tier 2 cropped frames per session (default: 0)")
    ap.add_argument("--tier3-per-video", type=int, default=0, help="Stratified Tier 3 A/B pairs per session (default: 0)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for blinded exports")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
