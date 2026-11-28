#!/usr/bin/env python3
"""
Spec2Track Benchmark — Multi-Session H-Box Suite (Tier 1 + Blinded Tier 2/3)
============================================================================

Evaluates frozen Spec2Track ``*_tracked.csv`` outputs across ``h_box_1..6``
against raw uncorrected DeepLabCut outputs (without treating DLC as ground truth).

For each session:
1. Restricts evaluation strictly to active post-intro frames
   (``tracking_state != "not_present"``), matching ``analyze_hbox.py``.
2. Resolves each session's 3D camera shift ``(shift_x, shift_y)`` from
   ``_tracking_cache/*_detections.npz`` if present (``h_box_3..6``), else
   estimates it in memory via ``track_hbox.estimate_camera_shift`` against
   ``hbox_reference_bg.png`` without modifying session directories.
3. Unprojects DLC pixels onto ``Z = MOUSE_CENTROID_Z_CM = 1.5 cm`` using exact
   ``cv2.undistortPoints`` + camera ray intersection matching ``track_hbox.py``.
4. Auto-detects DLC model schema:
   - ``Nov18_8kp`` (``h_box_1..5``): native ``Centroid`` keypoint
   - ``Jun15_4kp`` (``h_box_6``, plus optional ``--include-legacy``): harmonized
     torso centroid ``0.5 * (objectA[tail_base] + head_anchor(bodypart1[nose], bodypart2/3[ears]))``
5. Computes Tier 1A frame-level metrics overall and stratified by visibility,
   visible-light state (Dark vs. Light), and H-Box compartment (Refuge, Corridor,
   Feeding Zone), plus Tier 1B harmonized downstream behavioral endpoints.
6. Summarizes pooled metrics separately for ``nov18_primary (n=5)``,
   ``all_sessions (n=6)``, and ``jun15_only (h_box_6)``.

Usage:
    python Spec2Track/benchmark/eval_hbox.py --hbox-dir h_box
"""

from __future__ import annotations

import argparse
import glob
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_vs_dlc import load_pose_csv, safe_pearson  # noqa: E402


COMPARTMENTS = ("refuge", "corridor", "feeding_zone")


# ---------------------------------------------------------------------------
# Helpers & Module Resolution
# ---------------------------------------------------------------------------

def _resolve_hbox_module(hbox_dir: Path):
    candidates = [
        hbox_dir / "track_hbox.py",
        BENCH_DIR.parent / "assays" / "mice" / "h_box" / "track_hbox.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("track_hbox_mod", str(path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(f"Could not find track_hbox.py in {[str(c) for c in candidates]}")


def _sanitize_json(obj: Any) -> Any:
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


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


def _discover_sessions(hbox_dir: Path) -> List[Path]:
    sessions = [
        p for p in hbox_dir.iterdir()
        if p.is_dir() and re.match(r"^h_box_\d+$", p.name)
    ]
    return sorted(sessions, key=_folder_sort_key)


def _contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for i, val in enumerate(mask):
        if val and not in_run:
            start = i
            in_run = True
        elif not val and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, len(mask) - 1))
    return runs


def _smooth_speed(x: np.ndarray, y: np.ndarray, fps: float) -> np.ndarray:
    n = len(x)
    speed = np.full(n, np.nan, dtype=np.float64)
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


def _cohen_kappa_and_f1(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]
) -> Tuple[float, float, float]:
    mask = np.isin(y_true, labels) & np.isin(y_pred, labels)
    if int(mask.sum()) == 0:
        return float("nan"), float("nan"), float("nan")
    a = y_true[mask]
    b = y_pred[mask]
    acc = float(np.mean(a == b))
    f1s: List[float] = []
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


def _infer_condition(name: str) -> str:
    if "_AD_" in name:
        return "AD"
    if "_FD_" in name:
        return "FD"
    return "unknown"


# ---------------------------------------------------------------------------
# Camera Shift & Exact 3D Unprojection
# ---------------------------------------------------------------------------

def _get_session_shift(
    th,
    session_dir: Path,
    video_path: Path,
    ref_bg_path: Path,
) -> Tuple[float, float, str]:
    """Load cached shift_xy if available, else estimate bg_dark in memory."""
    npz_list = sorted(glob.glob(str(session_dir / "_tracking_cache" / "*_detections.npz")))
    for npz_p in npz_list:
        z = np.load(npz_p)
        if "shift_xy" in z.files:
            sx, sy = z["shift_xy"].tolist()
            return float(sx), float(sy), "cached_npz"

    ref_bg = cv2.imread(str(ref_bg_path), cv2.IMREAD_GRAYSCALE)
    if ref_bg is None:
        raise FileNotFoundError(f"Could not read H-box reference background: {ref_bg_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.unique(np.linspace(0, max(0, n_frames - 1), min(240, max(1, n_frames)), dtype=int))
    dark_frames: List[np.ndarray] = []
    all_frames: List[np.ndarray] = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        light_on, *_ = th.classify_frame_light(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        all_frames.append(gray)
        if not light_on:
            dark_frames.append(gray)
    cap.release()

    use_stack = dark_frames if len(dark_frames) >= 20 else all_frames
    if len(use_stack) < 10:
        raise RuntimeError(f"Too few sampled frames to estimate shift for {session_dir.name}")
    bg_dark = np.percentile(np.stack(use_stack, axis=0), 90, axis=0).astype(np.float32)
    dx, dy, resp = th.estimate_camera_shift(bg_dark, ref_bg)
    return float(dx), float(dy), f"estimated(resp={resp:.2f})"


def unproject_hbox_pixels(
    px_x: np.ndarray,
    px_y: np.ndarray,
    like: np.ndarray,
    min_likelihood: float,
    cal,
    z_plane: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sub-pixel 3D ray intersection matching track_hbox.py lines 317-324."""
    n = len(px_x)
    wx = np.full(n, np.nan, dtype=np.float64)
    wy = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(px_x) & np.isfinite(px_y) & (like >= min_likelihood)
    if not np.any(ok):
        return wx, wy

    pts_uv = np.column_stack([px_x[ok], px_y[ok]]).reshape(-1, 1, 2).astype(np.float64)
    norm_xy = cv2.undistortPoints(pts_uv, cal.K, cal.dist).reshape(-1, 2)
    dirs_cam = np.concatenate([norm_xy, np.ones((len(norm_xy), 1), dtype=np.float64)], axis=1)
    dirs_w = (cal.R.T @ dirs_cam.T).T
    denom = dirs_w[:, 2]
    valid_ray = np.abs(denom) > 1e-9
    s = np.where(valid_ray, (z_plane - cal.cam_pos[2]) / np.where(valid_ray, denom, 1.0), np.nan)
    pts_w = cal.cam_pos[None, :] + s[:, None] * dirs_w
    good = valid_ray & np.isfinite(s) & (s > 0.0)
    wx_ok = np.where(good, pts_w[:, 0], np.nan)
    wy_ok = np.where(good, pts_w[:, 1], np.nan)
    wx[ok] = wx_ok
    wy[ok] = wy_ok
    return wx, wy


def _compute_px_per_cm(th, cal, z_plane: float) -> float:
    p0 = th.project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, np.array([[37.5, 10.0, z_plane]]))[0]
    px = th.project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, np.array([[47.5, 10.0, z_plane]]))[0]
    py = th.project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, np.array([[37.5, 15.0, z_plane]]))[0]
    return float(0.5 * (np.hypot(*(px - p0)) / 10.0 + np.hypot(*(py - p0)) / 5.0))


def _local_px_per_cm(
    th, cal, x_cm: float, y_cm: float, z_plane: float
) -> float:
    """Estimate local image scale (px/cm) around (x_cm, y_cm) at mouse height."""
    if not (math.isfinite(x_cm) and math.isfinite(y_cm)):
        return _compute_px_per_cm(th, cal, z_plane)
    xc = float(np.clip(x_cm, 1.0, 69.0))
    yc = float(np.clip(y_cm, 1.0, 19.0))
    pts = th.project_3d_points(
        cal.K,
        cal.dist,
        cal.rvec,
        cal.tvec,
        np.array([
            [xc - 1.0, yc, z_plane],
            [xc + 1.0, yc, z_plane],
            [xc, yc - 1.0, z_plane],
            [xc, yc + 1.0, z_plane],
        ]),
    )
    dx_px = float(np.hypot(*(pts[1] - pts[0]))) / 2.0
    dy_px = float(np.hypot(*(pts[3] - pts[2]))) / 2.0
    return 0.5 * (dx_px + dy_px)


def _extract_dlc_world(
    parts: Dict[str, pd.DataFrame],
    cal,
    min_likelihood: float,
    z_plane: float,
) -> Tuple[str, np.ndarray, np.ndarray, Dict[str, float]]:
    """Auto-detect Nov18 (8-kp Centroid) vs Jun15 (4-kp harmonized torso) in world cm."""
    def _unp(bp: str) -> Tuple[np.ndarray, np.ndarray]:
        bdf = parts[bp]
        return unproject_hbox_pixels(
            bdf["x"].to_numpy(float),
            bdf["y"].to_numpy(float),
            bdf["likelihood"].to_numpy(float),
            min_likelihood,
            cal,
            z_plane,
        )

    if "Centroid" in parts:
        cx, cy = _unp("Centroid")
        extra: Dict[str, float] = {}
        if "Nose" in parts:
            nx, _ = _unp("Nose")
            extra["nose_arr"] = nx  # placeholder only computed downstream if needed
        return "Nov18_8kp", cx, cy, {}

    if all(k in parts for k in ("bodypart1", "bodypart2", "bodypart3", "objectA")):
        nx, ny = _unp("bodypart1")   # nose
        lx, ly = _unp("bodypart2")   # left ear
        rx, ry = _unp("bodypart3")   # right ear
        tx, ty = _unp("objectA")     # tail base

        t_ok = np.isfinite(tx) & np.isfinite(ty)
        n_ok = np.isfinite(nx) & np.isfinite(ny)
        l_ok = np.isfinite(lx) & np.isfinite(ly)
        r_ok = np.isfinite(rx) & np.isfinite(ry)

        ex = np.where(l_ok & r_ok, 0.5 * (lx + rx), np.where(l_ok, lx, np.where(r_ok, rx, np.nan)))
        ey = np.where(l_ok & r_ok, 0.5 * (ly + ry), np.where(l_ok, ly, np.where(r_ok, ry, np.nan)))
        e_ok = l_ok | r_ok

        hx = np.where(n_ok & e_ok, 0.5 * (nx + ex), np.where(n_ok, nx, np.where(e_ok, ex, np.nan)))
        hy = np.where(n_ok & e_ok, 0.5 * (ny + ey), np.where(n_ok, ny, np.where(e_ok, ey, np.nan)))
        h_ok = n_ok | e_ok

        ok = t_ok & h_ok
        cx = np.where(ok, 0.5 * (tx + hx), np.nan)
        cy = np.where(ok, 0.5 * (ty + hy), np.nan)
        return "Jun15_4kp", cx, cy, {}

    raise KeyError(f"Unrecognized H-Box DLC schema with bodyparts {list(parts.keys())}")


# ---------------------------------------------------------------------------
# Metric Row Builders
# ---------------------------------------------------------------------------

def _pos_metric_row(
    session: str,
    condition: str,
    dlc_model: str,
    metric: str,
    unit: str,
    sx: np.ndarray,
    sy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    spec_visible_mask: np.ndarray,
    disagree_cm: float,
    subset_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    full_dist = np.where(
        np.isfinite(sx) & np.isfinite(sy) & np.isfinite(dx) & np.isfinite(dy),
        np.hypot(sx - dx, sy - dy),
        np.nan,
    )
    if subset_mask is not None:
        m_sub = np.asarray(subset_mask, dtype=bool)
        sx_u, sy_u = sx[m_sub], sy[m_sub]
        dx_u, dy_u = dx[m_sub], dy[m_sub]
        vis_u = spec_visible_mask[m_sub]
    else:
        sx_u, sy_u, dx_u, dy_u, vis_u = sx, sy, dx, dy, spec_visible_mask

    n = len(sx_u)
    sv = np.isfinite(sx_u) & np.isfinite(sy_u)
    dv = np.isfinite(dx_u) & np.isfinite(dy_u)
    bv = sv & dv
    dist = np.where(bv, np.hypot(sx_u - dx_u, sy_u - dy_u), np.nan)

    base: Dict[str, Any] = {
        "session": session,
        "condition": condition,
        "dlc_model": dlc_model,
        "metric": metric,
        "unit": unit,
        "n_frames": int(n),
        "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
        "spec_visible_pct": round(100.0 * float(vis_u.mean()), 2) if n else float("nan"),
        "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
        "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
        "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
        "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
    }
    if int(bv.sum()) >= 3:
        bx = float(np.nanmedian((sx_u - dx_u)[bv]))
        by = float(np.nanmedian((sy_u - dy_u)[bv]))
        bc = np.hypot((sx_u - dx_u)[bv] - bx, (sy_u - dy_u)[bv] - by)
        r_xy = float(np.nanmean([safe_pearson(sx_u, dx_u), safe_pearson(sy_u, dy_u)]))
        d_bv = dist[bv]
        base.update({
            "pearson_r": round(r_xy, 4) if np.isfinite(r_xy) else float("nan"),
            "bias_median": round(float(math.hypot(bx, by)), 4),
            "raw_rmse": round(float(np.sqrt(np.mean(d_bv ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(bc ** 2))), 4),
            "mae": round(float(np.mean(d_bv)), 4),
            "median_abs_err": round(float(np.median(d_bv)), 4),
            "p95_abs_err": round(float(np.percentile(d_bv, 95)), 4),
            "pct_gt_2cm": round(100.0 * float(np.mean(d_bv > 2.0)), 3),
            "pct_gt_5cm": round(100.0 * float(np.mean(d_bv > 5.0)), 3),
            "pct_gt_10cm": round(100.0 * float(np.mean(d_bv > 10.0)), 3),
            "n_disagree_frames": int(np.sum(d_bv > disagree_cm)),
        })
    else:
        base.update({
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
            "pct_gt_2cm": float("nan"),
            "pct_gt_5cm": float("nan"),
            "pct_gt_10cm": float("nan"),
            "n_disagree_frames": 0,
        })
    return base, full_dist


def _scalar_metric_row(
    session: str,
    condition: str,
    dlc_model: str,
    metric: str,
    unit: str,
    s_val: np.ndarray,
    d_val: np.ndarray,
    spec_visible_mask: np.ndarray,
) -> Dict[str, Any]:
    n = len(s_val)
    sv = np.isfinite(s_val)
    dv = np.isfinite(d_val)
    bv = sv & dv
    base: Dict[str, Any] = {
        "session": session,
        "condition": condition,
        "dlc_model": dlc_model,
        "metric": metric,
        "unit": unit,
        "n_frames": int(n),
        "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
        "spec_visible_pct": round(100.0 * float(spec_visible_mask.mean()), 2) if n else float("nan"),
        "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
        "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
        "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
        "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
    }
    if int(bv.sum()) >= 3:
        diff = s_val[bv] - d_val[bv]
        bmed = float(np.median(diff))
        dyn = diff - bmed
        abs_d = np.abs(diff)
        r_val = safe_pearson(s_val, d_val)
        base.update({
            "pearson_r": round(r_val, 4) if np.isfinite(r_val) else float("nan"),
            "bias_median": round(bmed, 4),
            "raw_rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(dyn ** 2))), 4),
            "mae": round(float(np.mean(abs_d)), 4),
            "median_abs_err": round(float(np.median(abs_d)), 4),
            "p95_abs_err": round(float(np.percentile(abs_d, 95)), 4),
            "pct_gt_2cm": float("nan"),
            "pct_gt_5cm": float("nan"),
            "pct_gt_10cm": float("nan"),
            "n_disagree_frames": int(np.sum(abs_d > 5.0)),
        })
    else:
        base.update({
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
            "pct_gt_2cm": float("nan"),
            "pct_gt_5cm": float("nan"),
            "pct_gt_10cm": float("nan"),
            "n_disagree_frames": 0,
        })
    return base


# ---------------------------------------------------------------------------
# Harmonized Behavioral Endpoints
# ---------------------------------------------------------------------------

def _zones_from_x(x_cm: np.ndarray, valid: np.ndarray, cor_x0: float, cor_x1: float) -> np.ndarray:
    z = np.full(len(x_cm), "", dtype="<U16")
    z[valid & (x_cm < cor_x0)] = "refuge"
    z[valid & (x_cm >= cor_x0) & (x_cm <= cor_x1)] = "corridor"
    z[valid & (x_cm > cor_x1)] = "feeding_zone"
    return z


def _count_zone_entries(zones: np.ndarray, target_zone: str, valid: np.ndarray, cond_mask: np.ndarray) -> int:
    sub = valid & cond_mask
    if not np.any(sub):
        return 0
    seq = (zones[sub] == target_zone)
    padded = np.concatenate([[False], seq, [False]])
    return int(np.sum((~padded[:-1]) & padded[1:]))


def _compute_hbox_endpoints(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    speed_cm_s: np.ndarray,
    light_on: np.ndarray,
    cor_x0: float,
    cor_x1: float,
) -> Dict[str, float]:
    valid = np.isfinite(x_cm) & np.isfinite(y_cm)
    zones = _zones_from_x(x_cm, valid, cor_x0, cor_x1)

    dark_m = ~light_on
    light_m = light_on
    all_m = np.ones(len(x_cm), dtype=bool)

    def _pct(z_name: str, c_mask: np.ndarray) -> float:
        den = int(np.sum(valid & c_mask))
        if den == 0:
            return float("nan")
        return round(100.0 * float(np.sum(valid & c_mask & (zones == z_name))) / den, 3)

    ref_dk, cor_dk, fz_dk = _pct("refuge", dark_m), _pct("corridor", dark_m), _pct("feeding_zone", dark_m)
    ref_lt, cor_lt, fz_lt = _pct("refuge", light_m), _pct("corridor", light_m), _pct("feeding_zone", light_m)

    fz_delta = round(fz_lt - fz_dk, 3) if (math.isfinite(fz_lt) and math.isfinite(fz_dk)) else float("nan")
    ref_delta = round(ref_lt - ref_dk, 3) if (math.isfinite(ref_lt) and math.isfinite(ref_dk)) else float("nan")

    sp_ok = np.isfinite(speed_cm_s)
    mean_sp = round(float(np.mean(speed_cm_s[sp_ok])), 3) if np.any(sp_ok) else float("nan")
    med_sp = round(float(np.median(speed_cm_s[sp_ok])), 3) if np.any(sp_ok) else float("nan")

    return {
        "valid_pct": round(100.0 * float(np.mean(valid)), 2),
        "refuge_dark_pct": ref_dk,
        "corridor_dark_pct": cor_dk,
        "feeding_zone_dark_pct": fz_dk,
        "refuge_light_pct": ref_lt,
        "corridor_light_pct": cor_lt,
        "feeding_zone_light_pct": fz_lt,
        "feeding_zone_delta_pct": fz_delta,
        "refuge_delta_pct": ref_delta,
        "refuge_all_pct": _pct("refuge", all_m),
        "corridor_all_pct": _pct("corridor", all_m),
        "feeding_zone_all_pct": _pct("feeding_zone", all_m),
        "feeding_zone_entries_all": _count_zone_entries(zones, "feeding_zone", valid, all_m),
        "feeding_zone_entries_dark": _count_zone_entries(zones, "feeding_zone", valid, dark_m),
        "feeding_zone_entries_light": _count_zone_entries(zones, "feeding_zone", valid, light_m),
        "mean_speed_cm_s": mean_sp,
        "median_speed_cm_s": med_sp,
    }


def _draw_hbox_overlay(img: np.ndarray, pt_px: Tuple[float, float], panel_label: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    tx, ty = pt_px
    if np.isfinite(tx) and np.isfinite(ty):
        cv2.circle(out, (int(round(tx)), int(round(ty))), 7, (255, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(
            out, "[No valid mouse]", (14, max(66, h // 2 - 14)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2, cv2.LINE_AA,
        )
    cv2.rectangle(out, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(out, panel_label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Overview Figure
# ---------------------------------------------------------------------------

def make_overview_plot(
    frame_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    ecdf_samples: Dict[str, np.ndarray],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=170)
    ax00, ax01, ax02 = axes[0]
    ax10, ax11, ax12 = axes[1]

    sessions = ep_df["session"].tolist()
    models = ep_df["dlc_model"].tolist()
    short_names = [f"{s}\n({'Nov18' if m.startswith('Nov18') else 'Jun15'})" for s, m in zip(sessions, models)]
    x_idx = np.arange(len(sessions))
    all_pos = frame_df[frame_df["metric"] == "mouse_pos_all_cm"].set_index("session").loc[sessions]

    # A. Per-session 2D discrepancy
    meds = all_pos["median_abs_err"].to_numpy(float)
    p95s = all_pos["p95_abs_err"].to_numpy(float)
    cols_a = ["#1b9e77" if m.startswith("Nov18") else "#e11d48" for m in models]
    ax00.bar(x_idx, meds, width=0.58, color=cols_a, alpha=0.88)
    ax00.scatter(x_idx, p95s, color="#111827", marker="D", s=28, zorder=4, label="95th pct (p95)")
    for i, (m, p) in enumerate(zip(meds, p95s)):
        if math.isfinite(m) and math.isfinite(p):
            ax00.plot([i, i], [m, p], color="#111827", lw=1.0, alpha=0.55, zorder=3)
    nov_meds = [m for m, mod in zip(meds, models) if mod.startswith("Nov18") and math.isfinite(m)]
    if nov_meds:
        nm = float(np.median(nov_meds))
        ax00.axhline(nm, color="#047857", ls="--", lw=1.3, label=f"Nov18 median = {nm:.2f} cm")
    from matplotlib.patches import Patch
    h00 = [
        Patch(facecolor="#1b9e77", label="Nov18 8kp (n=5)"),
        Patch(facecolor="#e11d48", label="Jun15 4kp (h_box_6)"),
    ] + ax00.get_legend_handles_labels()[0]
    ax00.legend(handles=h00, frameon=False, fontsize=7.8, loc="upper left")
    ax00.set_xticks(x_idx)
    ax00.set_xticklabels(short_names, fontsize=8)
    ax00.set_ylabel("2D Torso Discrepancy (cm)")
    ax00.set_title("A. Per-Session 2D Discrepancy (Median & p95)")

    # B. Coverage comparison
    spec_fin = all_pos["spec_valid_pct"].to_numpy(float)
    spec_vis = ep_df["spec_visible_pct"].to_numpy(float)
    dlc_val = ep_df["dlc_valid_pct"].to_numpy(float)
    w_b = 0.26
    ax01.bar(x_idx - w_b, spec_fin, width=w_b, color="#1b9e77", label="Spec2Track Active (100%)")
    ax01.bar(x_idx, spec_vis, width=w_b, color="#66c2a5", label="Spec2Track Visible")
    ax01.bar(x_idx + w_b, dlc_val, width=w_b, color="#d95f02", label="Raw DLC Valid (p >= 0.6)")
    ax01.set_ylim(0, 122)
    ax01.set_xticks(x_idx)
    ax01.set_xticklabels(short_names, fontsize=8)
    ax01.set_ylabel("Active-Frame Coverage (%)")
    ax01.set_title("B. Coverage Across All 6 Sessions")
    ax01.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=2)

    # C. Nov18 discrepancy by regime & zone
    nov_df = frame_df[frame_df["dlc_model"].str.startswith("Nov18")]
    regimes = [
        ("mouse_pos_all_cm", "All"),
        ("mouse_pos_visible_cm", "Visible"),
        ("mouse_pos_occluded_cm", "Occluded"),
        ("mouse_pos_dark_cm", "Dark"),
        ("mouse_pos_light_cm", "Light"),
        ("mouse_pos_refuge_cm", "Refuge"),
        ("mouse_pos_corridor_cm", "Corridor"),
        ("mouse_pos_feeding_zone_cm", "Feeding"),
    ]
    r_med, r_lo, r_hi = [], [], []
    for met, _ in regimes:
        vals = nov_df[nov_df["metric"] == met]["median_abs_err"].dropna().to_numpy(float)
        if len(vals):
            m = float(np.median(vals))
            r_med.append(m)
            r_lo.append(max(0.0, m - float(np.percentile(vals, 25))))
            r_hi.append(max(0.0, float(np.percentile(vals, 75)) - m))
        else:
            r_med.append(0.0)
            r_lo.append(0.0)
            r_hi.append(0.0)
    rx = np.arange(len(regimes))
    reg_cols = ["#1b9e77", "#2b8cbe", "#7570b3", "#374151", "#f59e0b", "#64748b", "#0891b2", "#16a34a"]
    ax02.bar(rx, r_med, width=0.58, yerr=[r_lo, r_hi], capsize=3.5, color=reg_cols, alpha=0.9)
    for i, (m, hi) in enumerate(zip(r_med, r_hi)):
        ax02.text(i, m + hi + 0.04, f"{m:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax02.set_ylim(0, max(1.5, max(m + h for m, h in zip(r_med, r_hi)) * 1.25))
    ax02.set_xticks(rx)
    ax02.set_xticklabels([r[1] for r in regimes], rotation=28, ha="right", fontsize=8)
    ax02.set_ylabel("Median 2D Discrepancy (cm)")
    ax02.set_title("C. Nov18 (n=5) Concordance by Regime & Zone")

    # D. Harmonized Refuge & Feeding-Zone Occupancy Scatter
    is_nov = ep_df["dlc_model"].str.startswith("Nov18").to_numpy()
    ax10.plot([0, 100], [0, 100], "--", color="#6b7280", lw=1.2, label="y = x")
    for z_col, z_lab, col in (
        ("feeding_zone_dark_pct", "Feeding (Dark)", "#1f78b4"),
        ("feeding_zone_light_pct", "Feeding (Light)", "#e66101"),
        ("refuge_dark_pct", "Refuge (Dark)", "#33a02c"),
        ("refuge_light_pct", "Refuge (Light)", "#6a3d9a"),
    ):
        sv = ep_df[f"spec_{z_col}"].to_numpy(float)
        dv = ep_df[f"dlc_{z_col}"].to_numpy(float)
        r_nov = safe_pearson(sv[is_nov], dv[is_nov])
        ax10.scatter(dv[is_nov], sv[is_nov], s=52, color=col, edgecolor="white", linewidth=0.7,
                     label=f"{z_lab} (Nov18 r={r_nov:.3f})")
        if np.any(~is_nov):
            ax10.scatter(dv[~is_nov], sv[~is_nov], s=58, facecolors="none", edgecolors=col,
                         marker="^", linewidth=1.6)
    ax10.set_xlim(-3, 103)
    ax10.set_ylim(-3, 103)
    ax10.set_xlabel("Raw DLC Zone Occupancy (%)")
    ax10.set_ylabel("Spec2Track Zone Occupancy (%)")
    ax10.set_title("D. Zone Occupancy Concordance (triangles = h_box_6 Jun15)")
    ax10.legend(frameon=False, fontsize=7.4, loc="upper left")

    # E. Frame-level 3-Zone Agreement (Accuracy % & Cohen's Kappa)
    z_acc = ep_df["zone_accuracy"].to_numpy(float) * 100.0
    z_kap = ep_df["zone_cohen_kappa"].to_numpy(float)
    w_e = 0.34
    ax11.bar(x_idx - w_e / 2, z_acc, width=w_e, color="#2563eb", alpha=0.88, label="Zone Accuracy (%)")
    ax11_r = ax11.twinx()
    ax11_r.bar(x_idx + w_e / 2, z_kap, width=w_e, color="#16a34a", alpha=0.82, label="Cohen's kappa")
    ax11.set_ylim(0, 118)
    ax11_r.set_ylim(0, 1.18)
    ax11.set_xticks(x_idx)
    ax11.set_xticklabels(short_names, fontsize=8)
    ax11.set_ylabel("3-Zone Accuracy (%)", color="#1d4ed8")
    ax11_r.set_ylabel("Cohen's kappa", color="#15803d")
    ax11.set_title("E. Frame-Level Compartment Classification Agreement")
    h1, l1 = ax11.get_legend_handles_labels()
    h2, l2 = ax11_r.get_legend_handles_labels()
    ax11.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.8, loc="upper center", ncol=2)

    # F. Empirical CDF of 2D discrepancy
    nov_pool = []
    for s_name, mod_name in zip(sessions, models):
        arr = ecdf_samples.get(s_name)
        if arr is None or len(arr) == 0:
            continue
        s_sort = np.sort(arr)
        y_q = np.linspace(0.0, 100.0, len(s_sort), endpoint=True)
        if mod_name.startswith("Nov18"):
            nov_pool.append(arr)
            ax12.plot(s_sort, y_q, color="#94a3b8", lw=0.95, alpha=0.7)
        else:
            ax12.plot(s_sort, y_q, color="#e11d48", ls="--", lw=1.6, label=f"{s_name} (Jun15 4kp)")
    if nov_pool:
        p_nov = np.sort(np.concatenate(nov_pool))
        y_p = np.linspace(0.0, 100.0, len(p_nov), endpoint=True)
        ax12.plot(p_nov, y_p, color="#0f766e", lw=2.3, label="Nov18 Pooled (n=5)")
        p50 = float(np.median(p_nov))
        p95 = float(np.percentile(p_nov, 95))
        pct_le2 = 100.0 * float(np.mean(p_nov <= 2.0))
        pct_le5 = 100.0 * float(np.mean(p_nov <= 5.0))
        ax12.axvline(2.0, color="#6b7280", ls=":", lw=1.0)
        ax12.text(
            0.96, 0.08,
            f"Nov18 Med = {p50:.2f} cm\np95 = {p95:.2f} cm\n<=2 cm: {pct_le2:.1f}%\n<=5 cm: {pct_le5:.1f}%",
            transform=ax12.transAxes, ha="right", va="bottom", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        )
    ax12.set_xlim(0.0, 8.0)
    ax12.set_ylim(0.0, 106.0)
    ax12.set_xlabel("2D Torso Discrepancy (cm)")
    ax12.set_ylabel("Cumulative Frames (%)")
    ax12.set_title("F. Empirical CDF of Frame-Level Discrepancy")
    ax12.legend(frameon=False, fontsize=7.8, loc="center right")

    fig.suptitle("H-Box Tier 1 Concordance: Spec2Track vs. Raw DeepLabCut (6 Sessions, 1.40M Active Frames)",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary Group Aggregator
# ---------------------------------------------------------------------------

def _summarize_group(frame_sub: pd.DataFrame, ep_sub: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_sessions": int(len(ep_sub)),
        "total_active_frames": int(ep_sub["n_active_frames"].sum()) if len(ep_sub) else 0,
        "metrics": {},
        "endpoint_concordance": {},
    }
    for met in frame_sub["metric"].unique():
        ms = frame_sub[frame_sub["metric"] == met]
        med_ser = ms["median_abs_err"].dropna()
        p95_ser = ms["p95_abs_err"].dropna()
        r_ser = ms["pearson_r"].dropna()
        out["metrics"][met] = {
            "unit": str(ms["unit"].iloc[0]),
            "n_sessions_valid": int(len(med_ser)),
            "median_of_session_medians": round(float(med_ser.median()), 4) if len(med_ser) else float("nan"),
            "iqr_of_session_medians": (
                [round(float(med_ser.quantile(0.25)), 4), round(float(med_ser.quantile(0.75)), 4)]
                if len(med_ser) else [float("nan"), float("nan")]
            ),
            "median_of_session_p95": round(float(p95_ser.median()), 4) if len(p95_ser) else float("nan"),
            "median_pearson_r": round(float(r_ser.median()), 4) if len(r_ser) else float("nan"),
            "mean_spec_valid_pct": round(float(ms["spec_valid_pct"].mean()), 2),
            "mean_spec_visible_pct": round(float(ms["spec_visible_pct"].mean()), 2),
            "mean_dlc_valid_pct": round(float(ms["dlc_valid_pct"].mean()), 2),
            "mean_spec_only_pct": round(float(ms["spec_only_pct"].mean()), 2),
            "median_pct_gt_2cm": round(float(ms["pct_gt_2cm"].dropna().median()), 3) if ms["pct_gt_2cm"].notna().any() else float("nan"),
            "median_pct_gt_5cm": round(float(ms["pct_gt_5cm"].dropna().median()), 3) if ms["pct_gt_5cm"].notna().any() else float("nan"),
        }

    for base_col in (
        "refuge_dark_pct",
        "feeding_zone_dark_pct",
        "refuge_light_pct",
        "feeding_zone_light_pct",
        "feeding_zone_delta_pct",
        "mean_speed_cm_s",
    ):
        s_arr = pd.to_numeric(ep_sub[f"spec_{base_col}"], errors="coerce").to_numpy(float)
        d_arr = pd.to_numeric(ep_sub[f"dlc_{base_col}"], errors="coerce").to_numpy(float)
        m = np.isfinite(s_arr) & np.isfinite(d_arr)
        out["endpoint_concordance"][base_col] = {
            "n_paired": int(m.sum()),
            "pearson_r": round(safe_pearson(s_arr, d_arr), 4) if int(m.sum()) >= 3 else float("nan"),
            "median_abs_diff": round(float(np.median(np.abs(s_arr[m] - d_arr[m]))), 4) if np.any(m) else float("nan"),
            "spec_median": round(float(np.median(s_arr[m])), 3) if np.any(m) else float("nan"),
            "dlc_median": round(float(np.median(d_arr[m])), 3) if np.any(m) else float("nan"),
        }
    if len(ep_sub):
        out["endpoint_concordance"]["zone_frame_agreement"] = {
            "median_accuracy": round(float(ep_sub["zone_accuracy"].median()), 4),
            "median_macro_f1": round(float(ep_sub["zone_macro_f1"].median()), 4),
            "median_kappa": round(float(ep_sub["zone_cohen_kappa"].median()), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    hbox_dir = args.hbox_dir.expanduser().resolve()
    out_dir = (args.out_dir if args.out_dir is not None else hbox_dir / "benchmark_results").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    th = _resolve_hbox_module(hbox_dir)
    ref_bg_path = hbox_dir / "hbox_reference_bg.png"
    sessions = _discover_sessions(hbox_dir)
    if not sessions:
        raise FileNotFoundError(f"No h_box_* session folders found in {hbox_dir}")

    rng = np.random.default_rng(args.seed)
    all_metric_rows: List[Dict[str, Any]] = []
    all_endpoint_rows: List[Dict[str, Any]] = []
    legacy_metric_rows: List[Dict[str, Any]] = []
    ecdf_samples: Dict[str, np.ndarray] = {}
    tier2_pool: List[Dict[str, Any]] = []
    tier3_pool: List[Dict[str, Any]] = []

    print(f"[HBox Tier1] Found {len(sessions)} sessions in {hbox_dir}")

    for sdir in sessions:
        sname = sdir.name
        tracked_csvs = [
            p for p in sdir.iterdir()
            if p.is_file() and not p.name.startswith("._") and p.name.endswith("_tracked.csv")
        ]
        dlc_csvs = [
            p for p in sdir.iterdir()
            if p.is_file() and not p.name.startswith("._") and "DLC" in p.name and p.suffix.lower() == ".csv"
        ]
        raw_vids = [
            p for p in sdir.iterdir()
            if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem and p.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}
        ]
        if len(tracked_csvs) != 1 or len(dlc_csvs) != 1 or not raw_vids:
            raise RuntimeError(f"Unexpected file layout in {sdir}: tracked={len(tracked_csvs)}, dlc={len(dlc_csvs)}, vid={len(raw_vids)}")

        spec_csv = tracked_csvs[0]
        dlc_csv = dlc_csvs[0]
        video_path = raw_vids[0]
        cond = _infer_condition(spec_csv.name)

        spec_df = pd.read_csv(spec_csv)
        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        if len(spec_df) != len(dlc_frames):
            raise RuntimeError(f"Frame count mismatch in {sname}: spec={len(spec_df)}, dlc={len(dlc_frames)}")

        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        cap.release()

        sx_px, sy_px, shift_src = _get_session_shift(th, sdir, video_path, ref_bg_path)
        cal = th.calibrate_camera(sx_px, sy_px)
        px_per_cm = _compute_px_per_cm(th, cal, th.MOUSE_CENTROID_Z_CM)

        dlc_model, dlc_x_all, dlc_y_all, _ = _extract_dlc_world(
            parts, cal, args.min_likelihood, th.MOUSE_CENTROID_Z_CM
        )

        # Restrict to active post-intro frames matching analyze_hbox.py
        state_all = spec_df["tracking_state"].astype(str).str.lower().str.strip().to_numpy()
        active_mask = state_all != "not_present"
        n_total = len(spec_df)
        n_not_present = int(np.sum(~active_mask))
        n_active = int(np.sum(active_mask))

        spec_x = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(dtype=np.float64)[active_mask]
        spec_y = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(dtype=np.float64)[active_mask]
        dlc_x = dlc_x_all[active_mask]
        dlc_y = dlc_y_all[active_mask]
        light_on = (spec_df["visible_light"].astype(str).str.upper().str.strip().to_numpy()[active_mask] == "ON")
        spec_visible = (state_all[active_mask] == "visible")
        spec_zone = spec_df["zone"].astype(str).str.lower().str.strip().to_numpy()[active_mask]

        subsets = [
            ("mouse_pos_all_cm", None),
            ("mouse_pos_visible_cm", spec_visible),
            ("mouse_pos_occluded_cm", ~spec_visible),
            ("mouse_pos_dark_cm", ~light_on),
            ("mouse_pos_light_cm", light_on),
            ("mouse_pos_refuge_cm", spec_zone == "refuge"),
            ("mouse_pos_corridor_cm", spec_zone == "corridor"),
            ("mouse_pos_feeding_zone_cm", spec_zone == "feeding_zone"),
        ]
        dist_all: Optional[np.ndarray] = None
        for met_name, m_sub in subsets:
            row, d_vec = _pos_metric_row(
                sname, cond, dlc_model, met_name, "cm",
                spec_x, spec_y, dlc_x, dlc_y,
                spec_visible, args.disagree_cm, subset_mask=m_sub,
            )
            all_metric_rows.append(row)
            if met_name == "mouse_pos_all_cm":
                dist_all = d_vec

        assert dist_all is not None
        valid_d = dist_all[np.isfinite(dist_all)]
        if len(valid_d) > 25000:
            ecdf_idx = np.linspace(0, len(valid_d) - 1, 25000, dtype=int)
            ecdf_samples[sname] = np.sort(valid_d)[ecdf_idx]
        else:
            ecdf_samples[sname] = np.sort(valid_d)

        spec_speed = _smooth_speed(spec_x, spec_y, fps)
        dlc_speed = _smooth_speed(dlc_x, dlc_y, fps)
        all_metric_rows.append(_scalar_metric_row(
            sname, cond, dlc_model, "speed_cm_s", "cm/s", spec_speed, dlc_speed, spec_visible
        ))

        # Harmonized downstream endpoints
        ep_spec = _compute_hbox_endpoints(spec_x, spec_y, spec_speed, light_on, th.COR_X0, th.COR_X1)
        ep_dlc = _compute_hbox_endpoints(dlc_x, dlc_y, dlc_speed, light_on, th.COR_X0, th.COR_X1)

        bv = np.isfinite(spec_x) & np.isfinite(spec_y) & np.isfinite(dlc_x) & np.isfinite(dlc_y)
        s_zones = _zones_from_x(spec_x, bv, th.COR_X0, th.COR_X1)
        d_zones = _zones_from_x(dlc_x, bv, th.COR_X0, th.COR_X1)
        z_acc, z_f1, z_kap = _cohen_kappa_and_f1(s_zones[bv], d_zones[bv], COMPARTMENTS)

        ep_row: Dict[str, Any] = {
            "session": sname,
            "condition": cond,
            "dlc_model": dlc_model,
            "shift_source": shift_src,
            "shift_x_px": round(sx_px, 3),
            "shift_y_px": round(sy_px, 3),
            "cal_rmse_px": round(float(cal.rmse_px), 4),
            "px_per_cm": round(px_per_cm, 4),
            "fps": round(fps, 3),
            "n_total_frames": int(n_total),
            "n_not_present_frames": int(n_not_present),
            "n_active_frames": int(n_active),
            "spec_visible_pct": round(100.0 * float(np.mean(spec_visible)), 2),
            "dlc_valid_pct": round(100.0 * float(np.mean(np.isfinite(dlc_x) & np.isfinite(dlc_y))), 2),
            "zone_accuracy": z_acc,
            "zone_macro_f1": z_f1,
            "zone_cohen_kappa": z_kap,
        }
        for k, v in ep_spec.items():
            ep_row[f"spec_{k}"] = v
        for k, v in ep_dlc.items():
            ep_row[f"dlc_{k}"] = v
        all_endpoint_rows.append(ep_row)

        if args.include_legacy:
            leg_dir = sdir / "dlc_legacy_jun15"
            if leg_dir.is_dir():
                leg_csvs = [p for p in leg_dir.iterdir() if p.is_file() and not p.name.startswith("._") and p.suffix.lower() == ".csv"]
                if leg_csvs:
                    _, l_frames, l_parts = load_pose_csv(leg_csvs[0])
                    if len(l_frames) == n_total:
                        l_mod, lx_all, ly_all, _ = _extract_dlc_world(
                            l_parts, cal, args.min_likelihood, th.MOUSE_CENTROID_Z_CM
                        )
                        l_row, _ = _pos_metric_row(
                            sname, cond, f"{l_mod}_legacy", "mouse_pos_all_cm", "cm",
                            spec_x, spec_y, lx_all[active_mask], ly_all[active_mask],
                            spec_visible, args.disagree_cm,
                        )
                        legacy_metric_rows.append(l_row)

        if args.save_per_frame:
            pf_path = out_dir / f"{sname}_frame_comparison.csv.gz"
            pd.DataFrame({
                "frame": spec_df["frame"].to_numpy(int)[active_mask],
                "visible_light": spec_df["visible_light"].astype(str).to_numpy()[active_mask],
                "tracking_state": state_all[active_mask],
                "spec_x_cm": np.round(spec_x, 3),
                "spec_y_cm": np.round(spec_y, 3),
                "dlc_x_cm": np.round(dlc_x, 3),
                "dlc_y_cm": np.round(dlc_y, 3),
                "err_2d_cm": np.round(dist_all, 3),
            }).to_csv(pf_path, index=False, compression="gzip")

        if args.tier2_per_video > 0 or args.tier3_per_video > 0:
            active_frames = spec_df["frame"].to_numpy(int)[active_mask]
            spec_px_all = th.project_3d_points(
                cal.K, cal.dist, cal.rvec, cal.tvec,
                np.column_stack([spec_x, spec_y, np.full(n_active, th.MOUSE_CENTROID_Z_CM)]),
            )
            dlc_px_all = np.full((n_active, 2), np.nan, dtype=np.float64)
            dok = np.isfinite(dlc_x) & np.isfinite(dlc_y)
            if np.any(dok):
                dlc_px_all[dok] = th.project_3d_points(
                    cal.K, cal.dist, cal.rvec, cal.tvec,
                    np.column_stack([dlc_x[dok], dlc_y[dok], np.full(int(dok.sum()), th.MOUSE_CENTROID_Z_CM)]),
                )

            if args.tier2_per_video > 0:
                strata = [
                    ("refuge_dark", spec_visible & (spec_zone == "refuge") & (~light_on)),
                    ("refuge_light", spec_visible & (spec_zone == "refuge") & light_on),
                    ("corridor", spec_visible & (spec_zone == "corridor")),
                    ("feeding_zone_dark", spec_visible & (spec_zone == "feeding_zone") & (~light_on)),
                    ("feeding_zone_light", spec_visible & (spec_zone == "feeding_zone") & light_on),
                ]
                min_gap_t2 = 300
                chosen: List[Tuple[str, int]] = []
                used_ai: List[int] = []
                permuted_pools = [
                    (st_name, rng.permutation(np.where(st_m)[0]).tolist())
                    for st_name, st_m in strata
                ]
                while len(chosen) < args.tier2_per_video:
                    progressed = False
                    for st_name, pool_list in permuted_pools:
                        if len(chosen) >= args.tier2_per_video:
                            break
                        while pool_list:
                            ai = int(pool_list.pop())
                            if all(abs(ai - p) >= min_gap_t2 for p in used_ai):
                                chosen.append((st_name, ai))
                                used_ai.append(ai)
                                progressed = True
                                break
                    if not progressed:
                        break
                if len(chosen) < args.tier2_per_video:
                    rem = rng.permutation(np.arange(n_active)).tolist()
                    for ai in rem:
                        ai = int(ai)
                        if all(abs(ai - p) >= min_gap_t2 for p in used_ai):
                            chosen.append(("fallback_active", ai))
                            used_ai.append(ai)
                            if len(chosen) >= args.tier2_per_video:
                                break
                active_time_s = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(float)[active_mask]
                active_state = state_all[active_mask]
                for st_name, ai in chosen[: args.tier2_per_video]:
                    loc_scale = _local_px_per_cm(th, cal, float(spec_x[ai]), float(spec_y[ai]), th.MOUSE_CENTROID_Z_CM)
                    tier2_pool.append({
                        "video_folder": sname,
                        "condition": cond,
                        "dlc_model": dlc_model,
                        "video_path": str(video_path),
                        "frame": int(active_frames[ai]),
                        "time_s": round(float(active_time_s[ai]), 4) if math.isfinite(active_time_s[ai]) else float("nan"),
                        "light_state": "ON" if bool(light_on[ai]) else "OFF",
                        "spec_zone": str(spec_zone[ai]),
                        "spec_tracking_state": str(active_state[ai]),
                        "stratum": st_name,
                        "px_per_cm": round(loc_scale, 4),
                        "spec_x_cm": round(float(spec_x[ai]), 3),
                        "spec_y_cm": round(float(spec_y[ai]), 3),
                        "dlc_x_cm": round(float(dlc_x[ai]), 3) if np.isfinite(dlc_x[ai]) else float("nan"),
                        "dlc_y_cm": round(float(dlc_y[ai]), 3) if np.isfinite(dlc_y[ai]) else float("nan"),
                        "spec_mouse_torso_px_x": round(float(spec_px_all[ai, 0]), 2),
                        "spec_mouse_torso_px_y": round(float(spec_px_all[ai, 1]), 2),
                        "dlc_mouse_torso_px_x": round(float(dlc_px_all[ai, 0]), 2) if np.isfinite(dlc_px_all[ai, 0]) else float("nan"),
                        "dlc_mouse_torso_px_y": round(float(dlc_px_all[ai, 1]), 2) if np.isfinite(dlc_px_all[ai, 1]) else float("nan"),
                    })

            if args.tier3_per_video > 0:
                min_gap_t3 = 300
                large_dis = np.where(np.isfinite(dist_all) & (dist_all > args.disagree_cm))[0]
                one_sided = np.where(np.isfinite(spec_x) & (~np.isfinite(dlc_x)))[0]
                n_half = math.ceil(args.tier3_per_video / 2)
                picked_ai: List[Tuple[str, int]] = []
                dis_order = rng.permutation(large_dis).tolist()
                drop_order = rng.permutation(one_sided).tolist()
                for ai in dis_order:
                    if sum(1 for t, _ in picked_ai if t == "large_disagree") >= n_half:
                        break
                    if all(abs(int(ai) - p[1]) >= min_gap_t3 for p in picked_ai):
                        picked_ai.append(("large_disagree", int(ai)))
                for ai in drop_order:
                    if len(picked_ai) >= args.tier3_per_video:
                        break
                    if all(abs(int(ai) - p[1]) >= min_gap_t3 for p in picked_ai):
                        picked_ai.append(("spec_only_dlc_dropout", int(ai)))
                for dtype, cand_order in (("large_disagree", dis_order), ("spec_only_dlc_dropout", drop_order)):
                    if len(picked_ai) >= args.tier3_per_video:
                        break
                    for ai in cand_order:
                        if all(abs(int(ai) - p[1]) >= min_gap_t3 for p in picked_ai):
                            picked_ai.append((dtype, int(ai)))
                            if len(picked_ai) >= args.tier3_per_video:
                                break
                for dtype, ai in picked_ai[: args.tier3_per_video]:
                    tier3_pool.append({
                        "video_folder": sname,
                        "condition": cond,
                        "dlc_model": dlc_model,
                        "video_path": str(video_path),
                        "frame": int(active_frames[ai]),
                        "disagreement_type": dtype,
                        "err_cm": round(float(dist_all[ai]), 3) if np.isfinite(dist_all[ai]) else float("nan"),
                        "spec_mouse_torso_px_x": round(float(spec_px_all[ai, 0]), 2),
                        "spec_mouse_torso_px_y": round(float(spec_px_all[ai, 1]), 2),
                        "dlc_mouse_torso_px_x": round(float(dlc_px_all[ai, 0]), 2) if np.isfinite(dlc_px_all[ai, 0]) else float("nan"),
                        "dlc_mouse_torso_px_y": round(float(dlc_px_all[ai, 1]), 2) if np.isfinite(dlc_px_all[ai, 1]) else float("nan"),
                    })

        m_all = [r for r in all_metric_rows if r["session"] == sname and r["metric"] == "mouse_pos_all_cm"][0]
        print(
            f"  {sname:7s} [{cond:7s} | {dlc_model:9s}] shift=({sx_px:+.1f},{sy_px:+.1f}) {shift_src} | "
            f"spec_vis={ep_row['spec_visible_pct']:5.1f}% dlc={ep_row['dlc_valid_pct']:5.1f}% | "
            f"med={m_all['median_abs_err']:.2f} cm, p95={m_all['p95_abs_err']:.2f} cm, "
            f"zone_kap={z_kap:.3f}"
        )

    frame_df = pd.DataFrame(all_metric_rows)
    ep_df = pd.DataFrame(all_endpoint_rows)
    frame_df.to_csv(out_dir / "tier1_hbox_frame_metrics.csv", index=False)
    ep_df.to_csv(out_dir / "tier1_hbox_downstream_endpoints.csv", index=False)
    if legacy_metric_rows:
        pd.DataFrame(legacy_metric_rows).to_csv(out_dir / "tier1_hbox_legacy_jun15_frame_metrics.csv", index=False)

    # Pooled summary JSON split explicitly across cohorts
    nov_mask_f = frame_df["dlc_model"] == "Nov18_8kp"
    nov_mask_e = ep_df["dlc_model"] == "Nov18_8kp"
    jun_mask_f = frame_df["dlc_model"] == "Jun15_4kp"
    jun_mask_e = ep_df["dlc_model"] == "Jun15_4kp"

    summary: Dict[str, Any] = {
        "assay": "h_box",
        "min_likelihood": float(args.min_likelihood),
        "disagree_cm": float(args.disagree_cm),
        "cohorts": {
            "nov18_primary": _summarize_group(frame_df[nov_mask_f], ep_df[nov_mask_e]),
            "all_sessions": _summarize_group(frame_df, ep_df),
            "jun15_only": _summarize_group(frame_df[jun_mask_f], ep_df[jun_mask_e]),
        },
        "per_session_quick": [],
    }
    pos_all_df = frame_df[frame_df["metric"] == "mouse_pos_all_cm"].set_index("session")
    for _, erow in ep_df.iterrows():
        sn = str(erow["session"])
        pr = pos_all_df.loc[sn]
        summary["per_session_quick"].append({
            "session": sn,
            "condition": erow["condition"],
            "dlc_model": erow["dlc_model"],
            "shift_xy_px": [erow["shift_x_px"], erow["shift_y_px"]],
            "n_active_frames": int(erow["n_active_frames"]),
            "spec_visible_pct": erow["spec_visible_pct"],
            "dlc_valid_pct": erow["dlc_valid_pct"],
            "median_abs_err_cm": pr["median_abs_err"],
            "p95_abs_err_cm": pr["p95_abs_err"],
            "pct_gt_5cm": pr["pct_gt_5cm"],
            "pearson_r": pr["pearson_r"],
            "zone_accuracy": erow["zone_accuracy"],
            "zone_cohen_kappa": erow["zone_cohen_kappa"],
        })

    (out_dir / "tier1_hbox_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    make_overview_plot(frame_df, ep_df, ecdf_samples, out_dir / "tier1_hbox_overview.png")

    # Optional blinded exports
    if args.tier2_per_video > 0 and tier2_pool:
        t2_dir = out_dir / "tier2_blinded"
        t2_img = t2_dir / "tier2_human_frames"
        t2_img.mkdir(parents=True, exist_ok=True)
        m2_rows, k2_rows = [], []
        caps: Dict[str, cv2.VideoCapture] = {}
        try:
            for i, pidx in enumerate(rng.permutation(len(tier2_pool)), start=1):
                rec = tier2_pool[int(pidx)]
                vp = rec["video_path"]
                if vp not in caps:
                    caps[vp] = cv2.VideoCapture(vp)
                cap = caps[vp]
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame"]))
                ok, img = cap.read()
                if not ok or img is None:
                    continue
                item_id = f"item_{i:04d}"
                rel = f"tier2_human_frames/{item_id}.png"
                cv2.imwrite(str(t2_dir / rel), img)
                m2_rows.append({"item_id": item_id, "image_file": rel})
                k2_rec = {k: v for k, v in rec.items() if k != "video_path"}
                k2_rows.append({"item_id": item_id, **k2_rec, "image_file": rel})
        finally:
            for cap in caps.values():
                cap.release()
        pd.DataFrame(m2_rows).to_csv(t2_dir / "tier2_blinded_manifest.csv", index=False)
        pd.DataFrame(k2_rows).to_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv", index=False)
        print(f"Exported {len(m2_rows)} Tier 2 blinded human frames to {t2_dir}")

    if args.tier3_per_video > 0 and tier3_pool:
        t3_dir = out_dir / "tier3_blinded"
        t3_img = t3_dir / "tier3_ab_pairs"
        t3_img.mkdir(parents=True, exist_ok=True)
        m3_rows, k3_rows = [], []
        caps = {}
        try:
            for i, pidx in enumerate(rng.permutation(len(tier3_pool)), start=1):
                rec = tier3_pool[int(pidx)]
                vp = rec["video_path"]
                if vp not in caps:
                    caps[vp] = cv2.VideoCapture(vp)
                cap = caps[vp]
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame"]))
                ok, img = cap.read()
                if not ok or img is None:
                    continue
                a_src, b_src = ("spec2track", "dlc_or_sleap") if int(rng.integers(0, 2)) == 0 else ("dlc_or_sleap", "spec2track")
                apfx = "spec" if a_src == "spec2track" else "dlc"
                bpfx = "spec" if b_src == "spec2track" else "dlc"
                pa = _draw_hbox_overlay(img, (rec[f"{apfx}_mouse_torso_px_x"], rec[f"{apfx}_mouse_torso_px_y"]), "Method A")
                pb = _draw_hbox_overlay(img, (rec[f"{bpfx}_mouse_torso_px_x"], rec[f"{bpfx}_mouse_torso_px_y"]), "Method B")
                sep = np.full((img.shape[0], 6, 3), 230, dtype=np.uint8)
                pair_id = f"pair_{i:04d}"
                rel = f"tier3_ab_pairs/{pair_id}.png"
                cv2.imwrite(str(t3_dir / rel), np.hstack([pa, sep, pb]))
                m3_rows.append({"pair_id": pair_id, "image_file": rel})
                k3_rec = {k: v for k, v in rec.items() if k != "video_path"}
                k3_rows.append({"pair_id": pair_id, **k3_rec, "A_is": a_src, "B_is": b_src})
        finally:
            for cap in caps.values():
                cap.release()
        pd.DataFrame(m3_rows).to_csv(t3_dir / "tier3_blinded_manifest.csv", index=False)
        pd.DataFrame(k3_rows).to_csv(t3_dir / "tier3_key_DO_NOT_OPEN.csv", index=False)
        print(f"Exported {len(m3_rows)} Tier 3 blinded A/B pairs to {t3_dir}")

    print(f"[HBox Tier1] Saved outputs to {out_dir}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Spec2Track H-Box Tier 1 Concordance Benchmark")
    ap.add_argument("--hbox-dir", type=Path, default=Path("h_box"), help="H-Box directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <hbox-dir>/benchmark_results)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Minimum DLC keypoint likelihood (default: 0.6)")
    ap.add_argument("--disagree-cm", type=float, default=5.0, help="Disagreement threshold in cm (default: 5.0)")
    ap.add_argument("--include-legacy", action="store_true", help="Also evaluate dlc_legacy_jun15 for h_box_1..5")
    ap.add_argument("--tier2-per-video", type=int, default=0, help="Optional blinded Tier 2 frames per video (default: 0)")
    ap.add_argument("--tier3-per-video", type=int, default=0, help="Optional blinded Tier 3 A/B pairs per video (default: 0)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for optional Tier 2/3 export")
    ap.add_argument("--save-per-frame", action="store_true", help="Write compressed per-frame .csv.gz files")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
