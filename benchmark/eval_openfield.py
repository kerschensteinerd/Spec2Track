#!/usr/bin/env python3
"""
Spec2Track Benchmark — Multi-Session Open-Field Suite (Tier 1 + Blinded Tier 2/3)
=================================================================================

Evaluates frozen Spec2Track ``OpenField_concatenated_tracked.csv`` outputs across
all ``open_field_*`` folders against raw uncorrected DeepLabCut outputs
(without treating DLC as ground truth).

For each session:
1. Reads ``dlc_metadata.json``, stitches the 6 cropped DLC CSV chunks, and adds
   the per-session ``dlc_crop_offset_xy`` to recover full ``640x480`` coordinates.
2. Fits each session's 3D pinhole + radial distortion arena calibration via
   ``track_openfield.sample_backgrounds`` + ``calibrate_arena``, and unprojects
   DLC keypoints onto ``Z = MOUSE_Z_CM = 1.5 cm``:
   - ``bodypart1`` = tail base
   - ``bodypart2`` = nose
   - ``bodypart3`` = left ear
   - ``objectA``   = right ear
   Constructs the harmonized DLC torso centroid in world cm from tail base
   and head anchor (nose + ear midpoint when available, else whichever is valid).
3. Computes Tier 1A frame-level spatial/kinematic concordance overall and
   stratified by tracking visibility and visible-light state (Dark vs. Light).
4. Computes Tier 1B harmonized downstream behavioral endpoints identically on
   both trajectories (light-cone occupancy in Dark vs. Light, avoidance delta,
   center occupancy, entries, mean speed, and binary zone agreement).
5. Optionally exports stratified Tier 2 blinded human frames and Tier 3 blinded
   ``Method A`` vs. ``Method B`` overlays when ``--tier2-per-video`` /
   ``--tier3-per-video`` > 0.

Usage:
    python Spec2Track/benchmark/eval_openfield.py --openfield-dir open_field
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_vs_dlc import load_pose_csv, safe_pearson  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Module Resolution
# ---------------------------------------------------------------------------

def _resolve_openfield_module(of_dir: Path):
    """Import track_openfield preferring workspace copy, falling back to Spec2Track."""
    candidates = [
        of_dir / "track_openfield.py",
        BENCH_DIR.parent / "assays" / "mice" / "open_field" / "track_openfield.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("track_openfield_mod", str(path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(f"Could not find track_openfield.py in {[str(c) for c in candidates]}")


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


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


def _discover_sessions(of_dir: Path) -> List[Path]:
    sessions = [
        p for p in of_dir.iterdir()
        if p.is_dir() and re.match(r"^open_field_\d+$", p.name) and (p / "dlc_metadata.json").is_file()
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
    """Compute instantaneous speed (cm/s) identically over contiguous finite runs."""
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
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[Any]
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


def _compute_px_per_cm(tof, params: np.ndarray, z_plane: float) -> float:
    p0 = tof.project_world_to_img(np.array([[25.0, 25.0]]), params, z_plane=z_plane)[0]
    px = tof.project_world_to_img(np.array([[35.0, 25.0]]), params, z_plane=z_plane)[0]
    py = tof.project_world_to_img(np.array([[25.0, 35.0]]), params, z_plane=z_plane)[0]
    return float(0.5 * (np.hypot(*(px - p0)) / 10.0 + np.hypot(*(py - p0)) / 10.0))


def _local_px_per_cm(
    tof, params: np.ndarray, x_cm: float, y_cm: float, z_plane: float
) -> float:
    """Estimate local image scale (px/cm) around (x_cm, y_cm) at mouse height."""
    if not (math.isfinite(x_cm) and math.isfinite(y_cm)):
        return _compute_px_per_cm(tof, params, z_plane)
    xc = float(np.clip(x_cm, 1.0, 49.0))
    yc = float(np.clip(y_cm, 1.0, 49.0))
    pts = tof.project_world_to_img(
        np.array([[xc - 1.0, yc], [xc + 1.0, yc], [xc, yc - 1.0], [xc, yc + 1.0]]),
        params,
        z_plane=z_plane,
    )
    dx_px = float(np.hypot(*(pts[1] - pts[0]))) / 2.0
    dy_px = float(np.hypot(*(pts[3] - pts[2]))) / 2.0
    return 0.5 * (dx_px + dy_px)


# ---------------------------------------------------------------------------
# Metric Row Builders
# ---------------------------------------------------------------------------

def _pos_metric_row(
    session: str,
    condition: str,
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
    metric: str,
    unit: str,
    s_val: np.ndarray,
    d_val: np.ndarray,
    spec_visible_mask: np.ndarray,
    subset_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if subset_mask is not None:
        m_sub = np.asarray(subset_mask, dtype=bool)
        su, du = s_val[m_sub], d_val[m_sub]
        vis_u = spec_visible_mask[m_sub]
    else:
        su, du, vis_u = s_val, d_val, spec_visible_mask

    n = len(su)
    sv = np.isfinite(su)
    dv = np.isfinite(du)
    bv = sv & dv
    base: Dict[str, Any] = {
        "session": session,
        "condition": condition,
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
        diff = su[bv] - du[bv]
        bmed = float(np.median(diff))
        dyn = diff - bmed
        abs_d = np.abs(diff)
        r_val = safe_pearson(su, du)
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
# DLC Stitching & Harmonized Endpoint Computation
# ---------------------------------------------------------------------------

def _load_stitched_dlc(session_dir: Path, meta: Dict[str, Any]) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    """Load cropped DLC chunk CSVs, concatenate, and shift to full pixel coords."""
    ox, oy = [float(v) for v in meta["dlc_crop_offset_xy"]]
    dlc_subdir = session_dir / str(meta.get("dlc_subdir", "dlc_cropped"))
    chunks = sorted(meta["chunks"], key=lambda c: int(c["chunk_index"]))
    accum: Dict[str, Dict[str, List[np.ndarray]]] = {}
    total_rows = 0

    for ch in chunks:
        csv_path = dlc_subdir / str(ch["dlc_csv"])
        _, frames, parts = load_pose_csv(csv_path)
        if len(frames) != int(ch["n_frames"]):
            raise RuntimeError(
                f"Chunk length mismatch in {csv_path}: got {len(frames)}, expected {ch['n_frames']}"
            )
        total_rows += len(frames)
        for bp, bdf in parts.items():
            d = accum.setdefault(bp, {"x": [], "y": [], "like": []})
            d["x"].append(bdf["x"].to_numpy(dtype=np.float64) + ox)
            d["y"].append(bdf["y"].to_numpy(dtype=np.float64) + oy)
            d["like"].append(bdf["likelihood"].to_numpy(dtype=np.float64))

    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for bp, d in accum.items():
        out[bp] = (
            np.concatenate(d["x"]),
            np.concatenate(d["y"]),
            np.concatenate(d["like"]),
        )
    return out, total_rows


def _unproject_keypoint(
    tof,
    params: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    like: np.ndarray,
    min_likelihood: float,
    z_plane: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(x_px)
    wx = np.full(n, np.nan, dtype=np.float64)
    wy = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(x_px) & np.isfinite(y_px) & (like >= min_likelihood)
    if np.any(ok):
        pts = np.column_stack([x_px[ok], y_px[ok]])
        w = tof.unproject_img_to_world(pts, params, z_plane=z_plane)
        wx[ok] = w[:, 0]
        wy[ok] = w[:, 1]
    return wx, wy


def _harmonized_torso_world(
    tail_xy: Tuple[np.ndarray, np.ndarray],
    nose_xy: Tuple[np.ndarray, np.ndarray],
    lear_xy: Tuple[np.ndarray, np.ndarray],
    rear_xy: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build harmonized world-cm torso centroid from tail base + head anchor."""
    tx, ty = tail_xy
    nx, ny = nose_xy
    lx, ly = lear_xy
    rx, ry = rear_xy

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

    torso_ok = t_ok & h_ok
    cx = np.where(torso_ok, 0.5 * (tx + hx), np.nan)
    cy = np.where(torso_ok, 0.5 * (ty + hy), np.nan)
    return cx, cy, e_ok


def _count_entries(mask_zone: np.ndarray, valid_mask: np.ndarray, cond_mask: np.ndarray) -> int:
    sub_v = valid_mask & cond_mask
    if not np.any(sub_v):
        return 0
    seq = mask_zone[sub_v].astype(bool)
    padded = np.concatenate([[False], seq, [False]])
    return int(np.sum((~padded[:-1]) & padded[1:]))


def _compute_endpoints_for_tracker(
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    speed_cm_s: np.ndarray,
    light_on: np.ndarray,
    spot_cx: float,
    spot_cy: float,
    spot_r: float,
) -> Dict[str, float]:
    valid = np.isfinite(x_cm) & np.isfinite(y_cm)
    in_cone = valid & (np.hypot(x_cm - spot_cx, y_cm - spot_cy) <= spot_r)
    in_center = valid & (x_cm >= 10.0) & (x_cm <= 40.0) & (y_cm >= 10.0) & (y_cm <= 40.0)

    def _pct(num_mask: np.ndarray, cond_mask: np.ndarray) -> float:
        den = int(np.sum(valid & cond_mask))
        if den == 0:
            return float("nan")
        return round(100.0 * float(np.sum(num_mask & cond_mask)) / den, 3)

    dark_m = ~light_on
    light_m = light_on
    all_m = np.ones(len(x_cm), dtype=bool)

    lc_dark = _pct(in_cone, dark_m)
    lc_light = _pct(in_cone, light_m)
    lc_delta = round(lc_light - lc_dark, 3) if (math.isfinite(lc_dark) and math.isfinite(lc_light)) else float("nan")

    sp_ok = np.isfinite(speed_cm_s)
    mean_sp = round(float(np.mean(speed_cm_s[sp_ok])), 3) if np.any(sp_ok) else float("nan")
    med_sp = round(float(np.median(speed_cm_s[sp_ok])), 3) if np.any(sp_ok) else float("nan")

    return {
        "valid_pct": round(100.0 * float(np.mean(valid)), 2),
        "light_cone_dark_pct": lc_dark,
        "light_cone_light_pct": lc_light,
        "light_cone_delta_pct": lc_delta,
        "light_cone_all_pct": _pct(in_cone, all_m),
        "center_occ_pct": _pct(in_center, all_m),
        "center_occ_dark_pct": _pct(in_center, dark_m),
        "center_occ_light_pct": _pct(in_center, light_m),
        "mean_speed_cm_s": mean_sp,
        "median_speed_cm_s": med_sp,
        "light_cone_entries_dark": _count_entries(in_cone, valid, dark_m),
        "light_cone_entries_light": _count_entries(in_cone, valid, light_m),
    }


# ---------------------------------------------------------------------------
# Optional Blinded Tier 2 / Tier 3 Packet Exporter
# ---------------------------------------------------------------------------

def _draw_openfield_overlay(
    img: np.ndarray,
    pt_px: Tuple[float, float],
    panel_label: str,
) -> np.ndarray:
    """Identically styled neutral overlay for Spec2Track or DLC (zero method hints)."""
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

    all_pos = frame_df[frame_df["metric"] == "mouse_pos_all_cm"].copy()
    sessions = ep_df["session"].tolist()
    short_names = [s.replace("open_field_", "OF_") for s in sessions]
    conds = ep_df["condition"].tolist()
    x_idx = np.arange(len(sessions))
    cond_col = {"AD": "#2b6cb0", "FD": "#d97706"}

    # A. Per-session 2D discrepancy (median bar + p95 marker)
    meds = all_pos.set_index("session").loc[sessions, "median_abs_err"].to_numpy(float)
    p95s = all_pos.set_index("session").loc[sessions, "p95_abs_err"].to_numpy(float)
    bar_cols = [cond_col.get(c, "#4a5568") for c in conds]
    ax00.bar(x_idx, meds, width=0.62, color=bar_cols, alpha=0.88, edgecolor="none")
    ax00.scatter(x_idx, p95s, color="#111827", marker="D", s=26, zorder=4, label="95th pct (p95)")
    for i, (m, p) in enumerate(zip(meds, p95s)):
        ax00.plot([i, i], [m, p], color="#111827", lw=1.0, alpha=0.55, zorder=3)
    pooled_med = float(np.nanmedian(meds))
    ax00.axhline(pooled_med, color="#047857", ls="--", lw=1.3, label=f"Pooled median = {pooled_med:.2f} cm")
    # Legend handles for AD / FD
    from matplotlib.patches import Patch
    handles00 = [
        Patch(facecolor=cond_col["AD"], label="AD (n=6)"),
        Patch(facecolor=cond_col["FD"], label="FD (n=5)"),
    ] + ax00.get_legend_handles_labels()[0]
    ax00.legend(handles=handles00, frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax00.set_xticks(x_idx)
    ax00.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
    ax00.set_ylabel("2D Torso Discrepancy (cm)")
    ax00.set_title("A. Per-Session 2D Discrepancy (Median & p95)")

    # B. Valid-frame coverage across sessions
    spec_fin = all_pos.set_index("session").loc[sessions, "spec_valid_pct"].to_numpy(float)
    spec_vis = ep_df["spec_visible_pct"].to_numpy(float)
    dlc_tor = ep_df["dlc_torso_valid_pct"].to_numpy(float)
    dlc_nose = ep_df["dlc_nose_valid_pct"].to_numpy(float)
    w_b = 0.25
    ax01.bar(x_idx - w_b, spec_fin, width=w_b, color="#1b9e77", label="Spec2Track Continuous (100%)")
    ax01.bar(x_idx, spec_vis, width=w_b, color="#66c2a5", label="Spec2Track Visible (non-occl.)")
    ax01.bar(x_idx + w_b, dlc_tor, width=w_b, color="#d95f02", label="Raw DLC Torso (p >= 0.6)")
    ax01.plot(x_idx, dlc_nose, "o--", color="#7570b3", ms=3.5, lw=1.0, label="Raw DLC Nose (p >= 0.6)")
    ax01.set_ylim(0, 124)
    ax01.set_xticks(x_idx)
    ax01.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
    ax01.set_ylabel("Frame Coverage (%)")
    ax01.set_title("B. Tracking Coverage Across All 11 Sessions")
    ax01.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)

    # C. Spatial discrepancy breakdown by regime
    regimes = [
        ("mouse_pos_all_cm", "All\nFrames"),
        ("mouse_pos_visible_cm", "Spec\nVisible"),
        ("mouse_pos_occluded_cm", "Spec\nOccluded"),
        ("mouse_pos_dark_cm", "Dark\n(OFF)"),
        ("mouse_pos_light_cm", "Light\n(ON)"),
    ]
    r_med, r_lo, r_hi = [], [], []
    for met, _ in regimes:
        vals = frame_df[frame_df["metric"] == met]["median_abs_err"].dropna().to_numpy(float)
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
    reg_cols = ["#1b9e77", "#2b8cbe", "#7570b3", "#374151", "#f59e0b"]
    ax02.bar(rx, r_med, width=0.56, yerr=[r_lo, r_hi], capsize=4, color=reg_cols, alpha=0.9)
    for i, (m, hi) in enumerate(zip(r_med, r_hi)):
        ax02.text(i, m + hi + 0.03, f"{m:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax02.set_ylim(0, max(1.0, max(m + h for m, h in zip(r_med, r_hi)) * 1.28))
    ax02.set_xticks(rx)
    ax02.set_xticklabels([r[1] for r in regimes], fontsize=8.5)
    ax02.set_ylabel("Median 2D Discrepancy (cm)")
    ax02.set_title("C. Concordance by Visibility & Light Regime")

    # D. Light-Cone Occupancy Concordance (Dark vs Light)
    s_dk = ep_df["spec_light_cone_dark_pct"].to_numpy(float)
    d_dk = ep_df["dlc_light_cone_dark_pct"].to_numpy(float)
    s_lt = ep_df["spec_light_cone_light_pct"].to_numpy(float)
    d_lt = ep_df["dlc_light_cone_light_pct"].to_numpy(float)
    lim_d = max(5.0, float(np.nanmax(np.concatenate([s_dk, d_dk, s_lt, d_lt]))) * 1.15)
    ax10.plot([0, lim_d], [0, lim_d], "--", color="#6b7280", lw=1.2, label="y = x")
    ax10.scatter(d_dk, s_dk, s=55, color="#1f78b4", edgecolor="white", linewidth=0.7, label=f"Dark (r={safe_pearson(s_dk, d_dk):.3f})")
    ax10.scatter(d_lt, s_lt, s=55, color="#e66101", edgecolor="white", linewidth=0.7, label=f"Light ON (r={safe_pearson(s_lt, d_lt):.3f})")
    ax10.set_xlim(0, lim_d)
    ax10.set_ylim(0, lim_d)
    ax10.set_xlabel("Raw DLC Light-Cone Occupancy (%)")
    ax10.set_ylabel("Spec2Track Light-Cone Occupancy (%)")
    ax10.set_title("D. Light-Cone Occupancy Concordance")
    ax10.legend(frameon=False, fontsize=8, loc="upper left")

    # E. Light-Cone Avoidance Delta (Light - Dark) & Mean Speed Concordance
    s_del = ep_df["spec_light_cone_delta_pct"].to_numpy(float)
    d_del = ep_df["dlc_light_cone_delta_pct"].to_numpy(float)
    lo_e = min(-5.0, float(np.nanmin(np.concatenate([s_del, d_del]))) * 1.15)
    hi_e = max(5.0, float(np.nanmax(np.concatenate([s_del, d_del]))) * 1.15)
    ax11.axhline(0.0, color="#d1d5db", lw=0.9)
    ax11.axvline(0.0, color="#d1d5db", lw=0.9)
    ax11.plot([lo_e, hi_e], [lo_e, hi_e], "--", color="#6b7280", lw=1.2)
    for c_name, col in cond_col.items():
        m_c = ep_df["condition"].to_numpy() == c_name
        if np.any(m_c):
            ax11.scatter(d_del[m_c], s_del[m_c], s=58, color=col, edgecolor="white", linewidth=0.7, label=c_name)
    r_del = safe_pearson(s_del, d_del)
    mad_del = float(np.nanmedian(np.abs(s_del - d_del)))
    ax11.text(
        0.04, 0.94,
        f"r = {r_del:.3f}\nMAD = {mad_del:.2f} pp",
        transform=ax11.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
    )
    ax11.set_xlim(lo_e, hi_e)
    ax11.set_ylim(lo_e, hi_e)
    ax11.set_xlabel("Raw DLC Avoidance Delta (Light - Dark, pp)")
    ax11.set_ylabel("Spec2Track Avoidance Delta (pp)")
    ax11.set_title("E. Light-Aversion Shift Concordance (Light - Dark)")
    ax11.legend(frameon=False, fontsize=8, loc="lower right")

    # F. Empirical CDF of 2D discrepancy across sessions + pooled
    pooled_errs = []
    for s_name in sessions:
        arr = ecdf_samples.get(s_name)
        if arr is None or len(arr) == 0:
            continue
        pooled_errs.append(arr)
        s_sort = np.sort(arr)
        y_q = np.linspace(0.0, 1.0, len(s_sort), endpoint=True)
        ax12.plot(s_sort, y_q * 100.0, color="#94a3b8", lw=0.9, alpha=0.65)
    if pooled_errs:
        p_all = np.sort(np.concatenate(pooled_errs))
        y_p = np.linspace(0.0, 100.0, len(p_all), endpoint=True)
        ax12.plot(p_all, y_p, color="#0f766e", lw=2.3, label="Pooled (11 sessions)")
        p50 = float(np.median(p_all))
        p95 = float(np.percentile(p_all, 95))
        pct_le2 = 100.0 * float(np.mean(p_all <= 2.0))
        pct_le5 = 100.0 * float(np.mean(p_all <= 5.0))
        ax12.axvline(2.0, color="#6b7280", ls=":", lw=1.0)
        ax12.text(
            0.96, 0.08,
            f"Med = {p50:.2f} cm\np95 = {p95:.2f} cm\n<=2 cm: {pct_le2:.1f}%\n<=5 cm: {pct_le5:.1f}%",
            transform=ax12.transAxes, ha="right", va="bottom", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        )
    ax12.set_xlim(0.0, 5.0)
    ax12.set_ylim(0.0, 108.0)
    ax12.set_xlabel("2D Torso Discrepancy (cm)")
    ax12.set_ylabel("Cumulative Frames (%)")
    ax12.set_title("F. Empirical CDF of Frame-Level Discrepancy")
    ax12.legend(frameon=False, fontsize=8, loc="center right")

    fig.suptitle("Open-Field Tier 1 Concordance: Spec2Track vs. Raw DeepLabCut (11 Sessions, 1.19M Frames)",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    of_dir = args.openfield_dir.expanduser().resolve()
    out_dir = (args.out_dir if args.out_dir is not None else of_dir / "benchmark_results").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tof = _resolve_openfield_module(of_dir)
    sessions = _discover_sessions(of_dir)
    if not sessions:
        raise FileNotFoundError(f"No open_field_* session folders with dlc_metadata.json in {of_dir}")

    rng = np.random.default_rng(args.seed)
    all_metric_rows: List[Dict[str, Any]] = []
    all_endpoint_rows: List[Dict[str, Any]] = []
    ecdf_samples: Dict[str, np.ndarray] = {}
    tier2_pool: List[Dict[str, Any]] = []
    tier3_pool: List[Dict[str, Any]] = []

    print(f"[OpenField Tier1] Found {len(sessions)} sessions in {of_dir}")

    for sdir in sessions:
        sname = sdir.name
        meta = json.loads((sdir / "dlc_metadata.json").read_text(encoding="utf-8"))
        cond = str(meta.get("condition", "unknown"))
        video_path = sdir / str(meta.get("video_file", "OpenField_concatenated.mp4"))
        spec_csv = sdir / "OpenField_concatenated_tracked.csv"
        if not video_path.is_file() or not spec_csv.is_file():
            raise FileNotFoundError(f"Missing video or tracked CSV in {sdir}")

        spec_df = pd.read_csv(spec_csv)
        dlc_parts, n_dlc = _load_stitched_dlc(sdir, meta)
        n_spec = len(spec_df)
        if n_spec != n_dlc:
            raise RuntimeError(f"Frame count mismatch in {sname}: spec={n_spec}, dlc={n_dlc}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(meta.get("video_fps", 15.0))
        cap.release()
        if n_frames_vid != n_spec:
            raise RuntimeError(f"Video frame count mismatch in {sname}: vid={n_frames_vid}, spec={n_spec}")

        bg_dark, bg_light, *_ = tof.sample_backgrounds(
            video_path, n_frames_vid, width, height, n_samples=args.bg_samples
        )
        cal = tof.calibrate_arena(bg_dark, bg_light)
        px_per_cm = _compute_px_per_cm(tof, cal.params, tof.MOUSE_Z_CM)

        # Unproject DLC bodyparts to Z = MOUSE_Z_CM = 1.5 cm
        bp_map = {}
        for bp_name in ("bodypart1", "bodypart2", "bodypart3", "objectA"):
            if bp_name not in dlc_parts:
                raise KeyError(f"Missing DLC bodypart '{bp_name}' in {sname} (found {list(dlc_parts.keys())})")
            px_x, px_y, like = dlc_parts[bp_name]
            wx, wy = _unproject_keypoint(tof, cal.params, px_x, px_y, like, args.min_likelihood, tof.MOUSE_Z_CM)
            bp_map[bp_name] = (wx, wy, like)

        tail_xy = bp_map["bodypart1"][:2]
        nose_xy = bp_map["bodypart2"][:2]
        lear_xy = bp_map["bodypart3"][:2]
        rear_xy = bp_map["objectA"][:2]
        dlc_x, dlc_y, ear_any_ok = _harmonized_torso_world(tail_xy, nose_xy, lear_xy, rear_xy)

        spec_x = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(dtype=np.float64)
        spec_y = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(dtype=np.float64)
        light_on = (spec_df["visible_light"].astype(str).str.upper().str.strip() == "ON").to_numpy()
        spec_visible = (spec_df["tracking_state"].astype(str).str.lower().str.strip() == "visible").to_numpy()

        # Frame-level 2D metrics across regimes
        subsets = [
            ("mouse_pos_all_cm", None),
            ("mouse_pos_visible_cm", spec_visible),
            ("mouse_pos_occluded_cm", ~spec_visible),
            ("mouse_pos_dark_cm", ~light_on),
            ("mouse_pos_light_cm", light_on),
        ]
        dist_all: Optional[np.ndarray] = None
        for met_name, m_sub in subsets:
            row, d_vec = _pos_metric_row(
                sname, cond, met_name, "cm",
                spec_x, spec_y, dlc_x, dlc_y,
                spec_visible, args.disagree_cm, subset_mask=m_sub,
            )
            all_metric_rows.append(row)
            if met_name == "mouse_pos_all_cm":
                dist_all = d_vec

        assert dist_all is not None
        valid_d = dist_all[np.isfinite(dist_all)]
        if len(valid_d) > 20000:
            ecdf_idx = np.linspace(0, len(valid_d) - 1, 20000, dtype=int)
            ecdf_samples[sname] = np.sort(valid_d)[ecdf_idx]
        else:
            ecdf_samples[sname] = np.sort(valid_d)

        # Scalar metrics: spotlight distance & smoothed speed
        spec_dspot = np.where(
            np.isfinite(spec_x) & np.isfinite(spec_y),
            np.hypot(spec_x - cal.spot_cx_cm, spec_y - cal.spot_cy_cm),
            np.nan,
        )
        dlc_dspot = np.where(
            np.isfinite(dlc_x) & np.isfinite(dlc_y),
            np.hypot(dlc_x - cal.spot_cx_cm, dlc_y - cal.spot_cy_cm),
            np.nan,
        )
        all_metric_rows.append(_scalar_metric_row(
            sname, cond, "dist_spotlight_cm", "cm", spec_dspot, dlc_dspot, spec_visible
        ))

        spec_speed = _smooth_speed(spec_x, spec_y, fps)
        dlc_speed = _smooth_speed(dlc_x, dlc_y, fps)
        all_metric_rows.append(_scalar_metric_row(
            sname, cond, "speed_cm_s", "cm/s", spec_speed, dlc_speed, spec_visible
        ))

        # Harmonized downstream endpoints
        ep_spec = _compute_endpoints_for_tracker(
            spec_x, spec_y, spec_speed, light_on, cal.spot_cx_cm, cal.spot_cy_cm, cal.spot_r_cm
        )
        ep_dlc = _compute_endpoints_for_tracker(
            dlc_x, dlc_y, dlc_speed, light_on, cal.spot_cx_cm, cal.spot_cy_cm, cal.spot_r_cm
        )

        # Frame-level binary spotlight & center agreement where both valid
        bv = np.isfinite(spec_x) & np.isfinite(spec_y) & np.isfinite(dlc_x) & np.isfinite(dlc_y)
        s_cone = (np.hypot(spec_x - cal.spot_cx_cm, spec_y - cal.spot_cy_cm) <= cal.spot_r_cm)[bv]
        d_cone = (np.hypot(dlc_x - cal.spot_cx_cm, dlc_y - cal.spot_cy_cm) <= cal.spot_r_cm)[bv]
        cone_acc, cone_f1, cone_kap = _cohen_kappa_and_f1(s_cone, d_cone, [False, True])

        s_cent = ((spec_x >= 10.0) & (spec_x <= 40.0) & (spec_y >= 10.0) & (spec_y <= 40.0))[bv]
        d_cent = ((dlc_x >= 10.0) & (dlc_x <= 40.0) & (dlc_y >= 10.0) & (dlc_y <= 40.0))[bv]
        cent_acc, _, cent_kap = _cohen_kappa_and_f1(s_cent, d_cent, [False, True])

        ep_row: Dict[str, Any] = {
            "session": sname,
            "condition": cond,
            "n_frames": int(n_spec),
            "fps": round(fps, 3),
            "cal_rmse_px": round(float(cal.rmse_px), 4),
            "px_per_cm": round(px_per_cm, 4),
            "spot_cx_cm": round(float(cal.spot_cx_cm), 3),
            "spot_cy_cm": round(float(cal.spot_cy_cm), 3),
            "spot_r_cm": round(float(cal.spot_r_cm), 3),
            "spec_visible_pct": round(100.0 * float(np.mean(spec_visible)), 2),
            "dlc_torso_valid_pct": round(100.0 * float(np.mean(np.isfinite(dlc_x) & np.isfinite(dlc_y))), 2),
            "dlc_tail_valid_pct": round(100.0 * float(np.mean(np.isfinite(tail_xy[0]))), 2),
            "dlc_nose_valid_pct": round(100.0 * float(np.mean(np.isfinite(nose_xy[0]))), 2),
            "dlc_ear_any_valid_pct": round(100.0 * float(np.mean(ear_any_ok)), 2),
            "in_light_cone_accuracy": cone_acc,
            "in_light_cone_macro_f1": cone_f1,
            "in_light_cone_kappa": cone_kap,
            "in_center_accuracy": cent_acc,
            "in_center_kappa": cent_kap,
        }
        for k, v in ep_spec.items():
            ep_row[f"spec_{k}"] = v
        for k, v in ep_dlc.items():
            ep_row[f"dlc_{k}"] = v
        all_endpoint_rows.append(ep_row)

        if args.save_per_frame:
            pf_path = out_dir / f"{sname}_frame_comparison.csv.gz"
            pd.DataFrame({
                "frame": spec_df["frame"].to_numpy(int),
                "visible_light": spec_df["visible_light"].astype(str).to_numpy(),
                "tracking_state": spec_df["tracking_state"].astype(str).to_numpy(),
                "spec_x_cm": np.round(spec_x, 3),
                "spec_y_cm": np.round(spec_y, 3),
                "dlc_x_cm": np.round(dlc_x, 3),
                "dlc_y_cm": np.round(dlc_y, 3),
                "err_2d_cm": np.round(dist_all, 3),
            }).to_csv(pf_path, index=False, compression="gzip")

        # Optional Tier 2/3 candidate pools
        if args.tier2_per_video > 0 or args.tier3_per_video > 0:
            dlc_px_pts = np.column_stack([dlc_x, dlc_y])
            dlc_ok_w = np.isfinite(dlc_x) & np.isfinite(dlc_y)
            dlc_px = np.full((n_spec, 2), np.nan, dtype=np.float64)
            if np.any(dlc_ok_w):
                dlc_px[dlc_ok_w] = tof.project_world_to_img(dlc_px_pts[dlc_ok_w], cal.params, z_plane=tof.MOUSE_Z_CM)
            spec_px = tof.project_world_to_img(np.column_stack([spec_x, spec_y]), cal.params, z_plane=tof.MOUSE_Z_CM)

            if args.tier2_per_video > 0:
                frame_idx_arr = spec_df["frame"].to_numpy(int)
                post_boot = frame_idx_arr >= 15
                in_cone = np.hypot(spec_x - cal.spot_cx_cm, spec_y - cal.spot_cy_cm) <= cal.spot_r_cm
                near_wall = (spec_x < 6.0) | (spec_x > 44.0) | (spec_y < 6.0) | (spec_y > 44.0)
                strata = [
                    ("dark_outside_cone", post_boot & (~light_on) & (~in_cone) & spec_visible),
                    ("dark_in_cone", post_boot & (~light_on) & in_cone & spec_visible),
                    ("light_outside_cone", post_boot & light_on & (~in_cone) & spec_visible),
                    ("light_in_cone", post_boot & light_on & in_cone & spec_visible),
                    ("wall_corner_or_dlc_drop", post_boot & spec_visible & (near_wall | (~dlc_ok_w))),
                ]
                min_gap_t2 = 150
                chosen_t2: List[Tuple[str, int]] = []
                used_fi: List[int] = []
                permuted_pools = [
                    (st_name, rng.permutation(np.where(st_mask)[0]).tolist())
                    for st_name, st_mask in strata
                ]
                while len(chosen_t2) < args.tier2_per_video:
                    progressed = False
                    for st_name, pool_list in permuted_pools:
                        if len(chosen_t2) >= args.tier2_per_video:
                            break
                        while pool_list:
                            fi = int(pool_list.pop())
                            if all(abs(fi - p) >= min_gap_t2 for p in used_fi):
                                chosen_t2.append((st_name, fi))
                                used_fi.append(fi)
                                progressed = True
                                break
                    if not progressed:
                        break
                if len(chosen_t2) < args.tier2_per_video:
                    rem = rng.permutation(np.where(post_boot)[0]).tolist()
                    for fi in rem:
                        fi = int(fi)
                        if all(abs(fi - p) >= min_gap_t2 for p in used_fi):
                            chosen_t2.append(("fallback_post_boot", fi))
                            used_fi.append(fi)
                            if len(chosen_t2) >= args.tier2_per_video:
                                break
                time_s_arr = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(float)
                state_str_arr = spec_df["tracking_state"].astype(str).to_numpy()
                for st_name, fi in chosen_t2[: args.tier2_per_video]:
                    loc_scale = _local_px_per_cm(tof, cal.params, float(spec_x[fi]), float(spec_y[fi]), tof.MOUSE_Z_CM)
                    tier2_pool.append({
                        "video_folder": sname,
                        "condition": cond,
                        "video_path": str(video_path),
                        "frame": int(fi),
                        "time_s": round(float(time_s_arr[fi]), 4) if math.isfinite(time_s_arr[fi]) else float("nan"),
                        "light_state": "ON" if bool(light_on[fi]) else "OFF",
                        "spec_tracking_state": str(state_str_arr[fi]),
                        "in_light_cone": bool(in_cone[fi]),
                        "stratum": st_name,
                        "px_per_cm": round(loc_scale, 4),
                        "spec_x_cm": round(float(spec_x[fi]), 3),
                        "spec_y_cm": round(float(spec_y[fi]), 3),
                        "dlc_x_cm": round(float(dlc_x[fi]), 3) if np.isfinite(dlc_x[fi]) else float("nan"),
                        "dlc_y_cm": round(float(dlc_y[fi]), 3) if np.isfinite(dlc_y[fi]) else float("nan"),
                        "spec_mouse_torso_px_x": round(float(spec_px[fi, 0]), 2),
                        "spec_mouse_torso_px_y": round(float(spec_px[fi, 1]), 2),
                        "dlc_mouse_torso_px_x": round(float(dlc_px[fi, 0]), 2) if np.isfinite(dlc_px[fi, 0]) else float("nan"),
                        "dlc_mouse_torso_px_y": round(float(dlc_px[fi, 1]), 2) if np.isfinite(dlc_px[fi, 1]) else float("nan"),
                    })

            if args.tier3_per_video > 0:
                min_gap_t3 = 150
                large_dis = np.where(np.isfinite(dist_all) & (dist_all > args.disagree_cm))[0]
                one_sided = np.where(np.isfinite(spec_x) & (~np.isfinite(dlc_x)))[0]
                n_half = math.ceil(args.tier3_per_video / 2)
                picked_t3: List[Tuple[str, int]] = []
                # Take up to half from large_disagree, then fill from spec_only_dlc_dropout, then top up
                dis_order = rng.permutation(large_dis).tolist()
                drop_order = rng.permutation(one_sided).tolist()
                for fi in dis_order:
                    if sum(1 for t, _ in picked_t3 if t == "large_disagree") >= n_half:
                        break
                    if all(abs(int(fi) - p[1]) >= min_gap_t3 for p in picked_t3):
                        picked_t3.append(("large_disagree", int(fi)))
                for fi in drop_order:
                    if len(picked_t3) >= args.tier3_per_video:
                        break
                    if all(abs(int(fi) - p[1]) >= min_gap_t3 for p in picked_t3):
                        picked_t3.append(("spec_only_dlc_dropout", int(fi)))
                for dtype, cand_order in (("large_disagree", dis_order), ("spec_only_dlc_dropout", drop_order)):
                    if len(picked_t3) >= args.tier3_per_video:
                        break
                    for fi in cand_order:
                        if all(abs(int(fi) - p[1]) >= min_gap_t3 for p in picked_t3):
                            picked_t3.append((dtype, int(fi)))
                            if len(picked_t3) >= args.tier3_per_video:
                                break
                for dtype, fi in picked_t3[: args.tier3_per_video]:
                    tier3_pool.append({
                        "video_folder": sname,
                        "condition": cond,
                        "video_path": str(video_path),
                        "frame": int(fi),
                        "disagreement_type": dtype,
                        "err_cm": round(float(dist_all[fi]), 3) if np.isfinite(dist_all[fi]) else float("nan"),
                        "spec_mouse_torso_px_x": round(float(spec_px[fi, 0]), 2),
                        "spec_mouse_torso_px_y": round(float(spec_px[fi, 1]), 2),
                        "dlc_mouse_torso_px_x": round(float(dlc_px[fi, 0]), 2) if np.isfinite(dlc_px[fi, 0]) else float("nan"),
                        "dlc_mouse_torso_px_y": round(float(dlc_px[fi, 1]), 2) if np.isfinite(dlc_px[fi, 1]) else float("nan"),
                    })

        m_all = [r for r in all_metric_rows if r["session"] == sname and r["metric"] == "mouse_pos_all_cm"][0]
        print(
            f"  {sname:13s} [{cond}] | spec_vis={ep_row['spec_visible_pct']:5.1f}% "
            f"dlc_torso={ep_row['dlc_torso_valid_pct']:5.1f}% | "
            f"med={m_all['median_abs_err']:.2f} cm, p95={m_all['p95_abs_err']:.2f} cm, "
            f">5cm={m_all['pct_gt_5cm']:.2f}%, r={m_all['pearson_r']:.4f}"
        )

    frame_df = pd.DataFrame(all_metric_rows)
    ep_df = pd.DataFrame(all_endpoint_rows)
    frame_df.to_csv(out_dir / "tier1_openfield_frame_metrics.csv", index=False)
    ep_df.to_csv(out_dir / "tier1_openfield_downstream_endpoints.csv", index=False)

    # Pooled summary JSON
    summary: Dict[str, Any] = {
        "assay": "open_field",
        "n_sessions": int(len(ep_df)),
        "total_frames": int(ep_df["n_frames"].sum()),
        "min_likelihood": float(args.min_likelihood),
        "disagree_cm": float(args.disagree_cm),
        "dlc_torso_definition": "0.5 * (tail_base[bodypart1] + head_anchor(nose[bodypart2], ears[bodypart3/objectA])) in undistorted world cm at Z=1.5 cm",
        "groups": {},
        "endpoint_concordance": {},
        "per_session_quick": [],
    }
    group_defs: List[Tuple[str, pd.DataFrame]] = [("all", frame_df)]
    for cond in sorted(frame_df["condition"].unique()):
        group_defs.append((f"condition_{cond}", frame_df[frame_df["condition"] == cond]))

    for gname, sub in group_defs:
        gmetrics: Dict[str, Any] = {}
        for met in sub["metric"].unique():
            ms = sub[sub["metric"] == met]
            med_ser = ms["median_abs_err"].dropna()
            p95_ser = ms["p95_abs_err"].dropna()
            r_ser = ms["pearson_r"].dropna()
            gmetrics[met] = {
                "unit": str(ms["unit"].iloc[0]),
                "n_sessions": int(len(med_ser)),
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
        summary["groups"][gname] = gmetrics

    for base_col in (
        "light_cone_dark_pct",
        "light_cone_light_pct",
        "light_cone_delta_pct",
        "center_occ_pct",
        "mean_speed_cm_s",
    ):
        s_arr = pd.to_numeric(ep_df[f"spec_{base_col}"], errors="coerce").to_numpy(float)
        d_arr = pd.to_numeric(ep_df[f"dlc_{base_col}"], errors="coerce").to_numpy(float)
        m = np.isfinite(s_arr) & np.isfinite(d_arr)
        summary["endpoint_concordance"][base_col] = {
            "n_paired": int(m.sum()),
            "pearson_r": round(safe_pearson(s_arr, d_arr), 4) if int(m.sum()) >= 3 else float("nan"),
            "median_abs_diff": round(float(np.median(np.abs(s_arr[m] - d_arr[m]))), 4) if np.any(m) else float("nan"),
            "spec_median": round(float(np.median(s_arr[m])), 3) if np.any(m) else float("nan"),
            "dlc_median": round(float(np.median(d_arr[m])), 3) if np.any(m) else float("nan"),
        }
    summary["endpoint_concordance"]["in_light_cone_frame_agreement"] = {
        "median_accuracy": round(float(ep_df["in_light_cone_accuracy"].median()), 4),
        "median_macro_f1": round(float(ep_df["in_light_cone_macro_f1"].median()), 4),
        "median_kappa": round(float(ep_df["in_light_cone_kappa"].median()), 4),
    }

    pos_all_df = frame_df[frame_df["metric"] == "mouse_pos_all_cm"].set_index("session")
    for _, erow in ep_df.iterrows():
        sn = str(erow["session"])
        pr = pos_all_df.loc[sn]
        summary["per_session_quick"].append({
            "session": sn,
            "condition": erow["condition"],
            "cal_rmse_px": erow["cal_rmse_px"],
            "spec_visible_pct": erow["spec_visible_pct"],
            "dlc_torso_valid_pct": erow["dlc_torso_valid_pct"],
            "median_abs_err_cm": pr["median_abs_err"],
            "p95_abs_err_cm": pr["p95_abs_err"],
            "pct_gt_5cm": pr["pct_gt_5cm"],
            "pearson_r": pr["pearson_r"],
        })

    (out_dir / "tier1_openfield_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    make_overview_plot(frame_df, ep_df, ecdf_samples, out_dir / "tier1_openfield_overview.png")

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
                pa = _draw_openfield_overlay(img, (rec[f"{apfx}_mouse_torso_px_x"], rec[f"{apfx}_mouse_torso_px_y"]), "Method A")
                pb = _draw_openfield_overlay(img, (rec[f"{bpfx}_mouse_torso_px_x"], rec[f"{bpfx}_mouse_torso_px_y"]), "Method B")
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

    print(f"[OpenField Tier1] Saved outputs to {out_dir}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Spec2Track Open-Field Tier 1 Concordance Benchmark")
    ap.add_argument("--openfield-dir", type=Path, default=Path("open_field"), help="Open-field directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <openfield-dir>/benchmark_results)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Minimum DLC keypoint likelihood (default: 0.6)")
    ap.add_argument("--bg-samples", type=int, default=600, help="Frames sampled per video for arena calibration (default: 600)")
    ap.add_argument("--disagree-cm", type=float, default=5.0, help="Disagreement threshold in cm (default: 5.0)")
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
