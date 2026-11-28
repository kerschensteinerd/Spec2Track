#!/usr/bin/env python3
"""
Spec2Track Benchmark — Multi-Session Head-Fixed Pupil Suite (Tier 1 + Blinded Tier 2/3)
========================================================================================

Evaluates frozen Spec2Track ``*_tracked.csv`` outputs across ``pupil_1..6``
against raw uncorrected DeepLabCut outputs (without treating DLC as ground truth).

For each session:
1. Discovers ``pupil_<N>`` folders, matching raw ``.mp4``, Spec2Track ``*_tracked.csv``,
   and raw ``*DLC*.csv`` files, verifying exact 1:1 frame alignment.
2. Reconstructs DLC pupil ellipse geometry from the 8 rim keypoints
   (``bodypart1..bodypart8``). Deduplicates co-located top landmarks
   (``bodypart1`` & ``bodypart8``) into one top landmark (7 distinct angular
   landmarks total) so degenerate 4-point ellipse fits are avoided, and evaluates
   three DLC variants:
   - ``dlc_ellipse_L0.6`` (primary): ``L >= min_likelihood``, ``>= 5`` distinct
     points, ``cv2.fitEllipse`` with geometric sanity bounds.
   - ``dlc_circle_L0.6_k4`` (relaxed): ``L >= min_likelihood``, ``>= 4`` distinct
     points, algebraic Kasa least-squares circle fit.
   - ``dlc_raw_L0.0`` (unfiltered): ``L >= 0.0``, all 7 deduplicated points,
     ``cv2.fitEllipse``.
3. Computes Tier 1A frame-level diameter, normalized diameter, and 2D center
   concordance overall, across PLR constriction vs. dilation regimes, and
   across DLC variants.
4. Computes Tier 1B harmonized downstream PLR endpoints (``p5``, ``p95``,
   constriction %, temporal jumps/10k, blink-phantom rates) identically on
   Spec2Track and DLC.
5. Summarizes cohorts separately for ``all_sessions (n=6)``, ``left_eye_LE (n=3)``,
   and ``right_eye_RE (n=3)``, plus a likelihood-threshold sensitivity sweep.
6. Optionally exports stratified Tier 2 blinded raw human frames and Tier 3
   blinded ``Method A`` vs. ``Method B`` ellipse overlays when
   ``--tier2-per-video`` / ``--tier3-per-video`` > 0.

Usage:
    python Spec2Track/benchmark/eval_pupil.py --pupil-dir pupil
    python Spec2Track/benchmark/eval_pupil.py --pupil-dir pupil --tier2-per-video 10 --tier3-per-video 8
"""

from __future__ import annotations

import argparse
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

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_vs_dlc import load_pose_csv, safe_pearson  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Session Discovery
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


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


def _discover_sessions(pupil_dir: Path) -> List[Path]:
    sessions = [
        p for p in pupil_dir.iterdir()
        if p.is_dir() and re.match(r"^pupil_\d+$", p.name)
    ]
    return sorted(sessions, key=_folder_sort_key)


def _parse_session_meta(stem: str) -> Dict[str, str]:
    m_date = re.match(r"^(\d{8})_", stem)
    date_str = m_date.group(1) if m_date else "unknown"
    m_eye = re.search(r"_(LE|RE)(?:_|$)", stem, flags=re.IGNORECASE)
    eye = m_eye.group(1).upper() if m_eye else "UNK"
    m_mouse = re.search(r"_(mouse\d*)_", stem, flags=re.IGNORECASE)
    if m_mouse:
        raw_m = m_mouse.group(1).lower()
        mouse = "mouse4" if raw_m == "mouse" else raw_m
    else:
        mouse = "unknown"
    return {"date": date_str, "eye": eye, "mouse": mouse}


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


# ---------------------------------------------------------------------------
# DLC Rim Keypoint Reconstruction (Ellipse & Circle)
# ---------------------------------------------------------------------------

def _dedup_rim_arrays(
    parts: Dict[str, pd.DataFrame],
    n_frames: int,
    min_likelihood: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract deduplicated rim keypoint arrays (N, K, 2) and valid mask (N, K).

    For the 8-keypoint PLR DLC schema where ``bodypart1`` and ``bodypart8``
    co-locate at the upper pupil margin, combines them into a single top landmark
    (averaged when both pass ``min_likelihood``, else whichever passes) so
    remaining ``bodypart2..7`` + top form 7 distinct angular landmarks.
    """
    bps = list(parts.keys())
    x_raw = np.column_stack([pd.to_numeric(parts[bp]["x"], errors="coerce").to_numpy(float) for bp in bps])
    y_raw = np.column_stack([pd.to_numeric(parts[bp]["y"], errors="coerce").to_numpy(float) for bp in bps])
    l_raw = np.column_stack([pd.to_numeric(parts[bp]["likelihood"], errors="coerce").to_numpy(float) for bp in bps])
    v_raw = np.isfinite(x_raw) & np.isfinite(y_raw) & (l_raw >= min_likelihood)

    if len(bps) == 8 and bps[0] == "bodypart1" and bps[7] == "bodypart8":
        v1 = v_raw[:, 0]
        v8 = v_raw[:, 7]
        both = v1 & v8
        only1 = v1 & ~v8
        only8 = ~v1 & v8

        top_v = v1 | v8
        top_x = np.full(n_frames, np.nan, dtype=np.float64)
        top_y = np.full(n_frames, np.nan, dtype=np.float64)
        top_x[both] = 0.5 * (x_raw[both, 0] + x_raw[both, 7])
        top_y[both] = 0.5 * (y_raw[both, 0] + y_raw[both, 7])
        top_x[only1] = x_raw[only1, 0]
        top_y[only1] = y_raw[only1, 0]
        top_x[only8] = x_raw[only8, 7]
        top_y[only8] = y_raw[only8, 7]

        x_out = np.column_stack([top_x, x_raw[:, 1:7]])
        y_out = np.column_stack([top_y, y_raw[:, 1:7]])
        v_out = np.column_stack([top_v, v_raw[:, 1:7]])
        return x_out, y_out, v_out, l_raw

    return x_raw, y_raw, v_raw, l_raw


def _fit_circle_kasa_batch(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    v_mat: np.ndarray,
    min_pts: int,
    frame_w: int,
    frame_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Algebraic Kasa least-squares circle fit across all frames."""
    n = len(x_mat)
    cx = np.full(n, np.nan, dtype=np.float64)
    cy = np.full(n, np.nan, dtype=np.float64)
    diam = np.full(n, np.nan, dtype=np.float64)

    counts = v_mat.sum(axis=1)
    cand_idx = np.where(counts >= min_pts)[0]
    exploded = 0
    for idx in cand_idx:
        m = v_mat[idx]
        xs = x_mat[idx, m]
        ys = y_mat[idx, m]
        A = np.column_stack([xs, ys, np.ones_like(xs)])
        b = -(xs * xs + ys * ys)
        try:
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            exploded += 1
            continue
        ux = -0.5 * sol[0]
        uy = -0.5 * sol[1]
        r2 = ux * ux + uy * uy - sol[2]
        if not np.isfinite(r2) or r2 <= 0.0:
            exploded += 1
            continue
        d = 2.0 * math.sqrt(float(r2))
        if (
            not (10.0 <= d <= 400.0)
            or not (-50.0 <= ux <= frame_w + 50.0)
            or not (-50.0 <= uy <= frame_h + 50.0)
        ):
            exploded += 1
            continue
        cx[idx] = ux
        cy[idx] = uy
        diam[idx] = d

    return cx, cy, diam, exploded


def _fit_ellipse_batch(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    v_mat: np.ndarray,
    min_pts: int,
    frame_w: int,
    frame_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """OpenCV fitEllipse across all frames with geometric sanity guarding."""
    n = len(x_mat)
    cx = np.full(n, np.nan, dtype=np.float64)
    cy = np.full(n, np.nan, dtype=np.float64)
    diam = np.full(n, np.nan, dtype=np.float64)
    maj = np.full(n, np.nan, dtype=np.float64)
    mnr = np.full(n, np.nan, dtype=np.float64)
    ang = np.full(n, np.nan, dtype=np.float64)

    counts = v_mat.sum(axis=1)
    cand_idx = np.where(counts >= min_pts)[0]
    exploded = 0
    for idx in cand_idx:
        m = v_mat[idx]
        pts = np.column_stack([x_mat[idx, m], y_mat[idx, m]]).astype(np.float32)
        try:
            (ex, ey), (ew, eh), eang = cv2.fitEllipse(pts)
        except cv2.error:
            exploded += 1
            continue
        if not (np.isfinite(ex) and np.isfinite(ey) and np.isfinite(ew) and np.isfinite(eh) and ew > 0 and eh > 0):
            exploded += 1
            continue
        emaj = float(max(ew, eh))
        emnr = float(min(ew, eh))
        ed = math.sqrt(emaj * emnr)
        if (
            not (10.0 <= ed <= 400.0)
            or (emnr / max(emaj, 1e-6) < 0.25)
            or not (-50.0 <= ex <= frame_w + 50.0)
            or not (-50.0 <= ey <= frame_h + 50.0)
        ):
            exploded += 1
            continue
        cx[idx] = float(ex)
        cy[idx] = float(ey)
        diam[idx] = ed
        maj[idx] = emaj
        mnr[idx] = emnr
        ang[idx] = float(eang)

    return cx, cy, diam, maj, mnr, ang, exploded


def _reconstruct_dlc_pupil(
    parts: Dict[str, pd.DataFrame],
    n_frames: int,
    min_likelihood: float,
    frame_w: int,
    frame_h: int,
) -> Dict[str, Any]:
    """Reconstruct primary ellipse, relaxed circle, and unfiltered raw ellipse from DLC keypoints."""
    x_thr, y_thr, v_thr, l_raw = _dedup_rim_arrays(parts, n_frames, min_likelihood)
    ecx, ecy, ediam, emaj, emnr, eang, e_exp = _fit_ellipse_batch(
        x_thr, y_thr, v_thr, min_pts=5, frame_w=frame_w, frame_h=frame_h
    )
    ccx, ccy, cdiam, c_exp = _fit_circle_kasa_batch(
        x_thr, y_thr, v_thr, min_pts=4, frame_w=frame_w, frame_h=frame_h
    )

    x_raw, y_raw, v_raw, _ = _dedup_rim_arrays(parts, n_frames, 0.0)
    rcx, rcy, rdiam, rmaj, rmnr, rang, r_exp = _fit_ellipse_batch(
        x_raw, y_raw, v_raw, min_pts=5, frame_w=frame_w, frame_h=frame_h
    )

    return {
        "n_bodyparts_raw": len(parts),
        "n_bodyparts_dedup": int(x_thr.shape[1]),
        "mean_likelihood": float(np.nanmean(l_raw)),
        "ell": {
            "x": ecx, "y": ecy, "diam": ediam, "major": emaj, "minor": emnr, "angle": eang,
            "exploded": int(e_exp),
        },
        "cir": {
            "x": ccx, "y": ccy, "diam": cdiam,
            "exploded": int(c_exp),
        },
        "raw": {
            "x": rcx, "y": rcy, "diam": rdiam, "major": rmaj, "minor": rmnr, "angle": rang,
            "exploded": int(r_exp),
        },
    }


# ---------------------------------------------------------------------------
# Tier 1A Metrics & Tier 1B Downstream Endpoints
# ---------------------------------------------------------------------------

def _scalar_metric_row(
    session: str,
    eye: str,
    mouse: str,
    metric: str,
    unit: str,
    spec_val: np.ndarray,
    dlc_val: np.ndarray,
    spec_visible_mask: np.ndarray,
    disagree_thresh: float,
    dlc_exploded_n: int = 0,
    subset_mask: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    if subset_mask is None:
        m = np.ones(len(spec_val), dtype=bool)
    else:
        m = np.asarray(subset_mask, dtype=bool)

    s_v = spec_val[m]
    d_v = dlc_val[m]
    vis_m = spec_visible_mask[m]
    n = len(s_v)
    sv = np.isfinite(s_v)
    dv = np.isfinite(d_v)
    bv = sv & dv

    abs_err_all = np.where(bv, np.abs(s_v - d_v), np.nan)
    row: Dict[str, Any] = {
        "session": session,
        "eye": eye,
        "mouse": mouse,
        "metric": metric,
        "unit": unit,
        "n_frames": int(n),
        "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
        "spec_visible_pct": round(100.0 * float(vis_m.mean()), 2) if n else float("nan"),
        "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
        "dlc_exploded_pct": round(100.0 * float(dlc_exploded_n) / max(1, len(spec_val)), 3),
        "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
        "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
        "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
    }

    if int(bv.sum()) >= 3:
        diff = s_v[bv] - d_v[bv]
        bmed = float(np.median(diff))
        dyn = diff - bmed
        abs_d = np.abs(diff)
        r_p = safe_pearson(s_v, d_v)
        r_s = _safe_spearman(s_v, d_v)
        row.update({
            "pearson_r": round(r_p, 4) if np.isfinite(r_p) else float("nan"),
            "spearman_rho": round(r_s, 4) if np.isfinite(r_s) else float("nan"),
            "bias_median": round(bmed, 4),
            "raw_rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(dyn ** 2))), 4),
            "mae": round(float(np.mean(abs_d)), 4),
            "median_abs_err": round(float(np.median(abs_d)), 4),
            "p95_abs_err": round(float(np.percentile(abs_d, 95)), 4),
            "pct_gt_5px": round(100.0 * float(np.mean(abs_d > 5.0)), 2) if unit == "px" else float("nan"),
            "pct_gt_10px": round(100.0 * float(np.mean(abs_d > 10.0)), 2) if unit == "px" else float("nan"),
            "n_disagree_frames": int(np.sum(abs_d > disagree_thresh)),
        })
    else:
        row.update({
            "pearson_r": float("nan"),
            "spearman_rho": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
            "pct_gt_5px": float("nan"),
            "pct_gt_10px": float("nan"),
            "n_disagree_frames": 0,
        })
    return row, abs_err_all


def _center_2d_metric_row(
    session: str,
    eye: str,
    mouse: str,
    sx: np.ndarray,
    sy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    spec_visible_mask: np.ndarray,
    disagree_px: float,
    dlc_exploded_n: int,
) -> Tuple[Dict[str, Any], np.ndarray]:
    n = len(sx)
    sv = np.isfinite(sx) & np.isfinite(sy)
    dv = np.isfinite(dx) & np.isfinite(dy)
    bv = sv & dv
    dist = np.where(bv, np.hypot(sx - dx, sy - dy), np.nan)

    row: Dict[str, Any] = {
        "session": session,
        "eye": eye,
        "mouse": mouse,
        "metric": "pupil_center_2d_px",
        "unit": "px",
        "n_frames": int(n),
        "spec_valid_pct": round(100.0 * float(sv.mean()), 2) if n else float("nan"),
        "spec_visible_pct": round(100.0 * float(spec_visible_mask.mean()), 2) if n else float("nan"),
        "dlc_valid_pct": round(100.0 * float(dv.mean()), 2) if n else float("nan"),
        "dlc_exploded_pct": round(100.0 * float(dlc_exploded_n) / max(1, n), 3),
        "both_valid_pct": round(100.0 * float(bv.mean()), 2) if n else float("nan"),
        "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2) if n else float("nan"),
        "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2) if n else float("nan"),
    }
    if int(bv.sum()) >= 3:
        d_b = dist[bv]
        rx = safe_pearson(sx, dx)
        ry = safe_pearson(sy, dy)
        r_mean = float(np.nanmean([rx, ry])) if (np.isfinite(rx) or np.isfinite(ry)) else float("nan")
        row.update({
            "pearson_r": round(r_mean, 4) if np.isfinite(r_mean) else float("nan"),
            "spearman_rho": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": round(float(np.sqrt(np.mean(d_b ** 2))), 4),
            "bias_corrected_rmse": float("nan"),
            "mae": round(float(np.mean(d_b)), 4),
            "median_abs_err": round(float(np.median(d_b)), 4),
            "p95_abs_err": round(float(np.percentile(d_b, 95)), 4),
            "pct_gt_5px": round(100.0 * float(np.mean(d_b > 5.0)), 2),
            "pct_gt_10px": round(100.0 * float(np.mean(d_b > 10.0)), 2),
            "n_disagree_frames": int(np.sum(d_b > disagree_px)),
        })
    else:
        row.update({
            "pearson_r": float("nan"),
            "spearman_rho": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
            "pct_gt_5px": float("nan"),
            "pct_gt_10px": float("nan"),
            "n_disagree_frames": 0,
        })
    return row, dist


def _compute_pupil_endpoints(diam: np.ndarray) -> Dict[str, Any]:
    """Compute harmonized PLR dynamic range and temporal plausibility endpoints."""
    valid = np.isfinite(diam)
    n = len(diam)
    n_valid = int(valid.sum())
    consec = valid[:-1] & valid[1:]
    jumps = np.abs(np.diff(diam))[consec] if np.any(consec) else np.empty(0, dtype=np.float64)
    n_consec = int(consec.sum())

    if n_valid >= 10:
        d_v = diam[valid]
        med = float(np.median(d_v))
        p5 = float(np.percentile(d_v, 5))
        p95 = float(np.percentile(d_v, 95))
        plr_range = p95 - p5
        plr_constrict = 100.0 * (1.0 - p5 / p95) if p95 > 0 else float("nan")
        area_ratio = (p5 / p95) ** 2 if p95 > 0 else float("nan")
    else:
        med = p5 = p95 = plr_range = plr_constrict = area_ratio = float("nan")

    if len(jumps):
        j10 = 10000.0 * float(np.sum(jumps > 10.0)) / max(1, n_consec)
        j20 = 10000.0 * float(np.sum(jumps > 20.0)) / max(1, n_consec)
        max_j = float(np.max(jumps))
    else:
        j10 = j20 = max_j = float("nan")

    def _r(val: float, nd: int = 3) -> float:
        return round(val, nd) if math.isfinite(val) else float("nan")

    return {
        "n_valid_frames": n_valid,
        "valid_pct": round(100.0 * n_valid / max(1, n), 2),
        "median_diam_px": _r(med, 2),
        "p5_diam_px": _r(p5, 2),
        "p95_diam_px": _r(p95, 2),
        "plr_range_px": _r(plr_range, 2),
        "plr_constriction_pct": _r(plr_constrict, 2),
        "plr_area_ratio_p5_p95": _r(area_ratio, 4),
        "jumps_gt_10px_per_10k": _r(j10, 2),
        "jumps_gt_20px_per_10k": _r(j20, 2),
        "max_consec_jump_px": _r(max_j, 2),
    }


def _summarize_group(frame_sub: pd.DataFrame, ep_sub: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_sessions": int(len(ep_sub)),
        "total_frames": int(ep_sub["n_frames"].sum()) if len(ep_sub) else 0,
        "metrics": {},
        "endpoint_summary": {},
    }
    for met in frame_sub["metric"].unique():
        ms = frame_sub[frame_sub["metric"] == met]
        def _stats_col(col: str) -> Dict[str, Any]:
            ser = pd.to_numeric(ms[col], errors="coerce").dropna()
            if ser.empty:
                return {"n": 0, "median": None, "iqr": [None, None], "range": [None, None]}
            return {
                "n": int(len(ser)),
                "median": round(float(ser.median()), 4),
                "iqr": [round(float(ser.quantile(0.25)), 4), round(float(ser.quantile(0.75)), 4)],
                "range": [round(float(ser.min()), 4), round(float(ser.max()), 4)],
            }
        out["metrics"][met] = {
            "spec_visible_pct_median": _stats_col("spec_visible_pct")["median"],
            "dlc_valid_pct_median": _stats_col("dlc_valid_pct")["median"],
            "both_valid_pct_median": _stats_col("both_valid_pct")["median"],
            "pearson_r": _stats_col("pearson_r"),
            "spearman_rho": _stats_col("spearman_rho"),
            "bias_median": _stats_col("bias_median"),
            "median_abs_err": _stats_col("median_abs_err"),
            "p95_abs_err": _stats_col("p95_abs_err"),
            "bias_corrected_rmse": _stats_col("bias_corrected_rmse"),
        }

    for prefix in ("spec", "dlc", "dlc_cir", "dlc_raw"):
        es: Dict[str, Any] = {}
        for field in ("valid_pct", "median_diam_px", "p5_diam_px", "p95_diam_px",
                      "plr_constriction_pct", "jumps_gt_10px_per_10k", "max_consec_jump_px"):
            col = f"{prefix}_{field}"
            if col not in ep_sub.columns:
                continue
            ser = pd.to_numeric(ep_sub[col], errors="coerce").dropna()
            es[field] = round(float(ser.median()), 3) if len(ser) else None
        out["endpoint_summary"][prefix] = es

    for extra_col in ("dlc_valid_during_spec_blink_pct", "dlc_raw_valid_during_spec_blink_pct", "dlc_mean_likelihood"):
        if extra_col in ep_sub.columns:
            ser = pd.to_numeric(ep_sub[extra_col], errors="coerce").dropna()
            out["endpoint_summary"][extra_col] = round(float(ser.median()), 3) if len(ser) else None

    return out


# ---------------------------------------------------------------------------
# Tier 3 Blinded Overlay Helper
# ---------------------------------------------------------------------------

def _draw_pupil_overlay(
    img: np.ndarray,
    ell_params: Optional[Tuple[float, float, float, float, float]],
    panel_label: str,
) -> np.ndarray:
    """Render an identically styled neutral cyan ellipse + crosshair overlay."""
    out = img.copy()
    h, w = out.shape[:2]
    drawn = False
    if ell_params is not None:
        cx, cy, maj, mnr, ang = ell_params
        if (
            np.isfinite(cx) and np.isfinite(cy)
            and np.isfinite(maj) and np.isfinite(mnr) and np.isfinite(ang)
            and maj > 0 and mnr > 0
        ):
            cv2.ellipse(out, ((float(cx), float(cy)), (float(maj), float(mnr)), float(ang)),
                        (255, 255, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(out, (int(round(cx)), int(round(cy))),
                           (255, 255, 0), cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)
            drawn = True
    if not drawn:
        cv2.putText(
            out, "[No valid pupil / Blink]", (18, max(66, h // 2)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2, cv2.LINE_AA,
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
    trace_examples: Dict[str, Dict[str, np.ndarray]],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(16.5, 9.6), dpi=170)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.28)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    ax02 = fig.add_subplot(gs[0, 2])
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.30)
    ax10_top = fig.add_subplot(gs_d[0, 0])
    ax10_bot = fig.add_subplot(gs_d[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])
    ax12 = fig.add_subplot(gs[1, 2])

    sessions = ep_df["session"].tolist()
    eyes = ep_df["eye"].tolist()
    mice = ep_df["mouse"].tolist()
    short_names = [f"{s}\n({e}, {m[-2:] if m.startswith('mouse') else m})" for s, e, m in zip(sessions, eyes, mice)]
    x_idx = np.arange(len(sessions))

    diam_df = frame_df[frame_df["metric"] == "pupil_diam_px"].set_index("session").loc[sessions]
    cir_df = frame_df[frame_df["metric"] == "pupil_diam_px_dlc_circle_k4"].set_index("session").loc[sessions]
    raw_df = frame_df[frame_df["metric"] == "pupil_diam_px_dlc_raw_L0"].set_index("session").loc[sessions]

    # A. Per-session diameter discrepancy (Median & p95)
    meds = diam_df["median_abs_err"].to_numpy(float)
    p95s = diam_df["p95_abs_err"].to_numpy(float)
    cols_a = ["#0d9488" if e == "LE" else "#e11d48" for e in eyes]
    for i, (m, p, c) in enumerate(zip(meds, p95s, cols_a)):
        if math.isfinite(m):
            ax00.bar(i, m, width=0.58, color=c, alpha=0.88)
        else:
            ax00.text(i, 1.5, "n/a\n(0%)", ha="center", va="bottom", fontsize=7.2, color="#9f1239")
        if math.isfinite(m) and math.isfinite(p):
            ax00.scatter(i, p, color="#111827", marker="D", s=26, zorder=4)
            ax00.plot([i, i], [m, p], color="#111827", lw=1.0, alpha=0.55, zorder=3)
    le_meds = [m for m, e in zip(meds, eyes) if e == "LE" and math.isfinite(m)]
    if le_meds:
        lm = float(np.median(le_meds))
        ax00.axhline(lm, color="#0f766e", ls="--", lw=1.2, label=f"LE median = {lm:.2f} px")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h00 = [
        Patch(facecolor="#0d9488", label="Left Eye (LE, n=3)"),
        Patch(facecolor="#e11d48", label="Right Eye (RE, n=3)"),
        Line2D([0], [0], marker="D", color="#111827", lw=0, markersize=5, label="95th pct (p95)"),
    ] + ax00.get_legend_handles_labels()[0]
    ax00.legend(handles=h00, frameon=False, fontsize=7.6, loc="upper left")
    ax00.set_xticks(x_idx)
    ax00.set_xticklabels(short_names, fontsize=7.8)
    ax00.set_ylabel("Diameter Discrepancy (px)")
    ax00.set_title("A. Pupil Diameter Discrepancy (DLC Ellipse L>=0.6)")

    # B. Valid-frame coverage comparison
    spec_vis = ep_df["spec_visible_pct"].to_numpy(float)
    dlc_ell = ep_df["dlc_valid_pct"].to_numpy(float)
    dlc_cir = ep_df["dlc_cir_valid_pct"].to_numpy(float)
    w_b = 0.26
    ax01.bar(x_idx - w_b, spec_vis, width=w_b, color="#0d9488", label="Spec2Track Visible")
    ax01.bar(x_idx, dlc_ell, width=w_b, color="#d97706", label="DLC Ellipse (L>=0.6, k>=5)")
    ax01.bar(x_idx + w_b, dlc_cir, width=w_b, color="#6366f1", label="DLC Circle (L>=0.6, k>=4)")
    ax01.set_ylim(0, 122)
    ax01.set_xticks(x_idx)
    ax01.set_xticklabels(short_names, fontsize=7.8)
    ax01.set_ylabel("Valid Frame Coverage (%)")
    ax01.set_title("B. Coverage Across All 6 Sessions (LE vs. RE)")
    ax01.legend(frameon=False, fontsize=7.4, loc="upper center", ncol=2)

    # C. Pearson r across DLC reconstruction variants
    r_ell = diam_df["pearson_r"].to_numpy(float)
    r_cir = cir_df["pearson_r"].to_numpy(float)
    r_raw = raw_df["pearson_r"].to_numpy(float)
    w_c = 0.26
    ax02.bar(x_idx - w_c, np.nan_to_num(r_ell, nan=0.0), width=w_c, color="#0d9488", label="Ellipse L>=0.6")
    ax02.bar(x_idx, np.nan_to_num(r_cir, nan=0.0), width=w_c, color="#6366f1", label="Circle L>=0.6 (k>=4)")
    ax02.bar(x_idx + w_c, np.nan_to_num(r_raw, nan=0.0), width=w_c, color="#94a3b8", label="Raw Ellipse L>=0.0")
    for i, rv in enumerate(r_ell):
        if not math.isfinite(rv):
            ax02.text(i - w_c, 0.03, "n/a", ha="center", va="bottom", fontsize=6.8, rotation=90, color="#64748b")
    ax02.set_ylim(-0.05, 1.15)
    ax02.axhline(0.0, color="#94a3b8", lw=0.8)
    ax02.set_xticks(x_idx)
    ax02.set_xticklabels(short_names, fontsize=7.8)
    ax02.set_ylabel("Pearson r (Spec2Track vs. DLC)")
    ax02.set_title("C. Dynamic Diameter Correlation by DLC Variant")
    ax02.legend(frameon=False, fontsize=7.4, loc="upper right", ncol=1)

    # D. Representative full-session traces (pupil_1 LE & pupil_2 RE)
    for ax_t, s_key, ttl in (
        (ax10_top, "pupil_1", "D1. pupil_1 (LE) Diameter Trace"),
        (ax10_bot, "pupil_2", "D2. pupil_2 (RE) Diameter Trace — DLC Dropout"),
    ):
        tr = trace_examples.get(s_key)
        if tr is not None:
            t_m = tr["time_s"] / 60.0
            ax_t.plot(t_m, tr["spec_diam"], color="#0f766e", lw=1.0, label="Spec2Track", alpha=0.95)
            ax_t.plot(t_m, tr["dlc_diam"], color="#d97706", lw=0.9, label="DLC Ellipse L>=0.6", alpha=0.82)
            ax_t.set_title(ttl, fontsize=9.2, pad=3)
            ax_t.set_ylabel("Diam (px)", fontsize=8)
            ax_t.tick_params(labelsize=7.5)
            ax_t.set_ylim(45, 225)
        if ax_t is ax10_top:
            ax_t.set_xticklabels([])
            ax_t.legend(frameon=False, fontsize=7.2, loc="upper right", ncol=2)
        else:
            ax_t.set_xlabel("Time (min)", fontsize=8.5)

    # E. Harmonized PLR Constriction % (Spec2Track vs. DLC)
    s_con = ep_df["spec_plr_constriction_pct"].to_numpy(float)
    d_con = ep_df["dlc_plr_constriction_pct"].to_numpy(float)
    c_con = ep_df["dlc_cir_plr_constriction_pct"].to_numpy(float)
    w_e = 0.26
    ax11.bar(x_idx - w_e, s_con, width=w_e, color="#0d9488", label="Spec2Track")
    ax11.bar(x_idx, np.nan_to_num(d_con, nan=0.0), width=w_e, color="#d97706", label="DLC Ellipse L>=0.6")
    ax11.bar(x_idx + w_e, np.nan_to_num(c_con, nan=0.0), width=w_e, color="#6366f1", label="DLC Circle L>=0.6")
    for i, dv in enumerate(d_con):
        if not math.isfinite(dv):
            ax11.text(i, 2.0, "n/a", ha="center", va="bottom", fontsize=6.8, rotation=90, color="#64748b")
    ax11.set_ylim(0, 78)
    ax11.set_xticks(x_idx)
    ax11.set_xticklabels(short_names, fontsize=7.8)
    ax11.set_ylabel("PLR Constriction 100*(1 - p5/p95) (%)")
    ax11.set_title("E. Harmonized PLR Dynamic Range")
    ax11.legend(frameon=False, fontsize=7.4, loc="upper right")

    # F. Empirical CDF of |Spec - DLC| diameter discrepancy
    le_pool = []
    re_pool = []
    for s_name, e_str in zip(sessions, eyes):
        arr = ecdf_samples.get(s_name)
        if arr is None or len(arr) == 0:
            continue
        s_sort = np.sort(arr)
        y_q = np.linspace(0.0, 100.0, len(s_sort), endpoint=True)
        col = "#99f6e4" if e_str == "LE" else "#fecdd3"
        ax12.plot(s_sort, y_q, color=col, lw=1.0, alpha=0.85)
        if e_str == "LE":
            le_pool.append(arr)
        else:
            re_pool.append(arr)
    if le_pool:
        p_le = np.sort(np.concatenate(le_pool))
        ax12.plot(p_le, np.linspace(0.0, 100.0, len(p_le)), color="#0f766e", lw=2.3, label="LE Pooled (n=3)")
        p50 = float(np.median(p_le))
        p95 = float(np.percentile(p_le, 95))
        pct_le5 = 100.0 * float(np.mean(p_le <= 5.0))
        pct_le10 = 100.0 * float(np.mean(p_le <= 10.0))
        ax12.text(
            0.96, 0.08,
            f"LE Med = {p50:.2f} px\nLE p95 = {p95:.2f} px\n<=5 px: {pct_le5:.1f}%\n<=10 px: {pct_le10:.1f}%",
            transform=ax12.transAxes, ha="right", va="bottom", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        )
    if re_pool:
        p_re = np.sort(np.concatenate(re_pool))
        ax12.plot(p_re, np.linspace(0.0, 100.0, len(p_re)), color="#e11d48", lw=2.0, ls="--", label="RE Pooled (sparse valid)")
    ax12.set_xlim(0.0, 25.0)
    ax12.set_ylim(0.0, 106.0)
    ax12.set_xlabel("|Spec2Track - DLC| Diameter Discrepancy (px)")
    ax12.set_ylabel("Cumulative Valid Frames (%)")
    ax12.set_title("F. Empirical CDF of Diameter Discrepancy")
    ax12.legend(frameon=False, fontsize=7.6, loc="center right")

    total_frames = int(ep_df["n_frames"].sum())
    fig.suptitle(
        f"Head-Fixed Pupil Tier 1 Concordance: Spec2Track vs. Raw DeepLabCut ({len(sessions)} Sessions, {total_frames:,} Frames)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.08)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    pupil_dir = args.pupil_dir.expanduser().resolve()
    out_dir = (args.out_dir if args.out_dir is not None else pupil_dir / "benchmark_results").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = _discover_sessions(pupil_dir)
    if not sessions:
        raise FileNotFoundError(f"No pupil_* session folders found in {pupil_dir}")

    rng = np.random.default_rng(args.seed)
    all_metric_rows: List[Dict[str, Any]] = []
    all_endpoint_rows: List[Dict[str, Any]] = []
    ecdf_samples: Dict[str, np.ndarray] = {}
    trace_examples: Dict[str, Dict[str, np.ndarray]] = {}
    sweep_cache: List[Tuple[str, Dict[str, pd.DataFrame], np.ndarray, np.ndarray, int, int]] = []
    tier2_pool: List[Dict[str, Any]] = []
    tier3_pool: List[Dict[str, Any]] = []

    print(f"[Pupil Tier1] Found {len(sessions)} sessions in {pupil_dir}")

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
            if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem
            and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        ]
        if len(tracked_csvs) != 1 or len(dlc_csvs) != 1 or not raw_vids:
            raise RuntimeError(
                f"Unexpected file layout in {sdir}: tracked={len(tracked_csvs)}, dlc={len(dlc_csvs)}, vid={len(raw_vids)}"
            )

        spec_csv = tracked_csvs[0]
        dlc_csv = dlc_csvs[0]
        video_path = raw_vids[0]
        meta = _parse_session_meta(video_path.stem)
        eye = meta["eye"]
        mouse = meta["mouse"]
        date_str = meta["date"]

        spec_df = pd.read_csv(spec_csv)
        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        if len(spec_df) != len(dlc_frames):
            raise RuntimeError(f"Frame count mismatch in {sname}: spec={len(spec_df)}, dlc={len(dlc_frames)}")

        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 60.06
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 500
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 500
        cap.release()

        n = len(spec_df)
        state = spec_df["tracking_state"].astype(str).str.lower().str.strip().to_numpy()
        spec_vis = state == "visible"
        sx = pd.to_numeric(spec_df["pupil_x_px"], errors="coerce").to_numpy(dtype=np.float64)
        sy = pd.to_numeric(spec_df["pupil_y_px"], errors="coerce").to_numpy(dtype=np.float64)
        sd = pd.to_numeric(spec_df["pupil_diam_px"], errors="coerce").to_numpy(dtype=np.float64)
        smaj = pd.to_numeric(spec_df["pupil_major_px"], errors="coerce").to_numpy(dtype=np.float64) if "pupil_major_px" in spec_df.columns else sd.copy()
        smnr = pd.to_numeric(spec_df["pupil_minor_px"], errors="coerce").to_numpy(dtype=np.float64) if "pupil_minor_px" in spec_df.columns else sd.copy()
        sang = pd.to_numeric(spec_df["pupil_angle_deg"], errors="coerce").to_numpy(dtype=np.float64) if "pupil_angle_deg" in spec_df.columns else np.zeros(n)
        bg_br = pd.to_numeric(spec_df["bg_brightness"], errors="coerce").to_numpy(dtype=np.float64) if "bg_brightness" in spec_df.columns else np.full(n, 20.0)
        time_s = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(dtype=np.float64) if "time_s" in spec_df.columns else np.arange(n, dtype=np.float64) / fps

        dlc = _reconstruct_dlc_pupil(parts, n, args.min_likelihood, frame_w, frame_h)
        sweep_cache.append((eye, parts, sd, spec_vis, frame_w, frame_h))

        ell = dlc["ell"]
        cir = dlc["cir"]
        raw = dlc["raw"]

        # Tier 1A Metrics
        r_diam, err_diam = _scalar_metric_row(
            sname, eye, mouse, "pupil_diam_px", "px",
            sd, ell["diam"], spec_vis, args.disagree_px, dlc_exploded_n=ell["exploded"],
        )
        all_metric_rows.append(r_diam)

        # Normalized diameter (% of session p95)
        s_p95 = float(np.nanpercentile(sd[np.isfinite(sd)], 95)) if np.any(np.isfinite(sd)) else np.nan
        d_p95 = float(np.nanpercentile(ell["diam"][np.isfinite(ell["diam"])], 95)) if int(np.sum(np.isfinite(ell["diam"]))) >= 10 else np.nan
        sd_norm = 100.0 * sd / s_p95 if (np.isfinite(s_p95) and s_p95 > 0) else np.full(n, np.nan)
        dd_norm = 100.0 * ell["diam"] / d_p95 if (np.isfinite(d_p95) and d_p95 > 0) else np.full(n, np.nan)
        r_norm, _ = _scalar_metric_row(
            sname, eye, mouse, "pupil_diam_norm_pct", "%",
            sd_norm, dd_norm, spec_vis, 5.0, dlc_exploded_n=ell["exploded"],
        )
        all_metric_rows.append(r_norm)

        r_ctr, err_ctr = _center_2d_metric_row(
            sname, eye, mouse, sx, sy, ell["x"], ell["y"], spec_vis, max(10.0, args.disagree_px), ell["exploded"]
        )
        all_metric_rows.append(r_ctr)

        r_cir, _ = _scalar_metric_row(
            sname, eye, mouse, "pupil_diam_px_dlc_circle_k4", "px",
            sd, cir["diam"], spec_vis, args.disagree_px, dlc_exploded_n=cir["exploded"],
        )
        all_metric_rows.append(r_cir)

        r_raw, _ = _scalar_metric_row(
            sname, eye, mouse, "pupil_diam_px_dlc_raw_L0", "px",
            sd, raw["diam"], spec_vis, args.disagree_px, dlc_exploded_n=raw["exploded"],
        )
        all_metric_rows.append(r_raw)

        # PLR regime stratification
        med_sd = float(np.nanmedian(sd[spec_vis])) if np.any(spec_vis) else np.nan
        constrict_m = spec_vis & np.isfinite(sd) & (sd < med_sd - 20.0) if np.isfinite(med_sd) else np.zeros(n, dtype=bool)
        dilated_m = spec_vis & np.isfinite(sd) & (sd >= med_sd) if np.isfinite(med_sd) else np.zeros(n, dtype=bool)
        r_con, _ = _scalar_metric_row(
            sname, eye, mouse, "pupil_diam_px_constricted", "px",
            sd, ell["diam"], spec_vis, args.disagree_px, dlc_exploded_n=ell["exploded"], subset_mask=constrict_m,
        )
        r_dil, _ = _scalar_metric_row(
            sname, eye, mouse, "pupil_diam_px_dilated", "px",
            sd, ell["diam"], spec_vis, args.disagree_px, dlc_exploded_n=ell["exploded"], subset_mask=dilated_m,
        )
        all_metric_rows.extend([r_con, r_dil])

        # ECDF & representative trace downsamples
        valid_e = err_diam[np.isfinite(err_diam)]
        if len(valid_e) > 25000:
            ecdf_samples[sname] = np.sort(valid_e)[np.linspace(0, len(valid_e) - 1, 25000, dtype=int)]
        else:
            ecdf_samples[sname] = np.sort(valid_e)

        if sname in ("pupil_1", "pupil_2"):
            step = max(1, n // 2500)
            trace_examples[sname] = {
                "time_s": time_s[::step],
                "spec_diam": sd[::step],
                "dlc_diam": ell["diam"][::step],
            }

        # Tier 1B Downstream Endpoints
        ep_spec = _compute_pupil_endpoints(sd)
        ep_dlc = _compute_pupil_endpoints(ell["diam"])
        ep_cir = _compute_pupil_endpoints(cir["diam"])
        ep_raw = _compute_pupil_endpoints(raw["diam"])

        n_blink = int(np.sum(~spec_vis))
        dlc_blink_phantom = round(100.0 * float(np.sum((~spec_vis) & np.isfinite(ell["diam"]))) / max(1, n_blink), 2) if n_blink else 0.0
        raw_blink_phantom = round(100.0 * float(np.sum((~spec_vis) & np.isfinite(raw["diam"]))) / max(1, n_blink), 2) if n_blink else 0.0

        ep_row: Dict[str, Any] = {
            "session": sname,
            "video_stem": video_path.stem,
            "date": date_str,
            "eye": eye,
            "mouse": mouse,
            "fps": round(fps, 3),
            "n_frames": int(n),
            "spec_visible_pct": round(100.0 * float(spec_vis.mean()), 2),
            "dlc_valid_pct": ep_dlc["valid_pct"],
            "dlc_cir_valid_pct": ep_cir["valid_pct"],
            "dlc_raw_valid_pct": ep_raw["valid_pct"],
            "dlc_exploded_pct": round(100.0 * float(ell["exploded"]) / max(1, n), 3),
            "dlc_mean_likelihood": round(dlc["mean_likelihood"], 4),
            "dlc_valid_during_spec_blink_pct": dlc_blink_phantom,
            "dlc_raw_valid_during_spec_blink_pct": raw_blink_phantom,
        }
        for pfx, ep_d in (("spec", ep_spec), ("dlc", ep_dlc), ("dlc_cir", ep_cir), ("dlc_raw", ep_raw)):
            for k, v in ep_d.items():
                ep_row[f"{pfx}_{k}"] = v
        all_endpoint_rows.append(ep_row)

        if args.save_per_frame:
            pf_path = out_dir / f"{sname}_frame_comparison.csv.gz"
            pd.DataFrame({
                "frame": spec_df["frame"].to_numpy(int),
                "time_s": np.round(time_s, 4),
                "tracking_state": state,
                "spec_pupil_x_px": np.round(sx, 2),
                "spec_pupil_y_px": np.round(sy, 2),
                "spec_pupil_diam_px": np.round(sd, 2),
                "dlc_pupil_x_px": np.round(ell["x"], 2),
                "dlc_pupil_y_px": np.round(ell["y"], 2),
                "dlc_pupil_diam_px": np.round(ell["diam"], 2),
                "diam_err_px": np.round(err_diam, 2),
                "center_err_px": np.round(err_ctr, 2),
            }).to_csv(pf_path, index=False, compression="gzip")

        # Tier 2 Stratified Frame Pool
        if args.tier2_per_video > 0:
            frames_arr = spec_df["frame"].to_numpy(int)
            if np.any(spec_vis):
                p25 = float(np.nanpercentile(sd[spec_vis], 25))
                p75 = float(np.nanpercentile(sd[spec_vis], 75))
            else:
                p25, p75 = 110.0, 170.0
            blink_real = (~spec_vis) & (bg_br >= 1.5)
            blink_mask = blink_real if int(blink_real.sum()) >= 5 else (~spec_vis)
            disagree_m = (
                (np.isfinite(err_diam) & (err_diam > args.disagree_px))
                | (np.isfinite(err_ctr) & (err_ctr > 10.0))
                | (spec_vis & (~np.isfinite(ell["diam"])))
            )
            strata = [
                ("dilated_dark", spec_vis & (sd >= p75)),
                ("mid_diam", spec_vis & (sd >= p25) & (sd < p75)),
                ("constricted_plr", spec_vis & (sd < p25)),
                ("blink_or_occluded", blink_mask),
                ("large_disagree_or_dropout", disagree_m),
            ]
            min_gap_t2 = 600
            chosen_t2: List[Tuple[str, int]] = []
            used_t2: List[int] = []
            pools = [(st_n, rng.permutation(np.where(st_m)[0]).tolist()) for st_n, st_m in strata]
            while len(chosen_t2) < args.tier2_per_video:
                progressed = False
                for st_n, pl in pools:
                    if len(chosen_t2) >= args.tier2_per_video:
                        break
                    while pl:
                        fi = int(pl.pop())
                        if all(abs(fi - p) >= min_gap_t2 for p in used_t2):
                            chosen_t2.append((st_n, fi))
                            used_t2.append(fi)
                            progressed = True
                            break
                if not progressed:
                    break
            if len(chosen_t2) < args.tier2_per_video:
                for fi in rng.permutation(np.arange(n)).tolist():
                    fi = int(fi)
                    if all(abs(fi - p) >= min_gap_t2 for p in used_t2):
                        chosen_t2.append(("fallback", fi))
                        used_t2.append(fi)
                        if len(chosen_t2) >= args.tier2_per_video:
                            break

            for st_n, fi in chosen_t2[: args.tier2_per_video]:
                tier2_pool.append({
                    "video_folder": sname,
                    "eye": eye,
                    "mouse": mouse,
                    "video_path": str(video_path),
                    "frame": int(frames_arr[fi]),
                    "time_s": round(float(time_s[fi]), 4) if math.isfinite(time_s[fi]) else float("nan"),
                    "stratum": st_n,
                    "spec_tracking_state": str(state[fi]),
                    "spec_pupil_x_px": round(float(sx[fi]), 3) if np.isfinite(sx[fi]) else float("nan"),
                    "spec_pupil_y_px": round(float(sy[fi]), 3) if np.isfinite(sy[fi]) else float("nan"),
                    "spec_pupil_diam_px": round(float(sd[fi]), 3) if np.isfinite(sd[fi]) else float("nan"),
                    "spec_pupil_major_px": round(float(smaj[fi]), 3) if np.isfinite(smaj[fi]) else float("nan"),
                    "spec_pupil_minor_px": round(float(smnr[fi]), 3) if np.isfinite(smnr[fi]) else float("nan"),
                    "spec_pupil_angle_deg": round(float(sang[fi]), 3) if np.isfinite(sang[fi]) else float("nan"),
                    "dlc_valid": bool(np.isfinite(ell["diam"][fi])),
                    "dlc_pupil_x_px": round(float(ell["x"][fi]), 3) if np.isfinite(ell["x"][fi]) else float("nan"),
                    "dlc_pupil_y_px": round(float(ell["y"][fi]), 3) if np.isfinite(ell["y"][fi]) else float("nan"),
                    "dlc_pupil_diam_px": round(float(ell["diam"][fi]), 3) if np.isfinite(ell["diam"][fi]) else float("nan"),
                    "dlc_pupil_major_px": round(float(ell["major"][fi]), 3) if np.isfinite(ell["major"][fi]) else float("nan"),
                    "dlc_pupil_minor_px": round(float(ell["minor"][fi]), 3) if np.isfinite(ell["minor"][fi]) else float("nan"),
                    "dlc_pupil_angle_deg": round(float(ell["angle"][fi]), 3) if np.isfinite(ell["angle"][fi]) else float("nan"),
                    "dlc_raw_pupil_x_px": round(float(raw["x"][fi]), 3) if np.isfinite(raw["x"][fi]) else float("nan"),
                    "dlc_raw_pupil_y_px": round(float(raw["y"][fi]), 3) if np.isfinite(raw["y"][fi]) else float("nan"),
                    "dlc_raw_pupil_diam_px": round(float(raw["diam"][fi]), 3) if np.isfinite(raw["diam"][fi]) else float("nan"),
                })

        # Tier 3 Stratified Disagreement Pair Pool
        if args.tier3_per_video > 0:
            frames_arr = spec_df["frame"].to_numpy(int)
            d_ok = np.isfinite(ell["diam"])
            large_dis_m = spec_vis & d_ok & (
                (np.isfinite(err_diam) & (err_diam > args.disagree_px))
                | (np.isfinite(err_ctr) & (err_ctr > 10.0))
            )
            spec_only_m = spec_vis & (~d_ok) & (bg_br >= 1.5)
            dlc_only_m = (~spec_vis) & d_ok & (bg_br >= 1.5)

            # Prioritize largest errors in large_dis_m, randomized among one-sided dropouts
            dis_idx = np.where(large_dis_m)[0]
            if len(dis_idx):
                score_dis = np.nan_to_num(err_diam[dis_idx], nan=0.0) + np.nan_to_num(err_ctr[dis_idx], nan=0.0)
                dis_order = dis_idx[np.argsort(-score_dis)].tolist()
            else:
                dis_order = []
            so_order = rng.permutation(np.where(spec_only_m)[0]).tolist()
            do_order = rng.permutation(np.where(dlc_only_m)[0]).tolist()

            targets = [
                ("large_disagree", dis_order, 3),
                ("spec_only_dlc_dropout", so_order, 3),
                ("dlc_only_spec_blink", do_order, 2),
            ]
            min_gap_t3 = 600
            chosen_t3: List[Tuple[str, int]] = []
            used_t3: List[int] = []
            for dtype, cand_list, cap_n in targets:
                cnt = 0
                for fi in cand_list:
                    if cnt >= cap_n or len(chosen_t3) >= args.tier3_per_video:
                        break
                    fi = int(fi)
                    if all(abs(fi - p) >= min_gap_t3 for p in used_t3):
                        chosen_t3.append((dtype, fi))
                        used_t3.append(fi)
                        cnt += 1
            # Backfill up to tier3_per_video from remaining candidates
            for dtype, cand_list, _ in targets:
                if len(chosen_t3) >= args.tier3_per_video:
                    break
                for fi in cand_list:
                    fi = int(fi)
                    if all(abs(fi - p) >= min_gap_t3 for p in used_t3):
                        chosen_t3.append((dtype, fi))
                        used_t3.append(fi)
                        if len(chosen_t3) >= args.tier3_per_video:
                            break

            for dtype, fi in chosen_t3[: args.tier3_per_video]:
                s_ell = (float(sx[fi]), float(sy[fi]), float(smaj[fi]), float(smnr[fi]), float(sang[fi])) if spec_vis[fi] else None
                d_ell = (float(ell["x"][fi]), float(ell["y"][fi]), float(ell["major"][fi]), float(ell["minor"][fi]), float(ell["angle"][fi])) if d_ok[fi] else None
                tier3_pool.append({
                    "video_folder": sname,
                    "eye": eye,
                    "mouse": mouse,
                    "video_path": str(video_path),
                    "frame": int(frames_arr[fi]),
                    "time_s": round(float(time_s[fi]), 4) if math.isfinite(time_s[fi]) else float("nan"),
                    "disagreement_type": dtype,
                    "diam_err_px": round(float(err_diam[fi]), 3) if np.isfinite(err_diam[fi]) else float("nan"),
                    "center_err_px": round(float(err_ctr[fi]), 3) if np.isfinite(err_ctr[fi]) else float("nan"),
                    "spec_ell": s_ell,
                    "dlc_ell": d_ell,
                })

        med_str = f"{r_diam['median_abs_err']:.2f}" if math.isfinite(r_diam["median_abs_err"]) else "nan"
        p95_str = f"{r_diam['p95_abs_err']:.2f}" if math.isfinite(r_diam["p95_abs_err"]) else "nan"
        r_str = f"{r_diam['pearson_r']:.3f}" if math.isfinite(r_diam["pearson_r"]) else "nan"
        print(
            f"  {sname:8s} [{eye} | {mouse:6s}] n={n} | spec_vis={ep_row['spec_visible_pct']:5.1f}% "
            f"dlc_ell={ep_row['dlc_valid_pct']:5.1f}% dlc_cir={ep_row['dlc_cir_valid_pct']:5.1f}% | "
            f"diam med={med_str} px, p95={p95_str} px, r={r_str}"
        )

    # Save Tier 1 CSVs
    frame_df = pd.DataFrame(all_metric_rows)
    ep_df = pd.DataFrame(all_endpoint_rows)
    frame_df.to_csv(out_dir / "tier1_pupil_frame_metrics.csv", index=False)
    ep_df.to_csv(out_dir / "tier1_pupil_downstream_endpoints.csv", index=False)

    # Likelihood threshold sweep (sampled every 10th frame for fast exact trend)
    sweep_rows: List[Dict[str, Any]] = []
    for thr in (0.0, 0.2, 0.4, 0.6, 0.8):
        for eye_grp in ("LE", "RE"):
            cov_vals, med_errs, blink_ph = [], [], []
            for s_eye, s_parts, s_sd, s_vis, fw, fh in sweep_cache:
                if s_eye != eye_grp:
                    continue
                idx10 = np.arange(0, len(s_sd), 10)
                sub_parts = {k: v.iloc[idx10].reset_index(drop=True) for k, v in s_parts.items()}
                x_m, y_m, v_m, _ = _dedup_rim_arrays(sub_parts, len(idx10), thr)
                _, _, d_m, _, _, _, _ = _fit_ellipse_batch(x_m, y_m, v_m, 5, fw, fh)
                sd_10 = s_sd[idx10]
                sv_10 = s_vis[idx10]
                dok_10 = np.isfinite(d_m)
                cov_vals.append(100.0 * float(dok_10.mean()))
                both_10 = sv_10 & dok_10
                if int(both_10.sum()) >= 3:
                    med_errs.append(float(np.median(np.abs(sd_10[both_10] - d_m[both_10]))))
                if int((~sv_10).sum()) > 0:
                    blink_ph.append(100.0 * float(np.sum((~sv_10) & dok_10)) / int((~sv_10).sum()))
            sweep_rows.append({
                "likelihood_thresh": thr,
                "eye": eye_grp,
                "median_dlc_valid_pct": round(float(np.median(cov_vals)), 2) if cov_vals else None,
                "median_diam_abs_err_px": round(float(np.median(med_errs)), 3) if med_errs else None,
                "median_dlc_valid_during_spec_blink_pct": round(float(np.median(blink_ph)), 2) if blink_ph else None,
            })

    # Summary JSON split by cohort
    le_f = frame_df["eye"] == "LE"
    le_e = ep_df["eye"] == "LE"
    re_f = frame_df["eye"] == "RE"
    re_e = ep_df["eye"] == "RE"

    summary: Dict[str, Any] = {
        "assay": "pupil",
        "min_likelihood": float(args.min_likelihood),
        "disagree_px": float(args.disagree_px),
        "dlc_schema_note": "8 keypoints (bodypart1..8); bodypart1 and bodypart8 co-locate at upper rim and are deduplicated into 1 top landmark (7 distinct rim landmarks).",
        "cohorts": {
            "all_sessions": _summarize_group(frame_df, ep_df),
            "left_eye_LE": _summarize_group(frame_df[le_f], ep_df[le_e]),
            "right_eye_RE": _summarize_group(frame_df[re_f], ep_df[re_e]),
        },
        "likelihood_threshold_sweep": sweep_rows,
        "per_session_quick": [],
    }
    d_idx = frame_df[frame_df["metric"] == "pupil_diam_px"].set_index("session")
    c_idx = frame_df[frame_df["metric"] == "pupil_center_2d_px"].set_index("session")
    for _, erow in ep_df.iterrows():
        sn = str(erow["session"])
        dr = d_idx.loc[sn]
        cr = c_idx.loc[sn]
        summary["per_session_quick"].append({
            "session": sn,
            "eye": erow["eye"],
            "mouse": erow["mouse"],
            "date": erow["date"],
            "n_frames": int(erow["n_frames"]),
            "spec_visible_pct": erow["spec_visible_pct"],
            "dlc_valid_pct": erow["dlc_valid_pct"],
            "dlc_cir_valid_pct": erow["dlc_cir_valid_pct"],
            "dlc_raw_valid_pct": erow["dlc_raw_valid_pct"],
            "dlc_mean_likelihood": erow["dlc_mean_likelihood"],
            "diam_median_abs_err_px": dr["median_abs_err"],
            "diam_p95_abs_err_px": dr["p95_abs_err"],
            "diam_pearson_r": dr["pearson_r"],
            "center_median_err_px": cr["median_abs_err"],
            "spec_plr_constriction_pct": erow["spec_plr_constriction_pct"],
            "dlc_plr_constriction_pct": erow["dlc_plr_constriction_pct"],
        })

    (out_dir / "tier1_pupil_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    make_overview_plot(frame_df, ep_df, ecdf_samples, trace_examples, out_dir / "tier1_pupil_overview.png")

    # Export Tier 2 blinded raw frames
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

    # Export Tier 3 blinded A/B ellipse pairs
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
                a_ell = rec["spec_ell"] if a_src == "spec2track" else rec["dlc_ell"]
                b_ell = rec["spec_ell"] if b_src == "spec2track" else rec["dlc_ell"]
                pa = _draw_pupil_overlay(img, a_ell, "Method A")
                pb = _draw_pupil_overlay(img, b_ell, "Method B")
                sep = np.full((img.shape[0], 6, 3), 230, dtype=np.uint8)
                pair_id = f"pair_{i:04d}"
                rel = f"tier3_ab_pairs/{pair_id}.png"
                cv2.imwrite(str(t3_dir / rel), np.hstack([pa, sep, pb]))
                m3_rows.append({"pair_id": pair_id, "image_file": rel})
                k3_rec = {k: v for k, v in rec.items() if k not in ("video_path", "spec_ell", "dlc_ell")}
                k3_rows.append({"pair_id": pair_id, **k3_rec, "A_is": a_src, "B_is": b_src, "image_file": rel})
        finally:
            for cap in caps.values():
                cap.release()
        pd.DataFrame(m3_rows).to_csv(t3_dir / "tier3_blinded_manifest.csv", index=False)
        pd.DataFrame(k3_rows).to_csv(t3_dir / "tier3_key_DO_NOT_OPEN.csv", index=False)
        print(f"Exported {len(m3_rows)} Tier 3 blinded A/B pairs to {t3_dir}")

    print(f"[Pupil Tier1] Saved outputs to {out_dir}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Spec2Track Head-Fixed Pupil Tier 1 Concordance Benchmark")
    ap.add_argument("--pupil-dir", type=Path, default=Path("pupil"), help="Pupil sessions directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <pupil-dir>/benchmark_results)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Minimum DLC keypoint likelihood (default: 0.6)")
    ap.add_argument("--disagree-px", type=float, default=8.0, help="Diameter disagreement threshold in px (default: 8.0)")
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
