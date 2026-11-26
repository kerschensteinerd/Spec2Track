#!/usr/bin/env python3
"""
Spec2Track Benchmark Toolkit — Tier 1 Concordance & Tier 2/3 Blinded Exporter
===============================================================================

Compares a Spec2Track ``*_tracked.csv`` against a DeepLabCut (single- or
multi-animal), SLEAP (``.analysis.csv``), or generic pose-estimation CSV without
treating either tracker as ground truth.

Outputs
-------
- Tier 1 (always): full-recording agreement (``tier1_summary.json``,
  ``tier1_summary.csv``, ``tier1_frame_comparison.csv``, ``tier1_comparison_plot.png``),
  separating constant anatomical offset (``bias_median``) from dynamic tracking
  agreement (``r``, ``bias_corrected_rmse``, ``mae``, ``p95_abs_err``) and valid
  frame coverage.
- Tier 2 (optional ``--export-tier2 N --video ...``): stratified raw unannotated
  frames in randomized order for blinded human annotation (``tier2_human_frames/``,
  ``tier2_blinded_manifest.csv``, ``tier2_key_DO_NOT_OPEN.csv``).
- Tier 3 (optional ``--export-tier3 N --video ...``): identically styled,
  side-by-side ``Method A`` vs. ``Method B`` overlays on large-disagreement or
  one-sided-dropout frames with per-frame randomized A/B side assignment
  (``tier3_ab_pairs/``, ``tier3_blinded_manifest.csv``,
  ``tier3_key_DO_NOT_OPEN.csv``).

Examples
--------
Inspect schemas & detected bodyparts without running full analysis:
    python benchmark/eval_vs_dlc.py spec.csv dlc.csv --inspect

Run Tier 1 + export 60 Tier 2 human frames + 40 Tier 3 blinded A/B pairs:
    python benchmark/eval_vs_dlc.py spec_tracked.csv dlc_or_sleap.csv \\
        --video raw_video.avi --out-dir results/assay1 \\
        --export-tier2 60 --export-tier3 40
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Angle & numeric utilities
# ---------------------------------------------------------------------------

def wrap_180(deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in degrees to (-180, 180]."""
    arr = np.asarray(deg, dtype=float)
    wrapped = ((arr + 180.0) % 360.0) - 180.0
    if np.ndim(wrapped) == 0:
        if np.isfinite(wrapped) and wrapped <= -180.0:
            return 180.0
        return float(wrapped)
    wrapped = np.where(np.isfinite(wrapped) & (wrapped <= -180.0), 180.0, wrapped)
    return wrapped


def vector_angle_deg(
    x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray
) -> np.ndarray:
    """Angle in degrees (-180, 180] of vector (x0,y0) -> (x1,y1)."""
    return np.degrees(np.arctan2(y1 - y0, x1 - x0))


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation over finite paired values, or NaN if undefined."""
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return float("nan")
    aa = a[mask]
    bb = b[mask]
    if float(np.std(aa)) < 1e-12 or float(np.std(bb)) < 1e-12:
        return float("nan")
    r, _ = stats.pearsonr(aa, bb)
    return float(r)


def align_angle_polarity(
    spec_deg: np.ndarray, dlc_raw_deg: np.ndarray
) -> Tuple[np.ndarray, int]:
    """
    Pick sign (+1 or -1) on dlc_raw_deg yielding higher positive Pearson r
    with spec_deg after circular unwrapping around the median difference.
    """
    valid = np.isfinite(spec_deg) & np.isfinite(dlc_raw_deg)
    if int(valid.sum()) < 3:
        return dlc_raw_deg.copy(), 1

    best_sign = 1
    best_r = -2.0
    s_ref = spec_deg[valid]
    for sgn in (1, -1):
        d_cand = sgn * dlc_raw_deg[valid]
        # Shift circularly near spec median so ±180 wraps do not distort linear correlation
        offset = float(np.nanmedian(wrap_180(s_ref - d_cand)))
        d_aligned = s_ref - wrap_180(s_ref - (d_cand + offset))
        r = safe_pearson(s_ref, d_aligned)
        if np.isfinite(r) and r > best_r:
            best_r = r
            best_sign = sgn

    signed_dlc = best_sign * dlc_raw_deg
    # Unwrap each DLC sample cleanly onto the closest 360° branch to spec_deg where valid
    diff = wrap_180(spec_deg - signed_dlc)
    out = np.where(np.isfinite(spec_deg) & np.isfinite(signed_dlc), spec_deg - diff, signed_dlc)
    return out, best_sign


# ---------------------------------------------------------------------------
# Universal Pose CSV Loader (DLC single/multi, SLEAP .analysis.csv, generic)
# ---------------------------------------------------------------------------

def load_pose_csv(path: Path) -> Tuple[str, np.ndarray, Dict[str, pd.DataFrame]]:
    """
    Load a DLC single-animal, DLC multi-animal, SLEAP .analysis.csv, or flat CSV
    into ``(format_name, frame_index, {bodypart: DataFrame(x, y, likelihood)})``.
    """
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        head_rows: List[List[str]] = []
        for _ in range(5):
            try:
                head_rows.append(next(reader))
            except StopIteration:
                break

    if not head_rows:
        raise ValueError(f"Pose CSV is empty: {path}")

    r0 = (head_rows[0][0] if head_rows[0] else "").strip().lower()
    r1 = (head_rows[1][0] if len(head_rows) > 1 and head_rows[1] else "").strip().lower()
    r2 = (head_rows[2][0] if len(head_rows) > 2 and head_rows[2] else "").strip().lower()
    r3 = (head_rows[3][0] if len(head_rows) > 3 and head_rows[3] else "").strip().lower()

    # Multi-animal DLC: scorer / individuals / bodyparts / coords
    if r0 == "scorer" and r1 == "individuals" and r2 == "bodyparts" and r3 == "coords":
        df = pd.read_csv(path, header=[0, 1, 2, 3], index_col=0)
        frames = pd.to_numeric(pd.Index(df.index).astype(str).str.extract(r"(\d+)$")[0], errors="coerce")
        if frames.isna().any():
            frames = np.arange(len(df), dtype=int)
        else:
            frames = frames.to_numpy(dtype=int)
        parts: Dict[str, pd.DataFrame] = {}
        seen = set()
        for col in df.columns:
            _, ind, bp, _ = col
            key = f"{ind}__{bp}"
            if key in seen:
                continue
            seen.add(key)
            sub = df.xs((ind, bp), axis=1, level=[1, 2])
            parts[key] = _extract_xy_like(sub, len(df))
        return "dlc_multianimal", frames, parts

    # Single-animal DLC: scorer / bodyparts / coords
    if r0 == "scorer" and r1 == "bodyparts" and r2 == "coords":
        df = pd.read_csv(path, header=[0, 1, 2], index_col=0)
        frames = pd.to_numeric(pd.Index(df.index).astype(str).str.extract(r"(\d+)$")[0], errors="coerce")
        if frames.isna().any():
            frames = np.arange(len(df), dtype=int)
        else:
            frames = frames.to_numpy(dtype=int)
        parts = {}
        seen_bp = set()
        for col in df.columns:
            _, bp, _ = col
            if bp in seen_bp:
                continue
            seen_bp.add(bp)
            sub = df.xs(bp, axis=1, level=1)
            parts[str(bp)] = _extract_xy_like(sub, len(df))
        return "dlc_single", frames, parts

    # Flat CSV: SLEAP (.analysis.csv) or generic flat pose CSV
    df = pd.read_csv(path)
    cols = list(df.columns)
    if "frame_idx" in cols:
        frames = pd.to_numeric(df["frame_idx"], errors="coerce").fillna(-1).to_numpy(dtype=int)
    elif "frame" in cols:
        frames = pd.to_numeric(df["frame"], errors="coerce").fillna(-1).to_numpy(dtype=int)
    else:
        frames = np.arange(len(df), dtype=int)

    # Check SLEAP <bp>.x / <bp>.y / <bp>.score
    dot_x = [c for c in cols if c.endswith(".x")]
    if dot_x:
        parts = {}
        for cx in dot_x:
            bp = cx[:-2]
            cy = f"{bp}.y"
            cs = f"{bp}.score"
            if cy not in df.columns:
                continue
            x = pd.to_numeric(df[cx], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(df[cy], errors="coerce").to_numpy(dtype=float)
            finite_xy = np.isfinite(x) & np.isfinite(y)
            if cs in df.columns:
                sc = pd.to_numeric(df[cs], errors="coerce").to_numpy(dtype=float)
                # SLEAP often leaves per-node score blank when xy are valid; do not drop valid coords
                like = np.where(finite_xy & ~np.isfinite(sc), 1.0, sc)
                like = np.where(finite_xy, like, 0.0)
            else:
                like = np.where(finite_xy, 1.0, 0.0)
            parts[bp] = pd.DataFrame({"x": x, "y": y, "likelihood": like})
        if "track" in df.columns and np.any(pd.Series(frames).duplicated()):
            frames, parts = _deduplicate_by_frame(frames, parts)
        return "sleap_analysis", frames, parts

    # Generic flat <bp>_x / <bp>_y
    und_x = [c for c in cols if c.endswith("_x") and not c.endswith("_px_x")]
    if und_x:
        parts = {}
        for cx in und_x:
            bp = cx[:-2]
            cy = f"{bp}_y"
            if cy not in df.columns:
                continue
            x = pd.to_numeric(df[cx], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(df[cy], errors="coerce").to_numpy(dtype=float)
            finite_xy = np.isfinite(x) & np.isfinite(y)
            like = np.where(finite_xy, 1.0, 0.0)
            for cand in (f"{bp}_likelihood", f"{bp}_score", f"{bp}_conf"):
                if cand in df.columns:
                    sc = pd.to_numeric(df[cand], errors="coerce").to_numpy(dtype=float)
                    like = np.where(finite_xy & ~np.isfinite(sc), 1.0, np.where(finite_xy, sc, 0.0))
                    break
            parts[bp] = pd.DataFrame({"x": x, "y": y, "likelihood": like})
        return "generic_flat", frames, parts

    raise ValueError(f"Unrecognized pose CSV format in {path}; columns={cols[:10]}")


def _extract_xy_like(sub: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    # Handle MultiIndex columns returned by DataFrame.xs (last level holds coord name)
    sub_cols = {
        (str(c[-1]).strip().lower() if isinstance(c, tuple) else str(c).strip().lower()): c
        for c in sub.columns
    }
    x = pd.to_numeric(sub[sub_cols["x"]], errors="coerce").to_numpy(dtype=float) if "x" in sub_cols else np.full(n_rows, np.nan)
    y = pd.to_numeric(sub[sub_cols["y"]], errors="coerce").to_numpy(dtype=float) if "y" in sub_cols else np.full(n_rows, np.nan)
    finite_xy = np.isfinite(x) & np.isfinite(y)
    if "likelihood" in sub_cols:
        sc = pd.to_numeric(sub[sub_cols["likelihood"]], errors="coerce").to_numpy(dtype=float)
        like = np.where(finite_xy & ~np.isfinite(sc), 1.0, np.where(finite_xy, sc, 0.0))
    else:
        like = np.where(finite_xy, 1.0, 0.0)
    return pd.DataFrame({"x": x, "y": y, "likelihood": like})


def _deduplicate_by_frame(
    frames: np.ndarray, parts: Dict[str, pd.DataFrame]
) -> Tuple[np.ndarray, Dict[str, pd.DataFrame]]:
    """Keep the row with highest mean likelihood per frame index."""
    score_mat = np.column_stack([df["likelihood"].to_numpy(dtype=float) for df in parts.values()])
    row_score = np.nanmean(score_mat, axis=1)
    tmp = pd.DataFrame({"frame": frames, "row_idx": np.arange(len(frames)), "score": row_score})
    best_idx = tmp.sort_values("score", ascending=False).drop_duplicates("frame").sort_values("frame")["row_idx"].to_numpy(dtype=int)
    new_parts = {k: v.iloc[best_idx].reset_index(drop=True) for k, v in parts.items()}
    return frames[best_idx], new_parts


# ---------------------------------------------------------------------------
# Spec2Track Preset Detection & Mapping
# ---------------------------------------------------------------------------

def detect_assay_preset(spec_df: pd.DataFrame) -> str:
    cols = set(spec_df.columns)
    if "left_eye_rel_deg" in cols and "tail_0_x_px" in cols:
        return "zfish_larval_okr_tail"
    if "left_eye_rel_deg" in cols and "head_dx_px" in cols:
        return "zfish_adult_okr"
    if "pupil_diam_px" in cols:
        return "pupil"
    if "dunnart_x_cm" in cols:
        return "predation_dunnart"
    if "mouse_x_cm" in cols and "cricket_x_cm" in cols:
        return "predation_mouse"
    if "head_x_mm" in cols and "tail_0_x_mm" in cols:
        return "zfish_rheotaxis"
    if "z_cm" in cols and "pole_angle_deg" in cols:
        return "pole_descent"
    if "distance_to_shelter_cm" in cols and "in_shelter" in cols:
        return "looming"
    if "zone" in cols and "visible_light" in cols:
        return "h_box"
    if "visible_light" in cols and "x_cm" in cols:
        return "open_field"
    return "custom"


def _find_bp(parts: Dict[str, pd.DataFrame], *candidates: str) -> Optional[str]:
    lower_map = {k.lower(): k for k in parts}
    for cand in candidates:
        if cand in parts:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _bp_xy(
    parts: Dict[str, pd.DataFrame], name: Optional[str], frame_idx: np.ndarray, min_like: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, y, valid_bool) aligned onto frame_idx."""
    n = len(frame_idx)
    if not name or name not in parts:
        return np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    df = parts[name]
    x = df["x"].to_numpy(dtype=float)[frame_idx]
    y = df["y"].to_numpy(dtype=float)[frame_idx]
    like = df["likelihood"].to_numpy(dtype=float)[frame_idx]
    valid = np.isfinite(x) & np.isfinite(y) & (like >= min_like)
    return np.where(valid, x, np.nan), np.where(valid, y, np.nan), valid


def _centroid_xy(
    parts: Dict[str, pd.DataFrame], names: Sequence[str], frame_idx: np.ndarray, min_like: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, valids = [], [], []
    for nm in names:
        x, y, v = _bp_xy(parts, nm, frame_idx, min_like)
        xs.append(x)
        ys.append(y)
        valids.append(v)
    if not xs:
        n = len(frame_idx)
        return np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    xm = np.nanmean(np.vstack(xs), axis=0)
    ym = np.nanmean(np.vstack(ys), axis=0)
    # Require at least one valid bodypart (or all if <=2 given)
    n_valid = np.sum(np.vstack(valids), axis=0)
    req = len(names) if len(names) <= 2 else max(1, math.ceil(len(names) / 2))
    v = (n_valid >= req) & np.isfinite(xm) & np.isfinite(ym)
    return np.where(v, xm, np.nan), np.where(v, ym, np.nan), v


def _apply_homography(
    x: np.ndarray, y: np.ndarray, H: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.vstack([x, y, np.ones_like(x)])
    proj = H @ pts
    w = proj[2, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ox = proj[0, :] / w
        oy = proj[1, :] / w
    bad = ~np.isfinite(x) | ~np.isfinite(y) | (np.abs(w) < 1e-9)
    return np.where(bad, np.nan, ox), np.where(bad, np.nan, oy)


def _fit_vis_affine(
    sx: np.ndarray, sy: np.ndarray, dx: np.ndarray, dy: np.ndarray
) -> Optional[np.ndarray]:
    """Fit 2x3 affine matrix world -> px solely to draw cm/mm overlays on video frames."""
    mask = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(dx) & np.isfinite(dy)
    if int(mask.sum()) < 10:
        return None
    src = np.column_stack([sx[mask], sy[mask], np.ones(int(mask.sum()))])
    tx, _, _, _ = np.linalg.lstsq(src, dx[mask], rcond=None)
    ty, _, _, _ = np.linalg.lstsq(src, dy[mask], rcond=None)
    return np.vstack([tx, ty])


# ---------------------------------------------------------------------------
# Metric Evaluation
# ---------------------------------------------------------------------------

def _scalar_summary(
    name: str,
    unit: str,
    spec_val: np.ndarray,
    dlc_val: np.ndarray,
    disagree_thresh: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    n = len(spec_val)
    sv = np.isfinite(spec_val)
    dv = np.isfinite(dlc_val)
    bv = sv & dv

    diff = np.where(bv, spec_val - dlc_val, np.nan)
    abs_err = np.abs(diff)
    if int(bv.sum()) >= 1:
        bias_med = float(np.nanmedian(diff[bv]))
        bias_mean = float(np.nanmean(diff[bv]))
        sd_diff = float(np.nanstd(diff[bv], ddof=1)) if int(bv.sum()) > 1 else 0.0
        dyn = diff[bv] - bias_med
        summary: Dict[str, Any] = {
            "metric": name,
            "kind": "scalar",
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": round(safe_pearson(spec_val, dlc_val), 4),
            "bias_median": round(bias_med, 4),
            "bias_mean": round(bias_mean, 4),
            "raw_rmse": round(float(np.sqrt(np.mean(diff[bv] ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(dyn ** 2))), 4),
            "mae": round(float(np.mean(np.abs(dyn))), 4),
            "median_abs_err": round(float(np.median(np.abs(dyn))), 4),
            "p95_abs_err": round(float(np.percentile(np.abs(dyn), 95)), 4),
            "loa_low": round(bias_mean - 1.96 * sd_diff, 4),
            "loa_high": round(bias_mean + 1.96 * sd_diff, 4),
            "disagree_thresh": float(disagree_thresh),
        }
        err_series = np.where(bv, np.abs(diff - bias_med), np.nan)
    else:
        summary = {
            "metric": name,
            "kind": "scalar",
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": 0.0,
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "bias_mean": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
            "loa_low": float("nan"),
            "loa_high": float("nan"),
            "disagree_thresh": float(disagree_thresh),
        }
        err_series = np.full(n, np.nan)

    disagree_mask = (bv & (err_series > disagree_thresh)) | (sv ^ dv)
    summary["n_disagree_frames"] = int(disagree_mask.sum())
    if extra:
        summary.update(extra)
    return summary, err_series, disagree_mask


def _distance_2d_summary(
    name: str,
    unit: str,
    sx: np.ndarray,
    sy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    disagree_thresh: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    n = len(sx)
    sv = np.isfinite(sx) & np.isfinite(sy)
    dv = np.isfinite(dx) & np.isfinite(dy)
    bv = sv & dv

    dist = np.where(bv, np.hypot(sx - dx, sy - dy), np.nan)
    if int(bv.sum()) >= 1:
        bx = float(np.nanmedian((sx - dx)[bv]))
        by = float(np.nanmedian((sy - dy)[bv]))
        bc_dist = np.hypot((sx - dx)[bv] - bx, (sy - dy)[bv] - by)
        r_x = safe_pearson(sx, dx)
        r_y = safe_pearson(sy, dy)
        r_mean = float(np.nanmean([r_x, r_y]))
        summary: Dict[str, Any] = {
            "metric": name,
            "kind": "position_2d",
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": round(r_mean, 4),
            "bias_median": round(float(math.hypot(bx, by)), 4),
            "bias_mean": float("nan"),
            "raw_rmse": round(float(np.sqrt(np.mean(dist[bv] ** 2))), 4),
            "bias_corrected_rmse": round(float(np.sqrt(np.mean(bc_dist ** 2))), 4),
            "mae": round(float(np.mean(dist[bv])), 4),
            "median_abs_err": round(float(np.median(dist[bv])), 4),
            "p95_abs_err": round(float(np.percentile(dist[bv], 95)), 4),
            "loa_low": float("nan"),
            "loa_high": float("nan"),
            "disagree_thresh": float(disagree_thresh),
        }
    else:
        summary = {
            "metric": name,
            "kind": "position_2d",
            "unit": unit,
            "n_frames": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": 0.0,
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "bias_mean": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
            "loa_low": float("nan"),
            "loa_high": float("nan"),
            "disagree_thresh": float(disagree_thresh),
        }
    disagree_mask = (bv & (dist > disagree_thresh)) | (sv ^ dv)
    summary["n_disagree_frames"] = int(disagree_mask.sum())
    if extra:
        summary.update(extra)
    return summary, dist, disagree_mask


# ---------------------------------------------------------------------------
# Assay-specific evaluation builders
# ---------------------------------------------------------------------------

def evaluate_okr(
    spec_df: pd.DataFrame,
    parts: Dict[str, pd.DataFrame],
    dlc_idx: np.ndarray,
    min_like: float,
    disagree_deg: Optional[float],
    disagree_px: float,
    preset: str,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    comp = pd.DataFrame({"frame": spec_df["frame"].to_numpy(dtype=int)})
    if "time_s" in spec_df.columns:
        comp["time_s"] = spec_df["time_s"].to_numpy(dtype=float)

    l_bot = _find_bp(parts, "L_Eye_Bottom", "L_eye_bottom", "left_eye_post", "L_Eye_Post")
    l_top = _find_bp(parts, "L_Eye_Top", "L_eye_top", "left_eye_ant", "L_Eye_Ant")
    r_bot = _find_bp(parts, "R_Eye_Bottom", "R_eye_bottom", "right_eye_post", "R_Eye_Post")
    r_top = _find_bp(parts, "R_Eye_Top", "R_eye_top", "right_eye_ant", "R_Eye_Ant")
    h_ctr = _find_bp(parts, "Head_Center", "head_center")
    h_top = _find_bp(parts, "Head_Top", "head_top", "Nose", "Mouth_Top")

    hc_x, hc_y, hc_v = _bp_xy(parts, h_ctr, dlc_idx, min_like)
    ht_x, ht_y, ht_v = _bp_xy(parts, h_top, dlc_idx, min_like)
    head_valid = hc_v & ht_v
    head_ang = np.where(head_valid, vector_angle_deg(hc_x, hc_y, ht_x, ht_y), 0.0)

    deg_thresh = 10.0 if disagree_deg is None else float(disagree_deg)
    disagree_map: Dict[str, np.ndarray] = {}
    eye_angles_dlc: Dict[str, np.ndarray] = {}
    vis_spec_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    vis_dlc_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    if "head_x_px" in spec_df.columns and "head_y_px" in spec_df.columns:
        vis_spec_pts["head"] = (
            spec_df["head_x_px"].to_numpy(dtype=float),
            spec_df["head_y_px"].to_numpy(dtype=float),
        )
    if hc_v.any():
        vis_dlc_pts["head"] = (hc_x, hc_y)

    for side, bot_bp, top_bp, spec_ang_col, spec_cx_col, spec_cy_col, spec_ax_col, spec_ay_col, spec_px_col, spec_py_col in [
        (
            "left", l_bot, l_top, "left_eye_rel_deg",
            "left_eye_x_px", "left_eye_y_px",
            "left_eye_ant_x_px", "left_eye_ant_y_px",
            "left_eye_post_x_px", "left_eye_post_y_px",
        ),
        (
            "right", r_bot, r_top, "right_eye_rel_deg",
            "right_eye_x_px", "right_eye_y_px",
            "right_eye_ant_x_px", "right_eye_ant_y_px",
            "right_eye_post_x_px", "right_eye_post_y_px",
        ),
    ]:
        bx, by, bv = _bp_xy(parts, bot_bp, dlc_idx, min_like)
        tx, ty, tv = _bp_xy(parts, top_bp, dlc_idx, min_like)
        ev = bv & tv & (head_valid if (h_ctr and h_top) else True)
        if spec_ax_col in spec_df.columns:
            vis_spec_pts[f"{side}_ant"] = (spec_df[spec_ax_col].to_numpy(dtype=float), spec_df[spec_ay_col].to_numpy(dtype=float))
            vis_spec_pts[f"{side}_post"] = (spec_df[spec_px_col].to_numpy(dtype=float), spec_df[spec_py_col].to_numpy(dtype=float))
        vis_spec_pts[f"{side}_ctr"] = (spec_df[spec_cx_col].to_numpy(dtype=float), spec_df[spec_cy_col].to_numpy(dtype=float))
        vis_dlc_pts[f"{side}_ant"] = (tx, ty)
        vis_dlc_pts[f"{side}_post"] = (bx, by)
        vis_dlc_pts[f"{side}_ctr"] = (0.5 * (bx + tx), 0.5 * (by + ty))

        raw_ang = np.where(ev, wrap_180(vector_angle_deg(bx, by, tx, ty) - head_ang), np.nan)
        spec_ang = pd.to_numeric(spec_df[spec_ang_col], errors="coerce").to_numpy(dtype=float)
        # Respect Spec2Track validity states if present
        if "eye_tracking_state" in spec_df.columns:
            bad_state = spec_df["eye_tracking_state"].astype(str).isin(["flash", "occluded", "struggle", "not_present", "absent"])
            spec_ang = np.where(bad_state, np.nan, spec_ang)

        dlc_aligned, sgn = align_angle_polarity(spec_ang, raw_ang)
        eye_angles_dlc[side] = dlc_aligned
        comp[f"spec_{side}_eye_deg"] = spec_ang
        comp[f"dlc_{side}_eye_deg"] = dlc_aligned

        sm, err, dm = _scalar_summary(
            f"{side}_eye_angle_deg", "deg", spec_ang, dlc_aligned, deg_thresh,
            extra={"dlc_angle_sign": sgn, "dlc_poles": f"{bot_bp}->{top_bp}"},
        )
        comp[f"{side}_eye_angle_err_deg"] = err
        summaries.append(sm)
        disagree_map[f"{side}_eye_angle_deg"] = dm

        # Eye center position error in px
        scx, scy = vis_spec_pts[f"{side}_ctr"]
        dcx, dcy = vis_dlc_pts[f"{side}_ctr"]
        sm_px, err_px, dm_px = _distance_2d_summary(
            f"{side}_eye_center_px", "px", scx, scy, dcx, dcy, disagree_px
        )
        comp[f"{side}_eye_center_err_px"] = err_px
        summaries.append(sm_px)

    if "conjugate_eye_angle_deg" in spec_df.columns and "left" in eye_angles_dlc and "right" in eye_angles_dlc:
        spec_conj = pd.to_numeric(spec_df["conjugate_eye_angle_deg"], errors="coerce").to_numpy(dtype=float)
        dlc_conj = 0.5 * (eye_angles_dlc["left"] + eye_angles_dlc["right"])
        comp["spec_conjugate_eye_deg"] = spec_conj
        comp["dlc_conjugate_eye_deg"] = dlc_conj
        sm_c, err_c, dm_c = _scalar_summary("conjugate_eye_angle_deg", "deg", spec_conj, dlc_conj, deg_thresh)
        comp["conjugate_eye_err_deg"] = err_c
        summaries.append(sm_c)
        disagree_map["conjugate_eye_angle_deg"] = dm_c

    if preset == "zfish_larval_okr_tail" and "tail_8_x_px" in spec_df.columns:
        t_end = _find_bp(parts, "Tail_End", "tail_end", "tail_tip", "Tail_Tip")
        if t_end:
            stx = pd.to_numeric(spec_df["tail_8_x_px"], errors="coerce").to_numpy(dtype=float)
            sty = pd.to_numeric(spec_df["tail_8_y_px"], errors="coerce").to_numpy(dtype=float)
            dtx, dty, _ = _bp_xy(parts, t_end, dlc_idx, min_like)
            sm_t, err_t, dm_t = _distance_2d_summary("tail_tip_px", "px", stx, sty, dtx, dty, disagree_px)
            comp["tail_tip_err_px"] = err_t
            summaries.append(sm_t)
            disagree_map["tail_tip_px"] = dm_t

    vis_bundle = {"kind": "okr", "spec": vis_spec_pts, "dlc": vis_dlc_pts}
    return summaries, comp, disagree_map, vis_bundle


def evaluate_pupil(
    spec_df: pd.DataFrame,
    parts: Dict[str, pd.DataFrame],
    dlc_idx: np.ndarray,
    min_like: float,
    dlc_bps: Optional[List[str]],
    disagree_px: float,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    comp = pd.DataFrame({"frame": spec_df["frame"].to_numpy(dtype=int)})
    if "time_s" in spec_df.columns:
        comp["time_s"] = spec_df["time_s"].to_numpy(dtype=float)

    if dlc_bps:
        bps = dlc_bps
    else:
        bps = [k for k in parts if "pupil" in k.lower()]
        if len(bps) < 2:
            bps = [k for k in parts if any(t in k.lower() for t in ("top", "bot", "left", "right", "rim", "n", "s", "e", "w"))]
        if not bps:
            bps = list(parts.keys())

    xs, ys, valids = [], [], []
    for bp in bps:
        x, y, v = _bp_xy(parts, bp, dlc_idx, min_like)
        xs.append(x)
        ys.append(y)
        valids.append(v)

    xmat = np.vstack(xs)
    ymat = np.vstack(ys)
    vmat = np.vstack(valids)
    min_pts = min(len(bps), max(2, len(bps) // 2))
    dlc_valid = np.sum(vmat, axis=0) >= min_pts
    dcx = np.where(dlc_valid, np.nanmean(xmat, axis=0), np.nan)
    dcy = np.where(dlc_valid, np.nanmean(ymat, axis=0), np.nan)
    # Estimate equivalent diameter as 2 * median distance from center to rim points
    radii = np.hypot(xmat - dcx[None, :], ymat - dcy[None, :])
    d_diam = np.where(dlc_valid, 2.0 * np.nanmedian(radii, axis=0), np.nan)

    s_diam = pd.to_numeric(spec_df["pupil_diam_px"], errors="coerce").to_numpy(dtype=float)
    sx = pd.to_numeric(spec_df["pupil_x_px"], errors="coerce").to_numpy(dtype=float)
    sy = pd.to_numeric(spec_df["pupil_y_px"], errors="coerce").to_numpy(dtype=float)

    comp["spec_pupil_diam_px"] = s_diam
    comp["dlc_pupil_diam_px"] = d_diam
    comp["spec_pupil_x_px"] = sx
    comp["spec_pupil_y_px"] = sy
    comp["dlc_pupil_x_px"] = dcx
    comp["dlc_pupil_y_px"] = dcy

    thresh_d = 5.0 if disagree_px == 25.0 else float(disagree_px)
    sm_d, err_d, dm_d = _scalar_summary("pupil_diam_px", "px", s_diam, d_diam, thresh_d, extra={"dlc_bodyparts": bps})
    sm_c, err_c, dm_c = _distance_2d_summary("pupil_center_px", "px", sx, sy, dcx, dcy, max(8.0, thresh_d * 1.5))
    comp["pupil_diam_err_px"] = err_d
    comp["pupil_center_err_px"] = err_c

    vis_bundle = {
        "kind": "point",
        "spec_xy": (sx, sy),
        "dlc_xy": (dcx, dcy),
    }
    return [sm_d, sm_c], comp, {"pupil_diam_px": dm_d, "pupil_center_px": dm_c}, vis_bundle


def evaluate_position_preset(
    preset: str,
    spec_df: pd.DataFrame,
    parts: Dict[str, pd.DataFrame],
    dlc_idx: np.ndarray,
    min_like: float,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    comp = pd.DataFrame({"frame": spec_df["frame"].to_numpy(dtype=int)})
    if "time_s" in spec_df.columns:
        comp["time_s"] = spec_df["time_s"].to_numpy(dtype=float)

    mapping = json.loads(Path(args.mapping).read_text()) if args.mapping else {}

    H: Optional[np.ndarray] = None
    if args.homography:
        h_raw = json.loads(Path(args.homography).read_text())
        H = np.asarray(h_raw["H"] if isinstance(h_raw, dict) and "H" in h_raw else h_raw, dtype=float)
    elif "homography" in mapping:
        H = np.asarray(mapping["homography"], dtype=float)

    px_per_unit = args.px_per_unit if args.px_per_unit is not None else mapping.get("px_per_unit")

    # Resolve Spec2Track (x, y) & unit
    if args.spec_x and args.spec_y:
        sx_col, sy_col = args.spec_x, args.spec_y
        unit = "unit"
    elif "position_pair" in mapping:
        sx_col, sy_col = mapping["position_pair"]["spec_x"], mapping["position_pair"]["spec_y"]
        unit = mapping["position_pair"].get("unit", "cm")
    elif preset in ("open_field", "h_box", "looming"):
        sx_col, sy_col, unit = "x_cm", "y_cm", "cm"
    elif preset == "predation_mouse":
        sx_col, sy_col, unit = "mouse_x_cm", "mouse_y_cm", "cm"
    elif preset == "predation_dunnart":
        sx_col, sy_col, unit = "dunnart_x_cm", "dunnart_y_cm", "cm"
    elif preset == "zfish_rheotaxis":
        sx_col, sy_col, unit = "head_x_mm", "head_y_mm", "mm"
    elif preset == "pole_descent":
        sx_col, sy_col, unit = "u_px", "v_px", "px"
    else:
        raise ValueError("For custom CSV schemas, supply --spec-x/--spec-y and --dlc-bodyparts (or --mapping JSON).")

    if args.dlc_bodyparts:
        bps = [b.strip() for b in args.dlc_bodyparts.split(",") if b.strip()]
    elif "position_pair" in mapping:
        bps = list(mapping["position_pair"]["dlc_bodyparts"])
    else:
        # Reasonable heuristic for common arena DLC skeletons (prefer center/torso/neck/head, exclude object/cricket)
        non_obj = [k for k in parts if not any(tok in k.lower() for tok in ("object", "cricket", "prey", "arena", "corner", "shelter", "tail"))]
        bps = non_obj if non_obj else list(parts.keys())

    sx = pd.to_numeric(spec_df[sx_col], errors="coerce").to_numpy(dtype=float)
    sy = pd.to_numeric(spec_df[sy_col], errors="coerce").to_numpy(dtype=float)
    dx_px, dy_px, dv = _centroid_xy(parts, bps, dlc_idx, min_like)

    if H is not None:
        dx, dy = _apply_homography(dx_px, dy_px, H)
        coord_mode = "homography"
        H_inv = np.linalg.inv(H)
        spec_px_x, spec_px_y = _apply_homography(sx, sy, H_inv)
    elif px_per_unit is not None and px_per_unit > 0:
        dx, dy = dx_px / float(px_per_unit), dy_px / float(px_per_unit)
        coord_mode = f"scaled({px_per_unit}px/{unit})"
        spec_px_x, spec_px_y = sx * float(px_per_unit), sy * float(px_per_unit)
    elif unit == "px":
        dx, dy = dx_px, dy_px
        coord_mode = "raw_px"
        spec_px_x, spec_px_y = sx, sy
    else:
        # Compare in world units only if Spec2Track also includes pixel coords, or fit affine world<->px if uncalibrated
        # Note clearly in summary JSON if affine alignment was estimated
        aff_w2px = _fit_vis_affine(sx, sy, dx_px, dy_px)
        aff_px2w = _fit_vis_affine(dx_px, dy_px, sx, sy)
        if aff_px2w is not None:
            pts = np.vstack([dx_px, dy_px, np.ones_like(dx_px)])
            dx = np.where(dv, aff_px2w[0] @ pts, np.nan)
            dy = np.where(dv, aff_px2w[1] @ pts, np.nan)
            coord_mode = "fitted_affine_px_to_world"
        else:
            dx, dy = dx_px, dy_px
            coord_mode = "uncalibrated_px_mismatch_warn"
        if aff_w2px is not None:
            pts_s = np.vstack([sx, sy, np.ones_like(sx)])
            spec_px_x = np.where(np.isfinite(sx), aff_w2px[0] @ pts_s, np.nan)
            spec_px_y = np.where(np.isfinite(sy), aff_w2px[1] @ pts_s, np.nan)
        else:
            spec_px_x, spec_px_y = np.full_like(sx, np.nan), np.full_like(sy, np.nan)

    comp[f"spec_{sx_col}"] = sx
    comp[f"spec_{sy_col}"] = sy
    comp["dlc_x"] = dx
    comp["dlc_y"] = dy

    default_thresh = args.disagree_thresh if args.disagree_thresh is not None else (5.0 if unit == "mm" else (25.0 if unit == "px" else 2.0))
    sm, err, dm = _distance_2d_summary(
        f"position_{unit}", unit, sx, sy, dx, dy, float(default_thresh),
        extra={"dlc_bodyparts": bps, "coord_mapping": coord_mode},
    )
    comp[f"position_err_{unit}"] = err

    vis_bundle = {"kind": "point", "spec_xy": (spec_px_x, spec_px_y), "dlc_xy": (dx_px, dy_px)}
    return [sm], comp, {f"position_{unit}": dm}, vis_bundle


# ---------------------------------------------------------------------------
# Plotting & Tier 2 / Tier 3 Blinded Exporters
# ---------------------------------------------------------------------------

def plot_tier1_summary(
    summaries: List[Dict[str, Any]],
    comp: pd.DataFrame,
    out_png: Path,
    preset: str,
) -> None:
    """Create a 2x2 diagnostic summary PNG comparing Spec2Track and DLC/SLEAP."""
    primary = summaries[0]
    metric = primary["metric"]
    unit = primary["unit"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    t = comp["time_s"].to_numpy(dtype=float) if "time_s" in comp.columns else comp["frame"].to_numpy(dtype=float)
    xlabel = "Time (s)" if "time_s" in comp.columns else "Frame"

    # Pick trace columns for Panel A/B/C
    spec_cols = [c for c in comp.columns if c.startswith("spec_")]
    dlc_cols = [c for c in comp.columns if c.startswith("dlc_")]
    err_cols = [c for c in comp.columns if c.endswith(f"_{unit}") or "_err_" in c]

    ax0, ax1, ax2, ax3 = axes.flat
    if primary["kind"] == "scalar" and spec_cols and dlc_cols:
        sc_col = next((c for c in spec_cols if metric.split("_")[0] in c), spec_cols[0])
        dc_col = next((c for c in dlc_cols if metric.split("_")[0] in c), dlc_cols[0])
        s = comp[sc_col].to_numpy(dtype=float)
        d = comp[dc_col].to_numpy(dtype=float)
        mask = np.isfinite(s) & np.isfinite(d)

        ax0.plot(t, d, lw=1.0, alpha=0.75, color="#D95F02", label="DLC / SLEAP")
        ax0.plot(t, s, lw=1.1, alpha=0.85, color="#1B9E77", label="Spec2Track")
        ax0.set_title(f"{preset}: {metric} trace (r={primary['pearson_r']})")
        ax0.set_xlabel(xlabel)
        ax0.set_ylabel(f"{metric} ({unit})")
        ax0.legend(frameon=False, fontsize=8)

        if int(mask.sum()) > 1:
            ax1.scatter(d[mask], s[mask], s=8, alpha=0.35, color="#2C7FB8")
            lo = float(min(np.min(d[mask]), np.min(s[mask])))
            hi = float(max(np.max(d[mask]), np.max(s[mask])))
            bias = primary["bias_median"]
            ax1.plot([lo, hi], [lo, hi], "--", color="gray", lw=1, label="y = x")
            ax1.plot([lo, hi], [lo + bias, hi + bias], "-", color="#E7298A", lw=1.2, label=f"y = x + {bias:.2f}")
            ax1.legend(frameon=False, fontsize=8)
        ax1.set_title("Pointwise Scatter & Offset")
        ax1.set_xlabel(f"DLC / SLEAP ({unit})")
        ax1.set_ylabel(f"Spec2Track ({unit})")

        if int(mask.sum()) > 1:
            mean_v = 0.5 * (s[mask] + d[mask])
            diff_v = s[mask] - d[mask]
            ax2.scatter(mean_v, diff_v, s=8, alpha=0.35, color="#7570B3")
            ax2.axhline(primary["bias_mean"], color="black", lw=1.2, label=f"Mean={primary['bias_mean']:.2f}")
            ax2.axhline(primary["loa_low"], color="crimson", ls="--", lw=1, label=f"95% LoA [{primary['loa_low']:.2f}, {primary['loa_high']:.2f}]")
            ax2.axhline(primary["loa_high"], color="crimson", ls="--", lw=1)
            ax2.legend(frameon=False, fontsize=8)
        ax2.set_title("Bland-Altman Agreement")
        ax2.set_xlabel(f"Mean ({unit})")
        ax2.set_ylabel(f"Spec2Track - DLC ({unit})")
    else:
        # 2D position preset
        err_c = next((c for c in comp.columns if "_err_" in c), None)
        if err_c:
            ev = comp[err_c].to_numpy(dtype=float)
            ax0.plot(t, ev, lw=1.0, color="#1B9E77")
            ax0.axhline(primary["disagree_thresh"], color="crimson", ls="--", lw=1, label=f"Thresh={primary['disagree_thresh']} {unit}")
            ax0.legend(frameon=False, fontsize=8)
        ax0.set_title(f"{preset}: {metric} discrepancy over time")
        ax0.set_xlabel(xlabel)
        ax0.set_ylabel(f"Distance ({unit})")

        if len(spec_cols) >= 2 and len(dlc_cols) >= 2:
            ax1.plot(comp[dlc_cols[0]], comp[dlc_cols[1]], lw=0.9, alpha=0.6, color="#D95F02", label="DLC / SLEAP")
            ax1.plot(comp[spec_cols[0]], comp[spec_cols[1]], lw=1.0, alpha=0.8, color="#1B9E77", label="Spec2Track")
            ax1.legend(frameon=False, fontsize=8)
            ax1.set_aspect("equal", adjustable="datalim")
        ax1.set_title("2D Trajectory Overlay")
        ax1.set_xlabel(f"X ({unit})")
        ax1.set_ylabel(f"Y ({unit})")

        if err_c:
            vals = comp[err_c].dropna().to_numpy(dtype=float)
            if len(vals):
                svals = np.sort(vals)
                ax2.plot(svals, np.linspace(0, 100, len(svals)), lw=1.5, color="#7570B3")
                ax2.axvline(primary["median_abs_err"], color="black", ls=":", label=f"Med={primary['median_abs_err']:.2f}")
                ax2.axvline(primary["p95_abs_err"], color="crimson", ls="--", label=f"P95={primary['p95_abs_err']:.2f}")
                ax2.legend(frameon=False, fontsize=8)
        ax2.set_title("Error Cumulative Distribution")
        ax2.set_xlabel(f"Error ({unit})")
        ax2.set_ylabel("Percentile (%)")

    # Panel D: Coverage comparison across all evaluated metrics
    m_names = [s["metric"] for s in summaries]
    y_pos = np.arange(len(m_names))
    h = 0.35
    ax3.barh(y_pos - h / 2, [s["spec_valid_pct"] for s in summaries], height=h, color="#1B9E77", label="Spec2Track valid %")
    ax3.barh(y_pos + h / 2, [s["dlc_valid_pct"] for s in summaries], height=h, color="#D95F02", label="DLC/SLEAP valid %")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(m_names, fontsize=8)
    ax3.set_xlim(0, 105)
    ax3.set_xlabel("Valid Frame Coverage (%)")
    ax3.set_title("Coverage & Rescued Frames")
    ax3.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _derive_strata(spec_df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in ("stim_epoch", "visible_light", "water_flow", "zone", "tracking_state") if c in spec_df.columns]
    if not cols:
        return np.array(["all"] * len(spec_df), dtype=object)
    strata = spec_df[cols[0]].astype(str)
    for c in cols[1:2]:
        strata = strata + "|" + spec_df[c].astype(str)
    return strata.to_numpy(dtype=object)


def export_tier2_frames(
    spec_df: pd.DataFrame,
    video_path: Path,
    out_dir: Path,
    n_samples: int,
    seed: int,
) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    strata = _derive_strata(spec_df)
    uniq, counts = np.unique(strata, return_counts=True)
    frames = spec_df["frame"].to_numpy(dtype=int)
    times = spec_df["time_s"].to_numpy(dtype=float) if "time_s" in spec_df.columns else np.full(len(frames), np.nan)

    # Allocate stratified counts proportionally (minimum 1 per stratum where n_samples >= len(uniq))
    quotas = {u: max(1, int(round(n_samples * cnt / len(strata)))) for u, cnt in zip(uniq, counts)}
    chosen_idx: List[int] = []
    for u in uniq:
        pool = np.where(strata == u)[0]
        k = min(len(pool), quotas[u])
        pick = rng.choice(pool, size=k, replace=False)
        chosen_idx.extend(pick.tolist())

    if len(chosen_idx) > n_samples:
        chosen_idx = rng.choice(chosen_idx, size=n_samples, replace=False).tolist()
    elif len(chosen_idx) < n_samples:
        rem = np.setdiff1d(np.arange(len(frames)), np.array(chosen_idx, dtype=int))
        if len(rem) > 0:
            extra = rng.choice(rem, size=min(len(rem), n_samples - len(chosen_idx)), replace=False)
            chosen_idx.extend(extra.tolist())

    # Randomize presentation order for blinding
    rng.shuffle(chosen_idx)

    img_dir = out_dir / "tier2_human_frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Tier 2 export: {video_path}")

    manifest_rows = []
    key_rows = []
    for i, ridx in enumerate(chosen_idx, start=1):
        fnum = int(frames[ridx])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
        ok, img = cap.read()
        if not ok or img is None:
            continue
        item_id = f"item_{i:04d}"
        rel_file = f"tier2_human_frames/{item_id}.png"
        cv2.imwrite(str(out_dir / rel_file), img)
        manifest_rows.append({"item_id": item_id, "image_file": rel_file})
        key_rows.append({
            "item_id": item_id,
            "frame": fnum,
            "time_s": "" if not np.isfinite(times[ridx]) else round(float(times[ridx]), 4),
            "stratum": str(strata[ridx]),
            "image_file": rel_file,
        })
    cap.release()

    manifest_p = out_dir / "tier2_blinded_manifest.csv"
    key_p = out_dir / "tier2_key_DO_NOT_OPEN.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_p, index=False)
    pd.DataFrame(key_rows).to_csv(key_p, index=False)
    return manifest_p, key_p


def _draw_identical_overlay(
    img: np.ndarray,
    vis_bundle: Dict[str, Any],
    row_idx: int,
    source: str,
    panel_label: str,
) -> np.ndarray:
    """Draw identically styled neutral overlays for Spec2Track or DLC (zero method clues)."""
    out = img.copy()
    h, w = out.shape[:2]
    has_track = False

    if vis_bundle["kind"] == "okr":
        pts = vis_bundle["spec"] if source == "spec2track" else vis_bundle["dlc"]
        for side, col in (("left", (255, 255, 0)), ("right", (0, 215, 255))):
            ax_k, px_k, cx_k = f"{side}_ant", f"{side}_post", f"{side}_ctr"
            if ax_k in pts and px_k in pts:
                ax, ay = pts[ax_k][0][row_idx], pts[ax_k][1][row_idx]
                px_, py_ = pts[px_k][0][row_idx], pts[px_k][1][row_idx]
                if np.isfinite(ax) and np.isfinite(ay) and np.isfinite(px_) and np.isfinite(py_):
                    p0 = (int(round(px_)), int(round(py_)))
                    p1 = (int(round(ax)), int(round(ay)))
                    cv2.line(out, p0, p1, col, 2, cv2.LINE_AA)
                    cv2.circle(out, p0, 4, col, -1, cv2.LINE_AA)
                    cv2.circle(out, p1, 4, col, -1, cv2.LINE_AA)
                    has_track = True
            if cx_k in pts:
                cx, cy = pts[cx_k][0][row_idx], pts[cx_k][1][row_idx]
                if np.isfinite(cx) and np.isfinite(cy):
                    cv2.circle(out, (int(round(cx)), int(round(cy))), 5, col, 1, cv2.LINE_AA)
                    has_track = True
        if "head" in pts:
            hx, hy = pts["head"][0][row_idx], pts["head"][1][row_idx]
            if np.isfinite(hx) and np.isfinite(hy):
                cv2.circle(out, (int(round(hx)), int(round(hy))), 4, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        xy = vis_bundle["spec_xy"] if source == "spec2track" else vis_bundle["dlc_xy"]
        x, y = xy[0][row_idx], xy[1][row_idx]
        if np.isfinite(x) and np.isfinite(y):
            pt = (int(round(x)), int(round(y)))
            cv2.circle(out, pt, 10, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(out, pt, (0, 215, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            has_track = True

    if not has_track:
        cv2.putText(out, "[No valid track]", (18, max(58, h // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2, cv2.LINE_AA)

    cv2.rectangle(out, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(out, panel_label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    return out


def export_tier3_pairs(
    spec_df: pd.DataFrame,
    comp: pd.DataFrame,
    disagree_map: Dict[str, np.ndarray],
    summaries: List[Dict[str, Any]],
    vis_bundle: Dict[str, Any],
    video_path: Path,
    out_dir: Path,
    n_pairs: int,
    min_gap: int,
    seed: int,
) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed + 101)
    n = len(spec_df)
    frames = spec_df["frame"].to_numpy(dtype=int)
    times = spec_df["time_s"].to_numpy(dtype=float) if "time_s" in spec_df.columns else np.full(n, np.nan)

    # Rank candidate rows using normalized error + one-sided dropouts across tracked metrics
    score = np.zeros(n, dtype=float)
    any_disagree = np.zeros(n, dtype=bool)
    reason = np.array([""] * n, dtype=object)
    metric_err_cols = [c for c in comp.columns if "_err_" in c]

    for sm in summaries:
        m = sm["metric"]
        if m not in disagree_map:
            continue
        dm = disagree_map[m]
        any_disagree |= dm

    for c in metric_err_cols:
        vals = comp[c].to_numpy(dtype=float)
        finite = np.isfinite(vals)
        if finite.any():
            scale = max(1e-6, float(np.nanpercentile(vals[finite], 95)))
            norm_v = np.where(finite, vals / scale, 0.0)
            score = np.maximum(score, norm_v)

    # Boost one-sided dropouts so reviewer sees both dropout vs. localization disagreements
    candidates = np.where(any_disagree)[0]
    if len(candidates) == 0:
        # Fallback: pick top discrepancy frames even if under threshold
        order = np.argsort(-score)
    else:
        # Interleave dropout disagreements and value disagreements
        order = candidates[np.argsort(-(score[candidates] + 0.5))]

    chosen_idx: List[int] = []
    for idx in order:
        fnum = int(frames[idx])
        if all(abs(fnum - int(frames[c])) >= min_gap for c in chosen_idx):
            chosen_idx.append(int(idx))
            if len(chosen_idx) >= n_pairs:
                break

    rng.shuffle(chosen_idx)

    pair_dir = out_dir / "tier3_ab_pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for Tier 3 export: {video_path}")

    primary_metric = summaries[0]["metric"]
    primary_err_col = metric_err_cols[0] if metric_err_cols else None
    manifest_rows = []
    key_rows = []

    for i, ridx in enumerate(chosen_idx, start=1):
        fnum = int(frames[ridx])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
        ok, img = cap.read()
        if not ok or img is None:
            continue

        if int(rng.integers(0, 2)) == 0:
            a_src, b_src = "spec2track", "dlc_or_sleap"
        else:
            a_src, b_src = "dlc_or_sleap", "spec2track"

        pan_a = _draw_identical_overlay(img, vis_bundle, ridx, a_src, "Method A")
        pan_b = _draw_identical_overlay(img, vis_bundle, ridx, b_src, "Method B")
        sep = np.full((img.shape[0], 6, 3), 230, dtype=np.uint8)
        combo = np.hstack([pan_a, sep, pan_b])

        # Downscale gently only if extremely wide (> 2000px) so GUI fits cleanly
        if combo.shape[1] > 1920:
            scale = 1920.0 / combo.shape[1]
            combo = cv2.resize(combo, (1920, int(round(combo.shape[0] * scale))), interpolation=cv2.INTER_AREA)

        pair_id = f"pair_{i:04d}"
        rel_file = f"tier3_ab_pairs/{pair_id}.png"
        cv2.imwrite(str(out_dir / rel_file), combo)

        d_val = ""
        dtype = "disagreement"
        if primary_err_col and np.isfinite(comp[primary_err_col].iloc[ridx]):
            d_val = round(float(comp[primary_err_col].iloc[ridx]), 3)
            dtype = "magnitude"
        else:
            dtype = "one_sided_dropout"

        manifest_rows.append({"pair_id": pair_id, "image_file": rel_file})
        key_rows.append({
            "pair_id": pair_id,
            "frame": fnum,
            "time_s": "" if not np.isfinite(times[ridx]) else round(float(times[ridx]), 4),
            "metric": primary_metric,
            "disagreement_value": d_val,
            "disagreement_type": dtype,
            "A_is": a_src,
            "B_is": b_src,
        })

    cap.release()
    manifest_p = out_dir / "tier3_blinded_manifest.csv"
    key_p = out_dir / "tier3_key_DO_NOT_OPEN.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_p, index=False)
    pd.DataFrame(key_rows).to_csv(key_p, index=False)
    return manifest_p, key_p


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Spec2Track Tier 1 DLC/SLEAP comparison & Tier 2/3 blinded frame exporter."
    )
    ap.add_argument("spec_csv", type=Path, help="Spec2Track *_tracked.csv file")
    ap.add_argument("pose_csv", type=Path, help="DLC or SLEAP CSV file")
    ap.add_argument("--preset", default="auto", help="Assay preset (auto, zfish_adult_okr, zfish_larval_okr_tail, pupil, open_field, h_box, looming, predation_mouse, predation_dunnart, zfish_rheotaxis, custom)")
    ap.add_argument("--inspect", action="store_true", help="Inspect schemas and exit without computing summaries")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Minimum DLC/SLEAP likelihood threshold (default: 0.6)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <spec_csv_dir>/benchmark_eval)")
    ap.add_argument("--video", type=Path, default=None, help="Source video path (required for --export-tier2 / --export-tier3)")
    ap.add_argument("--export-tier2", type=int, default=0, help="Number of stratified raw frames to export for blinded human scoring")
    ap.add_argument("--export-tier3", type=int, default=0, help="Number of blinded A/B disagreement frame pairs to export")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for sampling & blinding")
    ap.add_argument("--disagree-thresh", type=float, default=None, help="Override primary metric disagreement threshold")
    ap.add_argument("--min-gap-frames", type=int, default=5, help="Minimum frame separation between exported Tier 3 pairs (default: 5)")
    ap.add_argument("--mapping", type=Path, default=None, help="Optional JSON mapping file for custom/position assays")
    ap.add_argument("--spec-x", default=None, help="Spec2Track X column override")
    ap.add_argument("--spec-y", default=None, help="Spec2Track Y column override")
    ap.add_argument("--dlc-bodyparts", default=None, help="Comma-separated DLC/SLEAP bodypart names")
    ap.add_argument("--homography", type=Path, default=None, help="Optional JSON containing 3x3 pixel->world homography matrix H")
    ap.add_argument("--px-per-unit", type=float, default=None, help="Optional uniform pixels-per-cm/mm scale")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if not args.spec_csv.exists():
        print(f"[ERROR] Spec2Track CSV not found: {args.spec_csv}", file=sys.stderr)
        return 1
    if not args.pose_csv.exists():
        print(f"[ERROR] Pose CSV not found: {args.pose_csv}", file=sys.stderr)
        return 1

    spec_df = pd.read_csv(args.spec_csv)
    if "frame" not in spec_df.columns:
        spec_df.insert(0, "frame", np.arange(len(spec_df), dtype=int))

    preset = detect_assay_preset(spec_df) if args.preset == "auto" else args.preset
    pose_fmt, dlc_frames, parts = load_pose_csv(args.pose_csv)

    if args.inspect:
        print(f"Detected assay preset : {preset}")
        print(f"Spec2Track rows       : {len(spec_df)}")
        print(f"Spec2Track columns    : {list(spec_df.columns)}")
        print(f"Pose CSV format       : {pose_fmt} ({len(dlc_frames)} rows)")
        print("Pose bodyparts        :")
        for bp, bdf in parts.items():
            valid_pct = 100.0 * float(((bdf["likelihood"] >= args.min_likelihood) & np.isfinite(bdf["x"])).mean())
            print(f"  - {bp}: {valid_pct:.1f}% >= {args.min_likelihood}")
        return 0

    # Align Spec2Track frames onto DLC frame row indices
    dlc_row_by_frame = {int(f): idx for idx, f in enumerate(dlc_frames)}
    spec_frames = spec_df["frame"].to_numpy(dtype=int)
    matched_idx = np.array([dlc_row_by_frame.get(int(f), -1) for f in spec_frames], dtype=int)
    valid_match = matched_idx >= 0
    if not valid_match.any():
        print("[ERROR] No overlapping frame indices between Spec2Track CSV and pose CSV.", file=sys.stderr)
        return 1

    # Mask unmatched Spec2Track rows safely by pointing to row 0 and setting invalid later if needed
    safe_idx = np.where(valid_match, matched_idx, 0)
    if not valid_match.all():
        for bdf in parts.values():
            # Append one NaN sentinel row at the end
            break
        parts_ext: Dict[str, pd.DataFrame] = {}
        sentinel = pd.DataFrame({"x": [np.nan], "y": [np.nan], "likelihood": [0.0]})
        for bp, bdf in parts.items():
            parts_ext[bp] = pd.concat([bdf, sentinel], ignore_index=True)
        parts = parts_ext
        safe_idx = np.where(valid_match, matched_idx, len(dlc_frames))

    dlc_bps = [b.strip() for b in args.dlc_bodyparts.split(",") if b.strip()] if args.dlc_bodyparts else None

    if preset in ("zfish_adult_okr", "zfish_larval_okr_tail"):
        summaries, comp, disagree_map, vis_bundle = evaluate_okr(
            spec_df, parts, safe_idx, args.min_likelihood, args.disagree_thresh, 25.0, preset
        )
    elif preset == "pupil":
        summaries, comp, disagree_map, vis_bundle = evaluate_pupil(
            spec_df, parts, safe_idx, args.min_likelihood, dlc_bps, 5.0 if args.disagree_thresh is None else args.disagree_thresh
        )
    else:
        summaries, comp, disagree_map, vis_bundle = evaluate_position_preset(
            preset, spec_df, parts, safe_idx, args.min_likelihood, args
        )

    out_dir = args.out_dir if args.out_dir is not None else args.spec_csv.parent / "benchmark_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "assay_preset": preset,
        "pose_format": pose_fmt,
        "spec_csv": str(args.spec_csv.resolve()),
        "pose_csv": str(args.pose_csv.resolve()),
        "min_likelihood": float(args.min_likelihood),
        "metrics": summaries,
    }
    (out_dir / "tier1_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(summaries).to_csv(out_dir / "tier1_summary.csv", index=False)
    comp.to_csv(out_dir / "tier1_frame_comparison.csv", index=False)
    plot_tier1_summary(summaries, comp, out_dir / "tier1_comparison_plot.png", preset)

    print(f"[{preset}] Tier 1 evaluation saved to {out_dir}")
    for sm in summaries:
        print(
            f"  - {sm['metric']} ({sm['unit']}): Spec valid={sm['spec_valid_pct']}%, "
            f"DLC valid={sm['dlc_valid_pct']}%, r={sm['pearson_r']}, "
            f"bias={sm['bias_median']}, dyn_RMSE={sm['bias_corrected_rmse']}, "
            f"disagree={sm['n_disagree_frames']}"
        )

    if (args.export_tier2 > 0 or args.export_tier3 > 0) and args.video is None:
        print("[ERROR] --video <path> is required when exporting Tier 2 or Tier 3 frames.", file=sys.stderr)
        return 1

    if args.export_tier2 > 0 and args.video is not None:
        m2, k2 = export_tier2_frames(spec_df, args.video, out_dir, args.export_tier2, args.seed)
        print(f"  -> Tier 2 blinded frames exported: {m2} (keep key hidden: {k2.name})")

    if args.export_tier3 > 0 and args.video is not None:
        m3, k3 = export_tier3_pairs(
            spec_df, comp, disagree_map, summaries, vis_bundle,
            args.video, out_dir, args.export_tier3, args.min_gap_frames, args.seed,
        )
        print(f"  -> Tier 3 blinded A/B pairs exported: {m3} (keep key hidden: {k3.name})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
