#!/usr/bin/env python3
"""
Spec2Track Predation Benchmark (Three-Tier Validation across Dunnarts & Mice)
=============================================================================

Evaluates Spec2Track ``*_tracked.csv`` outputs against raw DeepLabCut outputs
across all 10 predation sessions (``predation_dunnart_*`` and ``predation_mouse_*``),
harmonized strictly up to ``capture_frame`` using:

1. **Exact 3D arena projection:** imports the 3D pinhole + radial-distortion
   camera calibrators from ``track_predation_dunnart.py`` and
   ``track_predation_mouse.py`` so DLC pixel keypoints are unprojected onto
   ``Z = 1.5 cm`` (predator ``l_ear``, ``r_ear``, ``nose``, ``tail_base``) and
   ``Z = 0.0 cm`` (``cricket``), and Spec2Track world ``cm`` coordinates are
   projected back into exact image pixels for blinded visualization & Tier 2
   scoring.
2. **Published Johnson et al. (2021) / Krizan et al. (2024) definitions:**
   - Predator head position = ``0.5 * (l_ear + r_ear)`` (Spec2Track harmonized
     as ``0.5 * (torso + nose)``); heading = head-to-nose vector; target azimuth
     = signed angle from heading to ``head -> cricket``.
   - Identical smoothed kinematics and epoch classification applied to both
     trackers up to ``capture_frame``:
       - ``contact``: ``head_cricket_dist_cm < 4.0``
       - ``approach``: not contact AND ``speed_cm_s > 10.0`` AND closing rate
         ``-d(dist)/dt > 7.0``
       - ``exploration``: remaining tracked pre-capture frames
   - Trial endpoints: capture time, epoch fractions, latency to 1st approach,
     approach count, mean inter-approach interval, ``P(contact | approach)``
     (within 250 ms of approach end), ``P(capture | contact)``, contact duration,
     approach azimuth concentration, and predator speeds.
3. **Blinded Tier 2 & Tier 3 Exports:**
   - Stratified across all 10 videos and hunting epochs for human dual-rater
     scoring (Tier 2) and identically styled ``Method A`` vs. ``Method B``
     disagreement adjudication (Tier 3).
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
from scipy import stats
from scipy.signal import savgol_filter

BENCHMARK_DIR = Path(__file__).resolve().parent
SPEC2TRACK_ROOT = BENCHMARK_DIR.parent
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from eval_vs_dlc import load_pose_csv, safe_pearson, wrap_180  # noqa: E402


# ---------------------------------------------------------------------------
# Lazy import of assay calibrators from Spec2Track
# ---------------------------------------------------------------------------

def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_capture_frame(path: Path) -> int:
    txt = path.read_text(encoding="utf-8", errors="replace").strip()
    m = re.search(r"(\d+)", txt)
    if not m:
        raise ValueError(f"Could not parse capture frame integer from {path}: {txt!r}")
    return int(m.group(1))


# ---------------------------------------------------------------------------
# Harmonized Johnson et al. (2021) / Krizan et al. (2024) Epochs & Endpoints
# ---------------------------------------------------------------------------

def _contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive (start, end) index pairs for True runs in 1D boolean array."""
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


def _smooth_deriv_and_speed(
    x: np.ndarray, y: np.ndarray, dist: np.ndarray, fps: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute predator speed (cm/s) and closing speed -d(dist)/dt (cm/s) identically
    over contiguous finite runs without inventing values across missing gaps.
    """
    n = len(x)
    speed = np.full(n, np.nan)
    closing = np.full(n, np.nan)
    dt = 1.0 / max(1.0, float(fps))

    # Predator speed on finite predator segments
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

    # Closing velocity -d(dist)/dt on finite distance segments
    for s, e in _contiguous_runs(np.isfinite(dist)):
        length = e - s + 1
        if length >= 5:
            ds = savgol_filter(dist[s : e + 1], 5, 2)
            closing[s : e + 1] = -np.gradient(ds, dt)
        elif length >= 2:
            closing[s : e + 1] = -np.gradient(dist[s : e + 1], dt)

    return speed, closing


def compute_predation_epochs_and_endpoints(
    head_xy: np.ndarray,
    heading_deg: np.ndarray,
    cricket_xy: np.ndarray,
    fps: float,
    capture_frame: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply identical Johnson et al. (2021) / Krizan et al. (2024) definitions to
    a trajectory truncated at ``0 .. capture_frame``.
    """
    hx, hy = head_xy[:, 0], head_xy[:, 1]
    cx, cy = cricket_xy[:, 0], cricket_xy[:, 1]
    n = len(hx)

    dist = np.where(
        np.isfinite(hx) & np.isfinite(hy) & np.isfinite(cx) & np.isfinite(cy),
        np.hypot(cx - hx, cy - hy),
        np.nan,
    )
    bearing_deg = np.where(
        np.isfinite(dist),
        np.degrees(np.arctan2(cy - hy, cx - hx)),
        np.nan,
    )
    azimuth_deg = np.where(
        np.isfinite(bearing_deg) & np.isfinite(heading_deg),
        wrap_180(bearing_deg - heading_deg),
        np.nan,
    )
    speed, closing = _smooth_deriv_and_speed(hx, hy, dist, fps)

    valid_both = np.isfinite(dist) & np.isfinite(speed) & np.isfinite(closing)
    is_contact = np.isfinite(dist) & (dist < 4.0)
    is_approach = (~is_contact) & valid_both & (speed > 10.0) & (closing > 7.0)

    epochs = np.array(["untracked"] * n, dtype=object)
    has_pose = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(cx) & np.isfinite(cy)
    epochs[has_pose] = "exploration"
    epochs[is_approach] = "approach"
    epochs[is_contact] = "contact"

    app_runs = _contiguous_runs(epochs == "approach")
    con_runs = _contiguous_runs(epochs == "contact")

    # Probability of contact within 250 ms after an approach ends (Johnson et al., 2021)
    win_frames = max(1, int(round(0.25 * fps)))
    n_app = len(app_runs)
    n_app_to_con = 0
    for _, ae in app_runs:
        hi = min(n, ae + win_frames + 1)
        if np.any(epochs[ae + 1 : hi] == "contact"):
            n_app_to_con += 1
        elif ae + 1 < n and epochs[ae + 1] == "contact":
            n_app_to_con += 1

    # Inter-approach interval: end of approach/contact to start of next approach
    ici_list: List[float] = []
    if len(app_runs) >= 2:
        for k in range(len(app_runs) - 1):
            gap = (app_runs[k + 1][0] - app_runs[k][1]) / fps
            ici_list.append(float(gap))

    n_con = len(con_runs)
    n_tracked = int(np.sum(epochs != "untracked"))
    app_az = azimuth_deg[epochs == "approach"]
    app_az = app_az[np.isfinite(app_az)]
    if len(app_az) > 0:
        rad_az = np.deg2rad(app_az)
        app_r = float(math.hypot(float(np.mean(np.cos(rad_az))), float(np.mean(np.sin(rad_az)))))
        app_med_abs_az = float(np.median(np.abs(app_az)))
    else:
        app_r = float("nan")
        app_med_abs_az = float("nan")

    frame_df = pd.DataFrame({
        "dist_cm": dist,
        "speed_cm_s": speed,
        "closing_cm_s": closing,
        "azimuth_deg": azimuth_deg,
        "epoch": epochs,
    })
    endpoints: Dict[str, Any] = {
        "capture_time_s": round(float(capture_frame / fps), 4),
        "n_pre_capture_frames": int(n),
        "tracked_both_pct": round(100.0 * n_tracked / max(1, n), 2),
        "frac_exploration": round(float(np.sum(epochs == "exploration")) / max(1, n), 4),
        "frac_approach": round(float(np.sum(epochs == "approach")) / max(1, n), 4),
        "frac_contact": round(float(np.sum(epochs == "contact")) / max(1, n), 4),
        "latency_first_approach_s": round(float(app_runs[0][0] / fps), 4) if app_runs else float("nan"),
        "n_approaches": int(n_app),
        "mean_inter_approach_interval_s": round(float(np.mean(ici_list)), 4) if ici_list else float("nan"),
        "p_contact_given_approach": round(float(n_app_to_con / n_app), 4) if n_app > 0 else float("nan"),
        "n_contacts": int(n_con),
        "p_capture_given_contact": round(float(1.0 / n_con), 4) if n_con > 0 else float("nan"),
        "total_contact_time_s": round(float(np.sum(epochs == "contact") / fps), 4),
        "approach_median_abs_azimuth_deg": round(app_med_abs_az, 3) if np.isfinite(app_med_abs_az) else float("nan"),
        "approach_azimuth_resultant_R": round(app_r, 4) if np.isfinite(app_r) else float("nan"),
        "mean_speed_cm_s": round(float(np.nanmean(speed)), 3) if np.any(np.isfinite(speed)) else float("nan"),
        "peak_speed_cm_s": round(float(np.nanmax(speed)), 3) if np.any(np.isfinite(speed)) else float("nan"),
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
    species: str,
    metric: str,
    unit: str,
    sx: np.ndarray,
    sy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    n = len(sx)
    sv = np.isfinite(sx) & np.isfinite(sy)
    dv = np.isfinite(dx) & np.isfinite(dy)
    bv = sv & dv
    dist = np.where(bv, np.hypot(sx - dx, sy - dy), np.nan)
    if int(bv.sum()) >= 3:
        bx = float(np.nanmedian((sx - dx)[bv]))
        by = float(np.nanmedian((sy - dy)[bv]))
        bc = np.hypot((sx - dx)[bv] - bx, (sy - dy)[bv] - by)
        r_xy = float(np.nanmean([safe_pearson(sx, dx), safe_pearson(sy, dy)]))
        row: Dict[str, Any] = {
            "video_folder": video,
            "species": species,
            "metric": metric,
            "unit": unit,
            "n_frames_pre_capture": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": round(r_xy, 4),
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
            "species": species,
            "metric": metric,
            "unit": unit,
            "n_frames_pre_capture": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
        }
    if extra:
        row.update(extra)
    return row, dist


def _scalar_metric_row(
    video: str,
    species: str,
    metric: str,
    unit: str,
    s_val: np.ndarray,
    d_val: np.ndarray,
    circular: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray]:
    n = len(s_val)
    sv = np.isfinite(s_val)
    dv = np.isfinite(d_val)
    bv = sv & dv
    diff = np.where(bv, wrap_180(s_val - d_val) if circular else (s_val - d_val), np.nan)
    abs_d = np.abs(diff)
    if int(bv.sum()) >= 3:
        bmed = float(np.nanmedian(diff[bv]))
        dyn = wrap_180(diff[bv] - bmed) if circular else (diff[bv] - bmed)
        if circular:
            sr = np.deg2rad(s_val[bv])
            dr = np.deg2rad(d_val[bv])
            r_val = float(0.5 * (safe_pearson(np.cos(sr), np.cos(dr)) + safe_pearson(np.sin(sr), np.sin(dr))))
        else:
            r_val = safe_pearson(s_val, d_val)
        row: Dict[str, Any] = {
            "video_folder": video,
            "species": species,
            "metric": metric,
            "unit": unit,
            "n_frames_pre_capture": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": round(r_val, 4),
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
            "species": species,
            "metric": metric,
            "unit": unit,
            "n_frames_pre_capture": int(n),
            "spec_valid_pct": round(100.0 * float(sv.mean()), 2),
            "dlc_valid_pct": round(100.0 * float(dv.mean()), 2),
            "both_valid_pct": round(100.0 * float(bv.mean()), 2),
            "spec_only_pct": round(100.0 * float((sv & ~dv).mean()), 2),
            "dlc_only_pct": round(100.0 * float((~sv & dv).mean()), 2),
            "pearson_r": float("nan"),
            "bias_median": float("nan"),
            "raw_rmse": float("nan"),
            "bias_corrected_rmse": float("nan"),
            "mae": float("nan"),
            "median_abs_err": float("nan"),
            "p95_abs_err": float("nan"),
        }
    return row, abs_d


# ---------------------------------------------------------------------------
# Identically Styled Tier 3 Blinded Overlays
# ---------------------------------------------------------------------------

def _draw_predation_overlay(
    img: np.ndarray,
    torso_xy: Tuple[float, float],
    nose_xy: Tuple[float, float],
    cricket_xy: Tuple[float, float],
    panel_label: str,
) -> np.ndarray:
    """Identically styled neutral overlay for Spec2Track or DLC (zero method clues)."""
    out = img.copy()
    h, w = out.shape[:2]

    tx, ty = torso_xy
    nx, ny = nose_xy
    cx, cy = cricket_xy

    has_pred = np.isfinite(tx) and np.isfinite(ty) and np.isfinite(nx) and np.isfinite(ny)
    has_crick = np.isfinite(cx) and np.isfinite(cy)

    if has_pred:
        pt_t = (int(round(tx)), int(round(ty)))
        pt_n = (int(round(nx)), int(round(ny)))
        cv2.line(out, pt_t, pt_n, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(out, pt_t, 5, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(out, pt_n, 4, (255, 255, 0), -1, cv2.LINE_AA)
    else:
        cv2.putText(out, "[No valid predator]", (14, max(60, h // 2 - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)

    if has_crick:
        pt_c = (int(round(cx)), int(round(cy)))
        cv2.circle(out, pt_c, 9, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(out, pt_c, (0, 215, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    else:
        cv2.putText(out, "[No valid cricket]", (14, max(88, h // 2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)

    cv2.rectangle(out, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(out, panel_label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_overview_plot(
    frame_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    sample_traces: Dict[str, pd.DataFrame],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), dpi=170)
    ax00, ax01, ax02 = axes[0]
    ax10, ax11, ax12 = axes[1]

    # 1. Positional errors (median per video) across harmonized landmarks by species
    pos_metrics = ["predator_torso_cm", "predator_head_cm", "predator_nose_cm", "cricket_pos_cm"]
    pos_labels = ["Torso", "Head\n(ear mid)", "Nose", "Cricket"]
    x_pos = np.arange(len(pos_metrics))
    w = 0.34
    for sp, off, col, lbl in [
        ("dunnart", -w / 2, "#1B9E77", "Dunnart (n=5)"),
        ("mouse", +w / 2, "#7570B3", "Mouse (n=5)"),
    ]:
        meds, iqr_lo, iqr_hi = [], [], []
        for pm in pos_metrics:
            sub = frame_df[(frame_df["species"] == sp) & (frame_df["metric"] == pm)]["median_abs_err"].dropna()
            if len(sub):
                m = float(np.median(sub))
                meds.append(m)
                iqr_lo.append(max(0.0, m - float(np.percentile(sub, 25))))
                iqr_hi.append(max(0.0, float(np.percentile(sub, 75)) - m))
            else:
                meds.append(0.0)
                iqr_lo.append(0.0)
                iqr_hi.append(0.0)
        ax00.bar(x_pos + off, meds, width=w, yerr=[iqr_lo, iqr_hi], capsize=3, color=col, alpha=0.88, label=lbl)
    ax00.set_xticks(x_pos)
    ax00.set_xticklabels(pos_labels, fontsize=9)
    ax00.set_ylabel("Median Discrepancy (cm)")
    ax00.set_title("A. Pre-Capture Spatial Agreement (Spec2Track vs. Raw DLC)")
    ax00.legend(frameon=False, fontsize=8)

    # 2. Coverage comparison: Spec2Track vs Raw DLC (Predator Nose vs Cricket)
    cov_rows = [
        ("Predator Nose", "predator_nose_cm"),
        ("Cricket (Pre-Capture)", "cricket_pos_cm"),
    ]
    yc = np.arange(len(cov_rows))
    spec_means, dlc_means = [], []
    for _, met in cov_rows:
        sub = frame_df[frame_df["metric"] == met]
        spec_means.append(float(sub["spec_valid_pct"].mean()))
        dlc_means.append(float(sub["dlc_valid_pct"].mean()))
    ax01.barh(yc - 0.17, spec_means, height=0.32, color="#1B9E77", label="Spec2Track visible %")
    ax01.barh(yc + 0.17, dlc_means, height=0.32, color="#D95F02", label="Raw DLC (p >= 0.6) %")
    for idx, (sv, dv) in enumerate(zip(spec_means, dlc_means)):
        ax01.text(min(98, sv) - 3, idx - 0.17, f"{sv:.1f}%", va="center", ha="right", color="white", fontsize=8, fontweight="bold")
        ax01.text(min(98, dv) - 3, idx + 0.17, f"{dv:.1f}%", va="center", ha="right", color="white", fontsize=8, fontweight="bold")
    ax01.set_yticks(yc)
    ax01.set_yticklabels([c[0] for c in cov_rows], fontsize=9)
    ax01.set_xlim(0, 105)
    ax01.set_xlabel("Valid Frame Coverage Across 10 Sessions (%)")
    ax01.set_title("B. Coverage Gap Without Manual DLC Editing")
    ax01.legend(frameon=False, fontsize=8, loc="lower right")

    # 3. Downstream endpoints concordance (Contact % & Approach |Azimuth|)
    for sp, col, mk in [("dunnart", "#1B9E77", "o"), ("mouse", "#7570B3", "s")]:
        sub = ep_df[ep_df["species"] == sp]
        ax02.scatter(
            100.0 * sub["dlc_frac_contact"],
            100.0 * sub["spec_frac_contact"],
            c=col, marker=mk, s=55, alpha=0.9, label=f"{sp.title()} contact %",
        )
    hi = max(5.0, float(100.0 * np.nanmax(np.r_[ep_df["spec_frac_contact"], ep_df["dlc_frac_contact"]]))) * 1.1
    ax02.plot([0, hi], [0, hi], "--", color="gray", lw=1)
    ax02.set_xlabel("Raw DLC Contact Epoch (%)")
    ax02.set_ylabel("Spec2Track Contact Epoch (%)")
    ax02.set_title("C. Johnson 2021 Contact Epoch Concordance")
    ax02.legend(frameon=False, fontsize=8)

    # 4. Approach median |Azimuth| concordance
    for sp, col, mk in [("dunnart", "#1B9E77", "o"), ("mouse", "#7570B3", "s")]:
        sub = ep_df[ep_df["species"] == sp]
        ax10.scatter(
            sub["dlc_approach_median_abs_azimuth_deg"],
            sub["spec_approach_median_abs_azimuth_deg"],
            c=col, marker=mk, s=55, alpha=0.9, label=sp.title(),
        )
    mx_az = max(30.0, float(np.nanmax(np.r_[ep_df["spec_approach_median_abs_azimuth_deg"], ep_df["dlc_approach_median_abs_azimuth_deg"]]))) * 1.15
    ax10.plot([0, mx_az], [0, mx_az], "--", color="gray", lw=1)
    ax10.set_xlabel("Raw DLC Approach Median |Azimuth| (deg)")
    ax10.set_ylabel("Spec2Track Approach Median |Azimuth| (deg)")
    ax10.set_title("D. Prey Azimuth During Approach Epochs")
    ax10.legend(frameon=False, fontsize=8)

    # 5 & 6. Representative pre-capture distance trace strips (1 Dunnart + 1 Mouse)
    for ax, sp, title in [
        (ax11, "dunnart", "E. Example Dunnart Session (Head-Cricket Distance)"),
        (ax12, "mouse", "F. Example Mouse Session (Head-Cricket Distance)"),
    ]:
        if sp in sample_traces:
            tr = sample_traces[sp]
            ax.plot(tr["time_s"], tr["dlc_dist_cm"], lw=1.1, color="#D95F02", alpha=0.85, label="Raw DLC")
            ax.plot(tr["time_s"], tr["spec_dist_cm"], lw=1.2, color="#1B9E77", alpha=0.9, label="Spec2Track")
            ax.axhline(4.0, color="crimson", ls=":", lw=1.0, label="Contact < 4 cm")
            ax.set_xlabel("Time to Capture (s)")
            ax.set_ylabel("Head–Cricket Distance (cm)")
            ax.set_title(f"{title}\n({tr['video_folder'].iloc[0]})", fontsize=9.5)
            ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main 10-video pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    pred_dir = args.predation_dir.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else pred_dir / "benchmark_results").resolve()
    per_vid_dir = out_dir / "per_video"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_vid_dir.mkdir(parents=True, exist_ok=True)

    d_mod = _load_module("spec2track_pred_dunnart", SPEC2TRACK_ROOT / "assays/dunnart/predation/track_predation_dunnart.py")
    m_mod = _load_module("spec2track_pred_mouse", SPEC2TRACK_ROOT / "assays/mice/predation/track_predation_mouse.py")

    folders = sorted([d for d in pred_dir.glob("predation_*") if d.is_dir()])
    if not folders:
        print(f"[ERROR] No predation_* folders found in {pred_dir}", file=sys.stderr)
        return 1

    all_frame_metrics: List[Dict[str, Any]] = []
    all_endpoints: List[Dict[str, Any]] = []
    sample_traces: Dict[str, pd.DataFrame] = {}

    tier2_pool: List[Dict[str, Any]] = []
    tier3_pool: List[Dict[str, Any]] = []

    rng = np.random.default_rng(args.seed)

    for folder in folders:
        species = "dunnart" if "dunnart" in folder.name else "mouse"
        mod = d_mod if species == "dunnart" else m_mod
        z_pred = float(getattr(mod, "DUNNART_Z_CM", getattr(mod, "MOUSE_Z_CM", 1.5)))
        z_crick = float(getattr(mod, "CRICKET_Z_CM", 0.0))

        raw_mp4s = [p for p in folder.glob("*.mp4") if not p.name.endswith("_tracked.mp4")]
        if len(raw_mp4s) != 1:
            raise FileNotFoundError(f"Expected 1 raw mp4 in {folder}, got {raw_mp4s}")
        video_path = raw_mp4s[0]
        stem = video_path.stem

        spec_csv = folder / f"{stem}_tracked.csv"
        dlc_csvs = [p for p in folder.glob("*DeepCut*.csv")]
        cap_file = folder / "capture_frame.txt"
        if not spec_csv.exists() or len(dlc_csvs) != 1 or not cap_file.exists():
            raise FileNotFoundError(f"Missing required files in {folder}")
        dlc_csv = dlc_csvs[0]
        cap_frame = parse_capture_frame(cap_file)

        # Calibrate using the exact Spec2Track assay 3D pinhole + distortion solver
        bg_p95, occ_mask, w, h, fps, n_frames = mod.extract_background_and_occupancy(video_path)
        cal = mod.calibrate_arena(bg_p95, occ_mask, w, h, fps, n_frames)

        spec_df = pd.read_csv(spec_csv)
        _, dlc_frames, parts = load_pose_csv(dlc_csv)

        # Restrict strictly to pre-capture window 0 .. capture_frame
        pre_mask = (spec_df["frame"].to_numpy(dtype=int) >= 0) & (spec_df["frame"].to_numpy(dtype=int) <= cap_frame)
        spec_pre = spec_df.loc[pre_mask].reset_index(drop=True)
        frames = spec_pre["frame"].to_numpy(dtype=int)
        n_pre = len(frames)

        dlc_row_by_frame = {int(f): idx for idx, f in enumerate(dlc_frames)}
        d_idx = np.array([dlc_row_by_frame.get(int(f), -1) for f in frames], dtype=int)
        if np.any(d_idx < 0):
            raise RuntimeError(f"Frame index mismatch in {folder}")

        # Extract DLC pixel points masked by min_likelihood
        def get_px(bp: str) -> Tuple[np.ndarray, np.ndarray]:
            bdf = parts[bp]
            x = bdf["x"].to_numpy(float)[d_idx]
            y = bdf["y"].to_numpy(float)[d_idx]
            like = bdf["likelihood"].to_numpy(float)[d_idx]
            ok = np.isfinite(x) & np.isfinite(y) & (like >= args.min_likelihood)
            return np.where(ok, x, np.nan), np.where(ok, y, np.nan)

        le_x_px, le_y_px = get_px("l_ear")
        re_x_px, re_y_px = get_px("r_ear")
        no_x_px, no_y_px = get_px("nose")
        tb_x_px, tb_y_px = get_px("tail_base")
        ck_x_px, ck_y_px = get_px("cricket")

        # Harmonized pixel composites before 3D unprojection (handles NaNs cleanly)
        ear_mid_px_x = 0.5 * (le_x_px + re_x_px)
        ear_mid_px_y = 0.5 * (le_y_px + re_y_px)
        dlc_torso_px_x = 0.5 * (ear_mid_px_x + tb_x_px)
        dlc_torso_px_y = 0.5 * (ear_mid_px_y + tb_y_px)

        def unproj_safe(px_x: np.ndarray, px_y: np.ndarray, z_val: float) -> Tuple[np.ndarray, np.ndarray]:
            ox = np.full(n_pre, np.nan)
            oy = np.full(n_pre, np.nan)
            v = np.isfinite(px_x) & np.isfinite(px_y)
            if v.any():
                pts = np.column_stack([px_x[v], px_y[v]])
                wxy = mod.unproject_img_to_world(pts, cal.params, z_plane=z_val)
                ox[v] = wxy[:, 0]
                oy[v] = wxy[:, 1]
            return ox, oy

        dlc_head_x, dlc_head_y = unproj_safe(ear_mid_px_x, ear_mid_px_y, z_pred)
        dlc_nose_x, dlc_nose_y = unproj_safe(no_x_px, no_y_px, z_pred)
        dlc_torso_x, dlc_torso_y = unproj_safe(dlc_torso_px_x, dlc_torso_px_y, z_pred)
        dlc_ck_x, dlc_ck_y = unproj_safe(ck_x_px, ck_y_px, z_crick)

        # Spec2Track world cm coordinates
        p_prefix = "dunnart" if species == "dunnart" else "mouse"
        spec_torso_x = pd.to_numeric(spec_pre[f"{p_prefix}_x_cm"], errors="coerce").to_numpy(float)
        spec_torso_y = pd.to_numeric(spec_pre[f"{p_prefix}_y_cm"], errors="coerce").to_numpy(float)
        spec_nose_x = pd.to_numeric(spec_pre[f"{p_prefix}_nose_x_cm"], errors="coerce").to_numpy(float)
        spec_nose_y = pd.to_numeric(spec_pre[f"{p_prefix}_nose_y_cm"], errors="coerce").to_numpy(float)
        spec_heading = pd.to_numeric(spec_pre[f"{p_prefix}_heading_deg"], errors="coerce").to_numpy(float)
        spec_pred_state = spec_pre[f"{p_prefix}_tracking_state"].astype(str)
        pred_bad = spec_pred_state.isin(["not_present", "absent"])
        spec_torso_x = np.where(pred_bad, np.nan, spec_torso_x)
        spec_torso_y = np.where(pred_bad, np.nan, spec_torso_y)
        spec_nose_x = np.where(pred_bad, np.nan, spec_nose_x)
        spec_nose_y = np.where(pred_bad, np.nan, spec_nose_y)

        # Harmonized Spec2Track head anchor = midpoint between torso and nose (Z=1.5cm)
        spec_head_x = 0.5 * (spec_torso_x + spec_nose_x)
        spec_head_y = 0.5 * (spec_torso_y + spec_nose_y)

        spec_ck_state = spec_pre["cricket_tracking_state"].astype(str)
        spec_ck_x_all = pd.to_numeric(spec_pre["cricket_x_cm"], errors="coerce").to_numpy(float)
        spec_ck_y_all = pd.to_numeric(spec_pre["cricket_y_cm"], errors="coerce").to_numpy(float)
        spec_ck_vis = spec_ck_state == "visible"
        spec_ck_occ = spec_ck_state.str.startswith("occluded")
        # Separate strictly visible cricket for raw pixel landmark error vs full (visible+occluded_by_predator) for epochs
        spec_ck_x_vis = np.where(spec_ck_vis, spec_ck_x_all, np.nan)
        spec_ck_y_vis = np.where(spec_ck_vis, spec_ck_y_all, np.nan)
        spec_ck_x_epoch = np.where(spec_ck_state != "not_present", spec_ck_x_all, np.nan)
        spec_ck_y_epoch = np.where(spec_ck_state != "not_present", spec_ck_y_all, np.nan)

        # Project Spec2Track world cm -> image pixels using exact inverse of same 3D model
        def proj_safe(wx: np.ndarray, wy: np.ndarray, z_val: float) -> Tuple[np.ndarray, np.ndarray]:
            ox = np.full(n_pre, np.nan)
            oy = np.full(n_pre, np.nan)
            v = np.isfinite(wx) & np.isfinite(wy)
            if v.any():
                pts = np.column_stack([wx[v], wy[v]])
                pxy = mod.project_world_to_img(pts, cal.params, z_plane=z_val)
                ox[v] = pxy[:, 0]
                oy[v] = pxy[:, 1]
            return ox, oy

        spec_torso_px_x, spec_torso_px_y = proj_safe(spec_torso_x, spec_torso_y, z_pred)
        spec_nose_px_x, spec_nose_px_y = proj_safe(spec_nose_x, spec_nose_y, z_pred)
        spec_ck_px_x, spec_ck_px_y = proj_safe(spec_ck_x_epoch, spec_ck_y_epoch, z_crick)

        # DLC heading vector = ear_mid -> nose
        dlc_heading = np.where(
            np.isfinite(dlc_head_x) & np.isfinite(dlc_nose_x),
            np.degrees(np.arctan2(dlc_nose_y - dlc_head_y, dlc_nose_x - dlc_head_x)),
            np.nan,
        )

        # Harmonized Johnson 2021 / Krizan 2024 epochs + endpoints
        spec_ep_df, spec_ep = compute_predation_epochs_and_endpoints(
            np.column_stack([spec_head_x, spec_head_y]),
            spec_heading,
            np.column_stack([spec_ck_x_epoch, spec_ck_y_epoch]),
            fps,
            cap_frame,
        )
        dlc_ep_df, dlc_ep = compute_predation_epochs_and_endpoints(
            np.column_stack([dlc_head_x, dlc_head_y]),
            dlc_heading,
            np.column_stack([dlc_ck_x, dlc_ck_y]),
            fps,
            cap_frame,
        )

        # Frame-level metrics (Tier 1A)
        r_torso, e_torso = _pos_metric_row(folder.name, species, "predator_torso_cm", "cm", spec_torso_x, spec_torso_y, dlc_torso_x, dlc_torso_y)
        r_head, e_head = _pos_metric_row(folder.name, species, "predator_head_cm", "cm", spec_head_x, spec_head_y, dlc_head_x, dlc_head_y)
        r_nose, e_nose = _pos_metric_row(folder.name, species, "predator_nose_cm", "cm", spec_nose_x, spec_nose_y, dlc_nose_x, dlc_nose_y)
        r_ck, e_ck = _pos_metric_row(
            folder.name, species, "cricket_pos_cm", "cm", spec_ck_x_vis, spec_ck_y_vis, dlc_ck_x, dlc_ck_y,
            extra={"spec_incl_occluded_pct": round(100.0 * float((spec_ck_vis | spec_ck_occ).mean()), 2)},
        )
        r_dist, e_dist = _scalar_metric_row(folder.name, species, "head_cricket_dist_cm", "cm", spec_ep_df["dist_cm"].to_numpy(), dlc_ep_df["dist_cm"].to_numpy(), circular=False)
        r_hdg, e_hdg = _scalar_metric_row(folder.name, species, "heading_deg", "deg", spec_heading, dlc_heading, circular=True)
        r_az, e_az = _scalar_metric_row(folder.name, species, "azimuth_deg", "deg", spec_ep_df["azimuth_deg"].to_numpy(), dlc_ep_df["azimuth_deg"].to_numpy(), circular=True)
        all_frame_metrics.extend([r_torso, r_head, r_nose, r_ck, r_dist, r_hdg, r_az])

        # Epoch agreement
        ep_acc, ep_f1, ep_kappa = _cohen_kappa_and_f1(
            spec_ep_df["epoch"].to_numpy(),
            dlc_ep_df["epoch"].to_numpy(),
            ("exploration", "approach", "contact"),
        )
        ep_row: Dict[str, Any] = {
            "video_folder": folder.name,
            "species": species,
            "capture_frame": int(cap_frame),
            "cal_rmse_px": round(float(cal.rmse_px), 3),
            "px_per_cm": round(float(cal.px_per_cm), 3),
            "epoch_accuracy": ep_acc,
            "epoch_macro_f1": ep_f1,
            "epoch_cohen_kappa": ep_kappa,
        }
        for k, v in spec_ep.items():
            ep_row[f"spec_{k}"] = v
        for k, v in dlc_ep.items():
            ep_row[f"dlc_{k}"] = v
        all_endpoints.append(ep_row)

        # Save per-video aligned table
        time_s = spec_pre["time_s"].to_numpy(float) if "time_s" in spec_pre.columns else frames / fps
        vdf = pd.DataFrame({
            "video_folder": folder.name,
            "species": species,
            "frame": frames,
            "time_s": time_s,
            "px_per_cm": float(cal.px_per_cm),
            "spec_predator_torso_cm_x": spec_torso_x,
            "spec_predator_torso_cm_y": spec_torso_y,
            "dlc_predator_torso_cm_x": dlc_torso_x,
            "dlc_predator_torso_cm_y": dlc_torso_y,
            "spec_predator_nose_cm_x": spec_nose_x,
            "spec_predator_nose_cm_y": spec_nose_y,
            "dlc_predator_nose_cm_x": dlc_nose_x,
            "dlc_predator_nose_cm_y": dlc_nose_y,
            "spec_cricket_cm_x": spec_ck_x_epoch,
            "spec_cricket_cm_y": spec_ck_y_epoch,
            "dlc_cricket_cm_x": dlc_ck_x,
            "dlc_cricket_cm_y": dlc_ck_y,
            "spec_dist_cm": spec_ep_df["dist_cm"],
            "dlc_dist_cm": dlc_ep_df["dist_cm"],
            "spec_epoch": spec_ep_df["epoch"],
            "dlc_epoch": dlc_ep_df["epoch"],
            "spec_predator_torso_px_x": spec_torso_px_x,
            "spec_predator_torso_px_y": spec_torso_px_y,
            "dlc_predator_torso_px_x": dlc_torso_px_x,
            "dlc_predator_torso_px_y": dlc_torso_px_y,
            "spec_predator_nose_px_x": spec_nose_px_x,
            "spec_predator_nose_px_y": spec_nose_px_y,
            "dlc_predator_nose_px_x": no_x_px,
            "dlc_predator_nose_px_y": no_y_px,
            "spec_cricket_px_x": spec_ck_px_x,
            "spec_cricket_px_y": spec_ck_px_y,
            "dlc_cricket_px_x": ck_x_px,
            "dlc_cricket_px_y": ck_y_px,
            "err_nose_cm": e_nose,
            "err_cricket_cm": e_ck,
        })
        vdf.to_csv(per_vid_dir / f"{folder.name}_tier1_frames.csv", index=False)

        if species not in sample_traces:
            sample_traces[species] = vdf

        # Sample Tier 2 frames stratified across epochs in this video
        ep_vals = spec_ep_df["epoch"].to_numpy()
        picks_t2: List[int] = []
        # Allocate proportionally, aiming for representation across exploration/approach/contact
        for ep_name in ("contact", "approach", "exploration"):
            pool = np.where(ep_vals == ep_name)[0]
            if len(pool) > 0:
                quota = 2 if ep_name in ("contact", "approach") else max(1, args.tier2_per_video - len(picks_t2))
                k = min(len(pool), quota)
                picks_t2.extend(rng.choice(pool, size=k, replace=False).tolist())
        if len(picks_t2) < args.tier2_per_video:
            rem = np.setdiff1d(np.arange(n_pre), np.array(picks_t2, dtype=int))
            if len(rem) > 0:
                picks_t2.extend(rng.choice(rem, size=min(len(rem), args.tier2_per_video - len(picks_t2)), replace=False).tolist())
        picks_t2 = picks_t2[: args.tier2_per_video]
        for ridx in picks_t2:
            row_dict = vdf.iloc[int(ridx)].to_dict()
            row_dict["video_path"] = str(video_path)
            tier2_pool.append(row_dict)

        # Select Tier 3 disagreement frames in this video (error > disagree_cm or one-sided dropout)
        sv_ck = spec_ck_vis | spec_ck_occ
        dv_ck = np.isfinite(ck_x_px)
        one_sided = sv_ck ^ dv_ck
        dis_score = np.zeros(n_pre, dtype=float)
        dis_score += np.where(np.isfinite(e_ck) & (e_ck > args.disagree_cm), e_ck, 0.0)
        dis_score += np.where(np.isfinite(e_nose) & (e_nose > args.disagree_cm), e_nose, 0.0)
        dis_score += np.where(one_sided, 12.0, 0.0)

        cand = np.where(dis_score > 0)[0]
        if len(cand) == 0:
            # Fallback to largest valid error frames
            cand = np.argsort(-np.nan_to_num(e_ck, nan=0.0) - np.nan_to_num(e_nose, nan=0.0))
        else:
            cand = cand[np.argsort(-dis_score[cand])]

        chosen_t3: List[int] = []
        for idx in cand:
            fnum = int(frames[idx])
            if all(abs(fnum - int(frames[c])) >= args.min_gap_frames for c in chosen_t3):
                chosen_t3.append(int(idx))
                if len(chosen_t3) >= args.tier3_per_video:
                    break
        for ridx in chosen_t3:
            row_dict = vdf.iloc[int(ridx)].to_dict()
            row_dict["video_path"] = str(video_path)
            row_dict["disagree_score"] = round(float(dis_score[ridx]), 3)
            row_dict["disagreement_type"] = "one_sided_cricket_dropout" if one_sided[ridx] else "magnitude"
            tier3_pool.append(row_dict)

        print(
            f"[{folder.name:20s}] pre_cap={n_pre:4d} | cal_rmse={cal.rmse_px:.2f}px | "
            f"nose_med={r_nose['median_abs_err']:.2f}cm | ck_med={r_ck['median_abs_err']:.2f}cm | "
            f"ck_cov(Spec={r_ck['spec_valid_pct']:.1f}%+{spec_ck_occ.mean()*100:.1f}%occ vs DLC={r_ck['dlc_valid_pct']:.1f}%) | "
            f"epoch_acc={ep_acc:.3f}"
        )

    # Save Tier 1 tables & pooled summary
    frame_df = pd.DataFrame(all_frame_metrics)
    ep_df = pd.DataFrame(all_endpoints)
    frame_df.to_csv(out_dir / "tier1_predation_frame_metrics.csv", index=False)
    ep_df.to_csv(out_dir / "tier1_predation_downstream_endpoints.csv", index=False)

    pooled: Dict[str, Any] = {"capture_restricted": True, "min_likelihood": args.min_likelihood, "groups": {}}
    for grp_name, sub in [("all", frame_df), ("dunnart", frame_df[frame_df["species"] == "dunnart"]), ("mouse", frame_df[frame_df["species"] == "mouse"])]:
        grp_metrics: Dict[str, Any] = {}
        for met in sub["metric"].unique():
            ms = sub[sub["metric"] == met]
            grp_metrics[met] = {
                "unit": str(ms["unit"].iloc[0]),
                "median_of_video_medians": round(float(ms["median_abs_err"].median()), 4),
                "iqr_of_video_medians": [round(float(ms["median_abs_err"].quantile(0.25)), 4), round(float(ms["median_abs_err"].quantile(0.75)), 4)],
                "median_pearson_r": round(float(ms["pearson_r"].median()), 4),
                "mean_spec_valid_pct": round(float(ms["spec_valid_pct"].mean()), 2),
                "mean_dlc_valid_pct": round(float(ms["dlc_valid_pct"].mean()), 2),
            }
        pooled["groups"][grp_name] = grp_metrics

    (out_dir / "tier1_predation_summary.json").write_text(json.dumps(pooled, indent=2) + "\n", encoding="utf-8")
    make_overview_plot(frame_df, ep_df, sample_traces, out_dir / "tier1_predation_overview.png")

    # Export Tier 2 blinded frames across all 10 videos
    if args.tier2_per_video > 0 and tier2_pool:
        t2_dir = out_dir / "tier2_blinded"
        t2_img_dir = t2_dir / "tier2_human_frames"
        t2_img_dir.mkdir(parents=True, exist_ok=True)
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
                    "species": rec["species"],
                    "frame": int(rec["frame"]),
                    "time_s": round(float(rec["time_s"]), 4),
                    "epoch_stratum": rec["spec_epoch"],
                    "px_per_cm": round(float(rec["px_per_cm"]), 4),
                    "spec_predator_torso_px_x": rec["spec_predator_torso_px_x"],
                    "spec_predator_torso_px_y": rec["spec_predator_torso_px_y"],
                    "dlc_predator_torso_px_x": rec["dlc_predator_torso_px_x"],
                    "dlc_predator_torso_px_y": rec["dlc_predator_torso_px_y"],
                    "spec_predator_nose_px_x": rec["spec_predator_nose_px_x"],
                    "spec_predator_nose_px_y": rec["spec_predator_nose_px_y"],
                    "dlc_predator_nose_px_x": rec["dlc_predator_nose_px_x"],
                    "dlc_predator_nose_px_y": rec["dlc_predator_nose_px_y"],
                    "spec_cricket_px_x": rec["spec_cricket_px_x"],
                    "spec_cricket_px_y": rec["spec_cricket_px_y"],
                    "dlc_cricket_px_x": rec["dlc_cricket_px_x"],
                    "dlc_cricket_px_y": rec["dlc_cricket_px_y"],
                    "image_file": rel_img,
                })
        finally:
            for cap in caps.values():
                cap.release()

        pd.DataFrame(m2_rows).to_csv(t2_dir / "tier2_blinded_manifest.csv", index=False)
        pd.DataFrame(k2_rows).to_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv", index=False)
        print(f"Exported {len(m2_rows)} Tier 2 blinded human frames to {t2_dir}")

    # Export Tier 3 blinded A/B pairs across all 10 videos
    if args.tier3_per_video > 0 and tier3_pool:
        t3_dir = out_dir / "tier3_blinded"
        t3_img_dir = t3_dir / "tier3_ab_pairs"
        t3_img_dir.mkdir(parents=True, exist_ok=True)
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

                def args_for(src: str) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
                    pfx = "spec" if src == "spec2track" else "dlc"
                    return (
                        (float(rec[f"{pfx}_predator_torso_px_x"]), float(rec[f"{pfx}_predator_torso_px_y"])),
                        (float(rec[f"{pfx}_predator_nose_px_x"]), float(rec[f"{pfx}_predator_nose_px_y"])),
                        (float(rec[f"{pfx}_cricket_px_x"]), float(rec[f"{pfx}_cricket_px_y"])),
                    )

                pan_a = _draw_predation_overlay(img, *args_for(a_src), "Method A")
                pan_b = _draw_predation_overlay(img, *args_for(b_src), "Method B")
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
                    "species": rec["species"],
                    "frame": int(rec["frame"]),
                    "time_s": round(float(rec["time_s"]), 4),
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
        description="Spec2Track Three-Tier Predation Benchmark (Dunnarts + Mice, Pre-Capture)"
    )
    ap.add_argument("--predation-dir", type=Path, default=Path("predation"), help="Workspace predation directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <predation_dir>/benchmark_results)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Minimum DLC likelihood cutoff (default: 0.6)")
    ap.add_argument("--tier2-per-video", type=int, default=8, help="Stratified Tier 2 human frames per video (default: 8 -> 80 total)")
    ap.add_argument("--tier3-per-video", type=int, default=5, help="Blinded Tier 3 A/B disagreement pairs per video (default: 5 -> 50 total)")
    ap.add_argument("--min-gap-frames", type=int, default=5, help="Minimum frame separation within a video for Tier 3 pairs")
    ap.add_argument("--disagree-cm", type=float, default=2.5, help="Cm threshold flagging large disagreement (default: 2.5)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for stratified sampling & blinding")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
