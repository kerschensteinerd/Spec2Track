#!/usr/bin/env python3
"""
Spec2Track Benchmark — Adult & Larval Zebrafish OKR Suite (Tier 1 + Rescues)
=============================================================================

Evaluates frozen Spec2Track ``*_tracked.csv`` outputs across:
- **Adult Zebrafish OKR** (``zfish_adult/``: ``Example1`` baseline-failed rescue + ``Example2``/``Example3`` vs. SLEAP ``.analysis.csv``)
- **Larval Zebrafish OKR & Tail** (``zfish_larva/``: ``Example1`` baseline-failed rescue + ``Example2``/``Example3`` vs. DLC)

Reuses ``load_pose_csv`` and ``evaluate_okr`` from ``eval_vs_dlc.py`` without
treating SLEAP/DLC as ground truth. Quantifies angle concordance (bias-corrected
RMSE, MAE, Pearson r), eye-center precision (px and IOD-normalized), sync-flash
gating (Spec2Track NaN vs. baseline predictions during sync flashes), downstream
OKR slow-phase velocity & saccades, and full rescue metrics on ``Example1``
recordings where baseline deep-learning networks failed to track.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_vs_dlc import evaluate_okr, load_pose_csv, safe_pearson, wrap_180  # noqa: E402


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


def _find_one(folder: Path, pattern: str, exclude: Sequence[str] = ()) -> Optional[Path]:
    cands = sorted(
        Path(p)
        for p in glob.glob(str(folder / pattern))
        if not Path(p).name.startswith("._") and not any(ex in Path(p).name for ex in exclude)
    )
    return cands[0] if cands else None


def _compute_okr_endpoints(
    conj_deg: np.ndarray,
    time_s: np.ndarray,
    valid_mask: np.ndarray,
    saccade_vel_thresh: float = 40.0,
) -> Dict[str, Any]:
    """Compute OKR dynamic range, saccade count, and slow-phase speed consistently."""
    v_idx = np.where(valid_mask & np.isfinite(conj_deg))[0]
    if len(v_idx) < 5:
        return {
            "conj_p5_p95_range_deg": float("nan"),
            "conj_iqr_deg": float("nan"),
            "slow_phase_med_abs_vel_deg_s": float("nan"),
            "n_saccades": 0,
        }
    vals = conj_deg[v_idx]
    rng = float(np.percentile(vals, 95) - np.percentile(vals, 5))
    iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))

    dt = np.diff(time_s)
    dt_med = float(np.nanmedian(dt[dt > 0])) if np.any(dt > 0) else 0.1
    vel = np.full(len(conj_deg), np.nan, dtype=float)
    dtheta = wrap_180(np.diff(conj_deg))
    pair_ok = valid_mask[:-1] & valid_mask[1:] & np.isfinite(dtheta) & (dt > 0) & (dt <= 2.5 * dt_med)
    vel[1:] = np.where(pair_ok, dtheta / np.maximum(dt, 1e-6), np.nan)

    sac_mask = np.isfinite(vel) & (np.abs(vel) >= saccade_vel_thresh)
    sac_idx = np.where(sac_mask)[0]
    n_sac = 0
    last_i = -10
    for idx in sac_idx:
        if idx - last_i >= 3:
            n_sac += 1
            last_i = int(idx)

    # Dilate saccade mask by ±1 frame before computing slow-phase velocity
    slow_ok = np.isfinite(vel) & (~sac_mask)
    if len(sac_idx) > 0:
        excl = sac_mask.copy()
        excl[:-1] |= sac_mask[1:]
        excl[1:] |= sac_mask[:-1]
        slow_ok = np.isfinite(vel) & (~excl)
    slow_vel = float(np.median(np.abs(vel[slow_ok]))) if np.any(slow_ok) else float("nan")
    return {
        "conj_p5_p95_range_deg": round(rng, 3),
        "conj_iqr_deg": round(iqr, 3),
        "slow_phase_med_abs_vel_deg_s": round(slow_vel, 3) if math.isfinite(slow_vel) else float("nan"),
        "n_saccades": int(n_sac),
    }


def _discover_sessions(workspace_dir: Path) -> List[Dict[str, Any]]:
    specs = [
        ("zfish_adult", "Example1 could not tracked", "Adult Ex1 (SLEAP failed)", "adult_rescue"),
        ("zfish_adult", "Example2 tracked", "Adult Ex2 (SLEAP)", "adult_paired"),
        ("zfish_adult", "Example3 tracked", "Adult Ex3 (SLEAP)", "adult_paired"),
        ("zfish_larva", "Example1 could not tracked", "Larva Ex1 (DLC failed)", "larval_rescue"),
        ("zfish_larva", "Example2 tracked", "Larva Ex2 (DLC+Tail)", "larval_paired"),
        ("zfish_larva", "Example3 tracked", "Larva Ex3 (DLC Eyes)", "larval_paired"),
    ]
    out: List[Dict[str, Any]] = []
    for assay_dir, folder_name, label, role in specs:
        folder = workspace_dir / assay_dir / folder_name
        if not folder.is_dir():
            continue
        spec_csv = _find_one(folder, "*_tracked.csv")
        if spec_csv is None:
            continue
        pose_csv = _find_one(folder, "*.analysis.csv") if assay_dir == "zfish_adult" else _find_one(folder, "*DLC*.csv")
        preset = "zfish_adult_okr" if assay_dir == "zfish_adult" else "zfish_larval_okr_tail"
        out.append({
            "assay": assay_dir,
            "preset": preset,
            "folder_name": folder_name,
            "session_label": label,
            "role": role,
            "folder": folder,
            "spec_csv": spec_csv,
            "pose_csv": pose_csv,
        })
    return out


def evaluate_session(
    sess: Dict[str, Any],
    min_likelihood: float = 0.6,
    disagree_deg: float = 10.0,
    disagree_px: float = 10.0,
) -> Dict[str, Any]:
    spec_df = pd.read_csv(sess["spec_csv"])
    n = len(spec_df)
    time_s = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(dtype=float)
    iod_px = pd.to_numeric(spec_df["iod_px"], errors="coerce").to_numpy(dtype=float)
    iod_med = float(np.nanmedian(iod_px)) if np.any(np.isfinite(iod_px)) else float("nan")

    eye_state = spec_df["eye_tracking_state"].astype(str) if "eye_tracking_state" in spec_df.columns else spec_df["tracking_state"].astype(str)
    bad_eye = eye_state.isin(["flash", "occluded", "struggle", "not_present", "absent"]).to_numpy()
    flash_mask = (
        spec_df["sync_flash"].astype(str).str.upper().eq("ON").to_numpy()
        if "sync_flash" in spec_df.columns
        else eye_state.eq("flash").to_numpy()
    )
    struggle_cnt = int(eye_state.eq("struggle").sum())
    occluded_cnt = int(eye_state.eq("occluded").sum())
    low_conf_cnt = int(spec_df["tracking_state"].astype(str).eq("low_conf").sum()) if "tracking_state" in spec_df.columns else 0

    spec_conj = pd.to_numeric(spec_df["conjugate_eye_angle_deg"], errors="coerce").to_numpy(dtype=float)
    spec_eye_valid = (~bad_eye) & np.isfinite(spec_conj)
    spec_ep = _compute_okr_endpoints(spec_conj, time_s, spec_eye_valid)

    ep_row: Dict[str, Any] = {
        "assay": sess["assay"],
        "preset": sess["preset"],
        "session_label": sess["session_label"],
        "role": sess["role"],
        "n_frames": int(n),
        "iod_med_px": round(iod_med, 2) if math.isfinite(iod_med) else float("nan"),
        "flash_frames": int(flash_mask.sum()),
        "struggle_frames": struggle_cnt,
        "occluded_frames": occluded_cnt,
        "low_conf_frames": low_conf_cnt,
        "spec_eye_valid_pct": round(100.0 * float(spec_eye_valid.mean()), 2),
        "spec_nonflash_eye_valid_pct": round(
            100.0 * float((spec_eye_valid & ~flash_mask).sum()) / max(1, int((~flash_mask).sum())), 2
        ),
        "spec_conj_p5_p95_range_deg": spec_ep["conj_p5_p95_range_deg"],
        "spec_slow_phase_vel_deg_s": spec_ep["slow_phase_med_abs_vel_deg_s"],
        "spec_saccades": spec_ep["n_saccades"],
    }

    if sess["preset"] == "zfish_larval_okr_tail" and "tail_tracking_state" in spec_df.columns:
        t_st = spec_df["tail_tracking_state"].astype(str)
        tail_ok = t_st.isin(["visible", "partial"]).to_numpy() & (~flash_mask)
        t_tip = pd.to_numeric(spec_df["tail_tip_angle_deg"], errors="coerce").to_numpy(dtype=float)
        t_val = t_tip[tail_ok & np.isfinite(t_tip)]
        ep_row["spec_tail_tracked_pct"] = round(
            100.0 * float(tail_ok.sum()) / max(1, int((~flash_mask).sum())), 2
        )
        ep_row["spec_tail_tip_rms_deg"] = round(float(np.sqrt(np.mean(t_val ** 2))), 2) if t_val.size else float("nan")
        ep_row["spec_tail_tip_p95_deg"] = round(float(np.percentile(np.abs(t_val), 95)), 2) if t_val.size else float("nan")
    else:
        ep_row["spec_tail_tracked_pct"] = float("nan")
        ep_row["spec_tail_tip_rms_deg"] = float("nan")
        ep_row["spec_tail_tip_p95_deg"] = float("nan")

    pose_csv = sess["pose_csv"]
    if pose_csv is None:
        ep_row.update({
            "baseline_method": "SLEAP" if sess["assay"] == "zfish_adult" else "DLC",
            "baseline_status": "failed_not_tracked",
            "baseline_eye_valid_pct": 0.0,
            "baseline_nonflash_eye_valid_pct": 0.0,
            "baseline_flash_output_pct": float("nan"),
            "baseline_conj_p5_p95_range_deg": float("nan"),
            "baseline_slow_phase_vel_deg_s": float("nan"),
            "baseline_saccades": 0,
        })
        return {
            "session": sess,
            "endpoint_row": ep_row,
            "metrics": [],
            "time_s": time_s,
            "flash_mask": flash_mask,
            "spec_conj": spec_conj,
            "dlc_conj": np.full(n, np.nan, dtype=float),
        }

    fmt, pose_frames, parts = load_pose_csv(pose_csv)
    spec_frames = spec_df["frame"].to_numpy(dtype=int)
    f_to_row = {int(f): idx for idx, f in enumerate(pose_frames)}
    dlc_idx = np.array([f_to_row.get(int(f), -1) for f in spec_frames], dtype=int)

    eff_like = 0.0 if fmt == "sleap_analysis" else float(min_likelihood)
    summaries, comp_df, _, _ = evaluate_okr(
        spec_df=spec_df,
        parts=parts,
        dlc_idx=dlc_idx,
        min_like=eff_like,
        disagree_deg=disagree_deg,
        disagree_px=disagree_px,
        preset=sess["preset"],
    )

    # Enrich metrics with session tag and IOD-normalized center errors
    for row in summaries:
        row["assay"] = sess["assay"]
        row["session_label"] = sess["session_label"]
        row["baseline_format"] = fmt
        if row["kind"] == "position_2d" and math.isfinite(iod_med) and iod_med > 0:
            row["mae_iod"] = round(float(row["mae"]) / iod_med, 4) if math.isfinite(row["mae"]) else float("nan")
            row["median_abs_err_iod"] = round(float(row["median_abs_err"]) / iod_med, 4) if math.isfinite(row["median_abs_err"]) else float("nan")

    dlc_conj = pd.to_numeric(comp_df["dlc_conjugate_eye_deg"], errors="coerce").to_numpy(dtype=float) if "dlc_conjugate_eye_deg" in comp_df.columns else np.full(n, np.nan)
    dlc_eye_valid = np.isfinite(dlc_conj)
    base_nonflash = dlc_eye_valid & (~flash_mask)
    base_ep = _compute_okr_endpoints(dlc_conj, time_s, base_nonflash)

    flash_n = int(flash_mask.sum())
    spec_flash_nan_pct = round(100.0 * float(np.mean(~spec_eye_valid[flash_mask])), 2) if flash_n else float("nan")
    base_flash_valid_pct = round(100.0 * float(np.mean(dlc_eye_valid[flash_mask])), 2) if flash_n else float("nan")

    ep_row.update({
        "baseline_method": "SLEAP" if fmt == "sleap_analysis" else "DLC",
        "baseline_status": "tracked",
        "baseline_eye_valid_pct": round(100.0 * float(dlc_eye_valid.mean()), 2),
        "baseline_nonflash_eye_valid_pct": round(100.0 * float(base_nonflash.sum()) / max(1, int((~flash_mask).sum())), 2),
        "spec_flash_gated_nan_pct": spec_flash_nan_pct,
        "baseline_flash_output_pct": base_flash_valid_pct,
        "baseline_conj_p5_p95_range_deg": base_ep["conj_p5_p95_range_deg"],
        "baseline_slow_phase_vel_deg_s": base_ep["slow_phase_med_abs_vel_deg_s"],
        "baseline_saccades": base_ep["n_saccades"],
    })
    return {
        "session": sess,
        "endpoint_row": ep_row,
        "metrics": summaries,
        "time_s": time_s,
        "flash_mask": flash_mask,
        "spec_conj": spec_conj,
        "dlc_conj": dlc_conj,
    }


def make_overview_plot(results: Sequence[Dict[str, Any]], metrics_df: pd.DataFrame, out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    })
    fig = plt.figure(figsize=(14.5, 9.2), dpi=200)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25)

    # Panel A: Adult OKR traces (Ex2, Ex3 vs SLEAP + Ex1 rescue inset)
    ax_a = fig.add_subplot(gs[0, 0])
    adult_res = [r for r in results if r["session"]["assay"] == "zfish_adult"]
    y_shift = 0.0
    for idx, r in enumerate(adult_res):
        t = r["time_s"]
        sc = r["spec_conj"]
        dc = r["dlc_conj"]
        sc_c = sc - np.nanmedian(sc) + y_shift
        ax_a.plot(t, sc_c, color="#1B9E77", lw=1.1, label="Spec2Track" if idx == 0 else None)
        if np.any(np.isfinite(dc)):
            dc_c = dc - np.nanmedian(dc) + y_shift
            ax_a.plot(t, dc_c, color="#D95F02", lw=0.9, ls="--", alpha=0.85, label="SLEAP" if idx == 0 else None)
        else:
            ax_a.text(2.0, y_shift + 9.0, "SLEAP failed (0%)", color="#D95F02", fontsize=7.5, fontweight="bold")
        lbl = r["session"]["session_label"].replace("Adult ", "")
        ax_a.text(101.0, y_shift, lbl, va="center", ha="left", fontsize=7.5, color="#222222")
        y_shift += 36.0
    ax_a.set_xlim(0, 128)
    ax_a.set_yticks([])
    ax_a.set_xlabel("Time (s)")
    ax_a.set_title("A. Adult Zebrafish OKR: Conjugate Gaze & Example1 Rescue")
    ax_a.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel B: Larval OKR traces (Ex2, Ex3 vs DLC + Ex1 rescue)
    ax_b = fig.add_subplot(gs[0, 1])
    larva_res = [r for r in results if r["session"]["assay"] == "zfish_larva"]
    y_shift = 0.0
    for idx, r in enumerate(larva_res):
        t = r["time_s"]
        sc = r["spec_conj"]
        dc = r["dlc_conj"]
        sc_c = sc - np.nanmedian(sc) + y_shift
        ax_b.plot(t, sc_c, color="#1B9E77", lw=1.1, label="Spec2Track" if idx == 0 else None)
        if np.any(np.isfinite(dc)):
            dc_c = dc - np.nanmedian(dc) + y_shift
            ax_b.plot(t, dc_c, color="#7570B3", lw=0.9, ls="--", alpha=0.85, label="DeepLabCut" if idx == 0 else None)
        else:
            ax_b.text(2.0, y_shift + 9.0, "DLC failed (0%)", color="#7570B3", fontsize=7.5, fontweight="bold")
        lbl = r["session"]["session_label"].replace("Larva ", "")
        ax_b.text(101.0, y_shift, lbl, va="center", ha="left", fontsize=7.5, color="#222222")
        y_shift += 36.0
    ax_b.set_xlim(0, 130)
    ax_b.set_yticks([])
    ax_b.set_xlabel("Time (s)")
    ax_b.set_title("B. Larval Zebrafish OKR: Conjugate Gaze & Example1 Rescue")
    ax_b.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    ax_b.spines[["top", "right"]].set_visible(False)

    # Panel C: Non-flash eye coverage across all 6 recordings
    ax_c = fig.add_subplot(gs[1, 0])
    ep_rows = [r["endpoint_row"] for r in results]
    x = np.arange(len(ep_rows))
    w = 0.36
    spec_cov = [e["spec_nonflash_eye_valid_pct"] for e in ep_rows]
    base_cov = [e["baseline_nonflash_eye_valid_pct"] for e in ep_rows]
    ax_c.bar(x - w / 2, spec_cov, width=w, color="#1B9E77", label="Spec2Track")
    ax_c.bar(x + w / 2, base_cov, width=w, color="#D95F02", label="SLEAP / DLC")
    for xi, scv, bcv in zip(x, spec_cov, base_cov):
        ax_c.text(xi - w / 2, scv + 1.5, f"{scv:.0f}%", ha="center", va="bottom", fontsize=7)
        ax_c.text(xi + w / 2, bcv + 1.5, f"{bcv:.0f}%", ha="center", va="bottom", fontsize=7)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([e["session_label"].replace(" (", "\n(") for e in ep_rows], fontsize=7)
    ax_c.set_ylim(0, 114)
    ax_c.set_ylabel("Non-Flash Valid Coverage (%)")
    ax_c.set_title("C. Valid Eye Coverage & Failure Rescues (N = 6 Recordings)")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)
    ax_c.spines[["top", "right"]].set_visible(False)

    # Panel D: Dynamic angular accuracy (bias-corrected RMSE & Pearson r)
    ax_d = fig.add_subplot(gs[1, 1])
    ang_df = metrics_df[metrics_df["metric"].isin(["left_eye_angle_deg", "right_eye_angle_deg", "conjugate_eye_angle_deg"])].copy()
    paired_labels = list(dict.fromkeys(ang_df["session_label"]))
    metric_names = ["left_eye_angle_deg", "right_eye_angle_deg", "conjugate_eye_angle_deg"]
    short_names = ["Left Eye", "Right Eye", "Conjugate"]
    colors_d = ["#1B9E77", "#386CB0", "#E7298A"]
    x2 = np.arange(len(paired_labels)) * 1.15
    w2 = 0.28
    for m_i, (m_name, s_name, col) in enumerate(zip(metric_names, short_names, colors_d)):
        sub = ang_df[ang_df["metric"] == m_name].set_index("session_label")
        rmses = [float(sub.loc[lbl, "bias_corrected_rmse"]) if lbl in sub.index else 0.0 for lbl in paired_labels]
        rs = [float(sub.loc[lbl, "pearson_r"]) if lbl in sub.index else float("nan") for lbl in paired_labels]
        bars = ax_d.bar(x2 + (m_i - 1) * w2, rmses, width=w2 * 0.92, color=col, label=s_name)
        for b, rv in zip(bars, rs):
            h = b.get_height()
            txt = f"{h:.2f}°\nr={rv:.2f}" if math.isfinite(rv) else f"{h:.2f}°"
            ax_d.text(b.get_x() + b.get_width() / 2, h + 0.07, txt, ha="center", va="bottom", fontsize=6.0, linespacing=0.9)
    ax_d.set_xticks(x2)
    ax_d.set_xticklabels([l.replace(" (", "\n(") for l in paired_labels], fontsize=7.5)
    ax_d.set_ylim(0, max(4.2, float(ang_df["bias_corrected_rmse"].max()) * 1.28))
    ax_d.set_ylabel("Bias-Corrected RMSE vs. Baseline (°)")
    ax_d.set_title("D. Eye-Angle Agreement on Paired Recordings (N = 4)")
    ax_d.legend(loc="upper right", frameon=False, fontsize=7.5, ncol=3)
    ax_d.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-session Adult & Larval Zebrafish OKR Tier 1 Benchmark")
    ap.add_argument("--workspace-dir", type=Path, default=Path("."), help="Behavior tracking workspace root")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: <workspace>/benchmark_results/zfish_okr)")
    ap.add_argument("--min-likelihood", type=float, default=0.6, help="Min DLC likelihood (default: 0.6)")
    args = ap.parse_args(argv)

    ws = args.workspace_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (ws / "benchmark_results" / "zfish_okr")
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = _discover_sessions(ws)
    if not sessions:
        raise RuntimeError(f"No zfish_adult or zfish_larva recordings discovered under {ws}")

    results = [evaluate_session(s, min_likelihood=args.min_likelihood) for s in sessions]
    ep_df = pd.DataFrame([r["endpoint_row"] for r in results])
    all_metrics = [m for r in results for m in r["metrics"]]
    metrics_df = pd.DataFrame(all_metrics)

    ep_df.to_csv(out_dir / "tier1_zfish_okr_endpoints.csv", index=False)
    metrics_df.to_csv(out_dir / "tier1_zfish_okr_metrics.csv", index=False)
    make_overview_plot(results, metrics_df, out_dir / "tier1_zfish_okr_overview.png")

    def _agg(sub_assay: Optional[str]) -> Dict[str, Any]:
        sub = metrics_df if sub_assay is None else metrics_df[metrics_df["assay"] == sub_assay]
        summary_m: Dict[str, Any] = {}
        for m_name in ("left_eye_angle_deg", "right_eye_angle_deg", "conjugate_eye_angle_deg", "left_eye_center_px", "right_eye_center_px", "tail_tip_px"):
            mdf = sub[sub["metric"] == m_name]
            if mdf.empty:
                continue
            entry: Dict[str, Any] = {
                "n_sessions": int(len(mdf)),
                "pearson_r_median": round(float(mdf["pearson_r"].median()), 4),
                "bias_corrected_rmse_median": round(float(mdf["bias_corrected_rmse"].median()), 4),
                "mae_median": round(float(mdf["mae"].median()), 4),
                "median_abs_err_median": round(float(mdf["median_abs_err"].median()), 4),
            }
            if "mae_iod" in mdf.columns and mdf["mae_iod"].notna().any():
                entry["mae_iod_median"] = round(float(mdf["mae_iod"].median()), 4)
            summary_m[m_name] = entry
        return summary_m

    summary = {
        "n_total_recordings": int(len(results)),
        "n_paired_recordings": int(sum(1 for r in results if r["endpoint_row"]["baseline_status"] == "tracked")),
        "n_baseline_failed_rescues": int(sum(1 for r in results if r["endpoint_row"]["baseline_status"] == "failed_not_tracked")),
        "min_likelihood_dlc": float(args.min_likelihood),
        "cohorts": {
            "all_paired": _agg(None),
            "adult_paired": _agg("zfish_adult"),
            "larval_paired": _agg("zfish_larva"),
        },
        "sessions": [r["endpoint_row"] for r in results],
    }
    (out_dir / "tier1_zfish_okr_summary.json").write_text(json.dumps(_sanitize_json(summary), indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved OKR Tier 1 benchmark outputs to {out_dir}")
    print(json.dumps(_sanitize_json(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
