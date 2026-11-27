#!/usr/bin/env python3
"""
Spec2Track Benchmark Toolkit — Blinded Adjudicator & Tier 2/3 Scorer
=====================================================================

Interactive GUI (for blinded raters) and headless CLI statistics reporter
(for unblinding Tier 3 A/B adjudications and Tier 2 dual-rater human accuracy).

Modes
-----
1. Tier 3 Blinded A/B Adjudication GUI (default):
       python benchmark/adjudicate_blinded.py path/to/tier3_blinded_manifest.csv --rater rater1
2. Tier 3 Unblinding & Binomial/Wilson Stats CLI:
       python benchmark/adjudicate_blinded.py --summarize tier3_scores_rater1.csv \\
           --key tier3_key_DO_NOT_OPEN.csv --out-dir results/assay1
3. Tier 2 Blinded Human Landmark Annotation GUI:
       python benchmark/adjudicate_blinded.py path/to/tier2_blinded_manifest.csv \\
           --mode tier2 --landmarks L_eye_ant L_eye_post R_eye_ant R_eye_post --rater rater1
4. Tier 2 Unblinding, Tracker Error & Inter-Rater Noise Floor CLI:
       python benchmark/adjudicate_blinded.py --score-tier2 tier2_human_rater1.csv \\
           --rater2 tier2_human_rater2.csv --key tier2_key_DO_NOT_OPEN.csv \\
           --tier1 tier1_frame_comparison.csv --eval-mode angle --out-dir results/assay1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats


# ---------------------------------------------------------------------------
# Statistical helpers (CLI-safe, no GUI dependencies)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def wrap_180(deg: np.ndarray) -> np.ndarray:
    arr = ((np.asarray(deg, dtype=float) + 180.0) % 360.0) - 180.0
    return np.where(np.isfinite(arr) & (arr <= -180.0), 180.0, arr)


def summarize_tier3(
    scores_csv: Path, key_csv: Path, out_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Unblind Tier 3 A/B votes and compute Wilson CIs + exact binomial test."""
    scores_df = pd.read_csv(scores_csv)
    key_df = pd.read_csv(key_csv)
    merged = key_df.merge(scores_df, on="pair_id", how="inner")
    if merged.empty:
        raise ValueError("No overlapping pair_id rows between scores CSV and key CSV.")

    outcomes: List[str] = []
    for _, row in merged.iterrows():
        ch = str(row["choice"]).strip().lower()
        if ch in ("a", "1", "a_better"):
            winner = str(row["A_is"])
            outcomes.append("spec2track_better" if winner == "spec2track" else "dlc_better")
        elif ch in ("b", "2", "b_better"):
            winner = str(row["B_is"])
            outcomes.append("spec2track_better" if winner == "spec2track" else "dlc_better")
        elif ch in ("both_wrong", "3", "x"):
            outcomes.append("both_wrong")
        else:
            outcomes.append("unscorable")

    merged["outcome"] = outcomes
    counts = {
        k: int((merged["outcome"] == k).sum())
        for k in ("spec2track_better", "dlc_better", "both_wrong", "unscorable")
    }
    n_total = len(merged)
    n_decisive = counts["spec2track_better"] + counts["dlc_better"]
    ci_spec = wilson_ci(counts["spec2track_better"], n_decisive)
    ci_dlc = wilson_ci(counts["dlc_better"], n_decisive)
    binom_p = (
        float(stats.binomtest(counts["spec2track_better"], n_decisive, p=0.5, alternative="two-sided").pvalue)
        if n_decisive > 0
        else float("nan")
    )

    summary = {
        "n_scored": n_total,
        "n_decisive": n_decisive,
        "counts": counts,
        "spec2track_win_pct_decisive": round(100.0 * counts["spec2track_better"] / n_decisive, 2) if n_decisive else float("nan"),
        "spec2track_wilson_95ci_decisive": [round(100.0 * ci_spec[0], 2), round(100.0 * ci_spec[1], 2)] if n_decisive else [float("nan"), float("nan")],
        "dlc_win_pct_decisive": round(100.0 * counts["dlc_better"] / n_decisive, 2) if n_decisive else float("nan"),
        "dlc_wilson_95ci_decisive": [round(100.0 * ci_dlc[0], 2), round(100.0 * ci_dlc[1], 2)] if n_decisive else [float("nan"), float("nan")],
        "exact_binomial_p": binom_p,
        "scores_csv": str(scores_csv.resolve()),
        "key_csv": str(key_csv.resolve()),
    }

    dest = out_dir if out_dir is not None else scores_csv.parent
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "tier3_unblinded_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    merged.to_csv(dest / "tier3_unblinded_details.csv", index=False)

    # Stacked horizontal summary bar
    fig, ax = plt.subplots(figsize=(7.5, 2.2), dpi=160)
    labels = ["Spec2Track better", "DLC/SLEAP better", "Both wrong", "Unscorable"]
    vals = [counts["spec2track_better"], counts["dlc_better"], counts["both_wrong"], counts["unscorable"]]
    colors = ["#1B9E77", "#D95F02", "#7570B3", "#999999"]
    left = 0.0
    for lbl, val, col in zip(labels, vals, colors):
        pct = 100.0 * val / max(1, n_total)
        ax.barh([0], [pct], left=left, color=col, height=0.55, label=f"{lbl} ({val})")
        if pct >= 7:
            ax.text(left + pct / 2.0, 0, f"{pct:.0f}%", va="center", ha="center", color="white", fontsize=9, fontweight="bold")
        left += pct
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("Percentage of Adjudicated Disagreements (%)")
    p_str = f"p={binom_p:.3g}" if np.isfinite(binom_p) else "p=NA"
    ax.set_title(f"Tier 3 Blinded Disagreement Adjudication (N={n_total}, decisive={n_decisive}, {p_str})", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(dest / "tier3_adjudication_bar.png", bbox_inches="tight")
    plt.close(fig)
    return summary


def _extract_human_quantity(df: pd.DataFrame, eval_mode: str) -> np.ndarray:
    """
    Derive either a 2D point (N, 2) or head-referenced eye angle series (N,)
    from a Tier 2 human landmark CSV.
    """
    cols = set(df.columns)
    if eval_mode == "point":
        # Pick the first landmark <name>_x, <name>_y
        x_cols = sorted([c for c in cols if c.endswith("_x")])
        if not x_cols:
            raise ValueError("No <landmark>_x columns found in Tier 2 human CSV.")
        lm = x_cols[0][:-2]
        return np.column_stack([
            pd.to_numeric(df[f"{lm}_x"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(df[f"{lm}_y"], errors="coerce").to_numpy(dtype=float),
        ])

    # Angle mode: compute mean eye chord angle (or first available eye chord)
    angles = []
    head_ang = np.zeros(len(df), dtype=float)
    if "Head_Center_x" in cols and "Head_Top_x" in cols:
        hx = pd.to_numeric(df["Head_Top_x"], errors="coerce") - pd.to_numeric(df["Head_Center_x"], errors="coerce")
        hy = pd.to_numeric(df["Head_Top_y"], errors="coerce") - pd.to_numeric(df["Head_Center_y"], errors="coerce")
        hv = np.isfinite(hx) & np.isfinite(hy)
        head_ang = np.where(hv, np.degrees(np.arctan2(hy, hx)), 0.0)

    for post_lm, ant_lm in [("L_eye_post", "L_eye_ant"), ("R_eye_post", "R_eye_ant"), ("L_Eye_Bottom", "L_Eye_Top"), ("R_Eye_Bottom", "R_Eye_Top")]:
        if f"{post_lm}_x" in cols and f"{ant_lm}_x" in cols:
            dx = pd.to_numeric(df[f"{ant_lm}_x"], errors="coerce") - pd.to_numeric(df[f"{post_lm}_x"], errors="coerce")
            dy = pd.to_numeric(df[f"{ant_lm}_y"], errors="coerce") - pd.to_numeric(df[f"{post_lm}_y"], errors="coerce")
            ang = np.where(np.isfinite(dx) & np.isfinite(dy), wrap_180(np.degrees(np.arctan2(dy, dx)) - head_ang), np.nan)
            angles.append(ang)
    if not angles:
        raise ValueError("Angle mode requires paired eye landmarks (e.g. L_eye_post, L_eye_ant).")
    return np.nanmean(np.vstack(angles), axis=0)


def score_tier2(
    r1_csv: Path,
    key_csv: Path,
    tier1_csv: Optional[Path],
    eval_mode: str,
    r2_csv: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Unblind Tier 2 human landmarks and compute tracker errors + human noise floor."""
    r1 = pd.read_csv(r1_csv)
    key = pd.read_csv(key_csv)

    m1 = key.merge(r1, on="item_id", how="inner")
    if tier1_csv is not None:
        t1 = pd.read_csv(tier1_csv)
        merge_keys = [c for c in ("video_folder", "frame") if c in m1.columns and c in t1.columns]
        if not merge_keys:
            merge_keys = ["frame"]
        m1 = m1.merge(t1, on=merge_keys, how="inner", suffixes=("", "_t1"))
    if m1.empty:
        raise ValueError("No overlapping item_id/frame rows across Tier 2 files.")

    out: Dict[str, Any] = {"eval_mode": eval_mode, "n_items": len(m1)}
    base_cols = [c for c in ("item_id", "video_folder", "species", "frame") if c in m1.columns]
    details = m1[base_cols].copy()

    if eval_mode == "multi_point":
        landmarks = sorted(c[:-2] for c in r1.columns if c.endswith("_x") and f"{c[:-2]}_y" in r1.columns)
        if not landmarks:
            raise ValueError("No <landmark>_x / <landmark>_y columns found in rater 1 CSV.")
        has_scale = "px_per_cm" in m1.columns
        px_per_cm = pd.to_numeric(m1["px_per_cm"], errors="coerce").to_numpy(dtype=float) if has_scale else np.full(len(m1), np.nan)
        r2 = pd.read_csv(r2_csv) if r2_csv is not None else None
        per_lm: Dict[str, Any] = {}

        for lm in landmarks:
            hx = pd.to_numeric(m1[f"{lm}_x"], errors="coerce").to_numpy(dtype=float)
            hy = pd.to_numeric(m1[f"{lm}_y"], errors="coerce").to_numpy(dtype=float)
            hv = np.isfinite(hx) & np.isfinite(hy)
            lm_res: Dict[str, Any] = {"n_human1_valid": int(hv.sum())}

            for tag, prefix in (("spec2track_vs_human1", "spec"), ("dlc_vs_human1", "dlc")):
                cx, cy = f"{prefix}_{lm}_px_x", f"{prefix}_{lm}_px_y"
                if cx not in m1.columns or cy not in m1.columns:
                    continue
                px = pd.to_numeric(m1[cx], errors="coerce").to_numpy(dtype=float)
                py = pd.to_numeric(m1[cy], errors="coerce").to_numpy(dtype=float)
                valid = hv & np.isfinite(px) & np.isfinite(py)
                if int(valid.sum()) >= 1:
                    d_px = np.hypot(px[valid] - hx[valid], py[valid] - hy[valid])
                    stats_d: Dict[str, Any] = {
                        "n_valid": int(valid.sum()),
                        "median_err_px": round(float(np.median(d_px)), 4),
                        "mae_px": round(float(np.mean(d_px)), 4),
                        "rmse_px": round(float(np.sqrt(np.mean(d_px ** 2))), 4),
                        "p95_err_px": round(float(np.percentile(d_px, 95)), 4),
                    }
                    details[f"{lm}_{tag}_px"] = np.nan
                    details.loc[valid, f"{lm}_{tag}_px"] = d_px
                    sc_v = valid & np.isfinite(px_per_cm) & (px_per_cm > 0)
                    if int(sc_v.sum()) >= 1:
                        d_cm = np.hypot(px[sc_v] - hx[sc_v], py[sc_v] - hy[sc_v]) / px_per_cm[sc_v]
                        stats_d.update({
                            "median_err_cm": round(float(np.median(d_cm)), 4),
                            "mae_cm": round(float(np.mean(d_cm)), 4),
                            "rmse_cm": round(float(np.sqrt(np.mean(d_cm ** 2))), 4),
                            "p95_err_cm": round(float(np.percentile(d_cm, 95)), 4),
                        })
                        details[f"{lm}_{tag}_cm"] = np.nan
                        details.loc[sc_v, f"{lm}_{tag}_cm"] = d_cm
                    lm_res[tag] = stats_d

            if r2 is not None and f"{lm}_x" in r2.columns and f"{lm}_y" in r2.columns:
                m12 = m1[["item_id", f"{lm}_x", f"{lm}_y"]].merge(
                    r2[["item_id", f"{lm}_x", f"{lm}_y"]], on="item_id", suffixes=("_r1", "_r2")
                )
                if not m12.empty:
                    q1x = pd.to_numeric(m12[f"{lm}_x_r1"], errors="coerce").to_numpy(dtype=float)
                    q1y = pd.to_numeric(m12[f"{lm}_y_r1"], errors="coerce").to_numpy(dtype=float)
                    q2x = pd.to_numeric(m12[f"{lm}_x_r2"], errors="coerce").to_numpy(dtype=float)
                    q2y = pd.to_numeric(m12[f"{lm}_y_r2"], errors="coerce").to_numpy(dtype=float)
                    vv = np.isfinite(q1x) & np.isfinite(q1y) & np.isfinite(q2x) & np.isfinite(q2y)
                    if int(vv.sum()) >= 1:
                        hd_px = np.hypot(q1x[vv] - q2x[vv], q1y[vv] - q2y[vv])
                        nf: Dict[str, Any] = {
                            "n_valid": int(vv.sum()),
                            "median_err_px": round(float(np.median(hd_px)), 4),
                            "mae_px": round(float(np.mean(hd_px)), 4),
                            "rmse_px": round(float(np.sqrt(np.mean(hd_px ** 2))), 4),
                            "p95_err_px": round(float(np.percentile(hd_px, 95)), 4),
                        }
                        if has_scale:
                            sc_map = m1.set_index("item_id")["px_per_cm"]
                            sc12 = pd.to_numeric(m12["item_id"].map(sc_map), errors="coerce").to_numpy(dtype=float)
                            sc_vv = vv & np.isfinite(sc12) & (sc12 > 0)
                            if int(sc_vv.sum()) >= 1:
                                hd_cm = np.hypot(q1x[sc_vv] - q2x[sc_vv], q1y[sc_vv] - q2y[sc_vv]) / sc12[sc_vv]
                                nf.update({
                                    "median_err_cm": round(float(np.median(hd_cm)), 4),
                                    "mae_cm": round(float(np.mean(hd_cm)), 4),
                                    "rmse_cm": round(float(np.sqrt(np.mean(hd_cm ** 2))), 4),
                                    "p95_err_cm": round(float(np.percentile(hd_cm, 95)), 4),
                                })
                        lm_res["human1_vs_human2_noise_floor"] = nf
            per_lm[lm] = lm_res
        out["landmarks"] = per_lm

    elif eval_mode == "angle":
        h1 = _extract_human_quantity(m1, "angle")
        spec_col = next((c for c in ("spec_conjugate_eye_deg", "spec_left_eye_deg", "spec_right_eye_deg") if c in m1.columns), None)
        dlc_col = next((c for c in ("dlc_conjugate_eye_deg", "dlc_left_eye_deg", "dlc_right_eye_deg") if c in m1.columns), None)
        if not spec_col or not dlc_col:
            raise ValueError("Could not find spec_*_deg / dlc_*_deg columns in tier1_frame_comparison.csv.")
        for label, col in (("spec2track_vs_human1", spec_col), ("dlc_vs_human1", dlc_col)):
            pred = pd.to_numeric(m1[col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(pred) & np.isfinite(h1)
            if int(valid.sum()) >= 2:
                # Best polarity + median offset removed (static landmark bias vs dynamic agreement)
                diff_pos = wrap_180(pred[valid] - h1[valid])
                diff_neg = wrap_180(pred[valid] + h1[valid])
                err_pos = np.abs(wrap_180(diff_pos - np.median(diff_pos)))
                err_neg = np.abs(wrap_180(diff_neg - np.median(diff_neg)))
                dyn_err = err_pos if np.sqrt(np.mean(err_pos ** 2)) <= np.sqrt(np.mean(err_neg ** 2)) else err_neg
                out[label] = {
                    "n_valid": int(valid.sum()),
                    "median_abs_err": round(float(np.median(dyn_err)), 4),
                    "mae": round(float(np.mean(dyn_err)), 4),
                    "rmse": round(float(np.sqrt(np.mean(dyn_err ** 2))), 4),
                    "p95_abs_err": round(float(np.percentile(dyn_err, 95)), 4),
                }
                details[f"{label}_err"] = np.nan
                details.loc[valid, f"{label}_err"] = dyn_err

        if r2_csv is not None:
            r2 = pd.read_csv(r2_csv)
            m12 = m1.merge(r2, on="item_id", suffixes=("_r1", "_r2"))
            # Re-extract cleanly per rater DataFrame indexed by item_id
            r1_sub = r1.set_index("item_id").loc[m12["item_id"]].reset_index()
            r2_sub = r2.set_index("item_id").loc[m12["item_id"]].reset_index()
            q1 = _extract_human_quantity(r1_sub, "angle")
            q2 = _extract_human_quantity(r2_sub, "angle")
            hv = np.isfinite(q1) & np.isfinite(q2)
            if int(hv.sum()) >= 2:
                hdiff = np.abs(wrap_180(q1[hv] - q2[hv]))
                out["human1_vs_human2_noise_floor"] = {
                    "n_valid": int(hv.sum()),
                    "median_abs_err": round(float(np.median(hdiff)), 4),
                    "mae": round(float(np.mean(hdiff)), 4),
                    "rmse": round(float(np.sqrt(np.mean(hdiff ** 2))), 4),
                    "p95_abs_err": round(float(np.percentile(hdiff, 95)), 4),
                }
    else:
        # 2D point distance in pixel/matched space (for raw frame px comparisons)
        h1_pts = _extract_human_quantity(m1, "point")
        sx_col = next((c for c in m1.columns if c.startswith("spec_") and c.endswith("_x_px") or c in ("spec_pupil_x_px", "spec_u_px")), None)
        sy_col = sx_col[:-4] + "y_px" if sx_col and sx_col.endswith("x_px") else ("spec_v_px" if sx_col == "spec_u_px" else None)
        dx_col = next((c for c in ("dlc_pupil_x_px", "dlc_x") if c in m1.columns), None)
        dy_col = next((c for c in ("dlc_pupil_y_px", "dlc_y") if c in m1.columns), None)
        for label, cx, cy in (("spec2track_vs_human1", sx_col, sy_col), ("dlc_vs_human1", dx_col, dy_col)):
            if not cx or not cy or cy not in m1.columns:
                continue
            px = pd.to_numeric(m1[cx], errors="coerce").to_numpy(dtype=float)
            py = pd.to_numeric(m1[cy], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(px) & np.isfinite(py) & np.isfinite(h1_pts[:, 0]) & np.isfinite(h1_pts[:, 1])
            if int(valid.sum()) >= 1:
                dist = np.hypot(px[valid] - h1_pts[valid, 0], py[valid] - h1_pts[valid, 1])
                out[label] = {
                    "n_valid": int(valid.sum()),
                    "median_err": round(float(np.median(dist)), 4),
                    "mae": round(float(np.mean(dist)), 4),
                    "rmse": round(float(np.sqrt(np.mean(dist ** 2))), 4),
                    "p95_err": round(float(np.percentile(dist, 95)), 4),
                }
                details[f"{label}_err"] = np.nan
                details.loc[valid, f"{label}_err"] = dist
        if r2_csv is not None:
            r2 = pd.read_csv(r2_csv)
            common = pd.Index(r1["item_id"]).intersection(pd.Index(r2["item_id"]))
            r1_sub = r1.set_index("item_id").loc[common].reset_index()
            r2_sub = r2.set_index("item_id").loc[common].reset_index()
            q1 = _extract_human_quantity(r1_sub, "point")
            q2 = _extract_human_quantity(r2_sub, "point")
            hv = np.isfinite(q1[:, 0]) & np.isfinite(q2[:, 0])
            if int(hv.sum()) >= 1:
                hdiff = np.hypot(q1[hv, 0] - q2[hv, 0], q1[hv, 1] - q2[hv, 1])
                out["human1_vs_human2_noise_floor"] = {
                    "n_valid": int(hv.sum()),
                    "median_err": round(float(np.median(hdiff)), 4),
                    "mae": round(float(np.mean(hdiff)), 4),
                    "rmse": round(float(np.sqrt(np.mean(hdiff ** 2))), 4),
                    "p95_err": round(float(np.percentile(hdiff, 95)), 4),
                }

    dest = out_dir if out_dir is not None else r1_csv.parent
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "tier2_accuracy_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    details.to_csv(dest / "tier2_accuracy_details.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Lazy-tkinter GUI modes
# ---------------------------------------------------------------------------

def launch_tier3_gui(manifest_csv: Path, rater: str) -> None:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import ImageTk

    manifest_df = pd.read_csv(manifest_csv)
    if manifest_df.empty:
        raise ValueError(f"Empty Tier 3 manifest: {manifest_csv}")

    base_dir = manifest_csv.parent
    out_csv = base_dir / f"tier3_scores_{rater}.csv"
    records: Dict[str, Dict[str, str]] = {}
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        for _, row in prev.iterrows():
            records[str(row["pair_id"])] = {
                "pair_id": str(row["pair_id"]),
                "choice": str(row["choice"]),
                "note": "" if pd.isna(row.get("note", "")) else str(row["note"]),
            }

    root = tk.Tk()
    root.title(f"Spec2Track Blinded A/B Adjudicator — Rater: {rater}")
    root.geometry("1280x780")

    idx_var = tk.IntVar(value=0)
    # Jump to first unscored item
    for idx, pid in enumerate(manifest_df["pair_id"].astype(str)):
        if pid not in records:
            idx_var.set(idx)
            break

    status_var = tk.StringVar()
    note_var = tk.StringVar()
    tk_img_ref = {"img": None}

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    ttk.Label(top, textvariable=status_var, font=("Helvetica", 12, "bold")).pack(side="left")

    canvas = tk.Label(root, bg="#111111")
    canvas.pack(fill="both", expand=True, padx=8, pady=4)

    ctrl = ttk.Frame(root, padding=8)
    ctrl.pack(fill="x")

    def save_csv() -> None:
        rows = [records[pid] for pid in manifest_df["pair_id"].astype(str) if pid in records]
        pd.DataFrame(rows, columns=["pair_id", "choice", "note"]).to_csv(out_csv, index=False)

    def render() -> None:
        i = max(0, min(len(manifest_df) - 1, idx_var.get()))
        idx_var.set(i)
        row = manifest_df.iloc[i]
        pid = str(row["pair_id"])
        img_p = base_dir / str(row["image_file"])
        cur = records.get(pid, {})
        choice_str = cur.get("choice", "UNSCORED")
        note_var.set(cur.get("note", ""))
        status_var.set(
            f"Pair {i + 1}/{len(manifest_df)} ({pid})  |  Saved: {len(records)}/{len(manifest_df)}  |  Choice: {choice_str}"
        )

        pil_img = Image.open(img_p)
        cw = max(800, root.winfo_width() - 40)
        ch = max(480, root.winfo_height() - 170)
        pil_img.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        tk_img_ref["img"] = tk_img
        canvas.configure(image=tk_img)

    def choose(label: str) -> None:
        i = idx_var.get()
        pid = str(manifest_df.iloc[i]["pair_id"])
        records[pid] = {"pair_id": pid, "choice": label, "note": note_var.get().strip()}
        save_csv()
        if i + 1 < len(manifest_df):
            idx_var.set(i + 1)
        else:
            messagebox.showinfo("Complete", f"All pairs scored! Saved to:\n{out_csv}")
        render()

    def step(delta: int) -> None:
        idx_var.set(max(0, min(len(manifest_df) - 1, idx_var.get() + delta)))
        render()

    for text, code in [
        ("1 / A Better", "A_better"),
        ("2 / B Better", "B_better"),
        ("3 / Both Wrong", "both_wrong"),
        ("4 / Unscorable", "unscorable"),
    ]:
        ttk.Button(ctrl, text=text, command=lambda c=code: choose(c)).pack(side="left", padx=4)

    ttk.Label(ctrl, text="Note:").pack(side="left", padx=(14, 4))
    ttk.Entry(ctrl, textvariable=note_var, width=24).pack(side="left", padx=2)
    ttk.Button(ctrl, text="< Prev", command=lambda: step(-1)).pack(side="right", padx=3)
    ttk.Button(ctrl, text="Next >", command=lambda: step(1)).pack(side="right", padx=3)

    root.bind("1", lambda e: choose("A_better"))
    root.bind("a", lambda e: choose("A_better"))
    root.bind("2", lambda e: choose("B_better"))
    root.bind("b", lambda e: choose("B_better"))
    root.bind("3", lambda e: choose("both_wrong"))
    root.bind("x", lambda e: choose("both_wrong"))
    root.bind("4", lambda e: choose("unscorable"))
    root.bind("u", lambda e: choose("unscorable"))
    root.bind("<Left>", lambda e: step(-1))
    root.bind("<Right>", lambda e: step(1))

    root.after(80, render)
    root.mainloop()


def launch_tier2_gui(manifest_csv: Path, landmarks: List[str], rater: str) -> None:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import ImageTk

    manifest_df = pd.read_csv(manifest_csv)
    if manifest_df.empty:
        raise ValueError(f"Empty Tier 2 manifest: {manifest_csv}")

    base_dir = manifest_csv.parent
    out_csv = base_dir / f"tier2_human_{rater}.csv"
    records: Dict[str, Dict[str, Any]] = {}
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        for _, row in prev.iterrows():
            records[str(row["item_id"])] = row.to_dict()

    root = tk.Tk()
    root.title(f"Spec2Track Blinded Landmark Annotator — Rater: {rater}")
    root.geometry("1200x820")

    idx_var = tk.IntVar(value=0)
    for idx, iid in enumerate(manifest_df["item_id"].astype(str)):
        if iid not in records:
            idx_var.set(idx)
            break

    state_var = tk.StringVar(value="visible")
    status_var = tk.StringVar()
    current_pts: Dict[str, Tuple[float, float]] = {}
    scale_state = {"scale": 1.0, "img_w": 1, "img_h": 1, "tk_img": None}

    top = ttk.Frame(root, padding=6)
    top.pack(fill="x")
    ttk.Label(top, textvariable=status_var, font=("Helvetica", 11, "bold")).pack(side="left")

    canvas = tk.Canvas(root, bg="#111111", cursor="crosshair")
    canvas.pack(fill="both", expand=True, padx=6, pady=4)

    ctrl = ttk.Frame(root, padding=6)
    ctrl.pack(fill="x")
    for st in ("visible", "occluded", "absent"):
        ttk.Radiobutton(ctrl, text=st, variable=state_var, value=st).pack(side="left", padx=4)

    def save_all() -> None:
        ordered = [records[iid] for iid in manifest_df["item_id"].astype(str) if iid in records]
        cols = ["item_id", "visibility_state"]
        for lm in landmarks:
            cols.extend([f"{lm}_x", f"{lm}_y"])
        pd.DataFrame(ordered, columns=cols).to_csv(out_csv, index=False)

    def next_needed_landmark() -> Optional[str]:
        for lm in landmarks:
            if lm not in current_pts:
                return lm
        return None

    def load_item() -> None:
        nonlocal current_pts
        i = max(0, min(len(manifest_df) - 1, idx_var.get()))
        idx_var.set(i)
        iid = str(manifest_df.iloc[i]["item_id"])
        rec = records.get(iid, {})
        state_var.set(str(rec.get("visibility_state", "visible")))
        current_pts = {}
        for lm in landmarks:
            vx, vy = rec.get(f"{lm}_x", np.nan), rec.get(f"{lm}_y", np.nan)
            if pd.notna(vx) and pd.notna(vy):
                current_pts[lm] = (float(vx), float(vy))
        redraw()

    def redraw() -> None:
        i = idx_var.get()
        row = manifest_df.iloc[i]
        iid = str(row["item_id"])
        nxt = next_needed_landmark()
        prompt = f"Click [{nxt}] (or press S to skip as NaN)" if nxt else "All landmarks placed — Save & Next (Enter)"
        status_var.set(f"Item {i + 1}/{len(manifest_df)} ({iid}) | Saved: {len(records)} | {prompt}")

        pil_img = Image.open(base_dir / str(row["image_file"]))
        cw = max(600, canvas.winfo_width())
        ch = max(400, canvas.winfo_height())
        sc = min(cw / pil_img.width, ch / pil_img.height, 2.0)
        nw, nh = max(1, int(round(pil_img.width * sc))), max(1, int(round(pil_img.height * sc)))
        disp = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(disp)
        scale_state.update({"scale": sc, "img_w": pil_img.width, "img_h": pil_img.height, "tk_img": tk_img})

        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=tk_img)
        for lm, (px, py) in current_pts.items():
            if np.isfinite(px) and np.isfinite(py):
                cx, cy = px * sc, py * sc
                canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, outline="#00FFFF", width=2)
                canvas.create_text(cx + 8, cy - 8, text=lm, fill="#FFD700", anchor="w", font=("Helvetica", 9, "bold"))

    def commit_and_advance() -> None:
        i = idx_var.get()
        iid = str(manifest_df.iloc[i]["item_id"])
        rec: Dict[str, Any] = {"item_id": iid, "visibility_state": state_var.get()}
        for lm in landmarks:
            pt = current_pts.get(lm, (np.nan, np.nan))
            rec[f"{lm}_x"] = pt[0]
            rec[f"{lm}_y"] = pt[1]
        records[iid] = rec
        save_all()
        if i + 1 < len(manifest_df):
            idx_var.set(i + 1)
            load_item()
        else:
            messagebox.showinfo("Complete", f"Saved {len(records)} annotations to:\n{out_csv}")
            redraw()

    def on_click(ev: Any) -> None:
        nxt = next_needed_landmark()
        if nxt is None:
            return
        sc = scale_state["scale"]
        px, py = ev.x / sc, ev.y / sc
        if 0 <= px <= scale_state["img_w"] and 0 <= py <= scale_state["img_h"]:
            current_pts[nxt] = (round(px, 2), round(py, 2))
            if next_needed_landmark() is None:
                commit_and_advance()
            else:
                redraw()

    def undo_last(_ev: Any = None) -> None:
        for lm in reversed(landmarks):
            if lm in current_pts:
                del current_pts[lm]
                redraw()
                return

    def skip_landmark(_ev: Any = None) -> None:
        nxt = next_needed_landmark()
        if nxt is not None:
            current_pts[nxt] = (np.nan, np.nan)
            if next_needed_landmark() is None:
                commit_and_advance()
            else:
                redraw()

    canvas.bind("<Button-1>", on_click)
    canvas.bind("<Button-3>", undo_last)
    root.bind("<BackSpace>", undo_last)
    root.bind("s", skip_landmark)
    root.bind("<Return>", lambda e: commit_and_advance())
    root.bind("<Left>", lambda e: (idx_var.set(max(0, idx_var.get() - 1)), load_item()))
    root.bind("<Right>", lambda e: (idx_var.set(min(len(manifest_df) - 1, idx_var.get() + 1)), load_item()))

    ttk.Button(ctrl, text="Undo (Right-Click / Backspace)", command=undo_last).pack(side="left", padx=6)
    ttk.Button(ctrl, text="Skip NaN (S)", command=skip_landmark).pack(side="left", padx=6)
    ttk.Button(ctrl, text="Save & Next (Enter)", command=commit_and_advance).pack(side="right", padx=6)

    root.after(100, load_item)
    root.mainloop()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Spec2Track Blinded Tier 2 / Tier 3 Annotator GUI & Unblinding Statistics CLI"
    )
    ap.add_argument("manifest", nargs="?", type=Path, default=None, help="Manifest CSV for GUI mode (tier3_blinded_manifest.csv or tier2_blinded_manifest.csv)")
    ap.add_argument("--mode", choices=("tier3", "tier2"), default="tier3", help="GUI annotation mode (default: tier3)")
    ap.add_argument("--rater", default="rater1", help="Rater identifier for saved score CSV (default: rater1)")
    ap.add_argument("--landmarks", nargs="+", default=["torso"], help="Landmark names to click in tier2 GUI mode")

    # Headless summarization / scoring flags
    ap.add_argument("--summarize", type=Path, default=None, help="Tier 3 scores CSV to unblind & summarize")
    ap.add_argument("--score-tier2", type=Path, default=None, help="Tier 2 human rater 1 CSV to unblind & score")
    ap.add_argument("--rater2", type=Path, default=None, help="Optional Tier 2 human rater 2 CSV for inter-rater noise floor")
    ap.add_argument("--key", type=Path, default=None, help="Corresponding *_key_DO_NOT_OPEN.csv")
    ap.add_argument("--tier1", type=Path, default=None, help="tier1_frame_comparison.csv (optional if key already embeds coords in multi_point mode)")
    ap.add_argument("--eval-mode", choices=("point", "angle", "multi_point"), default="angle", help="Tier 2 scoring geometry (point, angle, or multi_point)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for summaries")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.summarize is not None:
        if args.key is None:
            print("[ERROR] --key <tier3_key_DO_NOT_OPEN.csv> is required with --summarize.", file=sys.stderr)
            return 1
        sm = summarize_tier3(args.summarize, args.key, args.out_dir)
        print(json.dumps(sm, indent=2))
        return 0

    if args.score_tier2 is not None:
        if args.key is None:
            print("[ERROR] --key is required with --score-tier2.", file=sys.stderr)
            return 1
        if args.eval_mode != "multi_point" and args.tier1 is None:
            print("[ERROR] --tier1 is required with --score-tier2 for point/angle modes.", file=sys.stderr)
            return 1
        sm = score_tier2(args.score_tier2, args.key, args.tier1, args.eval_mode, args.rater2, args.out_dir)
        print(json.dumps(sm, indent=2))
        return 0

    if args.manifest is None:
        ap.print_help()
        return 1

    if args.mode == "tier2":
        launch_tier2_gui(args.manifest, list(args.landmarks), args.rater)
    else:
        launch_tier3_gui(args.manifest, args.rater)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
