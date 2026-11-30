#!/usr/bin/env python3
"""
Spec2Track Benchmark Toolkit — Multi-Rater (3-Rater) Consensus & Reliability Suite
==================================================================================

Aggregates blinded Tier 2 landmark annotations (5 assays, 338 frames) and blinded
Tier 3 A/B disagreement adjudications (3 assays, 143 pairs) across independent
human raters (default: rater1, rater2, rater3) without overwriting individual
rater files.

Computes:
1. Tier 2 per-rater accuracy, all 3 pairwise human noise floors (especially
   independent non-author R2-R3), 3-rater median/majority consensus ground truth,
   author-excluded R2+R3 sensitivity checks, and Pupil visibility Fleiss' kappa
   and Gwet's AC1.
2. Tier 3 per-rater decisive win rates (95% Wilson CIs, exact binomial p),
   3-rater majority consensus (>=2/3 and 3/3 unanimous counts), Fleiss' kappa &
   Gwet's AC1 (4-class and 3-class), all pairwise agreement/Cohen's kappa metrics,
   and author-excluded R2+R3 decisive-agreement sensitivity checks.
3. Summary JSON, flat publication CSV tables (S1 Data), per-pair vote table, and
   a 4-panel overview figure (multirater_overview.png / .pdf).

Usage:
    python Spec2Track/benchmark/eval_multirater_consensus.py --workspace-dir .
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

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
from scipy import stats

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from adjudicate_blinded import (  # noqa: E402
    _cohen_kappa_binary,
    _extract_human_pupil_ellipses,
    _score_pupil_block,
    wilson_ci,
)


TIER2_CONFIGS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("predation", "multi_point", ("predator_torso", "predator_nose", "cricket")),
    ("looming", "multi_point", ("mouse_torso", "mouse_head")),
    ("open_field", "multi_point", ("mouse_torso",)),
    ("h_box", "multi_point", ("mouse_torso",)),
    ("pupil", "pupil_ellipse", ()),
)
TIER3_ASSAYS: Tuple[str, ...] = ("predation", "looming", "pupil")
CATS_4: Tuple[str, ...] = ("spec2track", "dlc_or_sleap", "both_wrong", "unscorable")
CATS_3: Tuple[str, ...] = ("spec2track", "dlc_or_sleap", "non_decisive")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def cohen_kappa_multiclass(
    y1: Sequence[str], y2: Sequence[str], labels: Sequence[str]
) -> float:
    """Compute unweighted Cohen's kappa across arbitrary categorical labels."""
    n = len(y1)
    if n == 0 or n != len(y2):
        return float("nan")
    idx = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    mat = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2):
        if a in idx and b in idx:
            mat[idx[a], idx[b]] += 1.0
    total = float(mat.sum())
    if total <= 0:
        return float("nan")
    po = float(np.trace(mat)) / total
    r_marg = mat.sum(axis=1) / total
    c_marg = mat.sum(axis=0) / total
    pe = float(np.sum(r_marg * c_marg))
    if (1.0 - pe) <= 1e-12:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def fleiss_kappa(counts_matrix: np.ndarray) -> float:
    """Exact Fleiss' kappa for an (N_items, K_categories) integer vote-count matrix."""
    arr = np.asarray(counts_matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return float("nan")
    n_raters = arr.sum(axis=1)
    if np.any(n_raters < 2) or np.any(n_raters != n_raters[0]):
        return float("nan")
    n = float(n_raters[0])
    n_items = float(arr.shape[0])
    p_i = (np.sum(arr ** 2, axis=1) - n) / (n * (n - 1.0))
    p_bar = float(np.mean(p_i))
    p_j = np.sum(arr, axis=0) / (n_items * n)
    p_e = float(np.sum(p_j ** 2))
    if (1.0 - p_e) <= 1e-12:
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def gwet_ac1(counts_matrix: np.ndarray) -> float:
    """Gwet's AC1 chance-corrected agreement (robust under high category prevalence)."""
    arr = np.asarray(counts_matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return float("nan")
    n_raters = arr.sum(axis=1)
    if np.any(n_raters < 2) or np.any(n_raters != n_raters[0]):
        return float("nan")
    n = float(n_raters[0])
    n_items, k = arr.shape
    p_i = (np.sum(arr ** 2, axis=1) - n) / (n * (n - 1.0))
    p_bar = float(np.mean(p_i))
    pi_j = np.sum(arr, axis=0) / (float(n_items) * n)
    p_e = float(np.sum(pi_j * (1.0 - pi_j)) / float(k - 1))
    if (1.0 - p_e) <= 1e-12:
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def _dist_metrics(
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    px_per_cm: np.ndarray,
    n_ref_valid: int,
) -> Dict[str, Any]:
    """2D Euclidean error stats in px and cm relative to a finite reference set."""
    v = np.isfinite(ax) & np.isfinite(ay) & np.isfinite(bx) & np.isfinite(by)
    n_val = int(v.sum())
    cov = round(100.0 * n_val / n_ref_valid, 2) if n_ref_valid > 0 else None
    out: Dict[str, Any] = {
        "n_ref_valid": int(n_ref_valid),
        "n_valid": n_val,
        "coverage_pct": cov,
    }
    if n_val >= 1:
        d_px = np.hypot(ax[v] - bx[v], ay[v] - by[v])
        out.update(
            {
                "median_err_px": round(float(np.median(d_px)), 4),
                "mae_px": round(float(np.mean(d_px)), 4),
                "rmse_px": round(float(np.sqrt(np.mean(d_px ** 2))), 4),
                "p95_err_px": round(float(np.percentile(d_px, 95)), 4),
            }
        )
        sc_v = v & np.isfinite(px_per_cm) & (px_per_cm > 0)
        if int(sc_v.sum()) >= 1:
            d_cm = np.hypot(ax[sc_v] - bx[sc_v], ay[sc_v] - by[sc_v]) / px_per_cm[sc_v]
            out.update(
                {
                    "median_err_cm": round(float(np.median(d_cm)), 4),
                    "mae_cm": round(float(np.mean(d_cm)), 4),
                    "rmse_cm": round(float(np.sqrt(np.mean(d_cm ** 2))), 4),
                    "p95_err_cm": round(float(np.percentile(d_cm, 95)), 4),
                }
            )
    return out


def _eval_multipoint_subset(
    df: pd.DataFrame,
    lm: str,
    raters: Sequence[str],
    px_per_cm: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate one landmark across raters, pairwise noise floors, 3-rater consensus, and R2+R3."""
    r_x: Dict[str, np.ndarray] = {}
    r_y: Dict[str, np.ndarray] = {}
    r_v: Dict[str, np.ndarray] = {}
    for r in raters:
        rx = pd.to_numeric(df[f"{lm}_x_{r}"], errors="coerce").to_numpy(dtype=float)
        ry = pd.to_numeric(df[f"{lm}_y_{r}"], errors="coerce").to_numpy(dtype=float)
        rv = np.isfinite(rx) & np.isfinite(ry)
        r_x[r], r_y[r], r_v[r] = rx, ry, rv

    spec_x = pd.to_numeric(df[f"spec_{lm}_px_x"], errors="coerce").to_numpy(dtype=float)
    spec_y = pd.to_numeric(df[f"spec_{lm}_px_y"], errors="coerce").to_numpy(dtype=float)
    dlc_x = pd.to_numeric(df[f"dlc_{lm}_px_x"], errors="coerce").to_numpy(dtype=float)
    dlc_y = pd.to_numeric(df[f"dlc_{lm}_px_y"], errors="coerce").to_numpy(dtype=float)

    per_rater: Dict[str, Any] = {}
    for r in raters:
        n_rv = int(r_v[r].sum())
        per_rater[r] = {
            "n_human_valid": n_rv,
            "spec2track": _dist_metrics(spec_x, spec_y, r_x[r], r_y[r], px_per_cm, n_rv),
            "dlc": _dist_metrics(dlc_x, dlc_y, r_x[r], r_y[r], px_per_cm, n_rv),
        }

    pairwise_noise_floor: Dict[str, Any] = {}
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            ra, rb = raters[i], raters[j]
            n_both = int((r_v[ra] & r_v[rb]).sum())
            pairwise_noise_floor[f"{ra}_vs_{rb}"] = _dist_metrics(
                r_x[ra], r_y[ra], r_x[rb], r_y[rb], px_per_cm, n_both
            )

    # 3-rater median consensus requiring >= 2 finite human clicks before computing nanmedian
    xs = np.vstack([np.where(r_v[r], r_x[r], np.nan) for r in raters])
    ys = np.vstack([np.where(r_v[r], r_y[r], np.nan) for r in raters])
    n_valid_raters = np.sum(np.isfinite(xs) & np.isfinite(ys), axis=0)
    mask_con = n_valid_raters >= 2
    cx = np.full(len(df), np.nan, dtype=float)
    cy = np.full(len(df), np.nan, dtype=float)
    if np.any(mask_con):
        cx[mask_con] = np.nanmedian(xs[:, mask_con], axis=0)
        cy[mask_con] = np.nanmedian(ys[:, mask_con], axis=0)
    n_con = int(mask_con.sum())

    per_rater_dist_to_consensus: Dict[str, Any] = {}
    for r in raters:
        per_rater_dist_to_consensus[r] = _dist_metrics(
            r_x[r], r_y[r], cx, cy, px_per_cm, int((mask_con & r_v[r]).sum())
        )

    consensus_3rater = {
        "n_items_total": int(len(df)),
        "n_consensus_valid": n_con,
        "n_all_3_valid": int((n_valid_raters == len(raters)).sum()),
        "spec2track_vs_consensus": _dist_metrics(spec_x, spec_y, cx, cy, px_per_cm, n_con),
        "dlc_vs_consensus": _dist_metrics(dlc_x, dlc_y, cx, cy, px_per_cm, n_con),
        "rater_dist_to_consensus": per_rater_dist_to_consensus,
    }

    # Author-excluded R2+R3 midpoint sensitivity check
    r2_r3_sensitivity: Dict[str, Any] = {}
    if len(raters) >= 3:
        r2, r3 = raters[1], raters[2]
        m23 = r_v[r2] & r_v[r3]
        cx23 = np.full(len(df), np.nan, dtype=float)
        cy23 = np.full(len(df), np.nan, dtype=float)
        if np.any(m23):
            cx23[m23] = 0.5 * (r_x[r2][m23] + r_x[r3][m23])
            cy23[m23] = 0.5 * (r_y[r2][m23] + r_y[r3][m23])
        n23 = int(m23.sum())
        r2_r3_sensitivity = {
            "n_r2_r3_both_valid": n23,
            "spec2track_vs_r2_r3_mid": _dist_metrics(spec_x, spec_y, cx23, cy23, px_per_cm, n23),
            "dlc_vs_r2_r3_mid": _dist_metrics(dlc_x, dlc_y, cx23, cy23, px_per_cm, n23),
        }

    return {
        "per_rater": per_rater,
        "pairwise_noise_floor": pairwise_noise_floor,
        "consensus_3rater": consensus_3rater,
        "author_excluded_r2_r3": r2_r3_sensitivity,
    }


def evaluate_tier2(workspace: Path, raters: Sequence[str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute multi-rater Tier 2 consensus, noise floors, and tracker accuracy across all 5 assays."""
    results: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []

    for assay, eval_mode, landmarks in TIER2_CONFIGS:
        t2_dir = workspace / assay / "benchmark_results" / "tier2_blinded"
        key_df = pd.read_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv")
        rater_dfs = {r: pd.read_csv(t2_dir / f"tier2_human_{r}.csv") for r in raters}

        if eval_mode == "multi_point":
            merged = key_df.copy()
            for r in raters:
                rdf = rater_dfs[r][["item_id"] + [f"{lm}_{ax}" for lm in landmarks for ax in ("x", "y")]].copy()
                rename_map = {f"{lm}_{ax}": f"{lm}_{ax}_{r}" for lm in landmarks for ax in ("x", "y")}
                merged = merged.merge(rdf.rename(columns=rename_map), on="item_id", how="inner")

            sc = pd.to_numeric(merged["px_per_cm"], errors="coerce").to_numpy(dtype=float)
            assay_block: Dict[str, Any] = {
                "eval_mode": eval_mode,
                "n_items": int(len(merged)),
                "landmarks": {},
            }
            for lm in landmarks:
                lm_res = _eval_multipoint_subset(merged, lm, raters, sc)
                assay_block["landmarks"][lm] = lm_res

                con = lm_res["consensus_3rater"]
                r23_nf = lm_res["pairwise_noise_floor"].get("rater2_vs_rater3", {})
                r12_nf = lm_res["pairwise_noise_floor"].get("rater1_vs_rater2", {})
                r13_nf = lm_res["pairwise_noise_floor"].get("rater1_vs_rater3", {})
                r23_sens = lm_res["author_excluded_r2_r3"]
                s_c = con["spec2track_vs_consensus"]
                d_c = con["dlc_vs_consensus"]
                flat_rows.append(
                    {
                        "assay": assay,
                        "landmark": lm,
                        "unit": "cm",
                        "n_items": len(merged),
                        "n_consensus_valid": con["n_consensus_valid"],
                        "spec2track_cov_pct": s_c.get("coverage_pct"),
                        "spec2track_med_vs_con": s_c.get("median_err_cm"),
                        "spec2track_rmse_vs_con": s_c.get("rmse_err_cm", s_c.get("rmse_cm")),
                        "spec2track_p95_vs_con": s_c.get("p95_err_cm"),
                        "dlc_cov_pct": d_c.get("coverage_pct"),
                        "dlc_med_vs_con": d_c.get("median_err_cm"),
                        "dlc_rmse_vs_con": d_c.get("rmse_cm"),
                        "dlc_p95_vs_con": d_c.get("p95_err_cm"),
                        "noise_r2_r3_med": r23_nf.get("median_err_cm"),
                        "noise_r2_r3_rmse": r23_nf.get("rmse_cm"),
                        "noise_r1_r2_med": r12_nf.get("median_err_cm"),
                        "noise_r1_r3_med": r13_nf.get("median_err_cm"),
                        "spec2track_med_vs_r2_r3": r23_sens.get("spec2track_vs_r2_r3_mid", {}).get("median_err_cm"),
                        "spec2track_rmse_vs_r2_r3": r23_sens.get("spec2track_vs_r2_r3_mid", {}).get("rmse_cm"),
                        "dlc_med_vs_r2_r3": r23_sens.get("dlc_vs_r2_r3_mid", {}).get("median_err_cm"),
                        "dlc_rmse_vs_r2_r3": r23_sens.get("dlc_vs_r2_r3_mid", {}).get("rmse_cm"),
                    }
                )

            if "species" in merged.columns and merged["species"].nunique() > 1:
                by_sp: Dict[str, Any] = {}
                for sp, sub in merged.groupby("species", sort=True):
                    sub = sub.reset_index(drop=True)
                    sc_sp = pd.to_numeric(sub["px_per_cm"], errors="coerce").to_numpy(dtype=float)
                    by_sp[str(sp)] = {
                        "n_items": int(len(sub)),
                        "landmarks": {lm: _eval_multipoint_subset(sub, lm, raters, sc_sp) for lm in landmarks},
                    }
                assay_block["by_species"] = by_sp

            results[assay] = assay_block

        elif eval_mode == "pupil_ellipse":
            item_order = key_df["item_id"]
            rat_fit: Dict[str, Dict[str, np.ndarray]] = {}
            for r in raters:
                aligned = rater_dfs[r].set_index("item_id").loc[item_order].reset_index()
                cx, cy, diam, _, _, _, vis = _extract_human_pupil_ellipses(aligned)
                rat_fit[r] = {"cx": cx, "cy": cy, "diam": diam, "vis": vis}

            trackers = [
                ("spec2track", "spec_pupil_x_px", "spec_pupil_y_px", "spec_pupil_diam_px"),
                ("dlc", "dlc_pupil_x_px", "dlc_pupil_y_px", "dlc_pupil_diam_px"),
                ("dlc_raw", "dlc_raw_pupil_x_px", "dlc_raw_pupil_y_px", "dlc_raw_pupil_diam_px"),
            ]
            t_arrays = {
                t_name: (
                    pd.to_numeric(key_df[xcol], errors="coerce").to_numpy(dtype=float),
                    pd.to_numeric(key_df[ycol], errors="coerce").to_numpy(dtype=float),
                    pd.to_numeric(key_df[dcol], errors="coerce").to_numpy(dtype=float),
                )
                for t_name, xcol, ycol, dcol in trackers
            }

            per_rater_p: Dict[str, Any] = {}
            for r in raters:
                rf = rat_fit[r]
                per_rater_p[r] = {"n_human_visible": int(rf["vis"].sum())}
                for t_name, (px, py, pd_) in t_arrays.items():
                    blk, _, _ = _score_pupil_block(px, py, pd_, rf["cx"], rf["cy"], rf["diam"], rf["vis"])
                    per_rater_p[r][t_name] = blk

            pairwise_p: Dict[str, Any] = {}
            for i in range(len(raters)):
                for j in range(i + 1, len(raters)):
                    ra, rb = raters[i], raters[j]
                    fa, fb = rat_fit[ra], rat_fit[rb]
                    nf_blk, _, _ = _score_pupil_block(
                        fb["cx"], fb["cy"], fb["diam"], fa["cx"], fa["cy"], fa["diam"], fa["vis"]
                    )
                    kap = _cohen_kappa_binary(fa["vis"], fb["vis"])
                    nf_blk["visibility"] = {
                        "n_total": int(len(fa["vis"])),
                        "accuracy": round(float(np.mean(fa["vis"] == fb["vis"])), 4),
                        "cohen_kappa": round(kap, 4) if np.isfinite(kap) else None,
                    }
                    pairwise_p[f"{ra}_vs_{rb}"] = nf_blk

            # 3-rater visibility majority + median ellipse parameters on visible majority
            vis_mat = np.vstack([rat_fit[r]["vis"].astype(int) for r in raters])
            vis_sum = vis_mat.sum(axis=0)
            maj_vis = vis_sum >= 2
            n_items = len(key_df)
            con_cx = np.full(n_items, np.nan, dtype=float)
            con_cy = np.full(n_items, np.nan, dtype=float)
            con_d = np.full(n_items, np.nan, dtype=float)
            if np.any(maj_vis):
                cxs = np.vstack([np.where(rat_fit[r]["vis"], rat_fit[r]["cx"], np.nan) for r in raters])
                cys = np.vstack([np.where(rat_fit[r]["vis"], rat_fit[r]["cy"], np.nan) for r in raters])
                ds = np.vstack([np.where(rat_fit[r]["vis"], rat_fit[r]["diam"], np.nan) for r in raters])
                con_cx[maj_vis] = np.nanmedian(cxs[:, maj_vis], axis=0)
                con_cy[maj_vis] = np.nanmedian(cys[:, maj_vis], axis=0)
                con_d[maj_vis] = np.nanmedian(ds[:, maj_vis], axis=0)

            vis_counts = np.column_stack([vis_sum, len(raters) - vis_sum])
            con_p: Dict[str, Any] = {
                "n_items_total": int(n_items),
                "n_majority_visible": int(maj_vis.sum()),
                "n_majority_blink": int((~maj_vis).sum()),
                "n_unanimous_vis_3of3": int(((vis_sum == 3) | (vis_sum == 0)).sum()),
                "unanimous_vis_pct": round(100.0 * float(np.mean((vis_sum == 3) | (vis_sum == 0))), 2),
                "visibility_fleiss_kappa": round(fleiss_kappa(vis_counts), 4),
                "visibility_gwet_ac1": round(gwet_ac1(vis_counts), 4),
            }
            for t_name, (px, py, pd_) in t_arrays.items():
                blk, _, _ = _score_pupil_block(px, py, pd_, con_cx, con_cy, con_d, maj_vis)
                con_p[f"{t_name}_vs_consensus"] = blk

            # Author-excluded R2+R3 midpoint sensitivity
            r2_r3_p: Dict[str, Any] = {}
            if len(raters) >= 3:
                f2, f3 = rat_fit[raters[1]], rat_fit[raters[2]]
                agree_vis = f2["vis"] == f3["vis"]
                both_vis23 = f2["vis"] & f3["vis"]
                cx23 = np.full(n_items, np.nan, dtype=float)
                cy23 = np.full(n_items, np.nan, dtype=float)
                d23 = np.full(n_items, np.nan, dtype=float)
                if np.any(both_vis23):
                    cx23[both_vis23] = 0.5 * (f2["cx"][both_vis23] + f3["cx"][both_vis23])
                    cy23[both_vis23] = 0.5 * (f2["cy"][both_vis23] + f3["cy"][both_vis23])
                    d23[both_vis23] = 0.5 * (f2["diam"][both_vis23] + f3["diam"][both_vis23])
                r2_r3_p = {
                    "n_r2_r3_agree_vis_state": int(agree_vis.sum()),
                    "n_r2_r3_both_visible": int(both_vis23.sum()),
                }
                for t_name, (px, py, pd_) in t_arrays.items():
                    blk23, _, _ = _score_pupil_block(
                        px[agree_vis], py[agree_vis], pd_[agree_vis],
                        cx23[agree_vis], cy23[agree_vis], d23[agree_vis], f2["vis"][agree_vis],
                    )
                    r2_r3_p[f"{t_name}_vs_r2_r3_agreed"] = blk23

            results[assay] = {
                "eval_mode": eval_mode,
                "n_items": int(n_items),
                "per_rater": per_rater_p,
                "pairwise_noise_floor": pairwise_p,
                "consensus_3rater": con_p,
                "author_excluded_r2_r3": r2_r3_p,
            }

            s_con = con_p["spec2track_vs_consensus"]
            d_con = con_p["dlc_vs_consensus"]
            dr_con = con_p["dlc_raw_vs_consensus"]
            nf23 = pairwise_p.get("rater2_vs_rater3", {})
            nf12 = pairwise_p.get("rater1_vs_rater2", {})
            nf13 = pairwise_p.get("rater1_vs_rater3", {})
            s23 = r2_r3_p.get("spec2track_vs_r2_r3_agreed", {})
            d23s = r2_r3_p.get("dlc_vs_r2_r3_agreed", {})
            flat_rows.append(
                {
                    "assay": "pupil",
                    "landmark": "pupil_diam",
                    "unit": "px",
                    "n_items": int(n_items),
                    "n_consensus_valid": con_p["n_majority_visible"],
                    "spec2track_cov_pct": round(100.0 * s_con["visibility"]["visible_recall"], 2),
                    "spec2track_med_vs_con": s_con["diam_px"].get("median_abs_err_px"),
                    "spec2track_rmse_vs_con": s_con["diam_px"].get("rmse_px"),
                    "spec2track_p95_vs_con": s_con["diam_px"].get("p95_abs_err_px"),
                    "dlc_cov_pct": round(100.0 * d_con["visibility"]["visible_recall"], 2),
                    "dlc_med_vs_con": d_con["diam_px"].get("median_abs_err_px"),
                    "dlc_rmse_vs_con": d_con["diam_px"].get("rmse_px"),
                    "dlc_p95_vs_con": d_con["diam_px"].get("p95_abs_err_px"),
                    "noise_r2_r3_med": nf23.get("diam_px", {}).get("median_abs_err_px"),
                    "noise_r2_r3_rmse": nf23.get("diam_px", {}).get("rmse_px"),
                    "noise_r1_r2_med": nf12.get("diam_px", {}).get("median_abs_err_px"),
                    "noise_r1_r3_med": nf13.get("diam_px", {}).get("median_abs_err_px"),
                    "spec2track_med_vs_r2_r3": s23.get("diam_px", {}).get("median_abs_err_px"),
                    "spec2track_rmse_vs_r2_r3": s23.get("diam_px", {}).get("rmse_px"),
                    "dlc_med_vs_r2_r3": d23s.get("diam_px", {}).get("median_abs_err_px"),
                    "dlc_rmse_vs_r2_r3": d23s.get("diam_px", {}).get("rmse_px"),
                    "dlc_raw_rmse_vs_con": dr_con["diam_px"].get("rmse_px"),
                    "spec2track_vis_acc": s_con["visibility"].get("accuracy"),
                    "dlc_vis_acc": d_con["visibility"].get("accuracy"),
                    "vis_fleiss_kappa": con_p["visibility_fleiss_kappa"],
                }
            )

    return results, flat_rows


def _unblind_choice(choice: str, a_is: str, b_is: str) -> str:
    ch = str(choice).strip().lower()
    if ch in ("a", "1", "a_better"):
        return str(a_is)
    if ch in ("b", "2", "b_better"):
        return str(b_is)
    if ch in ("both_wrong", "3", "x"):
        return "both_wrong"
    return "unscorable"


def _collapse_3class(label: str) -> str:
    return label if label in ("spec2track", "dlc_or_sleap") else "non_decisive"


def _binomial_summary(n_spec: int, n_dlc: int) -> Dict[str, Any]:
    n_dec = n_spec + n_dlc
    if n_dec <= 0:
        return {
            "n_decisive": 0,
            "spec2track_wins": 0,
            "dlc_wins": 0,
            "spec2track_win_pct_decisive": None,
            "wilson_95ci_decisive": [None, None],
            "exact_binomial_p": None,
        }
    lo, hi = wilson_ci(n_spec, n_dec)
    pval = float(stats.binomtest(n_spec, n_dec, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_decisive": int(n_dec),
        "spec2track_wins": int(n_spec),
        "dlc_wins": int(n_dlc),
        "spec2track_win_pct_decisive": round(100.0 * n_spec / n_dec, 2),
        "wilson_95ci_decisive": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "exact_binomial_p": pval,
    }


def _summarize_tier3_subset(df: pd.DataFrame, raters: Sequence[str]) -> Dict[str, Any]:
    n_total = len(df)
    per_rater: Dict[str, Any] = {}
    for r in raters:
        vc = df[f"u_{r}"].value_counts().to_dict()
        counts = {c: int(vc.get(c, 0)) for c in CATS_4}
        blk = _binomial_summary(counts["spec2track"], counts["dlc_or_sleap"])
        blk["counts"] = counts
        blk["n_scored"] = int(n_total)
        per_rater[r] = blk

    # 3-rater majority consensus (>= 2/3)
    vc_maj = df["majority_consensus"].value_counts().to_dict()
    maj_counts = {c: int(vc_maj.get(c, 0)) for c in (*CATS_4, "no_majority")}
    n_unam = int(df["is_unanimous_3of3"].sum())
    n_maj_reached = int((df["majority_consensus"] != "no_majority").sum())
    maj_blk = _binomial_summary(maj_counts["spec2track"], maj_counts["dlc_or_sleap"])
    maj_blk.update(
        {
            "n_scored": int(n_total),
            "counts": maj_counts,
            "n_unanimous_3of3": n_unam,
            "unanimous_3of3_pct": round(100.0 * n_unam / n_total, 2) if n_total else None,
            "n_majority_reached": n_maj_reached,
            "majority_reached_pct": round(100.0 * n_maj_reached / n_total, 2) if n_total else None,
        }
    )

    # 3-rater reliability (Fleiss' kappa & Gwet's AC1 on 4-class and 3-class)
    mat4 = np.array(
        [[sum(row[f"u_{r}"] == c for r in raters) for c in CATS_4] for _, row in df.iterrows()],
        dtype=int,
    )
    mat3 = np.column_stack([mat4[:, 0], mat4[:, 1], mat4[:, 2] + mat4[:, 3]])
    reliability = {
        "fleiss_kappa_4class": round(fleiss_kappa(mat4), 4),
        "fleiss_kappa_3class": round(fleiss_kappa(mat3), 4),
        "gwet_ac1_4class": round(gwet_ac1(mat4), 4),
        "gwet_ac1_3class": round(gwet_ac1(mat3), 4),
    }

    # All pairwise agreements
    pairwise: Dict[str, Any] = {}
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            ra, rb = raters[i], raters[j]
            ua = df[f"u_{ra}"].tolist()
            ub = df[f"u_{rb}"].tolist()
            ua3 = [_collapse_3class(x) for x in ua]
            ub3 = [_collapse_3class(x) for x in ub]
            n_exact = int(sum(x == y for x, y in zip(ua, ub)))
            dec_mask = (df[f"u_{ra}"].isin(["spec2track", "dlc_or_sleap"])) & (
                df[f"u_{rb}"].isin(["spec2track", "dlc_or_sleap"])
            )
            n_dd = int(dec_mask.sum())
            n_dd_agree = int((df.loc[dec_mask, f"u_{ra}"] == df.loc[dec_mask, f"u_{rb}"]).sum())
            pairwise[f"{ra}_vs_{rb}"] = {
                "n_total": int(n_total),
                "n_exact_agree": n_exact,
                "exact_agreement_pct": round(100.0 * n_exact / n_total, 2) if n_total else None,
                "n_doubly_decisive": n_dd,
                "n_doubly_decisive_agree": n_dd_agree,
                "doubly_decisive_agreement_pct": round(100.0 * n_dd_agree / n_dd, 2) if n_dd else None,
                "cohen_kappa_4class": round(cohen_kappa_multiclass(ua, ub, CATS_4), 4),
                "cohen_kappa_3class": round(cohen_kappa_multiclass(ua3, ub3, CATS_3), 4),
            }

    # Author-excluded R2+R3 decisive-agreement sensitivity
    r2_r3_sens: Dict[str, Any] = {}
    if len(raters) >= 3:
        r2, r3 = raters[1], raters[2]
        m_dd = (df[f"u_{r2}"].isin(["spec2track", "dlc_or_sleap"])) & (
            df[f"u_{r3}"].isin(["spec2track", "dlc_or_sleap"])
        )
        m_ag = m_dd & (df[f"u_{r2}"] == df[f"u_{r3}"])
        n_sp23 = int((m_ag & (df[f"u_{r2}"] == "spec2track")).sum())
        n_dl23 = int((m_ag & (df[f"u_{r2}"] == "dlc_or_sleap")).sum())
        r2_r3_sens = _binomial_summary(n_sp23, n_dl23)
        r2_r3_sens["n_r2_r3_doubly_decisive"] = int(m_dd.sum())
        r2_r3_sens["n_r2_r3_decisive_agree"] = int(m_ag.sum())

    return {
        "n_pairs": int(n_total),
        "per_rater": per_rater,
        "majority_consensus": maj_blk,
        "reliability_3rater": reliability,
        "pairwise_agreement": pairwise,
        "author_excluded_r2_r3_agreed": r2_r3_sens,
    }


def evaluate_tier3(
    workspace: Path, raters: Sequence[str]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]:
    """Unblind Tier 3 across raters and compute majority consensus + reliability metrics."""
    vote_frames: List[pd.DataFrame] = []
    results: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []

    for assay in TIER3_ASSAYS:
        t3_dir = workspace / assay / "benchmark_results" / "tier3_blinded"
        m = pd.read_csv(t3_dir / "tier3_key_DO_NOT_OPEN.csv").copy()
        m.insert(0, "assay", assay)
        for r in raters:
            rdf = pd.read_csv(t3_dir / f"tier3_scores_{r}.csv")[["pair_id", "choice"]].rename(
                columns={"choice": f"choice_{r}"}
            )
            m = m.merge(rdf, on="pair_id", how="inner")
            m[f"u_{r}"] = [
                _unblind_choice(ch, a, b)
                for ch, a, b in zip(m[f"choice_{r}"], m["A_is"], m["B_is"])
            ]

        maj_list: List[str] = []
        unam_list: List[bool] = []
        for _, row in m.iterrows():
            votes = [row[f"u_{r}"] for r in raters]
            vc = pd.Series(votes).value_counts()
            top_cnt = int(vc.iloc[0])
            maj_list.append(str(vc.index[0]) if top_cnt >= 2 else "no_majority")
            unam_list.append(top_cnt == len(raters))
        m["majority_consensus"] = maj_list
        m["is_unanimous_3of3"] = unam_list

        vote_frames.append(m)
        results[assay] = _summarize_tier3_subset(m, raters)

    pooled_df = pd.concat(vote_frames, ignore_index=True)
    results["pooled"] = _summarize_tier3_subset(pooled_df, raters)

    for key_name in (*TIER3_ASSAYS, "pooled"):
        blk = results[key_name]
        maj = blk["majority_consensus"]
        rel = blk["reliability_3rater"]
        pw12 = blk["pairwise_agreement"].get("rater1_vs_rater2", {})
        pw13 = blk["pairwise_agreement"].get("rater1_vs_rater3", {})
        pw23 = blk["pairwise_agreement"].get("rater2_vs_rater3", {})
        r23_ag = blk["author_excluded_r2_r3_agreed"]
        row: Dict[str, Any] = {
            "assay": key_name,
            "n_pairs": blk["n_pairs"],
        }
        for r in raters:
            pr = blk["per_rater"][r]
            row[f"{r}_spec_wins"] = pr["spec2track_wins"]
            row[f"{r}_decisive"] = pr["n_decisive"]
            row[f"{r}_win_pct"] = pr["spec2track_win_pct_decisive"]
            row[f"{r}_binom_p"] = pr["exact_binomial_p"]
        row.update(
            {
                "maj_spec_wins": maj["spec2track_wins"],
                "maj_dlc_wins": maj["dlc_wins"],
                "maj_both_wrong": maj["counts"]["both_wrong"],
                "maj_no_majority": maj["counts"]["no_majority"],
                "maj_decisive": maj["n_decisive"],
                "maj_win_pct": maj["spec2track_win_pct_decisive"],
                "maj_ci95_lo": maj["wilson_95ci_decisive"][0],
                "maj_ci95_hi": maj["wilson_95ci_decisive"][1],
                "maj_binom_p": maj["exact_binomial_p"],
                "unanimous_3of3_n": maj["n_unanimous_3of3"],
                "unanimous_3of3_pct": maj["unanimous_3of3_pct"],
                "fleiss_kappa_4class": rel["fleiss_kappa_4class"],
                "fleiss_kappa_3class": rel["fleiss_kappa_3class"],
                "gwet_ac1_4class": rel["gwet_ac1_4class"],
                "r1_r2_exact_pct": pw12.get("exact_agreement_pct"),
                "r1_r3_exact_pct": pw13.get("exact_agreement_pct"),
                "r2_r3_exact_pct": pw23.get("exact_agreement_pct"),
                "r2_r3_dd_pct": pw23.get("doubly_decisive_agreement_pct"),
                "r2_r3_agreed_win_pct": r23_ag.get("spec2track_win_pct_decisive"),
                "r2_r3_agreed_spec": r23_ag.get("spec2track_wins"),
                "r2_r3_agreed_n": r23_ag.get("n_decisive"),
            }
        )
        flat_rows.append(row)

    return results, flat_rows, pooled_df


def make_overview_figure(t2: Dict[str, Any], t3: Dict[str, Any], out_dir: Path) -> None:
    """Create a 4-panel multi-rater consensus overview figure (.png & .pdf)."""
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(15.5, 9.6), dpi=220)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28)

    col_spec = "#1B9E77"
    col_dlc = "#D95F02"
    col_nf = "#4D648D"
    col_r1 = "#2B5B84"
    col_r2 = "#3B8EA5"
    col_r3 = "#66A182"
    col_maj = "#117A65"
    col_dlc_raw = "#E6AB02"

    # ------------------------------------------------------------------
    # Panel A: Tier 2 Arena Accuracy vs 3-Rater Consensus (cm)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    arena_items = [
        ("Predation\nTorso", "predation", "predator_torso"),
        ("Predation\nCricket", "predation", "cricket"),
        ("Looming\nTorso", "looming", "mouse_torso"),
        ("Open Field\nTorso", "open_field", "mouse_torso"),
        ("H-Box\nTorso", "h_box", "mouse_torso"),
    ]
    x = np.arange(len(arena_items))
    w = 0.26
    y_cap = 3.25

    spec_rmse, spec_med, spec_cov = [], [], []
    dlc_rmse, dlc_med, dlc_cov = [], [], []
    nf_rmse, nf_med = [], []
    for _, assay, lm in arena_items:
        lm_d = t2[assay]["landmarks"][lm]
        sc = lm_d["consensus_3rater"]["spec2track_vs_consensus"]
        dc = lm_d["consensus_3rater"]["dlc_vs_consensus"]
        nf = lm_d["pairwise_noise_floor"]["rater2_vs_rater3"]
        spec_rmse.append(sc["rmse_cm"])
        spec_med.append(sc["median_err_cm"])
        spec_cov.append(sc["coverage_pct"])
        dlc_rmse.append(dc["rmse_cm"])
        dlc_med.append(dc["median_err_cm"])
        dlc_cov.append(dc["coverage_pct"])
        nf_rmse.append(nf["rmse_cm"])
        nf_med.append(nf["median_err_cm"])

    dlc_plot_h = [min(v, y_cap - 0.12) for v in dlc_rmse]
    ax_a.bar(x - w, spec_rmse, width=w, color=col_spec, alpha=0.88, label="Spec2Track vs. 3-Rater Consensus (RMSE)")
    ax_a.bar(x, dlc_plot_h, width=w, color=col_dlc, alpha=0.88, label="DLC (L >= 0.6) vs. 3-Rater Consensus (RMSE)")
    ax_a.bar(x + w, nf_rmse, width=w, color=col_nf, alpha=0.82, label="Independent R2-R3 Noise Floor (RMSE)")

    # Overlay median error as white-bordered diamonds
    ax_a.scatter(x - w, spec_med, marker="D", s=26, facecolor="white", edgecolor="#0F5C45", linewidth=1.2, zorder=4, label="Median error (diamond)")
    ax_a.scatter(x, [min(v, y_cap - 0.15) for v in dlc_med], marker="D", s=26, facecolor="white", edgecolor="#8C3D01", linewidth=1.2, zorder=4)
    ax_a.scatter(x + w, nf_med, marker="D", s=26, facecolor="white", edgecolor="#28354D", linewidth=1.2, zorder=4)

    for i in range(len(arena_items)):
        ax_a.text(x[i] - w, spec_rmse[i] + 0.06, f"{spec_rmse[i]:.2f}\n({spec_cov[i]:.0f}%)", ha="center", va="bottom", fontsize=7.2, color="#0F5C45", fontweight="bold")
        if dlc_rmse[i] > y_cap - 0.15:
            # Visual axis-break band across capped bar
            bx = x[i]
            by = y_cap - 0.42
            ax_a.add_patch(Polygon([[bx - w * 0.55, by - 0.07], [bx + w * 0.55, by + 0.02], [bx + w * 0.55, by + 0.12], [bx - w * 0.55, by + 0.03]], closed=True, facecolor="white", edgecolor="#333333", linewidth=0.7, zorder=5))
            ax_a.text(bx, dlc_plot_h[i] + 0.06, f"{dlc_rmse[i]:.2f}!\n({dlc_cov[i]:.0f}%)", ha="center", va="bottom", fontsize=7.2, color="#8C3D01", fontweight="bold")
        else:
            ax_a.text(x[i], dlc_rmse[i] + 0.06, f"{dlc_rmse[i]:.2f}\n({dlc_cov[i]:.0f}%)", ha="center", va="bottom", fontsize=7.2, color="#8C3D01")
        ax_a.text(x[i] + w, nf_rmse[i] + 0.06, f"{nf_rmse[i]:.2f}", ha="center", va="bottom", fontsize=7.2, color="#28354D")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([it[0] for it in arena_items], fontsize=8.5)
    ax_a.set_ylim(0, 3.95)
    ax_a.set_ylabel("Error vs. Consensus / Floor (cm)", fontsize=9.5, fontweight="bold")
    ax_a.set_title("A. Tier 2 Arena Accuracy vs. 3-Rater Consensus (n = 278 frames)", fontsize=10.5, fontweight="bold", loc="left")
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)
    ax_a.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, ncol=1)

    # ------------------------------------------------------------------
    # Panel B: Tier 2 Pupil Consensus (n = 60 frames)
    # ------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.32)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    p_con = t2["pupil"]["consensus_3rater"]
    p_nf = t2["pupil"]["pairwise_noise_floor"]["rater2_vs_rater3"]
    b1_labels = ["Spec2Track", "DLC\n(L>=0.6)", "DLC\n(Raw)", "R2-R3\nFloor"]
    b1_rmse = [
        p_con["spec2track_vs_consensus"]["diam_px"]["rmse_px"],
        p_con["dlc_vs_consensus"]["diam_px"]["rmse_px"],
        p_con["dlc_raw_vs_consensus"]["diam_px"]["rmse_px"],
        p_nf["diam_px"]["rmse_px"],
    ]
    b1_med = [
        p_con["spec2track_vs_consensus"]["diam_px"]["median_err_px"] if "median_err_px" in p_con["spec2track_vs_consensus"]["diam_px"] else p_con["spec2track_vs_consensus"]["diam_px"]["median_abs_err_px"],
        p_con["dlc_vs_consensus"]["diam_px"]["median_abs_err_px"],
        p_con["dlc_raw_vs_consensus"]["diam_px"]["median_abs_err_px"],
        p_nf["diam_px"]["median_abs_err_px"],
    ]
    b1_cols = [col_spec, col_dlc, col_dlc_raw, col_nf]
    cap_px = 11.5
    b1_h = [min(v, cap_px) for v in b1_rmse]
    xb1 = np.arange(len(b1_labels))
    ax_b1.bar(xb1, b1_h, width=0.58, color=b1_cols, alpha=0.88)
    ax_b1.scatter(xb1, b1_med, marker="D", s=26, facecolor="white", edgecolor="#222222", linewidth=1.1, zorder=4)
    for i in range(len(b1_labels)):
        if b1_rmse[i] > cap_px:
            ax_b1.add_patch(Polygon([[xb1[i] - 0.31, cap_px - 1.4], [xb1[i] + 0.31, cap_px - 1.0], [xb1[i] + 0.31, cap_px - 0.55], [xb1[i] - 0.31, cap_px - 0.95]], closed=True, facecolor="white", edgecolor="#333333", linewidth=0.7, zorder=5))
        ax_b1.text(xb1[i], b1_h[i] + 0.3, f"{b1_rmse[i]:.1f}\n(med {b1_med[i]:.1f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels(b1_labels, fontsize=7.8)
    ax_b1.set_ylim(0, 14.2)
    ax_b1.set_ylabel("Pupil Diameter Error (px)", fontsize=8.8, fontweight="bold")
    ax_b1.set_title("B1. Pupil Diam. Error", fontsize=9.8, fontweight="bold", loc="left")
    ax_b1.grid(axis="y", linestyle=":", alpha=0.45)

    # B2: Visibility Recall & Overall Accuracy
    b2_cats = ["Visible\nRecall (%)", "Overall Vis.\nAcc. (%)"]
    xb2 = np.arange(len(b2_cats))
    wb2 = 0.25
    s_vis = [100.0 * p_con["spec2track_vs_consensus"]["visibility"]["visible_recall"], 100.0 * p_con["spec2track_vs_consensus"]["visibility"]["accuracy"]]
    d_vis = [100.0 * p_con["dlc_vs_consensus"]["visibility"]["visible_recall"], 100.0 * p_con["dlc_vs_consensus"]["visibility"]["accuracy"]]
    dr_vis = [100.0 * p_con["dlc_raw_vs_consensus"]["visibility"]["visible_recall"], 100.0 * p_con["dlc_raw_vs_consensus"]["visibility"]["accuracy"]]
    ax_b2.bar(xb2 - wb2, s_vis, width=wb2, color=col_spec, alpha=0.88, label="Spec2Track")
    ax_b2.bar(xb2, d_vis, width=wb2, color=col_dlc, alpha=0.88, label="DLC (L>=0.6)")
    ax_b2.bar(xb2 + wb2, dr_vis, width=wb2, color=col_dlc_raw, alpha=0.88, label="DLC (Raw)")
    for i in range(2):
        ax_b2.text(xb2[i] - wb2, s_vis[i] + 1.5, f"{s_vis[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F5C45")
        ax_b2.text(xb2[i], d_vis[i] + 1.5, f"{d_vis[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#8C3D01")
        ax_b2.text(xb2[i] + wb2, dr_vis[i] + 1.5, f"{dr_vis[i]:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#7D5C00")
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels(b2_cats, fontsize=8.0)
    ax_b2.set_ylim(0, 118)
    ax_b2.set_ylabel("Percentage (%)", fontsize=8.8, fontweight="bold")
    ax_b2.set_title(f"B2. Visibility (κ={p_con['visibility_fleiss_kappa']:.2f})", fontsize=9.8, fontweight="bold", loc="left")
    ax_b2.grid(axis="y", linestyle=":", alpha=0.45)
    ax_b2.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Tier 3 Blinded A/B Win Rates across Raters & Majority
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    t3_keys = [("Predation\n(n=50)", "predation"), ("Looming\n(n=45)", "looming"), ("Pupil\n(n=48)", "pupil"), ("Pooled\n(n=143)", "pooled")]
    xc = np.arange(len(t3_keys))
    wc = 0.19
    series_specs = [
        ("Rater 1", "r1", col_r1, -1.5 * wc),
        ("Rater 2 (Indep.)", "r2", col_r2, -0.5 * wc),
        ("Rater 3 (Indep.)", "r3", col_r3, 0.5 * wc),
        ("3-Rater Majority", "maj", col_maj, 1.5 * wc),
    ]
    for label, tag, color, offset in series_specs:
        vals, lo_err, hi_err, cnt_txt = [], [], [], []
        for _, k in t3_keys:
            if tag == "maj":
                blk = t3[k]["majority_consensus"]
            else:
                rmap = {"r1": "rater1", "r2": "rater2", "r3": "rater3"}
                blk = t3[k]["per_rater"][rmap[tag]]
            pct = blk["spec2track_win_pct_decisive"]
            if tag == "maj":
                lo, hi = blk["wilson_95ci_decisive"]
            else:
                l_ci, h_ci = wilson_ci(blk["spec2track_wins"], blk["n_decisive"])
                lo, hi = 100.0 * l_ci, 100.0 * h_ci
            vals.append(pct)
            lo_err.append(max(0.0, pct - lo))
            hi_err.append(max(0.0, hi - pct))
            cnt_txt.append((blk["spec2track_wins"], blk["n_decisive"], blk["exact_binomial_p"]))

        bars = ax_c.bar(xc + offset, vals, width=wc, color=color, alpha=0.9, label=label)
        ax_c.errorbar(xc + offset, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=5)
        if tag == "maj":
            for i, (b, (nw, nd, pv)) in enumerate(zip(bars, cnt_txt)):
                ax_c.text(
                    xc[i] + offset,
                    vals[i] + hi_err[i] + 1.8,
                    f"{pct_fmt(vals[i])}\n{nw}/{nd}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#0B5345",
                )

    ax_c.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, label="50% chance")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([k[0] for k in t3_keys], fontsize=8.8)
    ax_c.set_ylim(0, 118)
    ax_c.set_ylabel("Spec2Track Decisive Win Rate (%)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. Tier 3 Blinded A/B Win Rates (with 95% Wilson CIs)", fontsize=10.5, fontweight="bold", loc="left")
    ax_c.grid(axis="y", linestyle=":", alpha=0.45)
    ax_c.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Tier 3 3-Rater Consensus & Reliability Breakdown
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    d_keys = list(reversed(t3_keys))
    yd = np.arange(len(d_keys))

    for idx_y, (lbl, k) in enumerate(d_keys):
        blk = t3[k]
        maj = blk["majority_consensus"]
        rel = blk["reliability_3rater"]
        pw23 = blk["pairwise_agreement"]["rater2_vs_rater3"]
        n_tot = blk["n_pairs"]

        # Split Spec2Track majority into 3/3 unanimous vs 2/3 majority
        # Count unanimous spec2track directly from majority counts & unanimous:
        # Let's compute exact percentages using counts
        c_spec = maj["counts"]["spec2track"]
        c_dlc = maj["counts"]["dlc_or_sleap"]
        c_bw = maj["counts"]["both_wrong"] + maj["counts"]["unscorable"]
        c_nm = maj["counts"]["no_majority"]

        # Also know unanimous 3/3 total vs spec2track unanimous via quick check passed?
        # Wait: let's stack Spec2Track Maj, DLC/SLEAP Maj, Both Wrong, No Majority
        segs = [
            ("Spec2Track Majority", c_spec, col_maj),
            ("DLC/SLEAP Majority", c_dlc, col_dlc),
            ("Both Wrong / Unsc.", c_bw, "#7570B3"),
            ("No Majority", c_nm, "#B0B0B0"),
        ]
        left = 0.0
        for s_lbl, cnt, s_col in segs:
            pct = 100.0 * cnt / max(1, n_tot)
            ax_d.barh(
                idx_y,
                pct,
                left=left,
                height=0.52,
                color=s_col,
                alpha=0.9,
                label=s_lbl if idx_y == 0 else None,
            )
            if pct >= 7.5:
                ax_d.text(left + pct / 2.0, idx_y, f"{cnt}\n({pct:.0f}%)", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
            left += pct

        annot = (
            f"3/3 unam: {maj['unanimous_3of3_pct']:.0f}%\n"
            f"Fleiss κ={rel['fleiss_kappa_4class']:.2f} | AC1={rel['gwet_ac1_4class']:.2f}\n"
            f"R2-R3 dec: {pw23['doubly_decisive_agreement_pct']:.1f}%"
        )
        ax_d.text(102.0, idx_y, annot, va="center", ha="left", fontsize=7.4, color="#222222")

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([k[0].replace("\n", " ") for k in d_keys], fontsize=8.8)
    ax_d.set_xlim(0, 152)
    ax_d.set_xticks([0, 20, 40, 60, 80, 100])
    ax_d.set_xlabel("Percentage of Adjudicated Pairs (%)", fontsize=9.5, fontweight="bold")
    ax_d.set_title("D. Tier 3 Majority Breakdown & Inter-Rater Reliability", fontsize=10.5, fontweight="bold", loc="left")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.40, -0.17), ncol=2, frameon=False, fontsize=7.8)

    fig.suptitle(
        "Three-Rater Blinded Validation & Consensus Summary (Tier 2: n = 338 frames | Tier 3: n = 143 pairs)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_dir / "multirater_overview.png", dpi=220, bbox_inches="tight")
    fig.savefig(out_dir / "multirater_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def pct_fmt(v: Optional[float]) -> str:
    return f"{v:.1f}%" if v is not None and np.isfinite(v) else "NA"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-rater (3-rater) Tier 2/3 consensus & reliability benchmark.")
    ap.add_argument("--workspace-dir", type=Path, default=Path("."), help="Workspace root directory")
    ap.add_argument("--raters", default="rater1,rater2,rater3", help="Comma-separated rater IDs (default: rater1,rater2,rater3)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <workspace>/benchmark_results/multirater_consensus)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    workspace = args.workspace_dir.resolve()
    raters = tuple(r.strip() for r in str(args.raters).split(",") if r.strip())
    if len(raters) < 3:
        raise ValueError(f"Expected at least 3 raters for multi-rater consensus, got: {raters}")
    out_dir = (args.out_dir or (workspace / "benchmark_results" / "multirater_consensus")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t2_res, t2_rows = evaluate_tier2(workspace, raters)
    t3_res, t3_rows, t3_votes = evaluate_tier3(workspace, raters)

    summary = _sanitize_json(
        {
            "raters": list(raters),
            "tier2_total_frames": int(sum(t2_res[a]["n_items"] for a, _, _ in TIER2_CONFIGS)),
            "tier3_total_pairs": int(t3_res["pooled"]["n_pairs"]),
            "tier2": t2_res,
            "tier3": t3_res,
        }
    )

    (out_dir / "multirater_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(t2_rows).to_csv(out_dir / "tier2_multirater_table.csv", index=False)
    pd.DataFrame(t3_rows).to_csv(out_dir / "tier3_multirater_table.csv", index=False)
    t3_votes.to_csv(out_dir / "tier3_multirater_votes.csv", index=False)
    make_overview_figure(summary["tier2"], summary["tier3"], out_dir)

    print(f"[OK] Wrote multi-rater summary to {out_dir}")
    print("\n=== Tier 2 vs. 3-Rater Consensus & R2-R3 Noise Floor ===")
    for row in t2_rows:
        print(
            f"  {row['assay']:10s} {row['landmark']:15s} | "
            f"Spec: med={row['spec2track_med_vs_con']} rmse={row['spec2track_rmse_vs_con']} {row['unit']} ({row['spec2track_cov_pct']}%) | "
            f"DLC: med={row['dlc_med_vs_con']} rmse={row['dlc_rmse_vs_con']} {row['unit']} ({row['dlc_cov_pct']}%) | "
            f"R2-R3 floor med={row['noise_r2_r3_med']} {row['unit']}"
        )

    print("\n=== Tier 3 3-Rater Majority Consensus & Reliability ===")
    for row in t3_rows:
        print(
            f"  {row['assay']:10s} (n={row['n_pairs']:3d}): "
            f"R1={row['r1_spec_wins'] if 'r1_spec_wins' in row else row['rater1_spec_wins']}/{row['rater1_decisive']} ({row['rater1_win_pct']}%), "
            f"R2={row['rater2_spec_wins']}/{row['rater2_decisive']} ({row['rater2_win_pct']}%), "
            f"R3={row['rater3_spec_wins']}/{row['rater3_decisive']} ({row['rater3_win_pct']}%) | "
            f"Maj={row['maj_spec_wins']}/{row['maj_decisive']} ({row['maj_win_pct']}%, p={row['maj_binom_p']:.3e}) | "
            f"3/3={row['unanimous_3of3_pct']}%, Fleiss_k={row['fleiss_kappa_4class']}, AC1={row['gwet_ac1_4class']}, R2-R3_dd={row['r2_r3_dd_pct']}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
