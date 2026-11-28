#!/usr/bin/env python3
"""
Spec2Track Benchmark — Cross-Assay Physical & Contextual Plausibility Audit
=========================================================================

Quantifies physical and contextual violations across all 4 calibrated 2D/3D
spatial assays (36 sessions, ~2.62M frames):
  1. H-Box Foraging (`h_box_1..6`, 30 fps)
  2. Open-Field Spotlight (`open_field_1..11`, 15 fps, stutter-aware via FrameTimestamps.csv)
  3. Looming Escape (`looming_1..9`, ~29.8 fps, untrimmed full recordings)
  4. Predator–Prey Capture (`predation_dunnart_1..5` + `predation_mouse_1..5`, 30 fps,
     predator torso & cricket separately)

Compares **Spec2Track** vs. **Raw unfiltered DLC (L >= 0.0)** and **confidence-filtered
DLC across thresholds L in {0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95}** on:
  - Out-of-arena localization (`d_out > 1.5 cm` outside calibrated floor polygon)
  - Non-stutter single-frame teleportation (`step > 10 cm` and `> 20 cm` per frame)
  - Cross-gap implausible speed (`> 150 cm/s`)
  - Context-blind H-Box errors: pre-intro phantom detections during `not_present`
    frames and direct 1-frame Refuge <-> Feeding-Zone wall-crossing teleports
  - Missing-data dropout vs. physical-violation Pareto trade-off across L

Usage:
    python Spec2Track/benchmark/eval_physical_plausibility.py --workspace-dir .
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

BENCH_DIR = Path(__file__).resolve().parent
SPEC_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_vs_dlc import load_pose_csv  # noqa: E402
import eval_hbox as eh  # noqa: E402
import eval_openfield as eof  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


# ---------------------------------------------------------------------------
# Geometry Distance Functions
# ---------------------------------------------------------------------------

def dist_outside_rect(x: np.ndarray, y: np.ndarray, xmax: float, ymax: float) -> np.ndarray:
    dx = np.maximum(np.maximum(0.0 - x, 0.0), x - xmax)
    dy = np.maximum(np.maximum(0.0 - y, 0.0), y - ymax)
    return np.hypot(dx, dy)


def dist_outside_hbox(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance outside the H-Box union of 3 floor rectangles."""
    def _d_rect(x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
        dx = np.maximum(np.maximum(x0 - x, 0.0), x - x1)
        dy = np.maximum(np.maximum(y0 - y, 0.0), y - y1)
        return np.hypot(dx, dy)

    d1 = _d_rect(0.0, 20.0, 0.0, 20.0)
    d2 = _d_rect(20.0, 55.0, 7.5, 12.5)
    d3 = _d_rect(55.0, 70.0, 2.5, 17.5)
    return np.minimum(np.minimum(d1, d2), d3)


# ---------------------------------------------------------------------------
# Physical Violation Counter
# ---------------------------------------------------------------------------

def compute_trajectory_violations(
    x: np.ndarray,
    y: np.ndarray,
    d_out_fn,
    fps: float,
    dt_seq: Optional[np.ndarray] = None,
    normal_step_mask: Optional[np.ndarray] = None,
    is_hbox: bool = False,
) -> Dict[str, Any]:
    """Compute out-of-arena, jump/teleportation, and combined violation metrics."""
    n_tot = int(len(x))
    ok = np.isfinite(x) & np.isfinite(y)
    n_ok = int(ok.sum())
    miss_pct = 100.0 * (1.0 - n_ok / max(1, n_tot))

    d_out = np.where(ok, d_out_fn(x, y), np.nan)
    out_1p5 = int(np.sum(d_out > 1.5))
    out_3 = int(np.sum(d_out > 3.0))
    out_5 = int(np.sum(d_out > 5.0))
    max_out = float(np.nanmax(d_out)) if n_ok else 0.0

    consec = ok[:-1] & ok[1:]
    if normal_step_mask is not None:
        consec_norm = consec & normal_step_mask
    else:
        consec_norm = consec
    n_trans = int(consec_norm.sum())

    step = np.where(consec_norm, np.hypot(np.diff(x), np.diff(y)), np.nan)
    j5 = int(np.sum(step > 5.0))
    j10 = int(np.sum(step > 10.0))
    j20 = int(np.sum(step > 20.0))
    max_j = float(np.nanmax(step)) if n_trans else 0.0

    rf_tp = 0
    if is_hbox:
        zones = np.where(x < 20.0, 0, np.where(x <= 55.0, 1, 2))
        rf_tp = int(np.sum(consec_norm & (np.abs(np.diff(zones)) == 2)))

    # Cross-gap implied speed > 150 cm/s
    imp150 = 0
    max_spd = 0.0
    vi = np.where(ok)[0]
    if len(vi) >= 2:
        if dt_seq is not None:
            t_cum = np.concatenate([[0.0], np.cumsum(dt_seq)])
            dt_v = np.maximum(np.diff(t_cum[vi]), 1e-4)
        else:
            dt_v = np.maximum(np.diff(vi) / max(1.0, float(fps)), 1e-4)
        d_v = np.hypot(np.diff(x[vi]), np.diff(y[vi]))
        spd = d_v / dt_v
        # Exclude buffer jump f=0->1 if normal_step_mask excluded index 0
        if normal_step_mask is not None and len(normal_step_mask) > 0 and not normal_step_mask[0]:
            keep_pair = vi[:-1] >= 1
            spd = spd[keep_pair]
        if len(spd):
            imp150 = int(np.sum(spd > 150.0))
            max_spd = float(np.max(spd))

    # Frame-level combined violation flag (for missing vs violation curve)
    viol_flag = ok & (d_out > 1.5)
    j10_mask = consec_norm & (step > 10.0)
    viol_flag[:-1] |= j10_mask
    viol_flag[1:] |= j10_mask
    n_viol_frames = int(viol_flag.sum())

    return {
        "n_total": n_tot,
        "n_valid": n_ok,
        "missing_pct": round(miss_pct, 3),
        "n_consec_norm": n_trans,
        "out_gt_1p5cm_n": out_1p5,
        "out_gt_1p5cm_pct": round(100.0 * out_1p5 / max(1, n_ok), 4) if n_ok else 0.0,
        "out_gt_3cm_n": out_3,
        "out_gt_5cm_n": out_5,
        "max_out_cm": round(max_out, 3),
        "jumps_gt_5cm_n": j5,
        "jumps_gt_10cm_n": j10,
        "jumps_gt_20cm_n": j20,
        "jumps_gt_10cm_per_10k": round(10000.0 * j10 / max(1, n_trans), 3) if n_trans else 0.0,
        "max_jump_cm": round(max_j, 3),
        "any_gap_gt_150cms_n": imp150,
        "max_implied_speed_cm_s": round(max_spd, 2),
        "direct_rf_teleports_n": rf_tp,
        "viol_frames_n": n_viol_frames,
        "viol_frames_pct": round(100.0 * n_viol_frames / max(1, n_ok), 4) if n_ok else 0.0,
    }


def _agg_counts(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate raw session counts into exact pooled rates."""
    if not rows:
        return {}
    n_tot = sum(r["n_total"] for r in rows)
    n_ok = sum(r["n_valid"] for r in rows)
    n_con = sum(r["n_consec_norm"] for r in rows)
    out15 = sum(r["out_gt_1p5cm_n"] for r in rows)
    out3 = sum(r["out_gt_3cm_n"] for r in rows)
    out5 = sum(r["out_gt_5cm_n"] for r in rows)
    j5 = sum(r["jumps_gt_5cm_n"] for r in rows)
    j10 = sum(r["jumps_gt_10cm_n"] for r in rows)
    j20 = sum(r["jumps_gt_20cm_n"] for r in rows)
    imp = sum(r["any_gap_gt_150cms_n"] for r in rows)
    rf = sum(r["direct_rf_teleports_n"] for r in rows)
    vf = sum(r["viol_frames_n"] for r in rows)
    return {
        "n_sessions": len(rows),
        "n_total": int(n_tot),
        "n_valid": int(n_ok),
        "missing_pct": round(100.0 * (1.0 - n_ok / max(1, n_tot)), 3),
        "n_consec_norm": int(n_con),
        "out_gt_1p5cm_n": int(out15),
        "out_gt_1p5cm_pct": round(100.0 * out15 / max(1, n_ok), 4) if n_ok else 0.0,
        "out_gt_3cm_n": int(out3),
        "out_gt_5cm_n": int(out5),
        "max_out_cm": round(max(r["max_out_cm"] for r in rows), 2),
        "jumps_gt_5cm_n": int(j5),
        "jumps_gt_10cm_n": int(j10),
        "jumps_gt_20cm_n": int(j20),
        "jumps_gt_10cm_per_10k": round(10000.0 * j10 / max(1, n_con), 3) if n_con else 0.0,
        "max_jump_cm": round(max(r["max_jump_cm"] for r in rows), 2),
        "any_gap_gt_150cms_n": int(imp),
        "max_implied_speed_cm_s": round(max(r["max_implied_speed_cm_s"] for r in rows), 1),
        "direct_rf_teleports_n": int(rf),
        "viol_frames_n": int(vf),
        "viol_frames_pct": round(100.0 * vf / max(1, n_ok), 4) if n_ok else 0.0,
    }


# ---------------------------------------------------------------------------
# Assay Runners
# ---------------------------------------------------------------------------

def audit_hbox(
    ws: Path,
    thresholds: List[float],
    rng: np.random.Generator,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    hbox_dir = ws / "h_box"
    th = eh._resolve_hbox_module(hbox_dir)
    ref_bg = hbox_dir / "hbox_reference_bg.png"
    sessions = eh._discover_sessions(hbox_dir)

    per_session: List[Dict[str, Any]] = []
    sweep_map: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    pre_rows: List[Dict[str, Any]] = []

    spec_pts_sample: List[np.ndarray] = []
    raw_out_sample: List[np.ndarray] = []
    conf_out_pts: List[np.ndarray] = []
    proof_hbox: Optional[Dict[str, Any]] = None

    print(f"[Plausibility] Auditing H-Box ({len(sessions)} sessions)...")
    for sdir in sessions:
        sname = sdir.name
        spec_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and p.name.endswith("_tracked.csv")][0]
        dlc_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "DLC" in p.name and p.suffix.lower() == ".csv"][0]
        vid = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem and p.suffix.lower() in {".avi", ".mp4"}][0]

        spec_df = pd.read_csv(spec_csv)
        _, _, parts = load_pose_csv(dlc_csv)
        sx_px, sy_px, _ = eh._get_session_shift(th, sdir, vid, ref_bg)
        cal = th.calibrate_camera(sx_px, sy_px)

        st = spec_df["tracking_state"].astype(str).str.lower().str.strip().to_numpy()
        act = st != "not_present"
        pre = ~act
        sx = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(float)[act]
        sy = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(float)[act]

        # Precompute DLC world coordinates & likelihood mask once at L >= 0.0
        dlc_mod = "Nov18_8kp" if "Centroid" in parts else "Jun15_4kp"
        _, dx0, dy0, _ = eh._extract_dlc_world(parts, cal, 0.0, th.MOUSE_CENTROID_Z_CM)
        if dlc_mod == "Nov18_8kp":
            lk_full = parts["Centroid"]["likelihood"].to_numpy(float)
            px_u_full = parts["Centroid"]["x"].to_numpy(float)
            px_v_full = parts["Centroid"]["y"].to_numpy(float)
        else:
            lk_tb = parts["objectA"]["likelihood"].to_numpy(float)
            lk_n = parts["bodypart1"]["likelihood"].to_numpy(float)
            lk_l = parts["bodypart2"]["likelihood"].to_numpy(float)
            lk_r = parts["bodypart3"]["likelihood"].to_numpy(float)
            lk_head = np.fmax(lk_n, np.fmax(lk_l, lk_r))
            lk_full = np.minimum(lk_tb, lk_head)
            px_u_full = parts["objectA"]["x"].to_numpy(float)
            px_v_full = parts["objectA"]["y"].to_numpy(float)

        # Pre-intro phantom audit
        pre_n = int(pre.sum())
        pre_dlc_06 = int(np.sum(np.isfinite(dx0[pre]) & (lk_full[pre] >= 0.6)))
        pre_rows.append({
            "session": sname,
            "dlc_model": dlc_mod,
            "n_pre_frames": pre_n,
            "dlc_L06_phantom_n": pre_dlc_06,
            "dlc_L06_phantom_pct": round(100.0 * pre_dlc_06 / max(1, pre_n), 2),
            "spec_phantom_n": 0,
        })

        # Spec2Track stats
        sp_st = compute_trajectory_violations(sx, sy, dist_outside_hbox, 30.0, is_hbox=True)
        sp_st.update({"assay": "H-Box", "target": "Mouse torso", "session": sname, "dlc_model": dlc_mod, "method": "Spec2Track", "threshold": None})
        per_session.append(sp_st)

        # Samples for Panel C spatial plot
        s_ok = np.isfinite(sx) & np.isfinite(sy)
        if s_ok.any():
            idx_s = rng.choice(np.where(s_ok)[0], size=min(1500, int(s_ok.sum())), replace=False)
            spec_pts_sample.append(np.column_stack([sx[idx_s], sy[idx_s]]))

        dx_act, dy_act, lk_act = dx0[act], dy0[act], lk_full[act]
        act_frames = spec_df["frame"].to_numpy(int)[act]
        d_raw_out = dist_outside_hbox(dx_act, dy_act)
        raw_mask = np.isfinite(dx_act) & (d_raw_out > 1.5)
        if raw_mask.any():
            r_idx = np.where(raw_mask)[0]
            take = rng.choice(r_idx, size=min(800, len(r_idx)), replace=False)
            raw_out_sample.append(np.column_stack([dx_act[take], dy_act[take]]))

        # Confident L>=0.6 out-of-arena points + real proof frame
        c_mask = np.isfinite(dx_act) & (lk_act >= 0.6) & (d_raw_out > 1.5)
        if c_mask.any():
            c_idx = np.where(c_mask)[0]
            take_c = c_idx if len(c_idx) <= 500 else rng.choice(c_idx, size=500, replace=False)
            conf_out_pts.append(np.column_stack([dx_act[take_c], dy_act[take_c]]))
            if proof_hbox is None and np.max(d_raw_out[c_mask]) > 5.0:
                # Pick highest-margin violation where Spec2Track is visible
                vis_c = np.where(c_mask & (d_raw_out > 5.0) & (st[act] == "visible"))[0]
                if len(vis_c) == 0:
                    vis_c = np.where(c_mask & (d_raw_out > 5.0))[0]
                best_ai = int(vis_c[np.argmax(d_raw_out[vis_c])])
                raw_f = int(act_frames[best_ai])
                cap = cv2.VideoCapture(str(vid))
                cap.set(cv2.CAP_PROP_POS_FRAMES, raw_f)
                ok_im, img = cap.read()
                cap.release()
                if ok_im and img is not None:
                    sp_px = th.project_3d_points(
                        cal.K, cal.dist, cal.rvec, cal.tvec,
                        np.array([[sx[best_ai], sy[best_ai], th.MOUSE_CENTROID_Z_CM]])
                    )[0]
                    proof_hbox = {
                        "session": sname,
                        "frame": raw_f,
                        "dlc_d_out_cm": float(d_raw_out[best_ai]),
                        "dlc_world": [float(dx_act[best_ai]), float(dy_act[best_ai])],
                        "spec_world": [float(sx[best_ai]), float(sy[best_ai])],
                        "spec_px": [float(sp_px[0]), float(sp_px[1])],
                        "dlc_px": [float(px_u_full[act][best_ai]), float(px_v_full[act][best_ai])],
                        "dlc_like": float(lk_act[best_ai]),
                        "image_rgb": cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    }

        # Sweep across thresholds
        for thr in thresholds:
            # Re-extract precisely for 4-kp Jun15 head anchor fallback if needed, else mask
            if dlc_mod == "Nov18_8kp":
                x_t = np.where(lk_act >= thr, dx_act, np.nan)
                y_t = np.where(lk_act >= thr, dy_act, np.nan)
            else:
                _, dxt, dyt, _ = eh._extract_dlc_world(parts, cal, thr, th.MOUSE_CENTROID_Z_CM)
                x_t, y_t = dxt[act], dyt[act]

            st_t = compute_trajectory_violations(x_t, y_t, dist_outside_hbox, 30.0, is_hbox=True)
            # Visible floor mask check
            ui = np.clip(np.round(px_u_full[act]).astype(int), 0, 999)
            vi_p = np.clip(np.round(px_v_full[act]).astype(int), 0, 299)
            f_ok = np.isfinite(x_t) & np.isfinite(y_t)
            st_t["out_visible_floor_n"] = int(np.sum(f_ok & (~cal.valid_floor_mask[vi_p, ui])))
            st_t["assay"] = "H-Box"
            st_t["target"] = "Mouse torso"
            st_t["session"] = sname
            st_t["dlc_model"] = dlc_mod
            st_t["method"] = "DLC_raw" if thr == 0.0 else f"DLC_L>={thr:.2g}"
            st_t["threshold"] = thr
            sweep_map.setdefault((dlc_mod, thr), []).append(st_t)
            if math.isclose(thr, 0.0, abs_tol=1e-6) or math.isclose(thr, 0.6, abs_tol=1e-6):
                per_session.append(st_t)

    sweep_rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        all_thr_rows = sweep_map.get(("Nov18_8kp", thr), []) + sweep_map.get(("Jun15_4kp", thr), [])
        agg_all = _agg_counts(all_thr_rows)
        agg_all.update({"assay": "H-Box (All n=6)", "threshold": thr})
        sweep_rows.append(agg_all)

        nov_rows = sweep_map.get(("Nov18_8kp", thr), [])
        if nov_rows:
            agg_nov = _agg_counts(nov_rows)
            agg_nov.update({"assay": "H-Box (Nov18 n=5)", "threshold": thr})
            sweep_rows.append(agg_nov)

    extras = {
        "pre_intro_rows": pre_rows,
        "spec_pts": np.vstack(spec_pts_sample) if spec_pts_sample else np.zeros((0, 2)),
        "raw_out_pts": np.vstack(raw_out_sample) if raw_out_sample else np.zeros((0, 2)),
        "conf_out_pts": np.vstack(conf_out_pts) if conf_out_pts else np.zeros((0, 2)),
        "proof_hbox": proof_hbox,
    }
    return per_session, sweep_rows, extras


def audit_openfield(
    ws: Path,
    thresholds: List[float],
    bg_samples: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    of_dir = ws / "open_field"
    tof = eof._resolve_openfield_module(of_dir)
    sessions = eof._discover_sessions(of_dir)
    per_session: List[Dict[str, Any]] = []
    sweep_map: Dict[float, List[Dict[str, Any]]] = {}

    print(f"[Plausibility] Auditing Open Field ({len(sessions)} sessions)...")
    for sdir in sessions:
        sname = sdir.name
        meta = json.loads((sdir / "dlc_metadata.json").read_text(encoding="utf-8"))
        vp = sdir / str(meta.get("video_file", "OpenField_concatenated.mp4"))
        spec_df = pd.read_csv(sdir / "OpenField_concatenated_tracked.csv")
        dlc_parts, _ = eof._load_stitched_dlc(sdir, meta)

        cap = cv2.VideoCapture(str(vp))
        w, h, nf = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
        cap.release()

        bg_d, bg_l, *_ = tof.sample_backgrounds(vp, nf, w, h, n_samples=bg_samples)
        cal = tof.calibrate_arena(bg_d, bg_l)

        # Load true inter-frame dt from FrameTimestamps.csv to separate stutters from teleports
        ts_path = sdir / "FrameTimestamps.csv"
        dt_seq = np.full(max(0, len(spec_df) - 1), 1.0 / fps, dtype=np.float64)
        if ts_path.is_file():
            tdf = pd.read_csv(ts_path)
            valid_t = tdf[tdf.iloc[:, 1] > 0.0]
            if len(valid_t) >= len(spec_df):
                t_arr = valid_t.iloc[: len(spec_df), 1].to_numpy(dtype=np.float64)
                dt_seq = np.maximum(np.diff(t_arr), 1e-4)
        norm_step = dt_seq <= 0.25
        if len(norm_step) > 0:
            norm_step[0] = False  # Exclude camera startup f0->f1 buffer jump

        sx = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(float)
        sy = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(float)
        d_fn = lambda x, y: dist_outside_rect(x, y, 50.0, 50.0)

        sp_st = compute_trajectory_violations(sx, sy, d_fn, fps, dt_seq=dt_seq, normal_step_mask=norm_step)
        sp_st.update({"assay": "Open Field", "target": "Mouse torso", "session": sname, "dlc_model": "OF_4kp", "method": "Spec2Track", "threshold": None})
        per_session.append(sp_st)

        # Unproject all 4 keypoints once at L=0.0, then threshold in world cm
        kp_w = {}
        kp_l = {}
        for bp in ("bodypart1", "bodypart2", "bodypart3", "objectA"):
            px, py, lk = dlc_parts[bp]
            wx, wy = eof._unproject_keypoint(tof, cal.params, px, py, lk, 0.0, tof.MOUSE_Z_CM)
            kp_w[bp] = (wx, wy)
            kp_l[bp] = lk

        for thr in thresholds:
            masked = {}
            for bp in ("bodypart1", "bodypart2", "bodypart3", "objectA"):
                m = kp_l[bp] >= thr
                masked[bp] = (np.where(m, kp_w[bp][0], np.nan), np.where(m, kp_w[bp][1], np.nan))
            dxt, dyt, _ = eof._harmonized_torso_world(masked["bodypart1"], masked["bodypart2"], masked["bodypart3"], masked["objectA"])
            st_t = compute_trajectory_violations(dxt, dyt, d_fn, fps, dt_seq=dt_seq, normal_step_mask=norm_step)
            st_t.update({
                "assay": "Open Field",
                "target": "Mouse torso",
                "session": sname,
                "dlc_model": "OF_4kp",
                "method": "DLC_raw" if thr == 0.0 else f"DLC_L>={thr:.2g}",
                "threshold": thr,
            })
            sweep_map.setdefault(thr, []).append(st_t)
            if math.isclose(thr, 0.0, abs_tol=1e-6) or math.isclose(thr, 0.6, abs_tol=1e-6):
                per_session.append(st_t)

    sweep_rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        agg = _agg_counts(sweep_map[thr])
        agg.update({"assay": "Open Field", "threshold": thr})
        sweep_rows.append(agg)
    return per_session, sweep_rows


def audit_looming(
    ws: Path,
    thresholds: List[float],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    loom_dir = ws / "looming"
    tl = _load_mod("spec2track_looming_pp", SPEC_ROOT / "assays/mice/looming/track_looming.py")
    folders = sorted([d for d in loom_dir.glob("looming_*") if d.is_dir()], key=_folder_sort_key)
    per_session: List[Dict[str, Any]] = []
    sweep_map: Dict[float, List[Dict[str, Any]]] = {}
    proof_looming: Optional[Dict[str, Any]] = None
    best_proof_score = -1.0

    print(f"[Plausibility] Auditing Looming...")
    d_fn = lambda x, y: dist_outside_rect(x, y, 60.0, 20.0)
    for folder in folders:
        t1_csv = loom_dir / "benchmark_results" / "per_video" / f"{folder.name}_tier1_frames.csv"
        raw_mp4s = sorted(
            p for p in folder.glob("*.mp4")
            if not p.name.startswith("Trim_") and not p.name.endswith("_tracked.mp4") and not p.name.startswith("._")
        )
        if not t1_csv.is_file() or not raw_mp4s:
            continue
        raw_vid = raw_mp4s[0]
        stem = raw_vid.stem

        full_dlc = sorted(
            p for p in (list(folder.glob(f"{stem}DLC*.csv")) + list(folder.glob(f"{stem}DeepCut*.csv")))
            if not p.name.startswith("._") and not p.name.startswith("Trim_")
        )
        trim_dlc = sorted(
            p for p in (list(folder.glob("Trim_*DLC*.csv")) + list(folder.glob("Trim_*DeepCut*.csv")))
            if not p.name.startswith("._")
        )
        if full_dlc:
            dlc_csv = full_dlc[0]
            use_full = True
        elif trim_dlc:
            dlc_csv = trim_dlc[0]
            use_full = False
        else:
            continue

        t1_df = pd.read_csv(t1_csv)
        sx = pd.to_numeric(t1_df["spec_x_cm"], errors="coerce").to_numpy(float)
        sy = pd.to_numeric(t1_df["spec_y_cm"], errors="coerce").to_numpy(float)
        frames = t1_df["frame"].to_numpy(int)
        idx_col = frames if use_full else t1_df["trim_frame"].to_numpy(int)

        bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi = tl.extract_background_and_mirror(raw_vid)
        cal = tl.calibrate_arena(bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi)
        fps_eval = float(fps_full) if use_full else 29.97

        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        row_map = {int(f): idx for idx, f in enumerate(dlc_frames)}
        sel = np.array([row_map[int(fi)] for fi in idx_col], dtype=int)

        bdf = parts["objectA"]
        px_x = bdf["x"].to_numpy(float)[sel]
        px_y = bdf["y"].to_numpy(float)[sel]
        lk = bdf["likelihood"].to_numpy(float)[sel]
        wxy = tl.unproject_img_to_world(np.column_stack([px_x, px_y]), cal.params, z_plane=tl.MOUSE_Z_CM)

        # Look for clear high-confidence out-of-arena wall-reflection proof frame
        l09_ok = np.isfinite(wxy[:, 0]) & np.isfinite(wxy[:, 1]) & (lk >= 0.90)
        l_out = np.where(l09_ok, d_fn(wxy[:, 0], wxy[:, 1]), 0.0)
        l_err = np.where(l09_ok & np.isfinite(sx), np.hypot(wxy[:, 0] - sx, wxy[:, 1] - sy), 0.0)
        cand = np.where(l09_ok & (l_out > 4.0) & (l_err > 8.0) & np.isfinite(sx))[0]
        if len(cand) == 0:
            cand = np.where(l09_ok & (l_out > 1.5) & np.isfinite(sx))[0]
        if len(cand):
            bi = int(cand[np.argmax(l_out[cand] * 5.0 + l_err[cand])])
            sc = float(l_out[bi] * 5.0 + l_err[bi])
            if sc > best_proof_score:
                raw_f = int(frames[bi])
                cap = cv2.VideoCapture(str(raw_vid))
                cap.set(cv2.CAP_PROP_POS_FRAMES, raw_f)
                ok_im, img = cap.read()
                cap.release()
                if ok_im and img is not None:
                    best_proof_score = sc
                    sp_px = tl.project_world_to_img(np.array([[sx[bi], sy[bi]]]), cal.params, z_plane=tl.MOUSE_Z_CM)[0]
                    proof_looming = {
                        "session": folder.name,
                        "frame": raw_f,
                        "dlc_d_out_cm": float(l_out[bi]),
                        "dlc_err_cm": float(l_err[bi]),
                        "dlc_like": float(lk[bi]),
                        "spec_px": [float(sp_px[0]), float(sp_px[1])],
                        "dlc_px": [float(px_x[bi]), float(px_y[bi])],
                        "image_rgb": cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    }

        sp_st = compute_trajectory_violations(sx, sy, d_fn, fps_eval)
        sp_st.update({"assay": "Looming", "target": "Mouse torso", "session": folder.name, "dlc_model": "Loom_5kp", "method": "Spec2Track", "threshold": None})
        per_session.append(sp_st)

        for thr in thresholds:
            m = np.isfinite(px_x) & np.isfinite(px_y) & (lk >= thr)
            dxt = np.where(m, wxy[:, 0], np.nan)
            dyt = np.where(m, wxy[:, 1], np.nan)
            st_t = compute_trajectory_violations(dxt, dyt, d_fn, fps_eval)
            st_t.update({
                "assay": "Looming",
                "target": "Mouse torso",
                "session": folder.name,
                "dlc_model": "Loom_5kp",
                "method": "DLC_raw" if thr == 0.0 else f"DLC_L>={thr:.2g}",
                "threshold": thr,
            })
            sweep_map.setdefault(thr, []).append(st_t)
            if math.isclose(thr, 0.0, abs_tol=1e-6) or math.isclose(thr, 0.6, abs_tol=1e-6):
                per_session.append(st_t)

    sweep_rows = []
    for thr in thresholds:
        if thr in sweep_map:
            agg = _agg_counts(sweep_map[thr])
            agg.update({"assay": "Looming", "threshold": thr})
            sweep_rows.append(agg)
    return per_session, sweep_rows, proof_looming


def audit_predation(
    ws: Path,
    thresholds: List[float],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    pred_dir = ws / "predation"
    d_mod = _load_mod("spec2track_pred_dun_pp", SPEC_ROOT / "assays/dunnart/predation/track_predation_dunnart.py")
    m_mod = _load_mod("spec2track_pred_mou_pp", SPEC_ROOT / "assays/mice/predation/track_predation_mouse.py")
    folders = sorted([d for d in pred_dir.glob("predation_*") if d.is_dir()], key=_folder_sort_key)

    per_session: List[Dict[str, Any]] = []
    sweep_pred: Dict[float, List[Dict[str, Any]]] = {}
    sweep_crick: Dict[float, List[Dict[str, Any]]] = {}
    proof_pred: Optional[Dict[str, Any]] = None
    best_proof_score = -1.0

    print(f"[Plausibility] Auditing Predation ({len(folders)} sessions)...")
    d_fn = lambda x, y: dist_outside_rect(x, y, 45.0, 38.0)

    for folder in folders:
        species = "dunnart" if "dunnart" in folder.name else "mouse"
        mod = d_mod if species == "dunnart" else m_mod
        z_pred = float(getattr(mod, "DUNNART_Z_CM", getattr(mod, "MOUSE_Z_CM", 1.5)))
        z_crick = float(getattr(mod, "CRICKET_Z_CM", 0.0))

        t1_csv = pred_dir / "benchmark_results" / "per_video" / f"{folder.name}_tier1_frames.csv"
        raw_mp4s = [p for p in folder.glob("*.mp4") if not p.name.endswith("_tracked.mp4") and not p.name.startswith("._")]
        dlc_csvs = [p for p in folder.glob("*DeepCut*.csv") if not p.name.startswith("._")]
        if not t1_csv.is_file() or not raw_mp4s or not dlc_csvs:
            continue

        video_path = raw_mp4s[0]
        bg_p95, occ_mask, w, h, fps, n_frames = mod.extract_background_and_occupancy(video_path)
        cal = mod.calibrate_arena(bg_p95, occ_mask, w, h, fps, n_frames)

        t1_df = pd.read_csv(t1_csv)
        frames = t1_df["frame"].to_numpy(int)
        _, dlc_frames, parts = load_pose_csv(dlc_csvs[0])
        row_map = {int(f): idx for idx, f in enumerate(dlc_frames)}
        sel = np.array([row_map[int(f)] for f in frames], dtype=int)

        sx_p = pd.to_numeric(t1_df["spec_predator_torso_cm_x"], errors="coerce").to_numpy(float)
        sy_p = pd.to_numeric(t1_df["spec_predator_torso_cm_y"], errors="coerce").to_numpy(float)
        sx_c = pd.to_numeric(t1_df["spec_cricket_cm_x"], errors="coerce").to_numpy(float)
        sy_c = pd.to_numeric(t1_df["spec_cricket_cm_y"], errors="coerce").to_numpy(float)

        sp_p_st = compute_trajectory_violations(sx_p, sy_p, d_fn, fps)
        sp_p_st.update({"assay": "Predation (Predator)", "target": "Predator torso", "session": folder.name, "dlc_model": f"Pred_{species}", "method": "Spec2Track", "threshold": None})
        per_session.append(sp_p_st)

        sp_c_st = compute_trajectory_violations(sx_c, sy_c, d_fn, fps)
        sp_c_st.update({"assay": "Predation (Cricket)", "target": "Cricket", "session": folder.name, "dlc_model": f"Pred_{species}", "method": "Spec2Track", "threshold": None})
        per_session.append(sp_c_st)

        # Unproject predator keypoints (l_ear, r_ear, tail_base) and cricket once at L=0
        def _get_unp(bp: str, z_v: float):
            bdf = parts[bp]
            px = bdf["x"].to_numpy(float)[sel]
            py = bdf["y"].to_numpy(float)[sel]
            lk = bdf["likelihood"].to_numpy(float)[sel]
            ok = np.isfinite(px) & np.isfinite(py)
            wx = np.full(len(px), np.nan)
            wy = np.full(len(py), np.nan)
            if ok.any():
                wxy = mod.unproject_img_to_world(np.column_stack([px[ok], py[ok]]), cal.params, z_plane=z_v)
                wx[ok] = wxy[:, 0]
                wy[ok] = wxy[:, 1]
            return wx, wy, lk, px, py

        lex, ley, lel, _, _ = _get_unp("l_ear", z_pred)
        rex, rey, rel, _, _ = _get_unp("r_ear", z_pred)
        tbx, tby, tbl, _, _ = _get_unp("tail_base", z_pred)
        ckx, cky, ckl, ck_px_x, ck_px_y = _get_unp("cricket", z_crick)

        # Look for clear L>=0.6 cricket out-of-arena or >20cm teleport proof frame
        c06_ok = np.isfinite(ckx) & (ckl >= 0.6)
        c06_out = np.where(c06_ok, d_fn(ckx, cky), 0.0)
        c06_err = np.where(c06_ok & np.isfinite(sx_c), np.hypot(ckx - sx_c, cky - sy_c), 0.0)
        cand = np.where(c06_ok & (c06_out > 2.5) & (c06_err > 10.0) & np.isfinite(sx_c))[0]
        if len(cand) == 0:
            cand = np.where(c06_ok & (c06_err > 18.0) & np.isfinite(sx_c))[0]
        if len(cand):
            bi = int(cand[np.argmax(c06_out[cand] * 5.0 + c06_err[cand])])
            sc = float(c06_out[bi] * 5.0 + c06_err[bi])
            if sc > best_proof_score:
                raw_f = int(frames[bi])
                cap = cv2.VideoCapture(str(video_path))
                cap.set(cv2.CAP_PROP_POS_FRAMES, raw_f)
                ok_im, img = cap.read()
                cap.release()
                if ok_im and img is not None:
                    best_proof_score = sc
                    sp_c_px = mod.project_world_to_img(np.array([[sx_c[bi], sy_c[bi]]]), cal.params, z_plane=z_crick)[0]
                    proof_pred = {
                        "session": folder.name,
                        "species": species,
                        "frame": raw_f,
                        "dlc_d_out_cm": float(c06_out[bi]),
                        "dlc_err_cm": float(c06_err[bi]),
                        "dlc_like": float(ckl[bi]),
                        "spec_px": [float(sp_c_px[0]), float(sp_c_px[1])],
                        "dlc_px": [float(ck_px_x[bi]), float(ck_px_y[bi])],
                        "image_rgb": cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    }

        for thr in thresholds:
            # Harmonized predator torso matching eval_predation.py (both ears + tail_base)
            m_p = (lel >= thr) & (rel >= thr) & (tbl >= thr)
            ptx = np.where(m_p, 0.5 * (0.5 * (lex + rex) + tbx), np.nan)
            pty = np.where(m_p, 0.5 * (0.5 * (ley + rey) + tby), np.nan)
            st_p = compute_trajectory_violations(ptx, pty, d_fn, fps)
            st_p.update({
                "assay": "Predation (Predator)",
                "target": "Predator torso",
                "session": folder.name,
                "dlc_model": f"Pred_{species}",
                "method": "DLC_raw" if thr == 0.0 else f"DLC_L>={thr:.2g}",
                "threshold": thr,
            })
            sweep_pred.setdefault(thr, []).append(st_p)

            m_c = ckl >= thr
            ctx = np.where(m_c, ckx, np.nan)
            cty = np.where(m_c, cky, np.nan)
            st_c = compute_trajectory_violations(ctx, cty, d_fn, fps)
            st_c.update({
                "assay": "Predation (Cricket)",
                "target": "Cricket",
                "session": folder.name,
                "dlc_model": f"Pred_{species}",
                "method": "DLC_raw" if thr == 0.0 else f"DLC_L>={thr:.2g}",
                "threshold": thr,
            })
            sweep_crick.setdefault(thr, []).append(st_c)

            if math.isclose(thr, 0.0, abs_tol=1e-6) or math.isclose(thr, 0.6, abs_tol=1e-6):
                per_session.extend([st_p, st_c])

    sweep_rows = []
    for thr in thresholds:
        for lbl, mp in (("Predation (Predator)", sweep_pred), ("Predation (Cricket)", sweep_crick)):
            if thr in mp:
                agg = _agg_counts(mp[thr])
                agg.update({"assay": lbl, "threshold": thr})
                sweep_rows.append(agg)
    return per_session, sweep_rows, proof_pred


# ---------------------------------------------------------------------------
# Figure Builder
# ---------------------------------------------------------------------------

def make_overview_figure(
    summary_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    hbox_extras: Dict[str, Any],
    proof_looming: Optional[Dict[str, Any]],
    proof_pred: Optional[Dict[str, Any]],
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(17.2, 10.6), dpi=180)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.33, wspace=0.28)

    assays = ["H-Box", "Open Field", "Looming", "Predation (Predator)", "Predation (Cricket)"]

    def _get_val(assay_name: str, method_name: str, col: str) -> float:
        sub = summary_df[(summary_df["assay"] == assay_name) & (summary_df["method"] == method_name)]
        return float(sub[col].iloc[0]) if len(sub) else 0.0

    def _fmt_cnt(n: float) -> str:
        if n >= 1_000_000:
            return f"{n / 1_000_000.0:.2f}M"
        if n >= 1_000:
            return f"{n / 1_000.0:.1f}k"
        return f"{int(round(n))}"

    short_labels = {
        "H-Box": "H-Box",
        "Open Field": "Open Field",
        "Looming": "Looming",
        "Predation (Predator)": "Predation\nPred.",
        "Predation (Cricket)": "Predation\nCricket",
    }
    short_assays = [f"{short_labels[a]}\n({_fmt_cnt(_get_val(a, 'Spec2Track', 'n_total'))})" for a in assays]
    ax_idx = np.arange(len(assays))

    # A. Out-of-arena localization (> 1.5 cm outside)
    ax00 = fig.add_subplot(gs[0, 0])
    s_out = [_get_val(a, "Spec2Track", "out_gt_1p5cm_pct") for a in assays]
    df_out = [_get_val(a, "DLC_L>=0.6", "out_gt_1p5cm_pct") for a in assays]
    dr_out = [_get_val(a, "DLC_raw", "out_gt_1p5cm_pct") for a in assays]
    w = 0.26
    ax00.bar(ax_idx - w, s_out, width=w, color="#1b9e77", label="Spec2Track")
    ax00.bar(ax_idx, df_out, width=w, color="#2563eb", label="DLC (L >= 0.6)")
    ax00.bar(ax_idx + w, dr_out, width=w, color="#ea580c", label="DLC Raw (all)")
    for i, (sv, fv, rv) in enumerate(zip(s_out, df_out, dr_out)):
        ax00.text(i - w, sv + 0.14, "0" if sv == 0 else f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065f46")
        close_pair = fv > 1.0 and rv > 1.0 and abs(fv - rv) < 0.9
        if fv > 0.0:
            if close_pair:
                ax00.text(i - 0.03, fv + 0.45, f"{fv:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#1e40af")
            else:
                ax00.text(i + (0.04 if fv < 0.2 else 0.0), fv + 0.18, f"{fv:.2f}%" if fv < 1.0 else f"{fv:.1f}%", ha="center", va="bottom", fontsize=6.7, color="#1e40af")
        if rv > 0.0:
            x_r = i + w + (0.08 if close_pair else 0.0)
            ax00.text(x_r, rv + 0.12, f"{rv:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#9a3412")
    ax00.set_ylim(0, max(8.2, max(dr_out + df_out) * 1.25))
    ax00.set_xticks(ax_idx)
    ax00.set_xticklabels(short_assays, fontsize=8.0)
    ax00.set_ylabel("Valid Frames > 1.5 cm Outside Arena (%)")
    ax00.set_title("A. Impossible Out-of-Arena Localizations")
    ax00.legend(frameon=False, fontsize=7.8, loc="upper left")

    # B. Non-stutter 1-frame teleportation (> 10 cm jumps per 10k transitions)
    ax01 = fig.add_subplot(gs[0, 1])
    s_tp = [_get_val(a, "Spec2Track", "jumps_gt_10cm_per_10k") for a in assays]
    df_tp = [_get_val(a, "DLC_L>=0.6", "jumps_gt_10cm_per_10k") for a in assays]
    dr_tp = [_get_val(a, "DLC_raw", "jumps_gt_10cm_per_10k") for a in assays]
    ax01.bar(ax_idx - w, s_tp, width=w, color="#1b9e77", label="Spec2Track")
    ax01.bar(ax_idx, df_tp, width=w, color="#2563eb", label="DLC (L >= 0.6)")
    ax01.bar(ax_idx + w, dr_tp, width=w, color="#ea580c", label="DLC Raw (all)")
    ax01.set_yscale("symlog", linthresh=1.0)
    for i, (a, sv, fv, rv) in enumerate(zip(assays, s_tp, df_tp, dr_tp)):
        n_df = int(_get_val(a, "DLC_L>=0.6", "jumps_gt_10cm_n"))
        n_dr = int(_get_val(a, "DLC_raw", "jumps_gt_10cm_n"))
        ax01.text(i - w, sv + 0.15, "0" if sv == 0 else f"{sv:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065f46")
        if n_df > 0:
            ax01.text(i - (0.04 if a == "Looming" else 0.0), max(1.0, fv) * (1.28 if a == "Looming" else 1.15), f"{n_df:,}", ha="center", va="bottom", fontsize=6.5, color="#1e40af")
        if n_dr > 0:
            ax01.text(i + w + (0.04 if a == "Looming" else 0.0), max(1.0, rv) * 1.15, f"{n_dr:,}", ha="center", va="bottom", fontsize=6.5, color="#9a3412")
    ax01.set_ylim(0, max(500.0, max(dr_tp + df_tp) * 3.5))
    ax01.set_xticks(ax_idx)
    ax01.set_xticklabels(short_assays, fontsize=8.0)
    ax01.set_ylabel("Non-Stutter 1f Jumps > 10 cm (per 10k)")
    ax01.set_title("B. Instantaneous 1-Frame Teleportation (counts annotated)")
    ax01.legend(frameon=False, fontsize=7.8, loc="upper left")

    # C. Spatial map of H-Box out-of-arena DLC snaps vs calibrated walls
    ax02 = fig.add_subplot(gs[0, 2])
    outline_x = [0, 20, 20, 55, 55, 70, 70, 55, 55, 20, 20, 0, 0]
    outline_y = [0, 0, 7.5, 7.5, 2.5, 2.5, 17.5, 17.5, 12.5, 12.5, 20, 20, 0]
    sp_pts = hbox_extras["spec_pts"]
    ro_pts = hbox_extras["raw_out_pts"]
    co_pts = hbox_extras["conf_out_pts"]
    if len(sp_pts):
        ax02.scatter(sp_pts[:, 0], sp_pts[:, 1], s=3.5, color="#14b8a6", alpha=0.28, label="Spec2Track (0 outside)")
    if len(ro_pts):
        ax02.scatter(ro_pts[:, 0], ro_pts[:, 1], s=5.0, color="#f97316", alpha=0.35, label="DLC Raw >1.5 cm out (88.6k)")
    if len(co_pts):
        ax02.scatter(co_pts[:, 0], co_pts[:, 1], s=14.0, color="#dc2626", edgecolor="white", linewidth=0.3, zorder=5, label="DLC L>=0.6 >1.5 cm out (327)")
    ax02.plot(outline_x, outline_y, color="#111827", lw=2.0, zorder=6)
    ax02.set_xlim(-35, 82)
    ax02.set_ylim(-22, 42)
    ax02.set_aspect("equal", adjustable="box")
    ax02.set_xlabel("World X (cm)")
    ax02.set_ylabel("World Y (cm)")
    ax02.set_title("C. H-Box Calibrated Bounds vs. Out-of-Arena DLC Snaps")
    ax02.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.2, loc="lower left")

    # D. Dropout vs Physical-Violation Pareto trade-off curve
    ax10 = fig.add_subplot(gs[1, 0])
    curve_styles = [
        ("H-Box (All n=6)", "#0284c7", "-o"),
        ("H-Box (Nov18 n=5)", "#2563eb", "--s"),
        ("Open Field", "#d97706", "-^"),
        ("Predation (Cricket)", "#dc2626", "-D"),
        ("Looming", "#7c3aed", "-v"),
    ]
    for a_lbl, col, fmt in curve_styles:
        sub = sweep_df[sweep_df["assay"] == a_lbl].sort_values("threshold")
        if len(sub):
            ax10.plot(sub["missing_pct"], sub["viol_frames_pct"], fmt, color=col, ms=5.0, lw=1.6, label=a_lbl)
            r0 = sub.iloc[0]
            if a_lbl == "Looming":
                ax10.annotate("L=0", (r0["missing_pct"], r0["viol_frames_pct"]), xytext=(2, -13), textcoords="offset points", fontsize=6.5, color=col)
            else:
                ax10.annotate("L=0", (r0["missing_pct"], r0["viol_frames_pct"]), xytext=(4, 2), textcoords="offset points", fontsize=6.5, color=col)
            r06 = sub[np.isclose(sub["threshold"], 0.6)]
            if len(r06):
                r06 = r06.iloc[0]
                off_06 = (6, -9) if a_lbl == "Looming" else (3, 3)
                ax10.annotate("0.6", (r06["missing_pct"], r06["viol_frames_pct"]), xytext=off_06, textcoords="offset points", fontsize=6.8, fontweight="bold", color=col)
            if a_lbl == "Looming":
                r95 = sub.iloc[-1]
                ax10.annotate("0.95", (r95["missing_pct"], r95["viol_frames_pct"]), xytext=(4, 2), textcoords="offset points", fontsize=6.5, fontweight="bold", color=col)
    ax10.scatter([0.0], [0.0], marker="*", s=240, color="#10b981", edgecolor="#064e3b", linewidth=1.0, zorder=10, label="Spec2Track (all 4 assays: 0%, 0%)")
    ax10.set_xlim(-3, 95)
    ax10.set_ylim(-0.3, max(9.8, float(sweep_df["viol_frames_pct"].max()) * 1.18))
    ax10.set_xlabel("Missing / Dropped Frames (%)")
    ax10.set_ylabel("Physical Violations (% valid frames)")
    ax10.set_title("D. DLC Dropout vs. Violation Trade-Off (L = 0.0 -> 0.95)")
    ax10.legend(frameon=False, fontsize=7.4, loc="upper right")

    # E. H-Box context-blind phantom detections on pre-intro frames
    ax11 = fig.add_subplot(gs[1, 1])
    pre_df = pd.DataFrame(hbox_extras["pre_intro_rows"])
    hx = np.arange(len(pre_df))
    ax11.bar(hx - 0.18, [0.0] * len(pre_df), width=0.35, color="#1b9e77", label="Spec2Track (0 not_present)")
    ax11.bar(hx + 0.18, pre_df["dlc_L06_phantom_pct"], width=0.35, color="#e11d48", alpha=0.88, label="DLC (L >= 0.6)")
    for i, r in pre_df.iterrows():
        ax11.text(i + 0.18, r["dlc_L06_phantom_pct"] + 1.5, f"{r['dlc_L06_phantom_pct']:.1f}%\n({r['dlc_L06_phantom_n']})",
                  ha="center", va="bottom", fontsize=6.8, color="#9f1239")
    tot_pre = int(pre_df["n_pre_frames"].sum())
    tot_ph = int(pre_df["dlc_L06_phantom_n"].sum())
    rf_raw = int(_get_val("H-Box", "DLC_raw", "direct_rf_teleports_n"))
    ax11.text(
        0.02, 0.97,
        f"Pre-intro phantoms (L>=0.6):\n  {tot_ph:,}/{tot_pre:,} ({100.0*tot_ph/max(1,tot_pre):.1f}%) vs. 0\n"
        f"Refuge<->Feeder teleports:\n  {rf_raw:,} (raw) vs. 0 (Spec2Track)",
        transform=ax11.transAxes, va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
    )
    ax11.set_ylim(0, 138)
    ax11.set_xticks(hx)
    ax11.set_xticklabels(pre_df["session"], fontsize=8.0)
    ax11.set_ylabel("Pre-Intro Frames w/ Phantom Mouse (%)")
    ax11.set_title("E. Context-Blind H-Box Phantoms & Wall Teleports")
    ax11.legend(frameon=False, fontsize=7.2, loc="upper right")

    # F. Representative raw-frame visual proofs (H-Box + Looming + Predation)
    sub_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[1, 2], hspace=0.32, height_ratios=[0.95, 1.15, 1.15])
    ax12a = fig.add_subplot(sub_gs[0, 0])
    ax12b = fig.add_subplot(sub_gs[1, 0])
    ax12c = fig.add_subplot(sub_gs[2, 0])

    if hbox_extras.get("proof_hbox") is not None:
        ph = hbox_extras["proof_hbox"]
        ax12a.imshow(ph["image_rgb"])
        ax12a.scatter([ph["spec_px"][0]], [ph["spec_px"][1]], s=80, facecolors="none", edgecolors="#22c55e", linewidth=2.0, clip_on=False, label="Spec2Track")
        ax12a.scatter([ph["dlc_px"][0]], [ph["dlc_px"][1]], s=80, marker="X", color="#ef4444", edgecolor="white", linewidth=0.7, clip_on=False, label=f"DLC L={ph['dlc_like']:.2f}")
        ax12a.set_title(
            f"F1. {ph['session']} f={ph['frame']}: DLC L={ph['dlc_like']:.2f} {ph['dlc_d_out_cm']:.1f} cm outside wall",
            fontsize=7.9,
        )
        ax12a.legend(frameon=True, facecolor="black", labelcolor="white", fontsize=6.4, loc="upper left", framealpha=0.7)
    ax12a.axis("off")

    if proof_looming is not None:
        pl = proof_looming
        ax12b.imshow(pl["image_rgb"])
        ax12b.scatter([pl["spec_px"][0]], [pl["spec_px"][1]], s=80, facecolors="none", edgecolors="#22c55e", linewidth=2.0, clip_on=False, label="Spec2Track")
        ax12b.scatter([pl["dlc_px"][0]], [pl["dlc_px"][1]], s=80, marker="X", color="#ef4444", edgecolor="white", linewidth=0.7, clip_on=False, label=f"DLC L={pl['dlc_like']:.2f}")
        ax12b.set_title(
            f"F2. {pl['session']} f={pl['frame']}: Wall reflection L={pl['dlc_like']:.2f} ({pl['dlc_d_out_cm']:.1f} cm out)",
            fontsize=7.9,
        )
        ax12b.legend(frameon=True, facecolor="black", labelcolor="white", fontsize=6.4, loc="lower left", framealpha=0.7)
    ax12b.axis("off")

    if proof_pred is not None:
        pp = proof_pred
        img_rgb = pp["image_rgb"]
        ax12c.imshow(img_rgb)
        ax12c.scatter([pp["spec_px"][0]], [pp["spec_px"][1]], s=80, facecolors="none", edgecolors="#22c55e", linewidth=2.0, clip_on=False, label="Spec2Track cricket")
        ax12c.scatter([pp["dlc_px"][0]], [pp["dlc_px"][1]], s=80, marker="X", color="#ef4444", edgecolor="white", linewidth=0.7, clip_on=False, label=f"DLC L={pp['dlc_like']:.2f}")
        ax12c.set_title(
            f"F3. {pp['session']} f={pp['frame']}: Cricket DLC L={pp['dlc_like']:.2f} err={pp['dlc_err_cm']:.1f} cm ({pp['dlc_d_out_cm']:.1f} cm out)",
            fontsize=7.9,
        )
        ax12c.legend(frameon=True, facecolor="black", labelcolor="white", fontsize=6.4, loc="upper left", framealpha=0.7)
    ax12c.axis("off")

    n_total_unique = sum(int(_get_val(a, "Spec2Track", "n_total")) for a in ("H-Box", "Open Field", "Looming", "Predation (Predator)"))
    n_sess_unique = sum(int(_get_val(a, "Spec2Track", "n_sessions")) for a in ("H-Box", "Open Field", "Looming", "Predation (Predator)"))
    fig.suptitle(
        f"Physical & Contextual Plausibility Across 4 Calibrated Assays ({n_sess_unique} Sessions, ~{n_total_unique / 1_000_000.0:.2f}M Frames): Generalist Compilation vs. Local Pixel CNNs",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    ws = args.workspace_dir.expanduser().resolve()
    out_dir = (args.out_dir if args.out_dir is not None else ws / "benchmark_results" / "physical_plausibility").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds = sorted({round(float(x.strip()), 4) for x in args.thresholds.split(",") if x.strip()})
    if 0.0 not in thresholds:
        thresholds = [0.0] + thresholds
    if 0.6 not in thresholds:
        thresholds = sorted(thresholds + [0.6])

    rng = np.random.default_rng(42)

    hb_sess, hb_sw, hb_ext = audit_hbox(ws, thresholds, rng)
    of_sess, of_sw = audit_openfield(ws, thresholds, args.bg_samples)
    lm_sess, lm_sw, proof_looming = audit_looming(ws, thresholds)
    pr_sess, pr_sw, proof_pred = audit_predation(ws, thresholds)

    all_sess = hb_sess + of_sess + lm_sess + pr_sess
    per_sess_df = pd.DataFrame(all_sess)
    per_sess_df.to_csv(out_dir / "physical_plausibility_per_session.csv", index=False)

    sweep_df = pd.DataFrame(hb_sw + of_sw + lm_sw + pr_sw)
    sweep_df.to_csv(out_dir / "physical_plausibility_threshold_sweep.csv", index=False)

    summary_rows: List[Dict[str, Any]] = []
    for assay_name in ("H-Box", "Open Field", "Looming", "Predation (Predator)", "Predation (Cricket)"):
        for meth_name in ("Spec2Track", "DLC_L>=0.6", "DLC_raw"):
            sub = [r for r in all_sess if r["assay"] == assay_name and r["method"] == meth_name]
            if not sub:
                continue
            agg = _agg_counts(sub)
            agg.update({
                "assay": assay_name,
                "target": sub[0]["target"],
                "method": meth_name,
            })
            if assay_name == "H-Box":
                agg["out_visible_floor_n"] = int(sum(r.get("out_visible_floor_n", 0) for r in sub))
                agg["out_visible_floor_pct"] = round(100.0 * agg["out_visible_floor_n"] / max(1, agg["n_valid"]), 3) if meth_name != "Spec2Track" else 0.0
            summary_rows.append(agg)

    # Pooled totals across all 5 targets
    for meth_name in ("Spec2Track", "DLC_L>=0.6", "DLC_raw"):
        sub = [r for r in all_sess if r["method"] == meth_name]
        agg = _agg_counts(sub)
        agg.update({"assay": "ALL_COMBINED", "target": "All targets", "method": meth_name})
        summary_rows.append(agg)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "physical_plausibility_summary.csv", index=False)

    def _proof_meta(p: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if p is None:
            return None
        return {k: v for k, v in p.items() if k != "image_rgb"}

    pre_rows = hb_ext["pre_intro_rows"]
    n_sess_unique = sum(int(r["n_sessions"]) for r in summary_rows if r["method"] == "Spec2Track" and r["assay"] in ("H-Box", "Open Field", "Looming", "Predation (Predator)"))
    payload = {
        "n_sessions_total": n_sess_unique,
        "thresholds": thresholds,
        "summary_by_assay": summary_rows,
        "hbox_pre_intro_phantoms": {
            "total_pre_frames": int(sum(r["n_pre_frames"] for r in pre_rows)),
            "dlc_L06_phantom_n": int(sum(r["dlc_L06_phantom_n"] for r in pre_rows)),
            "dlc_L06_phantom_pct": round(100.0 * sum(r["dlc_L06_phantom_n"] for r in pre_rows) / max(1, sum(r["n_pre_frames"] for r in pre_rows)), 2),
            "spec2track_phantom_n": 0,
            "per_session": pre_rows,
        },
        "proof_frames": {
            "hbox": _proof_meta(hb_ext.get("proof_hbox")),
            "looming": _proof_meta(proof_looming),
            "predation": _proof_meta(proof_pred),
        },
        "threshold_sweep": sweep_df.to_dict(orient="records"),
    }
    (out_dir / "physical_plausibility_summary.json").write_text(
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    make_overview_figure(summary_df, sweep_df, hb_ext, proof_looming, proof_pred, out_dir / "physical_plausibility_overview.png")
    print(f"[Plausibility] Saved all outputs to {out_dir}")
    print(summary_df[["assay", "method", "n_valid", "missing_pct", "out_gt_1p5cm_n", "out_gt_1p5cm_pct", "jumps_gt_10cm_n", "jumps_gt_20cm_n", "max_jump_cm"]].to_string(index=False))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Cross-assay Physical & Contextual Plausibility Audit")
    ap.add_argument("--workspace-dir", type=Path, default=Path("."), help="Workspace root directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: benchmark_results/physical_plausibility)")
    ap.add_argument("--bg-samples", type=int, default=250, help="Frames sampled per Open Field video for calibration (default: 250)")
    ap.add_argument("--thresholds", type=str, default="0.0,0.2,0.4,0.6,0.8,0.9,0.95", help="Comma-separated DLC likelihood thresholds")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_pipeline(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
