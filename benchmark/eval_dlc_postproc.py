#!/usr/bin/env python3
"""
Spec2Track Benchmark — Post-Hoc Filtered DeepLabCut Baseline Control
====================================================================

Evaluates standard post-processing applied to the existing DeepLabCut outputs
(both ``L >= 0.6`` and unfiltered ``L >= 0.0``):
  1. Spec2Track's calibrated 3D arena polygon mask (rejecting points > 1.5 cm
     outside calibrated floor bounds; spatial assays only).
  2. 5-frame centered rolling median filter (analogous to
     ``deeplabcut.filterpredictions(filtertype='median', windowlength=5)``),
     computed without dilating into dropouts.
  3. Short-gap interior linear interpolation strictly for contiguous NaN runs of
     length 1 <= L <= 5 bounded on both sides by finite detections.
  4. Post-interpolation arena re-verification (> 1.5 cm rejected as NaN).

Assesses:
  - Full-session physical plausibility and coverage across 36 calibrated spatial
    sessions (2,616,022 target-frames + 3,129 pre-intro empty H-Box frames).
  - Blinded Tier 2 3-rater consensus localization accuracy across 278 spatial
    frames and 60 Pupil frames.
  - Full-session Mouse Pupil coverage (497,004 frames across LE and RE views).

Usage:
    /opt/anaconda3/envs/behavior_tracking/bin/python Spec2Track/benchmark/eval_dlc_postproc.py --workspace-dir .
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

import cv2
import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
SPEC_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from adjudicate_blinded import _extract_human_pupil_ellipses, _score_pupil_block  # noqa: E402
import eval_hbox as eh  # noqa: E402
import eval_multirater_consensus as emc  # noqa: E402
import eval_openfield as eof  # noqa: E402
import eval_physical_plausibility as epp  # noqa: E402
import eval_pupil as ep  # noqa: E402
from eval_vs_dlc import load_pose_csv  # noqa: E402


# ---------------------------------------------------------------------------
# Post-Processing Helpers
# ---------------------------------------------------------------------------

def _interp_short_gaps(arr: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Linearly interpolate ONLY interior NaN runs with 1 <= length <= max_gap."""
    out = np.asarray(arr, dtype=np.float64).copy()
    n = len(out)
    if n < 3 or max_gap <= 0:
        return out
    finite = np.isfinite(out)
    if finite.all() or not finite.any():
        return out

    i = 0
    while i < n:
        if finite[i]:
            i += 1
            continue
        start = i
        while i < n and not finite[i]:
            i += 1
        end = i  # first finite index after run, or n
        gap_len = end - start
        if start > 0 and end < n and gap_len <= max_gap:
            v0 = out[start - 1]
            v1 = out[end]
            for k in range(gap_len):
                alpha = float(k + 1) / float(gap_len + 1)
                out[start + k] = (1.0 - alpha) * v0 + alpha * v1
    return out


def apply_dlc_postproc_spatial(
    x: np.ndarray,
    y: np.ndarray,
    d_out_fn,
    max_out_cm: float = 1.5,
    med_win: int = 5,
    max_gap: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply calibrated arena mask + 5-frame rolling median + <=5-frame interp + re-mask."""
    x_arr = np.asarray(x, dtype=np.float64).copy()
    y_arr = np.asarray(y, dtype=np.float64).copy()

    # 1. Calibrated arena mask
    ok1 = np.isfinite(x_arr) & np.isfinite(y_arr)
    if ok1.any():
        d1 = np.where(ok1, d_out_fn(x_arr, y_arr), np.nan)
        bad1 = ok1 & (d1 > max_out_cm)
        x_arr[bad1] = np.nan
        y_arr[bad1] = np.nan

    ok_post_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr[~ok_post_mask] = np.nan
    y_arr[~ok_post_mask] = np.nan

    # 2. 5-frame centered rolling median (without dilating into dropouts)
    x_med = (
        pd.Series(x_arr)
        .rolling(med_win, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64)
    )
    y_med = (
        pd.Series(y_arr)
        .rolling(med_win, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64)
    )
    x_med[~ok_post_mask] = np.nan
    y_med[~ok_post_mask] = np.nan

    # 3. Short-gap interior linear interpolation (<= max_gap frames)
    x_int = _interp_short_gaps(x_med, max_gap=max_gap)
    y_int = _interp_short_gaps(y_med, max_gap=max_gap)

    # 4. Post-interpolation arena re-check
    ok2 = np.isfinite(x_int) & np.isfinite(y_int)
    if ok2.any():
        d2 = np.where(ok2, d_out_fn(x_int, y_int), np.nan)
        bad2 = ok2 & (d2 > max_out_cm)
        x_int[bad2] = np.nan
        y_int[bad2] = np.nan
    ok_final = np.isfinite(x_int) & np.isfinite(y_int)
    x_int[~ok_final] = np.nan
    y_int[~ok_final] = np.nan
    return x_int, y_int


def apply_dlc_postproc_pupil(
    cx: np.ndarray,
    cy: np.ndarray,
    diam: np.ndarray,
    med_win: int = 5,
    max_gap: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply 5-frame centered rolling median + <=5-frame interior interpolation to Pupil."""
    cx_a = np.asarray(cx, dtype=np.float64).copy()
    cy_a = np.asarray(cy, dtype=np.float64).copy()
    d_a = np.asarray(diam, dtype=np.float64).copy()
    ok = np.isfinite(cx_a) & np.isfinite(cy_a) & np.isfinite(d_a)
    cx_a[~ok] = np.nan
    cy_a[~ok] = np.nan
    d_a[~ok] = np.nan

    def _med_and_interp(arr: np.ndarray) -> np.ndarray:
        m = (
            pd.Series(arr)
            .rolling(med_win, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=np.float64)
        )
        m[~ok] = np.nan
        return _interp_short_gaps(m, max_gap=max_gap)

    cx_f = _med_and_interp(cx_a)
    cy_f = _med_and_interp(cy_a)
    d_f = _med_and_interp(d_a)
    ok_f = np.isfinite(cx_f) & np.isfinite(cy_f) & np.isfinite(d_f)
    cx_f[~ok_f] = np.nan
    cy_f[~ok_f] = np.nan
    d_f[~ok_f] = np.nan
    return cx_f, cy_f, d_f


# ---------------------------------------------------------------------------
# Tier 2 Consensus Loader
# ---------------------------------------------------------------------------

def _load_tier2_consensus_multipoint(
    ws: Path,
    assay: str,
    landmarks: Sequence[str],
    raters: Sequence[str] = ("rater1", "rater2", "rater3"),
) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray, int]], np.ndarray]:
    t2_dir = ws / assay / "benchmark_results" / "tier2_blinded"
    key_df = pd.read_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv")
    merged = key_df.copy()
    for r in raters:
        rdf = pd.read_csv(t2_dir / f"tier2_human_{r}.csv")
        cols = ["item_id"] + [f"{lm}_{ax}" for lm in landmarks for ax in ("x", "y")]
        rename_map = {f"{lm}_{ax}": f"{lm}_{ax}_{r}" for lm in landmarks for ax in ("x", "y")}
        merged = merged.merge(rdf[cols].rename(columns=rename_map), on="item_id", how="inner")

    px_per_cm = pd.to_numeric(merged["px_per_cm"], errors="coerce").to_numpy(dtype=float)
    con_map: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
    for lm in landmarks:
        xs_list, ys_list = [], []
        for r in raters:
            rx = pd.to_numeric(merged[f"{lm}_x_{r}"], errors="coerce").to_numpy(dtype=float)
            ry = pd.to_numeric(merged[f"{lm}_y_{r}"], errors="coerce").to_numpy(dtype=float)
            rv = np.isfinite(rx) & np.isfinite(ry)
            xs_list.append(np.where(rv, rx, np.nan))
            ys_list.append(np.where(rv, ry, np.nan))
        xs = np.vstack(xs_list)
        ys = np.vstack(ys_list)
        n_val = np.sum(np.isfinite(xs) & np.isfinite(ys), axis=0)
        mask_con = n_val >= 2
        cx = np.full(len(merged), np.nan, dtype=float)
        cy = np.full(len(merged), np.nan, dtype=float)
        if np.any(mask_con):
            cx[mask_con] = np.nanmedian(xs[:, mask_con], axis=0)
            cy[mask_con] = np.nanmedian(ys[:, mask_con], axis=0)
        con_map[lm] = (cx, cy, int(mask_con.sum()))
    return merged, con_map, px_per_cm


def _load_tier2_consensus_pupil(
    ws: Path,
    raters: Sequence[str] = ("rater1", "rater2", "rater3"),
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t2_dir = ws / "pupil" / "benchmark_results" / "tier2_blinded"
    key_df = pd.read_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv")
    item_order = key_df["item_id"]
    rat_fit: Dict[str, Dict[str, np.ndarray]] = {}
    for r in raters:
        rdf = pd.read_csv(t2_dir / f"tier2_human_{r}.csv")
        aligned = rdf.set_index("item_id").loc[item_order].reset_index()
        cx, cy, diam, _, _, _, vis = _extract_human_pupil_ellipses(aligned)
        rat_fit[r] = {"cx": cx, "cy": cy, "diam": diam, "vis": vis}

    vis_mat = np.vstack([rat_fit[r]["vis"].astype(int) for r in raters])
    maj_vis = vis_mat.sum(axis=0) >= 2
    n = len(key_df)
    con_cx = np.full(n, np.nan, dtype=float)
    con_cy = np.full(n, np.nan, dtype=float)
    con_d = np.full(n, np.nan, dtype=float)
    if np.any(maj_vis):
        cxs = np.vstack([np.where(rat_fit[r]["vis"], rat_fit[r]["cx"], np.nan) for r in raters])
        cys = np.vstack([np.where(rat_fit[r]["vis"], rat_fit[r]["cy"], np.nan) for r in raters])
        ds = np.vstack([np.where(rat_fit[r]["vis"], rat_fit[r]["diam"], np.nan) for r in raters])
        con_cx[maj_vis] = np.nanmedian(cxs[:, maj_vis], axis=0)
        con_cy[maj_vis] = np.nanmedian(cys[:, maj_vis], axis=0)
        con_d[maj_vis] = np.nanmedian(ds[:, maj_vis], axis=0)
    return key_df, con_cx, con_cy, con_d, maj_vis


# ---------------------------------------------------------------------------
# Assay Audits (Plausibility + Tier 2 Pixel Collection)
# ---------------------------------------------------------------------------

def _project_safe_hbox(th, cal, wx: np.ndarray, wy: np.ndarray, z_cm: float) -> Tuple[np.ndarray, np.ndarray]:
    ox = np.full(len(wx), np.nan, dtype=float)
    oy = np.full(len(wy), np.nan, dtype=float)
    v = np.isfinite(wx) & np.isfinite(wy)
    if v.any():
        pts3 = np.column_stack([wx[v], wy[v], np.full(int(v.sum()), z_cm, dtype=float)])
        pxy = th.project_3d_points(cal.K, cal.dist, cal.rvec, cal.tvec, pts3)
        ox[v] = pxy[:, 0]
        oy[v] = pxy[:, 1]
    return ox, oy


def _project_safe_2d(mod, params, wx: np.ndarray, wy: np.ndarray, z_cm: float) -> Tuple[np.ndarray, np.ndarray]:
    ox = np.full(len(wx), np.nan, dtype=float)
    oy = np.full(len(wy), np.nan, dtype=float)
    v = np.isfinite(wx) & np.isfinite(wy)
    if v.any():
        pxy = mod.project_world_to_img(np.column_stack([wx[v], wy[v]]), params, z_plane=z_cm)
        ox[v] = pxy[:, 0]
        oy[v] = pxy[:, 1]
    return ox, oy


def run_hbox(
    ws: Path,
    t2_df: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]]:
    hbox_dir = ws / "h_box"
    th = eh._resolve_hbox_module(hbox_dir)
    ref_bg = hbox_dir / "hbox_reference_bg.png"
    sessions = eh._discover_sessions(hbox_dir)

    # Pin active vs. pre-introduction split to the Nov 28 Figure 4 plausibility audit
    # (1,401,061 active / 3,129 pre-intro frames; h_box_4/*_tracked.csv on disk was
    # later regenerated on Dec 3 with 264 pre-intro frames instead of 1,450).
    ref_plaus_json = json.loads(
        (ws / "benchmark_results" / "physical_plausibility" / "physical_plausibility_summary.json").read_text(encoding="utf-8")
    )
    pre_ref_map = {
        r["session"]: int(r["n_pre_frames"])
        for r in ref_plaus_json["hbox_pre_intro_phantoms"]["per_session"]
    }

    sess_rows: List[Dict[str, Any]] = []
    pre_rows: List[Dict[str, Any]] = []

    methods = ("Spec2Track", "DLC_L>=0.6", "DLC_L>=0.6_postproc", "DLC_raw", "DLC_raw_postproc")
    t2_px: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {
        (m, "mouse_torso"): (np.full(len(t2_df), np.nan), np.full(len(t2_df), np.nan))
        for m in methods
    }

    print(f"[DLC PostProc] Auditing H-Box ({len(sessions)} sessions)...")
    for sdir in sessions:
        sname = sdir.name
        spec_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and p.name.endswith("_tracked.csv")][0]
        dlc_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "DLC" in p.name and p.suffix.lower() == ".csv"][0]
        vid = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem and p.suffix.lower() in {".avi", ".mp4"}][0]

        spec_df = pd.read_csv(spec_csv)
        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        sx_px, sy_px, _ = eh._get_session_shift(th, sdir, vid, ref_bg)
        cal = th.calibrate_camera(sx_px, sy_px)

        n_pre_ref = pre_ref_map[sname]
        pre = np.arange(len(spec_df)) < n_pre_ref
        act = ~pre
        dlc_mod = "Nov18_8kp" if "Centroid" in parts else "Jun15_4kp"

        sx_full = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(float)
        sy_full = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(float)

        _, dx0, dy0, _ = eh._extract_dlc_world(parts, cal, 0.0, th.MOUSE_CENTROID_Z_CM)
        _, dx06, dy06, _ = eh._extract_dlc_world(parts, cal, 0.6, th.MOUSE_CENTROID_Z_CM)

        dx06_pp, dy06_pp = apply_dlc_postproc_spatial(dx06, dy06, epp.dist_outside_hbox)
        dx0_pp, dy0_pp = apply_dlc_postproc_spatial(dx0, dy0, epp.dist_outside_hbox)

        # Pre-intro phantoms (computed on full continuous trajectories before slicing active)
        pre_n = int(pre.sum())
        pre_rows.append({
            "session": sname,
            "dlc_model": dlc_mod,
            "n_pre_frames": pre_n,
            "Spec2Track": 0,
            "DLC_L>=0.6": int(np.sum(np.isfinite(dx06[pre]) & np.isfinite(dy06[pre]))),
            "DLC_L>=0.6_postproc": int(np.sum(np.isfinite(dx06_pp[pre]) & np.isfinite(dy06_pp[pre]))),
            "DLC_raw": int(np.sum(np.isfinite(dx0[pre]) & np.isfinite(dy0[pre]))),
            "DLC_raw_postproc": int(np.sum(np.isfinite(dx0_pp[pre]) & np.isfinite(dy0_pp[pre]))),
        })

        traj_full = {
            "Spec2Track": (sx_full, sy_full),
            "DLC_L>=0.6": (dx06, dy06),
            "DLC_L>=0.6_postproc": (dx06_pp, dy06_pp),
            "DLC_raw": (dx0, dy0),
            "DLC_raw_postproc": (dx0_pp, dy0_pp),
        }

        for meth, (wx_f, wy_f) in traj_full.items():
            row = epp.compute_trajectory_violations(
                wx_f[act], wy_f[act], epp.dist_outside_hbox, 30.0, is_hbox=True
            )
            row.update({"assay": "H-Box", "target": "Mouse torso", "session": sname, "method": meth})
            sess_rows.append(row)

        # Map Tier 2 frames
        t2_mask = (t2_df["video_folder"] == sname).to_numpy()
        if t2_mask.any():
            f_col = spec_df["frame"].to_numpy(int)
            f_map = {int(f): idx for idx, f in enumerate(f_col)}
            t2_frames = t2_df.loc[t2_mask, "frame"].to_numpy(int)
            idx_list = np.array([f_map[int(fi)] for fi in t2_frames], dtype=int)
            for meth, (wx_f, wy_f) in traj_full.items():
                if meth == "Spec2Track":
                    px_x = pd.to_numeric(t2_df.loc[t2_mask, "spec_mouse_torso_px_x"], errors="coerce").to_numpy(float)
                    px_y = pd.to_numeric(t2_df.loc[t2_mask, "spec_mouse_torso_px_y"], errors="coerce").to_numpy(float)
                else:
                    px_x, px_y = _project_safe_hbox(th, cal, wx_f[idx_list], wy_f[idx_list], th.MOUSE_CENTROID_Z_CM)
                t2_px[(meth, "mouse_torso")][0][t2_mask] = px_x
                t2_px[(meth, "mouse_torso")][1][t2_mask] = px_y

    return sess_rows, pre_rows, t2_px


def run_openfield(
    ws: Path,
    t2_df: pd.DataFrame,
    bg_samples: int = 250,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]]:
    of_dir = ws / "open_field"
    tof = eof._resolve_openfield_module(of_dir)
    sessions = eof._discover_sessions(of_dir)
    sess_rows: List[Dict[str, Any]] = []

    methods = ("Spec2Track", "DLC_L>=0.6", "DLC_L>=0.6_postproc", "DLC_raw", "DLC_raw_postproc")
    t2_px: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {
        (m, "mouse_torso"): (np.full(len(t2_df), np.nan), np.full(len(t2_df), np.nan))
        for m in methods
    }
    d_fn = lambda x, y: epp.dist_outside_rect(x, y, 50.0, 50.0)

    print(f"[DLC PostProc] Auditing Open Field ({len(sessions)} sessions)...")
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
            norm_step[0] = False

        sx = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(float)
        sy = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(float)

        kp_w, kp_l = {}, {}
        for bp in ("bodypart1", "bodypart2", "bodypart3", "objectA"):
            px, py, lk = dlc_parts[bp]
            wx, wy = eof._unproject_keypoint(tof, cal.params, px, py, lk, 0.0, tof.MOUSE_Z_CM)
            kp_w[bp] = (wx, wy)
            kp_l[bp] = lk

        def _torso_thr(thr: float) -> Tuple[np.ndarray, np.ndarray]:
            masked = {}
            for bp in ("bodypart1", "bodypart2", "bodypart3", "objectA"):
                m = kp_l[bp] >= thr
                masked[bp] = (np.where(m, kp_w[bp][0], np.nan), np.where(m, kp_w[bp][1], np.nan))
            tx, ty, _ = eof._harmonized_torso_world(
                masked["bodypart1"], masked["bodypart2"], masked["bodypart3"], masked["objectA"]
            )
            return tx, ty

        dx0, dy0 = _torso_thr(0.0)
        dx06, dy06 = _torso_thr(0.6)
        dx06_pp, dy06_pp = apply_dlc_postproc_spatial(dx06, dy06, d_fn)
        dx0_pp, dy0_pp = apply_dlc_postproc_spatial(dx0, dy0, d_fn)

        traj_full = {
            "Spec2Track": (sx, sy),
            "DLC_L>=0.6": (dx06, dy06),
            "DLC_L>=0.6_postproc": (dx06_pp, dy06_pp),
            "DLC_raw": (dx0, dy0),
            "DLC_raw_postproc": (dx0_pp, dy0_pp),
        }

        for meth, (wx_f, wy_f) in traj_full.items():
            row = epp.compute_trajectory_violations(
                wx_f, wy_f, d_fn, fps, dt_seq=dt_seq, normal_step_mask=norm_step
            )
            row.update({"assay": "Open Field", "target": "Mouse torso", "session": sname, "method": meth})
            sess_rows.append(row)

        t2_mask = (t2_df["video_folder"] == sname).to_numpy()
        if t2_mask.any():
            f_col = spec_df["frame"].to_numpy(int)
            f_map = {int(f): idx for idx, f in enumerate(f_col)}
            t2_frames = t2_df.loc[t2_mask, "frame"].to_numpy(int)
            idx_list = np.array([f_map[int(fi)] for fi in t2_frames], dtype=int)
            for meth, (wx_f, wy_f) in traj_full.items():
                if meth == "Spec2Track":
                    px_x = pd.to_numeric(t2_df.loc[t2_mask, "spec_mouse_torso_px_x"], errors="coerce").to_numpy(float)
                    px_y = pd.to_numeric(t2_df.loc[t2_mask, "spec_mouse_torso_px_y"], errors="coerce").to_numpy(float)
                else:
                    px_x, px_y = _project_safe_2d(tof, cal.params, wx_f[idx_list], wy_f[idx_list], tof.MOUSE_Z_CM)
                t2_px[(meth, "mouse_torso")][0][t2_mask] = px_x
                t2_px[(meth, "mouse_torso")][1][t2_mask] = px_y

    return sess_rows, t2_px


def run_looming(
    ws: Path,
    t2_df: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]]:
    loom_dir = ws / "looming"
    tl = epp._load_mod("spec2track_looming_pp2", SPEC_ROOT / "assays/mice/looming/track_looming.py")
    folders = sorted([d for d in loom_dir.glob("looming_*") if d.is_dir()], key=epp._folder_sort_key)
    sess_rows: List[Dict[str, Any]] = []

    methods = ("Spec2Track", "DLC_L>=0.6", "DLC_L>=0.6_postproc", "DLC_raw", "DLC_raw_postproc")
    t2_px: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {
        (m, lm): (np.full(len(t2_df), np.nan), np.full(len(t2_df), np.nan))
        for m in methods
        for lm in ("mouse_torso", "mouse_head")
    }
    d_fn = lambda x, y: epp.dist_outside_rect(x, y, 60.0, 20.0)

    print("[DLC PostProc] Auditing Looming...")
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

        def _extract_part(bp: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            bdf = parts[bp]
            px_x = bdf["x"].to_numpy(float)[sel]
            px_y = bdf["y"].to_numpy(float)[sel]
            lk = bdf["likelihood"].to_numpy(float)[sel]
            return px_x, px_y, lk

        tx_px, ty_px, t_lk = _extract_part("objectA")
        wxy_t = tl.unproject_img_to_world(np.column_stack([tx_px, ty_px]), cal.params, z_plane=tl.MOUSE_Z_CM)
        dx0 = np.where(np.isfinite(tx_px) & np.isfinite(ty_px), wxy_t[:, 0], np.nan)
        dy0 = np.where(np.isfinite(tx_px) & np.isfinite(ty_px), wxy_t[:, 1], np.nan)
        dx06 = np.where(np.isfinite(tx_px) & np.isfinite(ty_px) & (t_lk >= 0.6), dx0, np.nan)
        dy06 = np.where(np.isfinite(tx_px) & np.isfinite(ty_px) & (t_lk >= 0.6), dy0, np.nan)

        dx06_pp, dy06_pp = apply_dlc_postproc_spatial(dx06, dy06, d_fn)
        dx0_pp, dy0_pp = apply_dlc_postproc_spatial(dx0, dy0, d_fn)

        traj_torso = {
            "Spec2Track": (sx, sy),
            "DLC_L>=0.6": (dx06, dy06),
            "DLC_L>=0.6_postproc": (dx06_pp, dy06_pp),
            "DLC_raw": (dx0, dy0),
            "DLC_raw_postproc": (dx0_pp, dy0_pp),
        }
        for meth, (wx_f, wy_f) in traj_torso.items():
            row = epp.compute_trajectory_violations(wx_f, wy_f, d_fn, fps_eval)
            row.update({"assay": "Looming", "target": "Mouse torso", "session": folder.name, "method": meth})
            sess_rows.append(row)

        # Head (ear midpoint: bodypart2 & bodypart3) for Tier 2
        rx_px, ry_px, r_lk = _extract_part("bodypart2")
        lx_px, ly_px, l_lk = _extract_part("bodypart3")
        hx_px0 = 0.5 * (rx_px + lx_px)
        hy_px0 = 0.5 * (ry_px + ly_px)
        h_ok06 = np.isfinite(rx_px) & np.isfinite(lx_px) & (r_lk >= 0.6) & (l_lk >= 0.6)
        wxy_h = np.full((len(hx_px0), 2), np.nan)
        h_fin0 = np.isfinite(hx_px0) & np.isfinite(hy_px0)
        if h_fin0.any():
            wxy_h[h_fin0] = tl.unproject_img_to_world(
                np.column_stack([hx_px0[h_fin0], hy_px0[h_fin0]]), cal.params, z_plane=tl.MOUSE_Z_CM
            )
        hx0, hy0 = wxy_h[:, 0], wxy_h[:, 1]
        hx06 = np.where(h_ok06, hx0, np.nan)
        hy06 = np.where(h_ok06, hy0, np.nan)
        hx06_pp, hy06_pp = apply_dlc_postproc_spatial(hx06, hy06, d_fn)
        hx0_pp, hy0_pp = apply_dlc_postproc_spatial(hx0, hy0, d_fn)

        traj_head = {
            "DLC_L>=0.6": (hx06, hy06),
            "DLC_L>=0.6_postproc": (hx06_pp, hy06_pp),
            "DLC_raw": (hx0, hy0),
            "DLC_raw_postproc": (hx0_pp, hy0_pp),
        }

        t2_mask = (t2_df["video_folder"] == folder.name).to_numpy()
        if t2_mask.any():
            f_map = {int(f): idx for idx, f in enumerate(frames)}
            t2_frames = t2_df.loc[t2_mask, "frame"].to_numpy(int)
            idx_list = np.array([f_map[int(fi)] for fi in t2_frames], dtype=int)

            for meth, (wx_f, wy_f) in traj_torso.items():
                if meth == "Spec2Track":
                    px_x = pd.to_numeric(t2_df.loc[t2_mask, "spec_mouse_torso_px_x"], errors="coerce").to_numpy(float)
                    px_y = pd.to_numeric(t2_df.loc[t2_mask, "spec_mouse_torso_px_y"], errors="coerce").to_numpy(float)
                else:
                    px_x, px_y = _project_safe_2d(tl, cal.params, wx_f[idx_list], wy_f[idx_list], tl.MOUSE_Z_CM)
                t2_px[(meth, "mouse_torso")][0][t2_mask] = px_x
                t2_px[(meth, "mouse_torso")][1][t2_mask] = px_y

            t2_px[("Spec2Track", "mouse_head")][0][t2_mask] = pd.to_numeric(
                t2_df.loc[t2_mask, "spec_mouse_head_px_x"], errors="coerce"
            ).to_numpy(float)
            t2_px[("Spec2Track", "mouse_head")][1][t2_mask] = pd.to_numeric(
                t2_df.loc[t2_mask, "spec_mouse_head_px_y"], errors="coerce"
            ).to_numpy(float)
            for meth, (wx_f, wy_f) in traj_head.items():
                px_x, px_y = _project_safe_2d(tl, cal.params, wx_f[idx_list], wy_f[idx_list], tl.MOUSE_Z_CM)
                t2_px[(meth, "mouse_head")][0][t2_mask] = px_x
                t2_px[(meth, "mouse_head")][1][t2_mask] = px_y

    return sess_rows, t2_px


def run_predation(
    ws: Path,
    t2_df: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]]]:
    pred_dir = ws / "predation"
    d_mod = epp._load_mod("spec2track_pred_dun_pp2", SPEC_ROOT / "assays/dunnart/predation/track_predation_dunnart.py")
    m_mod = epp._load_mod("spec2track_pred_mou_pp2", SPEC_ROOT / "assays/mice/predation/track_predation_mouse.py")
    folders = sorted([d for d in pred_dir.glob("predation_*") if d.is_dir()], key=epp._folder_sort_key)

    sess_rows: List[Dict[str, Any]] = []
    methods = ("Spec2Track", "DLC_L>=0.6", "DLC_L>=0.6_postproc", "DLC_raw", "DLC_raw_postproc")
    t2_px: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {
        (m, lm): (np.full(len(t2_df), np.nan), np.full(len(t2_df), np.nan))
        for m in methods
        for lm in ("predator_torso", "predator_nose", "cricket")
    }
    d_fn = lambda x, y: epp.dist_outside_rect(x, y, 45.0, 38.0)

    print(f"[DLC PostProc] Auditing Predation ({len(folders)} sessions)...")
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
            return wx, wy, lk

        lex, ley, lel = _get_unp("l_ear", z_pred)
        rex, rey, rel = _get_unp("r_ear", z_pred)
        tbx, tby, tbl = _get_unp("tail_base", z_pred)
        nox, noy, nol = _get_unp("nose", z_pred)
        ckx, cky, ckl = _get_unp("cricket", z_crick)

        # Predator torso (matching eval_physical_plausibility & eval_predation: l_ear, r_ear, tail_base)
        m_p0 = (lel >= 0.0) & (rel >= 0.0) & (tbl >= 0.0)
        ptx0 = np.where(m_p0, 0.5 * (0.5 * (lex + rex) + tbx), np.nan)
        pty0 = np.where(m_p0, 0.5 * (0.5 * (ley + rey) + tby), np.nan)
        m_p06 = (lel >= 0.6) & (rel >= 0.6) & (tbl >= 0.6)
        ptx06 = np.where(m_p06, 0.5 * (0.5 * (lex + rex) + tbx), np.nan)
        pty06 = np.where(m_p06, 0.5 * (0.5 * (ley + rey) + tby), np.nan)

        ptx06_pp, pty06_pp = apply_dlc_postproc_spatial(ptx06, pty06, d_fn)
        ptx0_pp, pty0_pp = apply_dlc_postproc_spatial(ptx0, pty0, d_fn)

        # Predator nose
        nox06 = np.where(nol >= 0.6, nox, np.nan)
        noy06 = np.where(nol >= 0.6, noy, np.nan)
        nox06_pp, noy06_pp = apply_dlc_postproc_spatial(nox06, noy06, d_fn)
        nox0_pp, noy0_pp = apply_dlc_postproc_spatial(nox, noy, d_fn)

        # Cricket
        ckx06 = np.where(ckl >= 0.6, ckx, np.nan)
        cky06 = np.where(ckl >= 0.6, cky, np.nan)
        ckx06_pp, cky06_pp = apply_dlc_postproc_spatial(ckx06, cky06, d_fn)
        ckx0_pp, cky0_pp = apply_dlc_postproc_spatial(ckx, cky, d_fn)

        traj_pred = {
            "Spec2Track": (sx_p, sy_p),
            "DLC_L>=0.6": (ptx06, pty06),
            "DLC_L>=0.6_postproc": (ptx06_pp, pty06_pp),
            "DLC_raw": (ptx0, pty0),
            "DLC_raw_postproc": (ptx0_pp, pty0_pp),
        }
        traj_crick = {
            "Spec2Track": (sx_c, sy_c),
            "DLC_L>=0.6": (ckx06, cky06),
            "DLC_L>=0.6_postproc": (ckx06_pp, cky06_pp),
            "DLC_raw": (ckx, cky),
            "DLC_raw_postproc": (ckx0_pp, cky0_pp),
        }
        traj_nose = {
            "DLC_L>=0.6": (nox06, noy06),
            "DLC_L>=0.6_postproc": (nox06_pp, noy06_pp),
            "DLC_raw": (nox, noy),
            "DLC_raw_postproc": (nox0_pp, noy0_pp),
        }

        for meth, (wx_f, wy_f) in traj_pred.items():
            row = epp.compute_trajectory_violations(wx_f, wy_f, d_fn, fps)
            row.update({"assay": "Predation (Predator)", "target": "Predator torso", "session": folder.name, "method": meth})
            sess_rows.append(row)
        for meth, (wx_f, wy_f) in traj_crick.items():
            row = epp.compute_trajectory_violations(wx_f, wy_f, d_fn, fps)
            row.update({"assay": "Predation (Cricket)", "target": "Cricket", "session": folder.name, "method": meth})
            sess_rows.append(row)

        t2_mask = (t2_df["video_folder"] == folder.name).to_numpy()
        if t2_mask.any():
            f_map = {int(f): idx for idx, f in enumerate(frames)}
            t2_frames = t2_df.loc[t2_mask, "frame"].to_numpy(int)
            idx_list = np.array([f_map[int(fi)] for fi in t2_frames], dtype=int)

            for lm, traj_map, z_val, spec_col_prefix in (
                ("predator_torso", traj_pred, z_pred, "spec_predator_torso_px"),
                ("cricket", traj_crick, z_crick, "spec_cricket_px"),
            ):
                for meth, (wx_f, wy_f) in traj_map.items():
                    if meth == "Spec2Track":
                        px_x = pd.to_numeric(t2_df.loc[t2_mask, f"{spec_col_prefix}_x"], errors="coerce").to_numpy(float)
                        px_y = pd.to_numeric(t2_df.loc[t2_mask, f"{spec_col_prefix}_y"], errors="coerce").to_numpy(float)
                    else:
                        px_x, px_y = _project_safe_2d(mod, cal.params, wx_f[idx_list], wy_f[idx_list], z_val)
                    t2_px[(meth, lm)][0][t2_mask] = px_x
                    t2_px[(meth, lm)][1][t2_mask] = px_y

            t2_px[("Spec2Track", "predator_nose")][0][t2_mask] = pd.to_numeric(
                t2_df.loc[t2_mask, "spec_predator_nose_px_x"], errors="coerce"
            ).to_numpy(float)
            t2_px[("Spec2Track", "predator_nose")][1][t2_mask] = pd.to_numeric(
                t2_df.loc[t2_mask, "spec_predator_nose_px_y"], errors="coerce"
            ).to_numpy(float)
            for meth, (wx_f, wy_f) in traj_nose.items():
                px_x, px_y = _project_safe_2d(mod, cal.params, wx_f[idx_list], wy_f[idx_list], z_pred)
                t2_px[(meth, "predator_nose")][0][t2_mask] = px_x
                t2_px[(meth, "predator_nose")][1][t2_mask] = px_y

    return sess_rows, t2_px


def run_pupil(
    ws: Path,
    t2_df: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    pupil_dir = ws / "pupil"
    sessions = ep._discover_sessions(pupil_dir)
    sess_rows: List[Dict[str, Any]] = []

    methods = ("Spec2Track", "DLC_L>=0.6", "DLC_L>=0.6_postproc", "DLC_raw", "DLC_raw_postproc")
    n_t2 = len(t2_df)
    t2_vals: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        m: (np.full(n_t2, np.nan), np.full(n_t2, np.nan), np.full(n_t2, np.nan))
        for m in methods
    }

    print(f"[DLC PostProc] Auditing Pupil ({len(sessions)} sessions)...")
    for sdir in sessions:
        sname = sdir.name
        spec_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and p.name.endswith("_tracked.csv")][0]
        dlc_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "DLC" in p.name and p.suffix.lower() == ".csv"][0]
        raw_vid = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}][0]
        meta = ep._parse_session_meta(raw_vid.stem)
        eye = meta["eye"]

        cap = cv2.VideoCapture(str(raw_vid))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 500
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 500
        cap.release()

        spec_df = pd.read_csv(spec_csv)
        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        n = len(spec_df)

        state = spec_df["tracking_state"].astype(str).str.lower().str.strip().to_numpy()
        sx = pd.to_numeric(spec_df["pupil_x_px"], errors="coerce").to_numpy(float)
        sy = pd.to_numeric(spec_df["pupil_y_px"], errors="coerce").to_numpy(float)
        sd = pd.to_numeric(spec_df["pupil_diam_px"], errors="coerce").to_numpy(float)
        sx = np.where(state == "visible", sx, np.nan)
        sy = np.where(state == "visible", sy, np.nan)
        sd = np.where(state == "visible", sd, np.nan)

        x06, y06, v06, _ = ep._dedup_rim_arrays(parts, n, min_likelihood=0.6)
        cx06, cy06, d06, _, _, _, _ = ep._fit_ellipse_batch(x06, y06, v06, min_pts=5, frame_w=frame_w, frame_h=frame_h)
        cx06_pp, cy06_pp, d06_pp = apply_dlc_postproc_pupil(cx06, cy06, d06)

        x0, y0, v0, _ = ep._dedup_rim_arrays(parts, n, min_likelihood=0.0)
        cx0, cy0, d0, _, _, _, _ = ep._fit_ellipse_batch(x0, y0, v0, min_pts=5, frame_w=frame_w, frame_h=frame_h)
        cx0_pp, cy0_pp, d0_pp = apply_dlc_postproc_pupil(cx0, cy0, d0)

        traj_p = {
            "Spec2Track": (sx, sy, sd),
            "DLC_L>=0.6": (cx06, cy06, d06),
            "DLC_L>=0.6_postproc": (cx06_pp, cy06_pp, d06_pp),
            "DLC_raw": (cx0, cy0, d0),
            "DLC_raw_postproc": (cx0_pp, cy0_pp, d0_pp),
        }
        for meth, (px, py, pd_) in traj_p.items():
            ok = np.isfinite(px) & np.isfinite(py) & np.isfinite(pd_)
            consec = ok[:-1] & ok[1:]
            jumps = np.abs(np.diff(pd_))[consec] if consec.any() else np.empty(0)
            n_con = int(consec.sum())
            sess_rows.append({
                "session": sname,
                "eye": eye,
                "method": meth,
                "n_frames": int(n),
                "n_valid": int(ok.sum()),
                "valid_pct": round(100.0 * float(ok.mean()), 2),
                "jumps_gt_10px_per_10k": round(10000.0 * float(np.sum(jumps > 10.0)) / max(1, n_con), 2) if n_con else 0.0,
            })

        t2_mask = (t2_df["video_folder"] == sname).to_numpy()
        if t2_mask.any():
            f_col = spec_df["frame"].to_numpy(int) if "frame" in spec_df.columns else np.arange(n, dtype=int)
            f_map = {int(f): idx for idx, f in enumerate(f_col)}
            t2_frames = t2_df.loc[t2_mask, "frame"].to_numpy(int)
            idx_list = np.array([f_map[int(fi)] for fi in t2_frames], dtype=int)
            for meth, (px, py, pd_) in traj_p.items():
                if meth == "Spec2Track":
                    t2_vals[meth][0][t2_mask] = pd.to_numeric(t2_df.loc[t2_mask, "spec_pupil_x_px"], errors="coerce").to_numpy(float)
                    t2_vals[meth][1][t2_mask] = pd.to_numeric(t2_df.loc[t2_mask, "spec_pupil_y_px"], errors="coerce").to_numpy(float)
                    t2_vals[meth][2][t2_mask] = pd.to_numeric(t2_df.loc[t2_mask, "spec_pupil_diam_px"], errors="coerce").to_numpy(float)
                else:
                    t2_vals[meth][0][t2_mask] = px[idx_list]
                    t2_vals[meth][1][t2_mask] = py[idx_list]
                    t2_vals[meth][2][t2_mask] = pd_[idx_list]

    return sess_rows, t2_vals


# ---------------------------------------------------------------------------
# Main Pipeline & Sanity Assertions
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> int:
    ws = args.workspace_dir.expanduser().resolve()
    out_dir = (args.out_dir if args.out_dir is not None else ws / "benchmark_results" / "dlc_postproc").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Tier 2 consensus targets
    t2_configs = {
        "h_box": ("mouse_torso",),
        "open_field": ("mouse_torso",),
        "looming": ("mouse_torso", "mouse_head"),
        "predation": ("predator_torso", "predator_nose", "cricket"),
    }
    t2_loaded = {
        assay: _load_tier2_consensus_multipoint(ws, assay, lms)
        for assay, lms in t2_configs.items()
    }
    p_key, p_cx, p_cy, p_d, p_vis = _load_tier2_consensus_pupil(ws)

    # Run all audits
    hb_sess, hb_pre, hb_t2 = run_hbox(ws, t2_loaded["h_box"][0])
    of_sess, of_t2 = run_openfield(ws, t2_loaded["open_field"][0], bg_samples=args.bg_samples)
    lm_sess, lm_t2 = run_looming(ws, t2_loaded["looming"][0])
    pr_sess, pr_t2 = run_predation(ws, t2_loaded["predation"][0])
    pu_sess, pu_t2 = run_pupil(ws, p_key)

    all_sess = hb_sess + of_sess + lm_sess + pr_sess
    methods = ("Spec2Track", "DLC_L>=0.6", "DLC_L>=0.6_postproc", "DLC_raw", "DLC_raw_postproc")
    assays_order = ("H-Box", "Open Field", "Looming", "Predation (Predator)", "Predation (Cricket)")

    plaus_rows: List[Dict[str, Any]] = []
    for assay_name in assays_order:
        for meth in methods:
            sub = [r for r in all_sess if r["assay"] == assay_name and r["method"] == meth]
            agg = epp._agg_counts(sub)
            agg.update({"assay": assay_name, "target": sub[0]["target"], "method": meth})
            plaus_rows.append(agg)

    for meth in methods:
        sub = [r for r in all_sess if r["method"] == meth]
        agg = epp._agg_counts(sub)
        agg.update({"assay": "ALL_COMBINED", "target": "All targets", "method": meth})
        plaus_rows.append(agg)

    plaus_df = pd.DataFrame(plaus_rows)
    plaus_df.to_csv(out_dir / "dlc_postproc_plausibility_summary.csv", index=False)

    # Pre-intro phantom summary
    pre_total = int(sum(r["n_pre_frames"] for r in hb_pre))
    phantom_summary: Dict[str, Any] = {"total_pre_frames": pre_total}
    for meth in methods:
        cnt = int(sum(r[meth] for r in hb_pre))
        phantom_summary[meth] = {
            "phantom_n": cnt,
            "phantom_pct": round(100.0 * cnt / max(1, pre_total), 2),
        }

    # Tier 2 summary
    t2_rows: List[Dict[str, Any]] = []
    t2_assay_px = {"h_box": hb_t2, "open_field": of_t2, "looming": lm_t2, "predation": pr_t2}
    for assay, lms in t2_configs.items():
        merged, con_map, px_per_cm = t2_loaded[assay]
        px_map = t2_assay_px[assay]
        for lm in lms:
            cx, cy, n_con = con_map[lm]
            for meth in methods:
                px_x, px_y = px_map[(meth, lm)]
                m = emc._dist_metrics(px_x, px_y, cx, cy, px_per_cm, n_con)
                t2_rows.append({
                    "assay": assay,
                    "landmark": lm,
                    "unit": "cm",
                    "method": meth,
                    "n_items": int(len(merged)),
                    "n_ref_valid": m["n_ref_valid"],
                    "n_valid": m["n_valid"],
                    "coverage_pct": m["coverage_pct"],
                    "median_err": m.get("median_err_cm"),
                    "rmse": m.get("rmse_cm"),
                    "p95_err": m.get("p95_err_cm"),
                })

    # Pupil Tier 2
    for meth in methods:
        px, py, pd_ = pu_t2[meth]
        blk, _, _ = _score_pupil_block(px, py, pd_, p_cx, p_cy, p_d, p_vis)
        dm = blk.get("diam_px", {})
        vm = blk.get("visibility", {})
        vis_rec = vm.get("visible_recall")
        blk_rec = vm.get("blink_recall")
        acc_val = vm.get("accuracy")
        t2_rows.append({
            "assay": "pupil",
            "landmark": "pupil_diam",
            "unit": "px",
            "method": meth,
            "n_items": int(len(p_key)),
            "n_ref_valid": int(p_vis.sum()),
            "n_valid": dm.get("n_valid", 0),
            "coverage_pct": round(100.0 * float(vis_rec), 2) if vis_rec is not None else None,
            "median_err": dm.get("median_abs_err_px"),
            "rmse": dm.get("rmse_px"),
            "p95_err": dm.get("p95_abs_err_px"),
            "vis_acc_pct": round(100.0 * float(acc_val), 2) if acc_val is not None else None,
            "blink_recall_pct": round(100.0 * float(blk_rec), 2) if blk_rec is not None else None,
        })

    t2_df_out = pd.DataFrame(t2_rows)
    t2_df_out.to_csv(out_dir / "dlc_postproc_tier2_summary.csv", index=False)

    # Pupil full-session summary
    pu_df = pd.DataFrame(pu_sess)
    pu_sum_rows: List[Dict[str, Any]] = []
    for meth in methods:
        sub_all = pu_df[pu_df["method"] == meth]
        sub_le = sub_all[sub_all["eye"] == "LE"]
        sub_re = sub_all[sub_all["eye"] == "RE"]
        n_tot = int(sub_all["n_frames"].sum())
        n_val = int(sub_all["n_valid"].sum())
        pu_sum_rows.append({
            "method": meth,
            "n_sessions": int(len(sub_all)),
            "n_frames": n_tot,
            "overall_valid_pct": round(100.0 * n_val / max(1, n_tot), 2),
            "le_median_valid_pct": round(float(sub_le["valid_pct"].median()), 2),
            "re_median_valid_pct": round(float(sub_re["valid_pct"].median()), 2),
            "pupil_3_valid_pct": round(float(sub_all[sub_all["session"] == "pupil_3"]["valid_pct"].iloc[0]), 2),
            "median_jumps_gt_10px_per_10k": round(float(sub_all["jumps_gt_10px_per_10k"].median()), 2),
        })
    pu_sum_df = pd.DataFrame(pu_sum_rows)
    pu_sum_df.to_csv(out_dir / "dlc_postproc_pupil_summary.csv", index=False)

    # Sanity assertions against existing benchmarks
    ref_plaus = pd.read_csv(ws / "benchmark_results" / "physical_plausibility" / "physical_plausibility_summary.csv")
    ref_comb = ref_plaus[(ref_plaus["assay"] == "ALL_COMBINED") & (ref_plaus["method"] == "DLC_L>=0.6")].iloc[0]
    new_comb = plaus_df[(plaus_df["assay"] == "ALL_COMBINED") & (plaus_df["method"] == "DLC_L>=0.6")].iloc[0]

    assert int(new_comb["n_total"]) == int(ref_comb["n_total"]) == 2616022, (
        f"n_total mismatch: {new_comb['n_total']} vs {ref_comb['n_total']}"
    )
    assert int(new_comb["out_gt_1p5cm_n"]) == int(ref_comb["out_gt_1p5cm_n"]) == 1657, (
        f"OOB mismatch: {new_comb['out_gt_1p5cm_n']} vs {ref_comb['out_gt_1p5cm_n']}"
    )
    assert int(new_comb["jumps_gt_10cm_n"]) == int(ref_comb["jumps_gt_10cm_n"]) == 220, (
        f"Jumps mismatch: {new_comb['jumps_gt_10cm_n']} vs {ref_comb['jumps_gt_10cm_n']}"
    )
    assert abs(float(new_comb["missing_pct"]) - float(ref_comb["missing_pct"])) < 0.01, (
        f"Missing % mismatch: {new_comb['missing_pct']} vs {ref_comb['missing_pct']}"
    )
    assert int(phantom_summary["DLC_L>=0.6"]["phantom_n"]) == 1302, (
        f"Pre-intro phantom mismatch: {phantom_summary['DLC_L>=0.6']['phantom_n']} vs 1302"
    )

    ref_t2 = pd.read_csv(ws / "benchmark_results" / "multirater_consensus" / "tier2_multirater_table.csv")
    for _, rref in ref_t2.iterrows():
        a_ref, lm_ref = rref["assay"], rref["landmark"]
        sub_new = t2_df_out[(t2_df_out["assay"] == a_ref) & (t2_df_out["landmark"] == lm_ref) & (t2_df_out["method"] == "DLC_L>=0.6")]
        assert len(sub_new) == 1, f"Missing Tier 2 check row for {a_ref}/{lm_ref}"
        rn = sub_new.iloc[0]
        assert abs(float(rn["coverage_pct"]) - float(rref["dlc_cov_pct"])) < 0.5, (
            f"Tier 2 cov mismatch {a_ref}/{lm_ref}: {rn['coverage_pct']} vs {rref['dlc_cov_pct']}"
        )
        assert abs(float(rn["rmse"]) - float(rref["dlc_rmse_vs_con"])) < 0.05, (
            f"Tier 2 RMSE mismatch {a_ref}/{lm_ref}: {rn['rmse']} vs {rref['dlc_rmse_vs_con']}"
        )

    payload = {
        "postproc_params": {
            "max_out_cm": 1.5,
            "median_window_frames": 5,
            "max_interp_gap_frames": 5,
        },
        "plausibility_summary": plaus_rows,
        "hbox_pre_intro_phantoms": phantom_summary,
        "tier2_summary": t2_rows,
        "pupil_full_session_summary": pu_sum_rows,
        "pupil_per_session": pu_sess,
    }
    (out_dir / "dlc_postproc_summary.json").write_text(
        json.dumps(epp._sanitize_json(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== SANITY CHECKS PASSED ===")
    print("\n=== SPATIAL PLAUSIBILITY SUMMARY ===")
    print(
        plaus_df[
            ["assay", "method", "n_valid", "missing_pct", "out_gt_1p5cm_n", "jumps_gt_10cm_n", "direct_rf_teleports_n", "viol_frames_n"]
        ].to_string(index=False)
    )
    print("\n=== H-BOX PRE-INTRO PHANTOMS (3,129 frames) ===")
    print(json.dumps(phantom_summary, indent=2))
    print("\n=== TIER 2 CONSENSUS SUMMARY ===")
    print(
        t2_df_out[
            ["assay", "landmark", "unit", "method", "coverage_pct", "median_err", "rmse", "p95_err"]
        ].to_string(index=False)
    )
    print("\n=== PUPIL FULL-SESSION SUMMARY ===")
    print(pu_sum_df.to_string(index=False))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Post-Hoc Filtered DeepLabCut Baseline Control")
    ap.add_argument("--workspace-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--bg-samples", type=int, default=250)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_pipeline(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
