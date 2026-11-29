#!/usr/bin/env python3
"""
Unified Four-Way Benchmark Evaluation:
Spec2Track vs. Custom DLC vs. SuperAnimal-TopViewMouse vs. SAM 2.1
====================================================================

Evaluates all 9 Looming sessions (20,436 frames) and 10 Predation sessions
(5 mouse + 5 dunnart, 4,104 pre-capture frames) through the exact same
3D camera calibration models (`track_looming.py`, `track_predation_mouse.py`,
`track_predation_dunnart.py`):

1. **Tier 2 Accuracy vs. Blinded Human Rater 1** (plus optional `--looming-rater2`
   and `--predation-rater2` for dual-rater noise floor once Rater 2 finishes).
2. **Full-Session Physical & Contextual Plausibility** (exact same criteria and
   `L in {0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95}` Pareto sweep as
   `eval_physical_plausibility.py`).
3. **Downstream Biological Endpoints** (`compute_looming_endpoints` and
   `compute_predation_epochs_and_endpoints`).
4. **Same-Machine / Cluster Throughput & Effort Summary** (Spec2Track CPU-only vs.
   Custom DLC vs. SuperAnimal B300 GPU vs. SAM 2.1 B300 GPU).
5. **Publication Figures** (`foundation_models_comparison_overview.png` and
   `foundation_models_visual_examples.png`).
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

from eval_vs_dlc import load_pose_csv, safe_pearson, wrap_180  # noqa: E402
from eval_looming import _compute_px_per_cm, compute_looming_endpoints, _cohen_kappa_and_f1  # noqa: E402
from eval_predation import parse_capture_frame, compute_predation_epochs_and_endpoints  # noqa: E402
from eval_physical_plausibility import dist_outside_rect, compute_trajectory_violations  # noqa: E402


THRESHOLDS = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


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


def _unproj_safe(mod: Any, cal_params: np.ndarray, px_x: np.ndarray, px_y: np.ndarray, z_val: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(px_x)
    ox = np.full(n, np.nan, dtype=float)
    oy = np.full(n, np.nan, dtype=float)
    v = np.isfinite(px_x) & np.isfinite(px_y)
    if v.any():
        wxy = mod.unproject_img_to_world(np.column_stack([px_x[v], px_y[v]]), cal_params, z_plane=z_val)
        ox[v] = wxy[:, 0]
        oy[v] = wxy[:, 1]
    return ox, oy


def _proj_safe(mod: Any, cal_params: np.ndarray, wx: np.ndarray, wy: np.ndarray, z_val: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(wx)
    ox = np.full(n, np.nan, dtype=float)
    oy = np.full(n, np.nan, dtype=float)
    v = np.isfinite(wx) & np.isfinite(wy)
    if v.any():
        pxy = mod.project_world_to_img(np.column_stack([wx[v], wy[v]]), cal_params, z_plane=z_val)
        ox[v] = pxy[:, 0]
        oy[v] = pxy[:, 1]
    return ox, oy


# ---------------------------------------------------------------------------
# Data Loading & Harmonization (All 19 Sessions)
# ---------------------------------------------------------------------------

def _sa_kp(df: pd.DataFrame, bp: str, thr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = pd.to_numeric(df[f"{bp}_x"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df[f"{bp}_y"], errors="coerce").to_numpy(float)
    lk = pd.to_numeric(df[f"{bp}_likelihood"], errors="coerce").to_numpy(float)
    # DLC 3 TopDown emits (-1.0, -1.0, -1.0) as a missing-detection sentinel
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y >= 0.0) & (lk >= max(0.0, thr))
    return np.where(ok, x, np.nan), np.where(ok, y, np.nan), lk


def _sa_ear_mid(df: pd.DataFrame, thr: float) -> Tuple[np.ndarray, np.ndarray]:
    lx, ly, _ = _sa_kp(df, "left_ear", thr)
    rx, ry, _ = _sa_kp(df, "right_ear", thr)
    hx, hy, _ = _sa_kp(df, "head_midpoint", thr)
    both = np.isfinite(lx) & np.isfinite(rx)
    mx = np.where(both, 0.5 * (lx + rx), hx)
    my = np.where(both, 0.5 * (ly + ry), hy)
    return mx, my


def load_all_sessions(ws: Path, fdir: Path) -> Dict[str, Dict[str, Any]]:
    tl = _load_mod("s2t_eval_loom", SPEC_ROOT / "assays/mice/looming/track_looming.py")
    pm = _load_mod("s2t_eval_pm", SPEC_ROOT / "assays/mice/predation/track_predation_mouse.py")
    pd_mod = _load_mod("s2t_eval_pd", SPEC_ROOT / "assays/dunnart/predation/track_predation_dunnart.py")

    sessions: Dict[str, Dict[str, Any]] = {}

    # 1. Looming (9 sessions)
    loom_dir = ws / "looming"
    for folder in sorted([d for d in loom_dir.glob("looming_*") if d.is_dir()], key=_folder_sort_key):
        sess = folder.name
        raw_mp4 = sorted(
            p for p in folder.glob("*.mp4")
            if not p.name.startswith("._") and not p.name.startswith("Trim_") and not p.name.endswith("_tracked.mp4")
        )[0]
        stem = raw_mp4.stem
        spec_csv = folder / f"{stem}_tracked.csv"
        dlc_csv = sorted(
            p for p in (list(folder.glob(f"{stem}DLC*.csv")) + list(folder.glob(f"{stem}DeepCut*.csv")))
            if not p.name.startswith("._")
        )[0]
        sa_csv = fdir / "superanimal" / "looming" / sess / f"{sess}_superanimal.csv"
        sam_csv = fdir / "sam2" / "looming" / sess / f"{sess}_sam2.csv"

        bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi = tl.extract_background_and_mirror(raw_mp4)
        cal = tl.calibrate_arena(bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi)
        px_per_cm = _compute_px_per_cm(tl, cal.params, tl.MOUSE_Z_CM)

        spec_df = pd.read_csv(spec_csv)
        frames = spec_df["frame"].to_numpy(int)
        n = len(frames)
        t_s = pd.to_numeric(spec_df["time_s"], errors="coerce").to_numpy(float)
        stim = spec_df["stimulus"].astype(str).to_numpy()
        stim_on = np.where(stim == "ON")[0]
        t_rel_stim = t_s - float(t_s[stim_on[0]])

        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        row_map = {int(f): i for i, f in enumerate(dlc_frames)}
        d_sel = np.array([row_map[int(fi)] for fi in frames], dtype=int)

        sa_df = pd.read_csv(sa_csv).set_index("frame").loc[frames].reset_index()
        sam_df = pd.read_csv(sam_csv)
        sam_df = sam_df[sam_df["obj_id"] == 1].set_index("frame").loc[frames].reset_index()

        # Spec2Track arrays
        sp_wx = pd.to_numeric(spec_df["x_cm"], errors="coerce").to_numpy(float)
        sp_wy = pd.to_numeric(spec_df["y_cm"], errors="coerce").to_numpy(float)
        sp_hd = pd.to_numeric(spec_df["heading_deg"], errors="coerce").to_numpy(float)
        sp_px_x, sp_px_y = _proj_safe(tl, cal.params, sp_wx, sp_wy, tl.MOUSE_Z_CM)
        sp_hdx = sp_wx + 3.5 * np.cos(np.deg2rad(sp_hd))
        sp_hdy = sp_wy + 3.5 * np.sin(np.deg2rad(sp_hd))
        sp_hd_px_x, sp_hd_px_y = _proj_safe(tl, cal.params, sp_hdx, sp_hdy, tl.MOUSE_Z_CM)

        sessions[sess] = {
            "assay": "looming",
            "species": "mouse",
            "session": sess,
            "folder": folder,
            "video_path": raw_mp4,
            "mod": tl,
            "cal": cal,
            "z_pred": float(tl.MOUSE_Z_CM),
            "px_per_cm": float(px_per_cm),
            "fps": float(fps_full),
            "frames": frames,
            "n": n,
            "t_rel_stim": t_rel_stim,
            "shelter_xy": (float(cal.shelter_x_cm), float(cal.shelter_y_cm)),
            "shelter_r_cm": float(cal.shelter_r_cm),
            "spec_df": spec_df,
            "dlc_parts": parts,
            "dlc_sel": d_sel,
            "sa_df": sa_df,
            "sam_df": sam_df,
            "spec_world": {"torso": (sp_wx, sp_wy), "heading": sp_hd},
            "spec_px": {"mouse_torso": (sp_px_x, sp_px_y), "mouse_head": (sp_hd_px_x, sp_hd_px_y)},
        }

    # 2. Predation (10 sessions)
    pred_dir = ws / "predation"
    for folder in sorted([d for d in pred_dir.glob("predation_*") if d.is_dir()], key=_folder_sort_key):
        sess = folder.name
        species = "dunnart" if "dunnart" in sess else "mouse"
        mod = pd_mod if species == "dunnart" else pm
        z_pred = float(getattr(mod, "DUNNART_Z_CM", getattr(mod, "MOUSE_Z_CM", 1.5)))
        z_crick = float(getattr(mod, "CRICKET_Z_CM", 0.0))

        raw_mp4 = sorted(
            p for p in folder.glob("*.mp4")
            if not p.name.startswith("._") and not p.name.endswith("_tracked.mp4")
        )[0]
        stem = raw_mp4.stem
        spec_csv = folder / f"{stem}_tracked.csv"
        dlc_csv = sorted(p for p in folder.glob("*DeepCut*.csv") if not p.name.startswith("._"))[0]
        cap_frame = parse_capture_frame(folder / "capture_frame.txt")

        sa_csv = fdir / "superanimal" / "predation" / sess / f"{sess}_superanimal.csv"
        sam_csv = fdir / "sam2" / "predation" / sess / f"{sess}_sam2.csv"

        bg_p95, occ_mask, w, h, fps, n_frames = mod.extract_background_and_occupancy(raw_mp4)
        cal = mod.calibrate_arena(bg_p95, occ_mask, w, h, fps, n_frames)

        spec_df = pd.read_csv(spec_csv)
        spec_pre = spec_df[(spec_df["frame"].to_numpy(int) >= 0) & (spec_df["frame"].to_numpy(int) <= cap_frame)].reset_index(drop=True)
        frames = spec_pre["frame"].to_numpy(int)
        n = len(frames)

        _, dlc_frames, parts = load_pose_csv(dlc_csv)
        row_map = {int(f): i for i, f in enumerate(dlc_frames)}
        d_sel = np.array([row_map[int(fi)] for fi in frames], dtype=int)

        sa_df = pd.read_csv(sa_csv).set_index("frame").loc[frames].reset_index()
        sam_raw = pd.read_csv(sam_csv)
        sam_pred = sam_raw[sam_raw["obj_id"] == 1].set_index("frame").loc[frames].reset_index()
        sam_crick = sam_raw[sam_raw["obj_id"] == 2].set_index("frame").loc[frames].reset_index()

        p_prefix = "dunnart" if species == "dunnart" else "mouse"
        st_p = spec_pre[f"{p_prefix}_tracking_state"].astype(str)
        p_bad = st_p.isin(["not_present", "absent"])
        sp_tx = np.where(p_bad, np.nan, pd.to_numeric(spec_pre[f"{p_prefix}_x_cm"], errors="coerce").to_numpy(float))
        sp_ty = np.where(p_bad, np.nan, pd.to_numeric(spec_pre[f"{p_prefix}_y_cm"], errors="coerce").to_numpy(float))
        sp_nx = np.where(p_bad, np.nan, pd.to_numeric(spec_pre[f"{p_prefix}_nose_x_cm"], errors="coerce").to_numpy(float))
        sp_ny = np.where(p_bad, np.nan, pd.to_numeric(spec_pre[f"{p_prefix}_nose_y_cm"], errors="coerce").to_numpy(float))
        sp_hx = 0.5 * (sp_tx + sp_nx)
        sp_hy = 0.5 * (sp_ty + sp_ny)
        sp_hd = pd.to_numeric(spec_pre[f"{p_prefix}_heading_deg"], errors="coerce").to_numpy(float)

        st_c = spec_pre["cricket_tracking_state"].astype(str)
        cx_all = pd.to_numeric(spec_pre["cricket_x_cm"], errors="coerce").to_numpy(float)
        cy_all = pd.to_numeric(spec_pre["cricket_y_cm"], errors="coerce").to_numpy(float)
        sp_cx = np.where(st_c != "not_present", cx_all, np.nan)
        sp_cy = np.where(st_c != "not_present", cy_all, np.nan)

        sp_tpx_x, sp_tpx_y = _proj_safe(mod, cal.params, sp_tx, sp_ty, z_pred)
        sp_npx_x, sp_npx_y = _proj_safe(mod, cal.params, sp_nx, sp_ny, z_pred)
        sp_cpx_x, sp_cpx_y = _proj_safe(mod, cal.params, sp_cx, sp_cy, z_crick)

        sessions[sess] = {
            "assay": "predation",
            "species": species,
            "session": sess,
            "folder": folder,
            "video_path": raw_mp4,
            "mod": mod,
            "cal": cal,
            "z_pred": z_pred,
            "z_crick": z_crick,
            "px_per_cm": float(cal.px_per_cm),
            "fps": float(fps),
            "capture_frame": int(cap_frame),
            "frames": frames,
            "n": n,
            "spec_df": spec_pre,
            "dlc_parts": parts,
            "dlc_sel": d_sel,
            "sa_df": sa_df,
            "sam_pred": sam_pred,
            "sam_crick": sam_crick,
            "spec_world": {
                "predator_torso": (sp_tx, sp_ty),
                "predator_head": (sp_hx, sp_hy),
                "predator_nose": (sp_nx, sp_ny),
                "heading": sp_hd,
                "cricket": (sp_cx, sp_cy),
            },
            "spec_px": {
                "predator_torso": (sp_tpx_x, sp_tpx_y),
                "predator_nose": (sp_npx_x, sp_npx_y),
                "cricket": (sp_cpx_x, sp_cpx_y),
            },
        }

    return sessions


def extract_method_arrays(s: Dict[str, Any], method: str, thr: float = 0.0) -> Dict[str, Any]:
    """
    Return standardized pixel & world arrays for a given session and method:
      method in {'Spec2Track', 'DLC', 'SuperAnimal_mc', 'SuperAnimal_et', 'SAM2'}
    """
    mod = s["mod"]
    cal = s["cal"]
    assay = s["assay"]

    if assay == "looming":
        z_p = s["z_pred"]
        if method == "Spec2Track":
            tx, ty = s["spec_world"]["torso"]
            tpx, tpy = s["spec_px"]["mouse_torso"]
            hpx, hpy = s["spec_px"]["mouse_head"]
            return {
                "torso_cm": (tx, ty),
                "heading_deg": s["spec_world"]["heading"],
                "torso_px": (tpx, tpy),
                "head_px": (hpx, hpy),
            }
        elif method == "DLC":
            parts = s["dlc_parts"]
            sel = s["dlc_sel"]
            def _dlc_kp(bp):
                bdf = parts[bp]
                x = bdf["x"].to_numpy(float)[sel]
                y = bdf["y"].to_numpy(float)[sel]
                lk = bdf["likelihood"].to_numpy(float)[sel]
                ok = np.isfinite(x) & np.isfinite(y) & (lk >= thr)
                return np.where(ok, x, np.nan), np.where(ok, y, np.nan)
            tx_px, ty_px = _dlc_kp("objectA")
            rx_px, ry_px = _dlc_kp("bodypart2")
            lx_px, ly_px = _dlc_kp("bodypart3")
            tbx_px, tby_px = _dlc_kp("bodypart4")
            hx_px = 0.5 * (rx_px + lx_px)
            hy_px = 0.5 * (ry_px + ly_px)
            tx, ty = _unproj_safe(mod, cal.params, tx_px, ty_px, z_p)
            hx, hy = _unproj_safe(mod, cal.params, hx_px, hy_px, z_p)
            tbx, tby = _unproj_safe(mod, cal.params, tbx_px, tby_px, z_p)
            hd = np.where(np.isfinite(hx) & np.isfinite(tbx), wrap_180(np.degrees(np.arctan2(hy - tby, hx - tbx))), np.nan)
            return {"torso_cm": (tx, ty), "heading_deg": hd, "torso_px": (tx_px, ty_px), "head_px": (hx_px, hy_px)}
        elif method in ("SuperAnimal_mc", "SuperAnimal_et"):
            df = s["sa_df"]
            hx_px, hy_px = _sa_ear_mid(df, thr)
            tbx_px, tby_px, _ = _sa_kp(df, "tail_base", thr)
            if method == "SuperAnimal_mc":
                tx_px, ty_px, _ = _sa_kp(df, "mouse_center", thr)
            else:
                tx_px = 0.5 * (hx_px + tbx_px)
                ty_px = 0.5 * (hy_px + tby_px)
            tx, ty = _unproj_safe(mod, cal.params, tx_px, ty_px, z_p)
            hx, hy = _unproj_safe(mod, cal.params, hx_px, hy_px, z_p)
            tbx, tby = _unproj_safe(mod, cal.params, tbx_px, tby_px, z_p)
            hd = np.where(np.isfinite(hx) & np.isfinite(tbx), wrap_180(np.degrees(np.arctan2(hy - tby, hx - tbx))), np.nan)
            return {"torso_cm": (tx, ty), "heading_deg": hd, "torso_px": (tx_px, ty_px), "head_px": (hx_px, hy_px)}
        elif method == "SAM2":
            df = s["sam_df"]
            tx_px = pd.to_numeric(df["centroid_u_px"], errors="coerce").to_numpy(float)
            ty_px = pd.to_numeric(df["centroid_v_px"], errors="coerce").to_numpy(float)
            area = pd.to_numeric(df["mask_area_px"], errors="coerce").to_numpy(float)
            ok = (area > 0) & np.isfinite(tx_px) & np.isfinite(ty_px)
            tx_px = np.where(ok, tx_px, np.nan)
            ty_px = np.where(ok, ty_px, np.nan)
            tx, ty = _unproj_safe(mod, cal.params, tx_px, ty_px, z_p)
            nan_a = np.full(s["n"], np.nan, dtype=float)
            return {"torso_cm": (tx, ty), "heading_deg": nan_a, "torso_px": (tx_px, ty_px), "head_px": (nan_a, nan_a)}

    else:
        z_p, z_c = s["z_pred"], s["z_crick"]
        nan_a = np.full(s["n"], np.nan, dtype=float)
        if method == "Spec2Track":
            return {
                "predator_torso_cm": s["spec_world"]["predator_torso"],
                "predator_head_cm": s["spec_world"]["predator_head"],
                "predator_nose_cm": s["spec_world"]["predator_nose"],
                "heading_deg": s["spec_world"]["heading"],
                "cricket_cm": s["spec_world"]["cricket"],
                "predator_torso_px": s["spec_px"]["predator_torso"],
                "predator_nose_px": s["spec_px"]["predator_nose"],
                "cricket_px": s["spec_px"]["cricket"],
            }
        elif method == "DLC":
            parts = s["dlc_parts"]
            sel = s["dlc_sel"]
            def _dlc_kp(bp):
                bdf = parts[bp]
                x = bdf["x"].to_numpy(float)[sel]
                y = bdf["y"].to_numpy(float)[sel]
                lk = bdf["likelihood"].to_numpy(float)[sel]
                ok = np.isfinite(x) & np.isfinite(y) & (lk >= thr)
                return np.where(ok, x, np.nan), np.where(ok, y, np.nan)
            lex, ley = _dlc_kp("l_ear")
            rex, rey = _dlc_kp("r_ear")
            nx, ny = _dlc_kp("nose")
            tbx, tby = _dlc_kp("tail_base")
            ckx, cky = _dlc_kp("cricket")
            emx, emy = 0.5 * (lex + rex), 0.5 * (ley + rey)
            tx_px, ty_px = 0.5 * (emx + tbx), 0.5 * (emy + tby)
            hx, hy = _unproj_safe(mod, cal.params, emx, emy, z_p)
            nwx, nwy = _unproj_safe(mod, cal.params, nx, ny, z_p)
            twx, twy = _unproj_safe(mod, cal.params, tx_px, ty_px, z_p)
            cwx, cwy = _unproj_safe(mod, cal.params, ckx, cky, z_c)
            hd = np.where(np.isfinite(hx) & np.isfinite(nwx), np.degrees(np.arctan2(nwy - hy, nwx - hx)), np.nan)
            return {
                "predator_torso_cm": (twx, twy),
                "predator_head_cm": (hx, hy),
                "predator_nose_cm": (nwx, nwy),
                "heading_deg": hd,
                "cricket_cm": (cwx, cwy),
                "predator_torso_px": (tx_px, ty_px),
                "predator_nose_px": (nx, ny),
                "cricket_px": (ckx, cky),
            }
        elif method in ("SuperAnimal_mc", "SuperAnimal_et"):
            df = s["sa_df"]
            emx, emy = _sa_ear_mid(df, thr)
            nx, ny, _ = _sa_kp(df, "nose", thr)
            tbx, tby, _ = _sa_kp(df, "tail_base", thr)
            if method == "SuperAnimal_mc":
                tx_px, ty_px, _ = _sa_kp(df, "mouse_center", thr)
            else:
                tx_px, ty_px = 0.5 * (emx + tbx), 0.5 * (emy + tby)
            hx, hy = _unproj_safe(mod, cal.params, emx, emy, z_p)
            nwx, nwy = _unproj_safe(mod, cal.params, nx, ny, z_p)
            twx, twy = _unproj_safe(mod, cal.params, tx_px, ty_px, z_p)
            hd = np.where(np.isfinite(hx) & np.isfinite(nwx), np.degrees(np.arctan2(nwy - hy, nwx - hx)), np.nan)
            return {
                "predator_torso_cm": (twx, twy),
                "predator_head_cm": (hx, hy),
                "predator_nose_cm": (nwx, nwy),
                "heading_deg": hd,
                "cricket_cm": (nan_a, nan_a),
                "predator_torso_px": (tx_px, ty_px),
                "predator_nose_px": (nx, ny),
                "cricket_px": (nan_a, nan_a),
            }
        elif method == "SAM2":
            dfp = s["sam_pred"]
            dfc = s["sam_crick"]
            px_u = np.where(dfp["mask_area_px"].to_numpy(float) > 0, pd.to_numeric(dfp["centroid_u_px"], errors="coerce").to_numpy(float), np.nan)
            px_v = np.where(dfp["mask_area_px"].to_numpy(float) > 0, pd.to_numeric(dfp["centroid_v_px"], errors="coerce").to_numpy(float), np.nan)
            cx_u = np.where(dfc["mask_area_px"].to_numpy(float) > 0, pd.to_numeric(dfc["centroid_u_px"], errors="coerce").to_numpy(float), np.nan)
            cx_v = np.where(dfc["mask_area_px"].to_numpy(float) > 0, pd.to_numeric(dfc["centroid_v_px"], errors="coerce").to_numpy(float), np.nan)
            twx, twy = _unproj_safe(mod, cal.params, px_u, px_v, z_p)
            cwx, cwy = _unproj_safe(mod, cal.params, cx_u, cx_v, z_c)
            return {
                "predator_torso_cm": (twx, twy),
                "predator_head_cm": (nan_a, nan_a),
                "predator_nose_cm": (nan_a, nan_a),
                "heading_deg": nan_a,
                "cricket_cm": (cwx, cwy),
                "predator_torso_px": (px_u, px_v),
                "predator_nose_px": (nan_a, nan_a),
                "cricket_px": (cx_u, cx_v),
            }

    raise ValueError(f"Unknown assay/method: {assay}/{method}")


# ---------------------------------------------------------------------------
# 1. Tier 2 Evaluation vs Blinded Human Rater 1 (+ optional Rater 2)
# ---------------------------------------------------------------------------

def _score_point_errors(px: np.ndarray, py: np.ndarray, hx: np.ndarray, hy: np.ndarray, px_per_cm: np.ndarray) -> Dict[str, Any]:
    hv = np.isfinite(hx) & np.isfinite(hy)
    pv = np.isfinite(px) & np.isfinite(py)
    valid = hv & pv & np.isfinite(px_per_cm) & (px_per_cm > 0)
    n_h = int(hv.sum())
    n_v = int(valid.sum())
    if n_v == 0:
        return {"n_human_valid": n_h, "n_valid": 0, "coverage_pct": 0.0}
    d_px = np.hypot(px[valid] - hx[valid], py[valid] - hy[valid])
    d_cm = d_px / px_per_cm[valid]
    return {
        "n_human_valid": n_h,
        "n_valid": n_v,
        "coverage_pct": round(100.0 * n_v / max(1, n_h), 2),
        "median_err_px": round(float(np.median(d_px)), 4),
        "mae_px": round(float(np.mean(d_px)), 4),
        "rmse_px": round(float(np.sqrt(np.mean(d_px ** 2))), 4),
        "p95_err_px": round(float(np.percentile(d_px, 95)), 4),
        "median_err_cm": round(float(np.median(d_cm)), 4),
        "mae_cm": round(float(np.mean(d_cm)), 4),
        "rmse_cm": round(float(np.sqrt(np.mean(d_cm ** 2))), 4),
        "p95_err_cm": round(float(np.percentile(d_cm, 95)), 4),
    }


def evaluate_tier2(
    ws: Path,
    sessions: Dict[str, Dict[str, Any]],
    looming_r2: Optional[Path] = None,
    predation_r2: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    summary_json: Dict[str, Any] = {}

    methods_spec = [
        ("Spec2Track", "Spec2Track", 0.0),
        ("DLC (raw)", "DLC", 0.0),
        ("DLC (L>=0.6)", "DLC", 0.6),
        ("SuperAnimal (raw)", "SuperAnimal_mc", 0.0),
        ("SuperAnimal (L>=0.1)", "SuperAnimal_mc", 0.1),
        ("SuperAnimal (L>=0.6)", "SuperAnimal_mc", 0.6),
        ("SuperAnimal ear-tail (L>=0.1)", "SuperAnimal_et", 0.1),
        ("SuperAnimal ear-tail (L>=0.6)", "SuperAnimal_et", 0.6),
        ("SAM 2.1 (1-click)", "SAM2", 0.0),
    ]

    # --- Looming Tier 2 ---
    loom_t2_dir = ws / "looming/benchmark_results/tier2_blinded"
    key_l = pd.read_csv(loom_t2_dir / "tier2_key_DO_NOT_OPEN.csv")
    r1_l = pd.read_csv(loom_t2_dir / "tier2_human_rater1.csv")
    m_l = key_l.merge(r1_l, on="item_id", how="inner")

    # Pre-cache method predictions per session
    cache_l: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sess_name, s in sessions.items():
        if s["assay"] != "looming":
            continue
        for label, mname, thr in methods_spec:
            cache_l[(sess_name, label)] = extract_method_arrays(s, mname, thr)

    px_cm_l = pd.to_numeric(m_l["px_per_cm"], errors="coerce").to_numpy(float)
    summary_json["looming"] = {}
    for lm in ("mouse_torso", "mouse_head"):
        lm_key = {"mouse_torso": "torso_px", "mouse_head": "head_px"}[lm]
        hx = pd.to_numeric(m_l[f"{lm}_x"], errors="coerce").to_numpy(float)
        hy = pd.to_numeric(m_l[f"{lm}_y"], errors="coerce").to_numpy(float)
        summary_json["looming"][lm] = {}
        for label, mname, thr in methods_spec:
            px = np.full(len(m_l), np.nan, dtype=float)
            py = np.full(len(m_l), np.nan, dtype=float)
            for i, row in m_l.iterrows():
                sess_name = str(row["video_folder"])
                f_idx = int(row["frame"])
                s = sessions[sess_name]
                pos = int(np.searchsorted(s["frames"], f_idx))
                arr = cache_l[(sess_name, label)][lm_key]
                px[i] = arr[0][pos]
                py[i] = arr[1][pos]
            st = _score_point_errors(px, py, hx, hy, px_cm_l)
            summary_json["looming"][lm][label] = st
            rows.append({"assay": "Looming", "cohort": "Mouse (n=72)", "landmark": lm, "method": label, **st})

    # Verify against existing tier2_accuracy_summary.json
    existing_l = json.loads((loom_t2_dir / "tier2_accuracy_summary.json").read_text())
    assert abs(summary_json["looming"]["mouse_torso"]["Spec2Track"]["rmse_cm"] - existing_l["landmarks"]["mouse_torso"]["spec2track_vs_human1"]["rmse_cm"]) <= 0.001
    assert abs(summary_json["looming"]["mouse_torso"]["DLC (L>=0.6)"]["rmse_cm"] - existing_l["landmarks"]["mouse_torso"]["dlc_vs_human1"]["rmse_cm"]) <= 0.001

    if looming_r2 is not None and looming_r2.is_file():
        r2_l = pd.read_csv(looming_r2)
        m12 = m_l.merge(r2_l, on="item_id", suffixes=("_r1", "_r2"))
        for lm in ("mouse_torso", "mouse_head"):
            st_nf = _score_point_errors(
                pd.to_numeric(m12[f"{lm}_x_r2"], errors="coerce").to_numpy(float),
                pd.to_numeric(m12[f"{lm}_y_r2"], errors="coerce").to_numpy(float),
                pd.to_numeric(m12[f"{lm}_x_r1"], errors="coerce").to_numpy(float),
                pd.to_numeric(m12[f"{lm}_y_r1"], errors="coerce").to_numpy(float),
                pd.to_numeric(m12["px_per_cm"], errors="coerce").to_numpy(float),
            )
            summary_json["looming"][lm]["Human1_vs_Human2"] = st_nf
            rows.append({"assay": "Looming", "cohort": "Mouse (n=72)", "landmark": lm, "method": "Human1 vs Human2", **st_nf})

    # --- Predation Tier 2 ---
    pred_t2_dir = ws / "predation/benchmark_results/tier2_blinded"
    key_p = pd.read_csv(pred_t2_dir / "tier2_key_DO_NOT_OPEN.csv")
    r1_p = pd.read_csv(pred_t2_dir / "tier2_human_rater1.csv")
    m_p = key_p.merge(r1_p, on="item_id", how="inner")

    cache_p: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sess_name, s in sessions.items():
        if s["assay"] != "predation":
            continue
        for label, mname, thr in methods_spec:
            cache_p[(sess_name, label)] = extract_method_arrays(s, mname, thr)

    px_cm_p = pd.to_numeric(m_p["px_per_cm"], errors="coerce").to_numpy(float)
    cohorts = [
        ("All (n=80)", np.ones(len(m_p), dtype=bool)),
        ("Mouse (n=40)", (m_p["species"].astype(str) == "mouse").to_numpy()),
        ("Dunnart (n=40)", (m_p["species"].astype(str) == "dunnart").to_numpy()),
    ]
    summary_json["predation"] = {}
    for c_label, c_mask in cohorts:
        summary_json["predation"][c_label] = {}
        for lm in ("predator_torso", "predator_nose", "cricket"):
            hx = pd.to_numeric(m_p[f"{lm}_x"], errors="coerce").to_numpy(float)
            hy = pd.to_numeric(m_p[f"{lm}_y"], errors="coerce").to_numpy(float)
            summary_json["predation"][c_label][lm] = {}
            for label, mname, thr in methods_spec:
                px = np.full(len(m_p), np.nan, dtype=float)
                py = np.full(len(m_p), np.nan, dtype=float)
                for i, row in m_p.iterrows():
                    sess_name = str(row["video_folder"])
                    f_idx = int(row["frame"])
                    s = sessions[sess_name]
                    pos = int(np.searchsorted(s["frames"], f_idx))
                    arr = cache_p[(sess_name, label)][f"{lm}_px"]
                    px[i] = arr[0][pos]
                    py[i] = arr[1][pos]
                st = _score_point_errors(px[c_mask], py[c_mask], hx[c_mask], hy[c_mask], px_cm_p[c_mask])
                summary_json["predation"][c_label][lm][label] = st
                rows.append({"assay": "Predation", "cohort": c_label, "landmark": lm, "method": label, **st})

    existing_p = json.loads((pred_t2_dir / "tier2_accuracy_summary.json").read_text())
    assert abs(summary_json["predation"]["All (n=80)"]["predator_torso"]["Spec2Track"]["rmse_cm"] - existing_p["landmarks"]["predator_torso"]["spec2track_vs_human1"]["rmse_cm"]) <= 0.001
    assert abs(summary_json["predation"]["All (n=80)"]["cricket"]["Spec2Track"]["rmse_cm"] - existing_p["landmarks"]["cricket"]["spec2track_vs_human1"]["rmse_cm"]) <= 0.001
    assert abs(summary_json["predation"]["All (n=80)"]["predator_torso"]["DLC (L>=0.6)"]["rmse_cm"] - existing_p["landmarks"]["predator_torso"]["dlc_vs_human1"]["rmse_cm"]) <= 0.001

    if predation_r2 is not None and predation_r2.is_file():
        r2_p = pd.read_csv(predation_r2)
        m12 = m_p.merge(r2_p, on="item_id", suffixes=("_r1", "_r2"))
        for c_label, c_mask in cohorts:
            for lm in ("predator_torso", "predator_nose", "cricket"):
                st_nf = _score_point_errors(
                    pd.to_numeric(m12[f"{lm}_x_r2"], errors="coerce").to_numpy(float)[c_mask],
                    pd.to_numeric(m12[f"{lm}_y_r2"], errors="coerce").to_numpy(float)[c_mask],
                    pd.to_numeric(m12[f"{lm}_x_r1"], errors="coerce").to_numpy(float)[c_mask],
                    pd.to_numeric(m12[f"{lm}_y_r1"], errors="coerce").to_numpy(float)[c_mask],
                    pd.to_numeric(m12["px_per_cm"], errors="coerce").to_numpy(float)[c_mask],
                )
                summary_json["predation"][c_label][lm]["Human1_vs_Human2"] = st_nf
                rows.append({"assay": "Predation", "cohort": c_label, "landmark": lm, "method": "Human1 vs Human2", **st_nf})

    return pd.DataFrame(rows), summary_json


# ---------------------------------------------------------------------------
# 2. Physical & Contextual Plausibility + Pareto Sweep
# ---------------------------------------------------------------------------

def _agg_plausibility(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    nt = sum(r["n_total"] for r in rows)
    nv = sum(r["n_valid"] for r in rows)
    nc = sum(r["n_consec_norm"] for r in rows)
    out15 = sum(r["out_gt_1p5cm_n"] for r in rows)
    out3 = sum(r["out_gt_3cm_n"] for r in rows)
    out5 = sum(r["out_gt_5cm_n"] for r in rows)
    j5 = sum(r["jumps_gt_5cm_n"] for r in rows)
    j10 = sum(r["jumps_gt_10cm_n"] for r in rows)
    j20 = sum(r["jumps_gt_20cm_n"] for r in rows)
    sp150 = sum(r["any_gap_gt_150cms_n"] for r in rows)
    vf = sum(r["viol_frames_n"] for r in rows)
    return {
        "n_sessions": len(rows),
        "n_total": int(nt),
        "n_valid": int(nv),
        "missing_pct": round(100.0 * (nt - nv) / max(1, nt), 3),
        "n_consec_norm": int(nc),
        "out_gt_1p5cm_n": int(out15),
        "out_gt_1p5cm_pct": round(100.0 * out15 / max(1, nv), 4),
        "out_gt_3cm_n": int(out3),
        "out_gt_5cm_n": int(out5),
        "max_out_cm": round(max(r["max_out_cm"] for r in rows), 2),
        "jumps_gt_5cm_n": int(j5),
        "jumps_gt_10cm_n": int(j10),
        "jumps_gt_20cm_n": int(j20),
        "jumps_gt_10cm_per_10k": round(10000.0 * j10 / max(1, nc), 3),
        "max_jump_cm": round(max(r["max_jump_cm"] for r in rows), 2),
        "any_gap_gt_150cms_n": int(sp150),
        "max_implied_speed_cm_s": round(max(r["max_implied_speed_cm_s"] for r in rows), 1),
        "viol_frames_n": int(vf),
        "viol_frames_pct": round(100.0 * vf / max(1, nv), 4),
    }


def evaluate_plausibility(sessions: Dict[str, Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per_session: List[Dict[str, Any]] = []
    sweep_rows: List[Dict[str, Any]] = []

    d_loom = lambda x, y: dist_outside_rect(x, y, 60.0, 20.0)
    d_pred = lambda x, y: dist_outside_rect(x, y, 45.0, 38.0)

    # Fixed methods + confidence sweeps
    # Collect per-bucket rows
    def run_bucket(assay_label: str, sess_list: List[Dict[str, Any]], target_key: str, target_label: str, d_fn):
        for method_lbl, mname, thr in [
            ("Spec2Track", "Spec2Track", 0.0),
            ("DLC_raw", "DLC", 0.0),
            ("DLC_L>=0.6", "DLC", 0.6),
            ("SuperAnimal_raw", "SuperAnimal_mc", 0.0),
            ("SuperAnimal_L>=0.1", "SuperAnimal_mc", 0.1),
            ("SuperAnimal_L>=0.6", "SuperAnimal_mc", 0.6),
            ("SAM2.1_1click", "SAM2", 0.0),
        ]:
            if mname == "SuperAnimal_mc" and target_key == "cricket_cm":
                continue
            b_rows = []
            for s in sess_list:
                arr = extract_method_arrays(s, mname, thr)
                wx, wy = arr[target_key]
                st = compute_trajectory_violations(wx, wy, d_fn, s["fps"])
                st.update({
                    "assay": assay_label,
                    "target": target_label,
                    "session": s["session"],
                    "species": s["species"],
                    "method": method_lbl,
                    "threshold": None if method_lbl in ("Spec2Track", "SAM2.1_1click") else thr,
                })
                per_session.append(st)
                b_rows.append(st)

        # Sweeps for DLC and SuperAnimal
        for base_lbl, mname in [("DLC", "DLC"), ("SuperAnimal", "SuperAnimal_mc")]:
            if mname == "SuperAnimal_mc" and target_key == "cricket_cm":
                continue
            for thr in THRESHOLDS:
                t_rows = []
                for s in sess_list:
                    arr = extract_method_arrays(s, mname, thr)
                    wx, wy = arr[target_key]
                    st = compute_trajectory_violations(wx, wy, d_fn, s["fps"])
                    t_rows.append(st)
                agg = _agg_plausibility(t_rows)
                agg.update({"assay": assay_label, "target": target_label, "method": base_lbl, "threshold": thr})
                sweep_rows.append(agg)

    loom_sess = [s for s in sessions.values() if s["assay"] == "looming"]
    pred_mouse_sess = [s for s in sessions.values() if s["assay"] == "predation" and s["species"] == "mouse"]
    pred_dun_sess = [s for s in sessions.values() if s["assay"] == "predation" and s["species"] == "dunnart"]
    pred_all_sess = pred_dun_sess + pred_mouse_sess

    run_bucket("Looming", loom_sess, "torso_cm", "Mouse torso", d_loom)
    run_bucket("Predation (Mouse)", pred_mouse_sess, "predator_torso_cm", "Predator torso", d_pred)
    run_bucket("Predation (Dunnart)", pred_dun_sess, "predator_torso_cm", "Predator torso", d_pred)
    run_bucket("Predation (All Predators)", pred_all_sess, "predator_torso_cm", "Predator torso", d_pred)
    run_bucket("Predation (Cricket)", pred_all_sess, "cricket_cm", "Cricket", d_pred)

    ps_df = pd.DataFrame(per_session)
    sum_rows = []
    for (assay_lbl, tgt_lbl, m_lbl), grp in ps_df.groupby(["assay", "target", "method"], sort=False):
        agg = _agg_plausibility(grp.to_dict("records"))
        agg.update({"assay": assay_lbl, "target": tgt_lbl, "method": m_lbl})
        sum_rows.append(agg)
    return pd.DataFrame(sum_rows), pd.DataFrame(sweep_rows), ps_df


# ---------------------------------------------------------------------------
# 3. Downstream Biological Endpoints
# ---------------------------------------------------------------------------

def evaluate_endpoints(sessions: Dict[str, Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    out_json: Dict[str, Any] = {"looming": [], "predation": []}

    # --- Looming ---
    for s in [v for v in sessions.values() if v["assay"] == "looming"]:
        sp_arr = extract_method_arrays(s, "Spec2Track", 0.0)
        sp_df, sp_ep = compute_looming_endpoints(
            sp_arr["torso_cm"][0], sp_arr["torso_cm"][1], sp_arr["heading_deg"],
            s["t_rel_stim"], s["shelter_xy"], s["shelter_r_cm"], s["fps"], 40.0
        )
        sp_in_sh = sp_df["in_shelter"].to_numpy(bool)
        sp_zone = np.where(np.isfinite(sp_arr["torso_cm"][0]), np.where(sp_in_sh, "shelter", "open"), "untracked")

        for m_lbl, mname, thr in [
            ("Spec2Track", "Spec2Track", 0.0),
            ("DLC_raw", "DLC", 0.0),
            ("DLC_L>=0.6", "DLC", 0.6),
            ("SuperAnimal_raw", "SuperAnimal_mc", 0.0),
            ("SuperAnimal_L>=0.1", "SuperAnimal_mc", 0.1),
            ("SuperAnimal_L>=0.6", "SuperAnimal_mc", 0.6),
            ("SAM2.1_1click", "SAM2", 0.0),
        ]:
            arr = extract_method_arrays(s, mname, thr)
            ep_df, ep = compute_looming_endpoints(
                arr["torso_cm"][0], arr["torso_cm"][1], arr["heading_deg"],
                s["t_rel_stim"], s["shelter_xy"], s["shelter_r_cm"], s["fps"], 40.0
            )
            m_in_sh = ep_df["in_shelter"].to_numpy(bool)
            m_zone = np.where(np.isfinite(arr["torso_cm"][0]), np.where(m_in_sh, "shelter", "open"), "untracked")
            sh_acc, sh_f1, sh_kap = _cohen_kappa_and_f1(sp_zone, m_zone, ("open", "shelter"))

            rec = {
                "assay": "Looming",
                "session": s["session"],
                "species": "mouse",
                "method": m_lbl,
                "tracked_torso_pct": ep["tracked_torso_pct"],
                "tracked_heading_pct": ep["tracked_heading_pct"],
                "peak_escape_speed_cm_s": ep["peak_escape_speed_cm_s"],
                "reaction_time_s": ep["reaction_time_s"],
                "escaped_40cms": ep["escaped_40cms"],
                "shelter_entry_latency_s": ep["shelter_entry_latency_s"],
                "frac_in_shelter": ep["frac_in_shelter"],
                "shelter_acc_vs_spec": sh_acc,
                "shelter_f1_vs_spec": sh_f1,
                "shelter_kappa_vs_spec": sh_kap,
                "abs_err_peak_speed_vs_spec": abs(ep["peak_escape_speed_cm_s"] - sp_ep["peak_escape_speed_cm_s"]) if (np.isfinite(ep["peak_escape_speed_cm_s"]) and np.isfinite(sp_ep["peak_escape_speed_cm_s"])) else float("nan"),
                "abs_err_rt_vs_spec": abs(ep["reaction_time_s"] - sp_ep["reaction_time_s"]) if (np.isfinite(ep["reaction_time_s"]) and np.isfinite(sp_ep["reaction_time_s"])) else float("nan"),
                "abs_err_sh_lat_vs_spec": abs(ep["shelter_entry_latency_s"] - sp_ep["shelter_entry_latency_s"]) if (np.isfinite(ep["shelter_entry_latency_s"]) and np.isfinite(sp_ep["shelter_entry_latency_s"])) else float("nan"),
            }
            rows.append(rec)
            out_json["looming"].append(rec)

    # --- Predation ---
    for s in [v for v in sessions.values() if v["assay"] == "predation"]:
        sp_arr = extract_method_arrays(s, "Spec2Track", 0.0)
        sp_ep_df, sp_ep = compute_predation_epochs_and_endpoints(
            np.column_stack(sp_arr["predator_head_cm"]),
            sp_arr["heading_deg"],
            np.column_stack(sp_arr["cricket_cm"]),
            s["fps"],
            s["capture_frame"],
        )
        # Also torso-to-cricket distance in Spec2Track for fair comparison with silhouette-only SAM 2.1
        sp_t_dist = np.hypot(
            sp_arr["cricket_cm"][0] - sp_arr["predator_torso_cm"][0],
            sp_arr["cricket_cm"][1] - sp_arr["predator_torso_cm"][1],
        )

        for m_lbl, mname, thr in [
            ("Spec2Track", "Spec2Track", 0.0),
            ("DLC_raw", "DLC", 0.0),
            ("DLC_L>=0.6", "DLC", 0.6),
            ("SAM2.1_1click", "SAM2", 0.0),
        ]:
            arr = extract_method_arrays(s, mname, thr)
            if mname == "SAM2":
                # SAM2 has predator torso centroid (no head) + cricket centroid
                anchor = np.column_stack(arr["predator_torso_cm"])
                ref_dist = sp_t_dist
            else:
                anchor = np.column_stack(arr["predator_head_cm"])
                ref_dist = sp_ep_df["dist_cm"].to_numpy(float)

            ep_df, ep = compute_predation_epochs_and_endpoints(
                anchor,
                arr["heading_deg"],
                np.column_stack(arr["cricket_cm"]),
                s["fps"],
                s["capture_frame"],
            )
            m_dist = ep_df["dist_cm"].to_numpy(float)
            bv = np.isfinite(ref_dist) & np.isfinite(m_dist)
            dist_r = safe_pearson(ref_dist[bv], m_dist[bv]) if int(bv.sum()) >= 3 else float("nan")
            dist_mae = float(np.mean(np.abs(ref_dist[bv] - m_dist[bv]))) if int(bv.sum()) >= 1 else float("nan")

            ep_acc, ep_f1, ep_kap = _cohen_kappa_and_f1(
                sp_ep_df["epoch"].to_numpy(), ep_df["epoch"].to_numpy(), ("exploration", "approach", "contact")
            )
            rec = {
                "assay": "Predation",
                "session": s["session"],
                "species": s["species"],
                "method": m_lbl,
                "tracked_both_pct": ep["tracked_both_pct"],
                "frac_approach": ep["frac_approach"],
                "frac_contact": ep["frac_contact"],
                "dist_pearson_r_vs_spec": round(float(dist_r), 4) if np.isfinite(dist_r) else float("nan"),
                "dist_mae_cm_vs_spec": round(float(dist_mae), 4) if np.isfinite(dist_mae) else float("nan"),
                "epoch_acc_vs_spec": ep_acc,
                "epoch_f1_vs_spec": ep_f1,
                "epoch_kappa_vs_spec": ep_kap,
            }
            rows.append(rec)
            out_json["predation"].append(rec)

    return pd.DataFrame(rows), out_json


# ---------------------------------------------------------------------------
# 4. Throughput Summary
# ---------------------------------------------------------------------------

def evaluate_throughput(fdir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    # Spec2Track local CPU
    s2t_file = fdir / "spec2track_timing.json"
    if s2t_file.is_file():
        s2t_data = json.loads(s2t_file.read_text())
        for r in s2t_data["records"]:
            rows.append({
                "method": "Spec2Track",
                "hardware": s2t_data.get("hardware", "Apple M4 Max CPU"),
                "assay": r["assay"],
                "session": r["session"],
                "n_frames": int(r["n_frames"]),
                "wall_time_s": float(r["wall_time_s"]),
                "fps": float(r["fps"]),
                "manual_labels": 0,
                "per_video_clicks": 0,
            })

    # SuperAnimal Compute2 GPU
    for p in sorted((fdir / "superanimal").glob("*/*/*_timing.json")):
        t = json.loads(p.read_text())
        rows.append({
            "method": "SuperAnimal-TopViewMouse",
            "hardware": t.get("gpu_name", "GPU"),
            "assay": t["assay"],
            "session": t["session"],
            "n_frames": int(t["n_frames"]),
            "wall_time_s": float(t["wall_time_s"]),
            "fps": float(t["inference_fps"]),
            "manual_labels": 0,
            "per_video_clicks": 0,
        })

    # SAM 2.1 Compute2 GPU
    for p in sorted((fdir / "sam2").glob("*/*/*_timing.json")):
        t = json.loads(p.read_text())
        rows.append({
            "method": f"SAM 2.1 ({t.get('checkpoint', '').split('/')[-1]})",
            "hardware": t.get("gpu_name", "GPU"),
            "assay": t["assay"],
            "session": t["session"],
            "n_frames": int(t["n_eval_frames"]),
            "wall_time_s": float(t["total_s"]),
            "infer_only_s": float(t["sam2_infer_s"]),
            "fps": float(t["total_fps"]),
            "infer_only_fps": float(t["infer_fps"]),
            "manual_labels": 0,
            "per_video_clicks": int(t.get("n_prompt_clicks", 1)),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Publication Figures
# ---------------------------------------------------------------------------

def make_overview_figure(
    t2_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    plaus_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    tp_df: pd.DataFrame,
    out_png: Path,
) -> None:
    fig = plt.figure(figsize=(16.5, 11.0), dpi=170)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)

    colors = {
        "Spec2Track": "#1B9E77",
        "DLC (L>=0.6)": "#D95F02",
        "DLC (raw)": "#E78AC3",
        "SuperAnimal (L>=0.1)": "#7570B3",
        "SuperAnimal (L>=0.6)": "#54278F",
        "SuperAnimal (raw)": "#8DA0CB",
        "SAM 2.1 (1-click)": "#E6AB02",
    }

    # --- Panel A: Tier 2 Accuracy vs Blinded Human Rater 1 ---
    axA = fig.add_subplot(gs[0, 0])
    tasks = [
        ("Looming", "Mouse (n=72)", "mouse_torso", "Looming\nMouse Torso"),
        ("Predation", "Mouse (n=40)", "predator_torso", "Predation\nMouse Torso"),
        ("Predation", "Dunnart (n=40)", "predator_torso", "Predation\nDunnart Torso"),
        ("Predation", "All (n=80)", "cricket", "Predation\nCricket"),
    ]
    bar_methods = ["Spec2Track", "DLC (L>=0.6)", "SuperAnimal (L>=0.1)", "SAM 2.1 (1-click)"]
    x = np.arange(len(tasks))
    w = 0.19
    all_vals: List[float] = []
    bar_records = []
    for mi, m_lbl in enumerate(bar_methods):
        vals, covs = [], []
        for a, c, lm, _ in tasks:
            sub = t2_df[(t2_df["assay"] == a) & (t2_df["cohort"] == c) & (t2_df["landmark"] == lm) & (t2_df["method"] == m_lbl)]
            if len(sub) and pd.notna(sub.iloc[0].get("rmse_cm")):
                v = float(sub.iloc[0]["rmse_cm"])
                vals.append(v)
                covs.append(float(sub.iloc[0]["coverage_pct"]))
                all_vals.append(v)
            else:
                vals.append(np.nan)
                covs.append(0.0)
        bar_records.append((mi, m_lbl, vals, covs))

    non_outlier_hi = max([v for v in all_vals if v <= 20.0], default=10.0)
    cap_hi = max(10.5, non_outlier_hi * 1.18) if any(v > 25.0 for v in all_vals) else max(6.0, max(all_vals, default=5.0) * 1.22)
    for mi, m_lbl, vals, covs in bar_records:
        offs = x + (mi - 1.5) * w
        disp_vals = [min(v, cap_hi * 0.94) if np.isfinite(v) else 0.0 for v in vals]
        bars = axA.bar(offs, disp_vals, width=w, color=colors[m_lbl], alpha=0.9, label=m_lbl)
        for j, (v, dv, cv_pct, bar) in enumerate(zip(vals, disp_vals, covs, bars)):
            if not np.isfinite(v):
                bar.set_alpha(0.0)
                a_task = tasks[j][0]
                na_txt = "0% det." if (m_lbl.startswith("SuperAnimal") and a_task == "Looming") else "N/A"
                axA.text(offs[j], cap_hi * 0.015, na_txt, ha="center", va="bottom", fontsize=6.5, color="#555555", rotation=90)
            else:
                capped_pfx = ">" if v > cap_hi * 0.94 else ""
                lbl_txt = f"{capped_pfx}{v:.2f}" if cv_pct >= 99.5 else f"{capped_pfx}{v:.2f}\n({cv_pct:.0f}%)"
                axA.text(offs[j], dv + cap_hi * 0.014, lbl_txt, ha="center", va="bottom", fontsize=6.8)
    axA.set_ylim(0, cap_hi * 1.08)
    axA.set_xticks(x)
    axA.set_xticklabels([t[3] for t in tasks], fontsize=9)
    axA.set_ylabel("Error vs. Blinded Human Rater 1 (RMSE, cm)")
    axA.set_title("A. Absolute Accuracy & Coverage vs. Human Truth (Tier 2)", fontweight="bold")
    axA.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    axA.grid(axis="y", alpha=0.25)

    # --- Panel B: Physical Plausibility Pareto Curves ---
    axB = fig.add_subplot(gs[0, 1])
    for assay_lbl, ls, mk in [("Looming", "-", "o"), ("Predation (All Predators)", "--", "s")]:
        for base_m, col in [("DLC", "#D95F02"), ("SuperAnimal", "#7570B3")]:
            sub = sweep_df[(sweep_df["assay"] == assay_lbl) & (sweep_df["method"] == base_m)].sort_values("threshold")
            if len(sub):
                lbl = f"{base_m} ({'Loom' if assay_lbl == 'Looming' else 'Pred'})"
                axB.plot(sub["missing_pct"], sub["viol_frames_pct"], ls=ls, marker=mk, ms=4.5, lw=1.8, color=col, alpha=0.9, label=lbl)
                for thr_mk, mk_shape in [(0.6, "o"), (0.1, "d")]:
                    if base_m == "DLC" and thr_mk != 0.6:
                        continue
                    s_pt = sub[np.isclose(sub["threshold"], thr_mk)]
                    if len(s_pt):
                        axB.scatter(s_pt["missing_pct"], s_pt["viol_frames_pct"], s=65, marker=mk_shape, color=col, edgecolor="black", zorder=5)

    # Plot Spec2Track and SAM 2.1 points
    for m_lbl, col, mk, sz in [("Spec2Track", "#1B9E77", "*", 220), ("SAM2.1_1click", "#E6AB02", "^", 100)]:
        sub_p = plaus_df[(plaus_df["method"] == m_lbl) & (plaus_df["assay"].isin(["Looming", "Predation (All Predators)"]))]
        for _, r in sub_p.iterrows():
            tag = "Loom" if r["assay"] == "Looming" else "Pred"
            axB.scatter(r["missing_pct"], r["viol_frames_pct"], s=sz, marker=mk, color=col, edgecolor="black", zorder=6,
                        label=f"{m_lbl.replace('_1click', '')} ({tag})")

    axB.set_xlabel("Missing / Dropped Frames (%)")
    axB.set_ylabel("Physically Implausible Frames (% of valid)")
    axB.set_title("B. Physical Plausibility vs. Dropout Pareto Frontier (L=0..0.95)", fontweight="bold")
    axB.grid(alpha=0.25)
    axB.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)

    # --- Panel C: Downstream Biological Endpoints ---
    axC = fig.add_subplot(gs[1, 0])
    loom_ep = ep_df[ep_df["assay"] == "Looming"]
    pred_ep = ep_df[ep_df["assay"] == "Predation"]

    ep_bars = [
        ("Looming\nValid Cov.", "tracked_torso_frac", loom_ep),
        ("Looming\nShelter F1", "shelter_f1_vs_spec", loom_ep),
        ("Predation\nTracked Both", "tracked_both_frac", pred_ep),
        ("Predation\nDist r", "dist_pearson_r_vs_spec", pred_ep),
    ]
    c_methods = ["Spec2Track", "DLC_L>=0.6", "SuperAnimal_L>=0.1", "SAM2.1_1click"]
    c_disp = ["Spec2Track", "DLC (L>=0.6)", "SuperAnimal (L>=0.1)", "SAM 2.1 (1-click)"]
    xc = np.arange(len(ep_bars))
    wc = 0.19
    for mi, (cm, cdl) in enumerate(zip(c_methods, c_disp)):
        vals = []
        notes = []
        for bname, col_key, df_src in ep_bars:
            if col_key == "tracked_torso_frac":
                sub = df_src[df_src["method"] == cm]["tracked_torso_pct"].dropna()
                vals.append(float(sub.mean()) / 100.0 if len(sub) else np.nan)
                notes.append("")
            elif col_key == "tracked_both_frac":
                sub = df_src[df_src["method"] == cm]["tracked_both_pct"].dropna()
                vals.append(float(sub.mean()) / 100.0 if len(sub) else np.nan)
                notes.append("N/A" if not len(sub) else "")
            elif col_key == "shelter_f1_vs_spec":
                cov_m = float(df_src[df_src["method"] == cm]["tracked_torso_pct"].mean()) if len(df_src[df_src["method"] == cm]) else 0.0
                if cov_m < 5.0:
                    vals.append(np.nan)
                    notes.append("0% det.")
                else:
                    sub = df_src[df_src["method"] == cm][col_key].dropna()
                    vals.append(float(sub.mean()) if len(sub) else np.nan)
                    notes.append("")
            else:
                sub = df_src[df_src["method"] == cm][col_key].dropna()
                vals.append(float(sub.mean()) if len(sub) else np.nan)
                notes.append("N/A" if not len(sub) else "")
        offs = xc + (mi - 1.5) * wc
        bars = axC.bar(offs, np.nan_to_num(vals, nan=0.0), width=wc, color=colors[cdl], alpha=0.9, label=cdl)
        for j, (v, nt, bar) in enumerate(zip(vals, notes, bars)):
            if not np.isfinite(v):
                bar.set_alpha(0.0)
                axC.text(offs[j], 0.03, nt or "N/A", ha="center", va="bottom", fontsize=6.5, color="#555555", rotation=90)
            else:
                axC.text(offs[j], v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    axC.set_ylim(0, 1.15)
    axC.set_xticks(xc)
    axC.set_xticklabels([b[0] for b in ep_bars], fontsize=9)
    axC.set_ylabel("Mean Score (0–1)")
    axC.set_title("C. Downstream Biological Endpoint Fidelity & Coverage", fontweight="bold")
    axC.grid(axis="y", alpha=0.25)

    # --- Panel D: Throughput & Deployment Hardware (Log Scale) ---
    axD = fig.add_subplot(gs[1, 1])
    if not tp_df.empty:
        tp_sum = tp_df.groupby(["assay", "method"], as_index=False).agg(
            total_frames=("n_frames", "sum"),
            total_s=("wall_time_s", "sum"),
            hw=("hardware", "first"),
        )
        tp_sum["agg_fps"] = tp_sum["total_frames"] / tp_sum["total_s"].clip(lower=1e-6)
        # Order nicely
        m_order = sorted(tp_sum["method"].unique(), key=lambda x: (0 if "Spec2Track" in x else (1 if "SuperAnimal" in x else 2), x))
        xt = np.arange(len(m_order))
        wt = 0.34
        for ai, (a_key, a_col, off) in enumerate([("looming", "#2B5C8F", -wt / 2), ("predation", "#E07A5F", +wt / 2)]):
            vals = []
            for m in m_order:
                sub = tp_sum[(tp_sum["assay"] == a_key) & (tp_sum["method"] == m)]
                vals.append(float(sub.iloc[0]["agg_fps"]) if len(sub) else np.nan)
            axD.bar(xt + off, np.nan_to_num(vals, nan=0.0), width=wt, color=a_col, alpha=0.9, label=f"{a_key.title()} aggregate fps")
            for j, v in enumerate(vals):
                if np.isfinite(v) and v > 0:
                    axD.text(xt[j] + off, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        axD.set_yscale("log")
        axD.set_ylim(1, max(300.0, float(tp_sum["agg_fps"].max()) * 2.5))
        axD.set_xticks(xt)
        xt_lbls = []
        for m in m_order:
            hw = tp_sum[tp_sum["method"] == m]["hw"].iloc[0]
            hw_short = "Laptop CPU (1w)" if "M4" in hw or "CPU" in hw else hw.replace("NVIDIA ", "")
            xt_lbls.append(f"{m}\n[{hw_short}]")
        axD.set_xticklabels(xt_lbls, fontsize=8.5)
        axD.set_ylabel("Throughput (frames / s, log scale)")
        axD.set_title("D. Runtime Throughput: Local CPU Specialist vs. GPU Foundation Models", fontweight="bold")
        axD.legend(frameon=False, fontsize=8, loc="upper right")
        axD.grid(axis="y", which="both", alpha=0.25)

    fig.suptitle("Spec2Track vs. Supervised DLC and Zero-Shot Foundation Models (Looming & Predation)", fontsize=14, fontweight="bold")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_visual_examples_figure(
    ws: Path,
    sessions: Dict[str, Dict[str, Any]],
    out_png: Path,
) -> None:
    """
    Create a 4-stills qualitative comparison figure highlighting real failure modes:
      1. Looming wall reflection / shelter occlusion where DLC/SuperAnimal jump or drop out
      2. Mouse predation high-speed / close contact
      3. Dunnart predation (cross-species transfer failure for SuperAnimal + tiny cricket)
      4. Predation tiny-cricket / occlusion example
    """
    candidates: List[Tuple[str, int, str]] = []

    # 1. Find a Looming frame where DLC_L>=0.6 or SuperAnimal_L>=0.6 is > 2 cm outside arena or > 5 cm from Spec2Track
    best_loom = None
    best_score = -1.0
    for sess_name, s in sessions.items():
        if s["assay"] != "looming":
            continue
        sp = extract_method_arrays(s, "Spec2Track", 0.0)
        dl = extract_method_arrays(s, "DLC", 0.6)
        sa = extract_method_arrays(s, "SuperAnimal_mc", 0.1)
        sm = extract_method_arrays(s, "SAM2", 0.0)
        sp_x, sp_y = sp["torso_cm"]
        dl_x, dl_y = dl["torso_cm"]
        sa_x, sa_y = sa["torso_cm"]
        sm_x, sm_y = sm["torso_cm"]
        d_out_dl = dist_outside_rect(dl_x, dl_y, 60.0, 20.0)
        err_dl = np.hypot(dl_x - sp_x, dl_y - sp_y)
        err_sa = np.hypot(sa_x - sp_x, sa_y - sp_y)
        # Prefer frames where Spec2Track and SAM2 are finite, DLC/SA err or out-of-bounds
        sc = np.where(
            np.isfinite(sp_x) & np.isfinite(dl_x),
            np.nan_to_num(d_out_dl, nan=0.0) * 4.0 + np.nan_to_num(err_dl, nan=0.0) + 0.5 * np.nan_to_num(err_sa, nan=0.0),
            -1.0,
        )
        idx = int(np.argmax(sc))
        if sc[idx] > best_score:
            best_score = float(sc[idx])
            best_loom = (sess_name, int(s["frames"][idx]), f"Looming Wall Reflection ({sess_name}, f={int(s['frames'][idx])})")
    if best_loom:
        candidates.append(best_loom)

    # 2. Looming shelter-occlusion frame (where DLC drops out or errs inside shelter)
    best_sh = None
    best_sh_sc = -1.0
    for sess_name, s in sessions.items():
        if s["assay"] != "looming":
            continue
        sp = extract_method_arrays(s, "Spec2Track", 0.0)
        dl = extract_method_arrays(s, "DLC", 0.6)
        sa = extract_method_arrays(s, "SuperAnimal_mc", 0.1)
        in_sh = np.hypot(sp["torso_cm"][0] - s["shelter_xy"][0], sp["torso_cm"][1] - s["shelter_xy"][1]) <= s["shelter_r_cm"]
        miss_dl = (~np.isfinite(dl["torso_cm"][0])).astype(float)
        miss_sa = (~np.isfinite(sa["torso_cm"][0])).astype(float)
        sc = np.where(in_sh, miss_dl * 2.0 + miss_sa * 2.0, -1.0)
        idx = int(np.argmax(sc))
        if sc[idx] > best_sh_sc:
            best_sh_sc = float(sc[idx])
            best_sh = (sess_name, int(s["frames"][idx]), f"Looming Shelter Occlusion ({sess_name}, f={int(s['frames'][idx])})")
    if best_sh:
        candidates.append(best_sh)

    # 3. Predation Mouse (where DLC cricket errs or drops while Spec2Track & SAM2 lock)
    best_pm = None
    best_pm_sc = -1.0
    for sess_name, s in sessions.items():
        if s["assay"] != "predation" or s["species"] != "mouse":
            continue
        sp = extract_method_arrays(s, "Spec2Track", 0.0)
        dl = extract_method_arrays(s, "DLC", 0.6)
        err_c = np.hypot(dl["cricket_cm"][0] - sp["cricket_cm"][0], dl["cricket_cm"][1] - sp["cricket_cm"][1])
        sc = np.where(np.isfinite(sp["cricket_cm"][0]) & np.isfinite(err_c), err_c, -1.0)
        idx = int(np.argmax(sc))
        if sc[idx] > best_pm_sc:
            best_pm_sc = float(sc[idx])
            best_pm = (sess_name, int(s["frames"][idx]), f"Mouse Predation Cricket Error ({sess_name}, f={int(s['frames'][idx])})")
    if best_pm:
        candidates.append(best_pm)

    # 4. Predation Dunnart (cross-species + cricket)
    best_pd = None
    best_pd_sc = -1.0
    for sess_name, s in sessions.items():
        if s["assay"] != "predation" or s["species"] != "dunnart":
            continue
        sp = extract_method_arrays(s, "Spec2Track", 0.0)
        sa = extract_method_arrays(s, "SuperAnimal_mc", 0.1)
        err_sa = np.hypot(sa["predator_torso_cm"][0] - sp["predator_torso_cm"][0], sa["predator_torso_cm"][1] - sp["predator_torso_cm"][1])
        miss_sa = (~np.isfinite(sa["predator_torso_cm"][0])).astype(float) * 20.0
        sc = np.where(np.isfinite(sp["predator_torso_cm"][0]) & np.isfinite(sp["cricket_cm"][0]), np.nan_to_num(err_sa, nan=0.0) + miss_sa, -1.0)
        idx = int(np.argmax(sc))
        if sc[idx] > best_pd_sc:
            best_pd_sc = float(sc[idx])
            best_pd = (sess_name, int(s["frames"][idx]), f"Dunnart Predation Cross-Species ({sess_name}, f={int(s['frames'][idx])})")
    if best_pd:
        candidates.append(best_pd)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), dpi=170)
    axes_flat = axes.ravel()
    palette = {
        "Spec2Track": ("#1B9E77", "o", 95),
        "DLC (L>=0.6)": ("#D95F02", "s", 75),
        "SuperAnimal (L>=0.1)": ("#7570B3", "^", 85),
        "SAM 2.1 (1-click)": ("#E6AB02", "D", 70),
    }

    for ax, (sess_name, f_idx, title) in zip(axes_flat, candidates):
        s = sessions[sess_name]
        pos = int(np.searchsorted(s["frames"], f_idx))
        cap = cv2.VideoCapture(str(s["video_path"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)

        sp = extract_method_arrays(s, "Spec2Track", 0.0)
        dl = extract_method_arrays(s, "DLC", 0.6)
        sa = extract_method_arrays(s, "SuperAnimal_mc", 0.1)
        sm = extract_method_arrays(s, "SAM2", 0.0)

        def _get_pt(arr_dict, k_loom, k_pred):
            k = k_loom if s["assay"] == "looming" else k_pred
            return float(arr_dict[k][0][pos]), float(arr_dict[k][1][pos])

        dropped = []
        for lbl, ad in [("Spec2Track", sp), ("DLC (L>=0.6)", dl), ("SuperAnimal (L>=0.1)", sa), ("SAM 2.1 (1-click)", sm)]:
            col, mk, sz = palette[lbl]
            ux, uy = _get_pt(ad, "torso_px", "predator_torso_px")
            if np.isfinite(ux) and np.isfinite(uy):
                ax.scatter([ux], [uy], c=col, marker=mk, s=sz, edgecolor="white", linewidth=1.0, zorder=5)
            else:
                dropped.append(lbl.split(" ")[0])
            if s["assay"] == "predation":
                cx, cy = float(ad["cricket_px"][0][pos]), float(ad["cricket_px"][1][pos])
                if np.isfinite(cx) and np.isfinite(cy):
                    ax.scatter([cx], [cy], c=col, marker="x", s=sz * 0.9, linewidth=2.0, zorder=5)

        if dropped:
            ax.text(
                0.02, 0.95, "Dropped: " + ", ".join(dropped),
                transform=ax.transAxes, fontsize=8.2, color="white", fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.68, edgecolor="none"),
            )
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.axis("off")

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker=mk, color="w", label=lbl, markerfacecolor=col, markeredgecolor="white", markersize=9)
        for lbl, (col, mk, _) in palette.items()
    ]
    fig.suptitle(
        "Qualitative Failure Modes: Spec2Track vs. DLC, SuperAnimal-TopViewMouse & SAM 2.1\n"
        "(Filled markers = mouse / predator torso; X markers = cricket)",
        fontsize=13, fontweight="bold", y=0.975,
    )
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9.8, bbox_to_anchor=(0.5, 0.922))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.875, wspace=0.05, hspace=0.16)
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Unified 4-way evaluation of Spec2Track, DLC, SuperAnimal, and SAM 2.1.")
    p.add_argument("--workspace-dir", default=".")
    p.add_argument("--foundation-dir", default="benchmark_results/foundation_models")
    p.add_argument("--looming-rater2", default=None)
    p.add_argument("--predation-rater2", default=None)
    args = p.parse_args()

    ws = Path(args.workspace_dir).resolve()
    fdir = Path(args.foundation_dir).resolve()
    fdir.mkdir(parents=True, exist_ok=True)

    print("[Eval] Loading & calibrating all 19 sessions...")
    sessions = load_all_sessions(ws, fdir)
    print(f"[Eval] Loaded {len(sessions)} sessions.")

    print("[Eval] 1/4 Computing Tier 2 accuracy vs. blinded human truth...")
    t2_df, t2_json = evaluate_tier2(
        ws, sessions,
        Path(args.looming_rater2) if args.looming_rater2 else None,
        Path(args.predation_rater2) if args.predation_rater2 else None,
    )
    t2_df.to_csv(fdir / "tier2_foundation_summary.csv", index=False)
    (fdir / "tier2_foundation_summary.json").write_text(json.dumps(_sanitize_json(t2_json), indent=2))

    print("[Eval] 2/4 Computing physical plausibility & Pareto sweeps...")
    plaus_df, sweep_df, ps_df = evaluate_plausibility(sessions)
    plaus_df.to_csv(fdir / "plausibility_foundation_summary.csv", index=False)
    sweep_df.to_csv(fdir / "plausibility_foundation_sweep.csv", index=False)
    ps_df.to_csv(fdir / "plausibility_foundation_per_session.csv", index=False)

    print("[Eval] 3/4 Computing downstream biological endpoints...")
    ep_df, ep_json = evaluate_endpoints(sessions)
    ep_df.to_csv(fdir / "endpoints_foundation_summary.csv", index=False)
    (fdir / "endpoints_foundation_summary.json").write_text(json.dumps(_sanitize_json(ep_json), indent=2))

    print("[Eval] 4/4 Aggregating throughput & generating figures...")
    tp_df = evaluate_throughput(fdir)
    tp_df.to_csv(fdir / "throughput_foundation_summary.csv", index=False)

    make_overview_figure(t2_df, sweep_df, plaus_df, ep_df, tp_df, fdir / "foundation_models_comparison_overview.png")
    make_visual_examples_figure(ws, sessions, fdir / "foundation_models_visual_examples.png")
    print(f"[Eval] Complete! Results saved to {fdir}")


if __name__ == "__main__":
    main()
