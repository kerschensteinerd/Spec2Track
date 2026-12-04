#!/usr/bin/env python3
"""
Extended SuperAnimal-TopViewMouse Benchmark Across All 4 Top-View Mouse Assays
==============================================================================

Completes a fair, apples-to-apples evaluation of ``SuperAnimal-TopViewMouse``
(``hrnet_w32`` + ``fasterrcnn_resnet50_fpn_v2``) across every top-view mouse
assay in the Spec2Track suite (+ Dunnart predation):

1. ``--run-inference`` (run inside ``behavior_tracking_dlc`` env):
   - Open Field Tier 2 (``n = 66``, ``640x480``, grayscale top-view, ``video_adapt=False``)
   - H-Box Tier 2 (``n = 60``, ``1000x300``, grayscale 3-chamber top-view, ``video_adapt=False``)
   - H-Box ``not_present`` phantom check (``n = 60`` empty-arena pre-intro frames across ``h_box_1..6``)
   - Looming ``luma_gray`` with ``video_adapt=True`` (``n = 72``, ``1280x720``)

2. ``--evaluate`` (run inside ``behavior_tracking`` env):
   - Scores Open Field, H-Box, and Looming ``luma_gray + video_adapt=True`` against
     3-rater human consensus (``tier2_human_rater{1,2,3}.csv``), author-excluded
     ``R2+R3``, and ``R2–R3`` noise floors (with strict assertions against
     ``tier2_multirater_table.csv``).
   - Performs calibrated 3D physical plausibility & contextual audits (out-of-arena
     ``> 1.5 cm``, H-Box 3-zone compartment F1, light-epoch split, shelter misses,
     and ``not_present`` phantom detections).
   - Combines results with ``tier2_foundation_summary.csv`` and
     ``superanimal_looming_grayscale_diagnostic.json`` into unified CSV/JSON tables
     and a 2-panel summary figure ``superanimal_topview_all4_assays.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
SPEC_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

BODYPARTS_TOPVIEWMOUSE = [
    "nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip",
    "left_eye", "right_eye", "neck", "mid_back", "mouse_center",
    "mid_backend", "mid_backend2", "mid_backend3", "tail_base",
    "tail1", "tail2", "tail3", "tail4", "tail5",
    "left_shoulder", "left_midside", "left_hip",
    "right_shoulder", "right_midside", "right_hip",
    "tail_end", "head_midpoint",
]


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Stage 1: Inference (behavior_tracking_dlc environment)
# ---------------------------------------------------------------------------

def _h5_to_flat_df(h5_path: Path, n_frames: int) -> pd.DataFrame:
    df = pd.read_hdf(h5_path)
    out = pd.DataFrame({"frame": np.arange(n_frames, dtype=int)})
    cols = df.columns
    scorer = cols.get_level_values(0)[0]
    if cols.nlevels == 4:
        indivs = list(dict.fromkeys(cols.get_level_values(1)))
        indiv = "animal0" if "animal0" in indivs else indivs[0]
        bp_list = list(dict.fromkeys(cols.get_level_values(2)))
        sub_prefix = (scorer, indiv)
    elif cols.nlevels == 3:
        bp_list = list(dict.fromkeys(cols.get_level_values(1)))
        sub_prefix = (scorer,)
    else:
        raise ValueError(f"Unexpected HDF5 MultiIndex levels ({cols.nlevels}) in {h5_path}")

    idx_map = {int(r): pos for pos, r in enumerate(df.index)}
    valid_rows = np.array([idx_map.get(i, -1) for i in range(n_frames)], dtype=int)
    present = valid_rows >= 0

    for bp in BODYPARTS_TOPVIEWMOUSE:
        x_arr = np.full(n_frames, np.nan, dtype=float)
        y_arr = np.full(n_frames, np.nan, dtype=float)
        l_arr = np.zeros(n_frames, dtype=float)
        if bp in bp_list:
            sub = df[sub_prefix + (bp,)]
            xv = pd.to_numeric(sub["x"], errors="coerce").to_numpy(float)
            yv = pd.to_numeric(sub["y"], errors="coerce").to_numpy(float)
            lv = pd.to_numeric(sub["likelihood"], errors="coerce").to_numpy(float)
            x_arr[present] = xv[valid_rows[present]]
            y_arr[present] = yv[valid_rows[present]]
            l_arr[present] = np.where(np.isfinite(lv[valid_rows[present]]), lv[valid_rows[present]], 0.0)
        out[f"{bp}_x"] = x_arr
        out[f"{bp}_y"] = y_arr
        out[f"{bp}_likelihood"] = l_arr
    return out


def _write_video_from_tier2_frames(t2_dir: Path, out_mp4: Path, to_luma_gray: bool = False) -> int:
    key_df = pd.read_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv")
    first_img = cv2.imread(str(t2_dir / str(key_df.iloc[0]["image_file"])))
    if first_img is None:
        raise RuntimeError(f"Could not read first Tier 2 image in {t2_dir}")
    h, w = first_img.shape[:2]
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for _, row in key_df.iterrows():
        img = cv2.imread(str(t2_dir / str(row["image_file"])))
        if img is None or img.shape[:2] != (h, w):
            raise RuntimeError(f"Bad image {row['image_file']} in {t2_dir}")
        if to_luma_gray:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.merge([g, g, g])
        writer.write(img)
    writer.release()
    return len(key_df)


def _write_hbox_not_present_video(ws: Path, out_mp4: Path, manifest_csv: Path, per_session: int = 10) -> int:
    hbox_dir = ws / "h_box"
    sess_dirs = sorted(
        [d for d in hbox_dir.glob("h_box_*") if d.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 999,
    )
    rows_manifest: List[Dict[str, Any]] = []
    writer: Optional[cv2.VideoWriter] = None
    expected_hw: Optional[Tuple[int, int]] = None

    for sdir in sess_dirs:
        spec_csv = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and p.name.endswith("_tracked.csv")][0]
        vid = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem and p.suffix.lower() in {".avi", ".mp4"}][0]
        spec_df = pd.read_csv(spec_csv)
        np_mask = spec_df["tracking_state"].astype(str).str.lower().str.strip() == "not_present"
        np_frames = spec_df.loc[np_mask, "frame"].to_numpy(int)
        if len(np_frames) == 0:
            continue
        pick_idx = np.linspace(0, len(np_frames) - 1, min(per_session, len(np_frames)), dtype=int)
        chosen = np_frames[np.unique(pick_idx)]

        cap = cv2.VideoCapture(str(vid))
        for fi in chosen:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if not ok or fr is None:
                raise RuntimeError(f"Failed reading {vid} frame {fi}")
            h, w = fr.shape[:2]
            if writer is None:
                expected_hw = (h, w)
                writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            elif (h, w) != expected_hw:
                fr = cv2.resize(fr, (expected_hw[1], expected_hw[0]))
            writer.write(fr)
            rows_manifest.append({
                "sample_idx": len(rows_manifest),
                "session": sdir.name,
                "frame": int(fi),
                "video_file": vid.name,
            })
        cap.release()

    if writer is not None:
        writer.release()
    pd.DataFrame(rows_manifest).to_csv(manifest_csv, index=False)
    return len(rows_manifest)


def _run_sa_single(
    vpath: Path,
    n_frames: int,
    out_csv: Path,
    work_dir: Path,
    device: str,
    video_adapt: bool = False,
    detector_epochs: int = 4,
    pose_epochs: int = 4,
) -> Dict[str, Any]:
    import deeplabcut
    import torch

    def _invoke(dev: str) -> float:
        sub = work_dir / f"{vpath.stem}_{dev}"
        shutil.rmtree(sub, ignore_errors=True)
        sub.mkdir(parents=True, exist_ok=True)
        if dev == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        no_det = False
        try:
            deeplabcut.video_inference_superanimal(
                [str(vpath)],
                superanimal_name="superanimal_topviewmouse",
                model_name="hrnet_w32",
                detector_name="fasterrcnn_resnet50_fpn_v2",
                video_adapt=video_adapt,
                detector_epochs=detector_epochs,
                pose_epochs=pose_epochs,
                video_adapt_batch_size=8,
                max_individuals=1,
                create_labeled_video=False,
                plot_trajectories=False,
                device=dev,
                batch_size=8,
                detector_batch_size=4,
                dest_folder=str(sub),
            )
        except RuntimeError as exc:
            if "No pose predictions" in str(exc):
                no_det = True
            else:
                raise
        if dev == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif dev.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        h5s = sorted(sub.glob("*.h5"))
        if no_det or not h5s:
            empty = pd.DataFrame({"frame": np.arange(n_frames, dtype=int)})
            for bp in BODYPARTS_TOPVIEWMOUSE:
                empty[f"{bp}_x"] = np.nan
                empty[f"{bp}_y"] = np.nan
                empty[f"{bp}_likelihood"] = 0.0
            empty.to_csv(out_csv, index=False)
        else:
            flat = _h5_to_flat_df(h5s[0], n_frames)
            flat.to_csv(out_csv, index=False)
        shutil.rmtree(sub, ignore_errors=True)
        return wall_s

    dev_used = device
    fallback_err = None
    try:
        wall_s = _invoke(dev_used)
    except Exception as exc:
        if video_adapt and dev_used != "cpu":
            fallback_err = f"{type(exc).__name__}: {exc}"
            print(f"[SuperAnimal-Ext] video_adapt failed on {dev_used} ({fallback_err}); retrying on cpu...")
            dev_used = "cpu"
            wall_s = _invoke("cpu")
        else:
            raise

    df_out = pd.read_csv(out_csv)
    mc_ok = (df_out["mouse_center_x"] >= 0) & (df_out["mouse_center_y"] >= 0) & np.isfinite(df_out["mouse_center_x"])
    return {
        "video": vpath.name,
        "n_frames": int(n_frames),
        "video_adapt": bool(video_adapt),
        "device_used": dev_used,
        "mps_fallback_reason": fallback_err,
        "wall_time_s": round(float(wall_s), 3),
        "fps": round(float(n_frames / max(1e-6, wall_s)), 3),
        "n_mc_raw": int(mc_ok.sum()),
        "n_mc_L01": int((mc_ok & (df_out["mouse_center_likelihood"] >= 0.1)).sum()),
        "n_mc_L06": int((mc_ok & (df_out["mouse_center_likelihood"] >= 0.6)).sum()),
    }


def run_inference(ws: Path, out_dir: Path, device_arg: str) -> None:
    import torch

    if device_arg == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = device_arg

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path("/tmp/sa_topview_ext")
    shutil.rmtree(tmp_root, ignore_errors=True)
    vdir = tmp_root / "videos"
    wdir = tmp_root / "dlc_work"
    vdir.mkdir(parents=True, exist_ok=True)
    wdir.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, Any] = {"device_requested": dev, "runs": {}}
    try:
        # 1. Open Field Tier 2 (n=66)
        of_mp4 = vdir / "open_field_tier2.mp4"
        n_of = _write_video_from_tier2_frames(ws / "open_field/benchmark_results/tier2_blinded", of_mp4, to_luma_gray=False)
        print(f"[SuperAnimal-Ext] Running Open Field Tier 2 ({n_of}f) on {dev}...")
        meta["runs"]["open_field_tier2"] = _run_sa_single(
            of_mp4, n_of, out_dir / "open_field_tier2_sa.csv", wdir, dev, video_adapt=False
        )
        print("  ->", meta["runs"]["open_field_tier2"])

        # 2. H-Box Tier 2 (n=60)
        hb_mp4 = vdir / "h_box_tier2.mp4"
        n_hb = _write_video_from_tier2_frames(ws / "h_box/benchmark_results/tier2_blinded", hb_mp4, to_luma_gray=False)
        print(f"[SuperAnimal-Ext] Running H-Box Tier 2 ({n_hb}f) on {dev}...")
        meta["runs"]["h_box_tier2"] = _run_sa_single(
            hb_mp4, n_hb, out_dir / "h_box_tier2_sa.csv", wdir, dev, video_adapt=False
        )
        print("  ->", meta["runs"]["h_box_tier2"])

        # 3. H-Box not_present phantom frames (n=60)
        np_mp4 = vdir / "h_box_not_present.mp4"
        np_manifest = out_dir / "h_box_not_present_manifest.csv"
        n_np = _write_hbox_not_present_video(ws, np_mp4, np_manifest, per_session=10)
        print(f"[SuperAnimal-Ext] Running H-Box not_present ({n_np}f) on {dev}...")
        meta["runs"]["h_box_not_present"] = _run_sa_single(
            np_mp4, n_np, out_dir / "h_box_not_present_sa.csv", wdir, dev, video_adapt=False
        )
        print("  ->", meta["runs"]["h_box_not_present"])

        # 4. Grayscale Looming luma_gray + video_adapt=True (n=72)
        lm_mp4 = vdir / "looming_luma_gray_adapt.mp4"
        n_lm = _write_video_from_tier2_frames(ws / "looming/benchmark_results/tier2_blinded", lm_mp4, to_luma_gray=True)
        print(f"[SuperAnimal-Ext] Running Looming luma_gray + video_adapt=True ({n_lm}f) on {dev}...")
        meta["runs"]["looming_luma_gray_adapt"] = _run_sa_single(
            lm_mp4, n_lm, out_dir / "looming_luma_gray_adapt_tier2_sa.csv", wdir, dev,
            video_adapt=True, detector_epochs=4, pose_epochs=4,
        )
        print("  ->", meta["runs"]["looming_luma_gray_adapt"])

        (out_dir / "inference_metadata.json").write_text(json.dumps(_sanitize(meta), indent=2) + "\n", encoding="utf-8")
        print(f"[SuperAnimal-Ext] Inference complete -> {out_dir}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 2: Evaluation & Plotting (behavior_tracking environment)
# ---------------------------------------------------------------------------

def _sa_kp(df: pd.DataFrame, bp: str, thr: float) -> Tuple[np.ndarray, np.ndarray]:
    x = pd.to_numeric(df[f"{bp}_x"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df[f"{bp}_y"], errors="coerce").to_numpy(float)
    lk = pd.to_numeric(df[f"{bp}_likelihood"], errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0.0) & (y >= 0.0) & (lk >= thr)
    return np.where(ok, x, np.nan), np.where(ok, y, np.nan)


def _sa_head_and_torso(df: pd.DataFrame, thr: float) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    lx, ly = _sa_kp(df, "left_ear", thr)
    rx, ry = _sa_kp(df, "right_ear", thr)
    hx, hy = _sa_kp(df, "head_midpoint", thr)
    both = np.isfinite(lx) & np.isfinite(rx)
    emx = np.where(both, 0.5 * (lx + rx), hx)
    emy = np.where(both, 0.5 * (ly + ry), hy)
    tbx, tby = _sa_kp(df, "tail_base", thr)
    mcx, mcy = _sa_kp(df, "mouse_center", thr)
    etx, ety = 0.5 * (emx + tbx), 0.5 * (emy + tby)
    return {
        "mouse_center": (mcx, mcy),
        "ear_tail": (etx, ety),
        "head": (emx, emy),
    }


def _score_err(px: np.ndarray, py: np.ndarray, hx: np.ndarray, hy: np.ndarray, px_cm: np.ndarray) -> Dict[str, Any]:
    hv = np.isfinite(hx) & np.isfinite(hy)
    pv = np.isfinite(px) & np.isfinite(py)
    v = hv & pv & np.isfinite(px_cm) & (px_cm > 0)
    nh = int(hv.sum())
    nv = int(v.sum())
    if nv == 0:
        return {"n_human_valid": nh, "n_valid": 0, "coverage_pct": 0.0}
    d_px = np.hypot(px[v] - hx[v], py[v] - hy[v])
    d_cm = d_px / px_cm[v]
    return {
        "n_human_valid": nh,
        "n_valid": nv,
        "coverage_pct": round(100.0 * nv / max(1, nh), 2),
        "median_err_px": round(float(np.median(d_px)), 4),
        "rmse_px": round(float(np.sqrt(np.mean(d_px ** 2))), 4),
        "median_err_cm": round(float(np.median(d_cm)), 4),
        "mae_cm": round(float(np.mean(d_cm)), 4),
        "rmse_cm": round(float(np.sqrt(np.mean(d_cm ** 2))), 4),
        "p95_err_cm": round(float(np.percentile(d_cm, 95)), 4),
    }


def _load_3rater_consensus(t2_dir: Path, landmarks: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]]:
    key_df = pd.read_csv(t2_dir / "tier2_key_DO_NOT_OPEN.csv")
    merged = key_df.copy()
    raters = ("rater1", "rater2", "rater3")
    for r in raters:
        rdf = pd.read_csv(t2_dir / f"tier2_human_{r}.csv")[["item_id"] + [f"{lm}_{ax}" for lm in landmarks for ax in ("x", "y")]].copy()
        merged = merged.merge(rdf.rename(columns={f"{lm}_{ax}": f"{lm}_{ax}_{r}" for lm in landmarks for ax in ("x", "y")}), on="item_id", how="inner")

    con_refs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    r23_refs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    per_r: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    n = len(merged)
    for lm in landmarks:
        per_r[lm] = {}
        xs_list, ys_list = [], []
        for r in raters:
            rx = pd.to_numeric(merged[f"{lm}_x_{r}"], errors="coerce").to_numpy(float)
            ry = pd.to_numeric(merged[f"{lm}_y_{r}"], errors="coerce").to_numpy(float)
            rv = np.isfinite(rx) & np.isfinite(ry)
            rx, ry = np.where(rv, rx, np.nan), np.where(rv, ry, np.nan)
            per_r[lm][r] = (rx, ry)
            xs_list.append(rx)
            ys_list.append(ry)
        xs = np.vstack(xs_list)
        ys = np.vstack(ys_list)
        m_con = np.sum(np.isfinite(xs) & np.isfinite(ys), axis=0) >= 2
        cx, cy = np.full(n, np.nan), np.full(n, np.nan)
        cx[m_con] = np.nanmedian(xs[:, m_con], axis=0)
        cy[m_con] = np.nanmedian(ys[:, m_con], axis=0)
        con_refs[lm] = (cx, cy)

        m23 = np.isfinite(per_r[lm]["rater2"][0]) & np.isfinite(per_r[lm]["rater3"][0])
        c23x, c23y = np.full(n, np.nan), np.full(n, np.nan)
        c23x[m23] = 0.5 * (per_r[lm]["rater2"][0][m23] + per_r[lm]["rater3"][0][m23])
        c23y[m23] = 0.5 * (per_r[lm]["rater2"][1][m23] + per_r[lm]["rater3"][1][m23])
        r23_refs[lm] = (c23x, c23y)

    return merged, con_refs, r23_refs, per_r


def _macro_f1_all(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> Tuple[float, float]:
    h_mask = np.isin(y_true, labels)
    if int(h_mask.sum()) == 0:
        return float("nan"), float("nan")
    a = y_true[h_mask]
    b = y_pred[h_mask]
    if int(np.isin(b, labels).sum()) == 0:
        return 0.0, 0.0
    acc = float(np.mean(a == b))
    f1s = []
    for lb in labels:
        tp = int(np.sum((a == lb) & (b == lb)))
        fp = int(np.sum((a != lb) & (b == lb)))
        fn = int(np.sum((a == lb) & (b != lb)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
    return round(acc, 4), round(float(np.mean(f1s)) if f1s else 0.0, 4)


def run_evaluation(ws: Path, ext_dir: Path, fdir: Path) -> None:
    import eval_hbox as eh
    import eval_openfield as eof
    from eval_foundation_models import load_all_sessions, _unproj_safe, _zone_f1_penalizing_untracked
    from eval_looming import _cohen_kappa_and_f1
    from eval_physical_plausibility import dist_outside_hbox, dist_outside_rect

    mr_df = pd.read_csv(ws / "benchmark_results/multirater_consensus/tier2_multirater_table.csv")

    # ======================================================================
    # 1. Open Field Tier 2 (n = 66)
    # ======================================================================
    print("[Eval-Ext] 1/4 Evaluating Open Field Tier 2 (n=66)...")
    of_merged, of_con, of_r23, of_per_r = _load_3rater_consensus(ws / "open_field/benchmark_results/tier2_blinded", ("mouse_torso",))
    of_pxcm = pd.to_numeric(of_merged["px_per_cm"], errors="coerce").to_numpy(float)
    of_sa = pd.read_csv(ext_dir / "open_field_tier2_sa.csv")
    assert len(of_sa) == len(of_merged)

    of_spec_st = _score_err(
        pd.to_numeric(of_merged["spec_mouse_torso_px_x"], errors="coerce").to_numpy(float),
        pd.to_numeric(of_merged["spec_mouse_torso_px_y"], errors="coerce").to_numpy(float),
        *of_con["mouse_torso"], of_pxcm,
    )
    of_dlc_st = _score_err(
        pd.to_numeric(of_merged["dlc_mouse_torso_px_x"], errors="coerce").to_numpy(float),
        pd.to_numeric(of_merged["dlc_mouse_torso_px_y"], errors="coerce").to_numpy(float),
        *of_con["mouse_torso"], of_pxcm,
    )
    of_nf_st = _score_err(*of_per_r["mouse_torso"]["rater2"], *of_per_r["mouse_torso"]["rater3"], of_pxcm)

    mr_of = mr_df[(mr_df["assay"] == "open_field") & (mr_df["landmark"] == "mouse_torso")].iloc[0]
    assert abs(of_spec_st["rmse_cm"] - float(mr_of["spec2track_rmse_vs_con"])) <= 0.001
    assert abs(of_dlc_st["rmse_cm"] - float(mr_of["dlc_rmse_vs_con"])) <= 0.001
    assert abs(of_nf_st["rmse_cm"] - float(mr_of["noise_r2_r3_rmse"])) <= 0.001

    # Calibrate Open Field sessions referenced in Tier 2
    tof = eof._resolve_openfield_module(ws / "open_field")
    of_cals: Dict[str, Any] = {}
    for sname in sorted(of_merged["video_folder"].unique()):
        sdir = ws / "open_field" / sname
        meta = json.loads((sdir / "dlc_metadata.json").read_text(encoding="utf-8"))
        vp = sdir / str(meta.get("video_file", "OpenField_concatenated.mp4"))
        cap = cv2.VideoCapture(str(vp))
        w, h, nf = int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
        cap.release()
        bg_d, bg_l, *_ = tof.sample_backgrounds(vp, nf, w, h, n_samples=120)
        of_cals[sname] = tof.calibrate_arena(bg_d, bg_l)

    def _of_oob_counts(px_x: np.ndarray, px_y: np.ndarray) -> Tuple[int, float]:
        oob = 0
        mx_out = 0.0
        for i, row in of_merged.iterrows():
            if np.isfinite(px_x[i]) and np.isfinite(px_y[i]):
                cal = of_cals[str(row["video_folder"])]
                wxy = tof.unproject_img_to_world(np.array([[px_x[i], px_y[i]]]), cal.params, z_plane=tof.MOUSE_Z_CM)[0]
                d = float(dist_outside_rect(np.array([wxy[0]]), np.array([wxy[1]]), 50.0, 50.0)[0])
                mx_out = max(mx_out, d)
                if d > 1.5:
                    oob += 1
        return oob, round(mx_out, 2)

    of_res: Dict[str, Any] = {
        "n_items": len(of_merged),
        "Spec2Track": {**of_spec_st, "oob_gt_1p5cm": _of_oob_counts(of_merged["spec_mouse_torso_px_x"].to_numpy(float), of_merged["spec_mouse_torso_px_y"].to_numpy(float))[0]},
        "DLC (L>=0.6)": {**of_dlc_st, "oob_gt_1p5cm": _of_oob_counts(of_merged["dlc_mouse_torso_px_x"].to_numpy(float), of_merged["dlc_mouse_torso_px_y"].to_numpy(float))[0]},
        "Noise floor (R2 vs R3)": of_nf_st,
        "SuperAnimal": {},
    }
    for thr_lbl, thr in [("raw", 0.0), ("L>=0.1", 0.1), ("L>=0.6", 0.6)]:
        kp_d = _sa_head_and_torso(of_sa, thr)
        mcx, mcy = kp_d["mouse_center"]
        etx, ety = kp_d["ear_tail"]
        oob_n, oob_max = _of_oob_counts(mcx, mcy)
        # Light state split
        by_light = {}
        for ls in ("OFF", "ON"):
            lm_m = (of_merged["light_state"].astype(str) == ls).to_numpy()
            by_light[ls] = _score_err(mcx[lm_m], mcy[lm_m], of_con["mouse_torso"][0][lm_m], of_con["mouse_torso"][1][lm_m], of_pxcm[lm_m])
        of_res["SuperAnimal"][thr_lbl] = {
            "mouse_center": _score_err(mcx, mcy, *of_con["mouse_torso"], of_pxcm),
            "mouse_center_vs_r2r3": _score_err(mcx, mcy, *of_r23["mouse_torso"], of_pxcm),
            "ear_tail": _score_err(etx, ety, *of_con["mouse_torso"], of_pxcm),
            "oob_gt_1p5cm": oob_n,
            "max_out_cm": oob_max,
            "by_light_state": by_light,
        }

    # ======================================================================
    # 2. H-Box Tier 2 (n = 60) + not_present Phantoms (n = 60)
    # ======================================================================
    print("[Eval-Ext] 2/4 Evaluating H-Box Tier 2 (n=60) & not_present phantoms (n=60)...")
    hb_merged, hb_con, hb_r23, hb_per_r = _load_3rater_consensus(ws / "h_box/benchmark_results/tier2_blinded", ("mouse_torso",))
    hb_pxcm = pd.to_numeric(hb_merged["px_per_cm"], errors="coerce").to_numpy(float)
    hb_sa = pd.read_csv(ext_dir / "h_box_tier2_sa.csv")
    assert len(hb_sa) == len(hb_merged)

    hb_spec_st = _score_err(
        pd.to_numeric(hb_merged["spec_mouse_torso_px_x"], errors="coerce").to_numpy(float),
        pd.to_numeric(hb_merged["spec_mouse_torso_px_y"], errors="coerce").to_numpy(float),
        *hb_con["mouse_torso"], hb_pxcm,
    )
    hb_dlc_st = _score_err(
        pd.to_numeric(hb_merged["dlc_mouse_torso_px_x"], errors="coerce").to_numpy(float),
        pd.to_numeric(hb_merged["dlc_mouse_torso_px_y"], errors="coerce").to_numpy(float),
        *hb_con["mouse_torso"], hb_pxcm,
    )
    hb_nf_st = _score_err(*hb_per_r["mouse_torso"]["rater2"], *hb_per_r["mouse_torso"]["rater3"], hb_pxcm)

    mr_hb = mr_df[(mr_df["assay"] == "h_box") & (mr_df["landmark"] == "mouse_torso")].iloc[0]
    assert abs(hb_spec_st["rmse_cm"] - float(mr_hb["spec2track_rmse_vs_con"])) <= 0.001
    assert abs(hb_dlc_st["rmse_cm"] - float(mr_hb["dlc_rmse_vs_con"])) <= 0.001
    assert abs(hb_nf_st["rmse_cm"] - float(mr_hb["noise_r2_r3_rmse"])) <= 0.001

    th = eh._resolve_hbox_module(ws / "h_box")
    ref_bg = ws / "h_box/hbox_reference_bg.png"
    hb_cals: Dict[str, Any] = {}
    for sname in sorted(hb_merged["video_folder"].unique()):
        sdir = ws / "h_box" / sname
        vid = [p for p in sdir.iterdir() if p.is_file() and not p.name.startswith("._") and "_tracked" not in p.stem and p.suffix.lower() in {".avi", ".mp4"}][0]
        sx_px, sy_px, _ = eh._get_session_shift(th, sdir, vid, ref_bg)
        hb_cals[sname] = th.calibrate_camera(sx_px, sy_px)

    def _hb_world_and_zones(px_x: np.ndarray, px_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
        n = len(px_x)
        wx = np.full(n, np.nan)
        wy = np.full(n, np.nan)
        zones = np.array(["untracked"] * n, dtype=object)
        oob = 0
        mx_out = 0.0
        for i, row in hb_merged.iterrows():
            if np.isfinite(px_x[i]) and np.isfinite(px_y[i]):
                cal = hb_cals[str(row["video_folder"])]
                ux, uy = eh.unproject_hbox_pixels(np.array([px_x[i]]), np.array([px_y[i]]), np.array([1.0]), 0.0, cal, th.MOUSE_CENTROID_Z_CM)
                wx[i], wy[i] = ux[0], uy[0]
                if np.isfinite(wx[i]) and np.isfinite(wy[i]):
                    d = float(dist_outside_hbox(np.array([wx[i]]), np.array([wy[i]]))[0])
                    mx_out = max(mx_out, d)
                    if d > 1.5:
                        oob += 1
                    zones[i] = "refuge" if wx[i] < 20.0 else ("corridor" if wx[i] <= 55.0 else "feeding_zone")
        return wx, wy, zones, oob, round(mx_out, 2)

    _, _, h_zones_gt, _, _ = _hb_world_and_zones(*hb_con["mouse_torso"])
    _, _, sp_zones, sp_oob, _ = _hb_world_and_zones(hb_merged["spec_mouse_torso_px_x"].to_numpy(float), hb_merged["spec_mouse_torso_px_y"].to_numpy(float))
    _, _, dl_zones, dl_oob, _ = _hb_world_and_zones(hb_merged["dlc_mouse_torso_px_x"].to_numpy(float), hb_merged["dlc_mouse_torso_px_y"].to_numpy(float))

    z_labels = ("refuge", "corridor", "feeding_zone")
    hb_res: Dict[str, Any] = {
        "n_items": len(hb_merged),
        "n_consensus_valid": int(np.sum(np.isin(h_zones_gt, z_labels))),
        "Spec2Track": {
            **hb_spec_st,
            "oob_gt_1p5cm": sp_oob,
            "zone_acc_all": _macro_f1_all(h_zones_gt, sp_zones, z_labels)[0],
            "zone_f1_all": _macro_f1_all(h_zones_gt, sp_zones, z_labels)[1],
        },
        "DLC (L>=0.6)": {
            **hb_dlc_st,
            "oob_gt_1p5cm": dl_oob,
            "zone_acc_all": _macro_f1_all(h_zones_gt, dl_zones, z_labels)[0],
            "zone_f1_all": _macro_f1_all(h_zones_gt, dl_zones, z_labels)[1],
        },
        "Noise floor (R2 vs R3)": hb_nf_st,
        "SuperAnimal": {},
    }
    for thr_lbl, thr in [("raw", 0.0), ("L>=0.1", 0.1), ("L>=0.6", 0.6)]:
        kp_d = _sa_head_and_torso(hb_sa, thr)
        mcx, mcy = kp_d["mouse_center"]
        etx, ety = kp_d["ear_tail"]
        _, _, sa_zones, oob_n, oob_max = _hb_world_and_zones(mcx, mcy)
        acc_all, f1_all = _macro_f1_all(h_zones_gt, sa_zones, z_labels)
        acc_val, f1_val, kap_val = _cohen_kappa_and_f1(h_zones_gt, sa_zones, z_labels)
        by_light = {}
        for ls in ("OFF", "ON"):
            lm_m = (hb_merged["light_state"].astype(str) == ls).to_numpy()
            by_light[ls] = _score_err(mcx[lm_m], mcy[lm_m], hb_con["mouse_torso"][0][lm_m], hb_con["mouse_torso"][1][lm_m], hb_pxcm[lm_m])
        hb_res["SuperAnimal"][thr_lbl] = {
            "mouse_center": _score_err(mcx, mcy, *hb_con["mouse_torso"], hb_pxcm),
            "mouse_center_vs_r2r3": _score_err(mcx, mcy, *hb_r23["mouse_torso"], hb_pxcm),
            "ear_tail": _score_err(etx, ety, *hb_con["mouse_torso"], hb_pxcm),
            "oob_gt_1p5cm": oob_n,
            "max_out_cm": oob_max,
            "zone_acc_all": acc_all,
            "zone_f1_all": f1_all,
            "zone_acc_valid_only": acc_val,
            "zone_f1_valid_only": f1_val,
            "zone_kappa_valid_only": kap_val,
            "by_light_state": by_light,
        }

    # H-Box not_present phantom audit
    np_sa = pd.read_csv(ext_dir / "h_box_not_present_sa.csv")
    np_man = pd.read_csv(ext_dir / "h_box_not_present_manifest.csv")
    np_audit: Dict[str, Any] = {"n_empty_frames": int(len(np_sa)), "n_sessions": int(np_man["session"].nunique())}
    for thr_lbl, thr in [("raw", 0.0), ("L>=0.1", 0.1), ("L>=0.6", 0.6)]:
        mcx, mcy = _sa_kp(np_sa, "mouse_center", thr)
        det = np.isfinite(mcx) & np.isfinite(mcy)
        np_audit[thr_lbl] = {
            "n_phantom_detections": int(det.sum()),
            "phantom_pct": round(100.0 * float(det.mean()), 2),
        }
    hb_res["not_present_phantom_audit"] = np_audit

    # ======================================================================
    # 3. Grayscale Looming (video_adapt=True vs video_adapt=False vs raw RGB)
    # ======================================================================
    print("[Eval-Ext] 3/4 Evaluating Looming grayscale + video_adapt=True...")
    lm_merged, lm_con, lm_r23, _ = _load_3rater_consensus(ws / "looming/benchmark_results/tier2_blinded", ("mouse_torso", "mouse_head"))
    lm_pxcm = pd.to_numeric(lm_merged["px_per_cm"], errors="coerce").to_numpy(float)
    lm_adapt_sa = pd.read_csv(ext_dir / "looming_luma_gray_adapt_tier2_sa.csv")
    assert len(lm_adapt_sa) == len(lm_merged)

    sessions_all = load_all_sessions(ws, fdir)
    lm_sessions = {k: v for k, v in sessions_all.items() if v["assay"] == "looming"}

    # Ground-truth shelter mask on Looming Tier 2
    in_shelter_gt = np.zeros(len(lm_merged), dtype=bool)
    h_zone_lm = np.array(["untracked"] * len(lm_merged), dtype=object)
    for i, row in lm_merged.iterrows():
        s = lm_sessions[str(row["video_folder"])]
        wx, wy = _unproj_safe(s["mod"], s["cal"].params, np.array([lm_con["mouse_torso"][0][i]]), np.array([lm_con["mouse_torso"][1][i]]), s["z_pred"])
        in_sh = float(np.hypot(wx[0] - s["shelter_xy"][0], wy[0] - s["shelter_xy"][1])) <= (s["shelter_r_cm"] + 0.8)
        in_shelter_gt[i] = in_sh
        h_zone_lm[i] = "shelter" if in_sh else "open"

    lm_adapt_res: Dict[str, Any] = {"n_items": len(lm_merged), "n_shelter": int(in_shelter_gt.sum()), "thresholds": {}}
    for thr_lbl, thr in [("raw", 0.0), ("L>=0.1", 0.1), ("L>=0.6", 0.6)]:
        kp_d = _sa_head_and_torso(lm_adapt_sa, thr)
        mcx, mcy = kp_d["mouse_center"]
        etx, ety = kp_d["ear_tail"]
        ehx, ehy = kp_d["head"]
        oob_n = 0
        mx_out = 0.0
        m_zone = np.array(["untracked"] * len(lm_merged), dtype=object)
        for i, row in lm_merged.iterrows():
            if np.isfinite(mcx[i]) and np.isfinite(mcy[i]):
                s = lm_sessions[str(row["video_folder"])]
                wx, wy = _unproj_safe(s["mod"], s["cal"].params, np.array([mcx[i]]), np.array([mcy[i]]), s["z_pred"])
                dout = float(dist_outside_rect(wx, wy, 60.0, 20.0)[0])
                mx_out = max(mx_out, dout)
                if dout > 1.5:
                    oob_n += 1
                in_sh = float(np.hypot(wx[0] - s["shelter_xy"][0], wy[0] - s["shelter_xy"][1])) <= (s["shelter_r_cm"] + 0.8)
                m_zone[i] = "shelter" if in_sh else "open"
        miss = ~(np.isfinite(mcx) & np.isfinite(mcy))
        _, sh_f1 = _zone_f1_penalizing_untracked(h_zone_lm, m_zone, ("open", "shelter"))
        lm_adapt_res["thresholds"][thr_lbl] = {
            "mouse_torso_mc": _score_err(mcx, mcy, *lm_con["mouse_torso"], lm_pxcm),
            "mouse_torso_mc_vs_r2r3": _score_err(mcx, mcy, *lm_r23["mouse_torso"], lm_pxcm),
            "mouse_torso_et": _score_err(etx, ety, *lm_con["mouse_torso"], lm_pxcm),
            "mouse_head": _score_err(ehx, ehy, *lm_con["mouse_head"], lm_pxcm),
            "oob_gt_1p5cm": oob_n,
            "max_out_cm": round(mx_out, 2),
            "n_miss_in_shelter": int((miss & in_shelter_gt).sum()),
            "n_miss_open": int((miss & ~in_shelter_gt).sum()),
            "shelter_f1_all": sh_f1,
        }

    # Load previous grayscale diagnostic + unified tier2_foundation_summary.csv
    diag_gray = json.loads((fdir / "superanimal_looming_grayscale_diagnostic.json").read_text(encoding="utf-8"))
    t2_fm = pd.read_csv(fdir / "tier2_foundation_summary.csv")
    t2_con = t2_fm[t2_fm["truth_ref"] == "consensus_3rater"]
    t2_nf = t2_fm[(t2_fm["truth_ref"] == "noise_floor") & (t2_fm["method"] == "Noise floor (R2 vs R3)")]

    # Compute Tier 2 OOB > 1.5 cm at L >= 0.6 for Spec2Track, DLC, SAM2 on Looming & Predation Mouse
    def _tier2_loom_oob(m_lbl: str, mname: str, thr: float) -> Tuple[int, float]:
        oob = 0
        n_val = 0
        for i, row in lm_merged.iterrows():
            s = lm_sessions[str(row["video_folder"])]
            from eval_foundation_models import extract_method_arrays
            arr = extract_method_arrays(s, mname, thr)
            pos = int(np.searchsorted(s["frames"], int(row["frame"])))
            tx, ty = float(arr["torso_cm"][0][pos]), float(arr["torso_cm"][1][pos])
            if np.isfinite(tx) and np.isfinite(ty):
                n_val += 1
                if float(dist_outside_rect(np.array([tx]), np.array([ty]), 60.0, 20.0)[0]) > 1.5:
                    oob += 1
        return oob, round(100.0 * oob / max(1, n_val), 2) if n_val else 0.0

    # Pre-cache Looming & Predation mouse OOB on Tier 2 frames
    from eval_foundation_models import extract_method_arrays
    lm_sp_oob, lm_sp_oob_pct = _tier2_loom_oob("Spec2Track", "Spec2Track", 0.0)
    lm_dl_oob, lm_dl_oob_pct = _tier2_loom_oob("DLC", "DLC", 0.6)

    pred_merged, _, _, _ = _load_3rater_consensus(ws / "predation/benchmark_results/tier2_blinded", ("predator_torso",))
    pm_mask = (pred_merged["species"].astype(str) == "mouse").to_numpy()
    pm_rows = pred_merged.loc[pm_mask].reset_index(drop=True)
    pm_oob: Dict[str, Tuple[int, float]] = {}
    for m_lbl, mname, thr in [("Spec2Track", "Spec2Track", 0.0), ("DLC (L>=0.6)", "DLC", 0.6), ("SuperAnimal (L>=0.6)", "SuperAnimal_mc", 0.6)]:
        oob = 0
        nv = 0
        for _, row in pm_rows.iterrows():
            s = sessions_all[str(row["video_folder"])]
            arr = extract_method_arrays(s, mname, thr)
            pos = int(np.searchsorted(s["frames"], int(row["frame"])))
            tx, ty = float(arr["predator_torso_cm"][0][pos]), float(arr["predator_torso_cm"][1][pos])
            if np.isfinite(tx) and np.isfinite(ty):
                nv += 1
                if float(dist_outside_rect(np.array([tx]), np.array([ty]), 45.0, 38.0)[0]) > 1.5:
                    oob += 1
        pm_oob[m_lbl] = (oob, round(100.0 * oob / max(1, nv), 2) if nv else 0.0)

    # ======================================================================
    # 4. Unified All-4-Top-View-Mouse-Assays Summary + Figure
    # ======================================================================
    print("[Eval-Ext] 4/4 Building unified summary table & publication figure...")

    def _fm_row(assay: str, cohort: str, lm: str, method: str) -> Dict[str, Any]:
        sub = t2_con[(t2_con["assay"] == assay) & (t2_con["cohort"] == cohort) & (t2_con["landmark"] == lm) & (t2_con["method"] == method)]
        if not len(sub):
            return {"n_human_valid": 0, "n_valid": 0, "coverage_pct": 0.0}
        r = sub.iloc[0]
        return {
            "n_human_valid": int(r["n_human_valid"]),
            "n_valid": int(r["n_valid"]),
            "coverage_pct": float(r["coverage_pct"]),
            "median_err_cm": float(r["median_err_cm"]) if pd.notna(r["median_err_cm"]) else None,
            "rmse_cm": float(r["rmse_cm"]) if pd.notna(r["rmse_cm"]) else None,
            "p95_err_cm": float(r["p95_err_cm"]) if pd.notna(r["p95_err_cm"]) else None,
        }

    def _nf_rmse(assay: str, cohort: str, lm: str) -> Optional[float]:
        sub = t2_nf[(t2_nf["assay"] == assay) & (t2_nf["cohort"] == cohort) & (t2_nf["landmark"] == lm)]
        return float(sub.iloc[0]["rmse_cm"]) if len(sub) else None

    # Build unified rows for plotting & CSV
    summary_rows: List[Dict[str, Any]] = []

    def _add_task_rows(
        task_id: str,
        task_label: str,
        nf_rmse: float,
        entries: List[Tuple[str, Dict[str, Any], int]],
    ) -> None:
        for m_lbl, st, oob_n in entries:
            nv = int(st.get("n_valid", 0))
            nh = int(st.get("n_human_valid", 0))
            cov = float(st.get("coverage_pct", 0.0))
            summary_rows.append({
                "task_id": task_id,
                "task_label": task_label,
                "method": m_lbl,
                "n_human_valid": nh,
                "n_valid": nv,
                "coverage_pct": cov,
                "missing_pct": round(100.0 - cov, 2),
                "median_err_cm": st.get("median_err_cm"),
                "rmse_cm": st.get("rmse_cm"),
                "p95_err_cm": st.get("p95_err_cm"),
                "oob_gt_1p5cm_n": int(oob_n),
                "oob_gt_1p5cm_pct_valid": round(100.0 * oob_n / max(1, nv), 2) if nv > 0 else None,
                "r2_r3_noise_floor_rmse_cm": round(float(nf_rmse), 4),
            })

    lm_nf = _nf_rmse("Looming", "Mouse (n=72)", "mouse_torso")
    lm_sp = _fm_row("Looming", "Mouse (n=72)", "mouse_torso", "Spec2Track")
    lm_dl = _fm_row("Looming", "Mouse (n=72)", "mouse_torso", "DLC (L>=0.6)")

    # Task 1: Looming (Raw RGB)
    _add_task_rows("looming_raw", "Looming\n(Raw RGB)", lm_nf, [
        ("Spec2Track", lm_sp, lm_sp_oob),
        ("DLC (L>=0.6)", lm_dl, lm_dl_oob),
        ("SuperAnimal (L>=0.1)", _fm_row("Looming", "Mouse (n=72)", "mouse_torso", "SuperAnimal (L>=0.1)"), 0),
        ("SuperAnimal (L>=0.6)", _fm_row("Looming", "Mouse (n=72)", "mouse_torso", "SuperAnimal (L>=0.6)"), 0),
    ])

    # Task 2: Looming (Grayscale luma_gray, video_adapt=False)
    lg_t = diag_gray["variants"]["luma_gray"]["thresholds"]
    lg_sp = diag_gray["variants"]["luma_gray"]["spatial_audit"]
    _add_task_rows("looming_gray", "Looming\n(Grayscale)", lm_nf, [
        ("Spec2Track", lm_sp, lm_sp_oob),
        ("DLC (L>=0.6)", lm_dl, lm_dl_oob),
        ("SuperAnimal (L>=0.1)", lg_t["L>=0.1"]["mouse_torso_mc"], lg_sp["L>=0.1"]["n_oob_gt_1p5cm"]),
        ("SuperAnimal (L>=0.6)", lg_t["L>=0.6"]["mouse_torso_mc"], lg_sp["L>=0.6"]["n_oob_gt_1p5cm"]),
    ])

    # Task 3: Looming (Grayscale luma_gray + video_adapt=True)
    _add_task_rows("looming_gray_adapt", "Looming\n(Gray+Adapt)", lm_nf, [
        ("Spec2Track", lm_sp, lm_sp_oob),
        ("DLC (L>=0.6)", lm_dl, lm_dl_oob),
        ("SuperAnimal (L>=0.1)", lm_adapt_res["thresholds"]["L>=0.1"]["mouse_torso_mc"], lm_adapt_res["thresholds"]["L>=0.1"]["oob_gt_1p5cm"]),
        ("SuperAnimal (L>=0.6)", lm_adapt_res["thresholds"]["L>=0.6"]["mouse_torso_mc"], lm_adapt_res["thresholds"]["L>=0.6"]["oob_gt_1p5cm"]),
    ])

    # Task 4: Open Field
    _add_task_rows("open_field", "Open Field\n(640x480)", of_nf_st["rmse_cm"], [
        ("Spec2Track", of_res["Spec2Track"], of_res["Spec2Track"]["oob_gt_1p5cm"]),
        ("DLC (L>=0.6)", of_res["DLC (L>=0.6)"], of_res["DLC (L>=0.6)"]["oob_gt_1p5cm"]),
        ("SuperAnimal (L>=0.1)", of_res["SuperAnimal"]["L>=0.1"]["mouse_center"], of_res["SuperAnimal"]["L>=0.1"]["oob_gt_1p5cm"]),
        ("SuperAnimal (L>=0.6)", of_res["SuperAnimal"]["L>=0.6"]["mouse_center"], of_res["SuperAnimal"]["L>=0.6"]["oob_gt_1p5cm"]),
    ])

    # Task 5: H-Box
    _add_task_rows("h_box", "H-Box\n(1000x300)", hb_nf_st["rmse_cm"], [
        ("Spec2Track", hb_res["Spec2Track"], hb_res["Spec2Track"]["oob_gt_1p5cm"]),
        ("DLC (L>=0.6)", hb_res["DLC (L>=0.6)"], hb_res["DLC (L>=0.6)"]["oob_gt_1p5cm"]),
        ("SuperAnimal (L>=0.1)", hb_res["SuperAnimal"]["L>=0.1"]["mouse_center"], hb_res["SuperAnimal"]["L>=0.1"]["oob_gt_1p5cm"]),
        ("SuperAnimal (L>=0.6)", hb_res["SuperAnimal"]["L>=0.6"]["mouse_center"], hb_res["SuperAnimal"]["L>=0.6"]["oob_gt_1p5cm"]),
    ])

    # Task 6: Predation (Mouse)
    _add_task_rows("pred_mouse", "Predation\n(Mouse)", _nf_rmse("Predation", "Mouse (n=40)", "predator_torso"), [
        ("Spec2Track", _fm_row("Predation", "Mouse (n=40)", "predator_torso", "Spec2Track"), pm_oob["Spec2Track"][0]),
        ("DLC (L>=0.6)", _fm_row("Predation", "Mouse (n=40)", "predator_torso", "DLC (L>=0.6)"), pm_oob["DLC (L>=0.6)"][0]),
        ("SuperAnimal (L>=0.1)", _fm_row("Predation", "Mouse (n=40)", "predator_torso", "SuperAnimal (L>=0.1)"), pm_oob["SuperAnimal (L>=0.6)"][0]),
        ("SuperAnimal (L>=0.6)", _fm_row("Predation", "Mouse (n=40)", "predator_torso", "SuperAnimal (L>=0.6)"), pm_oob["SuperAnimal (L>=0.6)"][0]),
    ])

    # Task 7: Predation (Dunnart)
    _add_task_rows("pred_dunnart", "Predation\n(Dunnart)", _nf_rmse("Predation", "Dunnart (n=40)", "predator_torso"), [
        ("Spec2Track", _fm_row("Predation", "Dunnart (n=40)", "predator_torso", "Spec2Track"), 0),
        ("DLC (L>=0.6)", _fm_row("Predation", "Dunnart (n=40)", "predator_torso", "DLC (L>=0.6)"), 0),
        ("SuperAnimal (L>=0.1)", _fm_row("Predation", "Dunnart (n=40)", "predator_torso", "SuperAnimal (L>=0.1)"), 0),
        ("SuperAnimal (L>=0.6)", _fm_row("Predation", "Dunnart (n=40)", "predator_torso", "SuperAnimal (L>=0.6)"), 0),
    ])

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(fdir / "superanimal_all4_topview_summary.csv", index=False)

    full_payload = {
        "inference_metadata": json.loads((ext_dir / "inference_metadata.json").read_text(encoding="utf-8")),
        "open_field_tier2": of_res,
        "h_box_tier2": hb_res,
        "looming_luma_gray_adapt_tier2": lm_adapt_res,
        "looming_grayscale_diag_reference": diag_gray["variants"],
        "unified_table": summary_rows,
    }
    (fdir / "superanimal_all4_topview_summary.json").write_text(json.dumps(_sanitize(full_payload), indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Publication 2-Panel Figure: superanimal_topview_all4_assays.png
    # ------------------------------------------------------------------
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(19.2, 6.6), dpi=180)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.20, width_ratios=[1.36, 1.0])

    # Panel A: 3-Rater Consensus Torso RMSE across all 4 top-view assays (+ Dunnart)
    axA = fig.add_subplot(gs[0, 0])
    task_order = [
        ("looming_raw", "Looming\n(Raw RGB)"),
        ("looming_gray", "Looming\n(Grayscale)"),
        ("looming_gray_adapt", "Looming\n(Gray+Adapt)"),
        ("open_field", "Open Field\n(640x480)"),
        ("h_box", "H-Box\n(1000x300)"),
        ("pred_mouse", "Predation\n(Mouse)"),
        ("pred_dunnart", "Predation\n(Dunnart)"),
    ]
    m_order = ["Spec2Track", "DLC (L>=0.6)", "SuperAnimal (L>=0.1)", "SuperAnimal (L>=0.6)"]
    pal = {
        "Spec2Track": "#1B9E77",
        "DLC (L>=0.6)": "#D95F02",
        "SuperAnimal (L>=0.1)": "#7570B3",
        "SuperAnimal (L>=0.6)": "#54278F",
    }
    xA = np.arange(len(task_order))
    wA = 0.19
    y_cap = 4.20

    for mi, m_lbl in enumerate(m_order):
        offs = xA + (mi - 1.5) * wA
        vals, covs = [], []
        for tid, _ in task_order:
            sub = sum_df[(sum_df["task_id"] == tid) & (sum_df["method"] == m_lbl)]
            if len(sub) and pd.notna(sub.iloc[0]["rmse_cm"]):
                vals.append(float(sub.iloc[0]["rmse_cm"]))
                covs.append(float(sub.iloc[0]["coverage_pct"]))
            else:
                vals.append(np.nan)
                covs.append(0.0)
        disp = [min(v, y_cap - 0.12) if np.isfinite(v) else 0.0 for v in vals]
        bars = axA.bar(offs, disp, width=wA, color=pal[m_lbl], alpha=0.90)
        for j, (v, dv, cv, bar) in enumerate(zip(vals, disp, covs, bars)):
            if not np.isfinite(v):
                bar.set_alpha(0.0)
                axA.text(offs[j], 0.06, "0% det.", ha="center", va="bottom", fontsize=6.0, color="#555555", rotation=90)
            else:
                if v > y_cap - 0.15:
                    bx, by = offs[j], y_cap - 0.50
                    axA.add_patch(Polygon(
                        [[bx - wA * 0.55, by - 0.09], [bx + wA * 0.55, by + 0.03], [bx + wA * 0.55, by + 0.15], [bx - wA * 0.55, by + 0.03]],
                        closed=True, facecolor="white", edgecolor="#333333", linewidth=0.7, zorder=5,
                    ))
                    txt = f"{v:.2f}!" if cv >= 99.5 else f"{v:.2f}!\n{cv:.0f}%"
                else:
                    txt = f"{v:.2f}" if cv >= 99.5 else f"{v:.2f}\n{cv:.0f}%"
                axA.text(
                    offs[j], dv + 0.06, txt, ha="center", va="bottom", fontsize=5.8, zorder=7,
                    bbox=dict(boxstyle="square,pad=0.02", facecolor="white", alpha=0.80, edgecolor="none"),
                )

    for j, (tid, _) in enumerate(task_order):
        nf_v = float(sum_df[sum_df["task_id"] == tid]["r2_r3_noise_floor_rmse_cm"].iloc[0])
        axA.plot([xA[j] - 2.05 * wA, xA[j] + 2.05 * wA], [nf_v, nf_v], ls="--", lw=1.35, color="#334155", zorder=5)

    hA = [Patch(facecolor=pal[m], alpha=0.90, label=m) for m in m_order]
    hA.append(Line2D([0], [0], color="#334155", ls="--", lw=1.35, label="R2–R3 floor (RMSE)"))
    axA.set_ylim(0, 4.75)
    axA.set_xticks(xA)
    axA.set_xticklabels([t[1] for t in task_order], fontsize=8.0)
    axA.set_ylabel("Torso Error vs. 3-Rater Consensus (RMSE, cm)")
    axA.set_title("A. Torso Accuracy & Coverage Across All 4 Top-View Assays (+ Dunnart)", fontweight="bold", fontsize=10.5)
    axA.legend(handles=hA, frameon=False, fontsize=7.6, loc="upper right", ncol=2)
    axA.grid(axis="y", alpha=0.25)

    # Panel B: Physical & Contextual Failure Audit at L >= 0.6 (OOB > 1.5 cm % & Missing %)
    axB = fig.add_subplot(gs[0, 1])
    b_tasks = [
        ("looming_raw", "Looming\n(Raw RGB)"),
        ("looming_gray", "Looming\n(Gray)"),
        ("looming_gray_adapt", "Loom\n(Adapt)"),
        ("open_field", "Open\nField"),
        ("h_box", "H-Box"),
        ("pred_mouse", "Pred.\nMouse"),
    ]
    b_methods = [
        ("Spec2Track", "#1B9E77"),
        ("DLC (L>=0.6)", "#D95F02"),
        ("SuperAnimal (L>=0.6)", "#54278F"),
    ]
    xB = np.arange(len(b_tasks))
    wB = 0.24
    for mi, (m_lbl, col) in enumerate(b_methods):
        offs = xB + (mi - 1.0) * wB
        oob_vals, miss_vals = [], []
        for tid, _ in b_tasks:
            sub = sum_df[(sum_df["task_id"] == tid) & (sum_df["method"] == m_lbl)].iloc[0]
            ov = float(sub["oob_gt_1p5cm_pct_valid"]) if pd.notna(sub["oob_gt_1p5cm_pct_valid"]) else np.nan
            mv = float(sub["missing_pct"])
            oob_vals.append(ov)
            miss_vals.append(mv)
        # Plot Missing % (light hatched) behind and OOB % (solid) in front, or stacked: Missing % + OOB-of-total %
        # Show Missing % (light) and OOB % of valid (solid) side-by-side? Stacked failure % of all frames is cleaner:
        # Failure frames = missing_frames + in-valid OOB frames!
        fail_oob_tot = []
        for tid, _ in b_tasks:
            sub = sum_df[(sum_df["task_id"] == tid) & (sum_df["method"] == m_lbl)].iloc[0]
            nh = float(sub["n_human_valid"])
            fail_oob_tot.append(100.0 * float(sub["oob_gt_1p5cm_n"]) / max(1.0, nh))

        axB.bar(offs, miss_vals, width=wB, color=col, alpha=0.35, edgecolor=col, hatch="///", lw=0.8)
        axB.bar(offs, fail_oob_tot, bottom=miss_vals, width=wB, color=col, alpha=0.92, edgecolor="black", lw=0.5)
        for j, (mv, ov_tot, ov_val) in enumerate(zip(miss_vals, fail_oob_tot, oob_vals)):
            tot_f = mv + ov_tot
            if tot_f > 0.2:
                lbl_s = f"{tot_f:.0f}%" if ov_tot < 0.5 else f"{mv:.0f}+{ov_tot:.0f}%"
                axB.text(offs[j], tot_f + 1.5, lbl_s, ha="center", va="bottom", fontsize=6.0, fontweight="bold" if ov_tot > 0 else "normal")
            else:
                axB.text(offs[j], 1.2, "0%", ha="center", va="bottom", fontsize=6.0, color=col, fontweight="bold")

    # Callout box for H-Box not_present phantom rate (n=60 sampled empty-arena frames)
    sa_np_06 = hb_res["not_present_phantom_audit"]["L>=0.6"]["phantom_pct"]
    sa_np_01 = hb_res["not_present_phantom_audit"]["L>=0.1"]["phantom_pct"]
    callout = (
        f"H-Box empty-arena 'not_present' phantoms:\n"
        f"  Spec2Track: 0.0% (0/3,129 full)\n"
        f"  DLC (L>=0.6): 41.6% (1,302/3,129 full)\n"
        f"  SuperAnimal (L>=0.6 / 0.1): {sa_np_06:.1f}% / {sa_np_01:.1f}% (n=60)"
    )
    axB.text(
        0.98, 0.96, callout, transform=axB.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.8),
    )

    hB = [Patch(facecolor=col, alpha=0.92, label=lbl) for lbl, col in b_methods]
    hB.append(Patch(facecolor="#CBD5E1", edgecolor="#475569", hatch="///", label="Missing / dropped (%)"))
    hB.append(Patch(facecolor="#475569", edgecolor="black", label="Out-of-arena >1.5cm (%)"))
    axB.set_ylim(0, 118)
    axB.set_xticks(xB)
    axB.set_xticklabels([t[1] for t in b_tasks], fontsize=8.0)
    axB.set_ylabel("Dropped + Out-of-Arena Frames (% of Tier 2)")
    axB.set_title("B. Dropout + Out-of-Arena Failures at L >= 0.6 (Top-View Mouse)", fontweight="bold", fontsize=10.5)
    axB.legend(handles=hB, frameon=False, fontsize=7.2, loc="upper left", bbox_to_anchor=(0.20, 0.99), ncol=1)
    axB.grid(axis="y", alpha=0.25)

    fig.suptitle("Extended SuperAnimal-TopViewMouse Evaluation Across All 4 Top-View Mouse Assays", fontsize=13, fontweight="bold", y=1.01)
    out_png = fdir / "superanimal_topview_all4_assays.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"[Eval-Ext] Wrote {fdir / 'superanimal_all4_topview_summary.csv'}")
    print(f"[Eval-Ext] Wrote {fdir / 'superanimal_all4_topview_summary.json'}")
    print(f"[Eval-Ext] Wrote {out_png}")


def main() -> int:
    p = argparse.ArgumentParser(description="Extended SuperAnimal-TopViewMouse benchmark across Open Field, H-Box, and Grayscale Looming.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-inference", action="store_true", help="Run SuperAnimal inference (use behavior_tracking_dlc env).")
    mode.add_argument("--evaluate", action="store_true", help="Evaluate against 3-rater truth & calibration (use behavior_tracking env).")
    p.add_argument("--workspace-dir", default=".")
    p.add_argument("--out-dir", default="benchmark_results/foundation_models/superanimal/tier2_extended")
    p.add_argument("--foundation-dir", default="benchmark_results/foundation_models")
    p.add_argument("--device", default="auto", help="auto, mps, cuda:0, cpu (for --run-inference).")
    args = p.parse_args()

    ws = Path(args.workspace_dir).resolve()
    ext_dir = Path(args.out_dir).resolve()
    fdir = Path(args.foundation_dir).resolve()

    if args.run_inference:
        run_inference(ws, ext_dir, args.device)
    else:
        run_evaluation(ws, ext_dir, fdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
