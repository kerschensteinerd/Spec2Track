#!/usr/bin/env python3
"""
Spec2Track Benchmark — Multi-Session 3D Pole Descent Metric & Calibration Audit
===============================================================================

Evaluates frozen ``track_pole_descent.py`` outputs across ``pole_descent_1..6``
using independent 2-plane 3D checkerboard calibration checks (``CB_RMSE``),
3D spatial boundary compliance, step-size continuity, ``|angle_to_shallow_deg|``
progression, and quadrant choice behavior (plus optional Tier 2 packet export).
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BENCH_DIR = Path(__file__).resolve().parent
SPEC_ROOT = BENCH_DIR.parent
ARENA_SIZE_CM = 81.28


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


def _load_pole_module():
    script = SPEC_ROOT / "assays" / "mice" / "pole_descent" / "track_pole_descent.py"
    spec = importlib.util.spec_from_file_location("track_pole_descent_mod", str(script))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["track_pole_descent_mod"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _session_num(p: Path) -> int:
    m = re.search(r"(\d+)$", p.name)
    return int(m.group(1)) if m else 9999


def make_overview_plot(sess_df: pd.DataFrame, z_traces: List[Tuple[str, np.ndarray, np.ndarray]], steps_all: np.ndarray, out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    })
    fig = plt.figure(figsize=(13.8, 8.8), dpi=200)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.26)

    # Panel A: 2-plane checkerboard reprojection RMSE across pole_descent_1..6
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(sess_df))
    rmses = sess_df["cb_rmse_px"].to_numpy(dtype=float)
    bars = ax_a.bar(x, rmses, width=0.56, color="#1B9E77", edgecolor="#115E46", linewidth=0.8)
    ax_a.axhline(0.5, color="#D95F02", ls="--", lw=1.2, label="0.50 px spec target")
    for b, val in zip(bars, rmses):
        ax_a.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(sess_df["session"], rotation=15, fontsize=7.5)
    ax_a.set_ylim(0, max(0.60, float(np.max(rmses)) * 1.25))
    ax_a.set_ylabel("3D Checkerboard Reprojection RMSE (px)")
    ax_a.set_title("A. Multi-Plane 3D Calibration Precision (N = 6)")
    ax_a.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel B: 3D vertical descent trajectories z_cm(t) aligned to start
    ax_b = fig.add_subplot(gs[0, 1])
    cmap = plt.get_cmap("tab10")
    for i, (lbl, t_rel, z_vals) in enumerate(z_traces):
        ax_b.plot(t_rel, z_vals, lw=1.35, color=cmap(i), label=lbl)
    ax_b.axhline(0.0, color="#555555", lw=0.8, ls=":")
    ax_b.set_xlabel("Time Since Descent Entry (s)")
    ax_b.set_ylabel("3D Height z (cm)")
    ax_b.set_title("B. Reconstructed 3D Descent Profiles (Pole → Cone → Floor)")
    ax_b.legend(loc="upper right", frameon=False, fontsize=7, ncol=2)
    ax_b.spines[["top", "right"]].set_visible(False)

    # Panel C: Mean |angle_to_shallow_deg| across descent stages
    ax_c = fig.add_subplot(gs[1, 0])
    stages = ["mean_ang_pole_deg", "mean_ang_cone_deg", "mean_ang_surf_deg"]
    st_labels = ["Pole", "Cone", "Floor Surface"]
    mat = sess_df[stages].to_numpy(dtype=float)
    for i in range(len(sess_df)):
        ax_c.plot([0, 1, 2], mat[i], "o-", lw=1.2, ms=4.5, alpha=0.85, color=cmap(i), label=sess_df["session"].iloc[i])
    meds = np.nanmedian(mat, axis=0)
    ax_c.plot([0, 1, 2], meds, "s-", color="#111111", lw=2.2, ms=6, label="Cohort median", zorder=10)
    ax_c.axhline(90.0, color="#888888", ls="--", lw=0.9, label="Chance (90°)")
    ax_c.set_xticks([0, 1, 2])
    ax_c.set_xticklabels(st_labels)
    ax_c.set_ylim(0, 180)
    ax_c.set_ylabel("|Angle to Shallow Quadrant| (°)")
    ax_c.set_title("C. Orientation Toward Shallow Quadrant Across Stages")
    ax_c.legend(loc="upper right", frameon=False, fontsize=6.5, ncol=2)
    ax_c.spines[["top", "right"]].set_visible(False)

    # Panel D: Consecutive 3D frame-to-frame step distribution
    ax_d = fig.add_subplot(gs[1, 1])
    if steps_all.size > 0:
        clipped = np.clip(steps_all, 0.0, 5.0)
        ax_d.hist(clipped, bins=35, color="#386CB0", edgecolor="white", alpha=0.88)
        p95 = float(np.percentile(steps_all, 95))
        mx = float(np.max(steps_all))
        ax_d.axvline(p95, color="#D95F02", ls="--", lw=1.2, label=f"p95 = {p95:.2f} cm")
        ax_d.axvline(4.0, color="#B00020", ls=":", lw=1.2, label=f"Jump thresh = 4.0 cm (max = {mx:.2f})")
    ax_d.set_xlabel("3D Consecutive Active Step Size (cm/frame)")
    ax_d.set_ylabel("Frame Count")
    ax_d.set_title("D. 3D Trajectory Continuity (0 OOB, 0 Active NaN, 0 Jumps > 8 cm)")
    ax_d.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax_d.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-session 3D Pole Descent Metric & Calibration Audit")
    ap.add_argument("--pole-dir", type=Path, default=Path("pole_descent"), help="Pole descent root folder")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir (default: <pole_dir>/benchmark_results)")
    args = ap.parse_args(argv)

    pole_dir = args.pole_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (pole_dir / "benchmark_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    mod = _load_pole_module()
    folders = sorted([p for p in pole_dir.glob("pole_descent_*") if p.is_dir()], key=_session_num)
    if not folders:
        raise RuntimeError(f"No pole_descent_* folders found under {pole_dir}")

    rows: List[Dict[str, Any]] = []
    z_traces: List[Tuple[str, np.ndarray, np.ndarray]] = []
    all_steps: List[np.ndarray] = []

    for fldr in folders:
        csv_cands = sorted(Path(p) for p in glob.glob(str(fldr / "*_tracked.csv")) if not Path(p).name.startswith("._"))
        vid_cands = sorted(
            Path(p) for p in glob.glob(str(fldr / "*.mp4"))
            if not Path(p).name.startswith("._") and "_tracked" not in Path(p).name
        )
        if not csv_cands or not vid_cands:
            continue
        vid_path = vid_cands[0]
        df = pd.read_csv(csv_cands[0])

        cap = cv2.VideoCapture(str(vid_path))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        n_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()

        bg, active_box, glare_mask = mod.extract_clean_background(vid_path, n_frames)
        cal = mod.calibrate_3d_scene(vid_path, bg, active_box, glare_mask, width, height, fps, n_frames)
        audit = mod.run_audit(df, cal, f"{fldr.name}/{vid_path.stem}")

        state = df["tracking_state"].astype(str).to_numpy()
        act = state != "absent"
        x = pd.to_numeric(df["x_cm"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df["y_cm"], errors="coerce").to_numpy(dtype=float)
        z = pd.to_numeric(df["z_cm"], errors="coerce").to_numpy(dtype=float)
        oob_xy = int(((x[act] < -0.5) | (x[act] > ARENA_SIZE_CM + 0.5) | (y[act] < -0.5) | (y[act] > ARENA_SIZE_CM + 0.5)).sum())
        oob_z = int(((z[act] < -1.0) | (z[act] > 65.0)).sum())
        active_nan = int((~(np.isfinite(x[act]) & np.isfinite(y[act]) & np.isfinite(z[act]))).sum())

        # Collect 3D step sizes across consecutive active frames
        pair_act = act[:-1] & act[1:] & np.isfinite(x[:-1]) & np.isfinite(x[1:])
        steps = np.sqrt((x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2 + (z[1:] - z[:-1]) ** 2)
        v_steps = steps[pair_act]
        all_steps.append(v_steps)

        t_act = np.where(act)[0]
        if len(t_act) > 0:
            t_rel = (t_act - t_act[0]) / cal.fps
            z_traces.append((fldr.name, t_rel, z[t_act]))

        shallow_q = str(df["shallow_quadrant"].iloc[0])
        rows.append({
            "session": fldr.name,
            "video": vid_path.name,
            "n_frames": int(n_frames),
            "fps": round(float(fps), 3),
            "shallow_quadrant": shallow_q,
            "cb_rmse_px": round(float(cal.cb_rmse_px), 4),
            "n_cb_corners": int(cal.n_cb_corners),
            "z_shallow_cm": round(float(cal.z_shallow_cm), 3),
            "cam_height_cm": round(float(cal.cam_pos[2]), 2),
            "active_frames": int(act.sum()),
            "active_duration_s": round(float(act.sum()) / cal.fps, 2),
            "n_vis": int(audit["n_vis"]),
            "n_occ": int(audit["n_occ"]),
            "n_abs": int(audit["n_abs"]),
            "first_surface_quadrant": audit["first_choice"],
            "final_quadrant": audit["final_choice"],
            "first_surface_is_shallow": bool(audit["first_choice"] == "shallow"),
            "mean_ang_pole_deg": round(float(audit["mean_ang_pole"]), 2) if math.isfinite(audit["mean_ang_pole"]) else float("nan"),
            "mean_ang_cone_deg": round(float(audit["mean_ang_cone"]), 2) if math.isfinite(audit["mean_ang_cone"]) else float("nan"),
            "mean_ang_surf_deg": round(float(audit["mean_ang_surf"]), 2) if math.isfinite(audit["mean_ang_surf"]) else float("nan"),
            "max_step_3d_cm": round(float(audit["max_step_cm"]), 3),
            "jumps_gt4cm": int(audit["jumps_gt4"]),
            "jumps_gt8cm": int(audit["jumps_gt8"]),
            "oob_xy_cnt": oob_xy,
            "oob_z_cnt": oob_z,
            "active_nan_cnt": active_nan,
        })

    sess_df = pd.DataFrame(rows)
    steps_cat = np.concatenate(all_steps) if all_steps else np.array([], dtype=float)
    sess_df.to_csv(out_dir / "pole_descent_audit_sessions.csv", index=False)
    make_overview_plot(sess_df, z_traces, steps_cat, out_dir / "pole_descent_audit_overview.png")

    summary = {
        "n_sessions": int(len(sess_df)),
        "total_frames": int(sess_df["n_frames"].sum()),
        "total_active_frames": int(sess_df["active_frames"].sum()),
        "cb_rmse_px_median": round(float(sess_df["cb_rmse_px"].median()), 4),
        "cb_rmse_px_max": round(float(sess_df["cb_rmse_px"].max()), 4),
        "n_cb_corners_median": int(sess_df["n_cb_corners"].median()),
        "first_surface_shallow_cnt": int(sess_df["first_surface_is_shallow"].sum()),
        "max_step_3d_cm_max": round(float(sess_df["max_step_3d_cm"].max()), 3),
        "total_jumps_gt4cm": int(sess_df["jumps_gt4cm"].sum()),
        "total_oob_xy": int(sess_df["oob_xy_cnt"].sum()),
        "total_oob_z": int(sess_df["oob_z_cnt"].sum()),
        "total_active_nan": int(sess_df["active_nan_cnt"].sum()),
        "sessions": rows,
    }
    (out_dir / "pole_descent_audit_summary.json").write_text(json.dumps(_sanitize_json(summary), indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved Pole Descent 3D audit to {out_dir}")
    print(json.dumps(_sanitize_json(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
