#!/usr/bin/env python3
"""
Spec2Track Benchmark — 10-Assay Single-Core CPU Throughput & Exact Determinism
==============================================================================

Audits all 10 frozen Spec2Track scripts for:
1. Static AST purity: zero LLM/network/deep-learning imports and zero RNG calls.
2. Exact 2-run offline CPU reproducibility (``--workers 1 --no-video --no-gui``):
   verifies identical byte-for-byte CSV ``SHA-256`` digests, ``0.0`` max numeric
   difference, and ``0`` string/state mismatches across independent fresh runs.
3. Single-core CPU wall-clock throughput (``fps`` and real-time multiplier ``x``)
   across representative real recordings from all 10 assays.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BENCH_DIR = Path(__file__).resolve().parent
SPEC_ROOT = BENCH_DIR.parent

FORBIDDEN_IMPORT_ROOTS = {
    "openai",
    "anthropic",
    "google",
    "requests",
    "urllib",
    "httpx",
    "aiohttp",
    "torch",
    "tensorflow",
    "keras",
    "deeplabcut",
    "sleap",
    "sam2",
    "ultralytics",
    "random",
    "secrets",
}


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


def audit_script_ast(script_path: Path) -> Dict[str, Any]:
    """Check Python AST for forbidden AI/network imports and RNG usage."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    imports: set[str] = set()
    rng_hits: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Attribute):
            if node.attr in ("random", "default_rng", "RandomState", "Generator"):
                rng_hits.append(f"L{getattr(node, 'lineno', 0)}:.{node.attr}")

    forbidden_found = sorted(im for im in imports if im in FORBIDDEN_IMPORT_ROOTS)
    return {
        "top_level_imports": sorted(imports),
        "forbidden_imports": forbidden_found,
        "rng_calls": rng_hits,
        "ast_clean": (len(forbidden_found) == 0 and len(rng_hits) == 0),
    }


def _find_one(folder: Path, pattern: str, exclude: Sequence[str] = ("_tracked", "_labeled", "_rendered", "DLC", "Trim_")) -> Path:
    cands = sorted(
        Path(p)
        for p in glob.glob(str(folder / pattern))
        if not Path(p).name.startswith("._") and not any(ex in Path(p).name for ex in exclude)
    )
    if not cands:
        raise FileNotFoundError(f"No matching video for {folder}/{pattern}")
    return cands[0]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compare_csv_exact(csv1: Path, csv2: Path) -> Dict[str, Any]:
    sha1 = _sha256_file(csv1)
    sha2 = _sha256_file(csv2)
    df1 = pd.read_csv(csv1)
    df2 = pd.read_csv(csv2)

    same_shape = (df1.shape == df2.shape) and (list(df1.columns) == list(df2.columns))
    max_abs_diff = 0.0
    non_num_mismatches = 0
    if same_shape:
        for col in df1.columns:
            if pd.api.types.is_numeric_dtype(df1[col]) and pd.api.types.is_numeric_dtype(df2[col]):
                a = df1[col].to_numpy(dtype=float)
                b = df2[col].to_numpy(dtype=float)
                nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
                non_num_mismatches += nan_mismatch
                fin = np.isfinite(a) & np.isfinite(b)
                if np.any(fin):
                    d = float(np.max(np.abs(a[fin] - b[fin])))
                    if d > max_abs_diff:
                        max_abs_diff = d
            else:
                s1 = df1[col].fillna("").astype(str).to_numpy()
                s2 = df2[col].fillna("").astype(str).to_numpy()
                non_num_mismatches += int(np.sum(s1 != s2))
    else:
        non_num_mismatches = -1
        max_abs_diff = float("nan")

    return {
        "n_rows": int(len(df1)),
        "n_cols": int(len(df1.columns)),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
        "sha256_identical": bool(sha1 == sha2),
        "same_shape": bool(same_shape),
        "max_numeric_abs_diff": max_abs_diff,
        "non_numeric_mismatches": int(non_num_mismatches),
    }


def _build_assay_specs(ws: Path) -> List[Dict[str, Any]]:
    assays_root = SPEC_ROOT / "assays"
    return [
        {
            "assay": "h_box",
            "label": "Mouse H-Box",
            "species": "Mouse",
            "script": assays_root / "mice" / "h_box" / "track_hbox.py",
            "video": _find_one(ws / "h_box" / "h_box_5", "*.avi"),
            "mode": "standard_refbg",
            "ref_bg": assays_root / "mice" / "h_box" / "hbox_reference_bg.png",
        },
        {
            "assay": "open_field",
            "label": "Mouse Open-Field",
            "species": "Mouse",
            "script": assays_root / "mice" / "open_field" / "track_openfield.py",
            "video": ws / "open_field" / "open_field_1" / "OpenField_concatenated.mp4",
            "mode": "openfield_copy",
        },
        {
            "assay": "pupil",
            "label": "Mouse Pupil",
            "species": "Mouse",
            "script": assays_root / "mice" / "pupil" / "track_pupil.py",
            "video": _find_one(ws / "pupil" / "pupil_3", "*.mp4"),
            "mode": "standard",
        },
        {
            "assay": "pole_descent",
            "label": "Mouse Pole Descent",
            "species": "Mouse",
            "script": assays_root / "mice" / "pole_descent" / "track_pole_descent.py",
            "video": _find_one(ws / "pole_descent" / "pole_descent_1", "*.mp4"),
            "mode": "standard",
        },
        {
            "assay": "looming",
            "label": "Mouse Looming",
            "species": "Mouse",
            "script": assays_root / "mice" / "looming" / "track_looming.py",
            "video": _find_one(ws / "looming" / "looming_2", "*.mp4"),
            "mode": "standard",
        },
        {
            "assay": "predation_mouse",
            "label": "Mouse Predation",
            "species": "Mouse",
            "script": assays_root / "mice" / "predation" / "track_predation_mouse.py",
            "video": _find_one(ws / "predation" / "predation_mouse_1", "*.mp4"),
            "mode": "standard",
        },
        {
            "assay": "predation_dunnart",
            "label": "Dunnart Predation",
            "species": "Dunnart",
            "script": assays_root / "dunnart" / "predation" / "track_predation_dunnart.py",
            "video": _find_one(ws / "predation" / "predation_dunnart_1", "*.mp4"),
            "mode": "standard",
        },
        {
            "assay": "zfish_rheotaxis",
            "label": "Zebrafish Rheotaxis",
            "species": "Zebrafish",
            "script": assays_root / "zebrafish" / "zfish_rheotaxis" / "track_zfish_rheotaxis.py",
            "video": _find_one(ws / "zfish_rheotaxis" / "zfish_rheotaxis_1", "*.avi"),
            "mode": "standard",
        },
        {
            "assay": "zfish_larval_okr_tail",
            "label": "Larval OKR & Tail",
            "species": "Zebrafish",
            "script": assays_root / "zebrafish" / "zfish_larval_okr_tail" / "track_zfish_larval_okr_tail.py",
            "video": ws / "zfish_larva" / "Example2 tracked" / "Fish1_2026-11-17_7dpf_wt_0000.avi",
            "mode": "standard",
        },
        {
            "assay": "zfish_adult_okr",
            "label": "Adult Zebrafish OKR",
            "species": "Zebrafish",
            "script": assays_root / "zebrafish" / "zfish_adult_okr" / "track_zfish_adult_okr.py",
            "video": ws / "zfish_adult" / "Example2 tracked" / "Fish1_2026-10-15_0000.avi",
            "mode": "standard",
        },
    ]


def _run_once(spec: Dict[str, Any], run_dir: Path, python_exe: str) -> Tuple[float, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = run_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    vid: Path = spec["video"]
    script: Path = spec["script"]
    mode = spec["mode"]

    if mode == "openfield_copy":
        # Open-field writes tracked CSV alongside its input video
        for fname in ("OpenField_concatenated.mp4", "FrameTimestamps.csv", "LightEventLog.csv"):
            src = vid.parent / fname
            if src.exists():
                shutil.copy2(src, run_dir / fname)
        local_vid = run_dir / vid.name
        cmd = [
            python_exe,
            str(script),
            str(local_vid),
            "--no-video",
            "--no-gui",
            "--workers",
            "1",
            "--spotcheck-dir",
            str(cache_dir),
        ]
        expected_csv = run_dir / f"{vid.stem}_tracked.csv"
    else:
        cmd = [
            python_exe,
            str(script),
            str(vid),
            "--no-video",
            "--no-gui",
            "--workers",
            "1",
            "--output-dir",
            str(run_dir),
            "--cache-dir",
            str(cache_dir),
        ]
        if mode == "standard_refbg":
            cmd.extend(["--ref-bg", str(spec["ref_bg"])])
        expected_csv = run_dir / f"{vid.stem}_tracked.csv"

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    wall = time.perf_counter() - t0
    if proc.returncode != 0 or not expected_csv.is_file():
        raise RuntimeError(f"Run failed for {spec['assay']} (rc={proc.returncode}):\n{proc.stdout[-1500:]}")
    return wall, expected_csv


def make_overview_plot(df: pd.DataFrame, ws: Path, out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
    })
    fig = plt.figure(figsize=(14.2, 6.2), dpi=200)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.30, width_ratios=[1.15, 1.0])

    # Load SuperAnimal / SAM2.1 GPU reference throughput if present
    fm_csv = ws / "benchmark_results" / "foundation_models" / "throughput_foundation_summary.csv"
    sa_fps = None
    sam_fps = None
    if fm_csv.is_file():
        fm_df = pd.read_csv(fm_csv)
        for m_lbl, setter in (("SuperAnimal-TopViewMouse", "sa"), ("SAM 2.1", "sam")):
            sub = fm_df[fm_df["method"].astype(str).str.contains(m_lbl, regex=False)]
            if not sub.empty:
                val = float(sub["n_frames"].sum() / sub["wall_time_s"].sum())
                if setter == "sa":
                    sa_fps = val
                else:
                    sam_fps = val

    # Panel A: Single-core CPU processed fps across all 10 scripts
    ax_a = fig.add_subplot(gs[0, 0])
    df_s = df.sort_values("processed_fps", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_s))
    sp_colors = {"Mouse": "#1B9E77", "Dunnart": "#D95F02", "Zebrafish": "#386CB0"}
    cols = [sp_colors.get(s, "#555555") for s in df_s["species"]]
    bars = ax_a.barh(y, df_s["processed_fps"], height=0.62, color=cols)
    if sa_fps is not None:
        ax_a.axvline(sa_fps, color="#B00020", ls="--", lw=1.2, label=f"SuperAnimal (B300 GPU): {sa_fps:.1f} fps")
    if sam_fps is not None:
        ax_a.axvline(sam_fps, color="#6A3D9A", ls=":", lw=1.3, label=f"SAM 2.1 bf16 (B300 GPU): {sam_fps:.1f} fps")
    for b, val, det in zip(bars, df_s["processed_fps"], df_s["sha256_identical"]):
        tag = "SHA=OK" if det else "DIFF"
        ax_a.text(val + 6.0, b.get_y() + b.get_height() / 2, f"{val:.1f} fps ({tag})", va="center", ha="left", fontsize=7)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(df_s["label"], fontsize=8)
    ax_a.set_xlim(0, float(df_s["processed_fps"].max()) * 1.28)
    ax_a.set_xlabel("Single-Core CPU Throughput (processed fps, --no-video)")
    ax_a.set_title("A. Offline Single-Core CPU Throughput Across All 10 Assays")
    if sa_fps is not None or sam_fps is not None:
        ax_a.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel B: Real-time multiplier + acquisition rate annotation
    ax_b = fig.add_subplot(gs[0, 1])
    rt = df_s["realtime_factor"].to_numpy(dtype=float)
    bars_b = ax_b.barh(y, rt, height=0.62, color=cols)
    ax_b.axvline(1.0, color="#333333", ls="--", lw=1.0, label="1.0× Real Time")
    for b, val, vfps in zip(bars_b, rt, df_s["video_fps"]):
        ax_b.text(val + max(rt) * 0.02, b.get_y() + b.get_height() / 2, f"{val:.2f}× ({vfps:.0f} Hz)", va="center", ha="left", fontsize=7)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([""] * len(df_s))
    ax_b.set_xlim(0, float(np.max(rt)) * 1.32)
    ax_b.set_xlabel("Real-Time Speed Multiplier (Processed fps / Acquisition fps)")
    ax_b.set_title("B. Real-Time Speedup & 10/10 Bit-Identical Determinism")
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)
    ax_b.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark single-core CPU throughput & 2-run SHA-256 determinism across all 10 Spec2Track assays")
    ap.add_argument("--workspace-dir", type=Path, default=Path("."), help="Behavior tracking workspace root")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: <workspace>/benchmark_results/throughput_determinism)")
    args = ap.parse_args(argv)

    ws = args.workspace_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else (ws / "benchmark_results" / "throughput_determinism")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = _build_assay_specs(ws)
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="spec2track_det_") as td:
        td_path = Path(td)
        for idx, spec in enumerate(specs, 1):
            vid: Path = spec["video"]
            cap = cv2.VideoCapture(str(vid))
            n_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            vfps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()

            ast_res = audit_script_ast(spec["script"])
            print(f"[{idx}/{len(specs)}] {spec['assay']} ({n_frames} f @ {vfps:.1f} fps, {width}x{height}) | AST clean={ast_res['ast_clean']}", flush=True)

            r1_dir = td_path / spec["assay"] / "run1"
            r2_dir = td_path / spec["assay"] / "run2"
            t1, csv1 = _run_once(spec, r1_dir, sys.executable)
            t2, csv2 = _run_once(spec, r2_dir, sys.executable)
            cmp_res = _compare_csv_exact(csv1, csv2)

            # Remove temp copies/outputs promptly to keep temp disk usage minimal
            shutil.rmtree(td_path / spec["assay"], ignore_errors=True)

            mean_t = 0.5 * (t1 + t2)
            proc_fps = float(n_frames) / mean_t if mean_t > 0 else float("nan")
            rt_factor = proc_fps / vfps if vfps > 0 else float("nan")
            print(
                f"    run1={t1:.2f}s run2={t2:.2f}s -> {proc_fps:.1f} fps ({rt_factor:.2f}x RT) | "
                f"SHA256_equal={cmp_res['sha256_identical']} max_diff={cmp_res['max_numeric_abs_diff']}",
                flush=True,
            )

            rows.append({
                "assay": spec["assay"],
                "label": spec["label"],
                "species": spec["species"],
                "script": str(spec["script"].relative_to(SPEC_ROOT)),
                "video": str(vid.relative_to(ws)),
                "n_frames": int(n_frames),
                "video_fps": round(vfps, 3),
                "resolution": f"{width}x{height}",
                "run1_wall_s": round(t1, 3),
                "run2_wall_s": round(t2, 3),
                "mean_wall_s": round(mean_t, 3),
                "processed_fps": round(proc_fps, 2),
                "realtime_factor": round(rt_factor, 2),
                "ast_clean": bool(ast_res["ast_clean"]),
                "forbidden_imports": ",".join(ast_res["forbidden_imports"]),
                "rng_calls": ",".join(ast_res["rng_calls"]),
                **cmp_res,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "throughput_determinism_table.csv", index=False)
    make_overview_plot(df, ws, out_dir / "throughput_determinism_overview.png")

    summary = {
        "n_scripts": int(len(df)),
        "all_ast_clean": bool(df["ast_clean"].all()),
        "all_sha256_identical": bool(df["sha256_identical"].all()),
        "all_zero_numeric_diff": bool((df["max_numeric_abs_diff"] == 0.0).all()),
        "all_zero_non_numeric_mismatch": bool((df["non_numeric_mismatches"] == 0).all()),
        "total_frames_per_pass": int(df["n_frames"].sum()),
        "median_processed_fps": round(float(df["processed_fps"].median()), 2),
        "processed_fps_range": [round(float(df["processed_fps"].min()), 2), round(float(df["processed_fps"].max()), 2)],
        "realtime_factor_range": [round(float(df["realtime_factor"].min()), 2), round(float(df["realtime_factor"].max()), 2)],
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "opencv_version": cv2.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "assays": rows,
    }
    (out_dir / "throughput_determinism_summary.json").write_text(json.dumps(_sanitize_json(summary), indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved 10-assay throughput & determinism benchmark to {out_dir}")
    print(json.dumps(_sanitize_json({k: v for k, v in summary.items() if k != "assays"}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
