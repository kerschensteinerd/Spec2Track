#!/usr/bin/env python3
"""
SuperAnimal-TopViewMouse Zero-Shot Benchmark for Looming & Predation
====================================================================

Runs DeepLabCut 3 ``SuperAnimal-TopViewMouse`` (``hrnet_w32`` +
``fasterrcnn_resnet50_fpn_v2``, ``video_adapt=False``) across all 9 Looming
sessions and 10 Predation sessions (5 mouse + 5 dunnart), converts raw HDF5
outputs to flat standardized CSVs, and records exact per-video timing metadata.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import deeplabcut
import numpy as np
import pandas as pd
import torch


BODYPARTS_TOPVIEWMOUSE = [
    "nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip",
    "left_eye", "right_eye", "neck", "mid_back", "mouse_center",
    "mid_backend", "mid_backend2", "mid_backend3", "tail_base",
    "tail1", "tail2", "tail3", "tail4", "tail5",
    "left_shoulder", "left_midside", "left_hip",
    "right_shoulder", "right_midside", "right_hip",
    "tail_end", "head_midpoint",
]


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


def discover_videos(data_root: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    looming_dir = data_root / "looming"
    if looming_dir.is_dir():
        for folder in sorted([d for d in looming_dir.glob("looming_*") if d.is_dir()], key=_folder_sort_key):
            mp4s = sorted(
                p for p in folder.glob("*.mp4")
                if not p.name.startswith("._") and not p.name.startswith("Trim_") and not p.name.endswith("_tracked.mp4")
            )
            if len(mp4s) != 1:
                raise FileNotFoundError(f"Expected 1 raw mp4 in {folder}, got {mp4s}")
            items.append({"assay": "looming", "session": folder.name, "video_path": mp4s[0]})

    pred_dir = data_root / "predation"
    if pred_dir.is_dir():
        for folder in sorted([d for d in pred_dir.glob("predation_*") if d.is_dir()], key=_folder_sort_key):
            mp4s = sorted(
                p for p in folder.glob("*.mp4")
                if not p.name.startswith("._") and not p.name.endswith("_tracked.mp4")
            )
            if len(mp4s) != 1:
                raise FileNotFoundError(f"Expected 1 raw mp4 in {folder}, got {mp4s}")
            items.append({
                "assay": "predation",
                "species": "dunnart" if "dunnart" in folder.name else "mouse",
                "session": folder.name,
                "video_path": mp4s[0],
            })
    return items


def h5_to_flat_csv(h5_path: Path, n_frames: int, csv_path: Path) -> Dict[str, Any]:
    df = pd.read_hdf(h5_path)
    out = pd.DataFrame({"frame": np.arange(n_frames, dtype=int)})

    # Expected MultiIndex levels: (scorer, individuals, bodyparts, coords) or (scorer, bodyparts, coords)
    cols = df.columns
    n_levels = cols.nlevels
    scorer = cols.get_level_values(0)[0]

    if n_levels == 4:
        indivs = list(dict.fromkeys(cols.get_level_values(1)))
        indiv = "animal0" if "animal0" in indivs else indivs[0]
        bp_list = list(dict.fromkeys(cols.get_level_values(2)))
        sub_prefix = (scorer, indiv)
    elif n_levels == 3:
        bp_list = list(dict.fromkeys(cols.get_level_values(1)))
        sub_prefix = (scorer,)
    else:
        raise ValueError(f"Unexpected HDF5 MultiIndex levels ({n_levels}) in {h5_path}")

    # Align by row index (0 .. n_frames-1)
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

    out.to_csv(csv_path, index=False)
    mc_ok = int(np.sum(np.isfinite(out["mouse_center_x"]) & np.isfinite(out["mouse_center_y"])))
    mc_06 = int(np.sum(np.isfinite(out["mouse_center_x"]) & (out["mouse_center_likelihood"] >= 0.6)))
    return {
        "n_rows": int(len(out)),
        "mouse_center_finite": mc_ok,
        "mouse_center_L06": mc_06,
    }


def _write_grayscale_copy(src_video: Path, dst_video: Path, mode: str) -> None:
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for grayscale conversion: {src_video}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    writer = cv2.VideoWriter(str(dst_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if mode == "red":
            ch = fr[:, :, 2]
        else:
            ch = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        writer.write(cv2.merge([ch, ch, ch]))
    writer.release()
    cap.release()


def main() -> None:
    p = argparse.ArgumentParser(description="Run SuperAnimal-TopViewMouse benchmark on Looming & Predation.")
    p.add_argument("--data-root", default=".", help="Root containing looming/ and predation/.")
    p.add_argument("--out-dir", default="benchmark_results/foundation_models/superanimal", help="Output root.")
    p.add_argument("--model-name", default="hrnet_w32")
    p.add_argument("--detector-name", default="fasterrcnn_resnet50_fpn_v2")
    p.add_argument("--device", default="auto", help="e.g. cuda:0, auto, mps, cpu.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--detector-batch-size", type=int, default=16)
    p.add_argument("--grayscale", choices=["none", "luma", "red"], default="none", help="Convert video to 3-channel grayscale before inference.")
    p.add_argument("--video-adapt", action="store_true", default=False, help="Enable SuperAnimal self-supervised video adaptation.")
    p.add_argument("--detector-epochs", type=int, default=4)
    p.add_argument("--pose-epochs", type=int, default=4)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device
    print(f"[SuperAnimal] device={args.device} ({gpu_name}), pose={args.model_name}, detector={args.detector_name}")

    items = discover_videos(data_root)
    if args.only:
        only_set = set(args.only)
        items = [it for it in items if it["session"] in only_set]

    for idx, it in enumerate(items):
        assay = it["assay"]
        sess = it["session"]
        vpath = it["video_path"]
        sess_out = out_dir / assay / sess
        sess_out.mkdir(parents=True, exist_ok=True)
        out_csv = sess_out / f"{sess}_superanimal.csv"
        out_timing = sess_out / f"{sess}_timing.json"

        if args.skip_existing and out_csv.is_file() and out_timing.is_file():
            print(f"[SuperAnimal] Skipping existing {sess}")
            continue

        cap = cv2.VideoCapture(str(vpath))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        v_fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()

        # Run inside clean temp folder per video so DLC never collides across sessions
        tmp_dest = sess_out / "_raw_dlc"
        shutil.rmtree(tmp_dest, ignore_errors=True)
        tmp_dest.mkdir(parents=True, exist_ok=True)

        print(f"[SuperAnimal] ({idx+1}/{len(items)}) {assay}/{sess}: {vpath.name} ({w}x{h}, {n_frames} frames, gray={args.grayscale}, adapt={args.video_adapt})")
        tmp_gray_vid: Optional[Path] = None
        run_vid = vpath
        if args.grayscale != "none":
            tmp_gray_vid = Path(f"/tmp/sa_gray_{sess}_{args.grayscale}.mp4")
            _write_grayscale_copy(vpath, tmp_gray_vid, args.grayscale)
            run_vid = tmp_gray_vid

        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            deeplabcut.video_inference_superanimal(
                [str(run_vid)],
                superanimal_name="superanimal_topviewmouse",
                model_name=args.model_name,
                detector_name=args.detector_name,
                video_adapt=bool(args.video_adapt),
                detector_epochs=args.detector_epochs,
                pose_epochs=args.pose_epochs,
                max_individuals=1,
                create_labeled_video=False,
                plot_trajectories=False,
                device=args.device,
                batch_size=args.batch_size,
                detector_batch_size=args.detector_batch_size,
                dest_folder=str(tmp_dest),
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
        finally:
            if tmp_gray_vid is not None and tmp_gray_vid.exists():
                tmp_gray_vid.unlink(missing_ok=True)

        h5s = sorted(tmp_dest.glob("*.h5"))
        if len(h5s) != 1:
            raise FileNotFoundError(f"Expected 1 .h5 in {tmp_dest}, got {h5s}")
        dst_h5 = sess_out / h5s[0].name
        shutil.move(str(h5s[0]), str(dst_h5))
        shutil.rmtree(tmp_dest, ignore_errors=True)

        cov = h5_to_flat_csv(dst_h5, n_frames, out_csv)
        timing = {
            "assay": assay,
            "session": sess,
            "video_name": vpath.name,
            "n_frames": n_frames,
            "width": w,
            "height": h,
            "video_fps": round(v_fps, 4),
            "superanimal_name": "superanimal_topviewmouse",
            "model_name": args.model_name,
            "detector_name": args.detector_name,
            "grayscale_mode": args.grayscale,
            "video_adapt": bool(args.video_adapt),
            "detector_epochs": int(args.detector_epochs) if args.video_adapt else None,
            "pose_epochs": int(args.pose_epochs) if args.video_adapt else None,
            "device": args.device,
            "gpu_name": gpu_name,
            "batch_size": args.batch_size,
            "detector_batch_size": args.detector_batch_size,
            "wall_time_s": round(wall_s, 3),
            "inference_fps": round(n_frames / max(1e-6, wall_s), 3),
            **cov,
        }
        out_timing.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        print(
            f"[SuperAnimal] Done {sess}: {wall_s:.2f}s ({timing['inference_fps']:.2f} fps) | "
            f"mouse_center finite={cov['mouse_center_finite']}/{n_frames}, L>=0.6={cov['mouse_center_L06']}/{n_frames}"
        )


if __name__ == "__main__":
    main()
