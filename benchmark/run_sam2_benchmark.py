#!/usr/bin/env python3
"""
SAM 2.1 Zero-Shot Video Segmentation Benchmark for Looming & Predation
======================================================================

Two-stage workflow:
  1. ``--prepare-prompts`` (run locally or anywhere with raw videos + Spec2Track CSVs):
     Seeds a single positive click per target on frame 0 (using calibrated Spec2Track
     world coordinates projected into pixels, falling back to the first finite frame
     if frame 0 is unlocalized), runs SAM 2.1 on that single frame to verify the
     initial mask, saves ``init_prompts.json``, and renders a 19-panel verification
     montage ``sam2_init_prompts_and_masks.png`` for visual inspection.

  2. ``--run`` (run on CUDA GPU node, or MPS/CPU):
     Reads ``init_prompts.json``, extracts JPEGs to ``/tmp`` (all frames for Looming;
     ``0 .. capture_frame`` for Predation), runs official Meta SAM 2.1
     (``facebook/sam2.1-hiera-base-plus``) propagation from ``init_frame``, computes
     per-frame mask centroids, areas, connected-component counts, bounding boxes, and
     logits, and writes ``<session>_sam2.csv`` + ``<session>_timing.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def _folder_sort_key(p: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", p.name)
    return (int(m.group(1)) if m else 10**9, p.name)


def _parse_capture_frame(path: Path) -> int:
    txt = path.read_text(encoding="utf-8", errors="replace").strip()
    m = re.search(r"(\d+)", txt)
    if not m:
        raise ValueError(f"Could not parse capture_frame from {path}: {txt!r}")
    return int(m.group(1))


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def discover_sessions(data_root: Path) -> List[Dict[str, Any]]:
    sessions: List[Dict[str, Any]] = []

    looming_dir = data_root / "looming"
    if looming_dir.is_dir():
        for folder in sorted([d for d in looming_dir.glob("looming_*") if d.is_dir()], key=_folder_sort_key):
            mp4s = sorted(
                p for p in folder.glob("*.mp4")
                if not p.name.startswith("._") and not p.name.startswith("Trim_") and not p.name.endswith("_tracked.mp4")
            )
            if len(mp4s) != 1:
                raise FileNotFoundError(f"Expected 1 raw mp4 in {folder}, got {mp4s}")
            cap = cv2.VideoCapture(str(mp4s[0]))
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            sessions.append({
                "assay": "looming",
                "session": folder.name,
                "folder": folder,
                "video_path": mp4s[0],
                "n_eval_frames": n_frames,
                "n_total_frames": n_frames,
                "width": w,
                "height": h,
                "video_fps": fps,
                "capture_frame": None,
            })

    pred_dir = data_root / "predation"
    if pred_dir.is_dir():
        for folder in sorted([d for d in pred_dir.glob("predation_*") if d.is_dir()], key=_folder_sort_key):
            mp4s = sorted(
                p for p in folder.glob("*.mp4")
                if not p.name.startswith("._") and not p.name.endswith("_tracked.mp4")
            )
            cap_file = folder / "capture_frame.txt"
            if len(mp4s) != 1 or not cap_file.is_file():
                raise FileNotFoundError(f"Missing mp4 or capture_frame.txt in {folder}")
            cap_frame = _parse_capture_frame(cap_file)
            cap = cv2.VideoCapture(str(mp4s[0]))
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            n_eval = min(n_frames, cap_frame + 1)
            sessions.append({
                "assay": "predation",
                "species": "dunnart" if "dunnart" in folder.name else "mouse",
                "session": folder.name,
                "folder": folder,
                "video_path": mp4s[0],
                "n_eval_frames": n_eval,
                "n_total_frames": n_frames,
                "width": w,
                "height": h,
                "video_fps": fps,
                "capture_frame": cap_frame,
            })
    return sessions


def _seed_prompts_from_spec2track(data_root: Path, spec_root: Path, sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    tl = _load_module("s2t_loom_seed", spec_root / "assays/mice/looming/track_looming.py")
    pm = _load_module("s2t_pm_seed", spec_root / "assays/mice/predation/track_predation_mouse.py")
    pd_mod = _load_module("s2t_pd_seed", spec_root / "assays/dunnart/predation/track_predation_dunnart.py")

    prompts: Dict[str, Any] = {}
    for s in sessions:
        folder = s["folder"]
        stem = s["video_path"].stem
        spec_csv = folder / f"{stem}_tracked.csv"
        if not spec_csv.is_file():
            raise FileNotFoundError(f"Missing Spec2Track CSV for seeding: {spec_csv}")
        df = pd.read_csv(spec_csv)

        if s["assay"] == "looming":
            bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi = tl.extract_background_and_mirror(s["video_path"])
            cal = tl.calibrate_arena(bg_p95, w, h, fps_full, n_frames_full, mirror_bbox, mirror_roi)
            x = pd.to_numeric(df["x_cm"], errors="coerce").to_numpy(float)
            y = pd.to_numeric(df["y_cm"], errors="coerce").to_numpy(float)
            vis = np.isfinite(x) & np.isfinite(y)
            f0 = int(np.where(vis)[0][0]) if vis.any() else 0
            px = tl.project_world_to_img(np.array([[x[f0], y[f0]]]), cal.params, z_plane=tl.MOUSE_Z_CM)[0]
            prompts[s["session"]] = {
                "assay": "looming",
                "video_rel": str(s["video_path"].relative_to(data_root)),
                "n_eval_frames": int(s["n_eval_frames"]),
                "capture_frame": None,
                "init_frame": f0,
                "targets": [
                    {
                        "obj_id": 1,
                        "target_name": "mouse",
                        "init_frame": f0,
                        "point_px": [round(float(px[0]), 2), round(float(px[1]), 2)],
                    }
                ],
            }
        else:
            sp = s["species"]
            mod = pd_mod if sp == "dunnart" else pm
            z_pred = float(getattr(mod, "DUNNART_Z_CM", getattr(mod, "MOUSE_Z_CM", 1.5)))
            z_crick = float(getattr(mod, "CRICKET_Z_CM", 0.0))
            bg_p95, occ_mask, w, h, fps, n_frames = mod.extract_background_and_occupancy(s["video_path"])
            cal = mod.calibrate_arena(bg_p95, occ_mask, w, h, fps, n_frames)

            px_col = f"{sp}_x_cm"
            py_col = f"{sp}_y_cm"
            px_w = pd.to_numeric(df[px_col], errors="coerce").to_numpy(float)
            py_w = pd.to_numeric(df[py_col], errors="coerce").to_numpy(float)
            cx_w = pd.to_numeric(df["cricket_x_cm"], errors="coerce").to_numpy(float)
            cy_w = pd.to_numeric(df["cricket_y_cm"], errors="coerce").to_numpy(float)

            vis_both = np.isfinite(px_w) & np.isfinite(py_w) & np.isfinite(cx_w) & np.isfinite(cy_w)
            f0 = int(np.where(vis_both)[0][0]) if vis_both.any() else 0
            p_px = mod.project_world_to_img(np.array([[px_w[f0], py_w[f0]]]), cal.params, z_plane=z_pred)[0]
            c_px = mod.project_world_to_img(np.array([[cx_w[f0], cy_w[f0]]]), cal.params, z_plane=z_crick)[0]
            prompts[s["session"]] = {
                "assay": "predation",
                "species": sp,
                "video_rel": str(s["video_path"].relative_to(data_root)),
                "n_eval_frames": int(s["n_eval_frames"]),
                "capture_frame": int(s["capture_frame"]),
                "init_frame": f0,
                "targets": [
                    {
                        "obj_id": 1,
                        "target_name": "predator",
                        "init_frame": f0,
                        "point_px": [round(float(p_px[0]), 2), round(float(p_px[1]), 2)],
                    },
                    {
                        "obj_id": 2,
                        "target_name": "cricket",
                        "init_frame": f0,
                        "point_px": [round(float(c_px[0]), 2), round(float(c_px[1]), 2)],
                    },
                ],
            }
    return prompts


def _mask_metrics(mask_logits_2d: torch.Tensor) -> Dict[str, Any]:
    """Compute centroid, area, CC stats, bbox, and logits from a (H, W) float tensor."""
    m = (mask_logits_2d > 0.0).detach().cpu().numpy().astype(np.uint8)
    area = int(m.sum())
    max_logit = float(mask_logits_2d.max().item())
    if area == 0:
        return {
            "mask_area_px": 0,
            "centroid_u_px": float("nan"),
            "centroid_v_px": float("nan"),
            "largest_cc_area_px": 0,
            "n_cc": 0,
            "max_logit": round(max_logit, 4),
            "mean_pos_logit": float("nan"),
            "bbox_x0": float("nan"),
            "bbox_y0": float("nan"),
            "bbox_x1": float("nan"),
            "bbox_y1": float("nan"),
        }

    ys, xs = np.where(m > 0)
    cu = float(xs.mean())
    cv = float(ys.mean())
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    n_cc = int(max(0, n_labels - 1))
    largest_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 0 else 0
    pos_vals = mask_logits_2d[mask_logits_2d > 0.0]
    mean_pos = float(pos_vals.mean().item()) if pos_vals.numel() > 0 else float("nan")
    return {
        "mask_area_px": area,
        "centroid_u_px": round(cu, 3),
        "centroid_v_px": round(cv, 3),
        "largest_cc_area_px": largest_cc,
        "n_cc": n_cc,
        "max_logit": round(max_logit, 4),
        "mean_pos_logit": round(mean_pos, 4),
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
    }


def _autocast_ctx(device: str, dtype_str: str):
    if device.startswith("cuda") and dtype_str == "bfloat16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.startswith("cuda") and dtype_str == "float16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def prepare_prompts(args: argparse.Namespace) -> None:
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    data_root = Path(args.data_root).resolve()
    spec_root = Path(args.spec_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_json = Path(args.prompts_json).resolve() if args.prompts_json else (out_dir / "init_prompts.json")

    sessions = discover_sessions(data_root)
    if args.use_existing_prompts and prompts_json.is_file():
        prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
        print(f"[SAM2] Loaded existing prompts from {prompts_json}")
    else:
        prompts = _seed_prompts_from_spec2track(data_root, spec_root, sessions)
        prompts_json.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
        print(f"[SAM2] Saved seeded prompts to {prompts_json}")

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[SAM2] Verifying initial masks with {args.checkpoint} on device={dev}...")
    predictor = SAM2VideoPredictor.from_pretrained(args.checkpoint, device=dev)

    panels: List[Tuple[str, np.ndarray]] = []
    for s in sessions:
        sess = s["session"]
        entry = prompts[sess]
        f0 = int(entry["init_frame"])
        tmp_dir = Path(f"/tmp/sam2_init_1f_{sess}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(s["video_path"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ok, bgr = cap.read()
        cap.release()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {f0} from {s['video_path']}")
        cv2.imwrite(str(tmp_dir / "00000.jpg"), bgr)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        vis = rgb.copy()
        colors = {1: np.array([0.1, 0.95, 0.3]), 2: np.array([1.0, 0.45, 0.05])}

        summary_bits: List[str] = []
        with torch.inference_mode(), _autocast_ctx(dev, args.dtype):
            state = predictor.init_state(video_path=str(tmp_dir), offload_video_to_cpu=True, offload_state_to_cpu=True)
            for tgt in entry["targets"]:
                oid = int(tgt["obj_id"])
                pt = np.array([tgt["point_px"]], dtype=np.float32)
                lb = np.array([1], dtype=np.int32)
                _, oids, mlog = predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=0,
                    obj_id=oid,
                    points=pt,
                    labels=lb,
                )
                idx = list(oids).index(oid)
                m2d = mlog[idx, 0]
                st = _mask_metrics(m2d)
                tgt["init_mask_area_px"] = st["mask_area_px"]
                tgt["init_mask_n_cc"] = st["n_cc"]
                tgt["init_max_logit"] = st["max_logit"]
                summary_bits.append(f"{tgt['target_name']}:A={st['mask_area_px']}px")

                m_bin = (m2d > 0.0).detach().cpu().numpy()
                col = colors.get(oid, np.array([1.0, 1.0, 0.0]))
                vis[m_bin] = 0.55 * vis[m_bin] + 0.45 * col

        shutil.rmtree(tmp_dir, ignore_errors=True)

        # Draw markers & optional cricket inset
        vis_u8 = np.clip(vis * 255.0, 0, 255).astype(np.uint8)
        h_im, w_im = vis_u8.shape[:2]
        for tgt in entry["targets"]:
            oid = int(tgt["obj_id"])
            u, v = float(tgt["point_px"][0]), float(tgt["point_px"][1])
            col_bgr = (20, 255, 60) if oid == 1 else (255, 130, 10)
            cv2.drawMarker(vis_u8, (int(round(u)), int(round(v))), (255, 255, 255), cv2.MARKER_STAR, 18, 3, cv2.LINE_AA)
            cv2.drawMarker(vis_u8, (int(round(u)), int(round(v))), col_bgr, cv2.MARKER_STAR, 14, 2, cv2.LINE_AA)

        # If predation, add a 4x zoomed inset of the cricket in top-left corner
        if entry["assay"] == "predation" and len(entry["targets"]) >= 2:
            c_tgt = entry["targets"][1]
            cu, cv_p = int(round(c_tgt["point_px"][0])), int(round(c_tgt["point_px"][1]))
            half = max(36, int(round(min(h_im, w_im) * 0.07)))
            x0 = max(0, min(w_im - 2 * half, cu - half))
            y0 = max(0, min(h_im - 2 * half, cv_p - half))
            crop = vis_u8[y0 : y0 + 2 * half, x0 : x0 + 2 * half].copy()
            inset_sz = int(round(min(h_im, w_im) * 0.34))
            crop_big = cv2.resize(crop, (inset_sz, inset_sz), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(crop_big, (0, 0), (inset_sz - 1, inset_sz - 1), (255, 140, 20), 3)
            vis_u8[8 : 8 + inset_sz, 8 : 8 + inset_sz] = crop_big

        title = f"{sess} (f={f0})\n" + " | ".join(summary_bits)
        print(f"  {sess} f={f0}: " + " | ".join(summary_bits))
        panels.append((title, vis_u8))

    prompts_json.write_text(json.dumps(prompts, indent=2), encoding="utf-8")

    # Render 4x5 montage (19 panels)
    n_p = len(panels)
    ncols = 4
    nrows = int(np.ceil(n_p / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3.6 * nrows), dpi=150)
    axes_flat = np.asarray(axes).ravel()
    for i, ax in enumerate(axes_flat):
        ax.axis("off")
        if i < n_p:
            title, img = panels[i]
            ax.imshow(img)
            ax.set_title(title, fontsize=9.5, fontweight="bold")
    fig.suptitle("SAM 2.1 Frame-0 Single-Click Initial Prompts & Predicted Masks (19 Videos)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    montage_path = out_dir / "sam2_init_prompts_and_masks.png"
    fig.savefig(montage_path, dpi=150)
    plt.close(fig)
    print(f"[SAM2] Saved prompt verification montage -> {montage_path}")


def _extract_jpegs(video_path: Path, jpeg_dir: Path, n_eval_frames: int) -> float:
    shutil.rmtree(jpeg_dir, ignore_errors=True)
    jpeg_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    for i in range(n_eval_frames):
        ok, fr = cap.read()
        if not ok or fr is None:
            raise RuntimeError(f"Video {video_path} ended early at frame {i}/{n_eval_frames}")
        cv2.imwrite(str(jpeg_dir / f"{i:05d}.jpg"), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cap.release()
    return time.perf_counter() - t0


def run_benchmark(args: argparse.Namespace) -> None:
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_json = Path(args.prompts_json).resolve()
    prompts = json.loads(prompts_json.read_text(encoding="utf-8"))

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev.startswith("cuda") and torch.cuda.is_available():
        # Blackwell (sm_103) + PyTorch 2.11 cuDNN9 SDPA can fail plan selection on HieraDet shapes;
        # disable cuDNN SDPA (and optionally flash if requested) so mem-efficient / math SDPA runs.
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if os.environ.get("S2T_DISABLE_FLASH_SDP", "0") == "1" and hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
    gpu_name = torch.cuda.get_device_name(0) if dev.startswith("cuda") and torch.cuda.is_available() else dev
    print(f"[SAM2] Loading {args.checkpoint} on device={dev} ({gpu_name}), dtype={args.dtype}")
    t_load0 = time.perf_counter()
    predictor = SAM2VideoPredictor.from_pretrained(args.checkpoint, device=dev)
    model_load_s = time.perf_counter() - t_load0
    print(f"[SAM2] Model loaded in {model_load_s:.2f} s")

    offload_state = bool(args.offload_state_to_cpu)
    offload_video = bool(args.offload_video_to_cpu)

    session_keys = list(prompts.keys())
    if args.only:
        only_set = set(args.only)
        session_keys = [k for k in session_keys if k in only_set]

    for sess in session_keys:
        entry = prompts[sess]
        assay = entry["assay"]
        video_path = data_root / entry["video_rel"]
        n_eval = int(entry["n_eval_frames"])
        init_frame = int(entry["init_frame"])

        sess_out = out_dir / assay / sess
        sess_out.mkdir(parents=True, exist_ok=True)
        out_csv = sess_out / f"{sess}_sam2.csv"
        out_timing = sess_out / f"{sess}_timing.json"

        if args.skip_existing and out_csv.is_file() and out_timing.is_file():
            print(f"[SAM2] Skipping existing {sess}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        v_fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()

        jpeg_dir = Path(args.tmp_dir) / f"sam2_frames_{sess}"
        try:
            print(f"[SAM2] Running {assay}/{sess}: {n_eval} frames (init_frame={init_frame}, targets={len(entry['targets'])})")
            jpeg_s = _extract_jpegs(video_path, jpeg_dir, n_eval)

            target_name_by_oid = {int(t["obj_id"]): str(t["target_name"]) for t in entry["targets"]}
            rows_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}

            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t_inf0 = time.perf_counter()
            with torch.inference_mode(), _autocast_ctx(dev, args.dtype):
                state = predictor.init_state(
                    video_path=str(jpeg_dir),
                    offload_video_to_cpu=offload_video,
                    offload_state_to_cpu=offload_state,
                )
                for tgt in entry["targets"]:
                    oid = int(tgt["obj_id"])
                    tf = int(tgt.get("init_frame", init_frame))
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=tf,
                        obj_id=oid,
                        points=np.array([tgt["point_px"]], dtype=np.float32),
                        labels=np.array([1], dtype=np.int32),
                    )

                # Forward propagation from init_frame -> end
                for fidx, oids, mlog in predictor.propagate_in_video(state, start_frame_idx=init_frame, reverse=False):
                    for j, oid in enumerate(oids):
                        oid_i = int(oid)
                        st = _mask_metrics(mlog[j, 0])
                        st.update({
                            "frame": int(fidx),
                            "obj_id": oid_i,
                            "target_name": target_name_by_oid.get(oid_i, f"obj_{oid_i}"),
                        })
                        rows_by_key[(int(fidx), oid_i)] = st

                # Backward propagation if init_frame > 0
                if init_frame > 0:
                    for fidx, oids, mlog in predictor.propagate_in_video(state, start_frame_idx=init_frame, reverse=True):
                        if int(fidx) == init_frame:
                            continue
                        for j, oid in enumerate(oids):
                            oid_i = int(oid)
                            st = _mask_metrics(mlog[j, 0])
                            st.update({
                                "frame": int(fidx),
                                "obj_id": oid_i,
                                "target_name": target_name_by_oid.get(oid_i, f"obj_{oid_i}"),
                            })
                            rows_by_key[(int(fidx), oid_i)] = st

                predictor.reset_state(state)
                del state

            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            elif dev == "mps":
                torch.mps.synchronize()
            infer_s = time.perf_counter() - t_inf0

            # Build ordered DataFrame
            ordered_rows: List[Dict[str, Any]] = []
            for fidx in range(n_eval):
                for tgt in entry["targets"]:
                    oid_i = int(tgt["obj_id"])
                    row = rows_by_key[(fidx, oid_i)]
                    ordered_rows.append(row)

            cols = [
                "frame", "obj_id", "target_name", "mask_area_px", "centroid_u_px", "centroid_v_px",
                "largest_cc_area_px", "n_cc", "max_logit", "mean_pos_logit",
                "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
            ]
            df_out = pd.DataFrame(ordered_rows)[cols]
            df_out.to_csv(out_csv, index=False)

            total_s = jpeg_s + infer_s
            timing = {
                "assay": assay,
                "session": sess,
                "video_name": video_path.name,
                "n_eval_frames": n_eval,
                "width": w,
                "height": h,
                "video_fps": round(v_fps, 4),
                "checkpoint": args.checkpoint,
                "device": dev,
                "gpu_name": gpu_name,
                "dtype": args.dtype,
                "n_targets": len(entry["targets"]),
                "n_prompt_clicks": len(entry["targets"]),
                "init_frame": init_frame,
                "model_load_s": round(model_load_s, 3),
                "jpeg_extract_s": round(jpeg_s, 3),
                "sam2_infer_s": round(infer_s, 3),
                "total_s": round(total_s, 3),
                "infer_fps": round(n_eval / max(1e-6, infer_s), 3),
                "total_fps": round(n_eval / max(1e-6, total_s), 3),
            }
            out_timing.write_text(json.dumps(timing, indent=2), encoding="utf-8")
            print(f"[SAM2] Done {sess}: infer={infer_s:.2f}s ({timing['infer_fps']:.2f} fps), total={total_s:.2f}s ({timing['total_fps']:.2f} fps)")
        finally:
            shutil.rmtree(jpeg_dir, ignore_errors=True)
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            elif dev == "mps":
                torch.mps.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Run SAM 2.1 benchmark for Looming and Predation.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-prompts", action="store_true", help="Generate & visually verify frame-0 prompts locally.")
    mode.add_argument("--run", action="store_true", help="Run full SAM 2.1 video propagation.")

    p.add_argument("--data-root", default=".", help="Workspace root containing looming/ and predation/.")
    p.add_argument("--spec-root", default="Spec2Track", help="Spec2Track repo root (for --prepare-prompts seeding).")
    p.add_argument("--out-dir", default="benchmark_results/foundation_models/sam2", help="Output directory.")
    p.add_argument("--prompts-json", default=None, help="Path to init_prompts.json.")
    p.add_argument("--use-existing-prompts", action="store_true", help="Reuse existing init_prompts.json when running --prepare-prompts.")
    p.add_argument("--checkpoint", default="facebook/sam2.1-hiera-base-plus", help="HuggingFace SAM 2.1 checkpoint.")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, mps, cpu.")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"], help="Inference autocast dtype (CUDA only).")
    p.add_argument("--tmp-dir", default="/tmp", help="Temp directory for extracted JPEGs.")
    p.add_argument("--offload-video-to-cpu", action="store_true", default=True)
    p.add_argument("--no-offload-video-to-cpu", dest="offload_video_to_cpu", action="store_false")
    p.add_argument("--offload-state-to-cpu", action="store_true", default=False)
    p.add_argument("--skip-existing", action="store_true", help="Skip sessions that already have CSV + timing JSON.")
    p.add_argument("--only", nargs="*", default=None, help="Optional subset of session names to run.")
    args = p.parse_args()

    if args.prepare_prompts:
        prepare_prompts(args)
    else:
        if not args.prompts_json:
            args.prompts_json = str(Path(args.out_dir) / "init_prompts.json")
        run_benchmark(args)


if __name__ == "__main__":
    main()
