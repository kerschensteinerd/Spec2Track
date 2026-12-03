#!/usr/bin/env python3
"""Interactive GUI and agent-ready exporter for inspecting tracked behavioral videos.

Supports tracked videos across all repository assays (e.g. ``*_tracked.mp4``) with
automatic companion CSV and raw-video discovery, stride-aware frame mapping, timeline
scrubbing, per-frame error marking with quick tags/notes, overall session feedback,
and single-file Markdown + PNG frame/contact-sheet export that can be reloaded or
passed directly to an AI agent for debugging.

Usage:
    python review_tracked_video.py
    python review_tracked_video.py path/to/video_tracked.mp4
    python review_tracked_video.py path/to/_tracking_cache/video_stages.json
    python review_tracked_video.py path/to/video_tracked_feedback.md
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk


QUICK_TAGS = [
    "Heading",
    "Tail",
    "Lost/Jump",
    "Boundary",
    "Not Present",
    "Occlusion",
]

STAGE_QUICK_TAGS = [
    "OK / Verified",
    "Calib / ROI",
    "Background / Drift",
    "Mask / Distractor",
    "Anatomy / Polarity",
    "Temporal / State",
    "Param / Threshold",
]

RAW_VIDEO_EXTS = [".avi", ".mp4", ".mov", ".mkv"]

STATE_COL_TOKENS = (
    "tracking_state",
    "state",
    "water_flow",
    "stimulus",
    "visible_light",
    "zone",
    "in_shelter",
    "sync_flash",
    "stim_epoch",
    "blink",
    "region",
    "quadrant",
    "compartment",
)

PREFERRED_NUMERIC_COLS = (
    "left_eye_rel_deg",
    "right_eye_rel_deg",
    "conjugate_eye_angle_deg",
    "tail_bend_sum_deg",
    "tail_tip_angle_deg",
    "tail_length_iod",
    "head_x_mm",
    "head_y_mm",
    "head_speed_mm_s",
    "heading_deg",
    "heading_rel_flow_deg",
    "tail_length_mm",
    "mouse_x_cm",
    "mouse_y_cm",
    "cricket_x_cm",
    "cricket_y_cm",
    "pupil_diam_px",
    "fit_rmse_px",
    "x_cm",
    "y_cm",
    "z_cm",
    "speed_cm_s",
    "distance_to_shelter_cm",
)

SKIP_NUMERIC_COLS = {"frame", "time_s"}


@dataclass
class AssayProfile:
    """Adaptive reviewer configuration tailored to an assay and its tracked structures."""

    assay_id: str
    label: str
    tracked_structures: List[str]
    quick_tags: List[str]
    state_cols: Tuple[str, ...]
    numeric_cols: Tuple[str, ...]
    is_auto_generic: bool = False


ASSAY_PRESETS: "OrderedDict[str, AssayProfile]" = OrderedDict(
    [
        (
            "zfish_larva",
            AssayProfile(
                assay_id="zfish_larva",
                label="Zebrafish Larval OKR & Tail",
                tracked_structures=["Left Eye", "Right Eye", "Head", "Tail (9 pts)"],
                quick_tags=[
                    "Left Eye",
                    "Right Eye",
                    "Tail Base/Mid",
                    "Tail Tip/Flick",
                    "Sync Flash",
                    "Stage Shift",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=(
                    "tracking_state",
                    "eye_tracking_state",
                    "tail_tracking_state",
                    "sync_flash",
                    "stim_epoch",
                ),
                numeric_cols=(
                    "left_eye_rel_deg",
                    "right_eye_rel_deg",
                    "conjugate_eye_angle_deg",
                    "tail_tip_angle_deg",
                    "tail_bend_sum_deg",
                    "tail_length_iod",
                    "left_eye_corr",
                    "right_eye_corr",
                ),
            ),
        ),
        (
            "zfish_adult",
            AssayProfile(
                assay_id="zfish_adult",
                label="Zebrafish Adult OKR (Head & Eyes)",
                tracked_structures=["Head (3-DOF)", "Left Eye", "Right Eye"],
                quick_tags=[
                    "Head Pose",
                    "Left Eye",
                    "Right Eye",
                    "Struggle/Blur",
                    "Sync Flash",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=(
                    "tracking_state",
                    "head_tracking_state",
                    "eye_tracking_state",
                    "sync_flash",
                    "stim_epoch",
                ),
                numeric_cols=(
                    "head_dtheta_deg",
                    "head_corr",
                    "left_eye_rel_deg",
                    "right_eye_rel_deg",
                    "conjugate_eye_angle_deg",
                    "eye_vergence_deg",
                    "left_eye_corr",
                    "right_eye_corr",
                ),
            ),
        ),
        (
            "zfish_rheotaxis",
            AssayProfile(
                assay_id="zfish_rheotaxis",
                label="Zebrafish Rheotaxis",
                tracked_structures=["Head", "Eyes", "Heading", "Tail (9 pts)"],
                quick_tags=[
                    "Head/Eyes",
                    "Heading",
                    "Tail",
                    "Water Flow",
                    "Boundary",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "head_tracking_state", "tail_tracking_state", "water_flow"),
                numeric_cols=(
                    "head_x_mm",
                    "head_y_mm",
                    "head_speed_mm_s",
                    "heading_deg",
                    "heading_rel_flow_deg",
                    "tail_length_mm",
                    "tail_tip_angle_deg",
                    "tail_max_curvature_rad_mm",
                ),
            ),
        ),
        (
            "pupil",
            AssayProfile(
                assay_id="pupil",
                label="Pupil Tracking",
                tracked_structures=["Pupil Center", "Pupil Ellipse"],
                quick_tags=[
                    "Pupil Center",
                    "Pupil Size/Fit",
                    "Blink/Eyelid",
                    "Glint/Reflection",
                    "Lighting/Stimulus",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "visible_light"),
                numeric_cols=(
                    "pupil_diam_px",
                    "pupil_x_px",
                    "pupil_y_px",
                    "pupil_major_px",
                    "pupil_minor_px",
                    "fit_rmse_px",
                    "stim_brightness_delta",
                ),
            ),
        ),
        (
            "predation",
            AssayProfile(
                assay_id="predation",
                label="Mouse-Cricket Predation",
                tracked_structures=["Mouse Body", "Mouse Nose", "Cricket"],
                quick_tags=[
                    "Mouse Body",
                    "Mouse Nose/Heading",
                    "Cricket",
                    "ID Swap",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "mouse_tracking_state", "cricket_tracking_state"),
                numeric_cols=(
                    "mouse_x_cm",
                    "mouse_y_cm",
                    "mouse_heading_deg",
                    "cricket_x_cm",
                    "cricket_y_cm",
                    "nose_cricket_dist_cm",
                    "mouse_cricket_dist_cm",
                    "heading_rel_cricket_deg",
                ),
            ),
        ),
        (
            "looming",
            AssayProfile(
                assay_id="looming",
                label="Visual Looming & Shelter",
                tracked_structures=["Mouse Body", "Heading"],
                quick_tags=[
                    "Mouse Position",
                    "Heading",
                    "Shelter",
                    "Stimulus",
                    "Boundary",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "stimulus", "in_shelter"),
                numeric_cols=("x_cm", "y_cm", "heading_deg", "speed_cm_s", "distance_to_shelter_cm"),
            ),
        ),
        (
            "pole_descent",
            AssayProfile(
                assay_id="pole_descent",
                label="Pole Descent (3D)",
                tracked_structures=["Mouse (3D)", "Pole Angle", "Zone/Quadrant"],
                quick_tags=[
                    "Mouse Position",
                    "3D / Height (Z)",
                    "Pole Angle",
                    "Zone/Quadrant",
                    "Boundary",
                    "Lost/Jump",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "region", "quadrant", "zone"),
                numeric_cols=("z_cm", "pole_angle_deg", "angle_to_shallow_deg", "x_cm", "y_cm", "radial_cm"),
            ),
        ),
        (
            "h_box",
            AssayProfile(
                assay_id="h_box",
                label="H-Box Place Preference",
                tracked_structures=["Mouse Body", "Zone"],
                quick_tags=[
                    "Mouse Position",
                    "Zone/Compartment",
                    "Lighting",
                    "Boundary",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "zone", "visible_light"),
                numeric_cols=("x_cm", "y_cm"),
            ),
        ),
        (
            "open_field",
            AssayProfile(
                assay_id="open_field",
                label="Open Field",
                tracked_structures=["Mouse Body"],
                quick_tags=[
                    "Mouse Position",
                    "Lighting",
                    "Boundary",
                    "Lost/Jump",
                    "Not Present",
                    "Occlusion",
                ],
                state_cols=("tracking_state", "visible_light"),
                numeric_cols=("x_cm", "y_cm"),
            ),
        ),
        (
            "generic",
            AssayProfile(
                assay_id="generic",
                label="Generic / Custom",
                tracked_structures=["Tracked Target"],
                quick_tags=list(QUICK_TAGS),
                state_cols=("tracking_state",),
                numeric_cols=(),
            ),
        ),
    ]
)

DARK_BG = "#181b20"
PANEL_BG = "#20242c"
CTRL_BG = "#2b313c"
FIELD_BG = "#14171c"
TEXT_FG = "#e8ecf2"
MUTED_FG = "#9aa5b5"
CYAN_ACCENT = "#38bdf8"
RED_MARK = "#ef4444"
GREEN_EXPORT = "#22c55e"
AMBER_WARN = "#f59e0b"


@dataclass
class CompanionInfo:
    """Metadata describing a tracked video and its auto-discovered companion files."""

    tracked_video: Path
    csv_path: Optional[Path]
    raw_video: Optional[Path]
    video_fps: float
    video_frame_count: int
    video_width: int
    video_height: int
    csv_frame_count: Optional[int]
    frame_stride: int
    csv_columns: List[str] = field(default_factory=list)


@dataclass
class MarkedFrame:
    """Annotation record for a single flagged video frame."""

    video_frame: int
    source_frame: int
    time_s: Optional[float]
    tags: List[str] = field(default_factory=list)
    note: str = ""
    csv_snapshot: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StageSpec:
    """Self-describing metadata and visual artifacts for one pipeline processing stage."""

    stage_id: str
    title: str
    category: str = ""
    description: str = ""
    scope: str = "frame"  # "frame" or "session"
    image: Optional[Path] = None
    images: Dict[int, Path] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    source_kind: str = "file"  # "file", "live_raw", or "live_tracked"


@dataclass
class StageBundle:
    """Ordered collection of pipeline stages emitted by an assay script or synthesized from QC cache."""

    manifest_path: Optional[Path]
    is_fallback: bool
    schema_version: str = "1.0"
    script: Optional[Path] = None
    assay: str = ""
    video: Optional[Path] = None
    tracked_video: Optional[Path] = None
    csv_path: Optional[Path] = None
    frames: List[int] = field(default_factory=list)
    stages: List[StageSpec] = field(default_factory=list)


@dataclass
class StageFeedback:
    """Annotation record targeting a specific pipeline stage (and optionally source frame)."""

    stage_id: str
    stage_title: str
    source_frame: Optional[int]
    tags: List[str] = field(default_factory=list)
    note: str = ""


def _resolve_bundle_path(raw_val: Any, anchor_dir: Path) -> Optional[Path]:
    if not raw_val:
        return None
    p = Path(str(raw_val)).expanduser()
    if not p.is_absolute():
        p = anchor_dir / p
    try:
        return p.resolve()
    except Exception:
        return p


def load_stage_bundle(json_path: Path) -> StageBundle:
    """Parse an optional ``*_stages.json`` manifest into a normalized :class:`StageBundle`."""
    jp = Path(json_path).expanduser().resolve()
    if not jp.is_file():
        raise FileNotFoundError(f"Stage manifest not found: {jp}")
    data = json.loads(jp.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("stages"), list) or len(data["stages"]) == 0:
        raise ValueError(f"Stage manifest must contain a non-empty 'stages' list: {jp}")

    anchor = jp.parent
    frame_set: set[int] = set()
    for f in data.get("frames", []) or []:
        try:
            frame_set.add(int(f))
        except (TypeError, ValueError):
            pass

    parsed_stages: List[StageSpec] = []
    for idx, item in enumerate(data["stages"]):
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or f"S{idx + 1}").strip()
        title = str(item.get("title") or item.get("name") or sid).strip()
        category = str(item.get("category") or "").strip()
        desc = str(item.get("description") or "").strip()
        scope = str(item.get("scope") or ("frame" if item.get("images") else "session")).strip().lower()
        if scope not in ("frame", "session"):
            scope = "frame" if item.get("images") else "session"

        img_single = _resolve_bundle_path(item.get("image"), anchor)
        images_map: Dict[int, Path] = {}
        raw_imgs = item.get("images")
        if isinstance(raw_imgs, dict):
            for k, v in raw_imgs.items():
                try:
                    fk = int(k)
                except (TypeError, ValueError):
                    continue
                rp = _resolve_bundle_path(v, anchor)
                if rp is not None:
                    images_map[fk] = rp
                    frame_set.add(fk)

        metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
        if scope == "frame" and isinstance(metrics, dict):
            for k in metrics:
                if str(k).isdigit():
                    frame_set.add(int(k))

        parsed_stages.append(
            StageSpec(
                stage_id=sid,
                title=title,
                category=category,
                description=desc,
                scope=scope,
                image=img_single,
                images=images_map,
                metrics=metrics,
                source_kind="file",
            )
        )

    if not parsed_stages:
        raise ValueError(f"No valid stage entries found in {jp}")

    return StageBundle(
        manifest_path=jp,
        is_fallback=False,
        schema_version=str(data.get("schema_version") or "1.0"),
        script=_resolve_bundle_path(data.get("script"), anchor),
        assay=str(data.get("assay") or "").strip(),
        video=_resolve_bundle_path(data.get("video"), anchor),
        tracked_video=_resolve_bundle_path(data.get("tracked_video"), anchor),
        csv_path=_resolve_bundle_path(data.get("csv_path"), anchor),
        frames=sorted(frame_set),
        stages=parsed_stages,
    )


def discover_stage_bundle(info: CompanionInfo) -> StageBundle:
    """Locate ``*_stages.json`` near a tracked video, or build a fallback bundle from ``_tracking_cache/``."""
    vpath = info.tracked_video
    parent = vpath.parent
    base = _derive_base_stem(vpath)
    cache_dir = parent / "_tracking_cache"

    candidates = [
        cache_dir / f"{base}_stages.json",
        cache_dir / f"{base}_stages" / "stages.json",
        parent / f"{base}_stages.json",
    ]
    for cand in candidates:
        if cand.is_file():
            bundle = load_stage_bundle(cand)
            if bundle.tracked_video is None:
                bundle.tracked_video = vpath
            if bundle.csv_path is None:
                bundle.csv_path = info.csv_path
            if bundle.video is None:
                bundle.video = info.raw_video
            return bundle

    # Fallback: surface existing _tracking_cache/ QC & background images + live raw/tracked decode
    stages: List[StageSpec] = []
    if info.raw_video is not None and info.raw_video.is_file():
        stages.append(
            StageSpec(
                stage_id="S1_raw_input",
                title="Raw Input Frame",
                category="input_sync",
                description="Synchronized raw source recording frame before calibration or background subtraction.",
                scope="frame",
                metrics={"source_video": info.raw_video.name, "stride": info.frame_stride},
                source_kind="live_raw",
            )
        )

    cal_path: Optional[Path] = None
    for pat in (f"{base}_cal_overlay*.png", f"{base}_calib_verify*.png", "*cal_overlay*.png", "*calib_verify*.png"):
        hits = sorted(cache_dir.glob(pat)) if cache_dir.is_dir() else []
        if not hits:
            hits = sorted(parent.glob(pat))
        if hits:
            cal_path = hits[0].resolve()
            break
    if cal_path is not None:
        stages.append(
            StageSpec(
                stage_id="S2_calibration",
                title="Calibration & Bounds",
                category="calibration",
                description="Session calibration wireframe, camera distortion fit, and valid arena/ROI boundaries.",
                scope="session",
                image=cal_path,
                metrics={"artifact": cal_path.name},
            )
        )

    bg_hits = sorted(cache_dir.glob(f"{base}_bg*.png")) if cache_dir.is_dir() else []
    if not bg_hits:
        bg_hits = sorted(parent.glob(f"{base}_bg*.png"))
    for idx, bg_p in enumerate(bg_hits[:4]):
        suffix = bg_p.stem[len(base) + 1 :] if bg_p.stem.startswith(f"{base}_") else bg_p.stem
        stages.append(
            StageSpec(
                stage_id=f"S3_background_{idx + 1}",
                title=f"Background ({suffix})",
                category="background",
                description="Temporal percentile/epoch reference background cached for foreground extraction.",
                scope="session",
                image=bg_p.resolve(),
                metrics={"artifact": bg_p.name},
            )
        )

    stages.append(
        StageSpec(
            stage_id="S6_tracked_output",
            title="Tracked Overlay Output",
            category="temporal",
            description="Final tracked pose, trajectory overlay, and HUD exported by the frozen script.",
            scope="frame",
            metrics={"tracked_video": vpath.name, "stride": info.frame_stride},
            source_kind="live_tracked",
        )
    )

    spot_path: Optional[Path] = None
    for pat in (f"{base}_spotcheck*.png", "*spotcheck*.png"):
        hits = sorted(cache_dir.glob(pat)) if cache_dir.is_dir() else []
        if not hits:
            hits = sorted(parent.glob(pat))
        if hits:
            spot_path = hits[0].resolve()
            break
    if spot_path is not None:
        stages.append(
            StageSpec(
                stage_id="S7_spotcheck",
                title="Spotcheck Montage",
                category="qc",
                description="Multi-frame diagnostic montage across epochs, boundaries, and peak jumps.",
                scope="session",
                image=spot_path,
                metrics={"artifact": spot_path.name},
            )
        )

    trace_path: Optional[Path] = None
    for pat in (f"{base}_trace_qc*.png", "*trace_qc*.png"):
        hits = sorted(cache_dir.glob(pat)) if cache_dir.is_dir() else []
        if not hits:
            hits = sorted(parent.glob(pat))
        if hits:
            trace_path = hits[0].resolve()
            break
    if trace_path is not None:
        stages.append(
            StageSpec(
                stage_id="S7_trace_qc",
                title="Trace QC Summary",
                category="qc",
                description="Full-session time-series QC diagnostics across endpoints and states.",
                scope="session",
                image=trace_path,
                metrics={"artifact": trace_path.name},
            )
        )

    return StageBundle(
        manifest_path=None,
        is_fallback=True,
        schema_version="1.0-fallback",
        script=None,
        assay="",
        video=info.raw_video,
        tracked_video=vpath,
        csv_path=info.csv_path,
        frames=[],
        stages=stages,
    )


def get_stage_metrics_for_frame(stage: StageSpec, source_frame: Optional[int]) -> Dict[str, Any]:
    """Return flattened metrics dict for a session stage or specific ``source_frame``."""
    m = stage.metrics or {}
    if not m:
        return {}
    if stage.scope == "frame":
        # Check per-frame nested dicts under integer string keys or "per_frame"
        pf = m.get("per_frame") if isinstance(m.get("per_frame"), dict) else m
        if source_frame is not None and str(source_frame) in pf and isinstance(pf[str(source_frame)], dict):
            base = {k: v for k, v in m.items() if k != "per_frame" and not str(k).isdigit() and not isinstance(v, dict)}
            base.update(pf[str(source_frame)])
            return base
        return {k: v for k, v in m.items() if k != "per_frame" and not str(k).isdigit()}
    return dict(m)


def _summarize_stage_metrics(metrics: Dict[str, Any], max_items: int = 8) -> str:
    if not metrics:
        return "—"
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            s = f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:.1f}"
        elif isinstance(v, (dict, list)):
            s = json.dumps(v)
            if len(s) > 36:
                s = s[:33] + "…"
        else:
            s = str(v)
        parts.append(f"{k}={s}")
        if len(parts) >= max_items:
            break
    return " | ".join(parts) if parts else "—"


def _read_image_rgb_cached(path: Path, cache: Optional[OrderedDict[str, np.ndarray]] = None) -> Optional[np.ndarray]:
    key = str(path)
    if cache is not None and key in cache:
        cache.move_to_end(key)
        return cache[key]
    if not path.is_file():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if cache is not None:
        cache[key] = rgb
        cache.move_to_end(key)
        while len(cache) > 64:
            cache.popitem(last=False)
    return rgb


def resolve_stage_image_rgb(
    stage: StageSpec,
    source_frame: Optional[int],
    info: Optional[CompanionInfo],
    tracked_reader: Optional[VideoReader],
    raw_reader: Optional[VideoReader],
    img_cache: Optional[OrderedDict[str, np.ndarray]] = None,
) -> Tuple[Optional[np.ndarray], Optional[Path], Optional[int]]:
    """Resolve ``(rgb_image, artifact_path, resolved_source_frame)`` for ``stage``."""
    if stage.source_kind == "live_tracked":
        if tracked_reader is None or info is None or source_frame is None:
            return None, None, source_frame
        vf = compute_video_frame_from_source(source_frame, info)
        actual_vf, rgb = tracked_reader.get_frame_rgb(vf)
        return rgb, info.tracked_video, compute_source_frame(actual_vf, info)

    if stage.source_kind == "live_raw":
        if raw_reader is None or source_frame is None:
            return None, None, source_frame
        actual_sf, rgb = raw_reader.get_frame_rgb(source_frame)
        return rgb, raw_reader.video_path, actual_sf

    if stage.scope == "session":
        if stage.image is None:
            return None, None, None
        return _read_image_rgb_cached(stage.image, img_cache), stage.image, None

    # Frame-scoped file map
    if not stage.images:
        if stage.image is not None:
            return _read_image_rgb_cached(stage.image, img_cache), stage.image, source_frame
        return None, None, source_frame

    avail = sorted(stage.images.keys())
    if source_frame is not None and source_frame in stage.images:
        target_f = source_frame
    elif source_frame is not None:
        target_f = min(avail, key=lambda x: abs(x - source_frame))
    else:
        target_f = avail[0]
    chosen = stage.images[target_f]
    return _read_image_rgb_cached(chosen, img_cache), chosen, target_f


def find_candidate_tracker_script(
    info: Optional[CompanionInfo],
    bundle: Optional[StageBundle],
    profile: AssayProfile,
) -> Optional[Path]:
    """Guess the matching ``track_*.py`` script inside ``Spec2Track/assays`` when available."""
    if bundle is not None and bundle.script is not None and bundle.script.is_file():
        return bundle.script
    assays_root = Path(__file__).resolve().parent.parent / "assays"
    if not assays_root.is_dir():
        return None
    mapping = {
        "h_box": "track_hbox.py",
        "open_field": "track_openfield.py",
        "looming": "track_looming.py",
        "pole_descent": "track_pole_descent.py",
        "pupil": "track_pupil.py",
        "zfish_adult": "track_zfish_adult_okr.py",
        "zfish_larva": "track_zfish_larval_okr_tail.py",
        "zfish_rheotaxis": "track_zfish_rheotaxis.py",
    }
    target_name = mapping.get(profile.assay_id)
    if profile.assay_id == "predation" and info is not None:
        target_name = "track_predation_dunnart.py" if "dunnart" in str(info.tracked_video).lower() else "track_predation_mouse.py"
    if target_name:
        hits = list(assays_root.rglob(target_name))
        if hits:
            return hits[0].resolve()
    return None


def _derive_base_stem(video_path: Path) -> str:
    stem = video_path.stem
    return stem[:-8] if stem.endswith("_tracked") else stem


def discover_companion_files(video_path: Path) -> CompanionInfo:
    """Open ``video_path`` to inspect geometry/FPS and locate sibling CSV and raw video."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video with OpenCV: {vpath}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_count <= 0 or width <= 0 or height <= 0:
            ok, probe = cap.read()
            if ok and probe is not None:
                height, width = probe.shape[:2]
                frame_count = max(1, frame_count)
    finally:
        cap.release()

    parent = vpath.parent
    base = _derive_base_stem(vpath)

    csv_path: Optional[Path] = None
    for cand_name in (f"{base}_tracked.csv", f"{vpath.stem}.csv", f"{base}.csv"):
        cand = parent / cand_name
        if cand.is_file():
            csv_path = cand.resolve()
            break

    raw_video: Optional[Path] = None
    for ext in RAW_VIDEO_EXTS:
        cand = parent / f"{base}{ext}"
        if cand.is_file() and cand.resolve() != vpath:
            raw_video = cand.resolve()
            break

    csv_frame_count: Optional[int] = None
    csv_columns: List[str] = []
    frame_stride = 1
    if csv_path is not None:
        df_head = pd.read_csv(csv_path, nrows=1)
        csv_columns = [str(c) for c in df_head.columns]
        # Fast exact line count minus header, falling back to pandas if needed
        try:
            with csv_path.open("rb") as fh:
                n_lines = sum(1 for _ in fh)
            csv_frame_count = max(0, n_lines - 1)
        except Exception:
            csv_frame_count = int(len(pd.read_csv(csv_path, usecols=[0])))

        if frame_count > 0 and csv_frame_count > 0:
            if abs(csv_frame_count - frame_count) <= 2:
                frame_stride = 1
            else:
                frame_stride = max(1, int(round(csv_frame_count / max(1, frame_count))))

    return CompanionInfo(
        tracked_video=vpath,
        csv_path=csv_path,
        raw_video=raw_video,
        video_fps=fps,
        video_frame_count=frame_count,
        video_width=width,
        video_height=height,
        csv_frame_count=csv_frame_count,
        frame_stride=frame_stride,
        csv_columns=csv_columns,
    )


def compute_source_frame(video_frame: int, info: CompanionInfo) -> int:
    """Map displayed video frame index to raw-video / CSV source frame index."""
    vf = max(0, int(video_frame))
    if info.csv_frame_count is not None and info.csv_frame_count > 0:
        return min(info.csv_frame_count - 1, vf * max(1, info.frame_stride))
    return vf * max(1, info.frame_stride)


def compute_video_frame_from_source(source_frame: int, info: CompanionInfo) -> int:
    """Map a source frame index to the nearest displayed video frame index."""
    stride = max(1, info.frame_stride)
    vf = int(round(max(0, int(source_frame)) / stride))
    if info.video_frame_count > 0:
        vf = min(info.video_frame_count - 1, vf)
    return max(0, vf)


class VideoReader:
    """Random-access OpenCV video reader with sequential-read fast path and 64-frame LRU cache."""

    def __init__(self, video_path: Path, max_cache: int = 64) -> None:
        self.video_path = Path(video_path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")
        self.frame_count = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self.max_cache = max(4, int(max_cache))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._next_pos = 0

    def get_frame_rgb(self, idx: int) -> Tuple[int, np.ndarray]:
        """Return ``(clamped_index, rgb_ndarray)`` for requested frame index."""
        target = max(0, min(self.frame_count - 1, int(idx)))
        if target in self._cache:
            self._cache.move_to_end(target)
            return target, self._cache[target]

        frame_bgr = self._read_raw(target)
        actual_idx = target
        if frame_bgr is None and target > 0:
            for back in range(1, min(6, target + 1)):
                frame_bgr = self._read_raw(target - back)
                if frame_bgr is not None:
                    actual_idx = target - back
                    break
        if frame_bgr is None:
            raise RuntimeError(f"Failed to decode frame {target} from {self.video_path.name}")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._cache[actual_idx] = rgb
        self._cache.move_to_end(actual_idx)
        while len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return actual_idx, rgb

    def _read_raw(self, target: int) -> Optional[np.ndarray]:
        if target != self._next_pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            self._next_pos = -1
            return None
        self._next_pos = target + 1
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._cache.clear()


def _dedup_preserve(items: Sequence[str], max_items: Optional[int] = None) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        s = str(item).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def _synthesize_generic_profile(csv_columns: Sequence[str]) -> AssayProfile:
    """Infer tracked structures, quick tags, and telemetry columns from an unknown CSV schema."""
    cols = [str(c) for c in csv_columns]
    col_set = set(cols)
    cols_l = {c.lower(): c for c in cols}

    # Find indexed multi-point chains (e.g. tail_0_x_px..tail_8_x_px, spine_0_x_mm..spine_5_x_mm)
    chains: "OrderedDict[str, Tuple[str, set[int]]]" = OrderedDict()
    single_xy: "OrderedDict[str, str]" = OrderedDict()

    for c in cols:
        m_idx = re.match(r"^([A-Za-z][A-Za-z0-9_]*)_(\d+)_x_(px|mm|cm)$", c)
        if m_idx:
            prefix, idx_s, unit = m_idx.groups()
            y_col = f"{prefix}_{idx_s}_y_{unit}"
            if y_col in col_set:
                if prefix not in chains:
                    chains[prefix] = (unit, set())
                chains[prefix][1].add(int(idx_s))
            continue

        m_xy = re.match(r"^(.+?)_x_(px|mm|cm)$", c)
        if m_xy:
            prefix, unit = m_xy.groups()
            y_col = f"{prefix}_y_{unit}"
            if y_col in col_set:
                single_xy[prefix] = unit

    if "x_cm" in col_set and "y_cm" in col_set and "target" not in single_xy:
        single_xy["target"] = "cm"
    if "x_px" in col_set and "y_px" in col_set and "target" not in single_xy:
        single_xy["target"] = "px"

    structures: List[str] = []
    tags: List[str] = []
    for prefix in single_xy:
        pretty = "Target" if prefix == "target" else prefix.replace("_", " ").title()
        structures.append(pretty)
        tags.append(pretty if len(pretty) <= 18 else pretty.split()[0])

    for prefix, (_unit, idxs) in chains.items():
        pretty = prefix.replace("_", " ").title()
        structures.append(f"{pretty} ({len(idxs)} pts)")
        tags.append(pretty)

    if any("heading" in c.lower() or "angle" in c.lower() or "yaw" in c.lower() for c in cols):
        structures.append("Heading / Angle")
        tags.append("Heading/Angle")

    if any("major" in c.lower() or "minor" in c.lower() or "diam" in c.lower() or "radius" in c.lower() for c in cols):
        structures.append("Size / Ellipse")
        tags.append("Size/Fit")

    if any(k in c.lower() for c in cols for k in ("zone", "region", "quadrant", "compartment", "shelter")):
        structures.append("Zone / ROI")
        tags.append("Zone/ROI")

    if any(k in c.lower() for c in cols for k in ("stimulus", "stim_", "sync_flash", "visible_light")):
        tags.append("Stimulus/Light")

    if "z_cm" in cols_l or "z_mm" in cols_l:
        structures.append("3D Height (Z)")
        tags.append("Height (Z)")

    if not structures:
        structures = ["Tracked Target"]

    tags.extend(["Lost/Jump", "Not Present", "Occlusion"])
    quick_tags = _dedup_preserve(tags, max_items=8)

    state_cols = tuple(
        c for c in cols if any(tok in c.lower() for tok in STATE_COL_TOKENS)
    )
    skip_coords = {
        c
        for c in cols
        if re.match(r"^[A-Za-z][A-Za-z0-9_]*_\d+_[xy]_(px|mm|cm)$", c)
    }
    numeric_cols: List[str] = []
    for c in cols:
        cl = c.lower()
        if c in state_cols or c in skip_coords or cl in SKIP_NUMERIC_COLS:
            continue
        if cl.endswith(("_x_px", "_y_px", "_x_mm", "_y_mm", "_x_cm", "_y_cm", "_deg", "_cm_s", "_mm_s", "_rad", "_iod", "_px", "_mm", "_cm", "_rmse")):
            numeric_cols.append(c)
            if len(numeric_cols) >= 8:
                break

    return AssayProfile(
        assay_id="generic",
        label="Custom / Auto Schema",
        tracked_structures=_dedup_preserve(structures),
        quick_tags=quick_tags,
        state_cols=state_cols,
        numeric_cols=tuple(numeric_cols),
        is_auto_generic=True,
    )


def _count_chain_points(col_set: set[str], prefix: str = "tail") -> int:
    idxs = set()
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)_x_(px|mm|cm)$")
    for c in col_set:
        m = pat.match(c)
        if m:
            idx_s, unit = m.groups()
            if f"{prefix}_{idx_s}_y_{unit}" in col_set:
                idxs.add(int(idx_s))
    return len(idxs)


def detect_assay_profile(
    csv_columns: Sequence[str],
    video_path: Optional[Path] = None,
) -> AssayProfile:
    """Detect behavioral assay & tracked structures from CSV schema (or filename fallback)."""
    cols = [str(c) for c in csv_columns if str(c).strip()]
    col_set = set(cols)

    matched_id: Optional[str] = None
    if col_set:
        if "head_dtheta_deg" in col_set or "head_corr" in col_set:
            matched_id = "zfish_adult"
        elif (
            "left_eye_angle_deg" in col_set
            or "left_eye_rel_deg" in col_set
            or "eye_vergence_deg" in col_set
            or ("left_eye_x_px" in col_set and "right_eye_x_px" in col_set)
        ):
            matched_id = "zfish_larva"
        elif ("head_x_mm" in col_set and "tail_0_x_mm" in col_set) or "water_flow" in col_set:
            matched_id = "zfish_rheotaxis"
        elif "cricket_x_cm" in col_set and ("mouse_x_cm" in col_set or "dunnart_x_cm" in col_set):
            matched_id = "predation"
        elif "distance_to_shelter_cm" in col_set or ("stimulus" in col_set and "in_shelter" in col_set):
            matched_id = "looming"
        elif ("u_px" in col_set and "v_px" in col_set and "z_cm" in col_set) or "pole_angle_deg" in col_set:
            matched_id = "pole_descent"
        elif ("pupil_x_px" in col_set and "pupil_y_px" in col_set) or "pupil_diam_px" in col_set:
            matched_id = "pupil"
        elif "x_cm" in col_set and "y_cm" in col_set and "zone" in col_set:
            matched_id = "h_box"
        elif "x_cm" in col_set and "y_cm" in col_set and "visible_light" in col_set:
            matched_id = "open_field"
        else:
            return _synthesize_generic_profile(cols)
    elif video_path is not None:
        tok = str(video_path).lower()
        if "zfish_adult" in tok or "adult" in tok:
            matched_id = "zfish_adult"
        elif "zfish_larva" in tok or "larva" in tok:
            matched_id = "zfish_larva"
        elif "rheotaxis" in tok:
            matched_id = "zfish_rheotaxis"
        elif "pupil" in tok:
            matched_id = "pupil"
        elif "predation" in tok or "cricket" in tok:
            matched_id = "predation"
        elif "looming" in tok:
            matched_id = "looming"
        elif "pole_descent" in tok or "pole" in tok:
            matched_id = "pole_descent"
        elif "h_box" in tok or "hbox" in tok:
            matched_id = "h_box"
        elif "open_field" in tok or "openfield" in tok:
            matched_id = "open_field"
        else:
            matched_id = "generic"
    else:
        matched_id = "generic"

    base = ASSAY_PRESETS[matched_id]
    prof = replace(
        base,
        tracked_structures=list(base.tracked_structures),
        quick_tags=list(base.quick_tags),
    )
    if not col_set:
        return prof

    # Dynamically refine known presets to match exact tracked structures in CSV
    if matched_id == "zfish_larva":
        has_le = "left_eye_x_px" in col_set or "left_eye_angle_deg" in col_set
        has_re = "right_eye_x_px" in col_set or "right_eye_angle_deg" in col_set
        has_head = "head_x_px" in col_set or "head_angle_deg" in col_set
        n_tail = _count_chain_points(col_set, "tail")
        structs: List[str] = []
        if has_le:
            structs.append("Left Eye")
        if has_re:
            structs.append("Right Eye")
        if has_head:
            structs.append("Head")
        if n_tail > 0:
            structs.append(f"Tail ({n_tail} pts)")
        if structs:
            prof.tracked_structures = structs

        tags = list(prof.quick_tags)
        if not has_le and "Left Eye" in tags:
            tags.remove("Left Eye")
        if not has_re and "Right Eye" in tags:
            tags.remove("Right Eye")
        if n_tail == 0:
            tags = [t for t in tags if t not in ("Tail Base/Mid", "Tail Tip/Flick")]
        if "sync_flash" not in col_set and "Sync Flash" in tags:
            tags.remove("Sync Flash")
        if "stage_dx_px" not in col_set and "Stage Shift" in tags:
            tags.remove("Stage Shift")
        prof.quick_tags = tags

    elif matched_id == "zfish_rheotaxis":
        n_tail = _count_chain_points(col_set, "tail")
        structs = ["Head"]
        if "left_eye_x_mm" in col_set or "right_eye_x_mm" in col_set:
            structs.append("Eyes")
        if "heading_deg" in col_set:
            structs.append("Heading")
        if n_tail > 0:
            structs.append(f"Tail ({n_tail} pts)")
        prof.tracked_structures = structs

        tags = list(prof.quick_tags)
        if n_tail == 0 and "Tail" in tags:
            tags.remove("Tail")
        if "water_flow" not in col_set and "Water Flow" in tags:
            tags.remove("Water Flow")
        prof.quick_tags = tags

    elif matched_id == "predation" and "dunnart_x_cm" in col_set and "mouse_x_cm" not in col_set:
        prof.label = "Dunnart-Cricket Predation"
        prof.tracked_structures = [s.replace("Mouse", "Dunnart") for s in prof.tracked_structures]
        prof.quick_tags = [t.replace("Mouse", "Dunnart") for t in prof.quick_tags]
        prof.state_cols = tuple(c.replace("mouse_", "dunnart_") for c in prof.state_cols)
        prof.numeric_cols = tuple(c.replace("mouse_", "dunnart_") for c in prof.numeric_cols)

    elif matched_id == "pupil":
        if "visible_light" not in col_set and "stim_brightness_delta" not in col_set:
            prof.quick_tags = [t for t in prof.quick_tags if t != "Lighting/Stimulus"]

    return prof


def _coalesce_video_frames(source_indices: Sequence[int], info: CompanionInfo, min_gap: int = 2) -> List[int]:
    vfs = sorted({compute_video_frame_from_source(int(idx), info) for idx in source_indices})
    if min_gap <= 1 or len(vfs) <= 1:
        return vfs
    out = [vfs[0]]
    for vf in vfs[1:]:
        if vf - out[-1] >= min_gap:
            out.append(vf)
    return out


def _find_transitions(series: pd.Series, info: CompanionInfo) -> List[int]:
    vals = series.fillna("<NA>").astype(str).to_numpy()
    if len(vals) < 2:
        return []
    chg = np.where(vals[1:] != vals[:-1])[0] + 1
    return _coalesce_video_frames(chg.tolist(), info, min_gap=2)


def _find_peak_frames(values: np.ndarray, threshold: float, info: CompanionInfo, min_gap: int = 4) -> List[int]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0 or not np.isfinite(threshold):
        return []
    above = np.isfinite(arr) & (arr >= threshold)
    if not above.any():
        return []
    # Local peaks within the thresholded mask (or isolated spikes)
    peaks: List[int] = []
    n = len(arr)
    for i in np.where(above)[0]:
        left_ok = (i == 0) or (not np.isfinite(arr[i - 1])) or (arr[i] >= arr[i - 1])
        right_ok = (i == n - 1) or (not np.isfinite(arr[i + 1])) or (arr[i] >= arr[i + 1])
        if left_ok and right_ok:
            peaks.append(int(i))
    if not peaks:
        peaks = [int(i) for i in np.where(above)[0]]
    return _coalesce_video_frames(peaks, info, min_gap=min_gap)


def _find_flagged_rows(
    df: pd.DataFrame,
    cols: Sequence[str],
    ignore_vals: set[str] | None = None,
) -> List[int]:
    ok_vals = {"visible", "ok", "tracked", "present", ""}
    ign = set(ignore_vals or ())
    mask = np.zeros(len(df), dtype=bool)
    for col in cols:
        if col not in df.columns:
            continue
        ser = df[col]
        is_na = ser.isna().to_numpy()
        vals = ser.fillna("").astype(str).str.strip().str.lower().to_numpy()
        bad = (~is_na) & (~np.isin(vals, list(ok_vals | ign)))
        mask |= bad
    return np.where(mask)[0].tolist()


def compute_assay_events(
    df: Optional[pd.DataFrame],
    info: CompanionInfo,
    profile: AssayProfile,
) -> "OrderedDict[str, List[int]]":
    """Compute sorted video-frame jump lists for assay-specific events and potential errors."""
    events: "OrderedDict[str, List[int]]" = OrderedDict()
    if df is None or len(df) == 0:
        return events

    aid = profile.assay_id
    cols = set(df.columns)

    if aid == "zfish_larva":
        if "sync_flash" in cols:
            flash_idx = np.where(df["sync_flash"].fillna("").astype(str).str.upper().eq("ON").to_numpy())[0]
            events["Sync Flash"] = _coalesce_video_frames(flash_idx.tolist(), info, min_gap=3)

        eye_flag_cols = [c for c in ("eye_tracking_state",) if c in cols]
        if eye_flag_cols:
            events["Eye Low-Conf / Occluded"] = _coalesce_video_frames(
                _find_flagged_rows(df, eye_flag_cols, ignore_vals={"flash"}), info, min_gap=2
            )

        tail_flag_cols = [c for c in ("tail_tracking_state",) if c in cols]
        if tail_flag_cols:
            events["Tail Partial / Occluded"] = _coalesce_video_frames(
                _find_flagged_rows(df, tail_flag_cols, ignore_vals={"flash"}), info, min_gap=3
            )

        if "tail_bend_sum_deg" in cols or "tail_tip_angle_deg" in cols:
            sig = np.abs(
                pd.to_numeric(
                    df["tail_bend_sum_deg"] if "tail_bend_sum_deg" in cols else df["tail_tip_angle_deg"],
                    errors="coerce",
                ).to_numpy()
            )
            fin = sig[np.isfinite(sig)]
            if len(fin) > 10:
                thr = max(float(np.percentile(fin, 95)), 8.0)
                events["Tail Flick (Top 5%)"] = _find_peak_frames(sig, thr, info, min_gap=3)

        if "left_eye_vel_deg_s" in cols and "right_eye_vel_deg_s" in cols:
            vl = np.abs(pd.to_numeric(df["left_eye_vel_deg_s"], errors="coerce").to_numpy())
            vr = np.abs(pd.to_numeric(df["right_eye_vel_deg_s"], errors="coerce").to_numpy())
            spd = np.fmax(np.nan_to_num(vl, nan=-1.0), np.nan_to_num(vr, nan=-1.0))
            spd = np.where(spd >= 0.0, spd, np.nan)
            fin = spd[np.isfinite(spd)]
            if len(fin) > 10:
                thr = max(float(np.percentile(fin, 98)), 15.0)
                events["Eye Saccade (Top 2%)"] = _find_peak_frames(spd, thr, info, min_gap=3)

        if "stage_dx_px" in cols and "stage_dy_px" in cols:
            sd = np.hypot(
                pd.to_numeric(df["stage_dx_px"], errors="coerce").to_numpy(),
                pd.to_numeric(df["stage_dy_px"], errors="coerce").to_numpy(),
            )
            events["Large Stage Shift"] = _find_peak_frames(sd, 2.5, info, min_gap=3)

    elif aid == "zfish_adult":
        if "sync_flash" in cols:
            flash_idx = np.where(df["sync_flash"].fillna("").astype(str).str.upper().eq("ON").to_numpy())[0]
            events["Sync Flash"] = _coalesce_video_frames(flash_idx.tolist(), info, min_gap=3)

        st_col = "head_tracking_state" if "head_tracking_state" in cols else ("tracking_state" if "tracking_state" in cols else "")
        if st_col:
            str_idx = np.where(df[st_col].fillna("").astype(str).str.strip().str.lower().eq("struggle").to_numpy())[0]
            events["Struggle / Blur"] = _coalesce_video_frames(str_idx.tolist(), info, min_gap=3)

        if "eye_tracking_state" in cols:
            events["Eye Low-Conf / Occluded"] = _coalesce_video_frames(
                _find_flagged_rows(df, ["eye_tracking_state"], ignore_vals={"flash", "struggle"}), info, min_gap=2
            )

        if "left_eye_vel_deg_s" in cols and "right_eye_vel_deg_s" in cols:
            vl = np.abs(pd.to_numeric(df["left_eye_vel_deg_s"], errors="coerce").to_numpy())
            vr = np.abs(pd.to_numeric(df["right_eye_vel_deg_s"], errors="coerce").to_numpy())
            spd = np.fmax(np.nan_to_num(vl, nan=-1.0), np.nan_to_num(vr, nan=-1.0))
            spd = np.where(spd >= 0.0, spd, np.nan)
            fin = spd[np.isfinite(spd)]
            if len(fin) > 10:
                thr = max(float(np.percentile(fin, 98)), 15.0)
                events["Eye Saccade (Top 2%)"] = _find_peak_frames(spd, thr, info, min_gap=3)

        if "head_dtheta_deg" in cols or ("head_dx_px" in cols and "head_dy_px" in cols):
            dt = (
                np.abs(pd.to_numeric(df["head_dtheta_deg"], errors="coerce").to_numpy())
                if "head_dtheta_deg" in cols
                else np.zeros(len(df), dtype=np.float64)
            )
            hd = (
                np.hypot(
                    pd.to_numeric(df["head_dx_px"], errors="coerce").to_numpy(),
                    pd.to_numeric(df["head_dy_px"], errors="coerce").to_numpy(),
                )
                if ("head_dx_px" in cols and "head_dy_px" in cols)
                else np.zeros(len(df), dtype=np.float64)
            )
            bad_h = np.where((np.isfinite(dt) & (dt >= 5.0)) | (np.isfinite(hd) & (hd >= 15.0)))[0]
            events["Large Head Shift / Tilt"] = _coalesce_video_frames(bad_h.tolist(), info, min_gap=5)

    elif aid == "zfish_rheotaxis":
        if "water_flow" in cols:
            events["Water Flow Change"] = _find_transitions(df["water_flow"], info)
        flag_cols = [c for c in ("head_tracking_state", "tail_tracking_state", "tracking_state") if c in cols]
        if flag_cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, flag_cols), info, min_gap=2)
        if "tail_tip_angle_deg" in cols:
            sig = np.abs(pd.to_numeric(df["tail_tip_angle_deg"], errors="coerce").to_numpy())
            fin = sig[np.isfinite(sig)]
            if len(fin) > 10:
                events["Large Tail Bend (Top 5%)"] = _find_peak_frames(sig, max(float(np.percentile(fin, 95)), 12.0), info, min_gap=3)

    elif aid == "pupil":
        flag_cols = [c for c in ("tracking_state",) if c in cols]
        if flag_cols:
            events["Blink / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, flag_cols), info, min_gap=2)
        if "fit_rmse_px" in cols:
            rmse = pd.to_numeric(df["fit_rmse_px"], errors="coerce").to_numpy()
            fin = rmse[np.isfinite(rmse)]
            if len(fin) > 10:
                events["High Fit RMSE (Top 5%)"] = _find_peak_frames(rmse, float(np.percentile(fin, 95)), info, min_gap=3)
        if "visible_light" in cols:
            events["Light Change"] = _find_transitions(df["visible_light"], info)

    elif aid == "predation":
        m_col = "dunnart_tracking_state" if "dunnart_tracking_state" in cols else "mouse_tracking_state"
        if m_col in cols:
            lbl = "Dunnart Flagged" if m_col.startswith("dunnart") else "Mouse Flagged"
            events[lbl] = _coalesce_video_frames(_find_flagged_rows(df, [m_col]), info, min_gap=2)
        if "cricket_tracking_state" in cols:
            events["Cricket Flagged"] = _coalesce_video_frames(_find_flagged_rows(df, ["cricket_tracking_state"]), info, min_gap=2)
        dist_col = "nose_cricket_dist_cm" if "nose_cricket_dist_cm" in cols else ("mouse_cricket_dist_cm" if "mouse_cricket_dist_cm" in cols else "")
        if dist_col:
            d = pd.to_numeric(df[dist_col], errors="coerce").to_numpy()
            inv = np.where(np.isfinite(d) & (d <= 5.0), 5.0 - d, np.nan)
            events["Close Approach (<5 cm)"] = _find_peak_frames(inv, 0.01, info, min_gap=5)

    elif aid == "looming":
        if "stimulus" in cols:
            vals = df["stimulus"].fillna("").astype(str).str.strip().str.lower().to_numpy()
            if len(vals) >= 2:
                active_on = (~np.isin(vals, ["off", "none", "0", "false", ""]))
                onsets = np.where(active_on[1:] & (~active_on[:-1]))[0] + 1
                if len(onsets) == 0:
                    events["Stimulus Change"] = _find_transitions(df["stimulus"], info)
                else:
                    events["Stimulus Onset"] = _coalesce_video_frames(onsets.tolist(), info, min_gap=3)
        if "in_shelter" in cols:
            events["Shelter Entry / Exit"] = _find_transitions(df["in_shelter"], info)
        if "tracking_state" in cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, ["tracking_state"]), info, min_gap=2)

    elif aid == "pole_descent":
        for col, lbl in (("region", "Region Change"), ("zone", "Zone Change"), ("quadrant", "Quadrant Change")):
            if col in cols:
                events[lbl] = _find_transitions(df[col], info)
        if "tracking_state" in cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, ["tracking_state"]), info, min_gap=2)

    elif aid in ("h_box", "open_field"):
        if "zone" in cols:
            events["Zone Change"] = _find_transitions(df["zone"], info)
        if "visible_light" in cols:
            events["Light Change"] = _find_transitions(df["visible_light"], info)
        if "tracking_state" in cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, ["tracking_state"]), info, min_gap=2)

    else:
        state_flag_cols = [c for c in profile.state_cols if "tracking_state" in c.lower() or c.lower().endswith("_state")]
        if state_flag_cols:
            events["Flagged / Occluded"] = _coalesce_video_frames(_find_flagged_rows(df, state_flag_cols), info, min_gap=2)
        for col in profile.state_cols:
            if col not in state_flag_cols and col in cols:
                pretty = col.replace("_", " ").title()
                events[f"{pretty} Change"] = _find_transitions(df[col], info)

    return OrderedDict((k, v) for k, v in events.items() if v)


def _clean_json_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return None if not math.isfinite(fval) else round(fval, 4)
    if pd.isna(val):
        return None
    return str(val)


def extract_csv_snapshot(
    df: Optional[pd.DataFrame],
    source_frame: int,
    fps: float,
    video_frame: int,
    profile: Optional[AssayProfile] = None,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Extract frame timestamp and key state/kinematic fields adapted to ``profile``."""
    fallback_t = round(float(video_frame) / max(fps, 1e-6), 4)
    if df is None or len(df) == 0:
        return fallback_t, {}

    if profile is None:
        profile = detect_assay_profile([str(c) for c in df.columns])

    row_idx = max(0, min(len(df) - 1, int(source_frame)))
    row = df.iloc[row_idx]

    time_s = fallback_t
    if "time_s" in df.columns:
        t_raw = row["time_s"]
        if pd.notna(t_raw) and math.isfinite(float(t_raw)):
            time_s = round(float(t_raw), 4)

    snap: Dict[str, Any] = {}
    for col in profile.state_cols:
        if col in df.columns:
            snap[col] = _clean_json_value(row[col])
    for col in df.columns:
        sname = str(col)
        if sname in snap:
            continue
        if any(tok in sname.lower() for tok in STATE_COL_TOKENS):
            snap[sname] = _clean_json_value(row[col])

    num_count = 0
    num_candidates = list(profile.numeric_cols) + [c for c in PREFERRED_NUMERIC_COLS if c not in profile.numeric_cols]
    for col in num_candidates:
        if col in df.columns and col not in snap:
            snap[col] = _clean_json_value(row[col])
            num_count += 1
            if num_count >= 8:
                break

    if num_count == 0:
        for col in df.columns:
            sname = str(col)
            if sname in snap or sname.lower() in SKIP_NUMERIC_COLS:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                snap[sname] = _clean_json_value(row[col])
                num_count += 1
                if num_count >= 6:
                    break

    return time_s, snap


def _build_contact_sheet_tile(
    rgb: np.ndarray,
    video_frame: int,
    source_frame: int,
    time_s: Optional[float],
    tags: List[str],
    note: str,
    tile_w: int = 640,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = tile_w / float(max(1, w))
    tile_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    header_h = 46
    canvas = np.full((tile_h + header_h, tile_w, 3), (24, 27, 34), dtype=np.uint8)
    canvas[header_h:, :] = resized

    t_str = f"{time_s:.3f}s" if time_s is not None else "N/A"
    tag_str = ", ".join(tags) if tags else "marked"
    line1 = f"v={video_frame} | s={source_frame} | t={t_str} | [{tag_str}]"
    line2 = (note.strip()[:88] + "...") if len(note.strip()) > 91 else note.strip()

    cv2.putText(canvas, line1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 110, 110), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(canvas, line2, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 240), 1, cv2.LINE_AA)
    return canvas


def _build_stage_contact_sheet_tile(
    rgb: np.ndarray,
    stage_title: str,
    scope_label: str,
    tags: List[str],
    note: str,
    tile_w: int = 640,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = tile_w / float(max(1, w))
    tile_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    header_h = 46
    canvas = np.full((tile_h + header_h, tile_w, 3), (24, 27, 34), dtype=np.uint8)
    canvas[header_h:, :] = resized

    tag_str = ", ".join(tags) if tags else "stage_note"
    line1 = f"{stage_title} | {scope_label} | [{tag_str}]"
    if len(line1) > 76:
        line1 = line1[:73] + "..."
    line2 = (note.strip()[:88] + "...") if len(note.strip()) > 91 else note.strip()

    cv2.putText(canvas, line1, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (56, 189, 248), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(canvas, line2, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 228, 240), 1, cv2.LINE_AA)
    return canvas


def _assemble_contact_grid(tiles: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    if not tiles:
        return None
    ncols = min(3, len(tiles))
    nrows = math.ceil(len(tiles) / ncols)
    th, tw = tiles[0].shape[:2]
    grid = np.full((nrows * th, ncols * tw, 3), (20, 22, 28), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, ncols)
        if tile.shape[:2] != (th, tw):
            tile = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)
        grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    return grid


def _fmt_snap_val(val: Any) -> str:
    if val is None:
        return "NaN"
    if isinstance(val, float):
        s = f"{val:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return str(val)


def _summarize_snapshot(snap: Dict[str, Any], max_items: int = 7) -> str:
    if not snap:
        return "—"
    return ", ".join(f"{k}={_fmt_snap_val(v)}" for k, v in list(snap.items())[:max_items])


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return cleaned.strip("_") or "stage"


def export_feedback_report(
    info: Optional[CompanionInfo],
    reader: Optional[VideoReader],
    df: Optional[pd.DataFrame],
    marked: Dict[int, MarkedFrame],
    overall_feedback: str,
    output_md_path: Path,
    profile: Optional[AssayProfile] = None,
    stage_bundle: Optional[StageBundle] = None,
    stage_feedback: Optional[Union[Dict[Tuple[str, Optional[int]], StageFeedback], Sequence[StageFeedback]]] = None,
    raw_reader: Optional[VideoReader] = None,
    available_stage_tags: Optional[Sequence[str]] = None,
) -> Path:
    """Save lossless error-frame & stage PNGs, contact sheets, and an agent-ready Markdown report."""
    if info is None and stage_bundle is None:
        raise ValueError("Cannot export feedback without a tracked video or stage bundle.")

    if profile is None:
        if info is not None:
            profile = detect_assay_profile(info.csv_columns, info.tracked_video)
        else:
            profile = ASSAY_PRESETS["generic"]

    out_md = Path(output_md_path).expanduser().resolve()
    out_md.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out_md.parent / f"{out_md.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    sorted_frames = [marked[k] for k in sorted(marked.keys())] if (info is not None and reader is not None) else []
    tiles: List[np.ndarray] = []
    frame_records: List[Dict[str, Any]] = []

    for mf in sorted_frames:
        assert info is not None and reader is not None
        actual_vf, rgb = reader.get_frame_rgb(mf.video_frame)
        src_f = compute_source_frame(actual_vf, info)
        time_s, snap = extract_csv_snapshot(df, src_f, info.video_fps, actual_vf, profile=profile)
        if mf.csv_snapshot and not snap:
            snap = dict(mf.csv_snapshot)
        if time_s is None:
            time_s = mf.time_s

        img_name = f"frame_v{actual_vf:06d}_s{src_f:06d}.png"
        img_path = (frames_dir / img_name).resolve()
        cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        tiles.append(
            _build_contact_sheet_tile(
                rgb=rgb,
                video_frame=actual_vf,
                source_frame=src_f,
                time_s=time_s,
                tags=list(mf.tags),
                note=mf.note,
            )
        )
        frame_records.append(
            {
                "video_frame": actual_vf,
                "source_frame": src_f,
                "time_s": time_s,
                "tags": list(mf.tags),
                "note": mf.note,
                "image_path": str(img_path),
                "csv_snapshot": snap,
            }
        )

    contact_sheet_path: Optional[Path] = None
    frame_grid = _assemble_contact_grid(tiles)
    if frame_grid is not None:
        contact_sheet_path = (frames_dir / "contact_sheet.png").resolve()
        cv2.imwrite(str(contact_sheet_path), cv2.cvtColor(frame_grid, cv2.COLOR_RGB2BGR))

    # Stage feedback snapshots & contact sheet
    stage_records: List[Dict[str, Any]] = []
    stage_tiles: List[np.ndarray] = []
    if stage_bundle is not None and stage_feedback:
        stage_order = {s.stage_id: idx for idx, s in enumerate(stage_bundle.stages)}
        stage_lookup = {s.stage_id: s for s in stage_bundle.stages}
        sfb_iter = stage_feedback.values() if isinstance(stage_feedback, dict) else stage_feedback
        ordered_sfb = sorted(
            sfb_iter,
            key=lambda sf: (stage_order.get(sf.stage_id, 9999), -1 if sf.source_frame is None else sf.source_frame),
        )
        for sf in ordered_sfb:
            spec = stage_lookup.get(sf.stage_id)
            img_path_str: Optional[str] = None
            src_artifact_str: Optional[str] = None
            metrics_dict: Dict[str, Any] = {}
            resolved_sf = sf.source_frame
            if spec is not None:
                metrics_dict = get_stage_metrics_for_frame(spec, sf.source_frame)
                rgb_s, art_p, r_sf = resolve_stage_image_rgb(spec, sf.source_frame, info, reader, raw_reader)
                if r_sf is not None:
                    resolved_sf = r_sf
                if art_p is not None:
                    src_artifact_str = str(art_p)
                if rgb_s is not None:
                    f_tok = "session" if resolved_sf is None else f"s{resolved_sf:06d}"
                    sname = f"stage_{_safe_slug(sf.stage_id)}_{f_tok}.png"
                    sp = (frames_dir / sname).resolve()
                    cv2.imwrite(str(sp), cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR))
                    img_path_str = str(sp)
                    scope_lbl = "session" if resolved_sf is None else f"src={resolved_sf}"
                    stage_tiles.append(
                        _build_stage_contact_sheet_tile(
                            rgb=rgb_s,
                            stage_title=sf.stage_title,
                            scope_label=scope_lbl,
                            tags=list(sf.tags),
                            note=sf.note,
                        )
                    )
            stage_records.append(
                {
                    "stage_id": sf.stage_id,
                    "stage_title": sf.stage_title,
                    "source_frame": resolved_sf,
                    "tags": list(sf.tags),
                    "note": sf.note,
                    "metrics": {k: _clean_json_value(v) for k, v in metrics_dict.items()},
                    "source_artifact": src_artifact_str,
                    "image_path": img_path_str,
                }
            )

    stage_contact_sheet_path: Optional[Path] = None
    stage_grid = _assemble_contact_grid(stage_tiles)
    if stage_grid is not None:
        stage_contact_sheet_path = (frames_dir / "stage_contact_sheet.png").resolve()
        cv2.imwrite(str(stage_contact_sheet_path), cv2.cvtColor(stage_grid, cv2.COLOR_RGB2BGR))

    exported_at = datetime.now().isoformat(timespec="seconds")
    title_target = (
        info.tracked_video.name
        if info is not None
        else (stage_bundle.manifest_path.name if stage_bundle and stage_bundle.manifest_path else "Stage Bundle")
    )
    payload: Dict[str, Any] = {
        "schema_version": "1.2",
        "exported_at": exported_at,
        "assay_id": profile.assay_id,
        "assay_label": profile.label,
        "tracked_structures": list(profile.tracked_structures),
        "available_tags": list(profile.quick_tags),
        "available_stage_tags": list(available_stage_tags or STAGE_QUICK_TAGS),
        "tracked_video": str(info.tracked_video) if info is not None else (str(stage_bundle.tracked_video) if stage_bundle and stage_bundle.tracked_video else None),
        "csv_path": str(info.csv_path) if info and info.csv_path else (str(stage_bundle.csv_path) if stage_bundle and stage_bundle.csv_path else None),
        "raw_video": str(info.raw_video) if info and info.raw_video else (str(stage_bundle.video) if stage_bundle and stage_bundle.video else None),
        "stage_bundle_path": str(stage_bundle.manifest_path) if stage_bundle and stage_bundle.manifest_path else None,
        "video_fps": round(info.video_fps, 4) if info is not None else None,
        "video_frame_count": info.video_frame_count if info is not None else None,
        "video_width": info.video_width if info is not None else None,
        "video_height": info.video_height if info is not None else None,
        "csv_frame_count": info.csv_frame_count if info is not None else None,
        "frame_stride": info.frame_stride if info is not None else 1,
        "overall_feedback": overall_feedback,
        "contact_sheet_path": str(contact_sheet_path) if contact_sheet_path else None,
        "stage_contact_sheet_path": str(stage_contact_sheet_path) if stage_contact_sheet_path else None,
        "marked_frames": frame_records,
        "stage_feedback": stage_records,
    }

    structs_txt = ", ".join(profile.tracked_structures) if profile.tracked_structures else "—"
    lines: List[str] = [
        f"# Tracking Review Feedback: {title_target}",
        "",
        "## Session Metadata",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    if info is not None:
        lines.extend(
            [
                f"| Tracked Video | [{info.tracked_video.name}](file://{info.tracked_video}) |",
                f"| Assay | {profile.label} (`{profile.assay_id}`) |",
                f"| Tracked Structures | {structs_txt} |",
                f"| Companion CSV | {f'[{info.csv_path.name}](file://{info.csv_path})' if info.csv_path else '_None detected_'} |",
                f"| Raw Video | {f'[{info.raw_video.name}](file://{info.raw_video})' if info.raw_video else '_None detected_'} |",
                f"| Video Geometry | `{info.video_width}×{info.video_height}` · `{info.video_frame_count}` frames @ `{info.video_fps:.2f} fps` |",
                f"| Source / CSV Mapping | `{info.csv_frame_count if info.csv_frame_count is not None else 'N/A'}` rows · stride `{info.frame_stride}` (`source_frame = video_frame * {info.frame_stride}`) |",
            ]
        )
    if stage_bundle is not None:
        sb_desc = (
            f"[{stage_bundle.manifest_path.name}](file://{stage_bundle.manifest_path}) (`{len(stage_bundle.stages)}` stages)"
            if stage_bundle.manifest_path
            else f"_Fallback `_tracking_cache/` bundle_ (`{len(stage_bundle.stages)}` stages)"
        )
        lines.append(f"| Stage Bundle | {sb_desc} |")
        if stage_bundle.script:
            lines.append(f"| Tracker Script | [{stage_bundle.script.name}](file://{stage_bundle.script}) |")
    lines.extend(
        [
            f"| Exported At | `{exported_at}` |",
            f"| Frame Contact Sheet | {f'[contact_sheet.png](file://{contact_sheet_path})' if contact_sheet_path else '_No marked frames_'} |",
            f"| Stage Contact Sheet | {f'[stage_contact_sheet.png](file://{stage_contact_sheet_path})' if stage_contact_sheet_path else '_No marked stages_'} |",
            "",
            "## Overall Feedback",
            "",
            overall_feedback.strip() if overall_feedback.strip() else "_None provided._",
            "",
            f"## Marked Error Frames ({len(frame_records)})",
            "",
        ]
    )

    if frame_records:
        lines.extend(
            [
                "| Video Frame | Source Frame | Time (s) | Tags | Note | State / Summary | Frame Image |",
                "|---:|---:|---:|---|---|---|---|",
            ]
        )
        for rec in frame_records:
            t_str = f"{rec['time_s']:.3f}" if rec["time_s"] is not None else "N/A"
            tags_str = _escape_md_cell(", ".join(rec["tags"])) if rec["tags"] else "—"
            note_str = _escape_md_cell(rec["note"]) if rec["note"].strip() else "—"
            summary_str = _escape_md_cell(_summarize_snapshot(rec["csv_snapshot"]))
            img_p = Path(rec["image_path"])
            lines.append(
                f"| {rec['video_frame']} | {rec['source_frame']} | {t_str} | {tags_str} | {note_str} | `{summary_str}` | [{img_p.name}](file://{img_p}) |"
            )
    else:
        lines.append("_No individual frames were marked._")

    if stage_records:
        lines.extend(
            [
                "",
                f"## Pipeline Stage Feedback ({len(stage_records)})",
                "",
                "| Stage | Scope / Source Frame | Tags | Note | Metrics | Stage Image |",
                "|---|---|---|---|---|---|",
            ]
        )
        for rec in stage_records:
            scope_str = "session" if rec["source_frame"] is None else f"src {rec['source_frame']}"
            tags_str = _escape_md_cell(", ".join(rec["tags"])) if rec["tags"] else "—"
            note_str = _escape_md_cell(rec["note"]) if rec["note"].strip() else "—"
            met_str = _escape_md_cell(_summarize_stage_metrics(rec["metrics"]))
            if rec["image_path"]:
                img_p = Path(rec["image_path"])
                img_cell = f"[{img_p.name}](file://{img_p})"
            else:
                img_cell = "_No image_"
            lines.append(
                f"| {rec['stage_title']} (`{rec['stage_id']}`) | {scope_str} | {tags_str} | {note_str} | `{met_str}` | {img_cell} |"
            )

    lines.extend(
        [
            "",
            "## Machine-Readable Payload",
            "",
            "```json",
            json.dumps(payload, indent=2),
            "```",
            "",
        ]
    )

    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def load_feedback_report(md_path: Path) -> Dict[str, Any]:
    """Parse the embedded machine-readable JSON payload from a ``*_feedback.md`` report."""
    p = Path(md_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Feedback file not found: {p}")
    text = p.read_text(encoding="utf-8")
    matches = re.findall(r"```json\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if not matches:
        raise ValueError(f"No fenced ```json payload block found in {p}")
    data = json.loads(matches[-1])
    if "tracked_video" not in data and "stage_bundle_path" not in data:
        raise ValueError(f"Feedback JSON payload missing 'tracked_video' or 'stage_bundle_path' in {p}")
    for req_key in ("overall_feedback", "marked_frames"):
        if req_key not in data:
            raise ValueError(f"Feedback JSON payload missing required key '{req_key}' in {p}")
    data.setdefault("stage_feedback", [])
    return data


class ReviewApp:
    """Tkinter desktop application for tracked behavioral video & pipeline stage inspection."""

    def __init__(self, root: tk.Tk, initial_path: Optional[Path] = None) -> None:
        self.root = root
        self.root.title("Spec2Track — Tracked Video & Pipeline Stage Reviewer")
        self.root.geometry("1420x900")
        self.root.minsize(1060, 700)
        self.root.configure(bg=DARK_BG)

        self.info: Optional[CompanionInfo] = None
        self.reader: Optional[VideoReader] = None
        self.raw_reader: Optional[VideoReader] = None
        self.df: Optional[pd.DataFrame] = None
        self.marked: Dict[int, MarkedFrame] = {}

        self.stage_bundle: Optional[StageBundle] = None
        self.stage_feedback: Dict[Tuple[str, Optional[int]], StageFeedback] = {}
        self.current_stage_idx: int = 0
        self.stage_source_frame: Optional[int] = None
        self._stage_img_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._stage_photo_refs: List[ImageTk.PhotoImage] = []
        self._stage_grid_boxes: List[Tuple[int, int, int, int, int]] = []
        self._stage_pan: Tuple[float, float] = (0.0, 0.0)
        self._drag_start: Optional[Tuple[int, int, float, float]] = None
        self._drag_moved: bool = False
        self._inspect_running: bool = False

        self.current_vf = 0
        self._current_rgb: Optional[np.ndarray] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._last_dir = Path.cwd()
        self._last_exported_md: Optional[Path] = None

        self.playing = False
        self._play_after_id: Optional[str] = None
        self._suppress_tag_callback = False
        self._suppress_stage_tag_callback = False

        self.profile: AssayProfile = ASSAY_PRESETS["generic"]
        self.auto_profile: AssayProfile = ASSAY_PRESETS["generic"]
        self.active_tags: List[str] = list(self.profile.quick_tags)
        self.active_stage_tags: List[str] = list(STAGE_QUICK_TAGS)
        self.assay_events: "OrderedDict[str, List[int]]" = OrderedDict()

        self.speed_var = tk.StringVar(value="1x")
        self.jump_mode_var = tk.StringVar(value="Video")
        self.jump_entry_var = tk.StringVar()
        self.assay_var = tk.StringVar(value=f"Auto: {self.profile.label}")
        self.event_var = tk.StringVar(value="No CSV events")
        self.note_var = tk.StringVar()
        self.header_info_var = tk.StringVar(
            value="Open a tracked video (*_tracked.mp4), stage bundle (*_stages.json), or feedback report (*_feedback.md)."
        )
        self.pos_readout_var = tk.StringVar(value="Vid: — | Src: — | t = —")
        self.telemetry_var = tk.StringVar(value="CSV Telemetry: —")
        self.status_var = tk.StringVar(value="Ready.")
        self.tag_vars: Dict[str, tk.BooleanVar] = {}
        self.stage_tag_vars: Dict[str, tk.BooleanVar] = {}

        self.stage_frame_var = tk.StringVar(value="—")
        self.stage_view_var = tk.StringVar(value="Single Stage")
        self.stage_zoom_var = tk.StringVar(value="Fit")
        self.stage_title_var = tk.StringVar(value="No stages loaded")
        self.stage_desc_var = tk.StringVar(
            value="Open a tracked video (auto-discovers _tracking_cache/) or a *_stages.json manifest."
        )
        self.stage_metrics_var = tk.StringVar(value="Stage Metrics: —")
        self.stage_note_var = tk.StringVar()

        self._configure_styles()
        self._build_ui()
        self._bind_events()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if initial_path is not None:
            p = Path(initial_path).expanduser()
            suf = p.suffix.lower()
            if suf == ".md":
                self.load_feedback_file(p)
            elif suf == ".json":
                self.open_stages_file(p)
            else:
                self.open_video(p)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=DARK_BG, foreground=TEXT_FG, font=("Helvetica", 11))
        style.configure("TFrame", background=DARK_BG)
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("TLabel", background=DARK_BG, foreground=TEXT_FG)
        style.configure("Panel.TLabel", background=PANEL_BG, foreground=TEXT_FG)
        style.configure("Muted.TLabel", background=PANEL_BG, foreground=MUTED_FG, font=("Helvetica", 10))
        style.configure("TopMuted.TLabel", background=DARK_BG, foreground=MUTED_FG, font=("Helvetica", 10))
        style.configure("Telemetry.TLabel", background=FIELD_BG, foreground=CYAN_ACCENT, font=("Courier", 10), padding=(8, 5))

        style.configure("TButton", background=CTRL_BG, foreground=TEXT_FG, borderwidth=1, padding=(8, 4))
        style.map("TButton", background=[("active", "#3b4352"), ("pressed", "#495365")])

        style.configure("Accent.TButton", background="#0284c7", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 5))
        style.map("Accent.TButton", background=[("active", "#0369a1")])

        style.configure("Mark.TButton", background="#991b1b", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 4))
        style.map("Mark.TButton", background=[("active", "#dc2626")])

        style.configure("Export.TButton", background="#15803d", foreground="#ffffff", font=("Helvetica", 11, "bold"), padding=(10, 5))
        style.map("Export.TButton", background=[("active", "#16a34a")])

        style.configure("Step.TButton", background="#232834", foreground=TEXT_FG, borderwidth=1, padding=(7, 4), font=("Helvetica", 10))
        style.map("Step.TButton", background=[("active", "#343b4c")])

        style.configure("StepActive.TButton", background="#0284c7", foreground="#ffffff", borderwidth=1, padding=(7, 4), font=("Helvetica", 10, "bold"))
        style.map("StepActive.TButton", background=[("active", "#0369a1")])

        style.configure("StepMarked.TButton", background="#7f1d1d", foreground="#ffffff", borderwidth=1, padding=(7, 4), font=("Helvetica", 10, "bold"))
        style.map("StepMarked.TButton", background=[("active", "#991b1b")])

        style.configure("TNotebook", background=PANEL_BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CTRL_BG, foreground=MUTED_FG, padding=(12, 5), font=("Helvetica", 11, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#0284c7"), ("active", "#3b4352")], foreground=[("selected", "#ffffff"), ("active", TEXT_FG)])

        style.configure("TCheckbutton", background=PANEL_BG, foreground=TEXT_FG)
        style.map("TCheckbutton", background=[("active", CTRL_BG)])

        style.configure("TEntry", fieldbackground=FIELD_BG, foreground=TEXT_FG, insertcolor=TEXT_FG)
        style.configure("TCombobox", fieldbackground=FIELD_BG, background=CTRL_BG, foreground=TEXT_FG)

        style.configure(
            "Treeview",
            background=FIELD_BG,
            fieldbackground=FIELD_BG,
            foreground=TEXT_FG,
            rowheight=24,
            borderwidth=0,
        )
        style.configure("Treeview.Heading", background=CTRL_BG, foreground=TEXT_FG, font=("Helvetica", 10, "bold"))
        style.map("Treeview", background=[("selected", "#1d4ed8")], foreground=[("selected", "#ffffff")])

    def _build_ui(self) -> None:
        # Top toolbar
        top_bar = ttk.Frame(self.root, padding=(10, 8))
        top_bar.pack(fill=tk.X)

        ttk.Button(top_bar, text="Open Tracked Video…", style="Accent.TButton", command=self._on_open_video_dialog).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top_bar, text="Open Stages (.json)…", command=self._on_open_stages_dialog).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top_bar, text="Load Feedback…", command=self._on_load_feedback_dialog).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(top_bar, text="Assay:", style="TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.assay_combo = ttk.Combobox(
            top_bar,
            textvariable=self.assay_var,
            values=[f"Auto: {self.auto_profile.label}"] + [p.label for p in ASSAY_PRESETS.values()],
            width=26,
            state="readonly",
        )
        self.assay_combo.pack(side=tk.LEFT, padx=(0, 12))
        self.assay_combo.bind("<<ComboboxSelected>>", self._on_assay_selected)
        ttk.Label(top_bar, textvariable=self.header_info_var, style="TopMuted.TLabel").pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Main horizontal paned window
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#0f1115", sashwidth=6, relief=tk.FLAT)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))

        left_pane = ttk.Frame(paned, style="Panel.TFrame", padding=6)
        right_pane = ttk.Frame(paned, style="Panel.TFrame", padding=8)
        paned.add(left_pane, stretch="always", minsize=660)
        paned.add(right_pane, stretch="never", minsize=360)

        # Left Pane Notebook: Tab 1 (Video Review) & Tab 2 (Pipeline Stages)
        self.mode_notebook = ttk.Notebook(left_pane)
        self.mode_notebook.pack(fill=tk.BOTH, expand=True)

        self.video_tab = ttk.Frame(self.mode_notebook, style="Panel.TFrame", padding=4)
        self.stages_tab = ttk.Frame(self.mode_notebook, style="Panel.TFrame", padding=4)
        self.mode_notebook.add(self.video_tab, text="Video Review")
        self.mode_notebook.add(self.stages_tab, text="Pipeline Stages")

        # --- Tab 1: Video Review ---
        self.video_canvas = tk.Canvas(self.video_tab, bg="#0e1014", highlightthickness=1, highlightbackground="#303642")
        self.video_canvas.pack(fill=tk.BOTH, expand=True)

        self.timeline_canvas = tk.Canvas(self.video_tab, height=36, bg=FIELD_BG, highlightthickness=1, highlightbackground="#303642", cursor="hand2")
        self.timeline_canvas.pack(fill=tk.X, pady=(8, 6))

        ctrl_row = ttk.Frame(self.video_tab, style="Panel.TFrame")
        ctrl_row.pack(fill=tk.X, pady=(0, 6))

        for lbl, cmd in (
            ("|<", lambda: self.goto_frame(0)),
            ("-10", lambda: self.step_frames(-10)),
            ("-1", lambda: self.step_frames(-1)),
        ):
            ttk.Button(ctrl_row, text=lbl, width=4, command=cmd).pack(side=tk.LEFT, padx=2)

        self.play_btn = ttk.Button(ctrl_row, text="Play", width=6, command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=4)

        for lbl, cmd in (
            ("+1", lambda: self.step_frames(1)),
            ("+10", lambda: self.step_frames(10)),
            (">|", self._goto_end),
        ):
            ttk.Button(ctrl_row, text=lbl, width=4, command=cmd).pack(side=tk.LEFT, padx=2)

        ttk.Combobox(ctrl_row, textvariable=self.speed_var, values=("0.25x", "0.5x", "1x", "2x"), width=5, state="readonly").pack(side=tk.LEFT, padx=(6, 10))

        ttk.Label(ctrl_row, text="Go to:", style="Panel.TLabel").pack(side=tk.LEFT)
        self.jump_entry = ttk.Entry(ctrl_row, textvariable=self.jump_entry_var, width=8)
        self.jump_entry.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Combobox(ctrl_row, textvariable=self.jump_mode_var, values=("Video", "Source"), width=6, state="readonly").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(ctrl_row, text="Go", width=3, command=self._on_jump).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(ctrl_row, textvariable=self.pos_readout_var, style="Panel.TLabel", font=("Courier", 10)).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(ctrl_row, text="Prev [", width=6, command=lambda: self._jump_mark(-1)).pack(side=tk.RIGHT, padx=(2, 0))
        ttk.Button(ctrl_row, text="Next ]", width=6, command=lambda: self._jump_mark(1)).pack(side=tk.RIGHT, padx=(4, 2))
        self.mark_btn = ttk.Button(ctrl_row, text="Mark Frame (M)", style="Mark.TButton", command=self.toggle_mark_current)
        self.mark_btn.pack(side=tk.RIGHT, padx=(6, 2))

        tag_row = ttk.Frame(self.video_tab, style="Panel.TFrame")
        tag_row.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(tag_row, text="Tags:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.tags_frame = ttk.Frame(tag_row, style="Panel.TFrame")
        self.tags_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(tag_row, text="+", width=2, command=self._on_add_custom_tag).pack(side=tk.RIGHT, padx=(4, 0))
        self._rebuild_tag_widgets()

        note_row = ttk.Frame(self.video_tab, style="Panel.TFrame")
        note_row.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(note_row, text="Note:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.note_entry = ttk.Entry(note_row, textvariable=self.note_var)
        self.note_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(note_row, text="Save Note", command=self._save_current_note).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(note_row, text="Event:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.event_combo = ttk.Combobox(
            note_row,
            textvariable=self.event_var,
            values=["No CSV events"],
            width=24,
            state="readonly",
        )
        self.event_combo.pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(note_row, text="<", width=3, command=lambda: self._jump_event(-1)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(note_row, text=">", width=3, command=lambda: self._jump_event(1)).pack(side=tk.LEFT)

        ttk.Label(self.video_tab, textvariable=self.telemetry_var, style="Telemetry.TLabel", anchor="w").pack(fill=tk.X)

        # --- Tab 2: Pipeline Stages ---
        stage_ctrl = ttk.Frame(self.stages_tab, style="Panel.TFrame")
        stage_ctrl.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(stage_ctrl, text="Prev Stage", command=lambda: self.step_stage(-1)).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(stage_ctrl, text="Next Stage", command=lambda: self.step_stage(1)).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(stage_ctrl, text="Frame:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 3))
        self.stage_frame_combo = ttk.Combobox(stage_ctrl, textvariable=self.stage_frame_var, values=["—"], width=10, state="readonly")
        self.stage_frame_combo.pack(side=tk.LEFT, padx=(0, 2))
        self.stage_frame_combo.bind("<<ComboboxSelected>>", self._on_stage_frame_selected)
        ttk.Button(stage_ctrl, text="<", width=2, command=lambda: self._step_stage_frame(-1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(stage_ctrl, text=">", width=2, command=lambda: self._step_stage_frame(1)).pack(side=tk.LEFT, padx=(1, 4))
        ttk.Button(stage_ctrl, text="Sync Video", command=self._sync_stage_to_current_video_frame).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(stage_ctrl, text="View:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 3))
        view_combo = ttk.Combobox(
            stage_ctrl,
            textvariable=self.stage_view_var,
            values=("Single Stage", "Prev → Current", "All Stages Grid"),
            width=14,
            state="readonly",
        )
        view_combo.pack(side=tk.LEFT, padx=(0, 6))
        view_combo.bind("<<ComboboxSelected>>", lambda _e: self._reset_stage_pan_and_redraw())

        ttk.Label(stage_ctrl, text="Zoom:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 3))
        zoom_combo = ttk.Combobox(
            stage_ctrl,
            textvariable=self.stage_zoom_var,
            values=("Fit", "100%", "200%", "300%"),
            width=6,
            state="readonly",
        )
        zoom_combo.pack(side=tk.LEFT, padx=(0, 6))
        zoom_combo.bind("<<ComboboxSelected>>", lambda _e: self._reset_stage_pan_and_redraw())

        self.inspect_btn = ttk.Button(stage_ctrl, text="Run --inspect-stages…", command=self._on_run_inspect_stages_dialog)
        self.inspect_btn.pack(side=tk.RIGHT)

        self.stepper_frame = ttk.Frame(self.stages_tab, style="Panel.TFrame")
        self.stepper_frame.pack(fill=tk.X, pady=(0, 6))

        stage_info = ttk.Frame(self.stages_tab, style="Panel.TFrame")
        stage_info.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(stage_info, textvariable=self.stage_title_var, style="Panel.TLabel", font=("Helvetica", 11, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(stage_info, textvariable=self.stage_desc_var, style="Muted.TLabel").pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.stage_canvas = tk.Canvas(self.stages_tab, bg="#0e1014", highlightthickness=1, highlightbackground="#303642", cursor="hand2")
        self.stage_canvas.pack(fill=tk.BOTH, expand=True)

        stage_tag_row = ttk.Frame(self.stages_tab, style="Panel.TFrame")
        stage_tag_row.pack(fill=tk.X, pady=(6, 4))
        ttk.Label(stage_tag_row, text="Stage Tags:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.stage_tags_frame = ttk.Frame(stage_tag_row, style="Panel.TFrame")
        self.stage_tags_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(stage_tag_row, text="+", width=2, command=self._on_add_custom_stage_tag).pack(side=tk.RIGHT, padx=(4, 0))
        self._rebuild_stage_tag_widgets()

        stage_note_row = ttk.Frame(self.stages_tab, style="Panel.TFrame")
        stage_note_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(stage_note_row, text="Stage Note:", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.stage_note_entry = ttk.Entry(stage_note_row, textvariable=self.stage_note_var)
        self.stage_note_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(stage_note_row, text="Save Stage Note", command=self._save_stage_note).pack(side=tk.LEFT, padx=(0, 8))
        self.stage_mark_btn = ttk.Button(stage_note_row, text="Mark Stage (M)", style="Mark.TButton", command=self.toggle_mark_stage)
        self.stage_mark_btn.pack(side=tk.RIGHT)

        ttk.Label(self.stages_tab, textvariable=self.stage_metrics_var, style="Telemetry.TLabel", anchor="w").pack(fill=tk.X)

        # --- Right Pane: Tabbed Error Frames & Stage Notes + Overall Feedback ---
        self.feedback_notebook = ttk.Notebook(right_pane)
        self.feedback_notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.marks_tab_frame = ttk.Frame(self.feedback_notebook, style="Panel.TFrame", padding=4)
        self.stage_notes_tab_frame = ttk.Frame(self.feedback_notebook, style="Panel.TFrame", padding=4)
        self.feedback_notebook.add(self.marks_tab_frame, text="Error Frames")
        self.feedback_notebook.add(self.stage_notes_tab_frame, text="Stage Notes")

        ttk.Label(self.marks_tab_frame, text="Click row to jump to frame. Press M to mark/unmark.", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
        tree_frame = ttk.Frame(self.marks_tab_frame, style="Panel.TFrame")
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        cols = ("vid", "src", "time", "desc")
        self.marks_tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=9)
        self.marks_tree.heading("vid", text="Vid #")
        self.marks_tree.heading("src", text="Src #")
        self.marks_tree.heading("time", text="Time")
        self.marks_tree.heading("desc", text="Tags / Note")
        self.marks_tree.column("vid", width=54, anchor="e", stretch=False)
        self.marks_tree.column("src", width=58, anchor="e", stretch=False)
        self.marks_tree.column("time", width=60, anchor="e", stretch=False)
        self.marks_tree.column("desc", width=165, anchor="w", stretch=True)

        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.marks_tree.yview)
        self.marks_tree.configure(yscrollcommand=tree_scroll.set)
        self.marks_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        tree_btns = ttk.Frame(self.marks_tab_frame, style="Panel.TFrame")
        tree_btns.pack(fill=tk.X)
        ttk.Button(tree_btns, text="Remove Selected", command=self._remove_selected_mark).pack(side=tk.LEFT)
        ttk.Button(tree_btns, text="Clear All", command=self._clear_all_marks).pack(side=tk.LEFT, padx=6)

        ttk.Label(self.stage_notes_tab_frame, text="Click row to open that stage & frame.", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
        stree_frame = ttk.Frame(self.stage_notes_tab_frame, style="Panel.TFrame")
        stree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        scols = ("stage", "frame", "desc")
        self.stage_tree = ttk.Treeview(stree_frame, columns=scols, show="headings", height=9)
        self.stage_tree.heading("stage", text="Stage")
        self.stage_tree.heading("frame", text="Frame")
        self.stage_tree.heading("desc", text="Tags / Note")
        self.stage_tree.column("stage", width=115, anchor="w", stretch=False)
        self.stage_tree.column("frame", width=64, anchor="e", stretch=False)
        self.stage_tree.column("desc", width=165, anchor="w", stretch=True)

        stree_scroll = ttk.Scrollbar(stree_frame, orient=tk.VERTICAL, command=self.stage_tree.yview)
        self.stage_tree.configure(yscrollcommand=stree_scroll.set)
        self.stage_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        stree_btns = ttk.Frame(self.stage_notes_tab_frame, style="Panel.TFrame")
        stree_btns.pack(fill=tk.X)
        ttk.Button(stree_btns, text="Remove Selected", command=self._remove_selected_stage_mark).pack(side=tk.LEFT)
        ttk.Button(stree_btns, text="Clear All", command=self._clear_all_stage_marks).pack(side=tk.LEFT, padx=6)

        ttk.Label(right_pane, text="Overall Description of Problems", style="Panel.TLabel", font=("Helvetica", 12, "bold")).pack(anchor="w")
        ttk.Label(
            right_pane,
            text="Describe general issues or stage-level adjustments. Export saves a unified .md report + frames & stage sheets.",
            style="Muted.TLabel",
            wraplength=340,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 4))

        fb_frame = ttk.Frame(right_pane, style="Panel.TFrame")
        fb_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.overall_text = tk.Text(
            fb_frame,
            wrap="word",
            height=8,
            bg=FIELD_BG,
            fg=TEXT_FG,
            insertbackground=TEXT_FG,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#303642",
            font=("Helvetica", 11),
            padx=8,
            pady=6,
        )
        fb_scroll = ttk.Scrollbar(fb_frame, orient=tk.VERTICAL, command=self.overall_text.yview)
        self.overall_text.configure(yscrollcommand=fb_scroll.set)
        self.overall_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        fb_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        export_row = ttk.Frame(right_pane, style="Panel.TFrame")
        export_row.pack(fill=tk.X)
        ttk.Button(export_row, text="Export Feedback (.md)", style="Export.TButton", command=self._on_export_dialog).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(export_row, text="Copy Path", command=self._copy_last_export_path).pack(side=tk.LEFT, padx=(6, 0))

        # Status bar
        status_bar = ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4), foreground=MUTED_FG)
        status_bar.pack(fill=tk.X)

    def _is_stages_tab_active(self) -> bool:
        try:
            return self.mode_notebook.index("current") == 1
        except tk.TclError:
            return False

    def _bind_events(self) -> None:
        self.mode_notebook.bind("<<NotebookTabChanged>>", self._on_mode_tab_changed)
        self.video_canvas.bind("<Configure>", lambda _e: self._redraw_canvas())
        self.timeline_canvas.bind("<Configure>", lambda _e: self._redraw_timeline())
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_drag)
        self.timeline_canvas.bind("<B1-Motion>", self._on_timeline_drag)

        for widget in (self.video_canvas, self.timeline_canvas):
            widget.bind("<MouseWheel>", self._on_mousewheel)
            widget.bind("<Button-4>", lambda e: self._on_linux_wheel(e, 1))
            widget.bind("<Button-5>", lambda e: self._on_linux_wheel(e, -1))

        self.stage_canvas.bind("<Configure>", lambda _e: self._redraw_stage_canvas())
        self.stage_canvas.bind("<ButtonPress-1>", self._on_stage_canvas_press)
        self.stage_canvas.bind("<B1-Motion>", self._on_stage_canvas_drag)
        self.stage_canvas.bind("<ButtonRelease-1>", self._on_stage_canvas_release)
        self.stage_canvas.bind("<MouseWheel>", self._on_stage_mousewheel)
        self.stage_canvas.bind("<Button-4>", lambda e: self._on_stage_linux_wheel(e, 1))
        self.stage_canvas.bind("<Button-5>", lambda e: self._on_stage_linux_wheel(e, -1))

        self.marks_tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.stage_tree.bind("<<TreeviewSelect>>", self._on_stage_tree_select)
        self.jump_entry.bind("<Return>", lambda _e: (self._on_jump(), self.root.focus_set()))
        self.note_entry.bind("<Return>", lambda _e: (self._save_current_note(), self.root.focus_set()))
        self.stage_note_entry.bind("<Return>", lambda _e: (self._save_stage_note(), self.root.focus_set()))

        for w in (self.jump_entry, self.note_entry, self.stage_note_entry, self.overall_text):
            w.bind("<Escape>", lambda _e: self.root.focus_set())

        self.root.bind("<space>", self._guard_shortcut(self.toggle_play))
        self.root.bind("<Left>", self._guard_shortcut(lambda: self.step_stage(-1) if self._is_stages_tab_active() else self.step_frames(-1)))
        self.root.bind("<Right>", self._guard_shortcut(lambda: self.step_stage(1) if self._is_stages_tab_active() else self.step_frames(1)))
        self.root.bind("<Shift-Left>", self._guard_shortcut(lambda: self._step_stage_frame(-1) if self._is_stages_tab_active() else self.step_frames(-10)))
        self.root.bind("<Shift-Right>", self._guard_shortcut(lambda: self._step_stage_frame(1) if self._is_stages_tab_active() else self.step_frames(10)))
        self.root.bind("<Up>", self._guard_shortcut(lambda: self._step_stage_frame(-1) if self._is_stages_tab_active() else self.step_frames(-10)))
        self.root.bind("<Down>", self._guard_shortcut(lambda: self._step_stage_frame(1) if self._is_stages_tab_active() else self.step_frames(10)))
        self.root.bind("<m>", self._guard_shortcut(lambda: self.toggle_mark_stage() if self._is_stages_tab_active() else self.toggle_mark_current()))
        self.root.bind("<M>", self._guard_shortcut(lambda: self.toggle_mark_stage() if self._is_stages_tab_active() else self.toggle_mark_current()))
        self.root.bind("<bracketleft>", self._guard_shortcut(lambda: self.step_stage(-1) if self._is_stages_tab_active() else self._jump_mark(-1)))
        self.root.bind("<bracketright>", self._guard_shortcut(lambda: self.step_stage(1) if self._is_stages_tab_active() else self._jump_mark(1)))

        for seq in ("<Control-s>", "<Command-s>"):
            self.root.bind(seq, lambda _e: self._on_export_dialog())
        for seq in ("<Control-o>", "<Command-o>"):
            self.root.bind(seq, lambda _e: self._on_open_stages_dialog() if self._is_stages_tab_active() else self._on_open_video_dialog())

    def _guard_shortcut(self, fn):
        def _handler(event):
            if isinstance(event.widget, (tk.Text, tk.Entry, ttk.Entry, ttk.Combobox)):
                return None
            fn()
            return "break"

        return _handler

    def _on_mode_tab_changed(self, _event=None) -> None:
        if self._is_stages_tab_active():
            self.pause()
            self._redraw_stage_canvas()
            try:
                self.feedback_notebook.select(1)
            except tk.TclError:
                pass
        else:
            self._redraw_canvas()
            self._redraw_timeline()
            try:
                self.feedback_notebook.select(0)
            except tk.TclError:
                pass

    def _on_mousewheel(self, event) -> None:
        if self.reader is None:
            return
        delta = 1 if event.delta > 0 else -1
        shift = bool(getattr(event, "state", 0) & 0x1)
        step = 10 if shift else 1
        # Scrolling up/away advances or steps backward cleanly (-delta steps intuitive timeline scrub)
        self.step_frames(delta * step)

    def _on_linux_wheel(self, event, direction: int) -> None:
        if self.reader is None:
            return
        shift = bool(getattr(event, "state", 0) & 0x1)
        step = 10 if shift else 1
        self.step_frames(direction * step)

    def _on_open_video_dialog(self) -> None:
        path_str = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Select Tracked Video",
            filetypes=[
                ("Tracked & video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*"),
            ],
        )
        if path_str:
            self.open_video(Path(path_str))

    def _on_open_stages_dialog(self) -> None:
        path_str = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Select Pipeline Stages Bundle (*_stages.json)",
            filetypes=[
                ("Stages manifest JSON", "*.json"),
                ("All files", "*.*"),
            ],
        )
        if path_str:
            self.open_stages_file(Path(path_str))

    def _on_load_feedback_dialog(self) -> None:
        path_str = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(self._last_dir),
            title="Load Feedback Report",
            filetypes=[("Feedback Markdown", "*.md"), ("All files", "*.*")],
        )
        if path_str:
            self.load_feedback_file(Path(path_str))

    def _rebuild_tag_widgets(self, extra_tags: Optional[Sequence[str]] = None) -> None:
        base_tags = list(self.profile.quick_tags)
        merged = _dedup_preserve(base_tags + list(extra_tags or []))
        self.active_tags = merged
        for child in self.tags_frame.winfo_children():
            child.destroy()
        self.tag_vars = {}
        for tag in self.active_tags:
            var = tk.BooleanVar(value=False)
            self.tag_vars[tag] = var
            ttk.Checkbutton(
                self.tags_frame,
                text=tag,
                variable=var,
                command=lambda t=tag: self._on_tag_toggled(t),
            ).pack(side=tk.LEFT, padx=3)
        self._sync_frame_annotation_widgets()

    def _collect_checked_tags(self, existing: Sequence[str] = ()) -> List[str]:
        checked = [t for t in self.active_tags if t in self.tag_vars and self.tag_vars[t].get()]
        extra_kept = [t for t in existing if t not in self.active_tags]
        return _dedup_preserve(checked + extra_kept)

    def _refresh_event_combo(self) -> None:
        if self.info is None:
            self.assay_events = OrderedDict()
            self.event_combo.configure(values=["No CSV events"])
            self.event_var.set("No CSV events")
            return
        self.assay_events = compute_assay_events(self.df, self.info, self.profile)
        if not self.assay_events:
            self.event_combo.configure(values=["No CSV events"])
            self.event_var.set("No CSV events")
            return
        opts = [f"{name} ({len(frames)})" for name, frames in self.assay_events.items()]
        self.event_combo.configure(values=opts)
        if self.event_var.get() not in opts:
            self.event_var.set(opts[0])

    def _selected_event_frames(self) -> Tuple[str, List[int]]:
        sel = self.event_var.get()
        for name, frames in self.assay_events.items():
            if sel == f"{name} ({len(frames)})":
                return name, frames
        return "", []

    def _jump_event(self, direction: int) -> None:
        name, frames = self._selected_event_frames()
        if not frames:
            self.status_var.set("No events available for the selected filter.")
            return
        if direction > 0:
            nxt = [f for f in frames if f > self.current_vf]
            target = nxt[0] if nxt else frames[0]
        else:
            prv = [f for f in frames if f < self.current_vf]
            target = prv[-1] if prv else frames[-1]
        self.pause()
        self.goto_frame(target)
        idx = frames.index(target) + 1 if target in frames else 0
        self.status_var.set(f"{name} ({idx}/{len(frames)}): video frame {target}")

    def _on_add_custom_tag(self) -> None:
        tag = simpledialog.askstring("Add Custom Tag", "Enter quick tag label:", parent=self.root)
        if not tag or not tag.strip():
            return
        clean = tag.strip()
        if clean not in self.active_tags:
            existing_extra = [t for t in self.active_tags if t not in self.profile.quick_tags]
            self._rebuild_tag_widgets(extra_tags=existing_extra + [clean])
        if clean in self.tag_vars and self.info is not None:
            self._suppress_tag_callback = True
            try:
                self.tag_vars[clean].set(True)
            finally:
                self._suppress_tag_callback = False
            self._on_tag_toggled(clean)

    def _update_header_info(self) -> None:
        if self.info is None:
            return
        csv_tag = self.info.csv_path.name if self.info.csv_path else "none"
        structs = ", ".join(self.profile.tracked_structures) if self.profile.tracked_structures else "—"
        self.header_info_var.set(
            f"{self.info.tracked_video.name} | {self.info.video_frame_count}f @ {self.info.video_fps:.1f}fps | stride={self.info.frame_stride} | CSV: {csv_tag} | Tracked: {structs}"
        )

    def _apply_assay_profile(self, prof: AssayProfile, extra_tags: Optional[Sequence[str]] = None) -> None:
        self.profile = prof
        self._rebuild_tag_widgets(extra_tags=extra_tags)
        self._refresh_event_combo()
        self._update_header_info()
        if self.info is not None and self.reader is not None:
            src_f = compute_source_frame(self.current_vf, self.info)
            _, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, self.current_vf, profile=self.profile)
            self.telemetry_var.set(f"CSV Telemetry: {_summarize_snapshot(snap)}" if snap else "CSV Telemetry: (no companion CSV)")

    def _on_assay_selected(self, _event=None) -> None:
        choice = self.assay_var.get()
        auto_label = f"Auto: {self.auto_profile.label}"
        if choice == auto_label or choice.startswith("Auto:"):
            target_prof = self.auto_profile
        else:
            target_prof = next((p for p in ASSAY_PRESETS.values() if p.label == choice), self.auto_profile)
        existing_custom = [t for mf in self.marked.values() for t in mf.tags if t not in target_prof.quick_tags]
        self._apply_assay_profile(target_prof, extra_tags=existing_custom)
        self.status_var.set(f"Assay options set to {self.profile.label}.")

    def open_video(self, video_path: Path, clear_annotations: bool = True, discover_stages: bool = True) -> bool:
        """Open a tracked video and auto-discover its companion CSV, raw video, and stage bundle."""
        self.pause()
        try:
            info = discover_companion_files(video_path)
            new_reader = VideoReader(info.tracked_video)
            new_raw_reader = VideoReader(info.raw_video) if info.raw_video is not None else None
            df = pd.read_csv(info.csv_path) if info.csv_path is not None else None
        except Exception as exc:
            messagebox.showerror("Open Video Error", str(exc), parent=self.root)
            return False

        if self.reader is not None:
            self.reader.close()
        if self.raw_reader is not None:
            self.raw_reader.close()

        self.info = info
        self.reader = new_reader
        self.raw_reader = new_raw_reader
        self.df = df
        self._last_dir = info.tracked_video.parent

        if clear_annotations:
            self.marked.clear()
            self.stage_feedback.clear()
            self.overall_text.delete("1.0", tk.END)
            self._last_exported_md = None

        self.auto_profile = detect_assay_profile(info.csv_columns, info.tracked_video)
        auto_lbl = f"Auto: {self.auto_profile.label}"
        self.assay_combo.configure(values=[auto_lbl] + [p.label for p in ASSAY_PRESETS.values()])
        self.assay_var.set(auto_lbl)
        self._apply_assay_profile(self.auto_profile)

        self._refresh_marks_tree()
        if discover_stages:
            self._set_stage_bundle(discover_stage_bundle(info))
        else:
            self._refresh_stage_frame_combo()
            self._refresh_stage_tree()
            self._redraw_stage_canvas()
        self.goto_frame(0)
        n_st = len(self.stage_bundle.stages) if self.stage_bundle else 0
        self.status_var.set(f"Loaded {info.tracked_video} ({self.profile.label}, {n_st} stage(s))")
        return True

    def open_stages_file(self, json_path: Path, clear_annotations: bool = True) -> bool:
        """Load an explicit ``*_stages.json`` bundle (and companion video if available)."""
        self.pause()
        try:
            bundle = load_stage_bundle(json_path)
        except Exception as exc:
            messagebox.showerror("Open Stages Error", str(exc), parent=self.root)
            return False

        self._last_dir = bundle.manifest_path.parent if bundle.manifest_path else Path(json_path).parent
        if clear_annotations:
            self.marked.clear()
            self.stage_feedback.clear()
            self.overall_text.delete("1.0", tk.END)
            self._last_exported_md = None

        vid_target: Optional[Path] = None
        if bundle.tracked_video is not None and bundle.tracked_video.is_file():
            vid_target = bundle.tracked_video
        elif bundle.video is not None and bundle.video.is_file():
            # Check if a sibling *_tracked.mp4 exists near manifest or video
            v_parent = bundle.video.parent
            cand_tracked = v_parent / f"{bundle.video.stem}_tracked.mp4"
            vid_target = cand_tracked if cand_tracked.is_file() else bundle.video

        if vid_target is not None:
            self.open_video(vid_target, clear_annotations=False, discover_stages=False)
        else:
            self._reset_video_session(clear_annotations=False)
            name_lbl = bundle.manifest_path.name if bundle.manifest_path else "stages.json"
            self.header_info_var.set(f"Stage Bundle: {name_lbl} | Assay: {bundle.assay or 'generic'} | {len(bundle.stages)} stages")

        self._set_stage_bundle(bundle)
        try:
            self.mode_notebook.select(1)
        except tk.TclError:
            pass
        self.status_var.set(f"Loaded stage bundle: {json_path} ({len(bundle.stages)} stages)")
        return True

    def _reset_video_session(self, clear_annotations: bool = True) -> None:
        self.pause()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if self.raw_reader is not None:
            self.raw_reader.close()
            self.raw_reader = None
        self.info = None
        self.df = None
        self.current_vf = 0
        self._current_rgb = None
        self._photo_ref = None
        self.pos_readout_var.set("Vid: — | Src: — | t = —")
        self.telemetry_var.set("CSV Telemetry: —")
        self._refresh_event_combo()
        if clear_annotations:
            self.marked.clear()
            self.stage_feedback.clear()
            self.overall_text.delete("1.0", tk.END)
            self._last_exported_md = None
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def load_feedback_file(self, md_path: Path) -> None:
        """Load an exported ``*_feedback.md`` report, opening its video/stages and restoring marks."""
        try:
            payload = load_feedback_report(md_path)
        except Exception as exc:
            messagebox.showerror("Load Feedback Error", str(exc), parent=self.root)
            return

        sb_path_raw = payload.get("stage_bundle_path")
        sb_path = Path(sb_path_raw) if sb_path_raw else None
        if sb_path is not None and not sb_path.is_file():
            cand_sb = Path(md_path).parent / sb_path.name
            if cand_sb.is_file():
                sb_path = cand_sb

        tv_raw = payload.get("tracked_video")
        opened_video = False
        if tv_raw:
            vpath = Path(tv_raw)
            if not vpath.is_file():
                candidate = Path(md_path).parent / vpath.name
                if candidate.is_file():
                    vpath = candidate
            if vpath.is_file():
                opened_video = self.open_video(vpath, clear_annotations=True, discover_stages=(sb_path is None or not sb_path.is_file()))

        if sb_path is not None and sb_path.is_file():
            try:
                bundle = load_stage_bundle(sb_path)
            except Exception as exc:
                if not opened_video:
                    messagebox.showerror("Load Feedback Error", f"Failed to load stage bundle {sb_path}: {exc}", parent=self.root)
                    return
                bundle = None
            if not opened_video and bundle is not None:
                self._reset_video_session(clear_annotations=True)
                name_lbl = bundle.manifest_path.name if bundle.manifest_path else sb_path.name
                self.header_info_var.set(f"Stage Bundle: {name_lbl} | Assay: {bundle.assay or 'generic'} | {len(bundle.stages)} stages")
            if bundle is not None:
                self._set_stage_bundle(bundle)
        elif not opened_video:
            messagebox.showerror("Load Feedback Error", "Neither tracked_video nor stage_bundle_path exists on disk.", parent=self.root)
            return

        saved_aid = payload.get("assay_id")
        if saved_aid in ASSAY_PRESETS and (self.info is None or not self.info.csv_columns or saved_aid != self.auto_profile.assay_id):
            if not (saved_aid == "generic" and self.auto_profile.assay_id != "generic"):
                chosen = ASSAY_PRESETS[saved_aid]
                self.assay_var.set(chosen.label)
                self.profile = chosen

        self.overall_text.delete("1.0", tk.END)
        self.overall_text.insert("1.0", str(payload.get("overall_feedback", "")))

        loaded_tags: List[str] = []
        if self.info is not None:
            for item in payload.get("marked_frames", []):
                vf = int(item.get("video_frame", 0))
                vf = max(0, min(self.info.video_frame_count - 1, vf))
                src_f = int(item.get("source_frame", compute_source_frame(vf, self.info)))
                time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, vf, profile=self.profile)
                if item.get("csv_snapshot") and not snap:
                    snap = dict(item["csv_snapshot"])
                tags = list(item.get("tags", []))
                loaded_tags.extend(tags)
                self.marked[vf] = MarkedFrame(
                    video_frame=vf,
                    source_frame=src_f,
                    time_s=item.get("time_s", time_s),
                    tags=tags,
                    note=str(item.get("note", "")),
                    csv_snapshot=snap,
                )

        loaded_stage_tags: List[str] = []
        for s_item in payload.get("stage_feedback", []):
            sid = str(s_item.get("stage_id", "")).strip()
            if not sid:
                continue
            stitle = str(s_item.get("stage_title", sid))
            raw_sf = s_item.get("source_frame")
            sf_val = int(raw_sf) if raw_sf is not None else None
            stags = [str(t) for t in s_item.get("tags", [])]
            loaded_stage_tags.extend(stags)
            self.stage_feedback[(sid, sf_val)] = StageFeedback(
                stage_id=sid,
                stage_title=stitle,
                source_frame=sf_val,
                tags=stags,
                note=str(s_item.get("note", "")),
            )

        extra = list(payload.get("available_tags", [])) + loaded_tags
        self._apply_assay_profile(self.profile, extra_tags=extra)
        extra_st = list(payload.get("available_stage_tags", [])) + loaded_stage_tags
        self._rebuild_stage_tag_widgets(extra_tags=extra_st)

        self._last_exported_md = Path(md_path).resolve()
        self._refresh_marks_tree()
        self._rebuild_stepper()
        self._refresh_stage_tree()
        self._sync_stage_annotation_widgets()
        self._redraw_stage_canvas()
        if self.marked and self.info is not None:
            self.goto_frame(min(self.marked.keys()))
        elif self.info is not None:
            self.goto_frame(0)
        elif self.stage_feedback:
            try:
                self.mode_notebook.select(1)
            except tk.TclError:
                pass
        self.status_var.set(
            f"Loaded feedback report: {self._last_exported_md} ({len(self.marked)} frame(s), {len(self.stage_feedback)} stage note(s))"
        )

    def goto_frame(self, vf: int) -> None:
        """Decode and display tracked video frame ``vf`` and update timeline & telemetry."""
        if self.reader is None or self.info is None:
            return
        actual_vf, rgb = self.reader.get_frame_rgb(vf)
        self.current_vf = actual_vf
        self._current_rgb = rgb

        src_f = compute_source_frame(actual_vf, self.info)
        time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, actual_vf, profile=self.profile)
        t_txt = f"{time_s:.2f} s" if time_s is not None else "N/A"
        self.pos_readout_var.set(f"Vid: {actual_vf} / {max(0, self.info.video_frame_count - 1)} | Src: {src_f} | t = {t_txt}")
        self.telemetry_var.set(f"CSV Telemetry: {_summarize_snapshot(snap)}" if snap else "CSV Telemetry: (no companion CSV)")

        if self.stage_bundle is not None and self.stage_bundle.is_fallback:
            self.stage_source_frame = src_f
            self.stage_frame_var.set(str(src_f))
            if self._is_stages_tab_active():
                self._sync_stage_annotation_widgets()
                self._redraw_stage_canvas()

        self._sync_frame_annotation_widgets()
        self._redraw_canvas()
        self._redraw_timeline()

    def step_frames(self, delta: int) -> None:
        if self.reader is None:
            return
        self.goto_frame(self.current_vf + int(delta))

    def _goto_end(self) -> None:
        if self.info is None:
            return
        self.goto_frame(max(0, self.info.video_frame_count - 1))

    def _on_jump(self) -> None:
        if self.info is None:
            return
        raw = self.jump_entry_var.get().strip()
        if not raw:
            return
        mode = self.jump_mode_var.get()
        if raw[0] in ("v", "V"):
            mode = "Video"
            raw = raw[1:].strip()
        elif raw[0] in ("s", "S"):
            mode = "Source"
            raw = raw[1:].strip()
        try:
            num = int(raw)
        except ValueError:
            self.status_var.set(f"Invalid frame number: {raw}")
            return
        self.pause()
        vf = num if mode == "Video" else compute_video_frame_from_source(num, self.info)
        self.goto_frame(vf)

    def toggle_play(self) -> None:
        if self.reader is None:
            return
        if self.playing:
            self.pause()
        else:
            if self.info is not None and self.current_vf >= self.info.video_frame_count - 1:
                self.goto_frame(0)
            self.playing = True
            self.play_btn.configure(text="Pause")
            self._schedule_next_play_tick()

    def pause(self) -> None:
        self.playing = False
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except tk.TclError:
                pass
            self._play_after_id = None
        if hasattr(self, "play_btn"):
            self.play_btn.configure(text="Play")

    def _schedule_next_play_tick(self) -> None:
        if not self.playing or self.info is None or self.reader is None:
            return
        speed_txt = self.speed_var.get().rstrip("x")
        try:
            mult = float(speed_txt)
        except ValueError:
            mult = 1.0
        base_fps = min(60.0, max(5.0, self.info.video_fps))
        delay_ms = max(12, int(round(1000.0 / (base_fps * mult))))
        self._play_after_id = self.root.after(delay_ms, self._play_tick)

    def _play_tick(self) -> None:
        self._play_after_id = None
        if not self.playing or self.info is None:
            return
        if self.current_vf >= self.info.video_frame_count - 1:
            self.pause()
            return
        self.goto_frame(self.current_vf + 1)
        self._schedule_next_play_tick()

    def _on_timeline_drag(self, event) -> None:
        if self.info is None or self.info.video_frame_count <= 1:
            return
        w = max(1, self.timeline_canvas.winfo_width())
        pad = 10
        frac = min(1.0, max(0.0, (event.x - pad) / float(max(1, w - 2 * pad))))
        target = int(round(frac * (self.info.video_frame_count - 1)))
        self.pause()
        self.goto_frame(target)

    def _ensure_current_marked(self) -> MarkedFrame:
        assert self.info is not None
        vf = self.current_vf
        if vf not in self.marked:
            src_f = compute_source_frame(vf, self.info)
            time_s, snap = extract_csv_snapshot(self.df, src_f, self.info.video_fps, vf, profile=self.profile)
            self.marked[vf] = MarkedFrame(
                video_frame=vf,
                source_frame=src_f,
                time_s=time_s,
                tags=[],
                note=self.note_var.get().strip(),
                csv_snapshot=snap,
            )
        return self.marked[vf]

    def toggle_mark_current(self) -> None:
        if self.info is None:
            return
        vf = self.current_vf
        if vf in self.marked:
            del self.marked[vf]
            self.status_var.set(f"Unmarked video frame {vf}.")
        else:
            mf = self._ensure_current_marked()
            mf.tags = self._collect_checked_tags(mf.tags)
            mf.note = self.note_var.get().strip()
            self.status_var.set(f"Marked video frame {vf} (source {mf.source_frame}).")
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _on_tag_toggled(self, _tag: str) -> None:
        if self._suppress_tag_callback or self.info is None:
            return
        mf = self._ensure_current_marked()
        mf.tags = self._collect_checked_tags(mf.tags)
        mf.note = self.note_var.get().strip()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _save_current_note(self) -> None:
        if self.info is None:
            return
        mf = self._ensure_current_marked()
        mf.tags = self._collect_checked_tags(mf.tags)
        mf.note = self.note_var.get().strip()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()
        self.status_var.set(f"Saved note on video frame {self.current_vf}.")

    def _sync_frame_annotation_widgets(self) -> None:
        self._suppress_tag_callback = True
        try:
            mf = self.marked.get(self.current_vf)
            if mf is not None:
                self.mark_btn.configure(text="Unmark Frame (M)")
                for t, var in self.tag_vars.items():
                    var.set(t in mf.tags)
                self.note_var.set(mf.note)
            else:
                self.mark_btn.configure(text="Mark Frame (M)")
                for var in self.tag_vars.values():
                    var.set(False)
                self.note_var.set("")
        finally:
            self._suppress_tag_callback = False

    def _jump_mark(self, direction: int) -> None:
        if not self.marked:
            return
        keys = sorted(self.marked.keys())
        if direction > 0:
            nxt = [k for k in keys if k > self.current_vf]
            self.goto_frame(nxt[0] if nxt else keys[0])
        else:
            prv = [k for k in keys if k < self.current_vf]
            self.goto_frame(prv[-1] if prv else keys[-1])

    def _refresh_marks_tree(self) -> None:
        for item in self.marks_tree.get_children():
            self.marks_tree.delete(item)
        for vf in sorted(self.marked.keys()):
            mf = self.marked[vf]
            t_str = f"{mf.time_s:.2f}s" if mf.time_s is not None else "N/A"
            parts = []
            if mf.tags:
                parts.append(f"[{', '.join(mf.tags)}]")
            if mf.note.strip():
                parts.append(mf.note.strip())
            desc = " ".join(parts) if parts else "Marked error"
            self.marks_tree.insert("", tk.END, iid=str(vf), values=(mf.video_frame, mf.source_frame, t_str, desc))

    def _on_tree_select(self, _event) -> None:
        sel = self.marks_tree.selection()
        if not sel:
            return
        vf = int(sel[0])
        if vf != self.current_vf:
            self.pause()
            self.goto_frame(vf)

    def _remove_selected_mark(self) -> None:
        sel = self.marks_tree.selection()
        if not sel:
            return
        for iid in sel:
            self.marked.pop(int(iid), None)
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _clear_all_marks(self) -> None:
        if not self.marked:
            return
        self.marked.clear()
        self._sync_frame_annotation_widgets()
        self._refresh_marks_tree()
        self._redraw_canvas()
        self._redraw_timeline()

    def _redraw_canvas(self) -> None:
        c = self.video_canvas
        c.delete("all")
        cw = max(1, c.winfo_width())
        ch = max(1, c.winfo_height())

        if self._current_rgb is None:
            c.create_text(
                cw // 2,
                ch // 2,
                text="Open a tracked video (*_tracked.mp4) to inspect frames and mark problems.",
                fill=MUTED_FG,
                font=("Helvetica", 13),
            )
            return

        ih, iw = self._current_rgb.shape[:2]
        scale = min((cw - 8) / float(max(1, iw)), (ch - 8) / float(max(1, ih)))
        scale = max(0.05, scale)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))

        pil_img = Image.fromarray(self._current_rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        c.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor=tk.CENTER)

        mf = self.marked.get(self.current_vf)
        if mf is not None:
            ox = (cw - nw) // 2 + 10
            oy = (ch - nh) // 2 + 10
            badge_parts = ["MARKED ERROR"]
            if mf.tags:
                badge_parts.append(f"[{', '.join(mf.tags)}]")
            if mf.note.strip():
                badge_parts.append(mf.note.strip()[:60])
            txt = "  ".join(badge_parts)
            bw = min(nw - 20, max(160, len(txt) * 8 + 18))
            c.create_rectangle(ox, oy, ox + bw, oy + 28, fill="#991b1b", outline=RED_MARK, width=2)
            c.create_text(ox + 10, oy + 14, text=txt, fill="#ffffff", anchor=tk.W, font=("Helvetica", 10, "bold"))

    def _redraw_timeline(self) -> None:
        tc = self.timeline_canvas
        tc.delete("all")
        w = max(40, tc.winfo_width())
        h = max(20, tc.winfo_height())
        pad = 10
        usable = max(1, w - 2 * pad)
        cy = h // 2

        # Track bar
        tc.create_rectangle(pad, cy - 3, w - pad, cy + 3, fill="#2f3644", outline="")
        if self.info is None or self.info.video_frame_count <= 1:
            return
        denom = float(self.info.video_frame_count - 1)

        # Progress fill
        cur_x = pad + usable * (self.current_vf / denom)
        tc.create_rectangle(pad, cy - 3, cur_x, cy + 3, fill=CYAN_ACCENT, outline="")

        # Marked frame ticks
        for vf in self.marked:
            mx = pad + usable * (vf / denom)
            tc.create_line(mx, 4, mx, h - 4, fill=RED_MARK, width=2)

        # Playhead knob
        tc.create_oval(cur_x - 6, cy - 6, cur_x + 6, cy + 6, fill="#ffffff", outline=CYAN_ACCENT, width=2)

    # --- Pipeline Stages Mode Methods ---

    def _set_stage_bundle(self, bundle: StageBundle) -> None:
        self.stage_bundle = bundle
        self._stage_img_cache.clear()
        self._stage_pan = (0.0, 0.0)
        self.current_stage_idx = 0
        self._refresh_stage_frame_combo()
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._refresh_stage_tree()
        self._redraw_stage_canvas()

    def _current_stage(self) -> Optional[StageSpec]:
        if self.stage_bundle is None or not self.stage_bundle.stages:
            return None
        idx = max(0, min(len(self.stage_bundle.stages) - 1, self.current_stage_idx))
        self.current_stage_idx = idx
        return self.stage_bundle.stages[idx]

    def _current_stage_scope_frame(self, stage: Optional[StageSpec] = None) -> Optional[int]:
        st = stage or self._current_stage()
        if st is None or st.scope == "session":
            return None
        return self.stage_source_frame

    def _available_stage_frames(self) -> List[int]:
        frames: set[int] = set()
        if self.stage_bundle is not None:
            frames.update(int(f) for f in self.stage_bundle.frames)
            for st in self.stage_bundle.stages:
                frames.update(int(k) for k in st.images.keys() if isinstance(k, int) or str(k).isdigit())
                for k, v in st.metrics.items():
                    if isinstance(k, int) or (isinstance(k, str) and k.isdigit() and isinstance(v, dict)):
                        frames.add(int(k))
        if self.info is not None:
            frames.add(compute_source_frame(self.current_vf, self.info))
            if not frames:
                frames.add(0)
        return sorted(frames)

    def _refresh_stage_frame_combo(self) -> None:
        avail = self._available_stage_frames()
        if not avail:
            self.stage_source_frame = None
            self.stage_frame_combo.configure(values=["—"])
            self.stage_frame_var.set("—")
            return
        vals = [str(f) for f in avail]
        self.stage_frame_combo.configure(values=vals)
        if self.stage_source_frame not in avail:
            if self.info is not None:
                cur_sf = compute_source_frame(self.current_vf, self.info)
                self.stage_source_frame = min(avail, key=lambda x: abs(x - cur_sf))
            else:
                self.stage_source_frame = avail[0]
        self.stage_frame_var.set(str(self.stage_source_frame))

    def _on_stage_frame_selected(self, _event=None) -> None:
        raw = self.stage_frame_var.get().strip()
        try:
            self.stage_source_frame = int(raw)
        except ValueError:
            return
        self._sync_stage_annotation_widgets()
        self._redraw_stage_canvas()

    def _step_stage_frame(self, delta: int) -> None:
        avail = self._available_stage_frames()
        if avail:
            cur = self.stage_source_frame if self.stage_source_frame in avail else avail[0]
            if self.stage_bundle is not None and not self.stage_bundle.is_fallback and len(avail) > 1:
                idx = (avail.index(cur) + (1 if delta >= 0 else -1)) % len(avail)
                self.stage_source_frame = avail[idx]
                self.stage_frame_var.set(str(self.stage_source_frame))
                self._sync_stage_annotation_widgets()
                self._redraw_stage_canvas()
                return
        if self.info is not None:
            max_sf = max(0, (self.info.csv_frame_count - 1) if self.info.csv_frame_count else compute_source_frame(self.info.video_frame_count - 1, self.info))
            cur_sf = 0 if self.stage_source_frame is None else self.stage_source_frame
            self.stage_source_frame = max(0, min(max_sf, cur_sf + delta * max(1, self.info.frame_stride)))
            self._refresh_stage_frame_combo()
            self.stage_frame_var.set(str(self.stage_source_frame))
            self._sync_stage_annotation_widgets()
            self._redraw_stage_canvas()

    def _sync_stage_to_current_video_frame(self) -> None:
        if self.info is None:
            return
        cur_sf = compute_source_frame(self.current_vf, self.info)
        avail = self._available_stage_frames()
        if self.stage_bundle is not None and not self.stage_bundle.is_fallback and avail:
            self.stage_source_frame = min(avail, key=lambda x: abs(x - cur_sf))
        else:
            self.stage_source_frame = cur_sf
        self._refresh_stage_frame_combo()
        self.stage_frame_var.set(str(self.stage_source_frame))
        self._sync_stage_annotation_widgets()
        self._redraw_stage_canvas()

    def _reset_stage_pan_and_redraw(self) -> None:
        self._stage_pan = (0.0, 0.0)
        self._redraw_stage_canvas()

    def _stage_has_any_feedback(self, stage_id: str) -> bool:
        return any(sid == stage_id for sid, _ in self.stage_feedback)

    def _rebuild_stepper(self) -> None:
        for child in self.stepper_frame.winfo_children():
            child.destroy()
        if self.stage_bundle is None or not self.stage_bundle.stages:
            ttk.Label(self.stepper_frame, text="No pipeline stages loaded yet.", style="Muted.TLabel").pack(anchor="w")
            return
        stages = self.stage_bundle.stages
        max_cols = 6 if len(stages) > 6 else max(1, len(stages))
        for c in range(max_cols):
            self.stepper_frame.columnconfigure(c, weight=1)
        for idx, st in enumerate(stages):
            row, col = divmod(idx, max_cols)
            is_cur = idx == self.current_stage_idx
            is_marked = self._stage_has_any_feedback(st.stage_id)
            style_name = "StepActive.TButton" if is_cur else ("StepMarked.TButton" if is_marked else "Step.TButton")
            short_title = st.title if len(st.title) <= 22 else (st.title[:20] + "…")
            prefix = "● " if is_marked else ""
            lbl = f"{idx + 1}. {prefix}{short_title}"
            btn = ttk.Button(
                self.stepper_frame,
                text=lbl,
                style=style_name,
                command=lambda i=idx: self.select_stage(i),
            )
            btn.grid(row=row, column=col, sticky="ew", padx=2, pady=2)

    def select_stage(self, idx: int) -> None:
        if self.stage_bundle is None or not self.stage_bundle.stages:
            return
        self.current_stage_idx = max(0, min(len(self.stage_bundle.stages) - 1, idx))
        self._stage_pan = (0.0, 0.0)
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._redraw_stage_canvas()

    def step_stage(self, delta: int) -> None:
        if self.stage_bundle is None or not self.stage_bundle.stages:
            return
        n = len(self.stage_bundle.stages)
        self.select_stage((self.current_stage_idx + delta) % n)

    def _rebuild_stage_tag_widgets(self, extra_tags: Optional[Sequence[str]] = None) -> None:
        merged = _dedup_preserve(list(STAGE_QUICK_TAGS) + list(extra_tags or []))
        self.active_stage_tags = merged
        for child in self.stage_tags_frame.winfo_children():
            child.destroy()
        self.stage_tag_vars = {}
        for tag in self.active_stage_tags:
            var = tk.BooleanVar(value=False)
            self.stage_tag_vars[tag] = var
            ttk.Checkbutton(
                self.stage_tags_frame,
                text=tag,
                variable=var,
                command=lambda t=tag: self._on_stage_tag_toggled(t),
            ).pack(side=tk.LEFT, padx=3)
        self._sync_stage_annotation_widgets()

    def _collect_checked_stage_tags(self, existing: Sequence[str] = ()) -> List[str]:
        checked = [t for t in self.active_stage_tags if t in self.stage_tag_vars and self.stage_tag_vars[t].get()]
        extra_kept = [t for t in existing if t not in self.active_stage_tags]
        return _dedup_preserve(checked + extra_kept)

    def _on_add_custom_stage_tag(self) -> None:
        tag = simpledialog.askstring("Add Custom Stage Tag", "Enter stage quick tag label:", parent=self.root)
        if not tag or not tag.strip():
            return
        clean = tag.strip()
        if clean not in self.active_stage_tags:
            existing_extra = [t for t in self.active_stage_tags if t not in STAGE_QUICK_TAGS]
            self._rebuild_stage_tag_widgets(extra_tags=existing_extra + [clean])
        if clean in self.stage_tag_vars and self._current_stage() is not None:
            self._suppress_stage_tag_callback = True
            try:
                self.stage_tag_vars[clean].set(True)
            finally:
                self._suppress_stage_tag_callback = False
            self._on_stage_tag_toggled(clean)

    def _ensure_current_stage_marked(self) -> Optional[StageFeedback]:
        st = self._current_stage()
        if st is None:
            return None
        sf = self._current_stage_scope_frame(st)
        key = (st.stage_id, sf)
        if key not in self.stage_feedback:
            self.stage_feedback[key] = StageFeedback(
                stage_id=st.stage_id,
                stage_title=st.title,
                source_frame=sf,
                tags=[],
                note=self.stage_note_var.get().strip(),
            )
        return self.stage_feedback[key]

    def toggle_mark_stage(self) -> None:
        st = self._current_stage()
        if st is None:
            return
        sf = self._current_stage_scope_frame(st)
        key = (st.stage_id, sf)
        if key in self.stage_feedback:
            del self.stage_feedback[key]
            self.status_var.set(f"Unmarked stage '{st.title}'.")
        else:
            item = self._ensure_current_stage_marked()
            if item is not None:
                item.tags = self._collect_checked_stage_tags(item.tags)
                item.note = self.stage_note_var.get().strip()
            self.status_var.set(f"Marked stage '{st.title}'" + (f" (src={sf})" if sf is not None else " (session)") + ".")
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._refresh_stage_tree()
        self._redraw_stage_canvas()

    def _on_stage_tag_toggled(self, _tag: str) -> None:
        if self._suppress_stage_tag_callback or self._current_stage() is None:
            return
        item = self._ensure_current_stage_marked()
        if item is None:
            return
        item.tags = self._collect_checked_stage_tags(item.tags)
        item.note = self.stage_note_var.get().strip()
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._refresh_stage_tree()
        self._redraw_stage_canvas()

    def _save_stage_note(self) -> None:
        st = self._current_stage()
        if st is None:
            return
        item = self._ensure_current_stage_marked()
        if item is None:
            return
        item.tags = self._collect_checked_stage_tags(item.tags)
        item.note = self.stage_note_var.get().strip()
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._refresh_stage_tree()
        self._redraw_stage_canvas()
        self.status_var.set(f"Saved note on stage '{st.title}'.")

    def _sync_stage_annotation_widgets(self) -> None:
        self._suppress_stage_tag_callback = True
        try:
            st = self._current_stage()
            if st is None:
                self.stage_title_var.set("No stages loaded")
                self.stage_desc_var.set("Open a tracked video or *_stages.json bundle to inspect sequential stages.")
                self.stage_metrics_var.set("Stage Metrics: —")
                if hasattr(self, "stage_mark_btn"):
                    self.stage_mark_btn.configure(text="Mark Stage (M)")
                for var in self.stage_tag_vars.values():
                    var.set(False)
                self.stage_note_var.set("")
                return

            sf = self._current_stage_scope_frame(st)
            cat_txt = f" [{st.category}]" if st.category else ""
            scope_txt = "session" if st.scope == "session" else (f"src={sf}" if sf is not None else "frame")
            self.stage_title_var.set(f"Stage {self.current_stage_idx + 1}/{len(self.stage_bundle.stages)}: {st.title}{cat_txt} ({scope_txt})")
            self.stage_desc_var.set(st.description or f"stage_id={st.stage_id}")
            metrics = get_stage_metrics_for_frame(st, sf)
            m_txt = _summarize_stage_metrics(metrics)
            self.stage_metrics_var.set(f"Stage Metrics: {m_txt}" if m_txt else "Stage Metrics: —")

            fb = self.stage_feedback.get((st.stage_id, sf))
            if fb is not None:
                if hasattr(self, "stage_mark_btn"):
                    self.stage_mark_btn.configure(text="Unmark Stage (M)")
                for t, var in self.stage_tag_vars.items():
                    var.set(t in fb.tags)
                self.stage_note_var.set(fb.note)
            else:
                if hasattr(self, "stage_mark_btn"):
                    self.stage_mark_btn.configure(text="Mark Stage (M)")
                for var in self.stage_tag_vars.values():
                    var.set(False)
                self.stage_note_var.set("")
        finally:
            self._suppress_stage_tag_callback = False

    def _stage_tree_iid(self, key: Tuple[str, Optional[int]]) -> str:
        sid, sf = key
        return f"{sid}::{'session' if sf is None else sf}"

    def _parse_stage_tree_iid(self, iid: str) -> Tuple[str, Optional[int]]:
        sid, _, sf_part = iid.partition("::")
        sf = None if sf_part in ("", "session") else int(sf_part)
        return sid, sf

    def _refresh_stage_tree(self) -> None:
        for item in self.stage_tree.get_children():
            self.stage_tree.delete(item)
        order_map: Dict[str, int] = {}
        if self.stage_bundle is not None:
            for idx, st in enumerate(self.stage_bundle.stages):
                order_map[st.stage_id] = idx
        sorted_keys = sorted(
            self.stage_feedback.keys(),
            key=lambda k: (order_map.get(k[0], 999), -1 if k[1] is None else k[1]),
        )
        for key in sorted_keys:
            fb = self.stage_feedback[key]
            f_txt = "session" if fb.source_frame is None else f"src {fb.source_frame}"
            parts: List[str] = []
            if fb.tags:
                parts.append(f"[{', '.join(fb.tags)}]")
            if fb.note.strip():
                parts.append(fb.note.strip())
            desc = " ".join(parts) if parts else "Marked stage"
            self.stage_tree.insert("", tk.END, iid=self._stage_tree_iid(key), values=(fb.stage_title, f_txt, desc))

    def _on_stage_tree_select(self, _event) -> None:
        sel = self.stage_tree.selection()
        if not sel or self.stage_bundle is None:
            return
        sid, sf = self._parse_stage_tree_iid(sel[0])
        if sf is not None:
            self.stage_source_frame = sf
            self._refresh_stage_frame_combo()
            self.stage_frame_var.set(str(sf))
        for idx, st in enumerate(self.stage_bundle.stages):
            if st.stage_id == sid:
                self.select_stage(idx)
                break
        try:
            self.mode_notebook.select(1)
        except tk.TclError:
            pass

    def _remove_selected_stage_mark(self) -> None:
        sel = self.stage_tree.selection()
        if not sel:
            return
        for iid in sel:
            self.stage_feedback.pop(self._parse_stage_tree_iid(iid), None)
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._refresh_stage_tree()
        self._redraw_stage_canvas()

    def _clear_all_stage_marks(self) -> None:
        if not self.stage_feedback:
            return
        self.stage_feedback.clear()
        self._rebuild_stepper()
        self._sync_stage_annotation_widgets()
        self._refresh_stage_tree()
        self._redraw_stage_canvas()

    def _parse_stage_zoom(self) -> Optional[float]:
        z = self.stage_zoom_var.get().strip()
        if z.endswith("%"):
            try:
                return max(0.25, float(z[:-1]) / 100.0)
            except ValueError:
                return None
        return None

    def _render_fitted_image_on_canvas(
        self,
        c: tk.Canvas,
        rgb: np.ndarray,
        box_x0: int,
        box_y0: int,
        box_w: int,
        box_h: int,
        zoom: Optional[float],
        pan: Tuple[float, float],
        mark_fb: Optional[StageFeedback] = None,
        header_label: Optional[str] = None,
    ) -> None:
        ih, iw = rgb.shape[:2]
        if zoom is None:
            scale = min(max(1, box_w - 8) / float(max(1, iw)), max(1, box_h - 8) / float(max(1, ih)))
            px, py = 0.0, 0.0
        else:
            scale = zoom
            px, py = pan
        scale = max(0.05, scale)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resample = Image.Resampling.NEAREST if scale >= 2.0 else Image.Resampling.BILINEAR
        pil_img = Image.fromarray(rgb).resize((nw, nh), resample)
        photo = ImageTk.PhotoImage(pil_img)
        self._stage_photo_refs.append(photo)
        cx = box_x0 + box_w // 2 + int(round(px))
        cy = box_y0 + box_h // 2 + int(round(py))
        c.create_image(cx, cy, image=photo, anchor=tk.CENTER)

        if header_label:
            c.create_rectangle(box_x0 + 6, box_y0 + 6, box_x0 + min(box_w - 6, len(header_label) * 8 + 20), box_y0 + 30, fill="#161b24", outline="#3b4352", width=1)
            c.create_text(box_x0 + 14, box_y0 + 18, text=header_label, fill=CYAN_ACCENT, anchor=tk.W, font=("Helvetica", 10, "bold"))
        if mark_fb is not None:
            top_y = box_y0 + (36 if header_label else 10)
            parts = ["MARKED STAGE"]
            if mark_fb.tags:
                parts.append(f"[{', '.join(mark_fb.tags)}]")
            if mark_fb.note.strip():
                parts.append(mark_fb.note.strip()[:52])
            txt = "  ".join(parts)
            bw = min(max(140, box_w - 20), max(150, len(txt) * 7 + 20))
            c.create_rectangle(box_x0 + 10, top_y, box_x0 + 10 + bw, top_y + 26, fill="#991b1b", outline=RED_MARK, width=2)
            c.create_text(box_x0 + 18, top_y + 13, text=txt, fill="#ffffff", anchor=tk.W, font=("Helvetica", 10, "bold"))

    def _redraw_stage_canvas(self) -> None:
        c = self.stage_canvas
        c.delete("all")
        self._stage_photo_refs.clear()
        self._stage_grid_boxes.clear()
        cw = max(1, c.winfo_width())
        ch = max(1, c.winfo_height())

        if self.stage_bundle is None or not self.stage_bundle.stages:
            c.create_text(
                cw // 2,
                ch // 2,
                text="Open a tracked video (auto-discovers _tracking_cache/) or a *_stages.json manifest.\nOr click 'Run --inspect-stages…' to capture intermediate pipeline stages.",
                fill=MUTED_FG,
                font=("Helvetica", 12),
                justify=tk.CENTER,
            )
            return

        view = self.stage_view_var.get()
        zoom = self._parse_stage_zoom()

        if view == "All Stages Grid":
            stages = self.stage_bundle.stages
            n = len(stages)
            cols = min(3, max(1, int(np.ceil(np.sqrt(n)))))
            rows = max(1, int(np.ceil(n / cols)))
            pad = 8
            cell_w = max(80, (cw - pad * (cols + 1)) // cols)
            cell_h = max(70, (ch - pad * (rows + 1)) // rows)
            for idx, st in enumerate(stages):
                r, col_i = divmod(idx, cols)
                x0 = pad + col_i * (cell_w + pad)
                y0 = pad + r * (cell_h + pad)
                x1 = x0 + cell_w
                y1 = y0 + cell_h
                self._stage_grid_boxes.append((x0, y0, x1, y1, idx))
                is_cur = idx == self.current_stage_idx
                is_marked = self._stage_has_any_feedback(st.stage_id)
                border = CYAN_ACCENT if is_cur else (RED_MARK if is_marked else "#303642")
                c.create_rectangle(x0, y0, x1, y1, fill="#131720", outline=border, width=2 if (is_cur or is_marked) else 1)

                sf = self._current_stage_scope_frame(st)
                rgb, _, _ = resolve_stage_image_rgb(st, sf, self.info, self.reader, self.raw_reader, self._stage_img_cache)
                if rgb is not None:
                    self._render_fitted_image_on_canvas(
                        c,
                        rgb,
                        x0 + 2,
                        y0 + 24,
                        max(20, cell_w - 4),
                        max(20, cell_h - 28),
                        zoom=None,
                        pan=(0.0, 0.0),
                    )
                else:
                    c.create_text(x0 + cell_w // 2, y0 + cell_h // 2 + 8, text="(metrics / no image)", fill=MUTED_FG, font=("Helvetica", 10))
                mark_dot = " ●" if is_marked else ""
                title_lbl = f"{idx + 1}. {st.title}{mark_dot}"
                c.create_rectangle(x0 + 1, y0 + 1, x1 - 1, y0 + 22, fill="#1c2230" if not is_cur else "#075985", outline="")
                c.create_text(x0 + 8, y0 + 11, text=title_lbl[:38], fill="#ffffff" if (is_cur or is_marked) else TEXT_FG, anchor=tk.W, font=("Helvetica", 9, "bold"))
            return

        if view == "Prev → Current":
            st_cur = self._current_stage()
            assert st_cur is not None
            half_w = max(80, (cw - 12) // 2)
            # Left half: previous stage
            if self.current_stage_idx > 0:
                st_prev = self.stage_bundle.stages[self.current_stage_idx - 1]
                sf_prev = self._current_stage_scope_frame(st_prev)
                rgb_p, _, _ = resolve_stage_image_rgb(st_prev, sf_prev, self.info, self.reader, self.raw_reader, self._stage_img_cache)
                hdr_p = f"Prev ({self.current_stage_idx}): {st_prev.title}"
                if rgb_p is not None:
                    self._render_fitted_image_on_canvas(
                        c,
                        rgb_p,
                        4,
                        4,
                        half_w - 4,
                        ch - 8,
                        zoom=zoom,
                        pan=self._stage_pan,
                        mark_fb=self.stage_feedback.get((st_prev.stage_id, sf_prev)),
                        header_label=hdr_p,
                    )
                else:
                    c.create_text(half_w // 2, ch // 2, text=f"{hdr_p}\n\nNo image artifact for this stage.", fill=MUTED_FG, justify=tk.CENTER)
            else:
                c.create_text(half_w // 2, ch // 2, text="(First stage — no previous stage)", fill=MUTED_FG, font=("Helvetica", 11))

            c.create_line(cw // 2, 8, cw // 2, ch - 8, fill="#303642", width=2)
            sf_cur = self._current_stage_scope_frame(st_cur)
            rgb_c, _, _ = resolve_stage_image_rgb(st_cur, sf_cur, self.info, self.reader, self.raw_reader, self._stage_img_cache)
            hdr_c = f"Current ({self.current_stage_idx + 1}): {st_cur.title}"
            if rgb_c is not None:
                self._render_fitted_image_on_canvas(
                    c,
                    rgb_c,
                    cw // 2 + 4,
                    4,
                    half_w - 4,
                    ch - 8,
                    zoom=zoom,
                    pan=self._stage_pan,
                    mark_fb=self.stage_feedback.get((st_cur.stage_id, sf_cur)),
                    header_label=hdr_c,
                )
            else:
                c.create_text(cw // 2 + half_w // 2, ch // 2, text=f"{hdr_c}\n\nNo image artifact for this stage.", fill=MUTED_FG, justify=tk.CENTER)
            return

        # Single Stage view
        st = self._current_stage()
        assert st is not None
        sf = self._current_stage_scope_frame(st)
        rgb, art_p, _ = resolve_stage_image_rgb(st, sf, self.info, self.reader, self.raw_reader, self._stage_img_cache)
        if rgb is None:
            metrics_txt = _summarize_stage_metrics(get_stage_metrics_for_frame(st, sf), max_items=12)
            msg = f"{st.title}\n\nNo image available for this stage."
            if metrics_txt:
                msg += f"\n\nMetrics: {metrics_txt}"
            c.create_text(cw // 2, ch // 2, text=msg, fill=MUTED_FG, font=("Helvetica", 12), justify=tk.CENTER, width=max(300, cw - 60))
            return

        fb = self.stage_feedback.get((st.stage_id, sf))
        src_note = art_p.name if art_p is not None else st.source_kind
        hdr = f"{self.current_stage_idx + 1}. {st.title}  ·  {src_note}"
        self._render_fitted_image_on_canvas(
            c,
            rgb,
            4,
            4,
            cw - 8,
            ch - 8,
            zoom=zoom,
            pan=self._stage_pan,
            mark_fb=fb,
            header_label=hdr,
        )

    def _on_stage_canvas_press(self, event) -> None:
        self._drag_start = (event.x, event.y, self._stage_pan[0], self._stage_pan[1])
        self._drag_moved = False

    def _on_stage_canvas_drag(self, event) -> None:
        if self._drag_start is None or self.stage_view_var.get() == "All Stages Grid":
            return
        if self._parse_stage_zoom() is None:
            return
        sx, sy, px0, py0 = self._drag_start
        dx = event.x - sx
        dy = event.y - sy
        if abs(dx) > 3 or abs(dy) > 3:
            self._drag_moved = True
        self._stage_pan = (px0 + dx, py0 + dy)
        self._redraw_stage_canvas()

    def _on_stage_canvas_release(self, event) -> None:
        if not self._drag_moved and self.stage_view_var.get() == "All Stages Grid":
            for x0, y0, x1, y1, idx in self._stage_grid_boxes:
                if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                    self.stage_view_var.set("Single Stage")
                    self.select_stage(idx)
                    break
        self._drag_start = None
        self._drag_moved = False

    def _on_stage_mousewheel(self, event) -> None:
        if self.stage_bundle is None:
            return
        delta = 1 if event.delta > 0 else -1
        shift = bool(getattr(event, "state", 0) & 0x1)
        if shift:
            self.step_stage(delta)
        else:
            self._step_stage_frame(delta)

    def _on_stage_linux_wheel(self, event, direction: int) -> None:
        if self.stage_bundle is None:
            return
        shift = bool(getattr(event, "state", 0) & 0x1)
        if shift:
            self.step_stage(direction)
        else:
            self._step_stage_frame(direction)

    def _on_run_inspect_stages_dialog(self) -> None:
        if self._inspect_running:
            self.status_var.set("Stage inspection subprocess is already running…")
            return
        cand_script = find_candidate_tracker_script(self.info, self.stage_bundle, self.profile)
        script_str = filedialog.askopenfilename(
            parent=self.root,
            initialdir=str(cand_script.parent if cand_script else self._last_dir),
            initialfile=cand_script.name if cand_script else "",
            title="Select Tracker Script Supporting --inspect-stages",
            filetypes=[("Python scripts", "*.py"), ("All files", "*.*")],
        )
        if not script_str:
            return
        script_path = Path(script_str)

        vid_path: Optional[Path] = None
        if self.info is not None and self.info.raw_video is not None and self.info.raw_video.is_file():
            vid_path = self.info.raw_video
        elif self.stage_bundle is not None and self.stage_bundle.video is not None and self.stage_bundle.video.is_file():
            vid_path = self.stage_bundle.video
        else:
            vid_str = filedialog.askopenfilename(
                parent=self.root,
                initialdir=str(self._last_dir),
                title="Select Raw Input Video for --inspect-stages",
                filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
            )
            if not vid_str:
                return
            vid_path = Path(vid_str)

        default_sf = 0
        if self.stage_source_frame is not None:
            default_sf = self.stage_source_frame
        elif self.info is not None:
            default_sf = compute_source_frame(self.current_vf, self.info)
        frames_str = simpledialog.askstring(
            "Stage Inspection Frames",
            f"Run {script_path.name} on {vid_path.name} with --inspect-stages.\nEnter source frame indices (comma-separated, e.g. 0,250,1000) or 'auto':",
            initialvalue=str(default_sf),
            parent=self.root,
        )
        if frames_str is None or not frames_str.strip():
            return
        frames_arg = frames_str.strip()

        cache_dir = (self.info.tracked_video.parent / "_tracking_cache") if self.info is not None else (vid_path.parent / "_tracking_cache")
        cmd = [sys.executable, str(script_path), str(vid_path), "--inspect-stages", frames_arg, "--no-video"]
        self._inspect_running = True
        self.inspect_btn.configure(state=tk.DISABLED)
        self.status_var.set(f"Running {script_path.name} --inspect-stages {frames_arg}…")

        def _worker() -> None:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.root.after(0, lambda: self._on_inspect_stages_finished(proc.returncode, proc.stdout, proc.stderr, cache_dir, vid_path))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_inspect_stages_finished(
        self,
        returncode: int,
        stdout: str,
        stderr: str,
        cache_dir: Path,
        vid_path: Path,
    ) -> None:
        self._inspect_running = False
        try:
            self.inspect_btn.configure(state=tk.NORMAL)
        except tk.TclError:
            return

        if returncode != 0:
            err_tail = (stderr or stdout or f"Exit code {returncode}").strip()[-900:]
            self.status_var.set(f"--inspect-stages failed (exit {returncode}).")
            messagebox.showerror("Stage Inspection Failed", err_tail, parent=self.root)
            return

        manifest: Optional[Path] = None
        for search_dir in (cache_dir, vid_path.parent / "_tracking_cache", vid_path.parent):
            if not search_dir.is_dir():
                continue
            cand = sorted(search_dir.glob(f"{vid_path.stem}*_stages.json"))
            if not cand:
                cand = sorted(search_dir.glob("*_stages.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if cand:
                manifest = cand[0]
                break

        if manifest is not None and manifest.is_file():
            self._set_stage_bundle(load_stage_bundle(manifest))
            self.status_var.set(f"Reloaded stage bundle: {manifest.name} ({len(self.stage_bundle.stages)} stages)")
        elif self.info is not None:
            self._set_stage_bundle(discover_stage_bundle(self.info))
            self.status_var.set("Stage inspection finished (refreshed cache).")
        else:
            messagebox.showinfo("Stage Inspection Complete", "Command completed, but no *_stages.json file was found.", parent=self.root)

    def _on_export_dialog(self) -> None:
        if self.info is None and self.stage_bundle is None:
            messagebox.showinfo("Export Feedback", "Open a tracked video or stage bundle first before exporting feedback.", parent=self.root)
            return

        # Include any unsubmitted note text if current frame or stage is already marked
        if self.info is not None and self.current_vf in self.marked:
            self.marked[self.current_vf].note = self.note_var.get().strip()
            self.marked[self.current_vf].tags = self._collect_checked_tags(self.marked[self.current_vf].tags)
            self._refresh_marks_tree()

        st_cur = self._current_stage()
        if st_cur is not None:
            cur_key = (st_cur.stage_id, self._current_stage_scope_frame(st_cur))
            if cur_key in self.stage_feedback:
                self.stage_feedback[cur_key].note = self.stage_note_var.get().strip()
                self.stage_feedback[cur_key].tags = self._collect_checked_stage_tags(self.stage_feedback[cur_key].tags)
                self._refresh_stage_tree()

        if self.info is not None:
            default_dir = self.info.tracked_video.parent
            default_name = f"{self.info.tracked_video.stem}_feedback.md"
        elif self.stage_bundle is not None and self.stage_bundle.manifest_path is not None:
            default_dir = self.stage_bundle.manifest_path.parent
            default_name = f"{self.stage_bundle.manifest_path.stem}_feedback.md"
        else:
            default_dir = self._last_dir
            default_name = "tracking_feedback.md"

        path_str = filedialog.asksaveasfilename(
            parent=self.root,
            initialdir=str(default_dir),
            initialfile=default_name,
            defaultextension=".md",
            title="Export Agent-Ready Feedback Report",
            filetypes=[("Markdown feedback report", "*.md")],
        )
        if not path_str:
            return

        overall = self.overall_text.get("1.0", tk.END).strip()
        try:
            out_md = export_feedback_report(
                info=self.info,
                reader=self.reader,
                df=self.df,
                marked=self.marked,
                overall_feedback=overall,
                output_md_path=Path(path_str),
                profile=self.profile,
                stage_bundle=self.stage_bundle,
                stage_feedback=list(self.stage_feedback.values()),
                raw_reader=self.raw_reader,
                available_stage_tags=self.active_stage_tags,
            )
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc), parent=self.root)
            return

        self._last_exported_md = out_md
        self._copy_path_to_clipboard(out_md)
        self.status_var.set(
            f"Exported {len(self.marked)} frame(s) & {len(self.stage_feedback)} stage note(s) -> {out_md} (path copied)"
        )
        messagebox.showinfo(
            "Feedback Exported",
            f"Saved agent-ready report and diagnostic visuals:\n{out_md}\n\n(Path copied to clipboard — paste it to Antigravity.)",
            parent=self.root,
        )

    def _copy_last_export_path(self) -> None:
        if self._last_exported_md is None:
            self.status_var.set("No exported feedback report yet.")
            return
        self._copy_path_to_clipboard(self._last_exported_md)
        self.status_var.set(f"Copied path: {self._last_exported_md}")

    def _copy_path_to_clipboard(self, path: Path) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(str(path))
            self.root.update_idletasks()
        except tk.TclError:
            pass

    def close(self) -> None:
        self.pause()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if self.raw_reader is not None:
            self.raw_reader.close()
            self.raw_reader = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect tracked behavioral videos, sequential pipeline stages, and export agent-ready feedback.")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Optional tracked video (*_tracked.mp4), stage bundle (*_stages.json), or exported feedback report (*_feedback.md)",
    )
    args = parser.parse_args()

    root = tk.Tk()
    app = ReviewApp(root, initial_path=args.path)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
