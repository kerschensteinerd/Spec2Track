"""Convert raw .avi behavior videos to compact H.264 .mp4 movies.

Usage:
  python convert_avi_to_mp4.py                           # opens GUI video selector
  python convert_avi_to_mp4.py --gui                     # explicitly opens GUI
  python convert_avi_to_mp4.py path/to/video.avi
  python convert_avi_to_mp4.py path/to/folder --skip-existing
  python convert_avi_to_mp4.py video1.avi folder/ -o path/to/out --crf 18 --workers 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any


_SAFE_COLORSPACES = {
    "bt709",
    "fcc",
    "bt470bg",
    "smpte170m",
    "smpte240m",
    "ycgco",
    "bt2020nc",
    "bt2020c",
    "smpte2085",
    "chroma-derived-nc",
    "chroma-derived-c",
    "ictcp",
}


def find_binary(name: str) -> str | None:
    """Locate a CLI binary alongside the current Python executable or on PATH."""
    py_dir = Path(sys.executable).resolve().parent
    candidates = [py_dir / name]
    if os.name == "nt":
        candidates.append(py_dir / f"{name}.exe")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def discover_avi_files(inputs: list[str]) -> list[Path]:
    """Resolve input file/folder arguments into a sorted list of unique .avi paths."""
    found: dict[Path, Path] = {}
    for raw in inputs:
        p = Path(raw).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_file():
            if p.suffix.lower() != ".avi":
                raise ValueError(f"Expected a .avi file, got: {p}")
            resolved = p.resolve()
            found[resolved] = resolved
            continue

        if not p.is_dir():
            raise ValueError(f"Input path is neither a file nor a directory: {p}")

        for root, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d != "_tracking_cache"
            )
            for fname in sorted(filenames):
                if fname.startswith(".") or fname.startswith("._"):
                    continue
                fp = Path(root) / fname
                if fp.suffix.lower() != ".avi":
                    continue
                if fp.stem.lower().endswith("_tracked"):
                    continue
                resolved = fp.resolve()
                found[resolved] = resolved

    if not found:
        raise FileNotFoundError(f"No .avi files found in inputs: {inputs}")

    return sorted(found.values(), key=lambda path: str(path).lower())


def _parse_optional_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_frame_rate(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(rate_str)
        if frac.denominator == 0 or frac <= 0:
            return None
        return float(frac)
    except (ValueError, ZeroDivisionError):
        return None


def probe_video_ffprobe(path: Path, ffprobe_bin: str | None) -> dict[str, Any] | None:
    """Inspect video and audio stream metadata with ffprobe, or return None if unavailable."""
    if not ffprobe_bin:
        return None

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed on {path} (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return {
        "codec_name": video_stream.get("codec_name"),
        "codec_tag_string": video_stream.get("codec_tag_string"),
        "profile": video_stream.get("profile"),
        "pix_fmt": video_stream.get("pix_fmt"),
        "color_range": video_stream.get("color_range"),
        "color_space": video_stream.get("color_space"),
        "width": _parse_optional_int(video_stream.get("width")),
        "height": _parse_optional_int(video_stream.get("height")),
        "r_frame_rate": video_stream.get("r_frame_rate"),
        "avg_frame_rate": video_stream.get("avg_frame_rate"),
        "nb_frames": _parse_optional_int(video_stream.get("nb_frames")),
        "bit_rate": _parse_optional_int(
            video_stream.get("bit_rate") or payload.get("format", {}).get("bit_rate")
        ),
        "has_audio": has_audio,
    }


def resolve_output_path(src: Path, output_dir: Path | None) -> Path:
    """Determine the target .mp4 path without altering the source .avi."""
    if output_dir is None:
        return src.with_suffix(".mp4")
    out_dir = output_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{src.stem}.mp4"


def _select_ffmpeg_pixel_flags(src_info: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Choose H.264 pixel format and color flags preserving full 0-255 range when present."""
    if src_info:
        pix_fmt = (src_info.get("pix_fmt") or "").lower()
        color_range = (src_info.get("color_range") or "").lower()
        color_space = (src_info.get("color_space") or "").lower()
    else:
        pix_fmt = ""
        color_range = ""
        color_space = ""

    is_full_range = pix_fmt.startswith("yuvj") or color_range == "pc"
    target_pix_fmt = "yuvj420p" if is_full_range else "yuv420p"

    color_flags: list[str] = []
    if is_full_range:
        color_flags.extend(["-color_range", "pc"])
    if color_space in _SAFE_COLORSPACES:
        color_flags.extend(["-colorspace", color_space])

    return target_pix_fmt, color_flags


def _even_pad_dimensions(
    width: int | None, height: int | None
) -> tuple[int | None, int | None, int, int]:
    """Compute even-padded output dimensions and right/bottom padding amounts."""
    if width is None or height is None:
        return width, height, 0, 0
    pad_right = width % 2
    pad_bottom = height % 2
    return width + pad_right, height + pad_bottom, pad_right, pad_bottom


def _build_even_pad_filter(
    src_info: dict[str, Any] | None, target_pix_fmt: str
) -> str | None:
    """Build an FFmpeg -vf chain that pads odd dimensions via 4:4:4 without edge loss."""
    work_pix_fmt = "yuvj444p" if target_pix_fmt == "yuvj420p" else "yuv444p"
    if src_info and src_info.get("width") is not None and src_info.get("height") is not None:
        _, _, pad_right, pad_bottom = _even_pad_dimensions(
            src_info["width"], src_info["height"]
        )
        if pad_right == 0 and pad_bottom == 0:
            return None
        return (
            f"format={work_pix_fmt},"
            "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,"
            f"fillborders=left=0:right={pad_right}:top=0:bottom={pad_bottom}:mode=smear,"
            f"format={target_pix_fmt}"
        )
    return f"format={work_pix_fmt},pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,format={target_pix_fmt}"


def convert_with_ffmpeg(
    src: Path,
    dst: Path,
    ffmpeg_bin: str,
    src_info: dict[str, Any] | None = None,
    crf: int = 18,
    preset: str = "medium",
    threads: int | None = None,
) -> None:
    """Encode src (.avi) to dst (.mp4) atomically using ffmpeg libx264."""
    target_pix_fmt, color_flags = _select_ffmpeg_pixel_flags(src_info)
    vf_filter = _build_even_pad_filter(src_info, target_pix_fmt)
    has_audio = True if src_info is None else bool(src_info.get("has_audio", False))
    tmp_dst = dst.with_name(f"{dst.stem}.tmp.mp4")

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        "0:v:0",
    ]
    if has_audio:
        cmd.extend(["-map", "0:a?"])
    if vf_filter is not None:
        cmd.extend(["-vf", vf_filter])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            target_pix_fmt,
            *color_flags,
            "-fps_mode",
            "passthrough",
            "-tag:v",
            "avc1",
            "-movflags",
            "+faststart",
        ]
    )
    if threads is not None and threads >= 1:
        cmd.extend(["-threads", str(threads)])
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(tmp_dst))

    try:
        if tmp_dst.exists():
            tmp_dst.unlink()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"ffmpeg failed on {src.name} (exit {proc.returncode}): {err_msg}"
            )
        if not tmp_dst.exists() or tmp_dst.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty output file: {tmp_dst}")
        os.replace(tmp_dst, dst)
    except BaseException:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise


def convert_with_opencv(src: Path, dst: Path) -> None:
    """Fallback converter using OpenCV VideoWriter ('mp4v') when ffmpeg is unavailable."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required for fallback conversion when ffmpeg is unavailable."
        ) from exc

    tmp_dst = dst.with_name(f"{dst.stem}.tmp.mp4")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open input video: {src}")

    writer = None
    written = 0
    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions in {src}: {width}x{height}")
        if fps <= 0:
            fps = 30.0
        out_w, out_h, pad_right, pad_bottom = _even_pad_dimensions(width, height)

        if tmp_dst.exists():
            tmp_dst.unlink()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_dst), fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter failed to open output: {tmp_dst}")

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if pad_right or pad_bottom:
                frame = cv2.copyMakeBorder(
                    frame, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE
                )
            writer.write(frame)
            written += 1

        if written <= 0:
            raise RuntimeError(f"No frames written from {src}")
    except BaseException:
        if writer is not None:
            writer.release()
            writer = None
        cap.release()
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise
    else:
        writer.release()
        cap.release()
        if not tmp_dst.exists() or tmp_dst.stat().st_size == 0:
            raise RuntimeError(f"OpenCV produced an empty output file: {tmp_dst}")
        os.replace(tmp_dst, dst)


def _to_gray(frame: Any) -> Any:
    import cv2

    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 1:
        return frame[:, :, 0]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def verify_conversion(src: Path, dst: Path, ffprobe_bin: str | None) -> dict[str, Any]:
    """Verify output MP4 metadata, exact frame count, seekability, and pixel intensity fidelity."""
    if not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"Converted MP4 is missing or empty: {dst}")

    src_bytes = src.stat().st_size
    dst_bytes = dst.stat().st_size

    src_probe = probe_video_ffprobe(src, ffprobe_bin)
    dst_probe = probe_video_ffprobe(dst, ffprobe_bin)

    if src_probe and dst_probe:
        exp_w_p, exp_h_p, pad_r_p, pad_b_p = _even_pad_dimensions(
            src_probe.get("width"), src_probe.get("height")
        )
        if (dst_probe.get("width"), dst_probe.get("height")) != (exp_w_p, exp_h_p):
            raise RuntimeError(
                f"Resolution mismatch (ffprobe): src={src_probe.get('width')}x{src_probe.get('height')}, "
                f"expected={exp_w_p}x{exp_h_p} (+{pad_r_p}x+{pad_b_p} pad), "
                f"dst={dst_probe.get('width')}x{dst_probe.get('height')}"
            )
        src_nb = src_probe.get("nb_frames")
        dst_nb = dst_probe.get("nb_frames")
        if src_nb is not None and dst_nb is not None and src_nb != dst_nb:
            raise RuntimeError(f"Frame count mismatch (ffprobe): src={src_nb}, dst={dst_nb}")
        src_rate = src_probe.get("r_frame_rate")
        dst_rate = dst_probe.get("r_frame_rate")
        if src_rate and dst_rate:
            src_f = _parse_frame_rate(src_rate)
            dst_f = _parse_frame_rate(dst_rate)
            if src_f and dst_f and abs(src_f - dst_f) > max(0.05, 0.001 * src_f):
                raise RuntimeError(
                    f"Frame rate mismatch (ffprobe): src={src_rate}, dst={dst_rate}"
                )

    try:
        import cv2
        import numpy as np
    except ImportError:
        fps_val = _parse_frame_rate(dst_probe.get("r_frame_rate") if dst_probe else None)
        src_w_p = src_probe.get("width") if src_probe else None
        src_h_p = src_probe.get("height") if src_probe else None
        _, _, pad_r_p, pad_b_p = _even_pad_dimensions(src_w_p, src_h_p)
        return {
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "src_width": src_w_p,
            "src_height": src_h_p,
            "width": dst_probe.get("width") if dst_probe else None,
            "height": dst_probe.get("height") if dst_probe else None,
            "pad_right": pad_r_p,
            "pad_bottom": pad_b_p,
            "fps": fps_val,
            "nb_frames": dst_probe.get("nb_frames") if dst_probe else None,
            "codec": dst_probe.get("codec_name") if dst_probe else None,
            "pix_fmt": dst_probe.get("pix_fmt") if dst_probe else None,
            "color_range": dst_probe.get("color_range") if dst_probe else None,
            "mad": None,
            "mean_shift": None,
        }

    src_cap = cv2.VideoCapture(str(src))
    dst_cap = cv2.VideoCapture(str(dst))
    if not src_cap.isOpened():
        dst_cap.release()
        raise RuntimeError(f"OpenCV failed to open source video for verification: {src}")
    if not dst_cap.isOpened():
        src_cap.release()
        raise RuntimeError(f"OpenCV failed to open output video for verification: {dst}")

    try:
        src_w = int(round(src_cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        src_h = int(round(src_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        dst_w = int(round(dst_cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        dst_h = int(round(dst_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        exp_w, exp_h, pad_right, pad_bottom = _even_pad_dimensions(src_w, src_h)
        if (dst_w, dst_h) != (exp_w, exp_h):
            raise RuntimeError(
                f"Resolution mismatch (OpenCV): src={src_w}x{src_h}, "
                f"expected={exp_w}x{exp_h}, dst={dst_w}x{dst_h}"
            )

        src_fps = float(src_cap.get(cv2.CAP_PROP_FPS))
        dst_fps = float(dst_cap.get(cv2.CAP_PROP_FPS))
        if src_fps > 0 and abs(src_fps - dst_fps) > max(0.05, 0.001 * src_fps):
            raise RuntimeError(f"FPS mismatch (OpenCV): src={src_fps:.6f}, dst={dst_fps:.6f}")

        src_n = int(round(src_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        dst_n = int(round(dst_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if dst_n <= 0 or src_n != dst_n:
            raise RuntimeError(f"Frame count mismatch (OpenCV): src={src_n}, dst={dst_n}")

        raw_indices = [0, dst_n // 4, dst_n // 2, (3 * dst_n) // 4, dst_n - 1]
        sample_indices = sorted({max(0, min(dst_n - 1, idx)) for idx in raw_indices})

        abs_diffs: list[float] = []
        signed_diffs: list[float] = []
        for idx in sample_indices:
            src_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            dst_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok_s, frame_s = src_cap.read()
            ok_d, frame_d = dst_cap.read()
            if not ok_d or frame_d is None:
                raise RuntimeError(f"Failed to read frame {idx} from converted MP4: {dst}")
            if not ok_s or frame_s is None:
                raise RuntimeError(f"Failed to read frame {idx} from source AVI: {src}")

            gray_s = _to_gray(frame_s).astype(np.float32)
            gray_d = _to_gray(frame_d)[:src_h, :src_w].astype(np.float32)
            diff = gray_d - gray_s
            abs_diffs.append(float(np.mean(np.abs(diff))))
            signed_diffs.append(float(np.mean(diff)))

        mad = float(np.mean(abs_diffs))
        mean_shift = float(np.mean(signed_diffs))
        if mad >= 5.0:
            raise RuntimeError(
                f"Pixel fidelity check failed for {dst.name}: MAD={mad:.3f} (>= 5.0)"
            )
        if abs(mean_shift) >= 2.0:
            raise RuntimeError(
                f"Intensity range shift detected for {dst.name}: mean_shift={mean_shift:+.3f} (|shift| >= 2.0)"
            )
    finally:
        src_cap.release()
        dst_cap.release()

    return {
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "src_width": src_w,
        "src_height": src_h,
        "width": dst_w,
        "height": dst_h,
        "pad_right": pad_right,
        "pad_bottom": pad_bottom,
        "fps": dst_fps,
        "nb_frames": dst_n,
        "codec": dst_probe.get("codec_name") if dst_probe else "mp4",
        "pix_fmt": dst_probe.get("pix_fmt") if dst_probe else None,
        "color_range": dst_probe.get("color_range") if dst_probe else None,
        "mad": mad,
        "mean_shift": mean_shift,
    }


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _process_one(
    src: Path,
    dst: Path,
    backend_choice: str,
    ffmpeg_bin: str | None,
    ffprobe_bin: str | None,
    crf: int,
    preset: str,
    ffmpeg_threads: int | None,
    verify: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    src_info = probe_video_ffprobe(src, ffprobe_bin)
    src_w = src_info.get("width") if src_info else None
    src_h = src_info.get("height") if src_info else None
    out_w, out_h, pad_right, pad_bottom = _even_pad_dimensions(src_w, src_h)
    if pad_right or pad_bottom:
        print(
            f"[note] {src.name} has odd dimensions ({src_w}x{src_h}); "
            f"padding right/bottom (+{pad_right}x+{pad_bottom}) to {out_w}x{out_h} "
            "for H.264 4:2:0 compatibility while preserving top-left coordinates",
            flush=True,
        )

    use_ffmpeg = backend_choice == "ffmpeg" or (
        backend_choice == "auto" and ffmpeg_bin is not None
    )
    if use_ffmpeg:
        if not ffmpeg_bin:
            raise RuntimeError("Requested ffmpeg backend, but ffmpeg binary was not found.")
        convert_with_ffmpeg(
            src=src,
            dst=dst,
            ffmpeg_bin=ffmpeg_bin,
            src_info=src_info,
            crf=crf,
            preset=preset,
            threads=ffmpeg_threads,
        )
        used_backend = "ffmpeg"
    else:
        if backend_choice == "auto":
            print(
                f"[note] ffmpeg not found; using OpenCV 'mp4v' fallback for {src.name}",
                flush=True,
            )
        convert_with_opencv(src=src, dst=dst)
        used_backend = "opencv"

    if verify:
        metrics = verify_conversion(src=src, dst=dst, ffprobe_bin=ffprobe_bin)
    else:
        metrics = {
            "src_bytes": src.stat().st_size,
            "dst_bytes": dst.stat().st_size,
            "src_width": src_w,
            "src_height": src_h,
            "width": out_w,
            "height": out_h,
            "pad_right": pad_right,
            "pad_bottom": pad_bottom,
            "fps": _parse_frame_rate(src_info.get("r_frame_rate")) if src_info else None,
            "nb_frames": src_info.get("nb_frames") if src_info else None,
            "codec": "libx264" if used_backend == "ffmpeg" else "mp4v",
            "pix_fmt": None,
            "color_range": None,
            "mad": None,
            "mean_shift": None,
        }

    metrics["elapsed_s"] = time.perf_counter() - t0
    metrics["backend"] = used_backend
    metrics["src"] = src
    metrics["dst"] = dst
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert .avi behavior recordings to compact H.264 .mp4 movies."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[],
        help=(
            "Input .avi file(s) and/or directory tree(s) to scan recursively. "
            "Opens the GUI video selector when omitted."
        ),
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the graphical video selector and converter UI.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Do not open the GUI selector when no inputs are provided.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (default: write .mp4 next to each .avi).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip conversion if the target .mp4 already exists and is non-empty.",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Constant Rate Factor for libx264 encoding (default: 18).",
    )
    parser.add_argument(
        "--preset",
        default="medium",
        help="x264 speed/compression preset (default: medium).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "ffmpeg", "opencv"],
        default="auto",
        help="Encoding backend (default: auto, prefers ffmpeg and falls back to OpenCV).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of videos to convert concurrently (default: 1).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-conversion metadata and pixel fidelity verification.",
    )
    return parser


def _parse_splitlist(root: Any, picked: Any) -> list[str]:
    if not picked:
        return []
    if isinstance(picked, str):
        return [str(p) for p in root.tk.splitlist(picked)]
    return [str(p) for p in picked]


def _install_sigterm_handler() -> None:
    """Translate SIGTERM on POSIX main thread into SystemExit so temp files clean up."""
    if (
        hasattr(signal, "SIGTERM")
        and threading.current_thread() is threading.main_thread()
    ):
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _handle_sigterm)


class AviConverterGUI:
    """Tkinter/ttk GUI for selecting .avi videos, configuring options, and running conversions."""

    PRESETS = (
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
    )

    def __init__(
        self,
        root: Any,
        initial_args: argparse.Namespace | None = None,
    ) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self.root = root

        self.video_paths: list[Path] = []
        self._seen_paths: set[Path] = set()
        self.last_dir: Path = Path.cwd()
        self._proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._poll_job: str | None = None
        self._user_stopped = False
        self._closing = False
        self._lockable_widgets: list[Any] = []

        max_cpus = max(1, os.cpu_count() or 4)
        out_init = (
            str(initial_args.output_dir)
            if initial_args is not None and initial_args.output_dir is not None
            else ""
        )
        crf_init = str(initial_args.crf) if initial_args is not None else "18"
        preset_init = (
            initial_args.preset
            if initial_args is not None and initial_args.preset in self.PRESETS
            else "medium"
        )
        backend_init = (
            initial_args.backend
            if initial_args is not None and initial_args.backend in {"auto", "ffmpeg", "opencv"}
            else "auto"
        )
        workers_init = str(initial_args.workers) if initial_args is not None else "1"
        skip_init = bool(initial_args.skip_existing) if initial_args is not None else False
        verify_init = not bool(initial_args.no_verify) if initial_args is not None else True

        self.output_dir_var = tk.StringVar(value=out_init)
        self.crf_var = tk.StringVar(value=crf_init)
        self.preset_var = tk.StringVar(value=preset_init)
        self.backend_var = tk.StringVar(value=backend_init)
        self.workers_var = tk.StringVar(value=workers_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.verify_var = tk.BooleanVar(value=verify_init)
        self.count_var = tk.StringVar(value="0 AVI video(s) selected")
        self.status_var = tk.StringVar(value="Ready — select .avi file(s) or a folder.")

        self._build_widgets()

        if initial_args is not None and getattr(initial_args, "inputs", None):
            try:
                discovered = discover_avi_files(initial_args.inputs)
                added = self.add_paths(discovered)
                if added:
                    self.status_var.set(f"Loaded {added} AVI video(s) from CLI arguments.")
            except Exception as exc:
                self._append_log(f"[warning] Failed to load initial inputs: {exc}\n")

    def _build_widgets(self) -> None:
        tk = self._tk
        ttk = self._ttk

        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill=tk.BOTH, expand=True)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=2)
        main_frame.rowconfigure(2, weight=3)

        # --- 1. Input AVI Videos ---
        in_frame = ttk.LabelFrame(main_frame, text="Input AVI Videos", padding=8)
        in_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        in_frame.columnconfigure(0, weight=1)
        in_frame.rowconfigure(1, weight=1)

        btn_bar = ttk.Frame(in_frame)
        btn_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        btn_add_files = ttk.Button(btn_bar, text="Add AVI Files...", command=self._on_add_files)
        btn_add_folder = ttk.Button(btn_bar, text="Add Folder...", command=self._on_add_folder)
        btn_remove = ttk.Button(btn_bar, text="Remove Selected", command=self.remove_selected)
        btn_clear = ttk.Button(btn_bar, text="Clear", command=self.clear_videos)

        btn_add_files.pack(side=tk.LEFT, padx=(0, 6))
        btn_add_folder.pack(side=tk.LEFT, padx=(0, 6))
        btn_remove.pack(side=tk.LEFT, padx=(0, 6))
        btn_clear.pack(side=tk.LEFT)
        ttk.Label(btn_bar, textvariable=self.count_var).pack(side=tk.RIGHT)

        self._lockable_widgets.extend([btn_add_files, btn_add_folder, btn_remove, btn_clear])

        list_container = ttk.Frame(in_frame)
        list_container.grid(row=1, column=0, sticky="nsew")
        list_container.columnconfigure(0, weight=1)
        list_container.rowconfigure(0, weight=1)

        self.listbox = tk.Listbox(list_container, selectmode=tk.EXTENDED, height=7)
        y_scroll = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=self.listbox.yview)
        x_scroll = ttk.Scrollbar(list_container, orient=tk.HORIZONTAL, command=self.listbox.xview)
        self.listbox.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.listbox.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

        self.listbox.bind("<Delete>", self.remove_selected)
        self.listbox.bind("<BackSpace>", self.remove_selected)

        # --- 2. Output & Encoding Options ---
        opt_frame = ttk.LabelFrame(main_frame, text="Output & Encoding Options", padding=8)
        opt_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        opt_frame.columnconfigure(1, weight=1)

        ttk.Label(opt_frame, text="Output Folder:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        out_entry = ttk.Entry(opt_frame, textvariable=self.output_dir_var)
        out_entry.grid(row=0, column=1, columnspan=5, sticky="ew", pady=3)
        btn_out_browse = ttk.Button(opt_frame, text="Browse...", command=self._on_browse_output_dir)
        btn_out_reset = ttk.Button(opt_frame, text="Alongside Input", command=self._on_reset_output_dir)
        btn_out_browse.grid(row=0, column=6, padx=(6, 4), pady=3)
        btn_out_reset.grid(row=0, column=7, pady=3)

        ttk.Label(
            opt_frame,
            text="(leave blank to save <video>.mp4 next to each input .avi)",
        ).grid(row=1, column=1, columnspan=7, sticky="w", pady=(0, 6))

        ttk.Label(opt_frame, text="CRF (0-51):").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=3)
        crf_spin = ttk.Spinbox(opt_frame, from_=0, to=51, textvariable=self.crf_var, width=6)
        crf_spin.grid(row=2, column=1, sticky="w", padx=(0, 14), pady=3)

        ttk.Label(opt_frame, text="Preset:").grid(row=2, column=2, sticky="w", padx=(0, 6), pady=3)
        preset_combo = ttk.Combobox(
            opt_frame,
            textvariable=self.preset_var,
            values=self.PRESETS,
            state="readonly",
            width=11,
        )
        preset_combo.grid(row=2, column=3, sticky="w", padx=(0, 14), pady=3)

        ttk.Label(opt_frame, text="Backend:").grid(row=2, column=4, sticky="w", padx=(0, 6), pady=3)
        backend_combo = ttk.Combobox(
            opt_frame,
            textvariable=self.backend_var,
            values=("auto", "ffmpeg", "opencv"),
            state="readonly",
            width=9,
        )
        backend_combo.grid(row=2, column=5, sticky="w", padx=(0, 14), pady=3)

        ttk.Label(opt_frame, text="Workers:").grid(row=2, column=6, sticky="e", padx=(0, 6), pady=3)
        max_workers = max(1, os.cpu_count() or 4)
        workers_spin = ttk.Spinbox(opt_frame, from_=1, to=max_workers, textvariable=self.workers_var, width=5)
        workers_spin.grid(row=2, column=7, sticky="w", pady=3)

        chk_row = ttk.Frame(opt_frame)
        chk_row.grid(row=3, column=0, columnspan=8, sticky="w", pady=(4, 0))
        chk_skip = ttk.Checkbutton(
            chk_row, text="Skip existing MP4s (--skip-existing)", variable=self.skip_existing_var
        )
        chk_verify = ttk.Checkbutton(
            chk_row,
            text="Verify output (frame count & pixel fidelity)",
            variable=self.verify_var,
        )
        chk_skip.pack(side=tk.LEFT, padx=(0, 18))
        chk_verify.pack(side=tk.LEFT)

        self._lockable_widgets.extend(
            [
                out_entry,
                btn_out_browse,
                btn_out_reset,
                crf_spin,
                preset_combo,
                backend_combo,
                workers_spin,
                chk_skip,
                chk_verify,
            ]
        )

        # --- 3. Controls, Progress & Live Log ---
        run_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        run_frame.grid(row=2, column=0, sticky="nsew")
        run_frame.columnconfigure(0, weight=1)
        run_frame.rowconfigure(2, weight=1)

        ctrl_bar = ttk.Frame(run_frame)
        ctrl_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.btn_run = ttk.Button(ctrl_bar, text="Convert to MP4", command=self.start_run)
        self.btn_stop = ttk.Button(ctrl_bar, text="Stop", command=self.stop_run, state=tk.DISABLED)
        self.btn_clear_log = ttk.Button(ctrl_bar, text="Clear Log", command=self._clear_log)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_clear_log.pack(side=tk.LEFT)
        ttk.Label(ctrl_bar, textvariable=self.status_var).pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(run_frame, mode="determinate", maximum=100, value=0)
        self.progress.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        log_box = ttk.Frame(run_frame)
        log_box.grid(row=2, column=0, sticky="nsew")
        log_box.columnconfigure(0, weight=1)
        log_box.rowconfigure(0, weight=1)

        self.log_text = tk.Text(
            log_box,
            height=12,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("TkFixedFont", 10),
        )
        log_scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

    def _update_count(self) -> None:
        self.count_var.set(f"{len(self.video_paths)} AVI video(s) selected")

    def add_paths(self, paths: list[Path]) -> int:
        """Add unique existing .avi file paths to the selection list."""
        added = 0
        for raw_path in paths:
            rp = Path(raw_path).expanduser().resolve()
            if not rp.is_file() or rp.suffix.lower() != ".avi":
                continue
            if rp in self._seen_paths:
                continue
            self._seen_paths.add(rp)
            self.video_paths.append(rp)
            self.listbox.insert(self._tk.END, str(rp))
            self.last_dir = rp.parent
            added += 1
        self._update_count()
        return added

    def add_folder_path(self, folder: Path) -> int:
        """Recursively discover .avi videos inside folder and add them to the list."""
        resolved_dir = Path(folder).expanduser().resolve()
        try:
            found = discover_avi_files([str(resolved_dir)])
        except FileNotFoundError:
            self._messagebox.showinfo(
                "No AVI Files Found",
                f"No .avi videos were found in:\n{resolved_dir}",
                parent=self.root,
            )
            return 0
        self.last_dir = resolved_dir
        return self.add_paths(found)

    def remove_selected(self, _event: Any = None) -> None:
        """Remove highlighted entries from the selected video list."""
        selected = list(self.listbox.curselection())
        if not selected:
            return
        for idx in reversed(selected):
            removed = self.video_paths.pop(idx)
            self._seen_paths.discard(removed)
            self.listbox.delete(idx)
        self._update_count()
        self.status_var.set(f"Removed {len(selected)} item(s) ({len(self.video_paths)} remaining).")

    def clear_videos(self) -> None:
        """Clear all selected videos from the list."""
        self.video_paths.clear()
        self._seen_paths.clear()
        self.listbox.delete(0, self._tk.END)
        self._update_count()
        self.status_var.set("Cleared video selection.")

    def _on_add_files(self) -> None:
        picked = self._filedialog.askopenfilenames(
            parent=self.root,
            title="Select AVI Video(s) to Convert",
            initialdir=str(self.last_dir),
            filetypes=[("AVI videos", "*.avi *.AVI"), ("All files", "*.*")],
        )
        paths = [Path(p) for p in _parse_splitlist(self.root, picked)]
        if not paths:
            return
        added = self.add_paths(paths)
        self.status_var.set(f"Added {added} AVI video(s) ({len(self.video_paths)} total).")

    def _on_add_folder(self) -> None:
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Folder Containing AVI Videos",
            initialdir=str(self.last_dir),
            mustexist=True,
        )
        if not picked:
            return
        added = self.add_folder_path(Path(picked))
        if added:
            self.status_var.set(f"Added {added} AVI video(s) from folder ({len(self.video_paths)} total).")

    def _on_browse_output_dir(self) -> None:
        start_dir = self.output_dir_var.get().strip() or str(self.last_dir)
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Output Folder for Converted MP4s",
            initialdir=start_dir,
        )
        if picked:
            self.output_dir_var.set(picked)

    def _on_reset_output_dir(self) -> None:
        self.output_dir_var.set("")

    def _clear_log(self) -> None:
        self.log_text.configure(state=self._tk.NORMAL)
        self.log_text.delete("1.0", self._tk.END)
        self.log_text.configure(state=self._tk.DISABLED)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=self._tk.NORMAL)
        self.log_text.insert(self._tk.END, text)
        self.log_text.see(self._tk.END)
        self.log_text.configure(state=self._tk.DISABLED)

    def _set_running_state(self, running: bool) -> None:
        tk = self._tk
        state = tk.DISABLED if running else tk.NORMAL
        self.btn_run.configure(state=state)
        self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)
        for widget in self._lockable_widgets:
            widget_cls = widget.winfo_class()
            if not running and widget_cls == "TCombobox":
                widget.configure(state="readonly")
            else:
                widget.configure(state=state)

    def build_command(self) -> list[str]:
        """Validate UI settings and build the subprocess CLI invocation."""
        if not self.video_paths:
            raise ValueError("Please select at least one .avi video file or folder.")

        try:
            crf = int(self.crf_var.get().strip())
        except ValueError as exc:
            raise ValueError("CRF must be an integer between 0 and 51.") from exc
        if not (0 <= crf <= 51):
            raise ValueError("CRF must be between 0 and 51.")

        try:
            workers = int(self.workers_var.get().strip())
        except ValueError as exc:
            raise ValueError("Workers must be an integer >= 1.") from exc
        if workers < 1:
            raise ValueError("Workers must be >= 1.")

        preset = self.preset_var.get().strip() or "medium"
        backend = self.backend_var.get().strip() or "auto"
        if backend not in {"auto", "ffmpeg", "opencv"}:
            raise ValueError(f"Invalid backend: {backend}")

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--no-gui",
            *[str(p) for p in self.video_paths],
            "--crf",
            str(crf),
            "--preset",
            preset,
            "--backend",
            backend,
            "--workers",
            str(workers),
        ]
        out_dir = self.output_dir_var.get().strip()
        if out_dir:
            cmd.extend(["-o", out_dir])
        if self.skip_existing_var.get():
            cmd.append("--skip-existing")
        if not self.verify_var.get():
            cmd.append("--no-verify")
        return cmd

    def _reader_thread(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                self._queue.put(("line", line))
            proc.stdout.close()
        except Exception as exc:
            self._queue.put(("line", f"[gui-error] Failed reading output: {exc}\n"))
        finally:
            rc = proc.wait()
            self._queue.put(("done", rc))

    def start_run(self) -> None:
        """Validate inputs and start AVI-to-MP4 conversion in a child process."""
        if self._proc is not None:
            return
        try:
            cmd = self.build_command()
        except ValueError as exc:
            self._messagebox.showerror("Invalid Settings", str(exc), parent=self.root)
            return

        self._user_stopped = False
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._set_running_state(True)
        self.progress.configure(mode="indeterminate", maximum=100, value=0)
        self.progress.start(12)
        self.status_var.set(f"Converting {len(self.video_paths)} video(s)...")
        self._append_log(f"[start] Converting {len(self.video_paths)} video(s)...\n")

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
        except Exception as exc:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
            self._set_running_state(False)
            self.status_var.set("Failed to launch conversion process.")
            self._messagebox.showerror("Launch Failed", str(exc), parent=self.root)
            return

        reader = threading.Thread(target=self._reader_thread, args=(self._proc,), daemon=True)
        reader.start()
        self._poll_job = self.root.after(50, self._poll_queue)

    def _poll_queue(self) -> None:
        finished_rc: int | None = None
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                self._append_log(str(payload))
            elif kind == "done":
                finished_rc = int(payload)

        if finished_rc is not None:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=100 if finished_rc == 0 else 0)
            self._set_running_state(False)
            self._proc = None
            self._poll_job = None
            if self._user_stopped:
                self.status_var.set("Stopped by user.")
                self._append_log("[stopped] Conversion stopped by user.\n")
            elif finished_rc == 0:
                self.status_var.set("Completed successfully.")
            else:
                self.status_var.set(f"Finished with errors (exit code {finished_rc}).")
            return

        if not self._closing and self._proc is not None:
            self._poll_job = self.root.after(50, self._poll_queue)

    def stop_run(self) -> None:
        """Terminate the running conversion process cleanly."""
        proc = self._proc
        if proc is None:
            return
        self._user_stopped = True
        self.status_var.set("Stopping...")
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    def on_close(self) -> None:
        """Stop any active child process and destroy the GUI window cleanly."""
        self._closing = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            self.stop_run()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    if os.name != "nt":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    pass
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self.root.destroy()


def launch_gui(initial_args: argparse.Namespace | None = None) -> int:
    """Launch the interactive Tkinter GUI for AVI-to-MP4 conversion."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass input paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("AVI to MP4 Converter")
    root.geometry("780x620")
    root.minsize(640, 500)

    app = AviConverterGUI(root, initial_args=initial_args)
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    try:
        root.lift()
        root.attributes("-topmost", True)
        root.after(200, lambda: root.attributes("-topmost", False))
    except Exception:
        pass

    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    _install_sigterm_handler()

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gui and args.no_gui:
        parser.error("--gui and --no-gui cannot be used together")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not (0 <= args.crf <= 51):
        parser.error("--crf must be between 0 and 51")

    if args.gui or (not args.inputs and not args.no_gui):
        return launch_gui(args)
    if not args.inputs:
        raise SystemExit("No input .avi files or folders provided (and --no-gui specified).")

    avi_files = discover_avi_files(args.inputs)
    ffmpeg_bin = find_binary("ffmpeg")
    ffprobe_bin = find_binary("ffprobe")

    if args.backend == "ffmpeg" and not ffmpeg_bin:
        print("Error: --backend ffmpeg specified, but ffmpeg was not found.", file=sys.stderr)
        return 2

    work_items: list[tuple[Path, Path]] = []
    skipped = 0
    for src in avi_files:
        dst = resolve_output_path(src, args.output_dir)
        if args.skip_existing and dst.exists() and dst.stat().st_size > 0:
            print(f"[skip] {src} -> {dst} (already exists, {_format_mb(dst.stat().st_size)})")
            skipped += 1
            continue
        work_items.append((src, dst))

    if not work_items:
        print(f"Done: 0 converted, {skipped} skipped, 0 failed.")
        return 0

    ffmpeg_threads: int | None = None
    if args.workers > 1:
        cpu_total = os.cpu_count() or 4
        ffmpeg_threads = max(1, cpu_total // args.workers)

    converted = 0
    failed = 0
    max_workers = min(args.workers, len(work_items))

    def _print_result(res: dict[str, Any]) -> None:
        ratio = (
            res["src_bytes"] / res["dst_bytes"]
            if res["dst_bytes"] > 0
            else float("inf")
        )
        fps_str = f"{res['fps']:.3f} fps" if res["fps"] else "? fps"
        if (
            (res.get("pad_right") or res.get("pad_bottom"))
            and res.get("src_width")
            and res.get("src_height")
        ):
            res_str = (
                f"{res['src_width']}x{res['src_height']}->{res['width']}x{res['height']} "
                f"(+{res['pad_right']}x+{res['pad_bottom']} pad)"
            )
        elif res["width"] and res["height"]:
            res_str = f"{res['width']}x{res['height']}"
        else:
            res_str = "?x?"
        frames_str = f"{res['nb_frames']} frames" if res["nb_frames"] else "? frames"
        fmt_parts = [p for p in (res["codec"], res["pix_fmt"], res["color_range"]) if p]
        fmt_str = "/".join(fmt_parts) if fmt_parts else res["backend"]
        fidelity = (
            f"MAD={res['mad']:.3f}, shift={res['mean_shift']:+.3f}"
            if res["mad"] is not None
            else "unverified"
        )
        print(
            f"[ok] {res['src'].name} -> {res['dst']} | "
            f"{_format_mb(res['src_bytes'])} -> {_format_mb(res['dst_bytes'])} ({ratio:.2f}x) | "
            f"{res_str} @ {fps_str}, {frames_str} | {fmt_str} | {fidelity} | {res['elapsed_s']:.1f}s"
        )

    if max_workers == 1:
        for src, dst in work_items:
            print(f"[converting] {src} -> {dst}", flush=True)
            try:
                res = _process_one(
                    src=src,
                    dst=dst,
                    backend_choice=args.backend,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    crf=args.crf,
                    preset=args.preset,
                    ffmpeg_threads=ffmpeg_threads,
                    verify=not args.no_verify,
                )
                _print_result(res)
                converted += 1
            except Exception as exc:
                print(f"[error] {src}: {exc}", file=sys.stderr)
                failed += 1
    else:
        for src, dst in work_items:
            print(f"[queued] {src} -> {dst}", flush=True)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    _process_one,
                    src,
                    dst,
                    args.backend,
                    ffmpeg_bin,
                    ffprobe_bin,
                    args.crf,
                    args.preset,
                    ffmpeg_threads,
                    not args.no_verify,
                ): src
                for src, dst in work_items
            }
            for fut in as_completed(future_map):
                src = future_map[fut]
                try:
                    res = fut.result()
                    _print_result(res)
                    converted += 1
                except Exception as exc:
                    print(f"[error] {src}: {exc}", file=sys.stderr)
                    failed += 1

    print(f"Summary: {converted} converted, {skipped} skipped, {failed} failed.")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
