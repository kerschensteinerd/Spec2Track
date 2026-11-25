"""Concatenate sequential open-field video chunks into a single MP4 movie.

Usage:
  python concat_openfield_chunks.py                  # opens GUI session selector
  python concat_openfield_chunks.py --gui            # explicitly opens GUI
  python concat_openfield_chunks.py path/to/session  # processes specified folder
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2


def natural_sort_key(text: str) -> List[object]:
    """Return a key for natural sorting by embedded integers."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def discover_chunks(folder: Path, pattern: str) -> List[Path]:
    """Find matching video chunk files strictly at top level of folder."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    chunks = [
        folder / entry.name
        for entry in os.scandir(folder)
        if entry.is_file() and fnmatch.fnmatch(entry.name, pattern)
    ]
    chunks.sort(key=lambda p: natural_sort_key(p.name))
    if not chunks:
        raise FileNotFoundError(f"No files matching {pattern!r} in {folder}")
    return chunks


def inspect_chunks(chunks: List[Path]) -> Tuple[int, int, float, int, List[int]]:
    """Inspect resolution, FPS, and frame counts across chunks."""
    ref_w, ref_h, ref_fps = None, None, None
    counts: List[int] = []
    for path in chunks:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video chunk: {path}")
        w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        n_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        if w <= 0 or h <= 0 or n_frames <= 0:
            raise RuntimeError(f"Invalid metadata in {path.name}: {w}x{h}, {n_frames} frames")
        if ref_w is None:
            ref_w, ref_h, ref_fps = w, h, fps
        else:
            if (w, h) != (ref_w, ref_h):
                raise ValueError(
                    f"Resolution mismatch in {path.name}: got {w}x{h}, expected {ref_w}x{ref_h}"
                )
            if abs(fps - ref_fps) > 1e-2:
                raise ValueError(
                    f"FPS mismatch in {path.name}: got {fps:.3f}, expected {ref_fps:.3f}"
                )
        counts.append(n_frames)
        print(f"  {path.name}: {w}x{h}, {fps:.3f} fps, {n_frames} frames")
    assert ref_w is not None and ref_h is not None and ref_fps is not None
    return ref_w, ref_h, ref_fps, sum(counts), counts


def verify_output(out_path: Path, expected_frames: int, exp_w: int, exp_h: int, exp_fps: float) -> None:
    """Reopen concatenated MP4 and verify frame count, geometry, first and last frames."""
    cap = cv2.VideoCapture(str(out_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to reopen output video: {out_path}")
    actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
    actual_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    ret_first, frame_first = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, actual_frames - 1))
    ret_last, frame_last = cap.read()
    cap.release()

    if not ret_first or frame_first is None:
        raise RuntimeError("Could not read first frame from concatenated output.")
    if not ret_last or frame_last is None:
        raise RuntimeError("Could not read last frame from concatenated output.")
    if (actual_w, actual_h) != (exp_w, exp_h):
        raise AssertionError(f"Output resolution mismatch: {(actual_w, actual_h)} != {(exp_w, exp_h)}")
    if abs(actual_fps - exp_fps) > 0.05:
        raise AssertionError(f"Output FPS mismatch: {actual_fps} != {exp_fps}")
    if actual_frames != expected_frames:
        raise AssertionError(f"Output frame count mismatch: {actual_frames} != {expected_frames}")
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[Verified] {out_path.name}: {actual_frames} frames, {actual_w}x{actual_h} @ "
        f"{actual_fps:.3f} fps ({size_mb:.1f} MB)"
    )


def concatenate_chunks(
    folder: Path, pattern: str, output_name: str, skip_existing: bool = False
) -> Path:
    """Concatenate naturally ordered top-level video chunks in folder."""
    folder = Path(folder).expanduser().resolve()
    out_path = Path(output_name)
    if not out_path.is_absolute():
        out_path = folder / out_path

    if skip_existing and out_path.is_file() and out_path.stat().st_size > 0:
        print(f"[skip] {out_path} already exists; skipping (--skip-existing).")
        return out_path

    chunks = discover_chunks(folder, pattern)
    print(f"Found {len(chunks)} chunks in {folder}:")
    w, h, fps, expected_total, chunk_counts = inspect_chunks(chunks)

    # Avoid overwriting or matching self if output extension matches pattern
    if out_path in chunks:
        raise ValueError(f"Output path {out_path} collides with an input chunk.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create VideoWriter at {out_path}")

    t0 = time.perf_counter()
    written = 0
    try:
        for idx, (chunk_path, expected_c) in enumerate(zip(chunks, chunk_counts), start=1):
            t_c = time.perf_counter()
            cap = cv2.VideoCapture(str(chunk_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open chunk: {chunk_path}")
            c_written = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                c_written += 1
            cap.release()
            written += c_written
            elapsed_c = time.perf_counter() - t_c
            elapsed_tot = time.perf_counter() - t0
            print(
                f"[{idx}/{len(chunks)}] {chunk_path.name}: wrote {c_written}/{expected_c} frames "
                f"in {elapsed_c:.1f}s (total {written}/{expected_total}, {written / max(elapsed_tot, 1e-6):.0f} fps)"
            )
            if c_written != expected_c:
                raise RuntimeError(
                    f"Frame count mismatch while reading {chunk_path.name}: read {c_written}, header said {expected_c}"
                )
    finally:
        writer.release()

    if written != expected_total:
        raise AssertionError(f"Total written frames {written} != expected {expected_total}")

    verify_output(out_path, expected_total, w, h, fps)
    return out_path


def select_folder(folder: Path | None, no_gui: bool = False) -> Path:
    """Return user-supplied folder path, or launch a GUI folder picker when omitted."""
    if folder is not None:
        return folder
    if no_gui:
        raise SystemExit("No folder provided (and --no-gui specified).")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise SystemExit(f"No folder specified and tkinter GUI unavailable: {exc}")

    root = tk.Tk()
    try:
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        picked = filedialog.askdirectory(
            title="Select folder containing open-field video chunks",
            mustexist=True,
        )
    finally:
        root.destroy()

    if not picked:
        raise SystemExit("No folder selected.")
    return Path(picked)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Concatenate open-field video chunks naturally.")
    parser.add_argument(
        "folders",
        nargs="*",
        type=Path,
        default=[],
        help="Session folder(s) containing sequential video chunks (opens GUI when omitted).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the graphical session folder selector and concatenator UI.",
    )
    parser.add_argument("--no-gui", action="store_true", help="Do not open GUI if no folder is passed.")
    parser.add_argument("--pattern", default="*_chunk*.avi", help="Glob pattern for chunk files (default: *_chunk*.avi).")
    parser.add_argument("--output", default="OpenField_concatenated.mp4", help="Output filename or path.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip session folder if the output MP4 already exists and is non-empty.",
    )
    return parser


def _install_sigterm_handler() -> None:
    """Translate SIGTERM on POSIX main thread into SystemExit for clean subprocess exit."""
    if (
        hasattr(signal, "SIGTERM")
        and threading.current_thread() is threading.main_thread()
    ):
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit(143)

        signal.signal(signal.SIGTERM, _handle_sigterm)


class OpenFieldConcatGUI:
    """Tkinter/ttk GUI for selecting session folders and concatenating open-field video chunks."""

    def __init__(
        self,
        root: Any,
        initial_args: Optional[argparse.Namespace] = None,
    ) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self.root = root

        self.folder_paths: List[Path] = []
        self._seen_paths: set[Path] = set()
        self.last_dir: Path = Path.cwd()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._queue: queue.Queue[Tuple[str, Any]] = queue.Queue()
        self._poll_job: Optional[str] = None
        self._user_stopped = False
        self._closing = False
        self._lockable_widgets: List[Any] = []

        pat_init = initial_args.pattern if initial_args is not None else "*_chunk*.avi"
        out_init = initial_args.output if initial_args is not None else "OpenField_concatenated.mp4"
        skip_init = bool(initial_args.skip_existing) if initial_args is not None else False

        self.pattern_var = tk.StringVar(value=pat_init)
        self.output_var = tk.StringVar(value=out_init)
        self.skip_existing_var = tk.BooleanVar(value=skip_init)
        self.count_var = tk.StringVar(value="0 session folder(s) selected")
        self.status_var = tk.StringVar(value="Ready — add session folder(s) containing video chunks.")

        self._build_widgets()

        if initial_args is not None and getattr(initial_args, "folders", None):
            try:
                added = self.add_folder_paths(list(initial_args.folders))
                if added:
                    self.status_var.set(f"Loaded {added} session folder(s) from CLI arguments.")
            except Exception as exc:
                self._append_log(f"[warning] Failed to load initial folders: {exc}\n")

    def _build_widgets(self) -> None:
        tk = self._tk
        ttk = self._ttk

        main_frame = ttk.Frame(self.root, padding=12)
        main_frame.pack(fill=tk.BOTH, expand=True)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=2)
        main_frame.rowconfigure(2, weight=3)

        # --- 1. Session Folders ---
        in_frame = ttk.LabelFrame(main_frame, text="Session Folders", padding=8)
        in_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        in_frame.columnconfigure(0, weight=1)
        in_frame.rowconfigure(1, weight=1)

        btn_bar = ttk.Frame(in_frame)
        btn_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        btn_add_folder = ttk.Button(
            btn_bar, text="Add Session Folder...", command=self._on_add_folder
        )
        btn_remove = ttk.Button(btn_bar, text="Remove Selected", command=self.remove_selected)
        btn_clear = ttk.Button(btn_bar, text="Clear", command=self.clear_folders)

        btn_add_folder.pack(side=tk.LEFT, padx=(0, 6))
        btn_remove.pack(side=tk.LEFT, padx=(0, 6))
        btn_clear.pack(side=tk.LEFT)
        ttk.Label(btn_bar, textvariable=self.count_var).pack(side=tk.RIGHT)

        self._lockable_widgets.extend([btn_add_folder, btn_remove, btn_clear])

        list_container = ttk.Frame(in_frame)
        list_container.grid(row=1, column=0, sticky="nsew")
        list_container.columnconfigure(0, weight=1)
        list_container.rowconfigure(0, weight=1)

        self.listbox = tk.Listbox(list_container, selectmode=tk.EXTENDED, height=6)
        y_scroll = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=self.listbox.yview)
        x_scroll = ttk.Scrollbar(list_container, orient=tk.HORIZONTAL, command=self.listbox.xview)
        self.listbox.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.listbox.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

        self.listbox.bind("<Delete>", self.remove_selected)
        self.listbox.bind("<BackSpace>", self.remove_selected)

        # --- 2. Concatenation Options ---
        opt_frame = ttk.LabelFrame(main_frame, text="Concatenation Options", padding=8)
        opt_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        opt_frame.columnconfigure(1, weight=1)
        opt_frame.columnconfigure(3, weight=1)

        ttk.Label(opt_frame, text="Chunk glob pattern:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=3)
        pat_entry = ttk.Entry(opt_frame, textvariable=self.pattern_var)
        pat_entry.grid(row=0, column=1, sticky="ew", padx=(0, 16), pady=3)

        ttk.Label(opt_frame, text="Output filename:").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=3)
        out_entry = ttk.Entry(opt_frame, textvariable=self.output_var)
        out_entry.grid(row=0, column=3, sticky="ew", pady=3)

        chk_skip = ttk.Checkbutton(
            opt_frame,
            text="Skip if output MP4 already exists (--skip-existing)",
            variable=self.skip_existing_var,
        )
        chk_skip.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

        self._lockable_widgets.extend([pat_entry, out_entry, chk_skip])

        # --- 3. Controls, Progress & Live Log ---
        run_frame = ttk.LabelFrame(main_frame, text="Progress & Log", padding=8)
        run_frame.grid(row=2, column=0, sticky="nsew")
        run_frame.columnconfigure(0, weight=1)
        run_frame.rowconfigure(2, weight=1)

        ctrl_bar = ttk.Frame(run_frame)
        ctrl_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.btn_run = ttk.Button(ctrl_bar, text="Concatenate Chunks", command=self.start_run)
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
            height=11,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("TkFixedFont", 10),
        )
        log_scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

    def _update_count(self) -> None:
        self.count_var.set(f"{len(self.folder_paths)} session folder(s) selected")

    def add_folder_paths(self, folders: List[Path]) -> int:
        """Add unique session folders (verifying matching chunks for the current pattern)."""
        pattern = self.pattern_var.get().strip() or "*_chunk*.avi"
        added = 0
        for raw_folder in folders:
            rp = Path(raw_folder).expanduser().resolve()
            if not rp.is_dir():
                continue
            if rp in self._seen_paths:
                continue
            try:
                chunks = discover_chunks(rp, pattern)
            except FileNotFoundError:
                self._messagebox.showinfo(
                    "No Matching Chunks",
                    f"No files matching {pattern!r} were found in:\n{rp}",
                    parent=self.root,
                )
                continue
            self._seen_paths.add(rp)
            self.folder_paths.append(rp)
            self.listbox.insert(self._tk.END, str(rp))
            self.last_dir = rp.parent
            self.status_var.set(
                f"Added {rp.name} ({len(chunks)} matching chunk(s); {len(self.folder_paths)} folder(s) total)."
            )
            added += 1
        self._update_count()
        return added

    def add_folder_path(self, folder: Path) -> int:
        """Add a single session folder to the queue."""
        return self.add_folder_paths([folder])

    def remove_selected(self, _event: Any = None) -> None:
        """Remove highlighted folders from the selection list."""
        selected = list(self.listbox.curselection())
        if not selected:
            return
        for idx in reversed(selected):
            removed = self.folder_paths.pop(idx)
            self._seen_paths.discard(removed)
            self.listbox.delete(idx)
        self._update_count()
        self.status_var.set(
            f"Removed {len(selected)} folder(s) ({len(self.folder_paths)} remaining)."
        )

    def clear_folders(self) -> None:
        """Clear all selected folders from the list."""
        self.folder_paths.clear()
        self._seen_paths.clear()
        self.listbox.delete(0, self._tk.END)
        self._update_count()
        self.status_var.set("Cleared folder selection.")

    def _on_add_folder(self) -> None:
        picked = self._filedialog.askdirectory(
            parent=self.root,
            title="Select Folder Containing Open-Field Video Chunks",
            initialdir=str(self.last_dir),
            mustexist=True,
        )
        if not picked:
            return
        self.add_folder_path(Path(picked))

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
            widget.configure(state=state)

    def build_command(self) -> List[str]:
        """Validate UI settings and build the subprocess CLI invocation."""
        if not self.folder_paths:
            raise ValueError("Please add at least one session folder containing video chunks.")

        pattern = self.pattern_var.get().strip()
        if not pattern:
            raise ValueError("Chunk glob pattern must not be empty.")

        output = self.output_var.get().strip()
        if not output:
            raise ValueError("Output filename must not be empty.")

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--no-gui",
            *[str(p) for p in self.folder_paths],
            "--pattern",
            pattern,
            "--output",
            output,
        ]
        if self.skip_existing_var.get():
            cmd.append("--skip-existing")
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
        """Validate inputs and start chunk concatenation in a child process."""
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
        self.status_var.set(f"Concatenating {len(self.folder_paths)} folder(s)...")
        self._append_log(f"[start] Concatenating {len(self.folder_paths)} folder(s)...\n")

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
            self.status_var.set("Failed to launch concatenation process.")
            self._messagebox.showerror("Launch Failed", str(exc), parent=self.root)
            return

        reader = threading.Thread(target=self._reader_thread, args=(self._proc,), daemon=True)
        reader.start()
        self._poll_job = self.root.after(50, self._poll_queue)

    def _poll_queue(self) -> None:
        finished_rc: Optional[int] = None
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
                self._append_log("[stopped] Concatenation stopped by user.\n")
            elif finished_rc == 0:
                self.status_var.set("Completed successfully.")
            else:
                self.status_var.set(f"Finished with errors (exit code {finished_rc}).")
            return

        if not self._closing and self._proc is not None:
            self._poll_job = self.root.after(50, self._poll_queue)

    def stop_run(self) -> None:
        """Terminate the running concatenation process cleanly."""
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


def launch_gui(initial_args: Optional[argparse.Namespace] = None) -> int:
    """Launch the interactive Tkinter GUI for open-field chunk concatenation."""
    try:
        import tkinter as tk
    except Exception as exc:
        raise SystemExit(
            f"Tkinter GUI is unavailable ({exc}). Pass folder paths and --no-gui for CLI mode."
        ) from exc

    root = tk.Tk()
    root.title("Open-Field Chunk Concatenator")
    root.geometry("760x600")
    root.minsize(620, 480)

    app = OpenFieldConcatGUI(root, initial_args=initial_args)
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    try:
        root.lift()
        root.attributes("-topmost", True)
        root.after(200, lambda: root.attributes("-topmost", False))
    except Exception:
        pass

    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    _install_sigterm_handler()

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gui and args.no_gui:
        parser.error("--gui and --no-gui cannot be used together")

    if args.gui or (not args.folders and not args.no_gui):
        return launch_gui(args)
    if not args.folders:
        raise SystemExit("No folder provided (and --no-gui specified).")

    if len(args.folders) > 1 and Path(args.output).is_absolute():
        raise ValueError("--output must be a filename (relative path) when processing multiple folders.")

    for folder in args.folders:
        concatenate_chunks(
            folder=folder,
            pattern=args.pattern,
            output_name=args.output,
            skip_existing=args.skip_existing,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
