# Scientist Workflow Guide: Creating a New Spec2Track Pipeline

This guide walks through the end-to-end process of turning a new behavioral assay into a frozen, reproducible Python tracker.

---

## Step 1: Assemble a Representative Development Set

Select **1–4 development recordings** (or short representative clips alongside full sessions) that deliberately cover the variation your frozen script must handle:

- **Every lighting / stimulus state** (e.g., IR dark, visible light ON, gradual brightness drift, transitions).
- **Challenging edge cases** (wall hugging, glossy reflections, partial occlusions, blinks, experimenter hand placing the animal).
- **Cross-session variation** (different animals, slight camera shifts, relocated shelters or spotlights).
- **Sidecar logs** if your acquisition rig writes them (e.g., `FrameTimestamps.csv`, `LightEventLog.csv`).

*Tip:* Keep a separate **held-out test set** of unseen animals/sessions untouched until Step 5 (Freeze) if you plan to quantify accuracy for a manuscript.

---

## Step 2: Author the Assay Specification (`spec.md`)

1. Copy [`prompts/spec2track_assay_prompt.md`](../prompts/spec2track_assay_prompt.md) to `assays/<species>/<your_assay>/spec.md`.
2. Fill in every relevant section—focusing especially on:
   - **Biological endpoint & failure sensitivity:** Which boundaries or metrics cannot tolerate error (e.g., doorway assignments, pupil diameter during constriction)?
   - **Raw-input rules & held-out split:** Which source extensions to use vs. ignore (`.mp4` overlays, `*DLC*`), and which recordings remain sealed for out-of-sample testing.
   - **Anatomical cues & coordinate conventions:** Critical optical appearance cues, exact physical dimensions (cm or mm) or anatomical ruler (`IOD`), origin `(0, 0)`, `0°`/`+CCW`, and left/right handedness.
   - **Explicit distractors ("do NOT track") & state machine:** Reflections, specular glare, corneal IR glints, rolling-shutter flashes, meniscus stripes, plus a crisp `NaN`-vs.-inferred `tracking_state` table.

*Tip:* **Describe the experiment, not the algorithm.** You do not need to know computer vision or prescribe specific OpenCV/SciPy functions or step-by-step tracking recipes—focus on giving clear physical geometry, optical appearance cues, distractors, and `NaN`/occlusion rules so the agent can choose an appropriate mathematical solver.

---

## Step 3: Run Agentic Synthesis & Automated Self-QC

Provide `spec.md`, [`prompts/spec2track_development_protocol.md`](../prompts/spec2track_development_protocol.md), and the development video paths to a multimodal, code-executing LLM agent. The development protocol instructs the agent to:

1. **Inspect frames first** across all development videos before writing code, flagging any discrepancies between the spec and the actual footage.
2. **Synthesize a standalone CPU Python script** (`track_<assay>.py`) with canonical CLI flags (`--from-csv`, `--video-stride`, etc.) and an embedded lazy-imported `tkinter` GUI.
3. **Execute on all development videos** and inspect its own `_cal_overlay.png`, `_spotcheck.png`, and `_trace_qc.png` outputs alongside quantitative checks:
   - Calibration reprojection `RMSE` (typically `< 1.5 px`)
   - Frame-count integrity and coordinate bounds (`0` out-of-arena detections)
   - Step-size jump counts (`jumps > threshold`) and coordinate/handedness invariants
   - Detected light/stimulus/sync-flash block durations vs. protocol

---

## Step 4: Visual Review & Timestamped / Stage-Targeted Feedback

Even when quantitative metrics look clean, always inspect `_cal_overlay.png`, `_spotcheck.png`, `_trace_qc.png`, and a few minutes of `_tracked.mp4`. You can open any `_tracked.mp4` or `_stages.json` in [`utils/review_tracked_video.py`](../utils/review_tracked_video.py) to scrub frame-by-frame in the **Video Review** tab or step sequentially through intermediate operations (background models, floor masks, landmark detections, or custom `--inspect-stages` outputs) in the **Pipeline Stages** tab, tag problematic frames or pipeline steps, and export a unified `<stem>_feedback.md` report with annotated contact sheets and cropped PNGs to feed directly back to the development agent:

```bash
# Optional: export sequential intermediate stage visuals without rewriting _tracked.mp4 (or use Run --inspect-stages… inside the GUI)
python assays/<species>/<assay>/track_<assay>.py path/to/video.mp4 --no-video --inspect-stages auto

# Launch dual-mode QC reviewer (Video Review + Pipeline Stages)
python utils/review_tracked_video.py path/to/session_tracked.mp4
```

> *In `video_B` around `00:18–00:20`, the tracker leaves the torso and follows its reflection on the right wall (flagged at Stage `4. Floor Mask & Detection`). Inspect those frames, fix the underlying floor-masking or outlier-rejection logic (do not hardcode frame numbers), re-run all development videos, and verify both the fixed frames and `00:04–00:07` in `video_A` to confirm no regression.*

---

## Step 5: Freeze, Deploy & Optional Manual Refinement

Once all development and regression clips pass visual and quantitative QC:

1. **Freeze the bundle:** Save the final `track_<assay>.py`, any static calibration asset (e.g., `hbox_reference_bg.png`), `spec.md`, and `requirements.txt`.
2. **Test fresh installation:** Run the frozen script on a reference video in a clean `venv` (`pip install -r requirements.txt`) with no LLM or network access.
3. **Deploy at scale:** Process new experimental cohorts via the embedded GUI or `--no-gui --workers N --skip-existing`, keeping `_cal_overlay.png` and `_spotcheck.png` as lightweight per-session QC logs; `--inspect-stages` remains available on frozen scripts for post-freeze inspection of intermediate operations without altering deterministic CSV outputs.
4. **Optional post-hoc manual fixes:** If rare ambiguous frames still need manual adjustment in an already-tracked cohort, open `<stem>_tracked.mp4` and `<stem>_tracked.csv` in [`utils/edit_tracked_video.py`](../utils/edit_tracked_video.py) to click/trace replacements and save `<stem>_edited.csv` alongside an updated `<stem>_tracked.mp4`.
