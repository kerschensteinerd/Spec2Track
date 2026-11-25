# Spec2Track Architecture & Design

This document explains the motivation behind **Spec2Track**, how it decouples multimodal LLM synthesis from deterministic runtime execution, and the recurring computer-vision building blocks that make the generated scripts robust on local CPUs.

---

## 1. The Gap in Behavioral Tracking Tools

Behavioral neuroscience assays vary wildly in camera geometry, illumination, arena materials, and biological endpoints. Existing tools occupy three distinct corners of the design space:

| Paradigm | Representative Tools | Strengths | Bottlenecks |
|---|---|---|---|
| **Supervised Pose Estimation** | DeepLabCut, SLEAP | Strong accuracy on complex body-part skeletons once trained | Requires hundreds of manually labeled frames, GPU training/inference, and retraining across camera/rig shifts |
| **Runtime Foundation Models / Agents** | SAM2Mice, SuperAnimal, AmadeusGPT, BehaveAgent | Reduced per-assay training labels; interactive or multi-animal zero-shot masks | Heavy GPU footprint or ongoing LLM/VLM API cost per video; harder to audit or guarantee identical offline behavior across labs |
| **Bespoke Classical CV** | ezTrack, custom OpenCV scripts | Fast, deterministic CPU execution; exact metric calibration; transparent math | High engineering barrier to build from scratch (lens distortion, wall glare, occlusion bridging) |

**Spec2Track** bridges these paradigms: it uses a multimodal LLM **strictly during development** to author and visually verify a bespoke classical computer-vision script from a structured specification, then **freezes** that script so runtime execution requires no AI models, no GPUs, and no network access.

---

## 2. Two-Phase Separation

![Spec2Track Two-Phase Architecture](images/architecture_overview.png)

### Phase 1: Agentic Development Loop (One-Time per Assay)
Rather than passing multi-hour raw videos into an LLM or annotating keypoints frame-by-frame, Phase 1 operates as a closed verification loop:

1. **Structured Specification (`spec.md`):** The scientist defines *what biological measurement must survive tracking error* (e.g., doorway assignments, pupil diameter during light steps, depth along a pole), alongside metric dimensions, camera viewpoint, stimuli, known distractors, and occlusion policy.
2. **Inspect-First Grounding:** Before writing tracking heuristics, the agent extracts and visually inspects still frames from all development videos across start, middle, end, and every lighting state—catching undocumented reflections, crops, or camera tilts early.
3. **Code Synthesis + Built-in Self-QC:** The agent writes a standalone Python script that generates two mandatory diagnostic artifacts in `_tracking_cache/`:
   - `_cal_overlay.png`: Visual projection of calibrated 3D arena wireframes, zone boundaries, or eye ROIs directly onto the video frame.
   - `_spotcheck.png`: A multi-frame montage automatically sampling normal frames, lighting transitions, arena boundaries, occlusions/blinks, and the largest frame-to-frame jumps.
4. **Scientist Review & Regression Testing:** The scientist reviews `_cal_overlay.png`, `_spotcheck.png`, and sample `_tracked.mp4` overlays, supplying timestamped corrections (e.g., *"at 00:18–00:20, wall glare pulls the floor mask"*). Fixes must resolve the underlying geometric/algorithmic cause and pass regression checks across all prior development recordings before freeze.

### Phase 2: Frozen Standalone Runtime (Unlimited Recordings)
Once frozen, the script is a single self-contained `.py` file (plus any static calibration reference like `hbox_reference_bg.png`) running on 6 standard Python packages:

- **Deterministic & Offline:** Zero LLM or external API calls; identical inputs yield identical CSVs.
- **CPU-Efficient:** Background extraction, vectorized NumPy lookup tables, and dynamic programming process multi-hour recordings on standard lab desktops/laptops.
- **Dual Interface:** Every modern pipeline embeds a lazy-imported `tkinter` GUI (activated with zero arguments or `--gui`) for point-and-click batch runs, alongside full `--no-gui` CLI flags (`--workers`, `--skip-existing`, `--no-video`, `--calibrate-only`) for scripted pipelines.

---

## 3. Shared Computer-Vision Building Blocks

Although each assay script is tailored to its experimental setup, Spec2Track consistently converges on five modular engineering patterns:

### 1. 3D Pinhole + Radial Distortion Calibration
Wide-angle lenses and off-axis overhead cameras warp straight arena walls and introduce **parallax** between the floor (`Z = 0 cm`) and an animal's torso center (`Z ≈ 1.5 cm`). Scripts in `h_box/`, `open_field/`, `pole_descent/`, `looming/`, and `predation/` fit camera intrinsics, extrinsics, and radial distortion (`k1`, `k2`) via `scipy.optimize.least_squares`—using sub-pixel Sobel/blackhat seam peaks (`open_field`, `looming`, `predation`), known 3D structural correspondences (`h_box`), or automatic checkerboard corner detection (`pole_descent`) with robust `soft_l1` loss to reject specular glare.

### 2. Epoch-Aware Temporal Background Modeling
Long behavioral sessions exhibit slow illumination drift and abrupt stimulus switches (e.g., 20-minute Dark/Light blocks). Rather than maintaining a single global background image, scripts build separated dark/light percentile backgrounds (`p85`/`p90`/`p95`) across temporal keyframes and normalize per-frame floor brightness via lookup-table gain scaling.

### 3. Distractor & Reflection Masking
Glossy acrylic walls mirror the mouse and prey (`looming`, `predation`), corneal IR LEDs create bright glints inside the pupil, and overhead room lights reflect off glass floors. Using the calibrated 3D geometry, scripts mask out pixels outside the true floor volume, inpaint or exclude saturated corneal glints before ellipse fitting (`pupil`), and isolate static specular highlights (`pole_descent`).

### 4. Viterbi Dynamic-Programming Trajectory Solver
Frame-by-frame argmax detection fails when an animal briefly hides behind a 35 cm wall overhang, enters a translucent shelter, or occludes smaller prey. A forward-backward Viterbi solver enforces physical continuity—penalizing impossible wall crossings or large per-second displacements (scaled by real `FrameTimestamps.csv` intervals when camera stutters occur), resolving 360° heading with a circular Viterbi solver (`looming`, `predation`), or allowing jump-tolerant prey association (`predation`)—and cleanly labels inferred intervals rather than silently fabricating high-confidence observations.

### 5. Explicit State Semantics (`visible` vs. `occluded` vs. `blink` vs. `not_present`)
Spec2Track distinguishes explicit tracking states in every CSV:
- **`visible`**: Target directly observed and localized.
- **`occluded`** (or **`occluded_by_mouse`** / **`interpolated`** in `predation`): Target physically present in the arena but hidden (e.g., behind a tall wall or under the predator); position is inferred from arena topology, assigned to the predator's head (`occluded_by_mouse`), or linearly `interpolated` across non-occluded jumps.
- **`blink` / `absent` / `not_present`**: Target absent or unmeasurable (e.g., eyelid closed in `pupil`, or animal not yet introduced); coordinates are explicitly recorded as `NaN` rather than interpolated.

---

## 4. Keeping Claims Scientifically Distinct

Following the evaluation framework in our accompanying manuscript, Spec2Track keeps four methodological concepts separate:

1. **Zero task-specific training labels:** No manual keypoint or segmentation labels are created to fit a neural network.
2. **Assay specification & human feedback:** Geometry landmarks, exemplar development clips, and timestamped human overlay reviews are treated as explicit engineering inputs—and archived in `spec.md`.
3. **Iterated label-free development:** Inspecting overlays and describing qualitative failure modes builds robust classical algorithms without supplying frame-level ground-truth coordinates.
4. **Held-out validation:** Independent human ratings and unseen animals/sessions remain strictly separated from development until script freeze.
