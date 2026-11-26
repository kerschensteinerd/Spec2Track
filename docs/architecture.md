# Spec2Track Architecture & Design

This document explains the motivation behind **Spec2Track**, how it decouples multimodal LLM synthesis from deterministic runtime execution, and the recurring computer-vision building blocks that make the generated scripts robust on local CPUs.

---

## 1. The Gap in Behavioral Tracking Tools

Behavioral neuroscience assays vary wildly in camera geometry, illumination, arena materials, and biological endpoints. Existing tools occupy three distinct corners of the design space:

| Paradigm | Representative Tools | Strengths | Bottlenecks |
|---|---|---|---|
| **Supervised Pose Estimation (Visual Specialists)** | DeepLabCut, SLEAP | Strong accuracy on complex body-part skeletons once trained | Requires hundreds of manually labeled frames, GPU training/inference, and retraining across camera/rig shifts; narrow CNN keypoint detectors operate on local pixels with no contextual understanding of behavioral task design, arena geometry, optics, or physical constraints |
| **Runtime Foundation Models / Agents (Runtime Generalists)** | SAM2Mice, SuperAnimal, AmadeusGPT, BehaveAgent | Reduced per-assay training labels; interactive or multi-animal zero-shot masks | Heavy GPU footprint or ongoing LLM/VLM API cost per video; latency at high frame rates or long sessions; harder to freeze or audit identically across labs |
| **Bespoke Classical CV** | ezTrack, custom OpenCV scripts | Fast, deterministic CPU execution; exact metric calibration; transparent math | High engineering barrier to build from scratch (lens distortion, wall glare, occlusion bridging) |

### Generalist Synthesis → Frozen Specialist Execution

Across scientific and clinical domains, generalist multimodal LLMs are increasingly matching or surpassing narrow domain-trained vision specialists in low-data regimes—for example, outperforming domain-specific ophthalmic vision foundation models with just ten examples (Ramakrishna et al., 2026), surpassing fine-tuned medical QA models via structured generalist prompting (Medprompt), unifying segmentation across biomedical imaging modalities through natural-language prompts (BiomedParse), and enabling interactive query-driven behavior analysis (AmadeusGPT, BehaveAgent). A core reason generalists win in these settings is that **scientists can communicate full experimental, anatomical, and geometric context directly in natural language**, rather than trying to encode physical constraints implicitly through hundreds of manual pixel labels.

In behavioral neuroscience, however, running a generalist foundation model or VLM **frame-by-frame at inference time** is poorly matched to experimental reality—where recordings routinely span hours, run at up to 500 fps, and demand strict offline reproducibility across cohorts at zero per-video cost. **Spec2Track** resolves this mismatch by capturing generalist reasoning **once during development** (`spec.md` + visual frame inspection) and **compiling** those priors (arena dimensions, optics, anatomy, distractors, and failure modes) into a **frozen, deterministic classical-CV specialist script** that runs locally on standard CPUs with no AI models, GPUs, or network calls.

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
4. **Scientist Review & Regression Testing:** The scientist reviews `_cal_overlay.png`, `_spotcheck.png`, and sample `_tracked.mp4` overlays—optionally using [`utils/review_tracked_video.py`](../utils/review_tracked_video.py) to flag problem frames and export a compact `.md` report with annotated contact sheets and PNG crops—supplying timestamped corrections (e.g., *"at 00:18–00:20, wall glare pulls the floor mask"*). Fixes must resolve the underlying geometric/algorithmic cause and pass regression checks across all prior development recordings before freeze.

### Phase 2: Frozen Standalone Runtime (Unlimited Recordings)
Once frozen, the script is a single self-contained `.py` file (plus any static calibration reference like `hbox_reference_bg.png`) running on 6 standard Python packages:

- **Deterministic & Offline:** Zero LLM or external API calls; identical inputs yield identical CSVs.
- **CPU-Efficient:** Background extraction, vectorized NumPy lookup tables, and dynamic programming process multi-hour recordings on standard lab desktops/laptops.
- **Dual Interface & Post-Hoc Editing:** Every modern pipeline embeds a lazy-imported `tkinter` GUI (activated with zero arguments or `--gui`) for point-and-click batch runs alongside `--no-gui` CLI flags (`--workers`, `--skip-existing`, `--no-video`, `--calibrate-only`, `--from-csv`). For rare edge frames in frozen datasets, [`utils/edit_tracked_video.py`](../utils/edit_tracked_video.py) provides behavior-adaptive manual clicking/tracing that exports `_edited.csv` and updates `_tracked.mp4`.

---

## 3. Shared Computer-Vision Building Blocks

Although each assay script is tailored to its experimental setup, Spec2Track consistently converges on five modular engineering patterns:

### 1. 3D Pinhole + Radial Distortion Calibration
Wide-angle lenses and off-axis overhead cameras warp straight arena walls and introduce **parallax** between the floor (`Z = 0 cm`) and an animal's torso center (`Z ≈ 1.5 cm`). Scripts in `mice/` (`h_box`, `open_field`, `pole_descent`, `looming`, `predation`) and `dunnart/predation/` fit camera intrinsics, extrinsics, and radial distortion (`k1`, `k2`) via `scipy.optimize.least_squares`—using sub-pixel Sobel/blackhat seam peaks (`open_field`, `looming`, `predation`, `dunnart/predation`), known 3D structural correspondences (`h_box`), or automatic checkerboard corner detection (`pole_descent`) with robust `soft_l1` loss to reject specular glare.

### 2. Epoch-Aware Temporal Background Modeling
Long behavioral sessions exhibit slow illumination drift and abrupt stimulus switches (e.g., 20-minute Dark/Light blocks or static-to-flow meniscus transitions). Rather than maintaining a single global background image, scripts build separated dark/light or static/flow percentile backgrounds (`p85`/`p90`/`p95`) across temporal keyframes (`open_field`, `looming`, `zfish_rheotaxis`), normalize per-frame brightness via lookup-table gain scaling, and apply phase-correlation alignment on flexing woven flow nets (`zfish_rheotaxis`) or agarose blocks (`zfish_larval_okr_tail`), plus zero-DC eye-masked 3-DOF rigid head ECC (`zfish_adult_okr`).

### 3. Distractor & Reflection Masking
Glossy acrylic walls mirror the mouse, dunnart, prey, or zebrafish (`looming`, `predation`, `dunnart/predation`, `zfish_rheotaxis`), corneal IR LEDs create bright glints inside the pupil, vertical optical meniscus stripes track along chamber walls during flow onset, agarose striations & bottom glare border head-restrained fish (`zfish_larval_okr_tail`, `zfish_adult_okr`), and overhead room lights reflect off glass floors. Using calibrated geometry, scripts mask out pixels outside the valid floor/wall or eye-only masks, suppress vertical meniscus stripes and use orientation-isotropic ridge fusion for distal larval tail flicks (`zfish_larval_okr_tail`), inpaint saturated corneal glints (`pupil`), and isolate static specular highlights (`pole_descent`).

### 4. Viterbi Dynamic-Programming Trajectory Solver
Frame-by-frame argmax detection fails when an animal briefly hides behind a 35 cm wall overhang, enters a translucent shelter, whips its distal tail across stationary striations, or occludes smaller prey. Dynamic-programming and beam solvers enforce physical continuity—penalizing impossible wall crossings or large per-second displacements (scaled by real `FrameTimestamps.csv` intervals), resolving 360° heading with a circular 72-state Viterbi solver (`looming`, `predation`, `dunnart/predation`, `zfish_rheotaxis`), combining proximal cantilever DP with distal arclength-angle beam DP (`zfish_larval_okr_tail`), FFT global re-locking after struggles (`zfish_adult_okr`), or jump-tolerant prey association (`predation`, `dunnart/predation`).

### 5. Explicit State Semantics (`visible` vs. `occluded` vs. `blink` vs. `not_present`)
Spec2Track distinguishes explicit tracking states in every CSV:
- **`visible`**: Target directly observed and localized (`low_conf` noted when match correlation drops gently in oculomotor assays).
- **`partial`** (`zfish_rheotaxis`, `zfish_larval_okr_tail`): Head/eyes tracked with partially truncated, shadowed, or briefly bridged tail midline.
- **`occluded`** (or **`occluded_by_mouse`** / **`occluded_by_dunnart`** / **`interpolated`** in predation): Target physically present in the arena but hidden (e.g., behind a tall wall, obscured by mesh, or under the predator); position is inferred from arena topology/continuity, assigned to the predator's head, or linearly `interpolated` across non-occluded jumps.
- **`blink` / `flash` / `struggle` / `absent` / `not_present`**: Target absent or unmeasurable (eyelid closed in `pupil`, white sync flash or severe struggle blur in `zfish_larval_okr_tail`/`zfish_adult_okr`, animal not yet introduced, or boundary exit out of FOV); coordinates are explicitly recorded as `NaN` rather than interpolated.

---

## 4. Keeping Claims Scientifically Distinct

Following the evaluation framework in our accompanying manuscript, Spec2Track keeps four methodological concepts separate:

1. **Zero task-specific training labels:** No manual keypoint or segmentation labels are created to fit a neural network.
2. **Assay specification & human feedback:** Geometry landmarks, exemplar development clips, and timestamped human overlay reviews are treated as explicit engineering inputs—and archived in `spec.md`.
3. **Iterated label-free development:** Inspecting overlays and describing qualitative failure modes builds robust classical algorithms without supplying frame-level ground-truth coordinates.
4. **Held-out validation:** Independent human ratings and unseen animals/sessions remain strictly separated from development until script freeze.
