# Spec2Track

**Compiling multimodal assay specifications into deterministic, CPU-only behavior-tracking software.**

[Preprint (bioRxiv)](https://doi.org/10.64898/2026.12.06.771725) · [Project Page](https://kerschensteinerd.github.io/Spec2Track/) · [Architecture](#how-spec2track-works) · [Assay Gallery](#implemented-assays) · [Prompt Architecture](prompts/README.md) · [Installation](#installation) · [Quick Start](#quick-start) · [Workflow Guide](docs/workflow_guide.md) · [License (MIT)](LICENSE) · [Citation](CITATION.cff)

---

**Spec2Track** is an open-source, specification-driven compilation framework that decouples compile-time multimodal AI reasoning from deterministic physical measurement. Biologists formalize arena geometry, optics, anatomy, and experimental invariants in a structured two-layer specification (`spec.md` paired with a general [Development Protocol](prompts/spec2track_development_protocol.md)) alongside 2–3 raw videos and zero pose labels. Invoked once during development and refined through closed-loop visual review, a multimodal large language model (MLLM) compiles those physical constraints into standalone, frozen classical vision software carrying no neural weights, stochastic calls, or network dependencies.

![Spec2Track Two-Phase Architecture](docs/images/architecture_overview.png)

---

## Motivation

Quantitative behavioral analysis mirrors a broader shift across scientific AI—from narrow, task-specific CNN **specialists** toward context-aware multimodal **generalists**—yet existing tracking tools still force labs into a trade-off:

- **Supervised pose-estimation pipelines (visual specialists)** (e.g., DeepLabCut, SLEAP) achieve high accuracy once trained, but require manual landmark annotation, GPU training/inference, and careful retraining whenever camera angles, arenas, or illumination conditions shift. More fundamentally, narrow CNN keypoint detectors operate on local pixel appearance and **cannot absorb natural-language experimental knowledge**—they have no contextual understanding of the behavioral task design, arena geometry, optics, or physical constraints (e.g., 3D wall height, mirror reflections, transparent corneas, or stimulus sync flashes).
- **Runtime foundation-model, agent, or video-generation pipelines (runtime generalists)** (e.g., SuperAnimal, SAM 2.1, AmadeusGPT, BehaveAgent, and generative video in-context learners) reduce per-assay labeling and bring broader visual flexibility on short clips, but running large models at inference time introduces heavy GPU or prohibitive per-minute API costs across multi-hour cohorts, missing 3D calibration and stimulus synchronization, domain-shift or occlusion dropouts, and reproducibility hazards—per-video click/prompt sensitivity, cross-hardware floating-point drift, model deprecation, and sampling non-determinism.
- **Hand-coded classical CV scripts** are fast, transparent, and cheap to run on any CPU, but are time-consuming for humans to write and debug from scratch—especially when handling wide-angle lens distortion, wall reflections, and occlusions.

**Spec2Track resolves this trilemma through specification-driven compilation:**

1. **Compile time (one-time per assay — multimodal synthesis & closed-loop visual review):** The scientist formalizes arena dimensions, optics, anatomy, stimuli, distractors, and `NaN`/occlusion rules in a structured [Assay Prompt (`spec.md`)](prompts/spec2track_assay_prompt.md) paired with the fixed [Development Protocol](prompts/spec2track_development_protocol.md) and 2–3 raw videos (zero pose labels). Inspecting representative frames and generating self-calibration and QC overlays, the MLLM compiles those constraints into a standalone Python/OpenCV tracker refined via brief closed-loop visual review.
2. **Runtime (unlimited recordings — frozen deterministic specialist):** Once validated, the resulting script is **frozen**. It executes offline on a single standard CPU core using six pinned scientific Python packages—carrying **no neural weights, stochastic calls, or network dependencies**, **$0 marginal cost**, `SHA-256` bit-identical repeatability, and full code auditability.

Grounded in practical experience with video-based behavioral tracking—especially single-animal assays, and extending modularly to two-animal interactions such as predation—Spec2Track structures its prompts around the recurring physical subproblems of behavioral vision (synchronization, optical calibration, epoch-aware backgrounds, distractor suppression, anatomical polarity, temporal continuity, and explicit state logic) **without prescribing specific algorithms or step-by-step code recipes**. Biologists do not need computer-vision expertise to author a specification or run a frozen script, yet this separation ensures that compiled scripts remain modular, inspectable, and principled (see [**Architecture & Design**](docs/architecture.md) and [**Prompt Architecture**](prompts/README.md)).

---

## How Spec2Track Works

| Aspect | Phase 1: Agentic Development | Phase 2: Frozen Local Runtime |
|---|---|---|
| **Primary Inputs** | Structured [`spec.md`](prompts/spec2track_assay_prompt.md) + [`spec2track_development_protocol.md`](prompts/spec2track_development_protocol.md) + sample recordings | Unseen session videos (single files or batch folders) |
| **AI / Vision Usage** | Multimodal LLM inspects frames, `_cal_overlay.png`, & `_spotcheck.png` | **None** (100% deterministic classical CV + optimization) |
| **Human Involvement** | Defines geometry/readout; reviews overlays via timestamped feedback | Launches GUI or CLI; checks terminal QC summary & spot-checks |
| **Manual Frame Labels** | **Zero** (no supervised keypoint/mask training set) | **None** |
| **Compute & Cost** | Agent session + local Python sandbox (one-time per assay) | Local CPU (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`) |
| **Primary Outputs** | Frozen `track_<assay>.py` + verified QC benchmarks | `<stem>_tracked.csv`, `<stem>_tracked.mp4`, `_tracking_cache/` QC overlays & grids |

For a deeper breakdown of the calibration math, temporal background models, Viterbi trajectory solvers, and positioning relative to existing tools, see [**Architecture & Design**](docs/architecture.md) and the [**Scientist Workflow Guide**](docs/workflow_guide.md).

---

## Implemented Assays

All ten assay pipelines below were developed from the specifications archived in [`assays/*/*/spec.md`](prompts/README.md) and ship as self-contained scripts with both a lazy-loaded `tkinter` GUI (launched when run with no arguments) and a headless CLI, organized by species.

![Spec2Track Assay Gallery](docs/images/assay_gallery.png)

### Mice (6 Assays)

<table width="100%">
  <thead>
    <tr>
      <th width="22%" align="left">Assay</th>
      <th width="23%" align="left">Setup &amp; Viewpoint</th>
      <th width="35%" align="left">Calibration &amp; Key Mechanisms</th>
      <th width="20%" align="left">Primary Readouts</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="top"><strong>1. H-Box Foraging</strong><br><a href="assays/mice/h_box/README.md">README</a> &middot; <a href="assays/mice/h_box/spec.md">spec</a> &middot; <a href="assays/mice/h_box/track_hbox.py">script</a></td>
      <td align="left" valign="top">3-zone arena (20&times;20 cm refuge, 35&times;5 cm corridor, 15&times;15 cm feeder, 35 cm walls); overhead wide-angle IR</td>
      <td align="left" valign="top">21-point 3D pinhole + radial distortion; auto &plusmn;30 px phase-correlation / &plusmn;45 px template-matching camera-shift alignment; Viterbi wall-occlusion bridging</td>
      <td align="left" valign="top">Metric <code>(x, y)</code> in cm, compartment ID, light state, <code>tracking_state</code></td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>2. Open-Field Spotlight</strong><br><a href="assays/mice/open_field/README.md">README</a> &middot; <a href="assays/mice/open_field/spec.md">spec</a> &middot; <a href="assays/mice/open_field/track_openfield.py">script</a></td>
      <td align="left" valign="top">50&times;50&times;50 cm arena with lower-right spotlight; overhead wide-angle IR</td>
      <td align="left" valign="top">Glare-robust <code>soft_l1</code> Sobel floor calibration; auto spotlight circle fit; epoch-aware <code>p90</code> drift correction with stationary-mouse hole repair &amp; 2-point affine LUT</td>
      <td align="left" valign="top">Metric <code>(x, y)</code> in cm, light state, spotlight geometry, <code>tracking_state</code></td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>3. Head-Fixed Pupil</strong><br><a href="assays/mice/pupil/README.md">README</a> &middot; <a href="assays/mice/pupil/spec.md">spec</a> &middot; <a href="assays/mice/pupil/track_pupil.py">script</a></td>
      <td align="left" valign="top">Close-up side macro IR camera (left/right eye, varying angle &amp; contrast)</td>
      <td align="left" valign="top">Dual-band iris/cornea ROI; radial-gradient + glint-excluded RANSAC ellipse fit; non-interpolated blink masking</td>
      <td align="left" valign="top">Pupil diameter (px), ellipse geometry, light stimulus trace, blink state</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>4. Pole Descent Visual Cliff</strong><br><a href="assays/mice/pole_descent/README.md">README</a> &middot; <a href="assays/mice/pole_descent/spec.md">spec</a> &middot; <a href="assays/mice/pole_descent/track_pole_descent.py">script</a></td>
      <td align="left" valign="top">32&times;32 in (81.28&times;81.28 cm) checkerboard box with pole &amp; cone; tilted overhead RGB</td>
      <td align="left" valign="top">Automatic checkerboard corner detection (<code>CB_RMSE &lt; 0.5 px</code>); 3D pose &amp; shallow-quadrant ID; overhead light-glare rejection</td>
      <td align="left" valign="top">3D <code>(x, y, z)</code> in cm, angle to shallow, region (pole/cone/surface), quadrant</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>5. Looming Escape</strong><br><a href="assays/mice/looming/README.md">README</a> &middot; <a href="assays/mice/looming/spec.md">spec</a> &middot; <a href="assays/mice/looming/track_looming.py">script</a></td>
      <td align="left" valign="top">60&times;20 cm Perspex arena with left threat zone &amp; right red shelter; off-axis red-light RGB</td>
      <td align="left" valign="top">Perspective floor calibration; auto shelter dome &amp; mirror-monitor detection; reflection rejection &amp; heading solver</td>
      <td align="left" valign="top">Metric <code>(x, y)</code>, speed, 360&deg; heading, distance to shelter, stimulus state</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>6. Mouse-Cricket Predation</strong><br><a href="assays/mice/predation/README.md">README</a> &middot; <a href="assays/mice/predation/spec.md">spec</a> &middot; <a href="assays/mice/predation/track_predation_mouse.py">script</a></td>
      <td align="left" valign="top">45&times;38 cm arena with varied crops &amp; reflective Perspex walls; overhead off-axis camera</td>
      <td align="left" valign="top">Auto 3D pinhole + scale-invariant detection (<code>p95</code> bg); 4-cue circular heading + nose; jump-tolerant cricket Viterbi with head occlusion</td>
      <td align="left" valign="top">Mouse torso/nose &amp; cricket coords, speeds, bearing &amp; distances, occlusion state</td>
    </tr>
  </tbody>
</table>

### Fat-Tailed Dunnart (1 Assay)

<table width="100%">
  <thead>
    <tr>
      <th width="22%" align="left">Assay</th>
      <th width="23%" align="left">Setup &amp; Viewpoint</th>
      <th width="35%" align="left">Calibration &amp; Key Mechanisms</th>
      <th width="20%" align="left">Primary Readouts</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="top"><strong>7. Dunnart-Cricket Predation</strong><br><a href="assays/dunnart/predation/README.md">README</a> &middot; <a href="assays/dunnart/predation/spec.md">spec</a> &middot; <a href="assays/dunnart/predation/track_predation_dunnart.py">script</a></td>
      <td align="left" valign="top">45&times;38 cm arena with varied crops &amp; camera angles; overhead RGB</td>
      <td align="left" valign="top">Auto 3D pinhole (<code>soft_l1</code>); <code>p95</code> bg + motion-difference prey jumps; pale-ear + fat-tail heading; head-assigned capture occlusion &amp; jump interpolation</td>
      <td align="left" valign="top">Dunnart torso/nose &amp; cricket coords, speeds, bearing &amp; distances, capture state</td>
    </tr>
  </tbody>
</table>

### Zebrafish (3 Assays)

<table width="100%">
  <thead>
    <tr>
      <th width="22%" align="left">Assay</th>
      <th width="23%" align="left">Setup &amp; Viewpoint</th>
      <th width="35%" align="left">Calibration &amp; Key Mechanisms</th>
      <th width="20%" align="left">Primary Readouts</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="top"><strong>8. Larval Zebrafish Rheotaxis</strong><br><a href="assays/zebrafish/zfish_rheotaxis/README.md">README</a> &middot; <a href="assays/zebrafish/zfish_rheotaxis/spec.md">spec</a> &middot; <a href="assays/zebrafish/zfish_rheotaxis/track_zfish_rheotaxis.py">script</a></td>
      <td align="left" valign="top">Flow chamber (~29 mm wide, woven mesh, static &rarr; flow at 10 s); 500 fps overhead mono (0.0313 mm/px)</td>
      <td align="left" valign="top">Auto wall &amp; mesh calibration; motionless-fish bg repair &amp; mesh-jitter gating; soft-wall bilateral eye lock; boundary-masked 72-bin Heading Viterbi; wave-invariant 9-pt tail</td>
      <td align="left" valign="top">Head &amp; eyes (mm), heading vs. flow, 9-pt tail midline, tip bend, curvature, flow state</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>9. Larval Zebrafish OKR &amp; Tail</strong><br><a href="assays/zebrafish/zfish_larval_okr_tail/README.md">README</a> &middot; <a href="assays/zebrafish/zfish_larval_okr_tail/spec.md">spec</a> &middot; <a href="assays/zebrafish/zfish_larval_okr_tail/track_zfish_larval_okr_tail.py">script</a></td>
      <td align="left" valign="top">Agarose-embedded head/eyes-free dorsal brightfield (<code>.avi</code>); varying pos &amp; mag (IOD 55&ndash;117 px)</td>
      <td align="left" valign="top">White sync-flash masking (<code>NaN</code>); rigid stage-flex compensation; masked ZNCC eye rotation; hybrid cantilever + isotropic distal arclength beam DP</td>
      <td align="left" valign="top">Bilateral eye angles, conjugate gaze, vergence, 9-pt tail midline, tip bend, curvature</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>10. Adult Zebrafish OKR</strong><br><a href="assays/zebrafish/zfish_adult_okr/README.md">README</a> &middot; <a href="assays/zebrafish/zfish_adult_okr/spec.md">spec</a> &middot; <a href="assays/zebrafish/zfish_adult_okr/track_zfish_adult_okr.py">script</a></td>
      <td align="left" valign="top">Agarose-embedded adult head/eyes-free dorsal brightfield (<code>.avi</code>); IOD 380&ndash;675 px, glare, flashes &amp; struggles</td>
      <td align="left" valign="top">Zero-DC eye-masked 3-DOF head ECC; sync-flash &amp; struggle gating (<code>NaN</code>) with FFT head re-lock; oriented iris-chord half-ellipse polar eye tracking</td>
      <td align="left" valign="top">3-DOF head pose &amp; shift, bilateral eye angles, conjugate gaze, vergence, velocities</td>
    </tr>
  </tbody>
</table>

### Shared Utilities ([`utils/`](utils/README.md))

<table width="100%">
  <thead>
    <tr>
      <th width="26%" align="left">Tool</th>
      <th width="74%" align="left">Purpose &amp; Key Features</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="top"><a href="utils/convert_avi_to_mp4.py"><code>convert_avi_to_mp4.py</code></a></td>
      <td align="left" valign="top">Verified batch <code>.avi</code> &rarr; H.264 <code>.mp4</code> converter with embedded GUI, parallel workers, <code>--skip-existing</code>, and frame-count/pixel verification.</td>
    </tr>
    <tr>
      <td align="left" valign="top"><a href="utils/review_tracked_video.py"><code>review_tracked_video.py</code></a></td>
      <td align="left" valign="top">Dual-mode assay-adaptive QC reviewer: inspect final <code>*_tracked.mp4</code> overlays (<code>Video Review</code> tab: schema-detected quick tags, event jumpers, live telemetry) and sequential intermediate transformations (<code>Pipeline Stages</code> tab: schema-driven <code>_stages.json</code> manifests via <code>--inspect-stages</code> or automatic <code>_tracking_cache/</code> fallback with <code>Single Stage</code>, <code>Prev &rarr; Current</code>, and <code>All Stages Grid</code> views), exporting unified <code>_feedback.md</code> reports and PNG contact sheets.</td>
    </tr>
    <tr>
      <td align="left" valign="top"><a href="utils/edit_tracked_video.py"><code>edit_tracked_video.py</code></a></td>
      <td align="left" valign="top">Universal behavior-adaptive trajectory, ellipse, and polyline editor writing <code>_edited.csv</code> and updating <code>_tracked.mp4</code> via native <code>--from-csv</code> re-rendering or overlay patching.</td>
    </tr>
  </tbody>
</table>

---

## Installation

All frozen tracking scripts run on **CPU only** using a lightweight 6-package stack (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`).

### Option 1: Minimal `pip` Virtual Environment (Recommended for Deployment)

```bash
git clone https://github.com/kerschensteinerd/Spec2Track.git
cd Spec2Track

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option 2: Full Conda Environment (Includes `tkinter` & Benchmarking Tools)

```bash
conda env create -f envs/environment-core.yml
conda activate behavior_tracking
```

See [`envs/README.md`](envs/README.md) for environment details and platform notes.

---

## Quick Start

Every tracker supports **GUI mode** (launch with no arguments) and **CLI mode** (pass video files or folders directly). Raw input videos are never modified or deleted.

### Interactive GUI Mode
```bash
python assays/mice/looming/track_looming.py
```
This opens a cross-platform `tkinter` window where you can queue multiple videos or folders, toggle verification movie rendering, set worker counts, and monitor progress logs.

### Headless CLI Batch Mode
```bash
# 1. Track a folder of recordings across 2 CPU workers (skipping completed files)
python assays/mice/h_box/track_hbox.py path/to/hbox_videos --workers 2 --skip-existing

# 2. Fast CSV + QC export without rendering full _tracked.mp4 movies
python assays/mice/open_field/track_openfield.py path/to/OpenField_concatenated.mp4 --no-video

# 3. Run calibration & _cal_overlay.png verification only
python assays/mice/pole_descent/track_pole_descent.py path/to/video.mp4 --calibrate-only

# 4. Export sequential intermediate pipeline-stage bundle (_stages.json + PNGs) for review_tracked_video.py
python assays/mice/h_box/track_hbox.py path/to/video.avi --no-video --inspect-stages auto
```

### Typical Outputs per Video
1. **`<stem>_tracked.csv`** — Frame-indexed calibrated coordinates, kinematic/stimulus columns, and explicit `tracking_state` (`visible`, `occluded`, `blink`, `not_present`/`absent`).
2. **`<stem>_tracked.mp4`** — Synchronized verification video (raw footage paired with a distortion-corrected schematic or direct overlay, fading trajectory trail, and live HUD).
3. **`_tracking_cache/`** — Lightweight QC images (`_cal_overlay.png`, `_spotcheck.png`, and where applicable `_trace_qc.png`) for rapid visual inspection, plus optional `<stem>_stages.json` + `<stem>_stages/` intermediate stage bundles generated via `--inspect-stages` (supported across all 10 frozen trackers).

---

## Developing a New Assay Tracker

1. **Copy the specification template:** Duplicate [`prompts/spec2track_assay_prompt.md`](prompts/spec2track_assay_prompt.md) into `assays/<species>/<new_assay>/spec.md`.
2. **Describe geometry & edge cases:** Specify biological readouts, raw-input/held-out splits, anatomical/optical cues, coordinate/angular conventions, distractors, and `NaN`-vs.-inferred state policies.
3. **Run the agentic synthesis loop:** Provide `spec.md`, the fixed [`prompts/spec2track_development_protocol.md`](prompts/spec2track_development_protocol.md), and development videos to a multimodal, code-executing LLM to inspect sample frames, generate the standalone Python tracker, and self-verify `_cal_overlay.png`, `_spotcheck.png`, `_trace_qc.png`, and session-wide QC checks.
4. **Review, iterate & freeze:** Inspect both final overlays and sequential intermediate pipeline stages (exporting unified `<stem>_feedback.md` + PNG contact sheets with [`utils/review_tracked_video.py`](utils/review_tracked_video.py)), confirm zero regressions on previous clips, freeze the final script for offline deployment, and optionally apply rare post-hoc manual fixes via [`utils/edit_tracked_video.py`](utils/edit_tracked_video.py).

---

## Repository Structure

```text
Spec2Track/
├── README.md
├── LICENSE                               # MIT open-source license
├── CITATION.cff                          # Citation metadata
├── requirements.txt                      # Minimal 6-package CPU runtime dependencies
├── docs/
│   ├── architecture.md                   # Motivation, 2-phase design, & CV building blocks
│   ├── workflow_guide.md                 # End-to-end protocol for building & freezing trackers
│   └── images/                           # Architecture diagram, gallery, & QC examples
├── prompts/
│   ├── README.md                              # Overview of two-layer prompt architecture
│   ├── spec2track_development_protocol.md     # Fixed assay-invariant development, CLI/GUI & QC rules
│   └── spec2track_assay_prompt.md             # Streamlined 7-part assay prompt template
├── assays/
│   ├── mice/
│   │   ├── h_box/                        # H-Box tracker, ref background, spec, README
│   │   ├── open_field/                   # Chunk concatenator, tracker, spec, README
│   │   ├── pupil/                        # Head-fixed IR pupil tracker, spec, README
│   │   ├── pole_descent/                 # 3D pole-descent visual cliff tracker, spec, README
│   │   ├── looming/                      # Looming-evoked escape tracker, spec, README
│   │   └── predation/                    # Mouse-cricket predation tracker, spec, README
│   ├── dunnart/
│   │   └── predation/                    # Dunnart-cricket predation tracker, spec, README
│   └── zebrafish/
│       ├── zfish_rheotaxis/              # 500 fps zebrafish rheotaxis eye/head/tail tracker, spec, README
│       ├── zfish_larval_okr_tail/        # Agarose-embedded larval zebrafish OKR eye + tail tracker, spec, README
│       └── zfish_adult_okr/              # Agarose-embedded adult zebrafish head + OKR eye tracker, spec, README
├── utils/
│   ├── README.md
│   ├── convert_avi_to_mp4.py             # Verified batch AVI -> H.264 MP4 converter
│   ├── review_tracked_video.py           # Assay-adaptive video & pipeline-stage QC reviewer + .md/PNG exporter
│   └── edit_tracked_video.py             # Behavior-adaptive manual CSV/MP4 trajectory & tail editor
├── benchmark/
│   ├── README.md                         # Three-tier DLC/SLEAP + human validation workflow
│   ├── eval_vs_dlc.py                    # Single-session Tier 1 concordance & Tier 2/3 exporter
│   ├── adjudicate_blinded.py             # Blinded Tier 2/3 GUI scorer & unblinding stats CLI
│   ├── eval_predation.py                 # Multi-session predation benchmark suite
│   ├── eval_looming.py                   # Multi-session looming escape benchmark suite
│   ├── eval_openfield.py                 # Multi-session open-field benchmark suite
│   ├── eval_hbox.py                      # Multi-session H-Box foraging benchmark suite
│   ├── eval_pupil.py                     # Multi-session head-fixed pupil benchmark suite
│   ├── eval_rheotaxis.py                 # Multi-session 500 fps larval zebrafish rheotaxis benchmark suite
│   ├── eval_zfish_okr.py                 # Adult (SLEAP) & larval (DLC) zebrafish OKR + Example1 rescue suite
│   ├── eval_pole_descent.py              # Multi-session 3D pole descent calibration & continuity audit
│   ├── eval_physical_plausibility.py     # Cross-assay out-of-arena & teleportation audit
│   ├── eval_throughput_determinism.py    # All-10-assay AST purity, CPU throughput & SHA-256 determinism suite
│   ├── eval_multirater_consensus.py      # 3-rater Tier 2/3 consensus, Fleiss' kappa, Gwet's AC1 & R2-R3 sensitivity
│   ├── analyze_script_convergence.py     # Static AST 7-stage convergence, prompt attribution & 5-MLLM diversity suite
│   ├── build_capability_matrix.py        # 10-assay capability & pipeline completeness matrix builder
│   ├── run_superanimal_benchmark.py      # Zero-shot DLC SuperAnimal-TopViewMouse runner
│   ├── run_sam2_benchmark.py             # Official Meta SAM 2.1 prompt & propagation runner
│   ├── eval_foundation_models.py         # Unified 3-rater 4-way benchmark (Spec2Track, DLC, SuperAnimal, SAM 2.1)
│   ├── eval_superanimal_topview_extended.py # Extended top-view SuperAnimal generalization audit (5 assays / 6 rigs)
│   └── eval_dlc_postproc.py              # Post-hoc filtered DeepLabCut baseline control (arena bounds, median & gap fill; S2 Table)
└── envs/
    ├── README.md
    ├── environment-core.yml              # Full Conda spec for tracking & benchmarking
    └── requirements-tracker-minimal.txt  # Minimal pinned CPU runtime list
```

---

## Manuscript Companion & Citation

This repository accompanies the preprint **"Spec2Track: Compiling Multimodal Specifications into Deterministic Behavior-Tracking Software"** ([*bioRxiv* 2026.12.06.771725](https://doi.org/10.64898/2026.12.06.771725); submitted to *PLOS Biology*, *Methods and Resources*; interactive overview on the [Project Page](https://kerschensteinerd.github.io/Spec2Track/)), which evaluates **Spec2Track** across **10 assays, 3 vertebrate species, 61 recordings, and 3.19 million frames**:

- **Quantitative Validation Suite ([`benchmark/README.md`](benchmark/README.md)):** Benchmarks frozen trackers against **14 custom DeepLabCut/SLEAP models**, zero-shot **SuperAnimal-TopViewMouse**, **Meta SAM 2.1**, and **blinded three-rater human consensus** (338 stratified frames, 143 A/B pairs with **91.9%** disagreement win rate), full-session **2.62M target-frame physical plausibility & post-hoc filtered DLC controls** (`0` out-of-arena snaps or mammal teleports vs. persistent dropout/phantoms in filtered DLC; [`eval_dlc_postproc.py`](benchmark/eval_dlc_postproc.py)), prospective prompt ablations, **five-MLLM 7-stage convergence** (pairwise Jaccard `0.86–0.95`, pooled Gwet's `AC1 = 0.90`; [`analyze_script_convergence.py`](benchmark/analyze_script_convergence.py)), and **4.5–1,202 fps** (median **76.8 fps**) single-core CPU throughput with **10/10** `SHA-256` repeatability and **$0** marginal cost.

### BibTeX

```bibtex
@article{chen2026spec2track,
  author       = {Chen, Ji-Kang and Song, Xiayingfang and Lin, Chin-I and Krizan, Jenna and Bertram, Alaina and Yoshimatsu, Takeshi and Bagnall, Martha and Kerschensteiner, Daniel},
  title        = {{Spec2Track}: Compiling Multimodal Specifications into Deterministic Behavior-Tracking Software},
  journal      = {bioRxiv},
  year         = {2026},
  elocation-id = {2026.12.06.771725},
  doi          = {10.64898/2026.12.06.771725},
  url          = {https://doi.org/10.64898/2026.12.06.771725}
}
```

*Peer-reviewed journal DOI will be added here upon publication.*
