# Spec2Track

**From structured assay specifications to frozen, standalone behavioral trackers.**

[Architecture](#how-spec2track-works) · [Assay Gallery](#implemented-assays) · [Specification Scaffold](prompts/spec_scaffold.md) · [Installation](#installation) · [Quick Start](#quick-start) · [Workflow Guide](docs/workflow_guide.md)

---

**Spec2Track** is a behavioral neuroscience methodology and script collection that pairs **multimodal LLM-assisted synthesis** during assay development with **deterministic, offline Python execution** during experimental deployment. Instead of annotating thousands of training frames or running heavy neural networks on every recording, a scientist specifies the arena geometry, optics, landmarks, distractors, and biological readouts—and freezes a readable, local-CPU OpenCV/NumPy/SciPy script that runs reproducibly across cohorts.

![Spec2Track Two-Phase Architecture](docs/images/architecture_overview.png)

---

## Motivation

Quantitative behavioral analysis often forces labs into an awkward trade-off:

- **Supervised pose-estimation pipelines** (e.g., DeepLabCut, SLEAP) achieve high accuracy once trained, but require manual landmark annotation, GPU training/inference, and careful retraining whenever camera angles, arenas, or illumination conditions shift.
- **Runtime foundation-model or AI-agent pipelines** (e.g., SAM2-based trackers, online VLM video agents) reduce per-assay labeling, but introduce heavy GPU requirements, cloud API costs, latency, or non-determinism across multi-hour behavioral datasets.
- **Hand-coded classical CV scripts** are fast, transparent, and cheap to run on any CPU, but are time-consuming for biologists to write and debug from scratch—especially when handling wide-angle lens distortion, wall reflections, and occlusions.

**Spec2Track resolves this trade-off by separating synthesis from execution:**

1. **Development (one-time per assay):** A multimodal, code-executing LLM inspects representative frames from development videos alongside a structured [Assay Specification (`spec.md`)](prompts/spec_scaffold.md), writes a tailored Python/OpenCV tracker with built-in self-calibration and QC overlays, and refines edge cases through brief timestamped visual feedback from the scientist.
2. **Runtime (unlimited recordings):** Once validated, the resulting script is **frozen**. It runs entirely locally on a standard CPU using six pinned scientific Python packages—with **zero LLM or external API calls**, **$0 marginal cost**, and full code auditability.

---

## How Spec2Track Works

| Aspect | Phase 1: Agentic Development | Phase 2: Frozen Local Runtime |
|---|---|---|
| **Primary Inputs** | Structured [`spec.md`](prompts/spec_scaffold.md) + sample recordings | Unseen session videos (single files or batch folders) |
| **AI / Vision Usage** | Multimodal LLM inspects frames, `_cal_overlay.png`, & `_spotcheck.png` | **None** (100% deterministic classical CV + optimization) |
| **Human Involvement** | Defines geometry/readout; reviews overlays via timestamped feedback | Launches GUI or CLI; checks terminal QC summary & spot-checks |
| **Manual Frame Labels** | **Zero** (no supervised keypoint/mask training set) | **None** |
| **Compute & Cost** | Agent session + local Python sandbox (one-time per assay) | Local CPU (`opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`) |
| **Primary Outputs** | Frozen `track_<assay>.py` + verified QC benchmarks | `<stem>_tracked.csv`, `<stem>_tracked.mp4`, `_tracking_cache/` QC overlays & grids |

For a deeper breakdown of the calibration math, temporal background models, Viterbi trajectory solvers, and positioning relative to existing tools, see [**Architecture & Design**](docs/architecture.md) and the [**Scientist Workflow Guide**](docs/workflow_guide.md).

---

## Implemented Assays

All ten assay pipelines below were developed from the specifications archived in [`assays/*/spec.md`](prompts/README.md) and ship as self-contained scripts with both a `tkinter` GUI (launched when run with no arguments) and a headless CLI.

![Spec2Track Assay Gallery](docs/images/assay_gallery.png)

| Assay | Arena / Viewpoint | Calibration & Key Mechanisms | Primary Readouts | Pipeline & Docs |
|---|---|---|---|---|
| **1. H-Box Foraging** | 3-zone arena (`20×20` refuge, `35×5` corridor, `15×15` feeder, `35 cm` walls); overhead wide-angle IR | 21-point 3D pinhole + radial distortion; auto `±30 px` camera-shift alignment; Viterbi wall-occlusion bridging | `(x, y)` in cm, compartment (`refuge`/`corridor`/`feeding_zone`), `visible_light`, `tracking_state` | [`assays/h_box/`](assays/h_box/README.md) · [`spec.md`](assays/h_box/spec.md) |
| **2. Open-Field Spotlight** | `50×50×50 cm` arena with lower-right spotlight; overhead wide-angle IR | Glare-robust `soft_l1` Sobel floor calibration; auto spotlight circle fit; epoch-aware `p90` drift correction | `(x, y)` in cm, `visible_light`, `tracking_state`, fitted spotlight geometry | [`assays/open_field/`](assays/open_field/README.md) · [`spec.md`](assays/open_field/spec.md) |
| **3. Head-Fixed Pupil** | Close-up side macro IR camera (left/right eye, varying angle & contrast) | Dual-band iris/cornea ROI; radial-gradient + glint-excluded RANSAC ellipse fit; non-interpolated blink masking | `pupil_diam_px`, ellipse axes/center, `tracking_state` (`visible`/`blink`), brightness-derived `visible_light` | [`assays/pupil/`](assays/pupil/README.md) · [`spec.md`](assays/pupil/spec.md) |
| **4. Pole Descent Visual Cliff** | `32×32 in` (`81.28×81.28 cm`) checkerboard box + vertical pole & cone; tilted overhead RGB | Automatic checkerboard corner detection (`CB_RMSE < 0.5 px`); 3D pose & shallow-quadrant ID; overhead light-glare rejection | `(x, y, z)` in cm, `angle_to_shallow_deg`, `region` (`pole`/`cone`/`surface`), `quadrant` (`shallow`/`deep`) | [`assays/pole_descent/`](assays/pole_descent/README.md) · [`spec.md`](assays/pole_descent/spec.md) |
| **5. Looming Escape** | `60×20 cm` Perspex arena with left threat zone & right red shelter; off-axis overhead red-light RGB | Perspective floor calibration; auto shelter dome & mirror-monitor detection; heading vector & velocity | `(x, y)` in cm, `speed_cm_s`, `heading_deg`, `distance_to_shelter_cm`, `stimulus` (`ON`/`OFF`) | [`assays/looming/`](assays/looming/README.md) · [`spec.md`](assays/looming/spec.md) |
| **6. Mouse-Cricket Predation** | `45×38 cm` arena with varied crops & reflective Perspex walls; overhead off-axis camera | Auto 3D pinhole + scale-invariant detection (`p95` bg); 4-cue circular heading + nose; jump-tolerant cricket Viterbi with mouse-head occlusion | Mouse torso/nose & cricket `(x, y)` in cm, speeds, `mouse_cricket_dist_cm`, `nose_cricket_dist_cm`, `heading_rel_cricket_deg`, `cricket_tracking_state` | [`assays/predation/`](assays/predation/README.md) · [`spec.md`](assays/predation/spec.md) |
| **7. Dunnart-Cricket Predation** | `45×38 cm` arena with varied crops & camera angles; overhead RGB | Auto 3D pinhole (`soft_l1`); `p95` bg + motion-difference prey jumps; circular heading (pale ears + fat tail); head-assigned capture occlusion & jump interpolation | Dunnart torso/nose & cricket `(x, y)` in cm, speeds, `dunnart_cricket_dist_cm`, `nose_cricket_dist_cm`, `heading_rel_cricket_deg`, `cricket_tracking_state` (`occluded_by_dunnart`) | [`assays/predation_dunnart/`](assays/predation_dunnart/README.md) · [`spec.md`](assays/predation_dunnart/spec.md) |
| **8. Larval Zebrafish Rheotaxis** | Flow chamber (`~29 mm` wide, woven front/back mesh, static 0–10 s → flow 10–20 s); `500 fps` overhead mono (`0.0313253 mm/px`) | Auto wall & mesh calibration; dual static/flow `p90` bg + meniscus removal; bilateral eye-pair lock with soft wall margin & reflection rejection; 72-bin Global Heading Viterbi; wave-invariant 9-pt tail midline | `(head_x_mm, head_y_mm)`, eyes, `heading_rel_flow_deg`, `tail_0..8` `(x, y)`, `tail_length_mm`, `tail_tip_angle_deg`, curvature, `water_flow`, state flags | [`assays/zfish_rheotaxis/`](assays/zfish_rheotaxis/README.md) · [`spec.md`](assays/zfish_rheotaxis/spec.md) |
| **9. Agarose Larval Eye & Tail** | Agarose-embedded head/eyes-free dorsal brightfield (`.avi`); varying camera position & magnification (`IOD ≈ 55–117 px`) | White sync-flash masking (`NaN`); rigid stage-flex compensation; masked ZNCC eye rotation (3 landmarks/eye); hybrid proximal-cantilever + isotropic distal arclength beam DP (`tail_0..8`) | `left_eye_rel_deg`, `right_eye_rel_deg`, `conjugate_eye_angle_deg`, `eye_vergence_deg`, `tail_0..8`, `tail_length_iod`, `tail_tip_angle_deg`, `tail_bend_sum_deg`, curvature | [`assays/zfish_larva/`](assays/zfish_larva/README.md) · [`spec.md`](assays/zfish_larva/spec.md) |
| **10. Agarose Adult Head & Eyes** | Agarose-embedded head/eyes-free dorsal brightfield (`.avi`); varying mag (`IOD ≈ 300–535 px`), glare, flashes & struggles | Eye-masked 3-DOF rigid head ECC; sync-flash & `struggle` gating (`NaN`) with multi-angle FFT head re-locking; head-stabilized masked ZNCC bilateral eye rotation | `head_dx_px`, `head_dy_px`, `head_dtheta_deg`, `left_eye_rel_deg`, `right_eye_rel_deg`, `conjugate_eye_angle_deg`, `eye_vergence_deg`, `head_corr`, state flags | [`assays/zfish_adult/`](assays/zfish_adult/README.md) · [`spec.md`](assays/zfish_adult/spec.md) |

> **Repository utilities ([`utils/`](utils/README.md)):** [`convert_avi_to_mp4.py`](utils/convert_avi_to_mp4.py) provides verified batch `.avi` → H.264 `.mp4` conversion; [`review_tracked_video.py`](utils/review_tracked_video.py) automatically adapts tags, event jumpers, and telemetry to the detected assay and tracked structures while exporting `.md` + PNG contact-sheet feedback; and [`edit_tracked_video.py`](utils/edit_tracked_video.py) provides universal schema-adaptive manual keypoint/polyline editing with `_edited.csv` export and `_tracked.mp4` updates.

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
python assays/looming/track_looming.py
```
This opens a cross-platform `tkinter` window where you can queue multiple videos or folders, toggle verification movie rendering, set worker counts, and monitor progress logs.

### Headless CLI Batch Mode
```bash
# 1. Track a folder of recordings across 2 CPU workers (skipping completed files)
python assays/h_box/track_hbox.py path/to/hbox_videos --workers 2 --skip-existing

# 2. Fast CSV + QC export without rendering full _tracked.mp4 movies
python assays/open_field/track_openfield.py path/to/OpenField_concatenated.mp4 --no-video

# 3. Run calibration & _cal_overlay.png verification only
python assays/pole_descent/track_pole_descent.py path/to/video.mp4 --calibrate-only
```

### Typical Outputs per Video
1. **`<stem>_tracked.csv`** — Frame-indexed calibrated coordinates, kinematic/stimulus columns, and explicit `tracking_state` (`visible`, `occluded`, `blink`, `not_present`/`absent`).
2. **`<stem>_tracked.mp4`** — Synchronized verification video (raw footage paired with a distortion-corrected schematic or direct overlay, fading trajectory trail, and live HUD).
3. **`_tracking_cache/`** — Lightweight QC images (`_cal_overlay.png`, `_spotcheck.png`, and where applicable `_trace_qc.png`) for rapid visual inspection.

---

## Developing a New Assay Tracker

1. **Copy the specification template:** Duplicate [`prompts/spec_scaffold.md`](prompts/spec_scaffold.md) into `assays/<new_assay>/spec.md`.
2. **Describe geometry & edge cases:** Specify metric dimensions, coordinate origin, illumination/stimuli, known distractors (reflections, glare, tethers), and occlusion policy.
3. **Run the agentic synthesis loop:** Have a multimodal, code-executing LLM inspect sample frames, generate the standalone Python tracker, and self-verify `_cal_overlay.png`, `_spotcheck.png`, and session-wide jump/RMSE checks.
4. **Review, iterate & freeze:** Inspect `_tracked.mp4` overlays (optionally exporting structured `.md` + PNG contact sheets with [`utils/review_tracked_video.py`](utils/review_tracked_video.py)), confirm zero regressions on previous clips, freeze the final script for offline deployment, and optionally apply rare post-hoc manual fixes via [`utils/edit_tracked_video.py`](utils/edit_tracked_video.py).

---

## Repository Structure

```text
Spec2Track/
├── README.md
├── requirements.txt                      # Minimal 6-package CPU runtime dependencies
├── docs/
│   ├── architecture.md                   # Motivation, 2-phase design, & CV building blocks
│   ├── workflow_guide.md                 # End-to-end protocol for building & freezing trackers
│   └── images/                           # Architecture diagram, gallery, & QC examples
├── prompts/
│   ├── README.md                         # Overview of specification-driven synthesis
│   └── spec_scaffold.md                  # Reusable 8-part assay specification template
├── assays/
│   ├── h_box/                            # H-Box tracker, ref background, spec, README
│   ├── open_field/                       # Chunk concatenator, tracker, spec, README
│   ├── pupil/                            # Head-fixed IR pupil tracker, spec, README
│   ├── pole_descent/                     # 3D pole-descent visual cliff tracker, spec, README
│   ├── looming/                          # Looming-evoked escape tracker, spec, README
│   ├── predation/                        # Mouse-cricket predation tracker, spec, README
│   ├── predation_dunnart/                # Dunnart-cricket predation tracker, spec, README
│   ├── zfish_rheotaxis/                  # 500 fps zebrafish rheotaxis eye/head/tail tracker, spec, README
│   ├── zfish_larva/                      # Agarose-embedded larval zebrafish eye/tail tracker, spec, README
│   └── zfish_adult/                      # Agarose-embedded adult zebrafish head/eye tracker, spec, README
├── utils/
│   ├── README.md
│   ├── convert_avi_to_mp4.py             # Verified batch AVI -> H.264 MP4 converter
│   ├── review_tracked_video.py           # Assay-adaptive QC reviewer & .md/PNG exporter
│   └── edit_tracked_video.py             # Behavior-adaptive manual CSV/MP4 trajectory & tail editor
└── envs/
    ├── README.md
    ├── environment-core.yml              # Full Conda spec for tracking & benchmarking
    └── requirements-tracker-minimal.txt  # Minimal pinned CPU runtime list
```

---

## Roadmap & Manuscript Companion

This repository accompanies an upcoming methods manuscript evaluating **Spec2Track** across multi-animal validation benchmarks, prompt-ablation trials (short vs. structured specifications and feedback turns), and independent-operator CPU reproducibility. Planned additions include:

- Sealed benchmark scoring, human inter-rater annotations, and DeepLabCut / SuperAnimal / classical-baseline comparison notebooks.

*Citation details will be added here upon preprint/publication release.*
