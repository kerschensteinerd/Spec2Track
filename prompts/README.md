# Assay Specifications (`prompts/`)

In **Spec2Track**, prompt engineering uses a clean **two-layer architecture**:

1. **Assay-Invariant Development Protocol ([`spec2track_development_protocol.md`](spec2track_development_protocol.md)):** Fixed engineering rules shared across all assays—inspect-first frame grounding, raw-input and held-out seals, physical-first CV priors (scale invariance, 3D distortion/glare rejection, epoch backgrounds, DP continuity, `NaN` discipline), standardized CSV/`mp4v` outputs (`--from-csv`, `--video-stride`), mandatory 3-artifact QC (`_cal_overlay.png`, `_spotcheck.png`, `_trace_qc.png`), CLI/lazy-`tkinter` GUI contracts, and the self-verification + feedback loop.
2. **Domain-Focused 7-Section Assay Prompt Template ([`spec2track_assay_prompt.md`](spec2track_assay_prompt.md)):** A lean, zero-boilerplate template capturing only what varies by experiment:
   1. **Biological readout & accuracy priorities** (which measurement must survive tracking error)
   2. **Recordings, raw-input rules & held-out split** (condition manifest + cross-session variation)
   3. **Target anatomy, landmarks & kinematics** (including optical/anatomical cues & motion constraints)
   4. **Camera optics, spatial calibration & coordinate conventions** (origin, axes, `0°`/`+CCW`, handedness)
   5. **Illumination, stimuli/epochs & known distractors** (wall reflections, glare, flashes, meniscus, artifacts)
   6. **Edge-case state machine** (`NaN` vs. inferred/partial coordinate policy)
   7. **Assay-specific outputs & acceptance tolerances** (domain CSV columns, layout/stride, QC targets)

## Design Philosophy: Specify Physics, Not Algorithms

The seven-section assay template mirrors the recurring classical computer-vision subproblems of video-based behavioral tracking—particularly single-animal behavior, and extending modularly to two-animal interactions such as predation (where predator masking feeds smaller prey tracking). Rather than asking biologists to write image-processing code, each section elicits the **domain reality** needed to constrain one stage of the pipeline: raw-input hygiene and cross-session rig variation (Sections 1–2), anatomical polarity and multi-target identity cues (Section 3), camera optics and world-coordinate conventions (Section 4), illumination regimes and optical distractors (Section 5), and `NaN`-vs.-inferred state transitions (Section 6), paired with downstream biological readouts and acceptance tolerances (Section 7).

Crucially, **neither [`spec2track_assay_prompt.md`](spec2track_assay_prompt.md) nor [`spec2track_development_protocol.md`](spec2track_development_protocol.md) enforces specific computer-vision algorithms or step-by-step code recipes**. Prompts organize *which experimental constraints must hold* while leaving the MLLM free to choose appropriate Python (`OpenCV`/`NumPy`/`SciPy`) formulations. End-users do not need computer-vision expertise to fill out a `spec.md`, yet this separation makes synthesized trackers modular, inspectable, and grounded in physical principles rather than brittle pixel heuristics. See [**Architecture & Design**](../docs/architecture.md) for the underlying seven-stage pipeline breakdown.

## Using the Two-Layer Scaffold

1. Copy [`spec2track_assay_prompt.md`](spec2track_assay_prompt.md) into a new species/assay folder (e.g., `assays/<species>/<your_assay>/spec.md`).
2. Fill in the bracketed domain fields for your rig, animals, and endpoints.
3. Provide both `spec.md` and [`spec2track_development_protocol.md`](spec2track_development_protocol.md) plus your sample development videos to a multimodal, code-executing LLM agent.
4. Review `_cal_overlay.png`, `_spotcheck.png`, `_trace_qc.png`, and `_tracked.mp4`—using [`review_tracked_video.py`](../utils/review_tracked_video.py) to inspect both final overlays (`Video Review` tab) and sequential intermediate operations (`Pipeline Stages` tab, via optional `--inspect-stages` or `_tracking_cache/` fallback) and export `<stem>_feedback.md` if needed—and freeze the resulting standalone Python script.

See the [Workflow Guide](../docs/workflow_guide.md) for the full step-by-step protocol.

## Archived Assay Specifications in This Repository

Notice how the specifications evolved from concise early descriptions to the full structured scaffold:

<table width="100%">
  <thead>
    <tr>
      <th width="26%" align="left">Assay &amp; Spec</th>
      <th width="18%" align="left">Format</th>
      <th width="56%" align="left">Key Constraints Specified</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="top"><strong>H-Box Foraging</strong> (Mice)<br><a href="../assays/mice/h_box/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Early free-form spec</td>
      <td align="left" valign="top">3-compartment metric layout, 35 cm walls, wide-angle distortion, IR + visible light, occlusion bridging</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Open-Field Spotlight</strong> (Mice)<br><a href="../assays/mice/open_field/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Early free-form spec</td>
      <td align="left" valign="top">Multi-chunk concatenation, 50&times;50&times;50 cm arena, lower-right spotlight, dual-panel movie + CSV</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Head-Fixed Pupil</strong> (Mice)<br><a href="../assays/mice/pupil/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold</td>
      <td align="left" valign="top">Both eyes, blink = <code>NaN</code> (no interpolation), corneal glint exclusion, brightness-derived stimulus trace</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Pole Descent Visual Cliff</strong> (Mice)<br><a href="../assays/mice/pole_descent/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">Imperial-to-metric 3D box/pole/cone geometry, checkerboard pose, depth-coded schematic, GUI + CLI</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Looming Escape</strong> (Mice)<br><a href="../assays/mice/looming/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">60&times;20 cm Perspex arena, mirror-reflected stimulus sync, heading vector, novel object &amp; shelter adaptation</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Mouse-Cricket Predation</strong> (Mice)<br><a href="../assays/mice/predation/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">45&times;38 cm arena, multi-target (mouse torso/head + cricket), varied crops &amp; wall reflections, head-assigned occlusion</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Dunnart-Cricket Predation</strong> (Dunnart)<br><a href="../assays/dunnart/predation/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">45&times;38 cm arena, fat-tailed dunnart + cricket, capture occlusion (<code>occluded_by_dunnart</code>), mid-jump interpolation</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Larval Zebrafish Rheotaxis</strong> (Zebrafish)<br><a href="../assays/zebrafish/zfish_rheotaxis/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">500 fps flow chamber (0.0313253 mm/px), 0&ndash;10 s static &rarr; 10&ndash;20 s flow meniscus, bilateral eyes, 9-pt tail midline &amp; boundary exits</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Larval Zebrafish OKR &amp; Tail</strong> (Zebrafish)<br><a href="../assays/zebrafish/zfish_larval_okr_tail/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">Agarose-embedded head/eyes-free brightfield (<code>.avi</code>), varying mag (IOD), sync flashes (<code>NaN</code>), eye-only masked rotation &amp; distal tail flicks</td>
    </tr>
    <tr>
      <td align="left" valign="top"><strong>Adult Zebrafish OKR</strong> (Zebrafish)<br><a href="../assays/zebrafish/zfish_adult_okr/spec.md"><code>spec.md</code></a></td>
      <td align="left" valign="top">Structured scaffold + GUI</td>
      <td align="left" valign="top">Agarose-embedded adult head/eyes-free brightfield (<code>.avi</code>), zero-DC 3-DOF rigid head + FFT post-struggle re-lock, oriented iris-chord half-ellipse eyes</td>
    </tr>
  </tbody>
</table>
