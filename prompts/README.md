# Assay Specifications (`prompts/`)

In **Spec2Track**, each behavioral tracker begins as an **assay specification** (`spec.md`) rather than a dataset of manually labeled training frames. A specification formalizes:

1. **Biological readout & accuracy priorities** (e.g., compartment occupancy, pupil diameter, depth-indexed choice, escape speed/heading)
2. **Development recordings & cross-session variation** (what shifts or drifts across sessions and must auto-calibrate)
3. **Target definition & motion constraints** (e.g., torso center excluding head/tail, continuous physical motion)
4. **Arena geometry, camera optics & coordinate frame** (metric dimensions, wall heights, origin, distortion)
5. **Illumination, stimuli & known distractors** (wall reflections, glare, corneal glints, experimenter hands)
6. **Absence / occlusion policy** (infer behind walls as `occluded` vs. mask as `blink` / `NaN`)
7. **Required CSV, movie & QC outputs**
8. **Development & runtime constraints** (inspect-first, automated visual/quantitative self-QC, zero runtime AI/API calls)

## Using the Scaffold

1. Copy [`spec_scaffold.md`](spec_scaffold.md) into a new folder (e.g., `assays/<your_assay>/spec.md`).
2. Fill in the bracketed fields for your rig, animals, and endpoints.
3. Provide the specification and sample development videos to a multimodal, code-executing LLM agent.
4. Review `_cal_overlay.png` and `_spotcheck.png`, supply timestamped feedback if needed, and freeze the resulting standalone Python script.

See the [Workflow Guide](../docs/workflow_guide.md) for the full step-by-step protocol.

## Archived Assay Specifications in This Repository

Notice how the specifications evolved from concise early descriptions to the full structured scaffold:

| Assay | Format | Key Constraints Specified | Spec File |
|---|---|---|---|
| **H-Box Foraging** | Early free-form spec | 3-compartment metric layout, 35 cm walls, wide-angle distortion, IR + visible light, occlusion bridging | [`assays/h_box/spec.md`](../assays/h_box/spec.md) |
| **Open-Field Spotlight** | Early free-form spec | Multi-chunk concatenation, 50 × 50 × 50 cm arena, lower-right spotlight, dual-panel movie + CSV | [`assays/open_field/spec.md`](../assays/open_field/spec.md) |
| **Head-Fixed Pupil** | Structured scaffold | Both eyes, blink = `NaN` (no interpolation), corneal glint exclusion, brightness-derived stimulus trace | [`assays/pupil/spec.md`](../assays/pupil/spec.md) |
| **Pole Descent Visual Cliff** | Structured scaffold + GUI | Imperial-to-metric 3D box/pole/cone geometry, checkerboard pose, depth-coded schematic, GUI + CLI | [`assays/pole_descent/spec.md`](../assays/pole_descent/spec.md) |
| **Looming Escape** | Structured scaffold + GUI | 60 × 20 cm Perspex arena, mirror-reflected stimulus sync, heading vector, novel object & shelter adaptation | [`assays/looming/spec.md`](../assays/looming/spec.md) |
| **Mouse-Cricket Predation** | Structured scaffold + GUI | 45 × 38 cm arena, multi-target (mouse torso/head + cricket), varied crops & wall reflections, head-assigned mouse occlusion | [`assays/predation/spec.md`](../assays/predation/spec.md) |
| **Dunnart-Cricket Predation** | Structured scaffold + GUI | 45 × 38 cm arena, fat-tailed dunnart + cricket, capture occlusion (`occluded_by_dunnart`), mid-jump interpolation | [`assays/predation_dunnart/spec.md`](../assays/predation_dunnart/spec.md) |
| **Larval Zebrafish Rheotaxis** | Structured scaffold + GUI | 500 fps flow chamber (`0.0313253 mm/px`), 0–10 s static → 10–20 s flow meniscus, bilateral eyes, 9-pt tail midline & boundary exits | [`assays/zfish_rheotaxis/spec.md`](../assays/zfish_rheotaxis/spec.md) |
| **Agarose Larval Eye & Tail** | Structured scaffold + GUI | Agarose-embedded head/eyes-free brightfield (`.avi`), varying mag (`IOD`), sync flashes (`NaN`), eye-only masked rotation & distal tail flicks | [`assays/zfish_larva/spec.md`](../assays/zfish_larva/spec.md) |
| **Agarose Adult Head & Eyes** | Structured scaffold + GUI | Agarose-embedded adult head/eyes-free brightfield (`.avi`), 3-DOF rigid head + FFT post-struggle re-lock, flashes/struggles (`NaN`) | [`assays/zfish_adult/spec.md`](../assays/zfish_adult/spec.md) |
