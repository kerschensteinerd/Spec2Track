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

1. Copy [`spec_scaffold.md`](spec_scaffold.md) into a new species/assay folder (e.g., `assays/<species>/<your_assay>/spec.md`).
2. Fill in the bracketed fields for your rig, animals, and endpoints.
3. Provide the specification and sample development videos to a multimodal, code-executing LLM agent.
4. Review `_cal_overlay.png` and `_spotcheck.png`, supply timestamped feedback if needed, and freeze the resulting standalone Python script.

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
