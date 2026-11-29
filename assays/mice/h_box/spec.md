# H-Box Assay Specification (Archived Development Prompt)

*Note: Original free-form specification used to synthesize [`track_hbox.py`](track_hbox.py) prior to formalizing [`prompts/spec2track_assay_prompt.md`](../../../prompts/spec2track_assay_prompt.md).*

```text
Please use your vision capabilities to track the mouse in the videos (included in the folder) in the H-Box arena. The arena has a refuge on the left (20 x 20 cm), a transition corridor in the middle (35 cm long, 5 cm wide), and a feeding zone (15 x 15 cm), including a FED3 device integrated in the back (right) wall. The height of the arena is 35 cm throughout. The camera is mounted above the arena. It has a wide-angle lens introducing distortion. The movie is filmed under IR illumination. At some points of the video visible light is turned on in the corridor and feeding zone for around 20 min at a time. The mouse is introduced into the arena shortly after the start of the video.

Please use your vision capabilities to track the position of the mouse in the arena over time. At times the mouse might be obstructed from view, but of course it cannot teleport so use preceding and following frames and your understanding of the arena. 

(1) One output should be a new movie showing the original on top and below it a schematic representation of the arena (corrected for distortion) with the position of the mouse indicated by a green dot followed by a trail of a couple of seconds.

(2) another output should be a csv with the position of the mouse in the arena over time. Please set the lower left corner of the refuge as (0 cm, 0 cm). In addition to the mouse position the data in the csv should include a column indicating whether the visible light was ON or OFF in a given frame.
```
