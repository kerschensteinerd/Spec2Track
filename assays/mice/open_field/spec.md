# Open-Field Spotlight Assay Specification (Archived Development Prompt)

*Note: Original free-form specification used to synthesize [`concat_openfield_chunks.py`](concat_openfield_chunks.py) and [`track_openfield.py`](track_openfield.py) prior to formalizing [`prompts/spec2track_assay_prompt.md`](../../../prompts/spec2track_assay_prompt.md). Machine-specific local folder paths have been generalized.*

```text
Please use your vision capabilities to track the mouse in the videos (included in this folder [<path/to/open_field/session_folder>]) in an open field arena. The movies are consecutive chunks. Please first write a py script (and run it) to concatenate them. The arena is 50 cm x 50 cm and its walls are 50 cm high. The camera is mounted above the arena. It has a wide-angle lens introducing distortion. The movie is filmed under IR illumination. At some points of the video visible light is turned on in the lower right corner (I think) for around 20 min (or maybe 24 min) at a time. 

(1) One output should be a new movie showing the original on the left and on the right of it a schematic representation of the arena (corrected for distortion) with the position of the mouse indicated by a green dot followed by a trail of a couple of seconds.

(2) another output should be a csv with the position of the mouse in the arena over time. Please set the lower left corner of the arena as (0 cm, 0 cm). In addition to the mouse position the data in the csv should include a column indicating whether the visible light was ON or OFF in a given frame.
```
